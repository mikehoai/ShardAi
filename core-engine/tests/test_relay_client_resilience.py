"""Regression tests for `RelayClient` chunk scaling and auth failure reconnect backoff."""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any

import pytest
import websockets.asyncio.client as ws_client
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Headers
from websockets.http11 import Response as WsHttpResponse
from websockets.protocol import State

import main as main_module
import p2p.relay_client as relay_client_mod
from p2p.relay_client import (
    DEFAULT_RELAY_SEND_CHUNK_BYTES,
    RELAY_CLOSE_CODE_TOKEN_EXPIRED,
    RELAY_RECONNECT_INITIAL_SECONDS,
    RELAY_RECONNECT_MAX_SECONDS,
    RELAY_TOKEN_ROTATE_LEAD_SECONDS,
    RelayClient,
    _compute_rotation_window,
    _resolve_send_chunk_size,
)
from shard_engine.schemas import PeerRole
from shard_engine.tracker_client import AnnounceAssignment
from p2p.relay_envelope import (
    MAX_CHUNKS,
    MAX_DATA_CHUNK_BYTES,
    RelayPacketKind,
    decode_envelope,
    encode_envelope,
)
from p2p.transport import MAX_WIRE_FRAME_BYTES


class _FakeSendWebSocket:
    """In-memory WebSocket double that captures outgoing relay envelopes and emits ACKs."""

    def __init__(self, sender: RelayClient, receiver: RelayClient) -> None:
        self.state = State.OPEN
        self._sender = sender
        self._receiver = receiver
        self.sent_envelopes_chunk_sizes: list[int] = []
        self.sent_chunk_counts: list[int] = []
        self.reassembled_frames: list[bytes] = []

    async def send(self, payload: bytes) -> None:
        env = decode_envelope(payload)
        assert env.kind == RelayPacketKind.DATA
        self.sent_envelopes_chunk_sizes.append(len(env.payload))
        self.sent_chunk_counts.append(env.chunk_count)

        completed, err = self._receiver._reassemble_data_chunk(env)
        assert err is None
        if completed is not None:
            self.reassembled_frames.append(completed)
            ack = encode_envelope(
                kind=RelayPacketKind.ACK,
                msg_id=env.msg_id,
                src=env.dst,
                dst=env.src,
            )
            await self._sender._handle_incoming_envelope(decode_envelope(ack))

    async def close(self) -> None:
        self.state = State.CLOSED


def _install_fast_backoff_wait_for(
    monkeypatch: pytest.MonkeyPatch,
    client: RelayClient,
    stop_after_waits: int,
) -> tuple[list[float], Any]:
    """Patch `asyncio.wait_for` to record `_stop_event` backoff timeouts without sleeping."""
    real_wait_for = asyncio.wait_for
    recorded_waits: list[float] = []

    def _is_backoff_stop_wait(awaitable: Any) -> bool:
        frame = getattr(awaitable, "cr_frame", None)
        return (
            frame is not None
            and asyncio.current_task() is client._runner_task
            and client._stop_event is not None
            and frame.f_locals.get("self") is client._stop_event
        )

    async def _fast_wait_for(awaitable: Any, timeout: float | None = None) -> Any:
        if _is_backoff_stop_wait(awaitable) and timeout is not None:
            recorded_waits.append(float(timeout))
            if hasattr(awaitable, "close"):
                awaitable.close()
            if len(recorded_waits) >= stop_after_waits:
                client._running = False
                if client._stop_event is not None:
                    client._stop_event.set()
                await asyncio.sleep(0)
                return True
            await asyncio.sleep(0)
            raise asyncio.TimeoutError()
        return await real_wait_for(awaitable, timeout=timeout)

    monkeypatch.setattr(relay_client_mod.asyncio, "wait_for", _fast_wait_for)
    return recorded_waits, real_wait_for


def test_resolve_send_chunk_size_bounds_and_scaling() -> None:
    """Chunk size stays at 128 KiB up to 32 MiB and scales up cleanly through 68 MiB."""
    assert _resolve_send_chunk_size(1) == DEFAULT_RELAY_SEND_CHUNK_BYTES
    assert (
        _resolve_send_chunk_size(DEFAULT_RELAY_SEND_CHUNK_BYTES * MAX_CHUNKS)
        == DEFAULT_RELAY_SEND_CHUNK_BYTES
    )

    for frame_len in (
        DEFAULT_RELAY_SEND_CHUNK_BYTES * MAX_CHUNKS + 1,
        33 * 1024 * 1024,
        MAX_WIRE_FRAME_BYTES,
    ):
        chunk_size = _resolve_send_chunk_size(frame_len)
        assert DEFAULT_RELAY_SEND_CHUNK_BYTES <= chunk_size <= MAX_DATA_CHUNK_BYTES
        assert math.ceil(frame_len / chunk_size) <= MAX_CHUNKS

    with pytest.raises(ValueError):
        _resolve_send_chunk_size(0)
    with pytest.raises(ValueError):
        _resolve_send_chunk_size(MAX_WIRE_FRAME_BYTES + 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame_len",
    [
        33 * 1024 * 1024,
        MAX_WIRE_FRAME_BYTES,
    ],
)
async def test_relay_client_send_frame_transmits_33mib_and_68mib_frames(
    frame_len: int,
) -> None:
    """`RelayClient.send_frame()` chunks and transmits valid 33 MiB and 68 MiB frames."""
    sender = RelayClient()
    receiver = RelayClient()
    fake_ws = _FakeSendWebSocket(sender, receiver)

    sender._running = True
    sender._node_id = "node-sender"
    sender._send_lock = asyncio.Lock()
    sender._ws = fake_ws  # type: ignore[assignment]

    frame = (b"SHRD\x01\x02\x03\x04" * (frame_len // 8 + 1))[:frame_len]
    rtt_ms = await sender.send_frame("node-receiver", frame, ack_timeout=10.0)

    assert rtt_ms >= 0.0
    chunk_count = len(fake_ws.sent_envelopes_chunk_sizes)
    assert 1 <= chunk_count <= MAX_CHUNKS
    assert all(count == chunk_count for count in fake_ws.sent_chunk_counts)
    assert all(size <= MAX_DATA_CHUNK_BYTES for size in fake_ws.sent_envelopes_chunk_sizes)
    assert len(fake_ws.reassembled_frames) == 1
    assert len(fake_ws.reassembled_frames[0]) == frame_len
    assert fake_ws.reassembled_frames[0] == frame


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 403])
async def test_relay_client_auth_failure_allows_one_immediate_retry_then_exponential_backoff(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    """Persistent 401/403 with mutating token allows 1 immediate retry then exponential backoff."""
    monkeypatch.setenv("SHARDAI_RELAY_ALLOW_INSECURE_LOCAL", "true")

    client = RelayClient()
    seen_tokens: list[str] = []
    refresh_count = 0

    class _RejectingConnect:
        def __init__(self, _url: str, **kwargs: Any) -> None:
            auth = kwargs.get("additional_headers", {}).get("Authorization", "")
            seen_tokens.append(auth)

        async def __aenter__(self) -> Any:
            raise InvalidStatus(
                WsHttpResponse(status_code, "Rejected", Headers(), b"auth rejected")
            )

        async def __aexit__(self, *_args: Any) -> None:
            return None

    async def _mutating_auth_refresh() -> None:
        nonlocal refresh_count
        refresh_count += 1
        client.update_credentials(
            "ws://127.0.0.1:8765/relay/room-1",
            f"refreshed-token-{refresh_count}",
        )

    monkeypatch.setattr(ws_client, "connect", _RejectingConnect)
    recorded_waits, real_wait_for = _install_fast_backoff_wait_for(
        monkeypatch, client, stop_after_waits=4
    )

    await client.start(
        url="ws://127.0.0.1:8765/relay/room-1",
        token="initial-token",
        node_id="node-a",
        on_frame=lambda _b, _s: asyncio.sleep(0),
        allowed_host="127.0.0.1",
        on_auth_failure=_mutating_auth_refresh,
    )
    if client._runner_task is not None:
        await real_wait_for(client._runner_task, timeout=2.0)
    await client.stop()

    # Attempt 1 fails -> immediate retry (attempt 2).
    # Attempts 2..5 fail -> 4 backoff sleeps: 1.0, 2.0, 4.0, 8.0.
    assert seen_tokens == [
        "Bearer initial-token",
        "Bearer refreshed-token-1",
        "Bearer refreshed-token-2",
        "Bearer refreshed-token-3",
        "Bearer refreshed-token-4",
    ]
    assert recorded_waits == [
        RELAY_RECONNECT_INITIAL_SECONDS,
        min(RELAY_RECONNECT_MAX_SECONDS, RELAY_RECONNECT_INITIAL_SECONDS * 2.0),
        min(RELAY_RECONNECT_MAX_SECONDS, RELAY_RECONNECT_INITIAL_SECONDS * 4.0),
        min(RELAY_RECONNECT_MAX_SECONDS, RELAY_RECONNECT_INITIAL_SECONDS * 8.0),
    ]


@pytest.mark.asyncio
async def test_relay_client_resets_auth_retry_budget_only_after_open_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a connection opens successfully, both backoff and the immediate auth retry reset."""
    monkeypatch.setenv("SHARDAI_RELAY_ALLOW_INSECURE_LOCAL", "true")

    client = RelayClient()
    attempt = 0

    class _FakeOpenWs:
        state = State.OPEN
        close_code = 1000

        def __init__(self) -> None:
            self._yielded_frame = False

        def __aiter__(self) -> _FakeOpenWs:
            return self

        async def __anext__(self) -> bytes:
            if not self._yielded_frame:
                self._yielded_frame = True
                return encode_envelope(
                    kind=RelayPacketKind.PONG,
                    msg_id=b"\x01" * 16,
                    src="relay",
                    dst="node-a",
                )
            raise StopAsyncIteration

        async def close(self) -> None:
            self.state = State.CLOSED

    class _ScriptedConnect:
        def __init__(self, _url: str, **_kwargs: Any) -> None:
            nonlocal attempt
            attempt += 1
            self._attempt = attempt

        async def __aenter__(self) -> _FakeOpenWs:
            # 1: 401 -> immediate retry
            # 2: 401 -> backoff wait #1 (1.0s)
            # 3: 401 -> backoff wait #2 (2.0s)
            # 4: open & close cleanly -> resets immediate retry budget & backoff, wait #3 (1.0s -> 2.0s)
            # 5: 401 -> fresh immediate retry allowed
            # 6: 401 -> backoff wait #4 (2.0s, vs 4.0s+ if not reset), then stop
            if self._attempt in (1, 2, 3, 5, 6):
                raise InvalidStatus(
                    WsHttpResponse(401, "Unauthorized", Headers(), b"bad token")
                )
            return _FakeOpenWs()

        async def __aexit__(self, *_args: Any) -> None:
            return None

    refresh_seq = 0

    async def _refresh_token() -> None:
        nonlocal refresh_seq
        refresh_seq += 1
        client.update_credentials(
            "ws://127.0.0.1:8765/relay/room-1",
            f"tok-{refresh_seq}",
        )

    monkeypatch.setattr(ws_client, "connect", _ScriptedConnect)
    recorded_waits, real_wait_for = _install_fast_backoff_wait_for(
        monkeypatch, client, stop_after_waits=4
    )

    await client.start(
        url="ws://127.0.0.1:8765/relay/room-1",
        token="tok-0",
        node_id="node-a",
        on_frame=lambda _b, _s: asyncio.sleep(0),
        allowed_host="127.0.0.1",
        on_auth_failure=_refresh_token,
    )
    if client._runner_task is not None:
        await real_wait_for(client._runner_task, timeout=2.0)
    await client.stop()

    assert attempt == 6
    assert recorded_waits == [1.0, 2.0, 1.0, 2.0]


def test_compute_rotation_window_scales_proportionally_for_short_and_long_ttls() -> None:
    """Rotation lead uses 90s for long TTLs and scales proportionally for short TTLs."""
    now = 1_700_000_000.0
    rotate_long, hard_long = _compute_rotation_window(now + 600.0, now)
    assert rotate_long == pytest.approx(now + 600.0 - RELAY_TOKEN_ROTATE_LEAD_SECONDS)
    assert hard_long == pytest.approx(now + 600.0 - 1.0)

    rotate_short, hard_short = _compute_rotation_window(now + 0.8, now)
    assert rotate_short == pytest.approx(now + 0.6)
    assert hard_short == pytest.approx(now + 0.7)


@pytest.mark.asyncio
async def test_relay_client_proactive_rotation_before_expiry_with_zero_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active WS rotates proactively before `expires_at` with zero backoff and preserves retry budget."""
    monkeypatch.setenv("SHARDAI_RELAY_ALLOW_INSECURE_LOCAL", "true")

    client = RelayClient()
    seen_tokens: list[str] = []
    rotated_event = asyncio.Event()
    refresh_calls = 0

    class _ManagedWs:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.state = State.OPEN
            self.close_code: int | None = None
            self._closed_event = asyncio.Event()

        def __aiter__(self) -> _ManagedWs:
            return self

        async def __anext__(self) -> bytes:
            await self._closed_event.wait()
            raise StopAsyncIteration

        async def close(self) -> None:
            self.state = State.CLOSED
            self.close_code = 1000
            self._closed_event.set()

    ws_instances: list[_ManagedWs] = []

    class _Connect:
        def __init__(self, _url: str, **kwargs: Any) -> None:
            auth = kwargs.get("additional_headers", {}).get("Authorization", "")
            seen_tokens.append(auth)
            self._ws = _ManagedWs(len(seen_tokens))
            ws_instances.append(self._ws)

        async def __aenter__(self) -> _ManagedWs:
            if len(seen_tokens) >= 2:
                rotated_event.set()
            return self._ws

        async def __aexit__(self, *_args: Any) -> None:
            return None

    async def _refresh_on_due() -> None:
        nonlocal refresh_calls
        refresh_calls += 1
        client.update_credentials(
            "ws://127.0.0.1:8765/relay/room-1",
            "rotated-token-2",
            expires_at=time.time() + 60.0,
        )

    monkeypatch.setattr(ws_client, "connect", _Connect)
    recorded_waits, real_wait_for = _install_fast_backoff_wait_for(
        monkeypatch, client, stop_after_waits=1
    )

    await client.start(
        url="ws://127.0.0.1:8765/relay/room-1",
        token="initial-token-1",
        node_id="node-a",
        on_frame=lambda _b, _s: asyncio.sleep(0),
        allowed_host="127.0.0.1",
        on_auth_failure=_refresh_on_due,
        expires_at=time.time() + 0.35,
    )
    await real_wait_for(rotated_event.wait(), timeout=2.0)
    await client.stop()

    assert seen_tokens == ["Bearer initial-token-1", "Bearer rotated-token-2"]
    assert refresh_calls == 1
    assert recorded_waits == []
    assert ws_instances[0].state == State.CLOSED


@pytest.mark.asyncio
async def test_relay_client_proactive_rotation_waits_for_inflight_ack_then_rotates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Proactive rotation waits for pending ACKs to drain before closing the active WS."""
    monkeypatch.setenv("SHARDAI_RELAY_ALLOW_INSECURE_LOCAL", "true")

    client = RelayClient()
    seen_tokens: list[str] = []
    rotated_event = asyncio.Event()
    sent_msg_ids: list[bytes] = []
    first_ws_closed = False

    class _AckingWs:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.state = State.OPEN
            self.close_code: int | None = None
            self._closed_event = asyncio.Event()

        async def send(self, payload: bytes) -> None:
            env = decode_envelope(payload)
            if env.kind == RelayPacketKind.DATA:
                sent_msg_ids.append(env.msg_id)

        def __aiter__(self) -> _AckingWs:
            return self

        async def __anext__(self) -> bytes:
            await self._closed_event.wait()
            raise StopAsyncIteration

        async def close(self) -> None:
            nonlocal first_ws_closed
            if self.idx == 1:
                first_ws_closed = True
            self.state = State.CLOSED
            self.close_code = 1000
            self._closed_event.set()

    class _Connect:
        def __init__(self, _url: str, **kwargs: Any) -> None:
            auth = kwargs.get("additional_headers", {}).get("Authorization", "")
            seen_tokens.append(auth)
            self._ws = _AckingWs(len(seen_tokens))

        async def __aenter__(self) -> _AckingWs:
            if len(seen_tokens) >= 2:
                rotated_event.set()
            return self._ws

        async def __aexit__(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr(ws_client, "connect", _Connect)

    await client.start(
        url="ws://127.0.0.1:8765/relay/room-1",
        token="tok-1",
        node_id="node-a",
        on_frame=lambda _b, _s: asyncio.sleep(0),
        allowed_host="127.0.0.1",
        expires_at=time.time() + 0.4,
    )
    assert await client.wait_until_connected(timeout=1.0)

    # Start an in-flight frame send before the rotation window opens (at ~0.3s).
    send_task = asyncio.create_task(client.send_frame("node-b", b"hello-ack", ack_timeout=2.0))
    while not sent_msg_ids:
        await asyncio.sleep(0.005)

    # Pre-supply a fresh token before rotation window opens; rotation must wait for ACK.
    client.update_credentials(
        "ws://127.0.0.1:8765/relay/room-1",
        "tok-2",
        expires_at=time.time() + 60.0,
    )
    # Wait into the rotation window (rotate_at ~= 0.30s, hard_deadline ~= 0.35s).
    await asyncio.sleep(0.31)
    assert not first_ws_closed
    assert not send_task.done()

    # Deliver the ACK so the pending send completes cleanly before hard_deadline.
    ack_env = decode_envelope(
        encode_envelope(
            kind=RelayPacketKind.ACK,
            msg_id=sent_msg_ids[0],
            src="node-b",
            dst="node-a",
        )
    )
    await client._handle_incoming_envelope(ack_env)
    rtt_ms = await send_task
    assert rtt_ms >= 0.0

    await asyncio.wait_for(rotated_event.wait(), timeout=2.0)
    await client.stop()

    assert seen_tokens == ["Bearer tok-1", "Bearer tok-2"]


@pytest.mark.asyncio
async def test_relay_client_update_credentials_rotates_immediately_when_in_window_and_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`update_credentials` with a new token rotates immediately when active WS is in window and idle."""
    monkeypatch.setenv("SHARDAI_RELAY_ALLOW_INSECURE_LOCAL", "true")

    client = RelayClient()
    seen_tokens: list[str] = []
    rotated_event = asyncio.Event()

    class _IdleWs:
        def __init__(self) -> None:
            self.state = State.OPEN
            self.close_code: int | None = None
            self._closed_event = asyncio.Event()

        def __aiter__(self) -> _IdleWs:
            return self

        async def __anext__(self) -> bytes:
            await self._closed_event.wait()
            raise StopAsyncIteration

        async def close(self) -> None:
            self.state = State.CLOSED
            self.close_code = 1000
            self._closed_event.set()

    class _Connect:
        def __init__(self, _url: str, **kwargs: Any) -> None:
            auth = kwargs.get("additional_headers", {}).get("Authorization", "")
            seen_tokens.append(auth)
            self._ws = _IdleWs()

        async def __aenter__(self) -> _IdleWs:
            if len(seen_tokens) >= 2:
                rotated_event.set()
            return self._ws

        async def __aexit__(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr(ws_client, "connect", _Connect)
    recorded_waits, real_wait_for = _install_fast_backoff_wait_for(
        monkeypatch, client, stop_after_waits=1
    )

    # Start with a long enough TTL so the rotation loop sleeps initially, then simulate
    # entering the rotation window by updating `_active_ws_expires_at` right inside its window.
    await client.start(
        url="ws://127.0.0.1:8765/relay/room-1",
        token="tok-1",
        node_id="node-a",
        on_frame=lambda _b, _s: asyncio.sleep(0),
        allowed_host="127.0.0.1",
        expires_at=time.time() + 20.0,
    )
    assert await client.wait_until_connected(timeout=1.0)
    client._active_ws_connected_wall_at = time.time() - 100.0
    client._active_ws_expires_at = time.time() + 10.0  # lead=27.5s -> already in rotation window

    client.update_credentials(
        "ws://127.0.0.1:8765/relay/room-1",
        "tok-2",
        expires_at=time.time() + 60.0,
    )
    await real_wait_for(rotated_event.wait(), timeout=2.0)
    await client.stop()

    assert seen_tokens == ["Bearer tok-1", "Bearer tok-2"]
    assert recorded_waits == []


@pytest.mark.asyncio
async def test_relay_client_resets_4401_immediate_retry_after_healthy_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connection staying open >= 5.0s before closing 4401 resets the immediate retry budget."""
    monkeypatch.setenv("SHARDAI_RELAY_ALLOW_INSECURE_LOCAL", "true")

    client = RelayClient()
    seen_tokens: list[str] = []
    attempt = 0
    fake_monotonic_value = 100.0
    refresh_seq = 0

    def _fake_monotonic() -> float:
        return fake_monotonic_value

    class _ScriptedWs:
        def __init__(self, idx: int) -> None:
            self._idx = idx
            self.state = State.OPEN
            self.close_code = RELAY_CLOSE_CODE_TOKEN_EXPIRED

        def __aiter__(self) -> _ScriptedWs:
            return self

        async def __anext__(self) -> bytes:
            nonlocal fake_monotonic_value
            if self._idx == 3:
                # Simulate >= 5.0s healthy uptime before 4401 expiry close.
                fake_monotonic_value += 6.0
            raise ConnectionClosed(
                Close(RELAY_CLOSE_CODE_TOKEN_EXPIRED, "Token expired"),
                None,
            )

        async def close(self) -> None:
            self.state = State.CLOSED

    class _Connect:
        def __init__(self, _url: str, **kwargs: Any) -> None:
            nonlocal attempt
            attempt += 1
            self._attempt = attempt
            seen_tokens.append(kwargs.get("additional_headers", {}).get("Authorization", ""))

        async def __aenter__(self) -> _ScriptedWs:
            return _ScriptedWs(self._attempt)

        async def __aexit__(self, *_args: Any) -> None:
            return None

    async def _refresh() -> None:
        nonlocal refresh_seq
        refresh_seq += 1
        client.update_credentials(
            "ws://127.0.0.1:8765/relay/room-1",
            f"tok-{refresh_seq}",
        )

    monkeypatch.setattr(relay_client_mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(ws_client, "connect", _Connect)
    recorded_waits, real_wait_for = _install_fast_backoff_wait_for(
        monkeypatch, client, stop_after_waits=2
    )

    # 1: instant 4401 -> immediate retry
    # 2: instant 4401 -> backoff wait #1 (1.0s)
    # 3: healthy >= 5.0s then 4401 -> resets immediate retry & backoff -> immediate retry!
    # 4: instant 4401 -> backoff wait #2 (1.0s), stop
    await client.start(
        url="ws://127.0.0.1:8765/relay/room-1",
        token="tok-0",
        node_id="node-a",
        on_frame=lambda _b, _s: asyncio.sleep(0),
        allowed_host="127.0.0.1",
        on_auth_failure=_refresh,
    )
    if client._runner_task is not None:
        await real_wait_for(client._runner_task, timeout=2.0)
    await client.stop()

    assert attempt == 4
    assert seen_tokens == [
        "Bearer tok-0",
        "Bearer tok-1",
        "Bearer tok-2",
        "Bearer tok-3",
    ]
    assert recorded_waits == [1.0, 1.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery_mode", ["exception", "clean_close_code"])
async def test_relay_client_post_upgrade_4401_recovery_and_single_immediate_retry_guard(
    monkeypatch: pytest.MonkeyPatch,
    delivery_mode: str,
) -> None:
    """Post-upgrade 4401 triggers refresh + 1 immediate retry, then exponential backoff on repeat 4401."""
    monkeypatch.setenv("SHARDAI_RELAY_ALLOW_INSECURE_LOCAL", "true")

    client = RelayClient()
    seen_tokens: list[str] = []
    refresh_seq = 0

    class _Close4401Ws:
        state = State.OPEN
        close_code = RELAY_CLOSE_CODE_TOKEN_EXPIRED

        def __aiter__(self) -> _Close4401Ws:
            return self

        async def __anext__(self) -> bytes:
            if delivery_mode == "exception":
                raise ConnectionClosed(
                    Close(RELAY_CLOSE_CODE_TOKEN_EXPIRED, "Token expired"),
                    None,
                )
            raise StopAsyncIteration

        async def close(self) -> None:
            self.state = State.CLOSED

    class _Connect:
        def __init__(self, _url: str, **kwargs: Any) -> None:
            auth = kwargs.get("additional_headers", {}).get("Authorization", "")
            seen_tokens.append(auth)

        async def __aenter__(self) -> _Close4401Ws:
            return _Close4401Ws()

        async def __aexit__(self, *_args: Any) -> None:
            return None

    async def _refresh() -> None:
        nonlocal refresh_seq
        refresh_seq += 1
        client.update_credentials(
            "ws://127.0.0.1:8765/relay/room-1",
            f"fresh-{refresh_seq}",
        )

    monkeypatch.setattr(ws_client, "connect", _Connect)
    recorded_waits, real_wait_for = _install_fast_backoff_wait_for(
        monkeypatch, client, stop_after_waits=4
    )

    await client.start(
        url="ws://127.0.0.1:8765/relay/room-1",
        token="expired-0",
        node_id="node-a",
        on_frame=lambda _b, _s: asyncio.sleep(0),
        allowed_host="127.0.0.1",
        on_auth_failure=_refresh,
    )
    if client._runner_task is not None:
        await real_wait_for(client._runner_task, timeout=2.0)
    await client.stop()

    # Attempt 1 fails 4401 immediately after upgrade -> 1 immediate retry (attempt 2).
    # Immediate close does NOT reset auth_immediate_retry_used, so attempts 2..5 back off:
    # 1.0, 2.0, 4.0, 8.0.
    assert seen_tokens == [
        "Bearer expired-0",
        "Bearer fresh-1",
        "Bearer fresh-2",
        "Bearer fresh-3",
        "Bearer fresh-4",
    ]
    assert recorded_waits == [
        RELAY_RECONNECT_INITIAL_SECONDS,
        min(RELAY_RECONNECT_MAX_SECONDS, RELAY_RECONNECT_INITIAL_SECONDS * 2.0),
        min(RELAY_RECONNECT_MAX_SECONDS, RELAY_RECONNECT_INITIAL_SECONDS * 4.0),
        min(RELAY_RECONNECT_MAX_SECONDS, RELAY_RECONNECT_INITIAL_SECONDS * 8.0),
    ]


@pytest.mark.asyncio
async def test_apply_tracker_assignment_network_info_passes_relay_expires_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_apply_tracker_assignment_network_info` forwards `relay_expires_at` to start and update."""
    runtime = main_module.LocalNodeRuntime()
    start_calls: list[dict[str, Any]] = []
    update_calls: list[dict[str, Any]] = []

    async def _fake_start(**kwargs: Any) -> None:
        start_calls.append(kwargs)
        runtime.relay_client._running = True

    def _fake_update(url: str, token: str, expires_at: float | None = None) -> None:
        update_calls.append({"url": url, "token": token, "expires_at": expires_at})

    monkeypatch.setattr(runtime.relay_client, "start", _fake_start)
    monkeypatch.setattr(runtime.relay_client, "update_credentials", _fake_update)

    first = AnnounceAssignment(
        assigned_start_layer=0,
        assigned_end_layer=15,
        role=PeerRole.PRIMARY,
        peers=[],
        relay_url="wss://network.shardai.online/relay/public",
        relay_token="tok-1",
        relay_expires_at=1800000100.0,
    )
    await runtime._apply_tracker_assignment_network_info(first, "node-a")

    second = AnnounceAssignment(
        assigned_start_layer=0,
        assigned_end_layer=15,
        role=PeerRole.PRIMARY,
        peers=[],
        relay_url="wss://network.shardai.online/relay/public",
        relay_token="tok-2",
        relay_expires_at=1800000700.0,
    )
    await runtime._apply_tracker_assignment_network_info(second, "node-a")

    assert len(start_calls) == 1
    assert start_calls[0]["expires_at"] == 1800000100.0
    assert update_calls == [
        {
            "url": "wss://network.shardai.online/relay/public",
            "token": "tok-2",
            "expires_at": 1800000700.0,
        }
    ]
