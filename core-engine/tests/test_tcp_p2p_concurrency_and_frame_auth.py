"""Tests for Issue #101: TCP P2P concurrency bounds, pre-read IP auth, and frame sender checks."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any
import uuid

import pytest

from main import LocalNodeRuntime
from p2p.serializer import (
    DecodedTokenFrame,
    InferenceErrorFrame,
    InferenceHeartbeatFrame,
    serialize_decoded_token,
    serialize_inference_error,
    serialize_inference_heartbeat,
)
from p2p.transport import (
    FRAME_LEN_STRUCT,
    MAX_CONCURRENT_INCOMING_TCP_STREAMS,
    MAX_WIRE_FRAME_BYTES,
    NACK_BYTE,
    current_quic_peer_id,
    current_relay_source,
    current_tcp_peer_ip,
    handle_incoming_p2p_stream,
    receive_activations,
    send_activations,
)
from shard_engine.schemas import NetworkMode, NodeState, PeerNodeInfo, PeerRole
from tests._mock_runner import make_mock_runner


@contextmanager
def _bind_transport_ctx(mode: str, identity: str):
    if mode == "tcp":
        tok = current_tcp_peer_ip.set(identity)
        try:
            yield
        finally:
            current_tcp_peer_ip.reset(tok)
    elif mode == "relay":
        tok = current_relay_source.set(identity)
        try:
            yield
        finally:
            current_relay_source.reset(tok)
    elif mode == "quic":
        tok = current_quic_peer_id.set(identity)
        try:
            yield
        finally:
            current_quic_peer_id.reset(tok)
    else:
        raise ValueError(f"Unknown transport mode: {mode}")


@pytest.mark.asyncio
async def test_unauthorized_tcp_ip_rejected_before_reading_68mb_frame() -> None:
    """`handle_incoming_p2p_stream` must NACK and close before reading even the 4-byte header."""
    read_calls: list[int] = []

    class _SpyReader:
        async def readexactly(self, n: int) -> bytes:
            read_calls.append(n)
            if n == FRAME_LEN_STRUCT.size:
                return FRAME_LEN_STRUCT.pack(MAX_WIRE_FRAME_BYTES)
            raise AssertionError("Should never read 68 MiB payload from unauthorized peer")

    class _SpyWriter:
        def __init__(self) -> None:
            self.written = bytearray()
            self.closed = False
            self.drained = False
            self.waited_closed = False

        def get_extra_info(self, name: str, default: Any = None) -> Any:
            if name == "peername":
                return ("203.0.113.99", 54321)
            if name == "socket":
                return None
            return default

        def is_closing(self) -> bool:
            return self.closed

        def write(self, data: bytes) -> None:
            self.written.extend(data)

        async def drain(self) -> None:
            self.drained = True

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            self.waited_closed = True

    reader = _SpyReader()
    writer = _SpyWriter()
    called_handler = False

    async def _on_act(_frame: Any) -> None:
        nonlocal called_handler
        called_handler = True

    seen_ips: list[str | None] = []

    def _reject_ip(ip: str | None) -> bool:
        seen_ips.append(ip)
        return False

    await handle_incoming_p2p_stream(
        reader=reader,  # type: ignore[arg-type]
        writer=writer,  # type: ignore[arg-type]
        on_activation_frame=_on_act,
        authorize_peer_ip=_reject_ip,
    )

    assert seen_ips == ["203.0.113.99"]
    assert read_calls == []
    assert bytes(writer.written) == NACK_BYTE
    assert writer.drained is True
    assert writer.closed is True
    assert writer.waited_closed is True
    assert called_handler is False


@pytest.mark.asyncio
async def test_live_tcp_listener_rejects_unauthorized_ip_before_68mb_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live `start_p2p_listener` rejects unauthorized TCP peers immediately before 68 MiB read."""
    monkeypatch.setenv("SHARDAI_P2P_BIND_HOST", "127.0.0.1")
    node = LocalNodeRuntime()
    node.state = NodeState.RUNNING
    node.peers = [
        PeerNodeInfo(
            peer_id="remote-peer",
            ip_address="198.51.100.10",
            port=49152,
            shard_layer_start=0,
            shard_layer_end=31,
            role=PeerRole.PRIMARY,
        )
    ]

    try:
        port = await node.start_p2p_listener(0, network_mode=NetworkMode.LAN)
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            # Send only the 4-byte length prefix declaring 68 MiB; server must reject immediately.
            writer.write(FRAME_LEN_STRUCT.pack(MAX_WIRE_FRAME_BYTES))
            await writer.drain()
            reply = await asyncio.wait_for(reader.readexactly(1), timeout=1.5)
            assert reply == NACK_BYTE
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await node.stop_p2p_listener()


def test_is_authorized_tcp_peer_ip_state_and_loopback_parity() -> None:
    """`_is_authorized_tcp_peer_ip` enforces RUNNING state and IPv4/IPv6 loopback parity."""
    node = LocalNodeRuntime()
    node.peers = [
        PeerNodeInfo(
            peer_id="v6-loopback-peer",
            ip_address="::1",
            port=49152,
            shard_layer_start=0,
            shard_layer_end=15,
            role=PeerRole.PRIMARY,
        )
    ]
    assert node._is_authorized_tcp_peer_ip("127.0.0.1") is False

    node.state = NodeState.RUNNING
    assert node._is_authorized_tcp_peer_ip(None) is False
    assert node._is_authorized_tcp_peer_ip("") is False
    assert node._is_authorized_tcp_peer_ip("127.0.0.1") is True
    assert node._is_authorized_tcp_peer_ip("::1") is True
    assert node._is_authorized_tcp_peer_ip("::ffff:127.0.0.1") is True
    assert node._is_authorized_tcp_peer_ip("198.51.100.20") is False


@pytest.mark.asyncio
async def test_receive_activations_caps_concurrent_streams_and_sheds_stalled() -> None:
    """`receive_activations` bounds concurrency with semaphore and NACKs excess stalled sockets."""
    assert MAX_CONCURRENT_INCOMING_TCP_STREAMS == 64
    received_tokens: list[DecodedTokenFrame] = []

    async def _noop_activation(_frame: Any) -> None:
        return None

    async def _on_token(frame: DecodedTokenFrame) -> None:
        received_tokens.append(frame)

    server = await receive_activations(
        host="127.0.0.1",
        port=0,
        on_activation_frame=_noop_activation,
        on_token_frame=_on_token,
        max_concurrent_streams=2,
    )
    port = int(server.sockets[0].getsockname()[1])

    stalled_writers: list[asyncio.StreamWriter] = []
    try:
        # Hold both semaphore permits with silent stalled TCP clients
        for _ in range(2):
            _r, w = await asyncio.open_connection("127.0.0.1", port)
            stalled_writers.append(w)

        await asyncio.sleep(0.05)

        # 3rd connection must time out acquiring the semaphore (~2.0s), receive NACK, and close
        r3, w3 = await asyncio.open_connection("127.0.0.1", port)
        try:
            nack = await asyncio.wait_for(r3.readexactly(1), timeout=4.0)
            assert nack == NACK_BYTE
        finally:
            w3.close()
            await w3.wait_closed()

        # Release the stalled sockets; semaphore permits must recover so a valid frame succeeds
        for w in stalled_writers:
            w.close()
            await w.wait_closed()
        stalled_writers.clear()

        req_id = str(uuid.uuid4())
        tok_bytes = serialize_decoded_token(
            request_id=req_id,
            step_index=0,
            token_id=7,
            token_text="ok",
            is_eos=True,
        )
        await send_activations("127.0.0.1", tok_bytes, peer_port=port, timeout_seconds=3.0)
        assert len(received_tokens) == 1
        assert received_tokens[0].request_id == req_id
    finally:
        for w in stalled_writers:
            w.close()
            try:
                await w.wait_closed()
            except Exception:
                pass
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_mode", ["tcp", "relay", "quic"])
async def test_head_rejects_middle_and_unknown_peer_decoded_token_injection(
    transport_mode: str,
) -> None:
    """Head node rejects `DecodedTokenFrame` from middle or unknown peers over TCP/Relay/QUIC."""
    head = LocalNodeRuntime()
    head.state = NodeState.RUNNING
    head.shard_layer_start = 0
    head.shard_layer_end = 7
    head.total_layers = 32
    head.model_runner = make_mock_runner(
        shard_layer_start=0, shard_layer_end=7, total_layers=32
    )
    head.peers = [
        PeerNodeInfo(
            peer_id="middle-peer",
            ip_address="198.51.100.11",
            port=49152,
            shard_layer_start=8,
            shard_layer_end=15,
            role=PeerRole.PRIMARY,
        ),
        PeerNodeInfo(
            peer_id="tail-peer",
            ip_address="198.51.100.12",
            port=49152,
            shard_layer_start=16,
            shard_layer_end=31,
            role=PeerRole.PRIMARY,
        ),
    ]

    req_id = str(uuid.uuid4())
    queue: asyncio.Queue[DecodedTokenFrame] = asyncio.Queue(maxsize=16)
    head.pending_token_queues[req_id] = queue
    head.active_request_steps[req_id] = 0

    middle_id = "198.51.100.11" if transport_mode == "tcp" else "middle-peer"
    unknown_id = "203.0.113.77" if transport_mode == "tcp" else "unknown-peer"
    tail_id = "198.51.100.12" if transport_mode == "tcp" else "tail-peer"

    for bad_identity in (middle_id, unknown_id):
        with _bind_transport_ctx(transport_mode, bad_identity):
            with pytest.raises(RuntimeError, match="Rejected"):
                await head.handle_incoming_decoded_token(
                    DecodedTokenFrame(
                        request_id=req_id,
                        step_index=0,
                        token_id=99,
                        token_text="spoof",
                        is_eos=False,
                    )
                )
    assert queue.empty()

    with _bind_transport_ctx(transport_mode, tail_id):
        await head.handle_incoming_decoded_token(
            DecodedTokenFrame(
                request_id=req_id,
                step_index=0,
                token_id=42,
                token_text="legit",
                is_eos=True,
            )
        )
    assert queue.qsize() == 1
    assert queue.get_nowait().token_text == "legit"


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_mode", ["tcp", "relay", "quic"])
async def test_proxy_rejects_non_head_and_unknown_peer_frames_while_allowing_head(
    transport_mode: str,
) -> None:
    """Proxy node rejects token/heartbeat/error from middle/tail/unknown peers; Head succeeds."""
    proxy = LocalNodeRuntime()
    proxy.state = NodeState.RUNNING
    proxy.shard_layer_start = 16
    proxy.shard_layer_end = 31
    proxy.total_layers = 32
    proxy.peers = [
        PeerNodeInfo(
            peer_id="head-peer",
            ip_address="198.51.100.10",
            port=49152,
            shard_layer_start=0,
            shard_layer_end=7,
            role=PeerRole.PRIMARY,
        ),
        PeerNodeInfo(
            peer_id="middle-peer",
            ip_address="198.51.100.11",
            port=49152,
            shard_layer_start=8,
            shard_layer_end=15,
            role=PeerRole.PRIMARY,
        ),
    ]

    req_id = str(uuid.uuid4())
    proxy_queue: asyncio.Queue[
        DecodedTokenFrame | InferenceErrorFrame | InferenceHeartbeatFrame
    ] = asyncio.Queue(maxsize=16)
    proxy.pending_proxy_queues[req_id] = proxy_queue

    middle_id = "198.51.100.11" if transport_mode == "tcp" else "middle-peer"
    unknown_id = "203.0.113.88" if transport_mode == "tcp" else "unknown-peer"
    head_id = "198.51.100.10" if transport_mode == "tcp" else "head-peer"

    for bad_identity in (middle_id, unknown_id):
        with _bind_transport_ctx(transport_mode, bad_identity):
            with pytest.raises(RuntimeError, match="Rejected"):
                await proxy.handle_incoming_decoded_token(
                    DecodedTokenFrame(
                        request_id=req_id,
                        step_index=0,
                        token_id=1,
                        token_text="bad",
                        is_eos=False,
                    )
                )
            with pytest.raises(RuntimeError, match="Rejected"):
                await proxy.handle_incoming_inference_heartbeat(
                    InferenceHeartbeatFrame(
                        request_id=req_id,
                        is_computing=True,
                        progress_index=0,
                    )
                )
            with pytest.raises(RuntimeError, match="Rejected"):
                await proxy.handle_incoming_inference_error(
                    InferenceErrorFrame(
                        request_id=req_id,
                        status_code=500,
                        detail="spoofed error",
                    )
                )
            # Even with unknown request_id, unauthorized/non-Head InferenceErrorFrame is rejected
            with pytest.raises(RuntimeError, match="Rejected"):
                await proxy.handle_incoming_inference_error(
                    InferenceErrorFrame(
                        request_id=str(uuid.uuid4()),
                        status_code=500,
                        detail="spoofed unknown error",
                    )
                )
    assert proxy_queue.empty()

    with _bind_transport_ctx(transport_mode, head_id):
        await proxy.handle_incoming_inference_heartbeat(
            InferenceHeartbeatFrame(
                request_id=req_id,
                is_computing=True,
                progress_index=0,
            )
        )
        await proxy.handle_incoming_decoded_token(
            DecodedTokenFrame(
                request_id=req_id,
                step_index=0,
                token_id=5,
                token_text="hello",
                is_eos=False,
            )
        )
        await proxy.handle_incoming_inference_error(
            InferenceErrorFrame(
                request_id=req_id,
                status_code=503,
                detail="legit upstream error",
            )
        )
    assert proxy_queue.qsize() == 3


@pytest.mark.asyncio
async def test_live_tcp_listener_rejects_middle_node_token_injection_with_nack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live TCP pipeline rejects DecodedTokenFrame from a Middle peer IP with NACK."""
    monkeypatch.setenv("SHARDAI_P2P_BIND_HOST", "127.0.0.1")
    head = LocalNodeRuntime()
    head.state = NodeState.RUNNING
    head.shard_layer_start = 0
    head.shard_layer_end = 7
    head.total_layers = 32
    head.model_runner = make_mock_runner(
        shard_layer_start=0, shard_layer_end=7, total_layers=32
    )
    head.peers = [
        PeerNodeInfo(
            peer_id="middle-only-local",
            ip_address="127.0.0.1",
            port=49555,
            shard_layer_start=8,
            shard_layer_end=15,
            role=PeerRole.PRIMARY,
        )
    ]

    req_id = str(uuid.uuid4())
    queue: asyncio.Queue[DecodedTokenFrame] = asyncio.Queue(maxsize=8)
    head.pending_token_queues[req_id] = queue
    head.active_request_steps[req_id] = 0

    try:
        port = await head.start_p2p_listener(0, network_mode=NetworkMode.LAN)
        tok_bytes = serialize_decoded_token(
            request_id=req_id,
            step_index=0,
            token_id=123,
            token_text="injected",
            is_eos=True,
        )
        with pytest.raises(RuntimeError, match="NACK"):
            await send_activations("127.0.0.1", tok_bytes, peer_port=port, timeout_seconds=2.0)
        assert queue.empty()

        # Same TCP path succeeds once a Tail peer covering layer 31 is registered
        head.peers.append(
            PeerNodeInfo(
                peer_id="tail-local",
                ip_address="127.0.0.1",
                port=49556,
                shard_layer_start=16,
                shard_layer_end=31,
                role=PeerRole.PRIMARY,
            )
        )
        await send_activations("127.0.0.1", tok_bytes, peer_port=port, timeout_seconds=2.0)
        assert queue.qsize() == 1
        assert queue.get_nowait().token_text == "injected"

        # Unused helper import sanity check: serialize_inference_error / heartbeat work too
        _ = serialize_inference_error(req_id, 500, "err")
        _ = serialize_inference_heartbeat(req_id, True, 0)
    finally:
        await head.stop_p2p_listener()
