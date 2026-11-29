"""Async WebSocket Relay Client for NAT-traversed Internet P2P frame delivery.

Connects to the Signaling Tracker relay endpoint using bearer authentication,
splits large P2P binary frames into bounded chunks, reassembles incoming frames,
and dispatches handlers asynchronously to avoid receive-loop deadlocks.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import logging
import math
import os
import time
from urllib.parse import urlparse
import uuid

import websockets.asyncio.client as ws_client
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException
from websockets.protocol import State

from p2p.relay_envelope import (
    MAX_CHUNKS,
    MAX_DATA_CHUNK_BYTES,
    MAX_NACK_REASON_BYTES,
    RelayEnvelope,
    RelayPacketKind,
    decode_envelope,
    encode_envelope,
    split_into_chunks,
    truncate_utf8_bytes,
)
from p2p.transport import MAX_WIRE_FRAME_BYTES, PeerUnreachableError

logger = logging.getLogger("shardai.p2p.relay")

MAX_CONCURRENT_PARTIALS_PER_SOURCE: int = 8
MAX_TRACKED_PARTIAL_SOURCES: int = 256
PARTIAL_MESSAGE_TTL_SECONDS: float = 90.0
# Global byte budget across all in-flight partial reassembly buffers. Must stay at or above
# `MAX_WIRE_FRAME_BYTES` so a single maximum-size frame can always be reassembled.
MAX_TOTAL_PARTIAL_BYTES: int = max(256 * 1024 * 1024, MAX_WIRE_FRAME_BYTES)
PARTIAL_SWEEP_MIN_INTERVAL_SECONDS: float = 1.0
DEFAULT_RELAY_SEND_CHUNK_BYTES: int = 128 * 1024
MAX_CONCURRENT_INCOMING_TASKS: int = 64
RELAY_RECONNECT_INITIAL_SECONDS: float = 1.0
RELAY_RECONNECT_MAX_SECONDS: float = 30.0
RELAY_WS_MAX_SIZE_BYTES: int = 1_100_000
RELAY_WS_PING_INTERVAL_SECONDS: float = 20.0
RELAY_CLOSE_CODE_TOKEN_EXPIRED: int = 4401
RELAY_TOKEN_ROTATE_LEAD_SECONDS: float = 90.0
RELAY_HEALTHY_CONNECTION_SECONDS: float = 5.0
_LOCAL_INSECURE_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost"})


def is_insecure_local_relay_allowed() -> bool:
    """Return True when plaintext `ws://` relay URLs are explicitly enabled for localhost tests."""
    return os.getenv("SHARDAI_RELAY_ALLOW_INSECURE_LOCAL", "").strip().lower() == "true"


def validate_relay_url(url: str, allowed_host: str | None = None) -> str:
    """Validate relay WebSocket URL scheme and host against configured tracker host."""
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Relay URL must not be empty")

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Relay URL is missing a valid hostname: {cleaned!r}")

    if scheme == "wss":
        pass
    elif scheme == "ws":
        if not is_insecure_local_relay_allowed() or host not in _LOCAL_INSECURE_HOSTS:
            raise ValueError(
                "Insecure ws:// relay URLs are rejected unless SHARDAI_RELAY_ALLOW_INSECURE_LOCAL=true "
                "for 127.0.0.1 or localhost"
            )
    else:
        raise ValueError(f"Unsupported relay URL scheme {parsed.scheme!r}; expected wss://")

    if allowed_host is not None:
        expected_host = allowed_host.strip().lower()
        if not expected_host or host != expected_host:
            raise ValueError(
                f"Relay URL host {host!r} does not match configured tracker host {expected_host!r}"
            )

    return cleaned


def _resolve_send_chunk_size(frame_len: int) -> int:
    """Return a DATA chunk size that splits `frame_len` within `MAX_CHUNKS`."""
    if frame_len <= 0:
        raise ValueError("Cannot split an empty frame into relay chunks")
    if frame_len > MAX_WIRE_FRAME_BYTES:
        raise ValueError(
            f"Frame size {frame_len} exceeds MAX_WIRE_FRAME_BYTES ({MAX_WIRE_FRAME_BYTES})"
        )
    if frame_len <= DEFAULT_RELAY_SEND_CHUNK_BYTES * MAX_CHUNKS:
        return DEFAULT_RELAY_SEND_CHUNK_BYTES
    return max(
        DEFAULT_RELAY_SEND_CHUNK_BYTES,
        min(MAX_DATA_CHUNK_BYTES, math.ceil(frame_len / MAX_CHUNKS)),
    )


def _normalize_expires_at(expires_at: float | None) -> float | None:
    """Return a positive finite Unix epoch timestamp in seconds, or None."""
    if expires_at is None or isinstance(expires_at, bool):
        return None
    if not isinstance(expires_at, (int, float)):
        return None
    parsed = float(expires_at)
    if not math.isfinite(parsed) or parsed <= 0.0:
        return None
    return parsed


def _compute_rotation_window(
    expires_at: float,
    reference_wall_time: float,
) -> tuple[float, float]:
    """Return `(rotate_at, hard_deadline)` Unix timestamps for a relay token TTL."""
    ttl = max(0.0, expires_at - reference_wall_time)
    lead = min(RELAY_TOKEN_ROTATE_LEAD_SECONDS, max(0.0, ttl * 0.25))
    rotate_at = expires_at - lead
    hard_margin = min(1.0, max(0.0, lead * 0.5))
    hard_deadline = expires_at - hard_margin
    return rotate_at, hard_deadline


def _is_token_expired_close_exc(exc: BaseException) -> bool:
    """Return True if `exc` represents a close with code `RELAY_CLOSE_CODE_TOKEN_EXPIRED`."""
    if not isinstance(exc, ConnectionClosed):
        return False
    rcvd = getattr(exc, "rcvd", None)
    return (
        getattr(rcvd, "code", None) == RELAY_CLOSE_CODE_TOKEN_EXPIRED
        or getattr(exc, "code", None) == RELAY_CLOSE_CODE_TOKEN_EXPIRED
    )


class _RelayNoRouteError(RuntimeError):
    """Raised when the relay server reports the destination peer is not currently connected."""


@dataclass(slots=True)
class _PartialMessageBuffer:
    """Tracks chunks for a single multi-chunk `(src, msg_id)` relay transfer."""

    chunk_count: int
    created_at: float
    chunks: dict[int, bytes] = field(default_factory=dict)
    total_bytes: int = 0


class RelayClient:
    """Persistent WebSocket relay client with chunking, ACK/NACK, and reconnect backoff."""

    def __init__(self) -> None:
        self._url: str | None = None
        self._token: str | None = None
        self._token_expires_at: float | None = None
        self._node_id: str | None = None
        self._allowed_host: str | None = None
        self._on_frame: Callable[[bytes, str], Awaitable[None]] | None = None
        self._on_auth_failure: Callable[[], Awaitable[None]] | None = None

        self._ws: ws_client.ClientConnection | None = None
        self._active_ws_token: str | None = None
        self._active_ws_expires_at: float | None = None
        self._active_ws_connected_wall_at: float | None = None
        self._proactive_rotation_requested: bool = False
        self._runner_task: asyncio.Task[None] | None = None
        self._rotation_task: asyncio.Task[None] | None = None
        self._rotation_wake_event: asyncio.Event | None = None
        self._acks_drained_event: asyncio.Event | None = None
        self._stop_event: asyncio.Event | None = None
        self._initial_connect_event: asyncio.Event | None = None
        self._connected_event: asyncio.Event | None = None
        self._send_lock: asyncio.Lock | None = None
        self._running: bool = False

        self._pending_acks: dict[bytes, asyncio.Future[None]] = {}
        self._partials: dict[str, dict[bytes, _PartialMessageBuffer]] = {}
        self._partial_total_bytes: int = 0
        self._sweeper_task: asyncio.Task[None] | None = None
        self._incoming_tasks: set[asyncio.Task[None]] = set()

    @property
    def is_started(self) -> bool:
        """Return True if the relay client lifecycle has been started."""
        return self._running

    @property
    def is_connected(self) -> bool:
        """Return True when the WebSocket relay link is currently open."""
        return (
            self._running
            and self._ws is not None
            and self._ws.state == State.OPEN
        )

    async def wait_until_connected(self, timeout: float = 5.0) -> bool:
        """Wait up to `timeout` seconds for the relay WebSocket connection to open."""
        if self.is_connected:
            return True
        if not self._running or self._connected_event is None:
            return False
        stop_event = self._stop_event
        connected_event = self._connected_event
        if stop_event is None:
            try:
                await asyncio.wait_for(connected_event.wait(), timeout=max(0.0, timeout))
            except asyncio.TimeoutError:
                return self.is_connected
            return self.is_connected

        wait_conn = asyncio.create_task(connected_event.wait())
        wait_stop = asyncio.create_task(stop_event.wait())
        try:
            await asyncio.wait(
                {wait_conn, wait_stop},
                timeout=max(0.0, timeout),
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in (wait_conn, wait_stop):
                if not task.done():
                    task.cancel()
            await asyncio.gather(wait_conn, wait_stop, return_exceptions=True)
        return self.is_connected

    async def start(
        self,
        url: str,
        token: str,
        node_id: str,
        on_frame: Callable[[bytes, str], Awaitable[None]],
        allowed_host: str | None = None,
        on_auth_failure: Callable[[], Awaitable[None]] | None = None,
        expires_at: float | None = None,
    ) -> None:
        """Start the relay client and wait briefly for the initial WebSocket handshake."""
        validated_url = validate_relay_url(url, allowed_host=allowed_host)
        cleaned_token = token.strip()
        if not cleaned_token:
            raise ValueError("Relay token must not be empty")
        cleaned_node_id = node_id.strip()
        if not cleaned_node_id:
            raise ValueError("Relay node_id must not be empty")

        if self._running:
            same_identity = (
                self._node_id == cleaned_node_id
                and self._allowed_host == (allowed_host.strip().lower() if allowed_host else None)
            )
            if same_identity:
                self._on_frame = on_frame
                if on_auth_failure is not None:
                    self._on_auth_failure = on_auth_failure
                self.update_credentials(validated_url, cleaned_token, expires_at=expires_at)
                if self._sweeper_task is None or self._sweeper_task.done():
                    self._sweeper_task = asyncio.create_task(self._partial_sweeper_loop())
                return
            await self.stop()

        self._url = validated_url
        self._token = cleaned_token
        self._token_expires_at = _normalize_expires_at(expires_at)
        self._active_ws_token = None
        self._active_ws_expires_at = None
        self._active_ws_connected_wall_at = None
        self._proactive_rotation_requested = False
        self._node_id = cleaned_node_id
        self._allowed_host = allowed_host.strip().lower() if allowed_host else None
        self._on_frame = on_frame
        self._on_auth_failure = on_auth_failure
        self._stop_event = asyncio.Event()
        self._rotation_wake_event = asyncio.Event()
        self._acks_drained_event = asyncio.Event()
        self._acks_drained_event.set()
        self._initial_connect_event = asyncio.Event()
        self._connected_event = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._running = True
        self._runner_task = asyncio.create_task(self._connection_loop())
        self._sweeper_task = asyncio.create_task(self._partial_sweeper_loop())

        try:
            await asyncio.wait_for(self._initial_connect_event.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            # Connection continues retrying in the background without blocking node startup.
            pass

    def update_credentials(
        self,
        url: str,
        token: str,
        expires_at: float | None = None,
    ) -> None:
        """Update the active relay URL and bearer token for current or future reconnects."""
        validated_url = validate_relay_url(url, allowed_host=self._allowed_host)
        cleaned_token = token.strip()
        if not cleaned_token:
            raise ValueError("Relay token must not be empty")

        url_changed = self._url is not None and self._url != validated_url
        self._url = validated_url
        self._token = cleaned_token
        self._token_expires_at = _normalize_expires_at(expires_at)
        if self._rotation_wake_event is not None:
            self._rotation_wake_event.set()

        ws = self._ws
        if ws is not None and ws.state == State.OPEN:
            if url_changed:
                # Force immediate reconnect to the updated URL without logging credentials.
                asyncio.create_task(self._close_active_ws())
            elif (
                self._active_ws_expires_at is not None
                and self._active_ws_token is not None
                and cleaned_token != self._active_ws_token
                and not self._pending_acks
            ):
                ref_wall = (
                    self._active_ws_connected_wall_at
                    if self._active_ws_connected_wall_at is not None
                    else time.time()
                )
                rotate_at, _ = _compute_rotation_window(self._active_ws_expires_at, ref_wall)
                if time.time() >= rotate_at:
                    self._proactive_rotation_requested = True
                    asyncio.create_task(self._close_active_ws())

    async def _close_active_ws(self) -> None:
        ws = self._ws
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def _cancel_rotation_task(self) -> None:
        """Cancel and await the proactive token rotation task if active."""
        task = self._rotation_task
        self._rotation_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug("Relay proactive rotation task exited with error: %s", exc)

    async def stop(self) -> None:
        """Stop the relay client, close the WebSocket, and cancel pending tasks cleanly."""
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()
        if self._rotation_wake_event is not None:
            self._rotation_wake_event.set()
        if self._initial_connect_event is not None:
            self._initial_connect_event.set()
        if self._connected_event is not None:
            self._connected_event.clear()

        await self._close_active_ws()
        await self._cancel_rotation_task()

        if self._runner_task is not None:
            if not self._runner_task.done():
                self._runner_task.cancel()
            try:
                await self._runner_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            self._runner_task = None

        await self._cancel_sweeper_task()

        incoming = list(self._incoming_tasks)
        for task in incoming:
            if not task.done():
                task.cancel()
        if incoming:
            await asyncio.gather(*incoming, return_exceptions=True)
        self._incoming_tasks.clear()

        self._fail_pending_acks(RuntimeError("Relay client stopped"))
        self._clear_partials()
        self._ws = None
        self._token_expires_at = None
        self._active_ws_token = None
        self._active_ws_expires_at = None
        self._active_ws_connected_wall_at = None
        self._proactive_rotation_requested = False
        self._rotation_wake_event = None
        self._acks_drained_event = None
        self._stop_event = None
        self._initial_connect_event = None
        self._connected_event = None
        self._send_lock = None
        self._on_auth_failure = None

    def _pop_pending_ack(self, msg_id: bytes) -> asyncio.Future[None] | None:
        """Remove a pending ACK future and signal waiters once no ACKs remain in flight."""
        fut = self._pending_acks.pop(msg_id, None)
        if not self._pending_acks and self._acks_drained_event is not None:
            self._acks_drained_event.set()
        return fut

    def _fail_pending_acks(self, exc: Exception) -> None:
        """Reject all outstanding ACK futures with `exc`."""
        for msg_id, fut in list(self._pending_acks.items()):
            if not fut.done():
                fut.set_exception(exc)
            self._pending_acks.pop(msg_id, None)
        if self._acks_drained_event is not None:
            self._acks_drained_event.set()

    async def _send_raw_ws(self, payload: bytes) -> None:
        """Send a single binary WebSocket message using the active connection."""
        ws = self._ws
        if ws is None or ws.state != State.OPEN or not self._running:
            raise PeerUnreachableError("Relay WebSocket is not connected")
        lock = self._send_lock
        try:
            if lock is not None:
                async with lock:
                    await ws.send(payload)
            else:
                await ws.send(payload)
        except (OSError, WebSocketException) as exc:
            raise PeerUnreachableError(f"Relay WebSocket send failed: {exc}") from exc

    async def send_frame(
        self,
        dst_node_id: str,
        frame: bytes,
        ack_timeout: float = 60.0,
    ) -> float:
        """Send a binary P2P frame through the relay to `dst_node_id` and await ACK."""
        chunk_size = _resolve_send_chunk_size(len(frame))
        chunks = split_into_chunks(frame, chunk_size=chunk_size)
        chunk_count = len(chunks)
        retry_delays: tuple[float, ...] = (0.35, 0.75)
        start_ns = time.perf_counter_ns()
        deadline = time.monotonic() + max(0.05, ack_timeout)
        loop = asyncio.get_running_loop()

        for attempt in range(len(retry_delays) + 1):
            if not self.is_connected or self._node_id is None:
                raise PeerUnreachableError("Relay client is not connected")

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise asyncio.TimeoutError()

            msg_id = uuid.uuid4().bytes
            ack_future: asyncio.Future[None] = loop.create_future()
            self._pending_acks[msg_id] = ack_future
            if self._acks_drained_event is not None:
                self._acks_drained_event.clear()

            try:
                for idx, chunk in enumerate(chunks):
                    envelope_bytes = encode_envelope(
                        kind=RelayPacketKind.DATA,
                        msg_id=msg_id,
                        src=self._node_id,
                        dst=dst_node_id,
                        payload=chunk,
                        chunk_index=idx,
                        chunk_count=chunk_count,
                    )
                    await self._send_raw_ws(envelope_bytes)

                await asyncio.wait_for(
                    ack_future,
                    timeout=max(0.01, deadline - time.monotonic()),
                )
                return (time.perf_counter_ns() - start_ns) / 1_000_000.0
            except _RelayNoRouteError:
                if attempt >= len(retry_delays):
                    raise
                delay = retry_delays[attempt]
                if (deadline - time.monotonic()) <= delay:
                    raise
                await asyncio.sleep(delay)
            finally:
                self._pop_pending_ack(msg_id)

        raise PeerUnreachableError("Relay send exhausted retries")

    async def _send_control_envelope(
        self,
        *,
        kind: RelayPacketKind,
        msg_id: bytes,
        dst: str,
        payload: bytes = b"",
    ) -> None:
        """Best-effort send of an ACK, NACK, or PONG control envelope."""
        if not self.is_connected or self._node_id is None:
            return
        try:
            encoded = encode_envelope(
                kind=kind,
                msg_id=msg_id,
                src=self._node_id,
                dst=dst,
                payload=payload,
                chunk_index=0,
                chunk_count=1,
            )
            await self._send_raw_ws(encoded)
        except Exception as exc:
            logger.debug("Failed to send relay %s to %s: %s", kind.name, dst, exc)

    @property
    def partial_total_bytes(self) -> int:
        """Return the aggregate byte count held by in-flight partial reassembly buffers."""
        return self._partial_total_bytes

    def _drop_partial(self, src: str, msg_id: bytes) -> None:
        """Remove one partial buffer, release its bytes, and drop the source map when empty."""
        src_map = self._partials.get(src)
        if src_map is None:
            return
        buf = src_map.pop(msg_id, None)
        if buf is not None:
            self._partial_total_bytes -= buf.total_bytes
        if not src_map:
            self._partials.pop(src, None)

    def _clear_partials(self) -> None:
        """Discard every partial reassembly buffer and reset the aggregate byte counter."""
        self._partials.clear()
        self._partial_total_bytes = 0

    def _prune_expired_partials(self, now: float) -> None:
        """Remove partial reassembly buffers older than `PARTIAL_MESSAGE_TTL_SECONDS`."""
        expired: list[tuple[str, bytes]] = [
            (src, msg_id)
            for src, msg_map in self._partials.items()
            for msg_id, buf in msg_map.items()
            if (now - buf.created_at) > PARTIAL_MESSAGE_TTL_SECONDS
        ]
        for src, msg_id in expired:
            self._drop_partial(src, msg_id)

    def _ensure_partial_capacity(
        self,
        additional_bytes: int,
        protected: tuple[str, bytes],
        now: float,
    ) -> bool:
        """Make room for `additional_bytes` under `MAX_TOTAL_PARTIAL_BYTES`.

        Prunes expired buffers first, then evicts the oldest partial buffers other than
        `protected`. Returns False when the budget still cannot accommodate the bytes.
        """
        if self._partial_total_bytes + additional_bytes <= MAX_TOTAL_PARTIAL_BYTES:
            return True

        self._prune_expired_partials(now)
        if self._partial_total_bytes + additional_bytes <= MAX_TOTAL_PARTIAL_BYTES:
            return True

        candidates: list[tuple[float, str, bytes]] = sorted(
            (buf.created_at, src, msg_id)
            for src, msg_map in self._partials.items()
            for msg_id, buf in msg_map.items()
            if (src, msg_id) != protected
        )
        for _, src, msg_id in candidates:
            if self._partial_total_bytes + additional_bytes <= MAX_TOTAL_PARTIAL_BYTES:
                break
            logger.debug("Evicting relay partial from %s to respect global reassembly budget", src)
            self._drop_partial(src, msg_id)
        return self._partial_total_bytes + additional_bytes <= MAX_TOTAL_PARTIAL_BYTES

    def _reassemble_data_chunk(self, env: RelayEnvelope) -> tuple[bytes | None, str | None]:
        """Store an incoming DATA chunk and return `(completed_frame, error_reason)`."""
        now = time.monotonic()
        self._prune_expired_partials(now)

        if env.chunk_count == 1:
            if len(env.payload) > MAX_WIRE_FRAME_BYTES:
                return None, "Frame exceeds maximum wire frame size"
            return env.payload, None

        src_map = self._partials.get(env.src)
        if src_map is None:
            if len(self._partials) >= MAX_TRACKED_PARTIAL_SOURCES:
                return None, "Too many concurrent relay sources"
            src_map = {}
            self._partials[env.src] = src_map

        buf = src_map.get(env.msg_id)
        if buf is None:
            if len(src_map) >= MAX_CONCURRENT_PARTIALS_PER_SOURCE:
                return None, "Too many concurrent partial messages from source"
            buf = _PartialMessageBuffer(chunk_count=env.chunk_count, created_at=now)
            src_map[env.msg_id] = buf
        elif buf.chunk_count != env.chunk_count:
            self._drop_partial(env.src, env.msg_id)
            return None, "Inconsistent chunk_count across chunks"

        existing = buf.chunks.get(env.chunk_index)
        delta_bytes = len(env.payload) - (len(existing) if existing is not None else 0)
        if buf.total_bytes + delta_bytes > MAX_WIRE_FRAME_BYTES:
            self._drop_partial(env.src, env.msg_id)
            return None, "Reassembled frame exceeds maximum wire frame size"

        if delta_bytes > 0 and not self._ensure_partial_capacity(
            delta_bytes, (env.src, env.msg_id), now
        ):
            self._drop_partial(env.src, env.msg_id)
            return None, "Relay reassembly memory budget exhausted"

        buf.chunks[env.chunk_index] = env.payload
        buf.total_bytes += delta_bytes
        self._partial_total_bytes += delta_bytes

        if len(buf.chunks) < buf.chunk_count:
            return None, None

        self._drop_partial(env.src, env.msg_id)
        frame_bytes = b"".join(buf.chunks[idx] for idx in range(buf.chunk_count))
        return frame_bytes, None

    @staticmethod
    def _partial_sweep_interval() -> float:
        """Return the idle partial sweeper interval derived from the partial TTL."""
        return max(PARTIAL_SWEEP_MIN_INTERVAL_SECONDS, PARTIAL_MESSAGE_TTL_SECONDS / 2.0)

    async def _partial_sweeper_loop(self) -> None:
        """Periodically prune expired partial buffers even while the relay link is idle."""
        stop_event = self._stop_event
        if stop_event is None:
            return
        while self._running and not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self._partial_sweep_interval())
                return
            except asyncio.TimeoutError:
                pass
            self._prune_expired_partials(time.monotonic())

    async def _cancel_sweeper_task(self) -> None:
        """Cancel and await the idle partial sweeper task if it is running."""
        task = self._sweeper_task
        self._sweeper_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug("Relay partial sweeper exited with error: %s", exc)

    async def _dispatch_and_ack(
        self,
        frame_bytes: bytes,
        src_node_id: str,
        msg_id: bytes,
    ) -> None:
        """Invoke `on_frame` off the receive loop and send ACK or NACK back to `src_node_id`."""
        on_frame = self._on_frame
        if on_frame is None:
            await self._send_control_envelope(
                kind=RelayPacketKind.NACK,
                msg_id=msg_id,
                dst=src_node_id,
                payload=b"No relay frame handler registered",
            )
            return

        try:
            await on_frame(frame_bytes, src_node_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            reason_bytes = truncate_utf8_bytes(str(exc) or exc.__class__.__name__, MAX_NACK_REASON_BYTES)
            await self._send_control_envelope(
                kind=RelayPacketKind.NACK,
                msg_id=msg_id,
                dst=src_node_id,
                payload=reason_bytes,
            )
            return

        await self._send_control_envelope(
            kind=RelayPacketKind.ACK,
            msg_id=msg_id,
            dst=src_node_id,
        )

    async def _handle_incoming_envelope(self, env: RelayEnvelope) -> None:
        """Handle a decoded relay envelope without blocking the WebSocket receive loop."""
        if env.kind == RelayPacketKind.ACK:
            fut = self._pop_pending_ack(env.msg_id)
            if fut is not None and not fut.done():
                fut.set_result(None)
            return

        if env.kind == RelayPacketKind.NACK:
            fut = self._pop_pending_ack(env.msg_id)
            if fut is not None and not fut.done():
                reason = env.payload.decode("utf-8", errors="replace")
                fut.set_exception(
                    RuntimeError(f"Peer {env.src} rejected relayed frame with NACK: {reason}")
                )
            return

        if env.kind == RelayPacketKind.NO_ROUTE:
            fut = self._pop_pending_ack(env.msg_id)
            if fut is not None and not fut.done():
                fut.set_exception(
                    _RelayNoRouteError(f"Relay reported NO_ROUTE for peer {env.src}")
                )
            return

        if env.kind == RelayPacketKind.PING:
            await self._send_control_envelope(
                kind=RelayPacketKind.PONG,
                msg_id=env.msg_id,
                dst=env.src,
            )
            return

        if env.kind == RelayPacketKind.PONG:
            return

        if env.kind == RelayPacketKind.DATA:
            completed_frame, error_reason = self._reassemble_data_chunk(env)
            if error_reason is not None:
                await self._send_control_envelope(
                    kind=RelayPacketKind.NACK,
                    msg_id=env.msg_id,
                    dst=env.src,
                    payload=truncate_utf8_bytes(error_reason, MAX_NACK_REASON_BYTES),
                )
                return
            if completed_frame is None:
                return

            if len(self._incoming_tasks) >= MAX_CONCURRENT_INCOMING_TASKS:
                await self._send_control_envelope(
                    kind=RelayPacketKind.NACK,
                    msg_id=env.msg_id,
                    dst=env.src,
                    payload=b"Node relay receiver busy (max concurrent incoming frames)",
                )
                return

            task = asyncio.create_task(
                self._dispatch_and_ack(completed_frame, env.src, env.msg_id)
            )
            self._incoming_tasks.add(task)
            task.add_done_callback(self._incoming_tasks.discard)

    async def _proactive_rotation_loop(
        self,
        ws: ws_client.ClientConnection,
        active_token: str,
        active_expires_at: float,
        connected_wall_at: float,
    ) -> None:
        """Refresh credentials and rotate the active WebSocket cleanly before `active_expires_at`."""
        rotate_at, hard_deadline = _compute_rotation_window(active_expires_at, connected_wall_at)
        wake_event = self._rotation_wake_event

        while (
            self._running
            and self._ws is ws
            and ws.state == State.OPEN
            and not self._proactive_rotation_requested
        ):
            delay = rotate_at - time.time()
            if delay > 0.0:
                if wake_event is not None:
                    wake_event.clear()
                    try:
                        await asyncio.wait_for(wake_event.wait(), timeout=delay)
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(delay)
                continue

            if self._token == active_token and self._on_auth_failure is not None:
                try:
                    await self._on_auth_failure()
                except asyncio.CancelledError:
                    raise
                except Exception as auth_exc:
                    logger.warning("Proactive relay token refresh callback failed: %s", auth_exc)

            if (
                not self._running
                or self._ws is not ws
                or ws.state != State.OPEN
                or self._proactive_rotation_requested
            ):
                return

            if self._token == active_token:
                if wake_event is not None:
                    wake_event.clear()
                    remaining_to_hard = hard_deadline - time.time()
                    if remaining_to_hard > 0.0:
                        try:
                            await asyncio.wait_for(wake_event.wait(), timeout=remaining_to_hard)
                            continue
                        except asyncio.TimeoutError:
                            pass
                return

            while (
                self._pending_acks
                and self._running
                and self._ws is ws
                and ws.state == State.OPEN
                and not self._proactive_rotation_requested
            ):
                drain_remaining = hard_deadline - time.time()
                if drain_remaining <= 0.0:
                    break
                drained_event = self._acks_drained_event
                if drained_event is None:
                    break
                try:
                    await asyncio.wait_for(drained_event.wait(), timeout=drain_remaining)
                except asyncio.TimeoutError:
                    break

            if (
                not self._running
                or self._ws is not ws
                or ws.state != State.OPEN
                or self._proactive_rotation_requested
            ):
                return

            self._proactive_rotation_requested = True
            logger.info("Proactively rotating relay WebSocket before token expiry")
            await self._close_active_ws()
            return

    async def _connection_loop(self) -> None:
        """Maintain the WebSocket relay connection with exponential reconnect backoff."""
        backoff = RELAY_RECONNECT_INITIAL_SECONDS
        auth_immediate_retry_used = False
        stop_event = self._stop_event
        assert stop_event is not None

        while self._running and not stop_event.is_set():
            url = self._url
            token = self._token
            token_expires_at = self._token_expires_at
            if not url or not token:
                break

            connected_at: float | None = None
            immediate_auth_retry = False
            post_upgrade_4401 = False
            is_pre_upgrade_auth_error = False
            disconnect_exc: Exception | None = None
            processed_incoming_frame = False
            try:
                async with ws_client.connect(
                    url,
                    additional_headers={"Authorization": f"Bearer {token}"},
                    max_size=RELAY_WS_MAX_SIZE_BYTES,
                    ping_interval=RELAY_WS_PING_INTERVAL_SECONDS,
                    open_timeout=10.0,
                ) as ws:
                    connected_wall_at = time.time()
                    self._ws = ws
                    self._active_ws_token = token
                    self._active_ws_expires_at = token_expires_at
                    self._active_ws_connected_wall_at = connected_wall_at
                    self._proactive_rotation_requested = False
                    connected_at = time.monotonic()
                    if token_expires_at is not None:
                        self._rotation_task = asyncio.create_task(
                            self._proactive_rotation_loop(
                                ws,
                                token,
                                token_expires_at,
                                connected_wall_at,
                            )
                        )
                    if self._initial_connect_event is not None:
                        self._initial_connect_event.set()
                    if self._connected_event is not None:
                        self._connected_event.set()
                    logger.info("Connected to Signaling Tracker relay (%s)", urlparse(url).hostname)

                    async for raw_message in ws:
                        if not self._running:
                            break
                        if not isinstance(raw_message, (bytes, bytearray)):
                            logger.debug("Ignoring non-binary WebSocket relay message")
                            continue
                        try:
                            envelope = decode_envelope(bytes(raw_message))
                        except ValueError as exc:
                            logger.warning("Ignoring malformed relay envelope: %s", exc)
                            continue
                        await self._handle_incoming_envelope(envelope)
                        processed_incoming_frame = True
                        backoff = RELAY_RECONNECT_INITIAL_SECONDS
                        auth_immediate_retry_used = False

                    if (
                        not self._proactive_rotation_requested
                        and getattr(ws, "close_code", None) == RELAY_CLOSE_CODE_TOKEN_EXPIRED
                    ):
                        post_upgrade_4401 = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                disconnect_exc = exc
                if self._initial_connect_event is not None:
                    self._initial_connect_event.set()
                is_pre_upgrade_auth_error = (
                    isinstance(exc, InvalidStatus)
                    and getattr(exc.response, "status_code", None) in (401, 403)
                )
                if _is_token_expired_close_exc(exc):
                    post_upgrade_4401 = True
            finally:
                await self._cancel_rotation_task()
                self._ws = None
                self._active_ws_token = None
                self._active_ws_expires_at = None
                self._active_ws_connected_wall_at = None
                if self._connected_event is not None:
                    self._connected_event.clear()
                self._fail_pending_acks(PeerUnreachableError("Relay connection closed"))
                self._clear_partials()

            proactive_rotation = self._proactive_rotation_requested
            self._proactive_rotation_requested = False

            healthy_duration = (
                connected_at is not None
                and (time.monotonic() - connected_at) >= RELAY_HEALTHY_CONNECTION_SECONDS
            )
            if processed_incoming_frame or proactive_rotation or healthy_duration:
                backoff = RELAY_RECONNECT_INITIAL_SECONDS
                auth_immediate_retry_used = False

            if not self._running or stop_event.is_set():
                break

            if proactive_rotation:
                logger.info(
                    "Reconnecting relay WebSocket immediately after proactive token rotation"
                )
                continue

            if (is_pre_upgrade_auth_error or post_upgrade_4401) and self._running:
                if self._token == token and self._on_auth_failure is not None:
                    try:
                        await self._on_auth_failure()
                    except asyncio.CancelledError:
                        raise
                    except Exception as auth_exc:
                        logger.warning("Relay auth failure refresh callback failed: %s", auth_exc)
                if not auth_immediate_retry_used and self._token != token:
                    auth_immediate_retry_used = True
                    immediate_auth_retry = True

            if self._running and (disconnect_exc is not None or post_upgrade_4401):
                reason = (
                    disconnect_exc.__class__.__name__
                    if disconnect_exc is not None
                    else f"CloseCode{RELAY_CLOSE_CODE_TOKEN_EXPIRED}"
                )
                if immediate_auth_retry:
                    logger.warning(
                        "Relay WebSocket disconnected (%s); "
                        "retrying immediately with refreshed token",
                        reason,
                    )
                else:
                    logger.warning(
                        "Relay WebSocket disconnected (%s); reconnecting in %.1fs...",
                        reason,
                        backoff,
                    )

            if immediate_auth_retry:
                continue

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                break
            except asyncio.TimeoutError:
                backoff = min(RELAY_RECONNECT_MAX_SECONDS, backoff * 2.0)
