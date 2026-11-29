"""HTTP Signaling Client for communicating with the central Cloudflare Tracker REST API.

Complies with `.antigravity/rules.md`:
- 100% Python Type Hints.
- Mandatory explicit timeout on all external HTTP requests.
- Exponential backoff retry on transient network/server errors.
"""

import asyncio
from dataclasses import dataclass
import hashlib
import ipaddress
import logging
import math
import random
import re
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from p2p.relay_client import validate_relay_url

from shard_engine.schemas import (
    PeerNodeInfo,
    PeerRole,
    RoomLobbyItem,
    StartNodeRequest,
    coerce_non_negative_float,
    normalize_model_modality,
)

logger = logging.getLogger("shardai.tracker")

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


class TrackerUnreachableError(RuntimeError):
    """Raised when the Cloudflare Tracker cannot be reached (timeout / DNS / no route / 5xx)."""


@dataclass(frozen=True, slots=True)
class AnnounceAssignment:
    """Cloud-orchestrated shard assignment returned by `POST /announce`."""

    assigned_start_layer: int
    assigned_end_layer: int
    role: PeerRole
    peers: list[PeerNodeInfo]
    peers_authoritative: bool = True
    observed_ip: str | None = None
    relay_url: str | None = None
    relay_token: str | None = None
    relay_expires_at: float | None = None


def _parse_relay_expires_at(raw_value: Any) -> float | None:
    """Parse a positive finite Unix epoch timestamp in seconds, or return None."""
    if isinstance(raw_value, bool) or raw_value is None:
        return None
    parsed: float
    if isinstance(raw_value, (int, float)):
        parsed = float(raw_value)
    elif isinstance(raw_value, str):
        cleaned = raw_value.strip()
        if not cleaned:
            return None
        try:
            parsed = float(cleaned)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(parsed) or parsed <= 0.0:
        return None
    return parsed


def _normalize_peer(
    raw: dict[str, Any],
    default_room_id: str,
    default_end_layer: int = 31,
) -> PeerNodeInfo:
    """Normalize peer payloads across different `shardai-cloud` response shapes."""
    raw_role = str(raw.get("role") or PeerRole.PRIMARY.value).lower()
    role = PeerRole.BACKUP if raw_role == PeerRole.BACKUP.value else PeerRole.PRIMARY
    start_val = raw.get("assigned_start_layer")
    if start_val is None:
        start_val = raw.get("shard_layer_start")
    end_val = raw.get("assigned_end_layer")
    if end_val is None:
        end_val = raw.get("shard_layer_end")

    raw_ep_id = raw.get("p2p_endpoint_id")
    clean_ep_id = (
        raw_ep_id.strip() if isinstance(raw_ep_id, str) and raw_ep_id.strip() else None
    )
    raw_ticket = raw.get("p2p_ticket")
    clean_ticket = (
        raw_ticket.strip() if isinstance(raw_ticket, str) and raw_ticket.strip() else None
    )

    raw_ram = (
        raw.get("available_ram_gb")
        or raw.get("shared_ram_gb")
        or raw.get("ram_gb")
        or 0.0
    )
    available_ram_gb = coerce_non_negative_float(raw_ram)

    return PeerNodeInfo(
        peer_id=str(raw.get("peer_id") or raw.get("node_id") or "unknown"),
        ip_address=str(raw.get("ip_address") or raw.get("ip") or "127.0.0.1"),
        port=int(raw.get("port") or 49152),
        shard_layer_start=int(start_val if start_val is not None else 0),
        shard_layer_end=int(end_val if end_val is not None else default_end_layer),
        role=role,
        available_vram_mb=int(raw.get("available_vram_mb") or 0),
        available_ram_gb=available_ram_gb,
        room_id=str(raw.get("room_id") or default_room_id),
        p2p_endpoint_id=clean_ep_id,
        p2p_ticket=clean_ticket,
    )


def hash_room_key(room_key: str | None) -> str | None:
    """Compute a deterministic SHA-256 hex digest of a private room secret key."""
    if room_key is None:
        return None
    cleaned = room_key.strip()
    if not cleaned:
        return None
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def _resolve_room_key_hash(
    room_key: str | None = None,
    room_key_hash: str | None = None,
) -> str | None:
    """Resolve an explicit SHA-256 room key hash or compute one from plaintext `room_key`."""
    if isinstance(room_key_hash, str):
        cleaned_hash = room_key_hash.strip()
        if cleaned_hash:
            return cleaned_hash
    return hash_room_key(room_key)


_VIETNAMESE_DIACRITICS_RE: re.Pattern[str] = re.compile(
    r"[\u00C0-\u00C3\u00C8-\u00CA\u00CC-\u00CD\u00D2-\u00D5\u00D9-\u00DA\u00DD"
    r"\u00E0-\u00E3\u00E8-\u00EA\u00EC-\u00ED\u00F2-\u00F5\u00F9-\u00FA\u00FD"
    r"\u0102-\u0103\u0110-\u0111\u0128-\u0129\u0168-\u0169\u01A0-\u01B0\u1EA0-\u1EF9]"
)
_QUOTED_ROOM_RE: re.Pattern[str] = re.compile(r'Room\s+"([^"]+)"', re.IGNORECASE)
_RAM_PCT_RE: re.Pattern[str] = re.compile(r"(\d+(?:\.\d+)?)%\s*RAM", re.IGNORECASE)


def _contains_vietnamese_diacritics(text: str) -> bool:
    """Return True if the text contains Vietnamese accented characters."""
    return bool(_VIETNAMESE_DIACRITICS_RE.search(text))


def _normalize_tracker_notice_to_english(
    message: str,
    error_code: str | None,
    fallback: str,
) -> str:
    """Ensure client-facing tracker error notices are rendered in clear English.

    English messages are preserved verbatim. Non-English (Vietnamese) notices from
    external trackers are normalized using the public error code and room context.
    """
    cleaned = message.strip()
    if not cleaned:
        return fallback
    if not _contains_vietnamese_diacritics(cleaned):
        return cleaned

    room_match = _QUOTED_ROOM_RE.search(cleaned)
    room_label = f'Room "{room_match.group(1)}"' if room_match else "This room"
    pct_match = _RAM_PCT_RE.search(cleaned)
    normalized_code = (error_code or "").strip().upper()

    if normalized_code == "ROOM_FULL" or "100% RAM" in cleaned:
        return (
            f"{room_label} has reached 100% RAM/Layer capacity and is locked "
            "for active inference. Please select another room or create a new room."
        )
    if normalized_code == "ROOM_QUEUE_BUSY":
        pct_part = f" ({pct_match.group(1)}% RAM)" if pct_match else ""
        return (
            f"{room_label}{pct_part} currently has another client joining and "
            "syncing layers. Please wait or create a new room."
        )
    if normalized_code == "FORBIDDEN":
        return "Invalid room key for this private room."

    return fallback


def extract_tracker_error_detail(
    response: httpx.Response,
    fallback: str,
) -> str:
    """Extract a human-readable English error message from a Signaling Tracker JSON response."""
    try:
        payload: Any = response.json()
    except Exception:
        return fallback

    if isinstance(payload, dict):
        error_code: str | None = None
        error_obj = payload.get("error")
        if isinstance(error_obj, dict):
            raw_code = error_obj.get("code")
            if isinstance(raw_code, str) and raw_code.strip():
                error_code = raw_code.strip()
            nested_msg = error_obj.get("message")
            if isinstance(nested_msg, str) and nested_msg.strip():
                return _normalize_tracker_notice_to_english(
                    nested_msg, error_code, fallback
                )
        for key in ("message", "detail"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return _normalize_tracker_notice_to_english(
                    val, error_code, fallback
                )
    return fallback


class SignalingTrackerClient:
    """Client for node registration and peer discovery via the central REST Signaling Server."""

    def __init__(
        self,
        base_url: str = "https://network.shardai.online",
        timeout_seconds: float = 8.0,
        connect_timeout_seconds: float = 4.0,
        max_retries: int = 3,
        base_backoff_seconds: float = 0.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url: str = base_url.rstrip("/")
        self.timeout: httpx.Timeout = httpx.Timeout(
            timeout=timeout_seconds,
            connect=connect_timeout_seconds,
        )
        self.max_retries: int = max_retries
        self.base_backoff_seconds: float = base_backoff_seconds
        self._transport: httpx.AsyncBaseTransport | None = transport

    async def _request_with_retry(
        self,
        method: str,
        endpoint: str,
        json_payload: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute an HTTP request against the Signaling Tracker with timeout and retry."""
        url: str = f"{self.base_url}/{endpoint.lstrip('/')}"
        last_error: Exception | None = None

        async with httpx.AsyncClient(
            timeout=self.timeout,
            transport=self._transport,
        ) as client:
            for attempt in range(1, self.max_retries + 1):
                try:
                    response: httpx.Response = await client.request(
                        method=method,
                        url=url,
                        json=json_payload,
                        params=params,
                        headers=headers,
                    )
                    if response.status_code in RETRYABLE_STATUS_CODES:
                        raise httpx.HTTPStatusError(
                            f"Transient tracker HTTP {response.status_code}",
                            request=response.request,
                            response=response,
                        )
                    response.raise_for_status()
                    data: dict[str, Any] = response.json()
                    return data
                except (
                    httpx.TimeoutException,
                    httpx.ConnectError,
                    httpx.NetworkError,
                    httpx.HTTPStatusError,
                ) as exc:
                    last_error = exc
                    # Do not retry non-retryable client HTTP errors (e.g. 400, 401, 403, 422)
                    if (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code not in RETRYABLE_STATUS_CODES
                    ):
                        raise

                    if attempt < self.max_retries:
                        jitter: float = random.uniform(0.0, 0.25)
                        sleep_duration: float = (
                            self.base_backoff_seconds * (2 ** (attempt - 1)) + jitter
                        )
                        logger.warning(
                            "Tracker request %s %s failed (attempt %d/%d): %s. Retrying in %.2fs...",
                            method,
                            url,
                            attempt,
                            self.max_retries,
                            exc,
                            sleep_duration,
                        )
                        await asyncio.sleep(sleep_duration)

        raise TrackerUnreachableError(
            f"Signaling tracker request failed after {self.max_retries} attempts: {last_error}"
        ) from last_error

    async def ping(self, timeout_seconds: float = 3.0) -> bool:
        """Single-shot (no retry) reachability probe of the Tracker root `GET /`.

        Used by the UI Network Status Indicator; never raises.
        """
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout=timeout_seconds, connect=timeout_seconds),
                transport=self._transport,
            ) as client:
                response = await client.get(f"{self.base_url}/")
                return response.status_code < 500
        except (httpx.HTTPError, OSError) as exc:
            logger.debug("Tracker ping failed: %s", exc)
            return False

    async def fetch_model_catalog(self) -> list[dict[str, Any]]:
        """Fetch enabled models from Cloudflare Worker `GET /config/models`."""
        response_data: dict[str, Any] = await self._request_with_retry(
            method="GET",
            endpoint="/config/models",
        )
        inner_data: dict[str, Any] = (
            response_data["data"]
            if isinstance(response_data.get("data"), dict)
            else response_data
        )
        raw_models: Any = inner_data.get("models", response_data.get("models", []))
        if not isinstance(raw_models, list):
            return []
        return [
            dict(item)
            for item in raw_models
            if isinstance(item, dict) and item.get("enabled", True) is True
        ]

    async def register_node_with_assignment(
        self,
        config: StartNodeRequest,
        total_model_layers: int | None = None,
        max_layers_can_hold: int | None = None,
        model_fingerprint: str | None = None,
        room_key_hash: str | None = None,
        modality: str | None = None,
        p2p_endpoint_id: str | None = None,
        p2p_ticket: str | None = None,
    ) -> AnnounceAssignment:
        """Announce node capacity to `POST /announce` and receive Cloud layer assignment & role."""
        resolved_total_layers: int = total_model_layers or config.total_layers
        resolved_max_layers: int = max_layers_can_hold or max(
            1, config.shard_layer_end - config.shard_layer_start + 1
        )
        effective_room_key_hash: str | None = _resolve_room_key_hash(
            room_key=config.room_key,
            room_key_hash=room_key_hash,
        )
        is_private: bool = effective_room_key_hash is not None
        headers: dict[str, str] | None = (
            {"X-Room-Key-Hash": effective_room_key_hash}
            if effective_room_key_hash is not None
            else None
        )

        clean_ep_id = (
            p2p_endpoint_id.strip()
            if isinstance(p2p_endpoint_id, str) and p2p_endpoint_id.strip()
            else None
        )
        clean_ticket = (
            p2p_ticket.strip()
            if isinstance(p2p_ticket, str) and p2p_ticket.strip()
            else None
        )

        normalized_modality = normalize_model_modality(modality)
        payload: dict[str, Any] = {
            "node_id": config.node_id,
            "model": config.model_id,
            "model_id": config.model_id,
            "network_mode": config.network_mode.value,
            "room_id": config.room_id,
            "is_private": is_private,
            "room_key_hash": effective_room_key_hash,
            "unlisted": config.is_unlisted,
            "is_unlisted": config.is_unlisted,
            "available_ram_gb": float(config.ram_gb),
            "ram_gb": config.ram_gb,
            "total_model_layers": resolved_total_layers,
            "max_layers_can_hold": resolved_max_layers,
            "n_layers": resolved_max_layers,
            "port": config.p2p_listen_port,
            "p2p_port": config.p2p_listen_port,
            "shard_layer_start": config.shard_layer_start,
            "shard_layer_end": config.shard_layer_end,
            "max_vram_mb": config.max_vram_mb,
            "source_type": config.source_type.value,
            **({"model_fingerprint": model_fingerprint} if model_fingerprint else {}),
            **({"modality": normalized_modality} if normalized_modality else {}),
            **({"p2p_endpoint_id": clean_ep_id} if clean_ep_id else {}),
            **({"p2p_ticket": clean_ticket} if clean_ticket else {}),
        }
        response_data: dict[str, Any] = await self._request_with_retry(
            method="POST",
            endpoint="/announce",
            json_payload=payload,
            headers=headers,
        )
        inner_data: dict[str, Any] = (
            response_data["data"]
            if isinstance(response_data.get("data"), dict)
            else response_data
        )

        raw_start = inner_data.get(
            "assigned_start_layer",
            response_data.get("assigned_start_layer", config.shard_layer_start),
        )
        raw_end = inner_data.get(
            "assigned_end_layer",
            response_data.get("assigned_end_layer", config.shard_layer_end),
        )
        raw_role = str(
            inner_data.get("role", response_data.get("role", PeerRole.PRIMARY.value))
        ).lower()
        assigned_role = (
            PeerRole.BACKUP if raw_role == PeerRole.BACKUP.value else PeerRole.PRIMARY
        )
        assigned_start = max(0, min(int(raw_start), resolved_total_layers - 1))
        assigned_end = max(
            assigned_start, min(int(raw_end), resolved_total_layers - 1)
        )

        has_peers_field: bool = (
            "peers" in inner_data or "peers" in response_data
        )
        raw_peers_obj: Any = inner_data.get("peers", response_data.get("peers", []))
        raw_peers: list[dict[str, Any]] = (
            [item for item in raw_peers_obj if isinstance(item, dict)]
            if isinstance(raw_peers_obj, list)
            else []
        )
        normalized: list[PeerNodeInfo] = [
            peer
            for raw in raw_peers
            if (peer := _normalize_peer(raw, config.room_id, resolved_total_layers - 1)).peer_id
            != config.node_id
        ]
        peers_authoritative: bool = has_peers_field and isinstance(raw_peers_obj, list)

        # If /announce didn't embed peers, query GET /peers/:room_id/:model
        if not normalized and not has_peers_field:
            try:
                normalized = await self.fetch_peers(
                    model_id=config.model_id,
                    room_id=config.room_id,
                    room_key=config.room_key,
                    room_key_hash=effective_room_key_hash,
                    node_id=config.node_id,
                )
                peers_authoritative = True
            except Exception as exc:
                logger.debug("Optional follow-up fetch_peers skipped: %s", exc)

        observed_ip: str | None = None
        raw_observed_ip = inner_data.get(
            "observed_ip", response_data.get("observed_ip")
        )
        if isinstance(raw_observed_ip, str) and raw_observed_ip.strip():
            try:
                observed_ip = str(ipaddress.ip_address(raw_observed_ip.strip()))
            except ValueError:
                observed_ip = None

        relay_url: str | None = None
        relay_token: str | None = None
        relay_expires_at: float | None = None
        raw_relay = inner_data.get("relay", response_data.get("relay"))
        if isinstance(raw_relay, dict):
            raw_relay_url = raw_relay.get("url")
            raw_relay_token = raw_relay.get("token")
            tracker_host = urlparse(self.base_url).hostname
            if (
                isinstance(raw_relay_url, str)
                and isinstance(raw_relay_token, str)
                and raw_relay_token.strip()
                and tracker_host
            ):
                try:
                    relay_url = validate_relay_url(
                        raw_relay_url, allowed_host=tracker_host
                    )
                    relay_token = raw_relay_token.strip()
                    relay_expires_at = _parse_relay_expires_at(
                        raw_relay.get("expires_at")
                    )
                except ValueError as relay_exc:
                    logger.warning(
                        "Ignoring invalid tracker relay configuration: %s",
                        relay_exc,
                    )
                    relay_url = None
                    relay_token = None
                    relay_expires_at = None

        return AnnounceAssignment(
            assigned_start_layer=assigned_start,
            assigned_end_layer=assigned_end,
            role=assigned_role,
            peers=normalized,
            peers_authoritative=peers_authoritative,
            observed_ip=observed_ip,
            relay_url=relay_url,
            relay_token=relay_token,
            relay_expires_at=relay_expires_at,
        )

    async def register_node_and_fetch_peers(
        self,
        config: StartNodeRequest,
        total_model_layers: int | None = None,
        max_layers_can_hold: int | None = None,
        modality: str | None = None,
    ) -> list[PeerNodeInfo]:
        """Announce this node via HTTP POST /announce and return active peers."""
        assignment = await self.register_node_with_assignment(
            config=config,
            total_model_layers=total_model_layers,
            max_layers_can_hold=max_layers_can_hold,
            modality=modality,
        )
        return assignment.peers

    async def fetch_available_rooms(self) -> list[RoomLobbyItem]:
        """Fetch active public & locked rooms from Cloudflare Tracker GET /rooms."""
        response_data: dict[str, Any] = await self._request_with_retry(
            method="GET",
            endpoint="/rooms",
        )
        inner_data: dict[str, Any] = (
            response_data["data"]
            if isinstance(response_data.get("data"), dict)
            else response_data
        )
        raw_rooms: list[dict[str, Any]] = inner_data.get(
            "rooms", response_data.get("rooms", [])
        )
        parsed: list[RoomLobbyItem] = []
        for room in raw_rooms:
            nodes_count = int(
                room.get("nodes_online") or room.get("node_count") or 1
            )
            shared_ram = float(
                room.get("total_shared_ram_gb") or room.get("total_ram_gb") or 0.0
            )
            coverage = float(
                room.get("coverage_percent")
                if room.get("coverage_percent") is not None
                else 100.0
            )
            redundancy = int(
                room.get("redundancy_factor")
                if room.get("redundancy_factor") is not None
                else 1
            )
            modality = normalize_model_modality(room.get("modality"))
            parsed.append(
                RoomLobbyItem(
                    room_id=str(room.get("room_id") or "public"),
                    model=str(room.get("model") or ""),
                    modality=modality,
                    nodes_online=max(1, nodes_count),
                    total_shared_ram_gb=max(0.0, shared_ram),
                    is_private=bool(room.get("is_private", False)),
                    network_scope=room.get("network_scope") or "internet",
                    coverage_percent=max(0.0, min(100.0, coverage)),
                    redundancy_factor=max(1, redundancy),
                )
            )
        return parsed

    async def fetch_peers(
        self,
        model_id: str,
        room_id: str = "public",
        room_key: str | None = None,
        room_key_hash: str | None = None,
        node_id: str | None = None,
    ) -> list[PeerNodeInfo]:
        """Query the Signaling Server via HTTP GET for active peers in a room."""
        clean_room_id: str = room_id.strip() or "public"
        clean_model_id: str = model_id.strip()
        clean_node_id: str | None = (
            node_id.strip() if isinstance(node_id, str) and node_id.strip() else None
        )
        effective_hash: str | None = _resolve_room_key_hash(
            room_key=room_key,
            room_key_hash=room_key_hash,
        )

        params: dict[str, Any] = {
            "room_id": clean_room_id,
            "model": clean_model_id,
        }
        if effective_hash is not None:
            params["room_key_hash"] = effective_hash
        if clean_node_id is not None:
            params["node_id"] = clean_node_id

        headers: dict[str, str] | None = (
            {"X-Room-Key-Hash": effective_hash} if effective_hash is not None else None
        )

        safe_room = quote(clean_room_id, safe="")
        safe_model = quote(clean_model_id, safe="")
        try:
            response_data: dict[str, Any] = await self._request_with_retry(
                method="GET",
                endpoint=f"/peers/{safe_room}/{safe_model}",
                params=params,
                headers=headers,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            logger.debug(
                "Path-based peer discovery returned 404 for model '%s'; falling back to GET /peers.",
                clean_model_id,
            )
            response_data = await self._request_with_retry(
                method="GET",
                endpoint="/peers",
                params=params,
                headers=headers,
            )

        inner_data: dict[str, Any] = (
            response_data["data"]
            if isinstance(response_data.get("data"), dict)
            else response_data
        )
        raw_peers_obj: Any = inner_data.get("peers", response_data.get("peers", []))
        if not isinstance(raw_peers_obj, list):
            return []

        peers: list[PeerNodeInfo] = [
            _normalize_peer(raw, clean_room_id)
            for raw in raw_peers_obj
            if isinstance(raw, dict)
        ]
        if clean_node_id is not None:
            peers = [peer for peer in peers if peer.peer_id != clean_node_id]
        return peers

    async def check_room_join(
        self,
        model_id: str,
        room_id: str = "public",
        room_key: str | None = None,
        room_key_hash: str | None = None,
        node_id: str | None = None,
    ) -> list[PeerNodeInfo]:
        """Pre-flight check against `GET /peers/:room_id/:model` without mutating tracker state.

        Raises `httpx.HTTPStatusError` immediately (no retries) on deterministic 403/409
        rejections (invalid private room key, full room, or busy join queue).
        """
        return await self.fetch_peers(
            model_id=model_id,
            room_id=room_id,
            room_key=room_key,
            room_key_hash=room_key_hash,
            node_id=node_id,
        )

    async def unregister_node(
        self,
        node_id: str,
        room_id: str | None = None,
        model_id: str | None = None,
        room_key: str | None = None,
        room_key_hash: str | None = None,
    ) -> None:
        """Notify the Signaling Server that this node is going offline."""
        payload: dict[str, Any] = {"node_id": node_id}
        if isinstance(room_id, str) and room_id.strip():
            payload["room_id"] = room_id.strip()
        if isinstance(model_id, str) and model_id.strip():
            payload["model"] = model_id.strip()

        effective_hash: str | None = _resolve_room_key_hash(
            room_key=room_key,
            room_key_hash=room_key_hash,
        )
        headers: dict[str, str] | None = None
        if effective_hash is not None:
            payload["room_key_hash"] = effective_hash
            headers = {"X-Room-Key-Hash": effective_hash}

        await self._request_with_retry(
            method="POST",
            endpoint="/nodes/leave",
            json_payload=payload,
            headers=headers,
        )
