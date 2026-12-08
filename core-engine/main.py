"""ShardAi Core Engine — Local FastAPI P2P AI Gateway & OpenAI-Compatible API Server.

Security & Architecture Notes:
- Binds strictly to `127.0.0.1` (loopback only) as mandated in `.antigravity/review.md`.
- Generates an in-memory cryptographic `session_token` (`sk-shard-...`) on `/start-node`
  and destroys it immediately on `/stop-node` or shutdown.
- Exposes OpenAI-compatible `GET /v1/models` and `POST /v1/chat/completions` protected by
  Bearer token + active node state verification.
- Connects directly to the P2P Pipeline Inference engine (`ShardModelRunner` + `p2p` binary stream).
"""

import asyncio
import base64
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import aclosing, asynccontextmanager, closing
import dataclasses
import hashlib
import inspect
import ipaddress
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import multiprocessing
import os
os.environ.setdefault("PYTORCH_JIT", "0")
from models.torch_compat import install_torch_numpy_ufuncs_compat_hook
install_torch_numpy_ufuncs_compat_hook()
from pathlib import Path
import re
import secrets
import socket
import sys
import threading
import time
from typing import Any, Literal
from urllib.parse import urlparse
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import httpx
import numpy as np
from pydantic import ValidationError
from starlette.background import BackgroundTask
from starlette.responses import ContentStream
from starlette.types import Receive, Scope, Send

from models.chat_normalizer import (
    ChatStreamNormalizer,
    normalize_assistant_text,
    sanitize_chat_messages_for_model,
)
from models.downloader import (
    DEFAULT_CATALOG_MODELS,
    GGUF_MAGIC,
    MIN_ONLINE_GGUF_BYTES,
    SUPPORTED_MODELS,
    DownloadProgressEvent,
    ModelDownloader,
    compute_model_fingerprint,
    is_direct_gguf_url,
    is_offline_mode,
    is_partial_gguf_shard,
    is_valid_gguf_file,
    normalize_hf_repo_id,
    read_hf_config_summary,
    resolve_split_gguf_part_paths,
    sanitize_catalog_entries,
    sanitize_catalog_entry,
)
from models.media_generator import (
    MAX_INLINE_P2P_MEDIA_BYTES,
    GeneratedMediaArtifact,
    detect_generative_media_kind,
    format_generated_media_markdown,
    get_media_output_dir,
    prune_media_directory,
    resolve_safe_media_file,
)
from models.media_graph import build_media_execution_graph, detect_local_compute_tier
from models.shard_runner import ShardModelRunner, messages_contain_image
from models.speculative import (
    NgramDraftProposer,
    SpeculativeSessionTracker,
    resolve_speculative_mode,
    verify_draft_tokens_greedy,
)
from models.vision_projector import (
    extract_image_urls_and_template_messages,
    requires_unsupported_sharded_vision_layout,
)
from p2p.discovery import ZEROCONF_AVAILABLE, is_zeroconf_enabled, zeroconf_discovery
import p2p.mdns_discovery as _mdns_discovery
from p2p.lan_seeder import (
    LanModelSeeder,
    LanSeedHttpServer,
    SeedManifestResponse,
    compute_lan_seed_token,
    parse_http_range_header,
    verify_lan_seed_token,
)
from p2p.mdns_discovery import (
    LanRoomBeacon,
    build_lan_beacon_auth_tokens_by_ip,
    compute_lan_beacon_auth_token,
    lan_mdns_service,
    normalize_canonical_ip,
    verify_lan_beacon_auth_token,
)
from p2p.quic_transport import (
    QUIC_CONNECT_TIMEOUT_SECONDS,
    IrohP2PTransport,
    is_quic_p2p_enabled,
)
from p2p.relay_client import RelayClient
from p2p.serializer import (
    AUTO_BF16_WIRE_MIN_BYTES,
    AUTO_INT8_WIRE_MIN_BYTES,
    MAX_P2P_MEDIA_STREAM_CHUNK_BYTES,
    MAX_PROXIED_TOKENS,
    MAX_UNCOMPRESSED_TENSOR_BYTES,
    ActivationFrame,
    DecodedTokenFrame,
    InferenceErrorFrame,
    InferenceHeartbeatFrame,
    InferenceRequestFrame,
    TensorBundleFrame,
    serialize_activation_tensor,
    serialize_decoded_token,
    serialize_inference_error,
    serialize_inference_heartbeat,
    serialize_inference_request,
    serialize_tensor_bundle,
)
from p2p.transport import (
    PeerUnreachableError,
    congestion_monitor,
    current_quic_peer_id,
    current_relay_source,
    current_tcp_peer_ip,
    dispatch_p2p_frame,
    receive_activations,
    send_activations,
)
from p2p.upnp import UpnpPortMapper
from shard_engine.memory_manager import (
    ShardMemoryManager,
    calculate_max_layers,
    get_system_memory_info,
)
from shard_engine.schemas import (
    DEFAULT_CHAT_MAX_TOKENS,
    DEFAULT_PLACEHOLDER_NODE_IDS,
    MAX_MODEL_LAYERS,
    CatalogModelItem,
    CatalogModelModality,
    ChatMessage,
    CheckRoomJoinRequest,
    CheckRoomJoinResponse,
    ComputeBackend,
    GenerateRequest,
    InferenceTelemetrySummary,
    ModelCatalogResponse,
    ModelSourceType,
    NetworkMode,
    NetworkStatus,
    coerce_non_negative_float,
    disambiguate_default_node_id,
    NetworkStatusResponse,
    NodeState,
    NodeStatusResponse,
    OpenAIChatCompletionRequest,
    OpenAIImageGenerationRequest,
    OpenAIModelListResponse,
    OpenAIModelObject,
    OpenAIVideoGenerationRequest,
    PeerNodeInfo,
    PeerRole,
    RoomLobbyItem,
    StartNodeRequest,
    SystemMemoryResponse,
    normalize_model_modality,
    resolve_local_ipc_token,
    validate_room_id,
)
from shard_engine.planner import (
    ClusterExecutionPlan,
    ComputeTier,
    NodeCapability,
    compute_tier_weight,
    plan_cluster_execution,
)
from shard_engine.tracker_client import (
    AnnounceAssignment,
    SignalingTrackerClient,
    TrackerUnreachableError,
    extract_tracker_error_detail,
    hash_room_key,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("shardai.main")

_DIAGNOSTIC_CODE_EXCEPTION_TYPES: tuple[type[BaseException], ...] = (
    NameError,
    UnboundLocalError,
    AttributeError,
    TypeError,
    KeyError,
)


def _configure_file_logging(log_dir: Path | None = None) -> Path | None:
    """Attach a rotating UTF-8 log file handler under `~/.shardai/logs/core-engine.log`."""
    try:
        resolved_dir = log_dir
        if resolved_dir is None:
            env_dir = os.getenv("SHARDAI_LOG_DIR", "").strip()
            resolved_dir = (
                Path(env_dir).expanduser()
                if env_dir
                else (Path.home() / ".shardai" / "logs")
            )
        resolved_dir.mkdir(parents=True, exist_ok=True)
        log_file = resolved_dir / "core-engine.log"
        resolved_target = str(log_file.resolve())
        root_logger = logging.getLogger()
        for existing in root_logger.handlers:
            if isinstance(existing, RotatingFileHandler) and (
                getattr(existing, "baseFilename", None) == resolved_target
            ):
                return log_file
        file_handler = RotatingFileHandler(
            resolved_target,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root_logger.addHandler(file_handler)
        return log_file
    except OSError:
        return None


def _format_diagnostic_runtime_error(exc: Exception) -> str:
    """Format unexpected code/library errors with `(basename.py:line in func)` without leaking paths."""
    base_msg = str(exc) or exc.__class__.__name__
    if not isinstance(exc, _DIAGNOSTIC_CODE_EXCEPTION_TYPES):
        return base_msg
    tb = exc.__traceback__
    if tb is None:
        return f"{exc.__class__.__name__}: {base_msg}"
    while tb.tb_next is not None:
        tb = tb.tb_next
    frame = tb.tb_frame
    filename = Path(frame.f_code.co_filename).name
    func_name = frame.f_code.co_name
    return f"{exc.__class__.__name__}: {base_msg} ({filename}:{tb.tb_lineno} in {func_name})"


_configure_file_logging()

NATIVE_STREAM_QUEUE_MAXSIZE: int = 64
NATIVE_STREAM_CANCEL_JOIN_TIMEOUT_SECONDS: float = 2.0


class UnknownInferenceRequestError(RuntimeError):
    """Raised when a token/heartbeat frame targets an unknown or already-closed request.

    Every P2P transport (TCP, QUIC, relay) maps exceptions raised by the frame handler
    to a NACK, so raising this lets the sender (e.g. a Head Node streaming tokens to an
    aborted proxy requester) detect the cancellation and stop generating promptly.
    """


class _PipelineStopRequested(Exception):
    """Internal signal raised when `stop_event` cancels an in-flight pipeline wait."""


class _ClosableStreamingResponse(StreamingResponse):
    """StreamingResponse that triggers a stop callback and closes its async iterator on teardown."""

    def __init__(
        self,
        content: ContentStream,
        status_code: int = 200,
        headers: Mapping[str, str] | None = None,
        media_type: str | None = None,
        background: BackgroundTask | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(
            content=content,
            status_code=status_code,
            headers=headers,
            media_type=media_type,
            background=background,
        )
        self._on_close: Callable[[], None] | None = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            if self._on_close is not None:
                try:
                    self._on_close()
                except Exception:
                    pass
            aclose = getattr(self.body_iterator, "aclose", None)
            if callable(aclose):
                try:
                    await asyncio.wait_for(
                        aclose(),
                        timeout=NATIVE_STREAM_CANCEL_JOIN_TIMEOUT_SECONDS,
                    )
                except (Exception, asyncio.CancelledError):
                    pass


def _extract_chat_messages_dicts(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    """Convert OpenAI `ChatMessage` models into normalized `{role, content}` dicts.

    Preserves OpenAI Vision multimodal content arrays containing `image_url` parts while
    keeping plain string `content` for text-only messages.
    """
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg.content, str):
            text = msg.content.strip()
            if text:
                normalized.append({"role": msg.role, "content": text})
            continue

        blocks: list[dict[str, Any]] = []
        has_image = False
        text_parts: list[str] = []
        for raw_block in msg.content:
            if not isinstance(raw_block, dict):
                continue
            block_type = str(raw_block.get("type") or "").strip().lower()
            if block_type == "image_url":
                raw_image_url = raw_block.get("image_url")
                image_obj: dict[str, Any] | None = None
                if isinstance(raw_image_url, dict):
                    url_val = str(raw_image_url.get("url") or "").strip()
                    if url_val:
                        image_obj = {"url": url_val}
                        detail = raw_image_url.get("detail")
                        if isinstance(detail, str) and detail.strip():
                            image_obj["detail"] = detail.strip()
                elif isinstance(raw_image_url, str) and raw_image_url.strip():
                    image_obj = {"url": raw_image_url.strip()}
                if image_obj is not None:
                    has_image = True
                    blocks.append({"type": "image_url", "image_url": image_obj})
            else:
                raw_text = raw_block.get("text")
                text_val = str(raw_text).strip() if raw_text is not None else ""
                if text_val:
                    text_parts.append(text_val)
                    blocks.append({"type": block_type or "text", "text": text_val})

        if has_image:
            normalized.append({"role": msg.role, "content": blocks})
        elif text_parts:
            normalized.append({"role": msg.role, "content": " ".join(text_parts)})

    return normalized or [{"role": "user", "content": "Hello"}]


def _extract_prompt_from_messages(messages: list[ChatMessage]) -> str:
    """Flatten OpenAI chat messages into a single prompt string for fallback tokenizers."""
    parts: list[str] = []
    for item in _extract_chat_messages_dicts(messages):
        content = item.get("content")
        if isinstance(content, list):
            flat_items: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "image_url":
                    flat_items.append("[image]")
                elif "text" in block:
                    text_val = str(block.get("text") or "").strip()
                    if text_val:
                        flat_items.append(text_val)
            parts.append(f"[{item['role']}] {' '.join(flat_items)}".strip())
        else:
            parts.append(f"[{item['role']}] {content}")
    return "\n".join(parts) if parts else "Hello"


def _normalize_ip_host(host: str) -> str:
    """Strip whitespace and optional `[...]` brackets around an IPv6 literal."""
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        inner = cleaned[1:-1].strip()
        if inner:
            try:
                addr = ipaddress.ip_address(inner.split("%", 1)[0])
                if addr.version == 6:
                    return inner
            except ValueError:
                pass
    return cleaned


def _parse_comparable_ip(
    ip_str: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse an IPv4 or IPv6 literal into a canonical address, unwrapping IPv4-mapped IPv6."""
    cleaned = ip_str.strip()
    if not cleaned:
        return None
    if cleaned.startswith("[") or cleaned.endswith("]"):
        if not (cleaned.startswith("[") and cleaned.endswith("]")):
            return None
        inner = cleaned[1:-1].strip()
        if not inner:
            return None
        ip_base, sep, zone = inner.partition("%")
        if sep and not zone:
            return None
        try:
            addr = ipaddress.ip_address(ip_base)
        except ValueError:
            return None
        if addr.version != 6:
            return None
    else:
        ip_base, sep, zone = cleaned.partition("%")
        if sep and not zone:
            return None
        try:
            addr = ipaddress.ip_address(ip_base)
        except ValueError:
            return None
        if sep and addr.version != 6:
            return None

    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _resolve_advertise_ip(
    target_peer_ip: str,
    target_peer_port: int,
    *,
    public_ip: str | None = None,
) -> str:
    """Resolve the local IPv4 or IPv6 address reachable by `target_peer_ip` for return frames."""
    explicit_ip = os.getenv("SHARDAI_ADVERTISE_IP", "").strip()
    if explicit_ip:
        return _normalize_ip_host(explicit_ip)

    cleaned_target = _normalize_ip_host(target_peer_ip)
    if cleaned_target.startswith("127.") or cleaned_target.lower() == "localhost":
        return "127.0.0.1"

    target_addr: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        target_addr = ipaddress.ip_address(cleaned_target.split("%", 1)[0])
    except ValueError:
        target_addr = None

    effective_public_ip = public_ip if public_ip is not None else runtime.public_ip
    if effective_public_ip and target_addr is not None and target_addr.is_global:
        try:
            pub_addr = ipaddress.ip_address(
                _normalize_ip_host(effective_public_ip).split("%", 1)[0]
            )
            if pub_addr.version == 6 and target_addr.version == 6:
                return str(pub_addr)
            if pub_addr.version == 4:
                return str(pub_addr)
        except ValueError:
            pass

    if target_addr is not None and target_addr.version == 6:
        sock_v6 = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        try:
            sock_v6.connect((str(target_addr), target_peer_port))
            raw_local_v6 = str(sock_v6.getsockname()[0]).split("%", 1)[0]
            local_v6_addr = ipaddress.ip_address(raw_local_v6)
            if not local_v6_addr.is_unspecified:
                return str(local_v6_addr)
            return "::1"
        except (OSError, ValueError, OverflowError):
            return "::1"
        finally:
            sock_v6.close()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((cleaned_target, target_peer_port))
        raw_local_v4 = str(sock.getsockname()[0])
        if raw_local_v4 == "0.0.0.0":
            return "127.0.0.1"
        return raw_local_v4
    except (OSError, ValueError, OverflowError):
        return "127.0.0.1"
    finally:
        sock.close()


async def _scan_all_lan_beacons(
    udp_timeout_seconds: float = 0.2,
    zeroconf_wait_seconds: float = 0.0,
) -> list[dict[str, Any]]:
    """Merge LAN peers from the UDP multicast probe and zeroconf DNS-SD browser.

    Deduplicated by `node_id`; non-loopback UDP source IPs win over Zeroconf so a
    virtual adapter on the sender does not override the proven LAN subnet IP, while
    Zeroconf still overrides loopback (`127.0.0.1`) self-entries and fills missing metadata.
    """
    udp_task = asyncio.create_task(
        lan_mdns_service.scan_lan_rooms(timeout_seconds=udp_timeout_seconds)
    )
    zc_beacons: list[dict[str, Any]] = []
    try:
        zc_beacons = await zeroconf_discovery.discover_peers(wait_seconds=zeroconf_wait_seconds)
    except Exception as exc:
        logger.debug("Zeroconf discovery error: %s", exc)
    udp_beacons: list[dict[str, Any]] = []
    try:
        udp_beacons = await udp_task
    except Exception as exc:
        logger.debug("UDP LAN scan error: %s", exc)

    def _is_routable_non_loopback_ip(raw_ip: Any) -> bool:
        if not isinstance(raw_ip, str) or not raw_ip.strip():
            return False
        parsed = _parse_comparable_ip(raw_ip)
        return bool(
            parsed is not None
            and not parsed.is_loopback
            and not parsed.is_unspecified
            and not parsed.is_multicast
            and not parsed.is_link_local
        )

    udp_by_id: dict[str, dict[str, Any]] = {}
    for beacon in udp_beacons:
        node_key = str(beacon.get("node_id") or "")
        if not node_key:
            continue
        existing = udp_by_id.get(node_key)
        if existing is None or (
            _is_routable_non_loopback_ip(beacon.get("ip_address"))
            and not _is_routable_non_loopback_ip(existing.get("ip_address"))
        ):
            udp_by_id[node_key] = beacon

    zc_by_id: dict[str, dict[str, Any]] = {}
    for beacon in zc_beacons:
        node_key = str(beacon.get("node_id") or "")
        if node_key:
            zc_by_id[node_key] = beacon

    merged: dict[str, dict[str, Any]] = {}
    for node_key in [*udp_by_id.keys(), *zc_by_id.keys()]:
        if node_key in merged:
            continue
        udp_entry = udp_by_id.get(node_key)
        zc_entry = zc_by_id.get(node_key)
        if udp_entry is not None and _is_routable_non_loopback_ip(
            udp_entry.get("ip_address")
        ):
            merged[node_key] = udp_entry
        elif zc_entry is not None:
            merged[node_key] = zc_entry
        elif udp_entry is not None:
            merged[node_key] = udp_entry
    return list(merged.values())


MAX_LAN_BEACON_RAM_GB: float = 65536.0


def _parse_beacon_int(value: Any, *, minimum: int, maximum: int) -> int:
    """Parse an untrusted beacon field as an integer clamped to `[minimum, maximum]`."""
    if value is None or isinstance(value, bool):
        raise TypeError("Beacon integer field must not be None or bool")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Beacon integer field must be finite")
        parsed = int(value)
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Beacon integer field must not be empty")
        parsed = int(cleaned)
    elif isinstance(value, int):
        parsed = value
    else:
        parsed = int(value)
    return max(minimum, min(maximum, parsed))


def _safe_beacon_int(
    value: Any,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    """Parse an untrusted beacon integer field, returning clamped `default` on invalid input."""
    try:
        return _parse_beacon_int(value, minimum=minimum, maximum=maximum)
    except (TypeError, ValueError, OverflowError):
        return max(minimum, min(maximum, default))


def _safe_beacon_float(
    value: Any,
    *,
    default: float = 0.0,
    minimum: float = 0.0,
    maximum: float = MAX_LAN_BEACON_RAM_GB,
) -> float:
    """Parse an untrusted beacon float as finite and clamped to `[minimum, maximum]`."""
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(parsed):
        return default
    return max(minimum, min(maximum, parsed))


def _parse_beacon_port(value: Any) -> int:
    """Validate an untrusted beacon `p2p_port` as a strict integer in `1..65535`."""
    if isinstance(value, bool):
        raise ValueError("p2p_port must be an integer, not bool")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError("p2p_port must be a finite integer")
        port = int(value)
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("p2p_port must not be empty")
        port = int(cleaned)
    elif isinstance(value, int):
        port = value
    else:
        raise TypeError(f"Unsupported p2p_port type: {type(value).__name__}")
    if not (1 <= port <= 65535):
        raise ValueError(f"p2p_port out of range: {port}")
    return port


def _beacon_to_peer(beacon: dict[str, Any], room_id: str, total_layers: int) -> PeerNodeInfo:
    """Convert a LAN beacon dict (UDP or zeroconf) into a routable `PeerNodeInfo`."""
    raw_node_id = beacon.get("node_id")
    if not isinstance(raw_node_id, str) or not raw_node_id.strip():
        raise ValueError("Beacon node_id must be a non-empty string")
    bounded_total_layers = _safe_beacon_int(
        total_layers,
        default=32,
        minimum=1,
        maximum=MAX_MODEL_LAYERS,
    )
    port = _parse_beacon_port(beacon["p2p_port"]) if "p2p_port" in beacon else 49152
    shard_start = _safe_beacon_int(
        beacon.get("shard_layer_start"),
        default=0,
        minimum=0,
        maximum=bounded_total_layers - 1,
    )
    shard_end = _safe_beacon_int(
        beacon.get("shard_layer_end"),
        default=bounded_total_layers - 1,
        minimum=shard_start,
        maximum=bounded_total_layers - 1,
    )
    raw_role = str(beacon.get("role") or PeerRole.PRIMARY.value).lower()
    return PeerNodeInfo(
        peer_id=raw_node_id.strip(),
        ip_address=str(beacon.get("ip_address") or "127.0.0.1"),
        port=port,
        shard_layer_start=shard_start,
        shard_layer_end=shard_end,
        role=PeerRole.BACKUP if raw_role == PeerRole.BACKUP.value else PeerRole.PRIMARY,
        available_vram_mb=0,
        available_ram_gb=_safe_beacon_float(beacon.get("ram_gb")),
        room_id=room_id,
    )


def _normalize_model_key(model_id: str | None) -> str:
    """Normalize a model identifier for case-insensitive room and peer matching."""
    if not isinstance(model_id, str):
        return ""
    return normalize_hf_repo_id(model_id).strip().casefold()


def _build_private_lan_auth(
    *,
    room_key_hash: str | None,
    room_id: str,
    node_id: str,
    model: str,
    p2p_port: int,
    shard_layer_start: int,
    shard_layer_end: int,
    seed_port: int | None = None,
) -> tuple[str | None, Mapping[str, str] | None]:
    """Compute `(primary_room_auth_token, tokens_by_ip)` for a private-room LAN beacon."""
    if not room_key_hash or not room_key_hash.strip():
        return None, None
    local_ips = _mdns_discovery._list_local_ipv4_addresses()
    primary_ip = (local_ips or ["127.0.0.1"])[0]
    tokens_by_ip = build_lan_beacon_auth_tokens_by_ip(
        room_key_hash,
        room_id=room_id,
        node_id=node_id,
        model=model,
        p2p_port=p2p_port,
        shard_layer_start=shard_layer_start,
        shard_layer_end=shard_layer_end,
        ip_addresses=["127.0.0.1", *local_ips],
        seed_port=seed_port,
    )
    canonical_primary = normalize_canonical_ip(primary_ip) or primary_ip
    primary_token = tokens_by_ip.get(canonical_primary)
    if not primary_token:
        primary_token = compute_lan_beacon_auth_token(
            room_key_hash,
            room_id=room_id,
            node_id=node_id,
            model=model,
            p2p_port=p2p_port,
            shard_layer_start=shard_layer_start,
            shard_layer_end=shard_layer_end,
            ip_address=primary_ip,
            seed_port=seed_port,
        )
    return primary_token, tokens_by_ip


def _lan_peers_for_room(
    beacons: list[dict[str, Any]],
    room_id: str,
    self_node_id: str | None,
    total_layers: int,
    model_id: str | None = None,
    is_private: bool = False,
    room_key_hash: str | None = None,
) -> list[PeerNodeInfo]:
    """Filter LAN beacons to valid peers in `room_id` matching `model_id` (excluding this node)."""
    requires_private_auth = bool(is_private or room_key_hash is not None)
    normalized_room_key_hash = (
        room_key_hash.strip()
        if isinstance(room_key_hash, str) and room_key_hash.strip()
        else None
    )
    if requires_private_auth and normalized_room_key_hash is None:
        return []

    bounded_total_layers = _safe_beacon_int(
        total_layers,
        default=32,
        minimum=1,
        maximum=MAX_MODEL_LAYERS,
    )
    peers: list[PeerNodeInfo] = []
    seen: set[str] = set()
    target_room = room_id.strip() or "public"
    target_model = _normalize_model_key(model_id)
    for beacon in beacons:
        if not isinstance(beacon, Mapping):
            continue
        raw_peer_id = beacon.get("node_id")
        peer_id = raw_peer_id.strip() if isinstance(raw_peer_id, str) else ""
        raw_beacon_room = beacon.get("room_id")
        beacon_room = (
            raw_beacon_room.strip()
            if isinstance(raw_beacon_room, str) and raw_beacon_room.strip()
            else "public"
        )
        raw_beacon_model = beacon.get("model")
        beacon_model = _normalize_model_key(
            raw_beacon_model if isinstance(raw_beacon_model, str) else None
        )
        if (
            not peer_id
            or peer_id == self_node_id
            or peer_id in seen
            or beacon_room != target_room
        ):
            continue
        if target_model:
            if beacon_model:
                if beacon_model != target_model:
                    continue
            elif beacon_room == "public":
                continue
        if requires_private_auth:
            assert normalized_room_key_hash is not None
            if not verify_lan_beacon_auth_token(dict(beacon), normalized_room_key_hash):
                continue
        elif bool(beacon.get("is_private", False)):
            continue
        try:
            peer = _beacon_to_peer(dict(beacon), target_room, bounded_total_layers)
        except (ValueError, TypeError, OverflowError, ValidationError) as exc:
            logger.warning("Skipping malformed LAN beacon %r: %s", peer_id, exc)
            continue
        seen.add(peer_id)
        peers.append(peer)
    return peers


def _extract_lan_seed_urls(
    beacons: list[dict[str, Any]],
    *,
    room_id: str,
    self_node_id: str | None,
    model_id: str | None,
    is_private: bool = False,
    room_key_hash: str | None = None,
) -> list[str]:
    """Return authenticated LAN seed base URLs (`http://ip:seed_port`) from room beacons."""
    requires_private_auth = bool(is_private or room_key_hash is not None)
    normalized_hash = (
        room_key_hash.strip()
        if isinstance(room_key_hash, str) and room_key_hash.strip()
        else None
    )
    if requires_private_auth and normalized_hash is None:
        return []

    target_room = room_id.strip() or "public"
    target_model = _normalize_model_key(model_id)
    urls: list[str] = []
    seen_peers: set[str] = set()
    for beacon in beacons:
        if not isinstance(beacon, Mapping):
            continue
        raw_peer_id = beacon.get("node_id")
        peer_id = raw_peer_id.strip() if isinstance(raw_peer_id, str) else ""
        raw_room = beacon.get("room_id")
        beacon_room = raw_room.strip() if isinstance(raw_room, str) and raw_room.strip() else "public"
        raw_model = beacon.get("model")
        beacon_model = _normalize_model_key(raw_model if isinstance(raw_model, str) else None)
        if not peer_id or peer_id == self_node_id or peer_id in seen_peers or beacon_room != target_room:
            continue
        if target_model:
            if beacon_model and beacon_model != target_model:
                continue
            if not beacon_model and beacon_room == "public":
                continue
        if requires_private_auth:
            assert normalized_hash is not None
            if not verify_lan_beacon_auth_token(dict(beacon), normalized_hash):
                continue
        elif bool(beacon.get("is_private", False)):
            continue

        raw_seed_port = beacon.get("seed_port")
        seed_port = _safe_beacon_int(raw_seed_port, default=0, minimum=0, maximum=65535)
        ip = _mdns_discovery.normalize_canonical_ip(str(beacon.get("ip_address") or ""))
        if seed_port <= 0 or ip is None:
            continue
        seen_peers.add(peer_id)
        host_fmt = f"[{ip}]" if ":" in ip else ip
        urls.append(f"http://{host_fmt}:{seed_port}")
    return urls


def _first_uncovered_layer(peers: list[PeerNodeInfo], total_layers: int) -> int | None:
    """Return the first model layer not hosted by any LAN peer (None if fully covered)."""
    covered: set[int] = set()
    for peer in peers:
        covered.update(
            range(max(0, peer.shard_layer_start), min(total_layers, peer.shard_layer_end + 1))
        )
    for layer_idx in range(total_layers):
        if layer_idx not in covered:
            return layer_idx
    return None


def _allocate_swarm_layer_range(
    total_layers: int,
    max_layers_can_hold: int,
    peers: Sequence[PeerNodeInfo],
) -> tuple[int, int, PeerRole]:
    """Allocate `(start_layer, end_layer, role)` dynamically by RAM capacity across N peers.

    Mirrors the Cloud Signaling Tracker's `O(N)` layer orchestrator so public/LAN swarms
    scale cleanly from 2 to 100+ heterogeneous RAM peers without fixed percentage splits:
    - Case 1 (Coverage < 100%): assigns the next contiguous uncovered range up to `capacity`
      with `PeerRole.PRIMARY`.
    - Case 2 (Coverage == 100%): slides a window of size `capacity` using a monotonic deque
      to reinforce the lowest-redundancy layer span with `PeerRole.BACKUP`.
    """
    safe_total = max(1, int(total_layers))
    capacity = max(1, min(int(max_layers_can_hold), safe_total))
    counts = [0] * safe_total

    for peer in peers:
        s = int(peer.shard_layer_start)
        e = int(peer.shard_layer_end)
        if e < 0 or s >= safe_total or e < s:
            continue
        clamped_s = max(0, s)
        clamped_e = min(safe_total - 1, e)
        for layer_idx in range(clamped_s, clamped_e + 1):
            counts[layer_idx] += 1

    first_uncovered = next((idx for idx, cnt in enumerate(counts) if cnt == 0), None)
    if first_uncovered is not None:
        end_layer = first_uncovered
        while (
            end_layer + 1 < safe_total
            and counts[end_layer + 1] == 0
            and (end_layer - first_uncovered + 1) < capacity
        ):
            end_layer += 1
        return first_uncovered, end_layer, PeerRole.PRIMARY

    min_deque: deque[int] = deque()
    window_sum = 0
    best_start = 0
    best_sum: float = math.inf
    best_min_layer: float = math.inf

    for idx in range(safe_total):
        cnt = counts[idx]
        window_sum += cnt
        if idx >= capacity:
            window_sum -= counts[idx - capacity]

        while min_deque and counts[min_deque[-1]] >= cnt:
            min_deque.pop()
        min_deque.append(idx)

        window_start = idx - capacity + 1
        if min_deque[0] < window_start:
            min_deque.popleft()

        if window_start >= 0:
            window_min = counts[min_deque[0]]
            if window_sum < best_sum or (
                window_sum == best_sum and window_min < best_min_layer
            ):
                best_sum = float(window_sum)
                best_min_layer = float(window_min)
                best_start = window_start

    return best_start, best_start + capacity - 1, PeerRole.BACKUP


def _lan_discovery_wait_seconds() -> float:
    """How long to listen for zeroconf answers before deciding LAN vs Solo on startup."""
    try:
        return max(0.0, float(os.getenv("SHARDAI_LAN_DISCOVERY_WAIT_SECONDS", "1.5")))
    except ValueError:
        return 1.5


def _heartbeat_interval_seconds() -> float:
    """Return the Signaling Tracker heartbeat re-announce interval (strictly < 60s TTL)."""
    try:
        configured = float(os.getenv("SHARDAI_HEARTBEAT_INTERVAL_SECONDS", "25.0"))
        return max(0.05, min(50.0, configured))
    except ValueError:
        return 25.0


_MAX_FAILOVER_TRACKED_PEERS: int = 256
_MAX_CONCURRENT_PROXIED_TASKS: int = 16
_MAX_CONCURRENT_TENSOR_BUNDLE_TASKS: int = 16
_PEER_ROUTE_TTL_SECONDS: float = 300.0
_MAX_PEER_ROUTES: int = 256


def _is_lan_or_loopback_ip(ip: str) -> bool:
    """Return True if `ip` is a loopback, private RFC1918/ULA, or link-local address."""
    cleaned = _normalize_ip_host(ip).split("%", 1)[0]
    if not cleaned:
        return True
    if cleaned.lower() == "localhost":
        return True
    addr = _parse_comparable_ip(ip)
    if addr is None:
        return False
    return bool(addr.is_loopback or addr.is_private or addr.is_link_local)


def _normalize_rtt_ms(rtt_ms: Any) -> float | None:
    """Return a finite float RTT in milliseconds, or `None` for invalid/non-finite inputs."""
    if rtt_ms is None or isinstance(rtt_ms, bool):
        return None
    try:
        numeric_rtt = float(rtt_ms)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric_rtt):
        return None
    return numeric_rtt


MAX_P2P_MEDIA_ARTIFACT_BYTES: int = 128 * 1024 * 1024

_MIME_TO_MEDIA_EXT: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
}


def _read_bounded_p2p_media_bytes(file_path: Path) -> tuple[bytes, int]:
    """Read a generated media artifact if present, non-empty, and within P2P safety bounds."""
    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Generated media artifact file is missing.",
        )
    file_size = file_path.stat().st_size
    if file_size <= 0:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Generated media artifact file is empty.",
        )
    if file_size > MAX_P2P_MEDIA_ARTIFACT_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Generated media artifact ({file_size} bytes) exceeds P2P "
                f"transfer limit ({MAX_P2P_MEDIA_ARTIFACT_BYTES} bytes)."
            ),
        )
    return file_path.read_bytes(), file_size


def _chunk_str(text: str, chunk_size: int) -> list[str]:
    """Split `text` into bounded slices of at most `chunk_size` characters."""
    if not text:
        return [""]
    size = max(1, chunk_size)
    return [text[i : i + size] for i in range(0, len(text), size)]


class LocalNodeRuntime:
    """Encapsulates runtime state, session auth, P2P listener, and model shard pipeline."""

    def __init__(self) -> None:
        self.state: NodeState = NodeState.STOPPED
        self.instance_id_suffix: str = secrets.token_hex(4)
        self.node_id: str | None = None
        self.model_id: str | None = None
        self.model_path: str | None = None
        self.mmproj_path: str | None = None
        self.modality: CatalogModelModality | None = None
        self.network_mode: NetworkMode | None = None
        self.room_id: str | None = None
        self.room_key_hash: str | None = None
        self.is_private: bool = False
        self.is_unlisted: bool = False
        self.role: PeerRole = PeerRole.PRIMARY
        self.backend: ComputeBackend | None = None
        self.p2p_listen_port: int | None = None
        self.p2p_bind_host: str | None = None
        self.n_layers: int = 0
        self.shard_layer_start: int = 0
        self.shard_layer_end: int = 15
        self.total_layers: int = 32
        self.peers: list[PeerNodeInfo] = []
        self._last_lan_peers: list[PeerNodeInfo] = []
        self.session_token: str | None = None
        self.coverage_percent: float = 0.0
        self.is_swarm_ready: bool = False
        # Offline / Solo Mode state (auto-fallback chain: Cloud -> LAN -> Solo)
        self.network_status: NetworkStatus | None = None
        self.last_tracker_reachable: bool | None = None
        self.use_mmap: bool = False
        self.ssd_offload_active: bool = False
        self.source_type: ModelSourceType | None = None
        self.model_fingerprint: str | None = None
        self._active_start_request: StartNodeRequest | None = None
        self._active_max_layers_can_hold: int = 0
        self.last_cluster_plan: ClusterExecutionPlan | None = None
        self.is_entry_only: bool = False
        self._lan_seed_server: LanSeedHttpServer | None = None
        self.lan_seed_port: int | None = None
        self._last_heartbeat_at: float = 0.0
        self._coverage_poll_task: asyncio.Task[None] | None = None
        self.memory_manager: ShardMemoryManager = ShardMemoryManager()
        self.model_downloader: ModelDownloader = ModelDownloader()
        self.model_runner: ShardModelRunner | None = None
        self.p2p_server: asyncio.AbstractServer | None = None
        self.pending_token_queues: dict[str, asyncio.Queue[DecodedTokenFrame]] = {}
        self.pending_proxy_queues: dict[
            str,
            asyncio.Queue[
                DecodedTokenFrame | InferenceErrorFrame | InferenceHeartbeatFrame
            ],
        ] = {}
        self.pending_tensor_bundle_queues: dict[
            str, asyncio.Queue[TensorBundleFrame | InferenceErrorFrame]
        ] = {}
        self._spec_verify_next_peers: dict[str, PeerNodeInfo] = {}
        self._compute_tier_cache: str | None = None
        self._proxied_inference_tasks: set[asyncio.Task[None]] = set()
        self._tensor_bundle_tasks: set[asyncio.Task[None]] = set()
        self.active_request_steps: dict[str, int] = {}
        self.single_peer_token_timeout_seconds: float = float(
            os.getenv("SHARDAI_SINGLE_PEER_TIMEOUT_SECONDS", "90.0")
        )
        self.prefill_token_timeout_seconds: float = float(
            os.getenv("SHARDAI_PREFILL_TIMEOUT_SECONDS", "180.0")
        )
        self.failover_token_timeout_seconds: float = float(
            os.getenv("SHARDAI_FAILOVER_TIMEOUT_SECONDS", "45.0")
        )
        self.proxy_heartbeat_interval_seconds: float = float(
            os.getenv("SHARDAI_PROXY_HEARTBEAT_INTERVAL_SECONDS", "5.0")
        )
        self.sse_keepalive_interval_seconds: float = float(
            os.getenv("SHARDAI_SSE_KEEPALIVE_INTERVAL_SECONDS", "15.0")
        )
        self._peer_step_ema_ms: dict[str, float] = {}
        self.failed_peer_cooldown_seconds: float = 60.0
        self._evicted_peers: dict[str, tuple[float, str, int]] = {}
        self._promoted_peer_ids: dict[str, float] = {}
        self.public_ip: str | None = None
        self.relay_client: RelayClient = RelayClient()
        self.quic_transport: IrohP2PTransport = IrohP2PTransport()
        self.upnp_mapper: UpnpPortMapper = UpnpPortMapper()
        self.upnp_mapped_port: int | None = None
        self._peer_routes: dict[str, tuple[str, float]] = {}
        self.last_p2p_rtt_ms: float | None = None
        self.p2p_throughput_mbps: float | None = None
        self.room_total_shared_ram_gb: float = 0.0
        self.last_inference_telemetry: InferenceTelemetrySummary | None = None
        self.native_stream_queue_maxsize: int = NATIVE_STREAM_QUEUE_MAXSIZE
        self.native_cancel_wait_timeout_seconds: float = (
            NATIVE_STREAM_CANCEL_JOIN_TIMEOUT_SECONDS
        )
        self._compute_lock: asyncio.Lock | None = None
        self._compute_lock_loop: asyncio.AbstractEventLoop | None = None
        self._pipeline_turn_lock: asyncio.Lock | None = None
        self._pipeline_turn_lock_loop: asyncio.AbstractEventLoop | None = None
        self._queued_pipeline_requests: int = 0
        self._lifecycle_lock: asyncio.Lock | None = None
        self._lifecycle_lock_loop: asyncio.AbstractEventLoop | None = None
        self._last_ondemand_peer_refresh_at: float = 0.0
        self._peer_rtt_ms: dict[str, float] = {}
        self._ondemand_peer_refresh_lock: asyncio.Lock | None = None
        self._ondemand_peer_refresh_lock_loop: asyncio.AbstractEventLoop | None = None
        self.tracker_client: SignalingTrackerClient = SignalingTrackerClient(
            base_url=os.getenv(
                "SHARDAI_TRACKER_URL", "https://network.shardai.online"
            ),
            timeout_seconds=8.0,
            connect_timeout_seconds=4.0,
            max_retries=3,
        )

    def get_compute_lock(self) -> asyncio.Lock:
        """Return the compute serialization lock bound to the active event loop."""
        running_loop = asyncio.get_running_loop()
        if self._compute_lock is None or self._compute_lock_loop is not running_loop:
            self._compute_lock = asyncio.Lock()
            self._compute_lock_loop = running_loop
        return self._compute_lock

    def get_pipeline_turn_lock(self) -> asyncio.Lock:
        """Return the fair FIFO request-turn lock bound to the active event loop."""
        running_loop = asyncio.get_running_loop()
        if (
            self._pipeline_turn_lock is None
            or self._pipeline_turn_lock_loop is not running_loop
        ):
            self._pipeline_turn_lock = asyncio.Lock()
            self._pipeline_turn_lock_loop = running_loop
        return self._pipeline_turn_lock

    @asynccontextmanager
    async def _acquire_pipeline_turn(
        self, stop_event: threading.Event | None = None
    ) -> AsyncIterator[bool]:
        """Acquire the Head pipeline turn lock with responsive stop_event cancellation."""
        turn_lock = self.get_pipeline_turn_lock()
        acquired = False
        self._queued_pipeline_requests += 1
        try:
            while not acquired:
                if stop_event is not None and stop_event.is_set():
                    yield False
                    return
                acquire_task: asyncio.Task[bool] = asyncio.create_task(turn_lock.acquire())
                try:
                    while not acquire_task.done():
                        if stop_event is not None and stop_event.is_set():
                            acquire_task.cancel()
                            try:
                                await acquire_task
                            except asyncio.CancelledError:
                                pass
                            yield False
                            return
                        await asyncio.wait({acquire_task}, timeout=0.1)
                    acquired = acquire_task.result()
                except BaseException:
                    if not acquire_task.done():
                        acquire_task.cancel()
                        try:
                            await acquire_task
                        except asyncio.CancelledError:
                            pass
                    elif not acquire_task.cancelled() and acquire_task.exception() is None:
                        if acquire_task.result():
                            turn_lock.release()
                    raise
        finally:
            self._queued_pipeline_requests = max(0, self._queued_pipeline_requests - 1)

        try:
            yield True
        finally:
            if acquired and turn_lock.locked():
                turn_lock.release()

    def record_peer_step_latency(self, peer_id: str, elapsed_ms: float) -> None:
        """Update bounded exponential moving average step latency for a downstream peer."""
        if not peer_id or elapsed_ms <= 0.0:
            return
        prev = self._peer_step_ema_ms.get(peer_id)
        updated = elapsed_ms if prev is None else (0.7 * prev + 0.3 * elapsed_ms)
        self._peer_step_ema_ms[peer_id] = updated
        while len(self._peer_step_ema_ms) > _MAX_FAILOVER_TRACKED_PEERS:
            oldest = next(iter(self._peer_step_ema_ms))
            self._peer_step_ema_ms.pop(oldest, None)

    def resolve_step_timeout(
        self,
        step_index: int,
        candidate_count: int,
        peer_id: str | None = None,
    ) -> float:
        """Compute adaptive per-step timeout for prefill (step 0), decode, and failover."""
        base = (
            self.single_peer_token_timeout_seconds
            if candidate_count <= 1
            else self.failover_token_timeout_seconds
        )
        # Preserve small explicit timeout overrides used in unit tests verbatim.
        if base < 30.0:
            return base

        effective = base
        if peer_id and peer_id in self._peer_step_ema_ms:
            ema_sec = self._peer_step_ema_ms[peer_id] / 1000.0
            effective = max(effective, min(300.0, ema_sec * 3.0 + 15.0))

        if step_index == 0:
            if candidate_count <= 1:
                effective = max(effective, self.prefill_token_timeout_seconds)
            else:
                effective = max(
                    effective,
                    min(self.prefill_token_timeout_seconds, base * 2.0),
                )
        return effective

    def _should_use_bf16_wire(self, raw_bytes: bytes) -> bool:
        """Return True when hidden-state tensors should use 16-bit bfloat16 wire encoding."""
        if os.getenv("SHARDAI_WIRE_BF16", "true").lower() != "true":
            return False
        if self.model_runner is None or not self.model_runner.is_real_model:
            return False
        return len(raw_bytes) >= AUTO_BF16_WIRE_MIN_BYTES and (len(raw_bytes) % 4) == 0

    def _should_use_int8_wire(
        self,
        raw_bytes: bytes,
        *,
        step_index: int | None = None,
    ) -> bool:
        """Return True when hidden-state tensors should use per-row symmetric INT8 encoding."""
        mode = os.getenv("SHARDAI_WIRE_QUANT", "auto").strip().lower()
        if mode in {"fp32", "bf16", "off", "false", "0"}:
            return False
        if mode == "auto" and step_index == 0:
            return False
        if os.getenv("SHARDAI_WIRE_BF16", "true").lower() != "true" and mode == "auto":
            return False
        if self.model_runner is None or not self.model_runner.is_real_model:
            return False
        if len(raw_bytes) < AUTO_INT8_WIRE_MIN_BYTES or (len(raw_bytes) % 4) != 0:
            return False
        if mode == "int8":
            return True
        return self.network_mode == NetworkMode.INTERNET or congestion_monitor.is_congested

    def get_lifecycle_lock(self) -> asyncio.Lock:
        """Return the lifecycle serialization lock bound to the active event loop."""
        running_loop = asyncio.get_running_loop()
        if self._lifecycle_lock is None or self._lifecycle_lock_loop is not running_loop:
            self._lifecycle_lock = asyncio.Lock()
            self._lifecycle_lock_loop = running_loop
        return self._lifecycle_lock

    @property
    def api_base_url(self) -> str:
        port: int = int(os.getenv("SHARDAI_ENGINE_PORT", "8000"))
        return f"http://127.0.0.1:{port}/v1"

    def record_peer_rtt(self, peer_id: str, rtt_ms: float) -> None:
        """Record an exponentially smoothed peer RTT latency sample in milliseconds."""
        if not peer_id or rtt_ms < 0:
            return
        prev = self._peer_rtt_ms.get(peer_id)
        smoothed = float(rtt_ms) if prev is None else (0.7 * prev + 0.3 * float(rtt_ms))
        self._peer_rtt_ms[peer_id] = round(smoothed, 3)

    def detect_local_compute_tier(self) -> ComputeTier:
        """Detect the active compute tier ('cuda', 'mps', or 'cpu') for this node."""
        runner = getattr(self, "model_runner", None)
        if runner is not None:
            dev = str(getattr(runner, "device", "") or "").lower()
            if "cuda" in dev:
                return "cuda"
            if "mps" in dev or bool(getattr(runner, "using_metal_offload", False)):
                return "mps"
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    def build_cluster_plan(
        self,
        total_layers: int | None = None,
        per_layer_ram_gb: float = 0.25,
        head_overhead_gb: float = 0.0,
    ) -> ClusterExecutionPlan:
        """Build a masterless symmetric ClusterExecutionPlan for the active room."""
        resolved_layers = int(total_layers or self.total_layers or 0)
        if resolved_layers <= 0:
            resolved_layers = max(1, int(self.shard_layer_end or 0))
        local_id = self.node_id or f"local:{self.p2p_listen_port or 49152}"
        local_ram_gb = float(
            getattr(self, "allocated_ram_gb", 0.0)
            or getattr(self._active_start_request, "ram_gb", 0.0)
            or (
                float(getattr(self._active_start_request, "max_ram_mb", 0) or 0) / 1024.0
                if self._active_start_request is not None
                else 0.0
            )
            or 0.0
        )
        local_vram_mb = int(
            getattr(self, "vram_mb", 0)
            or getattr(self._active_start_request, "vram_mb", 0)
            or 0
        )
        local_cap = NodeCapability(
            node_id=local_id,
            available_ram_gb=local_ram_gb,
            available_vram_mb=local_vram_mb,
            compute_tier=self.detect_local_compute_tier(),
            rtt_ms=0.0,
            is_primary=(self.role == PeerRole.PRIMARY),
            is_entry=True,
            is_local=True,
        )
        caps: list[NodeCapability] = [local_cap]
        seen_ids: set[str] = {local_id}
        for peer in self.peers:
            if peer.peer_id in seen_ids:
                continue
            seen_ids.add(peer.peer_id)
            peer_ram = float(getattr(peer, "available_ram_gb", 0.0) or 0.0)
            if peer_ram <= 0.0 and getattr(peer, "available_vram_mb", 0):
                peer_ram = round(float(peer.available_vram_mb) / 1024.0, 3)
            peer_tier_raw = getattr(peer, "compute_tier", None) or (
                "cuda" if int(getattr(peer, "available_vram_mb", 0) or 0) >= 4096 else "cpu"
            )
            peer_tier: ComputeTier = (
                peer_tier_raw if peer_tier_raw in ("cuda", "mps", "cpu") else "cpu"
            )
            peer_rtt = (
                peer.rtt_ms
                if getattr(peer, "rtt_ms", None) is not None
                else self._peer_rtt_ms.get(peer.peer_id)
            )
            caps.append(
                NodeCapability(
                    node_id=peer.peer_id,
                    available_ram_gb=peer_ram,
                    available_vram_mb=int(getattr(peer, "available_vram_mb", 0) or 0),
                    compute_tier=peer_tier,
                    rtt_ms=peer_rtt,
                    is_primary=(peer.role == PeerRole.PRIMARY),
                    is_entry=False,
                    is_local=False,
                )
            )
        return plan_cluster_execution(
            model_id=self.model_id or "",
            capabilities=caps,
            total_layers=resolved_layers,
            per_layer_ram_gb=per_layer_ram_gb,
            head_overhead_gb=head_overhead_gb,
            entry_node_id=local_id,
        )

    def find_candidate_peers_for_next_layer(
        self, completed_layer: int
    ) -> list[PeerNodeInfo]:
        """Return ordered P2P peers covering `completed_layer + 1` (Primary first, then Backups)."""
        target_next_layer: int = completed_layer + 1
        covering = [
            peer
            for peer in self.peers
            if peer.shard_layer_start <= target_next_layer <= peer.shard_layer_end
        ]
        if not covering:
            covering = [p for p in self.peers if p.shard_layer_start > completed_layer]

        # Prioritize role == "primary" (0) over role == "backup" (1), then break ties
        # by lowest measured RTT within the same tier, compute tier, and available VRAM.
        def _effective_rtt(peer: PeerNodeInfo) -> float:
            if getattr(peer, "rtt_ms", None) is not None:
                return float(peer.rtt_ms)  # type: ignore[arg-type]
            if peer.peer_id in self._peer_rtt_ms:
                return self._peer_rtt_ms[peer.peer_id]
            return 9999.0

        covering.sort(
            key=lambda p: (
                0 if p.role == PeerRole.PRIMARY else 1,
                p.shard_layer_start,
                _effective_rtt(p),
                -p.shard_layer_end,
                -compute_tier_weight(getattr(p, "compute_tier", None)),
                -float(getattr(p, "available_vram_mb", 0) or 0),
            )
        )
        return covering

    def find_next_hop_peer(self, completed_layer: int) -> PeerNodeInfo | None:
        """Locate the highest-priority downstream P2P peer for `completed_layer + 1`."""
        candidates = self.find_candidate_peers_for_next_layer(completed_layer)
        return candidates[0] if candidates else None

    def find_head_node_peers(self) -> list[PeerNodeInfo]:
        """Return ordered Head Node peers (`shard_layer_start == 0`), Primary first then largest coverage."""
        head_peers = [peer for peer in self.peers if peer.shard_layer_start == 0]
        head_peers.sort(
            key=lambda p: (
                0 if p.role == PeerRole.PRIMARY else 1,
                -p.shard_layer_end,
            )
        )
        return head_peers

    async def cleanup_proxy_state(self) -> None:
        """Cancel active proxied inference / tensor bundle tasks and clear pending queues."""
        tasks = list(self._proxied_inference_tasks) + list(self._tensor_bundle_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._proxied_inference_tasks.clear()
        self._tensor_bundle_tasks.clear()
        self.pending_proxy_queues.clear()
        self.pending_tensor_bundle_queues.clear()
        self._spec_verify_next_peers.clear()

    def _record_spec_verify_peer(self, request_id: str, peer: PeerNodeInfo) -> None:
        """Track the downstream peer that accepted `spec_verify_in` for `request_id`."""
        self._spec_verify_next_peers[request_id] = peer
        while len(self._spec_verify_next_peers) > 1024:
            oldest_req_id = next(iter(self._spec_verify_next_peers))
            self._spec_verify_next_peers.pop(oldest_req_id, None)

    async def _send_spec_verify_rollback_to_candidates(
        self,
        *,
        request_id: str,
        candidates: list[PeerNodeInfo],
        total_layers: int,
        metadata: dict[str, Any],
        origin_ip: str | None,
        origin_port: int,
        origin_peer_id: str | None,
    ) -> None:
        """Send `spec_verify_rollback` across ordered middle candidates with failover."""
        if not candidates:
            return
        last_err: Exception | None = None
        for cand in candidates:
            resolved_origin_ip = (
                origin_ip
                if origin_ip is not None
                else _resolve_advertise_ip(
                    cand.ip_address,
                    cand.port,
                    public_ip=self.public_ip,
                )
            )
            rb_frame = serialize_tensor_bundle(
                request_id=request_id,
                stage_kind="spec_verify_rollback",
                tensors={},
                origin_ip=resolved_origin_ip,
                origin_port=origin_port,
                current_layer=self.shard_layer_end,
                total_layers=total_layers,
                metadata=dict(metadata),
                origin_peer_id=origin_peer_id,
                use_bfloat16_wire=False,
                force_compression=False,
            )
            try:
                await self.send_frame_to_peer(
                    peer=cand,
                    frame=rb_frame,
                    timeout_seconds=10.0,
                    ack_timeout_seconds=10.0,
                )
                return
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "spec_verify_rollback to %s (%s:%d) failed (%s); trying next middle candidate...",
                    cand.peer_id,
                    cand.ip_address,
                    cand.port,
                    exc,
                )
        raise RuntimeError(
            f"All downstream middle peers failed spec_verify_rollback: {last_err}"
        )

    def _resolve_cached_compute_tier(self) -> Literal["cuda", "mps", "cpu"]:
        """Return the cached local hardware tier (`cuda`, `mps`, or `cpu`)."""
        if self._compute_tier_cache is None:
            tier, _ = detect_local_compute_tier()
            self._compute_tier_cache = tier
        return self._compute_tier_cache  # type: ignore[return-value]

    async def _is_authorized_registered_sender(self) -> bool:
        """Verify the active P2P transport sender belongs to a registered cluster peer."""
        try:
            self._resolve_authenticated_sender_peers()
            return True
        except RuntimeError:
            self._sync_lan_peers_from_zeroconf_cache()
            try:
                self._resolve_authenticated_sender_peers()
                return True
            except RuntimeError:
                if (
                    self._get_authenticated_peer_id() is not None
                    or self.network_status == NetworkStatus.ONLINE
                ):
                    await self._refresh_peers_on_demand_for_auth()
                    try:
                        self._resolve_authenticated_sender_peers()
                        return True
                    except RuntimeError:
                        return False
                return False

    async def _send_tensor_bundle_error_back(
        self,
        *,
        origin_ip: str,
        origin_port: int,
        request_id: str,
        detail: str,
        origin_peer_id: str | None = None,
        status_code: int = 502,
    ) -> None:
        """Best-effort send a terminal inference error frame back to the bundle requester."""
        try:
            err_bytes = serialize_inference_error(
                request_id=request_id,
                status_code=status_code,
                detail=detail[:2000],
            )
            await self._send_to_endpoint(
                ip=origin_ip,
                port=origin_port,
                frame=err_bytes,
                timeout_seconds=10.0,
                target_peer_id=origin_peer_id,
            )
        except Exception as send_exc:
            logger.debug(
                "Could not deliver tensor bundle error for %s to %s:%d: %s",
                request_id,
                origin_ip,
                origin_port,
                send_exc,
            )

    def _has_downstream_dit_peer(self) -> bool:
        """Return True if another downstream peer owns remaining DiT blocks after our shard."""
        if self.model_runner is None:
            return False
        assignment = getattr(self.model_runner, "media_assignment", None)
        if assignment is None or assignment.denoise_block_range is None:
            return False
        denoise_seg = next(
            (s for s in assignment.graph.segments if s.stage_kind == "denoise"),
            None,
        )
        if denoise_seg is None or denoise_seg.total_blocks <= 0:
            return False
        if assignment.denoise_block_range[1] >= (denoise_seg.total_blocks - 1):
            return False
        next_peer = self.find_next_hop_peer(self.shard_layer_end)
        return (
            next_peer is not None
            and next_peer.shard_layer_start <= denoise_seg.layer_end
        )

    @staticmethod
    def _resolve_media_stage_timeout_seconds() -> float:
        """Resolve media stage / hop timeout from `SHARDAI_MEDIA_STAGE_TIMEOUT_SECONDS`."""
        raw = os.getenv("SHARDAI_MEDIA_STAGE_TIMEOUT_SECONDS", "600.0")
        try:
            parsed = float(raw)
        except (TypeError, ValueError):
            return 600.0
        return parsed if (math.isfinite(parsed) and parsed > 0.0) else 600.0

    def _build_remote_dit_hop_callback(
        self,
        loop: asyncio.AbstractEventLoop,
        timeout_seconds: float | None = None,
    ) -> Callable[[dict[str, np.ndarray], dict[str, Any], int, int], dict[str, np.ndarray]] | None:
        """Create a synchronous DiT-hop bridge for worker threads when DiT blocks are split."""
        if not self._has_downstream_dit_peer():
            return None
        hop_timeout = (
            self._resolve_media_stage_timeout_seconds()
            if timeout_seconds is None
            else timeout_seconds
        )

        def _hop(
            tensors: dict[str, np.ndarray],
            metadata: dict[str, Any],
            step_index: int,
            total_steps: int,
        ) -> dict[str, np.ndarray]:
            fut = asyncio.run_coroutine_threadsafe(
                self._send_dit_hop_and_wait(
                    step_index=step_index,
                    total_steps=total_steps,
                    tensors=tensors,
                    metadata=metadata,
                    completed_layer=self.shard_layer_end,
                    timeout_seconds=hop_timeout,
                ),
                loop,
            )
            return fut.result(timeout=hop_timeout + 5.0)

        return _hop

    async def _send_dit_hop_and_wait(
        self,
        *,
        step_index: int,
        total_steps: int,
        tensors: dict[str, np.ndarray],
        metadata: dict[str, Any],
        completed_layer: int,
        timeout_seconds: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Forward intermediate DiT block states downstream and await `dit_block_out`."""
        hop_timeout = (
            self._resolve_media_stage_timeout_seconds()
            if timeout_seconds is None
            else timeout_seconds
        )
        hop_request_id = str(uuid.uuid4())
        resp_queue: asyncio.Queue[TensorBundleFrame | InferenceErrorFrame] = asyncio.Queue(
            maxsize=4
        )
        self.pending_tensor_bundle_queues[hop_request_id] = resp_queue
        try:
            candidates = self.find_candidate_peers_for_next_layer(completed_layer)
            if not candidates:
                raise RuntimeError(
                    f"No downstream DiT peer available after layer {completed_layer}."
                )
            origin_ip = _resolve_advertise_ip(
                candidates[0].ip_address,
                candidates[0].port,
                public_ip=self.public_ip,
            )
            origin_port = self.p2p_listen_port or 49152
            hop_bytes = serialize_tensor_bundle(
                request_id=hop_request_id,
                stage_kind="dit_block_hop",
                tensors=tensors,
                origin_ip=origin_ip,
                origin_port=origin_port,
                current_layer=completed_layer,
                total_layers=self.total_layers,
                step_index=step_index,
                total_steps=max(1, total_steps),
                metadata=metadata,
                origin_peer_id=self.node_id,
                is_response=False,
                use_bfloat16_wire=True,
                force_compression=True,
            )
            await self.send_with_failover(
                completed_layer=completed_layer,
                frame_bytes=hop_bytes,
                timeout_seconds=min(60.0, hop_timeout),
                ack_timeout_seconds=hop_timeout,
            )
            reply = await asyncio.wait_for(resp_queue.get(), timeout=hop_timeout)
            if isinstance(reply, InferenceErrorFrame):
                raise RuntimeError(f"Downstream DiT peer failed: {reply.detail}")
            return reply.tensors
        finally:
            self.pending_tensor_bundle_queues.pop(hop_request_id, None)

    async def handle_incoming_tensor_bundle(self, frame: TensorBundleFrame) -> None:
        """Validate/route incoming `PacketType.TENSOR_BUNDLE` and offload stage work asynchronously."""
        if frame.is_response:
            if not await self._is_authorized_registered_sender():
                raise RuntimeError(
                    f"Rejected TENSOR_BUNDLE response {frame.request_id} from unauthorized peer."
                )
            resp_queue = self.pending_tensor_bundle_queues.get(frame.request_id)
            if resp_queue is None:
                logger.debug(
                    "Dropping TENSOR_BUNDLE response (%s) for inactive request %s.",
                    frame.stage_kind,
                    frame.request_id,
                )
                return
            if not resp_queue.full():
                resp_queue.put_nowait(frame)
            return

        if self.model_runner is None or self.state != NodeState.RUNNING:
            raise RuntimeError(
                "Node is not RUNNING and cannot process incoming TENSOR_BUNDLE stages."
            )

        if frame.stage_kind == "dit_block_hop":
            authorized = await self._is_authorized_registered_sender()
        else:
            authorized = self._is_authorized_activation_origin(
                frame.origin_ip,
                frame.origin_port,
                origin_peer_id=frame.origin_peer_id,
            )
            if not authorized:
                self._sync_lan_peers_from_zeroconf_cache()
                authorized = self._is_authorized_activation_origin(
                    frame.origin_ip,
                    frame.origin_port,
                    origin_peer_id=frame.origin_peer_id,
                )
                if not authorized and (
                    self._get_authenticated_peer_id() is not None
                    or self.network_status == NetworkStatus.ONLINE
                ):
                    await self._refresh_peers_on_demand_for_auth()
                    authorized = self._is_authorized_activation_origin(
                        frame.origin_ip,
                        frame.origin_port,
                        origin_peer_id=frame.origin_peer_id,
                    )

        if not authorized:
            logger.warning(
                "Rejecting TENSOR_BUNDLE (%s) from unauthorized origin %s:%d (peer=%s).",
                frame.stage_kind,
                frame.origin_ip,
                frame.origin_port,
                frame.origin_peer_id,
            )
            raise RuntimeError(
                f"Rejected TENSOR_BUNDLE from unauthorized origin {frame.origin_ip}:{frame.origin_port}."
            )

        if len(self._tensor_bundle_tasks) >= _MAX_CONCURRENT_TENSOR_BUNDLE_TASKS:
            logger.warning(
                "Rejecting incoming TENSOR_BUNDLE (%s) %s: reached max concurrent limit (%d).",
                frame.stage_kind,
                frame.request_id,
                _MAX_CONCURRENT_TENSOR_BUNDLE_TASKS,
            )
            raise RuntimeError(
                "Node reached maximum concurrent tensor bundle capacity."
            )

        if frame.stage_kind not in {
            "text_encode_out",
            "dit_block_hop",
            "vae_decode_in",
            "vlm_prefill_hop",
            "spec_verify_in",
            "spec_verify_rollback",
        }:
            raise RuntimeError(f"Unsupported TENSOR_BUNDLE stage_kind: {frame.stage_kind}")

        media_stages = set(getattr(self.model_runner, "media_stages", []) or [])
        if frame.stage_kind == "text_encode_out" and "denoise" not in media_stages:
            raise RuntimeError(
                f"Node at layers {self.shard_layer_start}..{self.shard_layer_end} "
                f"does not host 'denoise' stage for 'text_encode_out'."
            )

        task: asyncio.Task[None] = asyncio.create_task(
            self._run_tensor_bundle_stage(frame, media_stages)
        )
        self._tensor_bundle_tasks.add(task)
        task.add_done_callback(self._tensor_bundle_tasks.discard)

    async def _run_tensor_bundle_stage(
        self,
        frame: TensorBundleFrame,
        media_stages: set[str],
    ) -> None:
        """Execute heavy media stage work in a tracked background task after ACK."""
        runner = self.model_runner
        if runner is None or self.state != NodeState.RUNNING:
            await self._send_tensor_bundle_error_back(
                origin_ip=frame.origin_ip,
                origin_port=frame.origin_port,
                request_id=frame.request_id,
                detail="Node is not RUNNING and cannot process incoming TENSOR_BUNDLE stages.",
                origin_peer_id=frame.origin_peer_id,
            )
            return

        loop = asyncio.get_running_loop()
        media_timeout = self._resolve_media_stage_timeout_seconds()
        try:
            if frame.stage_kind == "text_encode_out":
                hop_cb = self._build_remote_dit_hop_callback(
                    loop, timeout_seconds=media_timeout
                )
                async with self.get_compute_lock():
                    latents_tensors, denoise_meta = await asyncio.to_thread(
                        runner.run_media_denoise,
                        frame.tensors,
                        frame.metadata,
                        remote_block_hop=hop_cb,
                    )
                    artifact: GeneratedMediaArtifact | None = None
                    if "vae_decode" in media_stages:
                        artifact = await asyncio.to_thread(
                            runner.run_media_vae_decode,
                            latents_tensors,
                            denoise_meta,
                        )
                if artifact is not None:
                    raw_bytes, _ = _read_bounded_p2p_media_bytes(artifact.file_path)
                    resp_bytes = serialize_tensor_bundle(
                        request_id=frame.request_id,
                        stage_kind="media_artifact",
                        tensors={"artifact_bytes": np.frombuffer(raw_bytes, dtype=np.uint8)},
                        origin_ip=frame.origin_ip,
                        origin_port=frame.origin_port,
                        current_layer=self.shard_layer_end,
                        total_layers=self.total_layers,
                        metadata={
                            "media_kind": artifact.media_kind,
                            "mime_type": artifact.mime_type,
                            "width": artifact.width,
                            "height": artifact.height,
                            "num_frames": artifact.num_frames,
                            "ext": artifact.file_path.suffix.lstrip(".") or "png",
                        },
                        origin_peer_id=self.node_id,
                        is_response=True,
                        use_bfloat16_wire=False,
                        force_compression=False,
                    )
                    await self._send_to_endpoint(
                        ip=frame.origin_ip,
                        port=frame.origin_port,
                        frame=resp_bytes,
                        timeout_seconds=min(30.0, media_timeout),
                        ack_timeout_seconds=media_timeout,
                        target_peer_id=frame.origin_peer_id,
                    )
                else:
                    vae_completed_layer = max(self.shard_layer_end, self.total_layers - 2)
                    fwd_bytes = serialize_tensor_bundle(
                        request_id=frame.request_id,
                        stage_kind="vae_decode_in",
                        tensors=latents_tensors,
                        origin_ip=frame.origin_ip,
                        origin_port=frame.origin_port,
                        current_layer=vae_completed_layer,
                        total_layers=self.total_layers,
                        metadata=denoise_meta,
                        origin_peer_id=frame.origin_peer_id,
                        is_response=False,
                        use_bfloat16_wire=True,
                        force_compression=True,
                    )
                    await self.send_with_failover(
                        completed_layer=vae_completed_layer,
                        frame_bytes=fwd_bytes,
                        timeout_seconds=min(60.0, media_timeout),
                        ack_timeout_seconds=media_timeout,
                    )
                return

            if frame.stage_kind == "dit_block_hop":
                async with self.get_compute_lock():
                    out_tensors, out_meta = await asyncio.to_thread(
                        runner.run_media_dit_shard,
                        frame.tensors,
                        frame.metadata,
                    )
                if self._has_downstream_dit_peer():
                    fwd_bytes = serialize_tensor_bundle(
                        request_id=frame.request_id,
                        stage_kind="dit_block_hop",
                        tensors=out_tensors,
                        origin_ip=frame.origin_ip,
                        origin_port=frame.origin_port,
                        current_layer=self.shard_layer_end,
                        total_layers=self.total_layers,
                        step_index=frame.step_index,
                        total_steps=frame.total_steps,
                        metadata=out_meta,
                        origin_peer_id=frame.origin_peer_id,
                        is_response=False,
                        use_bfloat16_wire=True,
                        force_compression=True,
                    )
                    await self.send_with_failover(
                        completed_layer=self.shard_layer_end,
                        frame_bytes=fwd_bytes,
                        timeout_seconds=min(60.0, media_timeout),
                        ack_timeout_seconds=media_timeout,
                    )
                else:
                    resp_bytes = serialize_tensor_bundle(
                        request_id=frame.request_id,
                        stage_kind="dit_block_out",
                        tensors=out_tensors,
                        origin_ip=frame.origin_ip,
                        origin_port=frame.origin_port,
                        current_layer=self.shard_layer_end,
                        total_layers=self.total_layers,
                        step_index=frame.step_index,
                        total_steps=frame.total_steps,
                        metadata=out_meta,
                        origin_peer_id=self.node_id,
                        is_response=True,
                        use_bfloat16_wire=True,
                        force_compression=True,
                    )
                    await self._send_to_endpoint(
                        ip=frame.origin_ip,
                        port=frame.origin_port,
                        frame=resp_bytes,
                        timeout_seconds=min(60.0, media_timeout),
                        ack_timeout_seconds=media_timeout,
                        target_peer_id=frame.origin_peer_id,
                    )
                return

            if frame.stage_kind == "vae_decode_in":
                async with self.get_compute_lock():
                    artifact = await asyncio.to_thread(
                        runner.run_media_vae_decode,
                        frame.tensors,
                        frame.metadata,
                    )
                raw_bytes, _ = _read_bounded_p2p_media_bytes(artifact.file_path)
                resp_bytes = serialize_tensor_bundle(
                    request_id=frame.request_id,
                    stage_kind="media_artifact",
                    tensors={"artifact_bytes": np.frombuffer(raw_bytes, dtype=np.uint8)},
                    origin_ip=frame.origin_ip,
                    origin_port=frame.origin_port,
                    current_layer=self.shard_layer_end,
                    total_layers=self.total_layers,
                    metadata={
                        "media_kind": artifact.media_kind,
                        "mime_type": artifact.mime_type,
                        "width": artifact.width,
                        "height": artifact.height,
                        "num_frames": artifact.num_frames,
                        "ext": artifact.file_path.suffix.lstrip(".") or "png",
                    },
                    origin_peer_id=self.node_id,
                    is_response=True,
                    use_bfloat16_wire=False,
                    force_compression=False,
                )
                await self._send_to_endpoint(
                    ip=frame.origin_ip,
                    port=frame.origin_port,
                    frame=resp_bytes,
                    timeout_seconds=min(30.0, media_timeout),
                    ack_timeout_seconds=media_timeout,
                    target_peer_id=frame.origin_peer_id,
                )
                return
            if frame.stage_kind == "vlm_prefill_hop":
                hidden_arr = np.asarray(frame.tensors["hidden_states"], dtype=np.float32)
                hidden_shape = (int(hidden_arr.shape[0]), int(hidden_arr.shape[1]))
                mrope_arr = frame.tensors.get("mrope_positions")
                raw_spans = frame.metadata.get("non_causal_spans") or []
                spans: list[tuple[int, int]] = [
                    (int(s[0]), int(s[1]))
                    for s in raw_spans
                    if isinstance(s, (list, tuple)) and len(s) == 2
                ]
                bundle_step = int(frame.metadata.get("step_index", 0) or 0)
                bundle_max_tokens = int(frame.metadata.get("max_tokens", 16) or 16)
                bundle_temp = float(frame.metadata.get("temperature", 0.7))
                bundle_total_layers = int(frame.metadata.get("total_layers") or self.total_layers)

                async with self.get_compute_lock():
                    out_bytes, out_shape = await asyncio.to_thread(
                        runner.forward_pass,
                        hidden_arr.tobytes(),
                        shape=hidden_shape,
                        request_id=frame.request_id,
                        step_index=bundle_step,
                        mrope_positions=mrope_arr,
                        non_causal_spans=spans,
                    )

                completed_layer = self.shard_layer_end
                is_final_layer = completed_layer >= (bundle_total_layers - 1)
                next_peer = None if is_final_layer else self.find_next_hop_peer(completed_layer)
                if is_final_layer or (not runner.is_real_model and next_peer is None):
                    async with self.get_compute_lock():
                        token_id, token_text, is_eos = await asyncio.to_thread(
                            runner.decode_final_layer_to_token,
                            out_bytes,
                            step_index=bundle_step,
                            max_tokens=bundle_max_tokens,
                            request_id=frame.request_id,
                            temperature=bundle_temp,
                        )
                    token_packet = serialize_decoded_token(
                        request_id=frame.request_id,
                        step_index=bundle_step,
                        token_id=token_id,
                        token_text=token_text,
                        is_eos=is_eos,
                    )
                    await self._send_to_endpoint(
                        ip=frame.origin_ip,
                        port=frame.origin_port,
                        frame=token_packet,
                        target_peer_id=frame.origin_peer_id,
                    )
                    return
                if next_peer is not None:
                    next_candidates = self.find_candidate_peers_for_next_layer(completed_layer)
                    fwd_tensors: dict[str, np.ndarray] = {
                        "hidden_states": np.frombuffer(out_bytes, dtype=np.float32)
                        .reshape(out_shape)
                        .copy()
                    }
                    if mrope_arr is not None:
                        fwd_tensors["mrope_positions"] = np.asarray(mrope_arr, dtype=np.int64)
                    fwd_bytes = serialize_tensor_bundle(
                        request_id=frame.request_id,
                        stage_kind="vlm_prefill_hop",
                        tensors=fwd_tensors,
                        origin_ip=frame.origin_ip,
                        origin_port=frame.origin_port,
                        current_layer=completed_layer,
                        total_layers=bundle_total_layers,
                        metadata=dict(frame.metadata),
                        origin_peer_id=frame.origin_peer_id,
                        use_bfloat16_wire=self._should_use_bf16_wire(out_bytes),
                        force_compression=(self.network_status != NetworkStatus.LAN_ONLY),
                    )
                    last_err: Exception | None = None
                    for cand in next_candidates:
                        try:
                            await self.send_frame_to_peer(
                                peer=cand,
                                frame=fwd_bytes,
                                timeout_seconds=15.0,
                                ack_timeout_seconds=self.resolve_step_timeout(
                                    bundle_step, len(next_candidates), cand.peer_id
                                ),
                            )
                            return
                        except Exception as exc:
                            last_err = exc
                    raise RuntimeError(
                        f"All downstream peers failed vlm_prefill_hop: {last_err}"
                    )
                return
            if frame.stage_kind == "spec_verify_rollback":
                target_kv_len = int(frame.metadata.get("target_kv_len", 0) or 0)
                async with self.get_compute_lock():
                    await asyncio.to_thread(
                        runner.rollback_request_cache,
                        frame.request_id,
                        target_kv_len,
                    )
                completed_layer = self.shard_layer_end
                total_layers = int(frame.metadata.get("total_layers") or self.total_layers)
                tracked_peer = self._spec_verify_next_peers.pop(frame.request_id, None)
                if completed_layer < (total_layers - 1):
                    next_candidates = self.find_candidate_peers_for_next_layer(completed_layer)
                    # Tail already rolled back before returning `spec_verify_out`; only forward
                    # rollback down to additional intermediate Middle peers.
                    middle_candidates = [
                        c for c in next_candidates if c.shard_layer_end < (total_layers - 1)
                    ]
                    if tracked_peer is not None:
                        if tracked_peer.shard_layer_end >= (total_layers - 1):
                            # Speculative verification bypassed Middle directly to Tail.
                            ordered_middle_candidates: list[PeerNodeInfo] = []
                        else:
                            ordered_middle_candidates = [
                                tracked_peer,
                                *[
                                    c
                                    for c in middle_candidates
                                    if c.peer_id != tracked_peer.peer_id
                                ],
                            ]
                    else:
                        ordered_middle_candidates = middle_candidates
                    await self._send_spec_verify_rollback_to_candidates(
                        request_id=frame.request_id,
                        candidates=ordered_middle_candidates,
                        total_layers=total_layers,
                        metadata=dict(frame.metadata),
                        origin_ip=frame.origin_ip,
                        origin_port=frame.origin_port,
                        origin_peer_id=frame.origin_peer_id,
                    )
                return
            if frame.stage_kind == "spec_verify_in":
                hidden_arr = np.asarray(frame.tensors["hidden_states"], dtype=np.float32)
                hidden_shape = (int(hidden_arr.shape[0]), int(hidden_arr.shape[1]))
                bundle_step = int(frame.metadata.get("step_index", 0) or 0)
                bundle_max_tokens = int(frame.metadata.get("max_tokens", 16) or 16)
                bundle_total_layers = int(frame.metadata.get("total_layers") or self.total_layers)
                draft_tokens = [int(t) for t in (frame.metadata.get("draft_tokens") or [])]

                async with self.get_compute_lock():
                    out_bytes, out_shape = await asyncio.to_thread(
                        runner.forward_pass,
                        hidden_arr.tobytes(),
                        shape=hidden_shape,
                        request_id=frame.request_id,
                        step_index=bundle_step,
                    )

                completed_layer = self.shard_layer_end
                is_final_layer = completed_layer >= (bundle_total_layers - 1)
                if is_final_layer:
                    async with self.get_compute_lock():
                        kv_after = runner.get_request_kv_length(frame.request_id)
                        preds = await asyncio.to_thread(
                            runner.decode_multi_step_tokens,
                            out_bytes,
                            out_shape,
                            step_index=bundle_step,
                            max_tokens=bundle_max_tokens,
                            request_id=frame.request_id,
                        )
                        verified_raw, rollback_count = verify_draft_tokens_greedy(
                            draft_tokens,
                            preds,
                            eos_token_ids=getattr(runner, "_eos_token_ids", set()),
                        )
                        verified_kv_len = max(0, kv_after - rollback_count)
                        if rollback_count > 0:
                            await asyncio.to_thread(
                                runner.rollback_request_cache,
                                frame.request_id,
                                verified_kv_len,
                            )
                        committed = await asyncio.to_thread(
                            runner.commit_verified_tokens,
                            frame.request_id,
                            verified_raw,
                            step_index=bundle_step,
                        )

                    resp_bytes = serialize_tensor_bundle(
                        request_id=frame.request_id,
                        stage_kind="spec_verify_out",
                        tensors={},
                        origin_ip=frame.origin_ip,
                        origin_port=frame.origin_port,
                        current_layer=completed_layer,
                        total_layers=bundle_total_layers,
                        metadata={
                            "accepted": [[int(t), txt, bool(eos)] for t, txt, eos in committed],
                            "rollback_count": int(rollback_count),
                            "verified_kv_len": int(verified_kv_len),
                            "draft_count": len(draft_tokens),
                        },
                        origin_peer_id=self.node_id,
                        is_response=True,
                        use_bfloat16_wire=False,
                        force_compression=False,
                    )
                    await self._send_to_endpoint(
                        ip=frame.origin_ip,
                        port=frame.origin_port,
                        frame=resp_bytes,
                        timeout_seconds=15.0,
                        ack_timeout_seconds=20.0,
                        target_peer_id=frame.origin_peer_id,
                    )
                    return

                next_candidates = self.find_candidate_peers_for_next_layer(completed_layer)
                if next_candidates:
                    fwd_spec = serialize_tensor_bundle(
                        request_id=frame.request_id,
                        stage_kind="spec_verify_in",
                        tensors={
                            "hidden_states": np.frombuffer(out_bytes, dtype=np.float32)
                            .reshape(out_shape)
                            .copy()
                        },
                        origin_ip=frame.origin_ip,
                        origin_port=frame.origin_port,
                        current_layer=completed_layer,
                        total_layers=bundle_total_layers,
                        metadata=dict(frame.metadata),
                        origin_peer_id=frame.origin_peer_id,
                        use_bfloat16_wire=self._should_use_bf16_wire(out_bytes),
                        force_compression=(self.network_status != NetworkStatus.LAN_ONLY),
                    )
                    last_err = None
                    failed_candidates: list[PeerNodeInfo] = []
                    for idx, cand in enumerate(next_candidates):
                        try:
                            await self.send_frame_to_peer(
                                peer=cand,
                                frame=fwd_spec,
                                timeout_seconds=15.0,
                                ack_timeout_seconds=self.resolve_step_timeout(
                                    bundle_step, len(next_candidates), cand.peer_id
                                ),
                            )
                            self._record_spec_verify_peer(frame.request_id, cand)
                            if idx > 0:
                                self._promote_failover_peer(
                                    promoted_peer=cand,
                                    failed_peers=failed_candidates,
                                )
                            return
                        except Exception as exc:
                            last_err = exc
                            failed_candidates.append(cand)
                    raise RuntimeError(f"All downstream peers failed spec_verify_in: {last_err}")
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                "TENSOR_BUNDLE (%s) stage failed for request %s: %s",
                frame.stage_kind,
                frame.request_id,
                exc,
                exc_info=True,
            )
            await self._send_tensor_bundle_error_back(
                origin_ip=frame.origin_ip,
                origin_port=frame.origin_port,
                request_id=frame.request_id,
                detail=str(exc) or exc.__class__.__name__,
                origin_peer_id=frame.origin_peer_id,
            )

    async def _execute_distributed_media_generation(
        self,
        *,
        request_id: str,
        prompt: str,
        negative_prompt: str | None = None,
        input_image_urls: list[str] | None = None,
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        num_frames: int | None = None,
        guidance_scale: float | None = None,
        stop_event: threading.Event | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> GeneratedMediaArtifact:
        """Run distributed multi-peer media generation or single-node fallback if Head owns all stages."""
        assert self.model_runner is not None
        media_kind_label = str(getattr(self.model_runner, "media_kind", None) or "image")
        denoise_t0 = time.perf_counter()

        def _emit_media_progress(evt: dict[str, Any]) -> None:
            if on_progress is None:
                return
            try:
                on_progress(evt)
            except Exception:
                pass

        def _step_progress_cb(cur_step: int, total_steps: int) -> None:
            safe_cur = max(1, int(cur_step))
            safe_total = max(safe_cur, int(total_steps))
            elapsed_s = max(0.001, time.perf_counter() - denoise_t0)
            eta_s = round(max(0.0, (safe_total - safe_cur) * (elapsed_s / safe_cur)), 1)
            _emit_media_progress(
                {
                    "stage": "media_denoise",
                    "message": (
                        f"Generating {media_kind_label} — step {safe_cur}/{safe_total} "
                        f"(~{eta_s:.1f}s remaining)"
                    ),
                    "step": safe_cur,
                    "total_steps": safe_total,
                    "eta_seconds": eta_s,
                }
            )

        _emit_media_progress(
            {
                "stage": "media_prepare",
                "message": f"Preparing {media_kind_label} pipeline & encoding prompt...",
                "step": 0,
                "total_steps": None,
                "eta_seconds": None,
            }
        )

        media_stages = set(getattr(self.model_runner, "media_stages", []) or [])
        next_peer = self.find_next_hop_peer(self.shard_layer_end)
        owns_all_stages = (
            {"text_encode", "denoise", "vae_decode"}.issubset(media_stages)
            or next_peer is None
            or self.shard_layer_end >= (self.total_layers - 1)
            or not getattr(self.model_runner, "is_real_model", False)
            or "generate_media" in getattr(self.model_runner, "__dict__", {})
            or bool(input_image_urls)
        )
        if owns_all_stages:
            async with self.get_compute_lock():
                gen_kw: dict[str, Any] = {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "input_image_urls": input_image_urls,
                    "width": width,
                    "height": height,
                    "num_inference_steps": num_inference_steps,
                    "num_frames": num_frames,
                    "guidance_scale": guidance_scale,
                    "stop_event": stop_event,
                }
                try:
                    gen_sig = inspect.signature(self.model_runner.generate_media).parameters
                    if "on_step" in gen_sig:
                        gen_kw["on_step"] = _step_progress_cb
                except (TypeError, ValueError):
                    pass
                return await asyncio.to_thread(
                    self.model_runner.generate_media,
                    **gen_kw,
                )

        bundle_request_id = request_id
        try:
            uuid.UUID(bundle_request_id)
        except ValueError:
            bundle_request_id = str(uuid.uuid4())

        resp_queue: asyncio.Queue[TensorBundleFrame | InferenceErrorFrame] = asyncio.Queue(
            maxsize=4
        )
        self.pending_tensor_bundle_queues[bundle_request_id] = resp_queue
        loop = asyncio.get_running_loop()
        origin_port = self.p2p_listen_port or 49152
        media_timeout = self._resolve_media_stage_timeout_seconds()
        try:
            async with self.get_compute_lock():
                cond_tensors, te_meta = await asyncio.to_thread(
                    self.model_runner.run_media_text_encode,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    input_image_urls=input_image_urls,
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    num_frames=num_frames,
                    guidance_scale=guidance_scale,
                )
                if "denoise" in media_stages:
                    hop_cb = self._build_remote_dit_hop_callback(
                        loop, timeout_seconds=media_timeout
                    )
                    denoise_kw: dict[str, Any] = {
                        "remote_block_hop": hop_cb,
                        "stop_event": stop_event,
                    }
                    try:
                        dn_sig = inspect.signature(self.model_runner.run_media_denoise).parameters
                        if "on_step" in dn_sig:
                            denoise_kw["on_step"] = _step_progress_cb
                    except (TypeError, ValueError):
                        pass
                    latents_tensors, denoise_meta = await asyncio.to_thread(
                        self.model_runner.run_media_denoise,
                        cond_tensors,
                        te_meta,
                        **denoise_kw,
                    )
                    if "vae_decode" in media_stages:
                        return await asyncio.to_thread(
                            self.model_runner.run_media_vae_decode,
                            latents_tensors,
                            denoise_meta,
                        )
                    vae_completed_layer = max(self.shard_layer_end, self.total_layers - 2)
                    vae_candidates = self.find_candidate_peers_for_next_layer(
                        vae_completed_layer
                    )
                    if not vae_candidates:
                        raise RuntimeError("No downstream peer available for 'vae_decode' stage.")
                    origin_ip = _resolve_advertise_ip(
                        vae_candidates[0].ip_address,
                        vae_candidates[0].port,
                        public_ip=self.public_ip,
                    )
                    fwd_bytes = serialize_tensor_bundle(
                        request_id=bundle_request_id,
                        stage_kind="vae_decode_in",
                        tensors=latents_tensors,
                        origin_ip=origin_ip,
                        origin_port=origin_port,
                        current_layer=vae_completed_layer,
                        total_layers=self.total_layers,
                        metadata=denoise_meta,
                        origin_peer_id=self.node_id,
                        is_response=False,
                        use_bfloat16_wire=True,
                        force_compression=True,
                    )
                    await self.send_with_failover(
                        completed_layer=vae_completed_layer,
                        frame_bytes=fwd_bytes,
                        timeout_seconds=min(60.0, media_timeout),
                        ack_timeout_seconds=media_timeout,
                    )
                else:
                    assignment = getattr(self.model_runner, "media_assignment", None)
                    denoise_seg = (
                        next(
                            (
                                s
                                for s in assignment.graph.segments
                                if s.stage_kind == "denoise"
                            ),
                            None,
                        )
                        if assignment is not None
                        else None
                    )
                    denoise_completed_layer = (
                        max(self.shard_layer_end, denoise_seg.layer_start - 1)
                        if denoise_seg is not None
                        else self.shard_layer_end
                    )
                    te_candidates = self.find_candidate_peers_for_next_layer(
                        denoise_completed_layer
                    )
                    if not te_candidates:
                        raise RuntimeError("No downstream peer available for 'denoise' stage.")
                    origin_ip = _resolve_advertise_ip(
                        te_candidates[0].ip_address,
                        te_candidates[0].port,
                        public_ip=self.public_ip,
                    )
                    fwd_bytes = serialize_tensor_bundle(
                        request_id=bundle_request_id,
                        stage_kind="text_encode_out",
                        tensors=cond_tensors,
                        origin_ip=origin_ip,
                        origin_port=origin_port,
                        current_layer=denoise_completed_layer,
                        total_layers=self.total_layers,
                        metadata=te_meta,
                        origin_peer_id=self.node_id,
                        is_response=False,
                        use_bfloat16_wire=True,
                        force_compression=True,
                    )
                    await self.send_with_failover(
                        completed_layer=denoise_completed_layer,
                        frame_bytes=fwd_bytes,
                        timeout_seconds=min(60.0, media_timeout),
                        ack_timeout_seconds=media_timeout,
                    )

            reply = await asyncio.wait_for(resp_queue.get(), timeout=media_timeout)
            if isinstance(reply, InferenceErrorFrame):
                raise RuntimeError(f"Distributed media peer error: {reply.detail}")
            if "artifact_bytes" not in reply.tensors:
                raise RuntimeError("Media artifact response did not contain 'artifact_bytes'.")

            raw_bytes = np.asarray(reply.tensors["artifact_bytes"], dtype=np.uint8).tobytes()
            meta = reply.metadata or {}
            raw_ext = str(meta.get("ext") or "png").strip().lower().lstrip(".")
            safe_ext = raw_ext if raw_ext in {"png", "jpg", "jpeg", "webp", "mp4", "webm"} else "png"
            media_dir = get_media_output_dir()
            media_dir.mkdir(parents=True, exist_ok=True)
            stem = f"gen_{secrets.token_hex(16)}"
            out_path = media_dir / f"{stem}.{safe_ext}"
            out_path.write_bytes(raw_bytes)
            prune_media_directory(media_dir)
            media_kind = str(meta.get("media_kind", "image"))
            if media_kind not in {"image", "video"}:
                media_kind = "image"
            return GeneratedMediaArtifact(
                media_id=stem,
                filename=out_path.name,
                media_kind=media_kind,  # type: ignore[arg-type]
                mime_type=str(meta.get("mime_type", "image/png")),
                file_path=out_path,
                width=int(meta.get("width", 512)),
                height=int(meta.get("height", 512)),
                num_frames=int(meta.get("num_frames", 1)),
            )
        finally:
            self.pending_tensor_bundle_queues.pop(bundle_request_id, None)

    def _prune_failover_state(self, now: float | None = None) -> None:
        """Expire old failover quarantine/promotion entries and enforce bounded map size."""
        current_time: float = time.monotonic() if now is None else now
        expired_evicted = [
            peer_id
            for peer_id, (expires_at, _ip, _port) in self._evicted_peers.items()
            if current_time >= expires_at
        ]
        for peer_id in expired_evicted:
            self._evicted_peers.pop(peer_id, None)

        expired_promoted = [
            peer_id
            for peer_id, expires_at in self._promoted_peer_ids.items()
            if current_time >= expires_at
        ]
        for peer_id in expired_promoted:
            self._promoted_peer_ids.pop(peer_id, None)

        while len(self._evicted_peers) > _MAX_FAILOVER_TRACKED_PEERS:
            oldest_evicted = next(iter(self._evicted_peers))
            self._evicted_peers.pop(oldest_evicted, None)

        while len(self._promoted_peer_ids) > _MAX_FAILOVER_TRACKED_PEERS:
            oldest_promoted = next(iter(self._promoted_peer_ids))
            self._promoted_peer_ids.pop(oldest_promoted, None)

    def _apply_peer_failover_overrides(
        self, peers: list[PeerNodeInfo]
    ) -> list[PeerNodeInfo]:
        """Filter quarantined dead endpoints and preserve promoted backup roles during cooldown."""
        self._prune_failover_state()
        filtered: list[PeerNodeInfo] = []
        for peer in peers:
            evicted = self._evicted_peers.get(peer.peer_id)
            if evicted is not None:
                _expires_at, evicted_ip, evicted_port = evicted
                if (peer.ip_address, peer.port) == (evicted_ip, evicted_port):
                    continue
                self._evicted_peers.pop(peer.peer_id, None)

            if peer.peer_id in self._promoted_peer_ids and peer.role != PeerRole.PRIMARY:
                filtered.append(peer.model_copy(update={"role": PeerRole.PRIMARY}))
            else:
                filtered.append(peer)
        return filtered

    def _promote_failover_peer(
        self,
        promoted_peer: PeerNodeInfo,
        failed_peers: list[PeerNodeInfo],
    ) -> PeerNodeInfo:
        """Evict failed primary/intermediate peers and promote the responsive backup peer."""
        now: float = time.monotonic()
        self._prune_failover_state(now=now)

        cooldown: float = max(0.0, self.failed_peer_cooldown_seconds)
        expires_at: float = now + cooldown
        failed_ids: set[str] = {
            peer.peer_id
            for peer in failed_peers
            if peer.peer_id != promoted_peer.peer_id
        }

        for failed_peer in failed_peers:
            if failed_peer.peer_id == promoted_peer.peer_id:
                continue
            if cooldown > 0.0:
                self._evicted_peers[failed_peer.peer_id] = (
                    expires_at,
                    failed_peer.ip_address,
                    failed_peer.port,
                )
            self._promoted_peer_ids.pop(failed_peer.peer_id, None)

        self._evicted_peers.pop(promoted_peer.peer_id, None)
        if cooldown > 0.0:
            self._promoted_peer_ids[promoted_peer.peer_id] = expires_at
        self._prune_failover_state(now=now)

        promoted_entry: PeerNodeInfo = (
            promoted_peer
            if promoted_peer.role == PeerRole.PRIMARY
            else promoted_peer.model_copy(update={"role": PeerRole.PRIMARY})
        )

        updated_peers: list[PeerNodeInfo] = []
        promoted_present: bool = False
        for peer in self.peers:
            if peer.peer_id in failed_ids:
                continue
            if peer.peer_id == promoted_peer.peer_id:
                updated_peers.append(promoted_entry)
                promoted_present = True
            else:
                updated_peers.append(peer)

        if not promoted_present:
            updated_peers.append(promoted_entry)

        self.peers = updated_peers
        self.recompute_local_coverage()
        return promoted_entry

    def _prune_peer_routes(self, now: float | None = None) -> None:
        """Expire cached peer route entries and enforce bounded cache size."""
        current_time = time.monotonic() if now is None else now
        expired_ids = [
            peer_id
            for peer_id, (_route, expires_at) in self._peer_routes.items()
            if current_time >= expires_at
        ]
        for peer_id in expired_ids:
            self._peer_routes.pop(peer_id, None)
        while len(self._peer_routes) > _MAX_PEER_ROUTES:
            oldest_peer_id = next(iter(self._peer_routes))
            self._peer_routes.pop(oldest_peer_id, None)

    def _get_cached_peer_route(self, peer_id: str) -> str | None:
        """Return cached route (`'direct'` or `'relay'`) if present and unexpired."""
        now = time.monotonic()
        self._prune_peer_routes(now=now)
        entry = self._peer_routes.get(peer_id)
        if entry is None:
            return None
        route, expires_at = entry
        if now >= expires_at:
            self._peer_routes.pop(peer_id, None)
            return None
        return route

    def _set_cached_peer_route(self, peer_id: str, route: str) -> None:
        """Cache a peer transport route (`'direct'` or `'relay'`) for 60 seconds."""
        now = time.monotonic()
        self._peer_routes[peer_id] = (route, now + _PEER_ROUTE_TTL_SECONDS)
        self._prune_peer_routes(now=now)

    def _record_p2p_transfer_metrics(self, frame_bytes: int, rtt_ms: float | None) -> None:
        """Update smoothed P2P RTT (ms) and transfer throughput (Mbps) from recent sends."""
        numeric_rtt = _normalize_rtt_ms(rtt_ms)
        if numeric_rtt is None:
            return
        safe_rtt = max(0.1, numeric_rtt)
        if self.last_p2p_rtt_ms is None:
            self.last_p2p_rtt_ms = round(safe_rtt, 1)
        else:
            self.last_p2p_rtt_ms = round((0.7 * self.last_p2p_rtt_ms) + (0.3 * safe_rtt), 1)
        if frame_bytes > 0:
            mbps = (float(frame_bytes) * 8.0) / (safe_rtt / 1000.0) / 1_000_000.0
            if self.p2p_throughput_mbps is None:
                self.p2p_throughput_mbps = round(mbps, 2)
            else:
                self.p2p_throughput_mbps = round(
                    (0.7 * self.p2p_throughput_mbps) + (0.3 * mbps), 2
                )

    def _finalize_peer_send(
        self, peer_id: str, route: str, frame_bytes: int, rtt_ms: Any
    ) -> float:
        """Cache route, record transfer and peer RTT metrics, and return a finite RTT in ms."""
        self._set_cached_peer_route(peer_id, route)
        self._record_p2p_transfer_metrics(frame_bytes, rtt_ms)
        normalized_rtt = _normalize_rtt_ms(rtt_ms)
        if normalized_rtt is not None:
            self.record_peer_rtt(peer_id, normalized_rtt)
            return normalized_rtt
        return 0.0

    def _resolve_active_p2p_transport(
        self,
    ) -> (
        Literal[
            "solo",
            "lan_direct",
            "quic_direct",
            "quic_relay",
            "ws_relay",
            "tcp_direct",
        ]
        | None
    ):
        """Infer the active P2P transport mode for status telemetry."""
        if self.state != NodeState.RUNNING:
            return None
        if not self.peers:
            return "solo"

        now = time.monotonic()
        self._prune_peer_routes(now=now)
        active_routes = {route for route, exp in self._peer_routes.values() if exp > now}
        if "quic" in active_routes:
            return (
                "quic_direct"
                if self.quic_transport.get_direct_peers_count() > 0
                else "quic_relay"
            )
        if "relay" in active_routes:
            return "ws_relay"
        if "direct" in active_routes:
            if self.network_status == NetworkStatus.LAN_ONLY or all(
                _is_lan_or_loopback_ip(p.ip_address) for p in self.peers
            ):
                return "lan_direct"
            return "tcp_direct"

        if self.quic_transport.is_running and any(p.p2p_ticket for p in self.peers):
            return (
                "quic_direct"
                if self.quic_transport.get_direct_peers_count() > 0
                else "quic_relay"
            )
        if self.relay_client.is_connected and self.network_mode == NetworkMode.INTERNET:
            return "ws_relay"
        if self.network_status == NetworkStatus.LAN_ONLY or all(
            _is_lan_or_loopback_ip(p.ip_address) for p in self.peers
        ):
            return "lan_direct"
        return "tcp_direct"

    async def send_frame_to_peer(
        self,
        peer: PeerNodeInfo,
        frame: bytes,
        timeout_seconds: float = 5.0,
        ack_timeout_seconds: float | None = None,
    ) -> float:
        """Send a binary frame across Iroh QUIC (hole-punched UDP + E2EE relay), TCP, or WS relay."""
        ack_wait = timeout_seconds if ack_timeout_seconds is None else ack_timeout_seconds
        can_quic = bool(self.quic_transport.is_running and peer.p2p_ticket)
        cached_route = self._get_cached_peer_route(peer.peer_id)
        frame_len = len(frame)

        if cached_route == "quic" and can_quic:
            try:
                rtt_ms = await self.quic_transport.send_frame(
                    peer.p2p_ticket or "",
                    frame,
                    connect_timeout=max(timeout_seconds, QUIC_CONNECT_TIMEOUT_SECONDS),
                    ack_timeout=ack_wait,
                )
                return self._finalize_peer_send(peer.peer_id, "quic", frame_len, rtt_ms)
            except PeerUnreachableError:
                self._peer_routes.pop(peer.peer_id, None)

        if cached_route == "relay":
            if self.relay_client.is_started and not self.relay_client.is_connected:
                await self.relay_client.wait_until_connected(
                    timeout=min(5.0, timeout_seconds)
                )
            if self.relay_client.is_connected:
                rtt_ms = await self.relay_client.send_frame(
                    peer.peer_id, frame, ack_timeout=ack_wait
                )
                return self._finalize_peer_send(peer.peer_id, "relay", frame_len, rtt_ms)

        prefer_quic = bool(
            can_quic
            and self.network_mode == NetworkMode.INTERNET
            and not _is_lan_or_loopback_ip(peer.ip_address)
        )
        if prefer_quic:
            try:
                rtt_ms = await self.quic_transport.send_frame(
                    peer.p2p_ticket or "",
                    frame,
                    connect_timeout=max(timeout_seconds, QUIC_CONNECT_TIMEOUT_SECONDS),
                    ack_timeout=ack_wait,
                )
                return self._finalize_peer_send(peer.peer_id, "quic", frame_len, rtt_ms)
            except (PeerUnreachableError, RuntimeError) as quic_exc:
                if isinstance(quic_exc, RuntimeError) and not isinstance(
                    quic_exc, PeerUnreachableError
                ):
                    if "unauthorized endpoint" not in str(quic_exc).lower():
                        raise
                logger.warning(
                    "Iroh QUIC unreachable for peer %s (%s); falling back to TCP/Relay.",
                    peer.peer_id,
                    quic_exc,
                )

        direct_connect_timeout = (
            min(2.0, timeout_seconds)
            if (can_quic or self.relay_client.is_connected or self.relay_client.is_started)
            else timeout_seconds
        )
        send_kwargs: dict[str, Any] = {
            "peer_ip": peer.ip_address,
            "byte_stream": frame,
            "peer_port": peer.port,
            "timeout_seconds": direct_connect_timeout,
        }
        if ack_timeout_seconds is not None:
            send_kwargs["ack_timeout_seconds"] = ack_timeout_seconds
        try:
            rtt_ms = await send_activations(**send_kwargs)
            return self._finalize_peer_send(peer.peer_id, "direct", frame_len, rtt_ms)
        except PeerUnreachableError:
            if can_quic and not prefer_quic:
                try:
                    rtt_ms = await self.quic_transport.send_frame(
                        peer.p2p_ticket or "",
                        frame,
                        connect_timeout=max(timeout_seconds, QUIC_CONNECT_TIMEOUT_SECONDS),
                        ack_timeout=ack_wait,
                    )
                    return self._finalize_peer_send(peer.peer_id, "quic", frame_len, rtt_ms)
                except (PeerUnreachableError, RuntimeError) as fallback_quic_exc:
                    if isinstance(fallback_quic_exc, RuntimeError) and not isinstance(
                        fallback_quic_exc, PeerUnreachableError
                    ):
                        if "unauthorized endpoint" not in str(fallback_quic_exc).lower():
                            raise
            if (
                not self.relay_client.is_started
                and self.state == NodeState.RUNNING
                and self.network_status == NetworkStatus.ONLINE
            ):
                await self._send_tracker_heartbeat(force=True)
            if self.relay_client.is_started and not self.relay_client.is_connected:
                await self.relay_client.wait_until_connected(
                    timeout=min(5.0, max(2.0, timeout_seconds))
                )
            if not self.relay_client.is_connected:
                raise
            rtt_ms = await self.relay_client.send_frame(
                peer.peer_id, frame, ack_timeout=ack_wait
            )
            return self._finalize_peer_send(peer.peer_id, "relay", frame_len, rtt_ms)

    def _peer_for_endpoint(self, ip: str, port: int) -> PeerNodeInfo | None:
        """Return the matching `PeerNodeInfo` for `(ip, port)` if known in `self.peers`."""
        target_addr = _parse_comparable_ip(ip)
        if target_addr is None:
            return None
        for peer in self.peers:
            if peer.port != port:
                continue
            peer_addr = _parse_comparable_ip(peer.ip_address)
            if peer_addr is not None and peer_addr == target_addr:
                return peer
        if target_addr.is_loopback:
            for peer in self.peers:
                if peer.port != port:
                    continue
                peer_addr = _parse_comparable_ip(peer.ip_address)
                if peer_addr is not None and peer_addr.is_loopback:
                    return peer
        return None

    async def _send_to_endpoint(
        self,
        ip: str,
        port: int,
        frame: bytes,
        timeout_seconds: float = 15.0,
        ack_timeout_seconds: float | None = None,
        target_peer_id: str | None = None,
    ) -> float:
        """Send a return frame to a peer via QUIC/relay-aware routing when a matching peer exists."""
        peer: PeerNodeInfo | None = None
        if target_peer_id is not None:
            peer = next(
                (
                    candidate
                    for candidate in self.peers
                    if candidate.peer_id == target_peer_id
                ),
                None,
            )
            if peer is None:
                endpoint_peer = self._peer_for_endpoint(ip, port)
                if endpoint_peer is not None and endpoint_peer.peer_id == target_peer_id:
                    peer = endpoint_peer
        else:
            peer = self._peer_for_endpoint(ip, port)
            if peer is None:
                auth_sender_id = current_quic_peer_id.get() or current_relay_source.get()
                if auth_sender_id is not None:
                    auth_peer = next(
                        (
                            candidate
                            for candidate in self.peers
                            if candidate.peer_id == auth_sender_id
                        ),
                        None,
                    )
                    # Only fall back to the immediate transport sender when this node is Head
                    # replying to a direct proxy requester, or when the immediate sender is itself
                    # a Head node (2-node NAT/QUIC/Relay pipeline). Never route Tail return frames
                    # to an intermediate Middle hop (`shard_layer_start > 0`).
                    if auth_peer is not None and (
                        self.shard_layer_start == 0 or auth_peer.shard_layer_start == 0
                    ):
                        peer = auth_peer

        if peer is not None:
            return await self.send_frame_to_peer(
                peer=peer,
                frame=frame,
                timeout_seconds=timeout_seconds,
                ack_timeout_seconds=ack_timeout_seconds,
            )
        send_kwargs: dict[str, Any] = {
            "peer_ip": ip,
            "byte_stream": frame,
            "peer_port": port,
            "timeout_seconds": timeout_seconds,
        }
        if ack_timeout_seconds is not None:
            send_kwargs["ack_timeout_seconds"] = ack_timeout_seconds
        return await send_activations(**send_kwargs)

    async def _handle_relay_frame(self, frame_bytes: bytes, src_node_id: str) -> None:
        """Dispatch an incoming relay frame with `current_relay_source` bound for auth & return routing."""
        token = current_relay_source.set(src_node_id)
        try:
            await dispatch_p2p_frame(
                frame_bytes=frame_bytes,
                on_activation_frame=self.handle_incoming_activation,
                on_token_frame=self.handle_incoming_decoded_token,
                on_inference_request=self.handle_incoming_inference_request,
                on_inference_error=self.handle_incoming_inference_error,
                on_inference_heartbeat=self.handle_incoming_inference_heartbeat,
                on_tensor_bundle=self.handle_incoming_tensor_bundle,
            )
        finally:
            current_relay_source.reset(token)

    async def _handle_quic_frame(
        self, frame_bytes: bytes, remote_endpoint_id: str
    ) -> None:
        """Authenticate an incoming QUIC frame by `p2p_endpoint_id` and dispatch it."""
        matched_peer = next(
            (p for p in self.peers if p.p2p_endpoint_id == remote_endpoint_id),
            None,
        )
        if matched_peer is None:
            await self._refresh_peers_on_demand_for_auth()
            matched_peer = next(
                (p for p in self.peers if p.p2p_endpoint_id == remote_endpoint_id),
                None,
            )
        if matched_peer is None:
            logger.warning(
                "Rejecting QUIC frame from unauthorized EndpointId %s.",
                remote_endpoint_id,
            )
            raise RuntimeError(
                f"Rejected QUIC frame from unauthorized endpoint {remote_endpoint_id}."
            )
        token = current_quic_peer_id.set(matched_peer.peer_id)
        try:
            await dispatch_p2p_frame(
                frame_bytes=frame_bytes,
                on_activation_frame=self.handle_incoming_activation,
                on_token_frame=self.handle_incoming_decoded_token,
                on_inference_request=self.handle_incoming_inference_request,
                on_inference_error=self.handle_incoming_inference_error,
                on_inference_heartbeat=self.handle_incoming_inference_heartbeat,
                on_tensor_bundle=self.handle_incoming_tensor_bundle,
            )
        finally:
            current_quic_peer_id.reset(token)

    async def _handle_relay_auth_failure(self) -> None:
        """Refresh tracker registration and relay credentials after a 401/403 relay rejection."""
        await self._send_tracker_heartbeat(force=True)

    async def _apply_tracker_assignment_network_info(
        self,
        assignment: AnnounceAssignment,
        node_id: str,
    ) -> None:
        """Update `public_ip` and start/refresh the tracker relay client from an announce response."""
        if assignment.observed_ip is not None:
            self.public_ip = assignment.observed_ip

        if not (assignment.relay_url and assignment.relay_token):
            return

        allowed_host = urlparse(self.tracker_client.base_url).hostname
        try:
            if self.relay_client.is_started:
                self.relay_client.update_credentials(
                    assignment.relay_url,
                    assignment.relay_token,
                    expires_at=assignment.relay_expires_at,
                )
            else:
                await self.relay_client.start(
                    url=assignment.relay_url,
                    token=assignment.relay_token,
                    node_id=node_id,
                    on_frame=self._handle_relay_frame,
                    allowed_host=allowed_host,
                    on_auth_failure=self._handle_relay_auth_failure,
                    expires_at=assignment.relay_expires_at,
                )
        except Exception as exc:
            logger.warning(
                "Could not start or update tracker relay connection: %s",
                exc,
            )

    def _merge_cloud_and_lan_peers(
        self,
        cloud_peers: list[PeerNodeInfo],
        lan_peers: list[PeerNodeInfo],
    ) -> list[PeerNodeInfo]:
        """Prefer valid private/LAN endpoints for same-LAN peers while keeping Cloud metadata."""
        lan_by_id: dict[str, PeerNodeInfo] = {p.peer_id: p for p in lan_peers}
        cloud_ids: set[str] = {p.peer_id for p in cloud_peers}
        public_addr = (
            _parse_comparable_ip(self.public_ip) if self.public_ip else None
        )

        merged: list[PeerNodeInfo] = []
        for cloud_peer in cloud_peers:
            lan_peer = lan_by_id.get(cloud_peer.peer_id)
            if lan_peer is not None:
                lan_addr = _parse_comparable_ip(lan_peer.ip_address)
                if (
                    lan_addr is not None
                    and not lan_addr.is_unspecified
                    and not lan_addr.is_multicast
                    and not lan_addr.is_link_local
                ):
                    cloud_addr = _parse_comparable_ip(cloud_peer.ip_address)
                    lan_is_private = bool(
                        lan_addr.is_loopback
                        or (lan_addr.is_private and not lan_addr.is_link_local)
                    )
                    cloud_is_self_public = bool(
                        public_addr is not None
                        and cloud_addr is not None
                        and cloud_addr == public_addr
                    )
                    cloud_is_private_or_loopback = bool(
                        cloud_addr is not None
                        and (
                            cloud_addr.is_loopback
                            or cloud_addr.is_private
                            or cloud_addr.is_link_local
                        )
                    )
                    same_nat_plausible = bool(
                        cloud_is_self_public
                        or public_addr is None
                        or cloud_is_private_or_loopback
                    )
                    if (same_nat_plausible and lan_is_private) or (
                        cloud_is_self_public
                        and (cloud_addr is None or lan_addr != cloud_addr)
                    ):
                        merged.append(
                            cloud_peer.model_copy(
                                update={
                                    "ip_address": lan_peer.ip_address,
                                    "port": lan_peer.port,
                                }
                            )
                        )
                        continue
            merged.append(cloud_peer)

        has_room_key_hash = bool(
            isinstance(self.room_key_hash, str) and self.room_key_hash.strip()
        )
        if not (self.is_private and not has_room_key_hash):
            for lan_peer in lan_by_id.values():
                if lan_peer.peer_id not in cloud_ids:
                    merged.append(lan_peer)
        return merged

    async def send_with_failover(
        self,
        completed_layer: int,
        frame_bytes: bytes,
        timeout_seconds: float = 5.0,
        ack_timeout_seconds: float | None = None,
    ) -> PeerNodeInfo:
        """Push binary activation tensors to the primary peer, failing over to backup peers on error."""
        candidates = self.find_candidate_peers_for_next_layer(completed_layer)
        if not candidates:
            raise RuntimeError(
                f"No downstream peer available for layer {completed_layer + 1}."
            )

        last_exc: Exception | None = None
        failed_candidates: list[PeerNodeInfo] = []
        for idx, candidate in enumerate(candidates):
            try:
                await self.send_frame_to_peer(
                    peer=candidate,
                    frame=frame_bytes,
                    timeout_seconds=timeout_seconds,
                    ack_timeout_seconds=ack_timeout_seconds,
                )
                if idx > 0:
                    promoted = self._promote_failover_peer(
                        promoted_peer=candidate,
                        failed_peers=failed_candidates,
                    )
                    logger.info(
                        "Failover succeeded: routed layer %d..%d activation to %s peer %s (%s:%d); "
                        "promoted to primary and evicted %d failed peer(s)",
                        promoted.shard_layer_start,
                        promoted.shard_layer_end,
                        candidate.role.value,
                        promoted.peer_id,
                        promoted.ip_address,
                        promoted.port,
                        len(failed_candidates),
                    )
                    return promoted
                return candidate
            except (TimeoutError, asyncio.TimeoutError, OSError, RuntimeError) as exc:
                last_exc = exc
                failed_candidates.append(candidate)
                logger.warning(
                    "Downstream %s peer %s (%s:%d) failed (%s); failing over to next backup peer...",
                    candidate.role.value,
                    candidate.peer_id,
                    candidate.ip_address,
                    candidate.port,
                    exc,
                )

        raise RuntimeError(
            f"All primary and backup peers failed for layer {completed_layer + 1}: {last_exc}"
        ) from last_exc

    @staticmethod
    def _matches_peer_endpoint(
        peers: list[PeerNodeInfo], ip: str, port: int
    ) -> bool:
        """Verify `(ip, port)` is a valid non-unspecified/multicast/link-local endpoint in `peers`."""
        if not (1 <= port <= 65535):
            return False
        target_addr = _parse_comparable_ip(ip)
        if target_addr is None:
            return False

        if (
            target_addr.is_unspecified
            or target_addr.is_multicast
            or target_addr.is_link_local
        ):
            return False

        for peer in peers:
            if peer.port != port:
                continue
            peer_addr = _parse_comparable_ip(peer.ip_address)
            if peer_addr is not None and (
                peer_addr == target_addr
                or (target_addr.is_loopback and peer_addr.is_loopback)
            ):
                return True
        return False

    @staticmethod
    def _matching_peers_by_ip(
        peers: list[PeerNodeInfo], ip: str
    ) -> list[PeerNodeInfo]:
        """Return peers in `peers` whose normalized IP matches `ip`."""
        target_addr = _parse_comparable_ip(ip)
        if (
            target_addr is None
            or target_addr.is_unspecified
            or target_addr.is_multicast
        ):
            return []
        matched: list[PeerNodeInfo] = []
        for peer in peers:
            peer_addr = _parse_comparable_ip(peer.ip_address)
            if peer_addr is not None and peer_addr == target_addr:
                matched.append(peer)
        return matched

    @staticmethod
    def _get_authenticated_peer_id() -> str | None:
        """Return the authenticated peer_id from active QUIC or Relay transport context."""
        return current_quic_peer_id.get() or current_relay_source.get()

    def _matching_peers_with_loopback_fallback(
        self, remote_ip: str
    ) -> list[PeerNodeInfo]:
        """Match `self.peers` by normalized IP, with IPv4/IPv6 loopback parity fallback."""
        matched = self._matching_peers_by_ip(self.peers, remote_ip)
        if matched:
            return matched
        target_addr = _parse_comparable_ip(remote_ip)
        if target_addr is not None and target_addr.is_loopback:
            loopback_peers: list[PeerNodeInfo] = []
            for peer in self.peers:
                peer_addr = _parse_comparable_ip(peer.ip_address)
                if peer_addr is not None and peer_addr.is_loopback:
                    loopback_peers.append(peer)
            return loopback_peers
        return []

    def _get_ondemand_peer_refresh_lock(self) -> asyncio.Lock:
        """Return the coalescing lock for on-demand auth peer refreshes."""
        running_loop = asyncio.get_running_loop()
        if (
            self._ondemand_peer_refresh_lock is None
            or self._ondemand_peer_refresh_lock_loop is not running_loop
        ):
            self._ondemand_peer_refresh_lock = asyncio.Lock()
            self._ondemand_peer_refresh_lock_loop = running_loop
        return self._ondemand_peer_refresh_lock

    def _sync_lan_peers_from_zeroconf_cache(self) -> bool:
        """Synchronously merge cached Zeroconf LAN peers matching this room without network I/O."""
        if (
            self.state != NodeState.RUNNING
            or self.room_id is None
            or not zeroconf_discovery.is_running
        ):
            return False
        cached_beacons = zeroconf_discovery.peek_peers()
        if not cached_beacons:
            return False
        valid_lan_peers = self._apply_peer_failover_overrides(
            _lan_peers_for_room(
                cached_beacons,
                room_id=self.room_id or "public",
                self_node_id=self.node_id,
                total_layers=self.total_layers,
                model_id=self.model_id,
                is_private=self.is_private,
                room_key_hash=self.room_key_hash,
            )
        )
        if not valid_lan_peers:
            return False
        self._last_lan_peers = list(valid_lan_peers)
        if self.network_status == NetworkStatus.ONLINE:
            merged = self._merge_cloud_and_lan_peers(self.peers, valid_lan_peers)
        else:
            existing_ids = {p.peer_id for p in self.peers}
            merged = [*self.peers, *[p for p in valid_lan_peers if p.peer_id not in existing_ids]]
        changed = len(merged) != len(self.peers) or any(
            a.ip_address != b.ip_address or a.port != b.port
            for a, b in zip(merged, self.peers, strict=False)
        )
        if changed:
            self.peers = merged
            self.recompute_local_coverage()
        return changed

    async def _refresh_peers_on_demand_for_auth(
        self, cooldown_seconds: float = 2.0
    ) -> bool:
        """Rate-limited on-demand tracker fetch so newly joined peers are authorized immediately."""
        if (
            self.state != NodeState.RUNNING
            or not _is_tracker_enabled()
            or self.network_status != NetworkStatus.ONLINE
            or self.room_id is None
            or self.model_id is None
        ):
            return False

        now = time.monotonic()
        if (now - self._last_ondemand_peer_refresh_at) < cooldown_seconds:
            return False

        async with self._get_ondemand_peer_refresh_lock():
            now = time.monotonic()
            if (now - self._last_ondemand_peer_refresh_at) < cooldown_seconds:
                return False
            self._last_ondemand_peer_refresh_at = now
            try:
                refreshed = await self.tracker_client.fetch_peers(
                    model_id=self.model_id,
                    room_id=self.room_id,
                    room_key_hash=self.room_key_hash,
                    node_id=self.node_id,
                )
            except Exception as exc:
                logger.debug("On-demand peer auth refresh failed: %s", exc)
                return False
            if self.state != NodeState.RUNNING or refreshed is None:
                return False
            cloud_peers = self._apply_peer_failover_overrides(
                [p for p in refreshed if p.peer_id != self.node_id]
            )
            self.peers = self._merge_cloud_and_lan_peers(
                cloud_peers, self._last_lan_peers
            )
            self.recompute_local_coverage()
            return True

    def _is_authorized_tcp_peer_ip(self, remote_ip: str | None) -> bool:
        """Authorize incoming TCP peer IP against `self.peers` only while RUNNING."""
        if self.state != NodeState.RUNNING:
            return False
        if not remote_ip:
            return False
        if self._matching_peers_with_loopback_fallback(remote_ip):
            return True
        if self._sync_lan_peers_from_zeroconf_cache():
            return bool(self._matching_peers_with_loopback_fallback(remote_ip))
        return False

    def _resolve_authenticated_sender_peers(self) -> list[PeerNodeInfo] | None:
        """Resolve candidate sender peers from active transport context, or None if in-process."""
        auth_peer_id = self._get_authenticated_peer_id()
        tcp_peer_ip = current_tcp_peer_ip.get()
        if auth_peer_id is None and tcp_peer_ip is None:
            return None

        if auth_peer_id is not None:
            candidates = [p for p in self.peers if p.peer_id == auth_peer_id]
        else:
            assert tcp_peer_ip is not None
            candidates = self._matching_peers_with_loopback_fallback(tcp_peer_ip)

        if not candidates:
            raise RuntimeError("Rejected frame from unauthorized peer")
        return candidates

    def _require_head_sender_peer(self, frame_kind: str, request_id: str) -> None:
        """Require active transport sender to be a registered Head peer (`shard_layer_start == 0`)."""
        candidates = self._resolve_authenticated_sender_peers()
        if candidates is None:
            return
        if not any(peer.shard_layer_start == 0 for peer in candidates):
            logger.warning(
                "Rejecting %s for request %s from non-Head peer.",
                frame_kind,
                request_id,
            )
            raise RuntimeError(
                f"Rejected {frame_kind} for request {request_id}: sender is not a Head peer"
            )

    def _require_tail_sender_peer(self, request_id: str) -> None:
        """Require active transport sender to be a Tail peer covering the final layer."""
        candidates = self._resolve_authenticated_sender_peers()
        if candidates is None:
            return
        expected_final_layer: int = (
            self.model_runner.total_layers - 1
            if (
                self.model_runner is not None
                and getattr(self.model_runner, "total_layers", 0) > 0
            )
            else max((p.shard_layer_end for p in self.peers), default=0)
        )
        if not any(peer.shard_layer_end >= expected_final_layer for peer in candidates):
            logger.warning(
                "Rejecting decoded token for request %s from non-Tail peer (expected final layer %d).",
                request_id,
                expected_final_layer,
            )
            raise RuntimeError(
                f"Rejected decoded token for request {request_id}: "
                f"sender does not cover final layer {expected_final_layer}"
            )

    def _is_authorized_peer_endpoint(
        self,
        ip: str,
        port: int,
        requester_peer_id: str | None = None,
    ) -> bool:
        """Verify `(ip, port)` or cryptographic QUIC/relay peer identity matches `self.peers`."""
        if not self.peers:
            return False
        if requester_peer_id is not None and not any(
            p.peer_id == requester_peer_id for p in self.peers
        ):
            return False
        auth_peer_id = self._get_authenticated_peer_id()
        if auth_peer_id is not None:
            if auth_peer_id not in {p.peer_id for p in self.peers}:
                return False
            if requester_peer_id is not None and requester_peer_id != auth_peer_id:
                return False
            return True

        tcp_peer_ip = current_tcp_peer_ip.get()
        if tcp_peer_ip is not None and not self._matching_peers_with_loopback_fallback(
            tcp_peer_ip
        ):
            return False

        if not self._matches_peer_endpoint(self.peers, ip, port):
            return False
        if requester_peer_id is not None:
            matched_peer = self._peer_for_endpoint(ip, port)
            if matched_peer is None or matched_peer.peer_id != requester_peer_id:
                return False
        return True

    def _is_authorized_activation_origin(
        self,
        origin_ip: str,
        origin_port: int,
        origin_peer_id: str | None = None,
    ) -> bool:
        """Verify `frame.origin_ip`/`origin_port`/`origin_peer_id` and immediate hop identity."""
        if not self.peers:
            return False
        head_peers = [peer for peer in self.peers if peer.shard_layer_start == 0]
        allowed_peers = head_peers if head_peers else self.peers

        origin_peer: PeerNodeInfo | None = None
        if origin_peer_id is not None:
            origin_peer = next(
                (p for p in allowed_peers if p.peer_id == origin_peer_id), None
            )
            if origin_peer is None:
                return False
            if not (1 <= origin_port <= 65535):
                return False
            parsed_origin = _parse_comparable_ip(origin_ip)
            if (
                parsed_origin is None
                or parsed_origin.is_unspecified
                or parsed_origin.is_multicast
            ):
                return False
        else:
            parsed_origin = _parse_comparable_ip(origin_ip)

        auth_peer_id = self._get_authenticated_peer_id()
        if auth_peer_id is not None:
            sender_peer = next(
                (p for p in self.peers if p.peer_id == auth_peer_id), None
            )
            if sender_peer is None:
                return False
            if origin_peer is not None:
                return auth_peer_id == origin_peer.peer_id or (
                    sender_peer.shard_layer_end < self.shard_layer_start
                )
            if self._matches_peer_endpoint(allowed_peers, origin_ip, origin_port):
                return True
            # Over NAT/CGNAT or dual-stack QUIC/relay, peer identity is already authenticated.
            return any(p.peer_id == auth_peer_id for p in allowed_peers) or (
                sender_peer.shard_layer_end < self.shard_layer_start
            )

        if parsed_origin is None or parsed_origin.is_link_local:
            return False

        tcp_peer_ip = current_tcp_peer_ip.get()
        if tcp_peer_ip is not None:
            tcp_sender_peers = self._matching_peers_with_loopback_fallback(tcp_peer_ip)
            if not tcp_sender_peers:
                return False
            if origin_peer is not None:
                return any(
                    p.peer_id == origin_peer.peer_id
                    or p.shard_layer_end < self.shard_layer_start
                    for p in tcp_sender_peers
                )
            return self._matches_peer_endpoint(allowed_peers, origin_ip, origin_port)

        if origin_peer is not None:
            if self._matches_peer_endpoint([origin_peer], origin_ip, origin_port):
                return True
            return any(
                p.shard_layer_end < self.shard_layer_start
                and p.peer_id != origin_peer.peer_id
                for p in self.peers
            )
        return self._matches_peer_endpoint(allowed_peers, origin_ip, origin_port)

    async def handle_incoming_activation(self, frame: ActivationFrame) -> None:
        """Callback triggered by `receive_activations` when an upstream peer pushes a tensor."""
        if self.model_runner is None or self.state != NodeState.RUNNING:
            logger.warning(
                "Rejecting incoming activation frame because node is not RUNNING."
            )
            raise RuntimeError(
                "Node is not RUNNING and cannot process incoming activation frames."
            )

        if not self._is_authorized_activation_origin(
            frame.origin_ip,
            frame.origin_port,
            origin_peer_id=frame.origin_peer_id,
        ):
            self._sync_lan_peers_from_zeroconf_cache()
            if not self._is_authorized_activation_origin(
                frame.origin_ip,
                frame.origin_port,
                origin_peer_id=frame.origin_peer_id,
            ) and (
                self._get_authenticated_peer_id() is not None
                or self.network_status == NetworkStatus.ONLINE
            ):
                await self._refresh_peers_on_demand_for_auth()
        if not self._is_authorized_activation_origin(
            frame.origin_ip,
            frame.origin_port,
            origin_peer_id=frame.origin_peer_id,
        ):
            logger.warning(
                "Rejecting incoming activation frame from unauthorized origin %s:%d (peer=%s).",
                frame.origin_ip,
                frame.origin_port,
                frame.origin_peer_id,
            )
            raise RuntimeError(
                f"Rejected activation frame from unauthorized origin {frame.origin_ip}:{frame.origin_port}."
            )

        if (
            self.model_runner.has_native_llama
            and not self.model_runner.supports_pipeline_sharding
        ):
            raise RuntimeError(
                "Multi-node hidden-state pipeline sharding is not supported for GGUF "
                "(llama_cpp) models. Distributed layer sharding requires Safetensors/PyTorch "
                "weights or single-node GGUF execution."
            )

        async with self.get_compute_lock():
            output_tensor_bytes, output_shape = await asyncio.to_thread(
                self.model_runner.forward_pass,
                frame.raw_tensor_bytes,
                shape=frame.shape,
                request_id=frame.request_id,
                step_index=frame.step_index,
            )

        completed_layer: int = self.shard_layer_end
        is_final_layer: bool = completed_layer >= (frame.total_layers - 1)
        next_peer: PeerNodeInfo | None = (
            None if is_final_layer else self.find_next_hop_peer(completed_layer)
        )

        if is_final_layer or (not self.model_runner.is_real_model and next_peer is None):
            async with self.get_compute_lock():
                token_id, token_text, is_eos = await asyncio.to_thread(
                    self.model_runner.decode_final_layer_to_token,
                    output_tensor_bytes,
                    step_index=frame.step_index,
                    max_tokens=frame.max_tokens,
                    request_id=frame.request_id,
                    temperature=frame.temperature,
                )
            token_packet: bytes = serialize_decoded_token(
                request_id=frame.request_id,
                step_index=frame.step_index,
                token_id=token_id,
                token_text=token_text,
                is_eos=is_eos,
            )
            origin_peer: PeerNodeInfo | None = None
            if frame.origin_peer_id is not None:
                origin_peer = next(
                    (p for p in self.peers if p.peer_id == frame.origin_peer_id),
                    None,
                )
            else:
                origin_peer = self._peer_for_endpoint(frame.origin_ip, frame.origin_port)
                if origin_peer is None:
                    auth_sender_id = self._get_authenticated_peer_id()
                    if auth_sender_id is not None:
                        sender_peer = next(
                            (p for p in self.peers if p.peer_id == auth_sender_id),
                            None,
                        )
                        if sender_peer is not None and sender_peer.shard_layer_start == 0:
                            origin_peer = sender_peer
                if origin_peer is None:
                    head_peers = self.find_head_node_peers()
                    if len(head_peers) == 1:
                        origin_peer = head_peers[0]

            dest_ip = (
                origin_peer.ip_address if origin_peer is not None else frame.origin_ip
            )
            dest_port = (
                origin_peer.port if origin_peer is not None else frame.origin_port
            )
            dest_peer_id = (
                origin_peer.peer_id
                if origin_peer is not None
                else frame.origin_peer_id
            )
            await self._send_to_endpoint(
                ip=dest_ip,
                port=dest_port,
                frame=token_packet,
                target_peer_id=dest_peer_id,
            )
        elif next_peer is not None:
            next_candidates = self.find_candidate_peers_for_next_layer(completed_layer)
            next_timeout = self.resolve_step_timeout(
                frame.step_index,
                len(next_candidates),
                next_candidates[0].peer_id if next_candidates else None,
            )
            lan_uncongested = (
                self.network_status == NetworkStatus.LAN_ONLY
                and not congestion_monitor.is_congested
                and os.getenv("SHARDAI_FORCE_LAN_COMPRESSION", "false").lower() != "true"
            )
            next_frame_bytes: bytes = serialize_activation_tensor(
                tensor_data=output_tensor_bytes,
                shape=output_shape,
                request_id=frame.request_id,
                origin_ip=frame.origin_ip,
                origin_port=frame.origin_port,
                current_layer=completed_layer,
                total_layers=frame.total_layers,
                step_index=frame.step_index,
                max_tokens=frame.max_tokens,
                network_congested=congestion_monitor.is_congested,
                force_compression=not lan_uncongested,
                temperature=frame.temperature,
                use_bfloat16_wire=self._should_use_bf16_wire(output_tensor_bytes),
                use_int8_wire=self._should_use_int8_wire(
                    output_tensor_bytes, step_index=frame.step_index
                ),
                origin_peer_id=frame.origin_peer_id,
            )
            await self.send_with_failover(
                completed_layer=completed_layer,
                frame_bytes=next_frame_bytes,
                timeout_seconds=15.0,
                ack_timeout_seconds=next_timeout,
            )
        else:
            err_msg = (
                f"Middle node completed layer {completed_layer}/{frame.total_layers - 1} "
                f"but no downstream peer is registered for layer {completed_layer + 1}."
            )
            logger.error(err_msg)
            raise RuntimeError(err_msg)

    @staticmethod
    def _enqueue_proxy_frame(
        proxy_queue: asyncio.Queue[
            DecodedTokenFrame | InferenceErrorFrame | InferenceHeartbeatFrame
        ],
        frame: DecodedTokenFrame | InferenceErrorFrame | InferenceHeartbeatFrame,
    ) -> None:
        """Push a decoded token, error, or heartbeat into a proxy queue cleanly."""
        if isinstance(frame, InferenceHeartbeatFrame):
            if not proxy_queue.full():
                proxy_queue.put_nowait(frame)
            return
        if proxy_queue.full():
            try:
                proxy_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        proxy_queue.put_nowait(frame)

    async def handle_incoming_inference_heartbeat(
        self, hb_frame: InferenceHeartbeatFrame
    ) -> None:
        """Callback triggered on a proxying non-Head node when the Head sends a keep-alive."""
        proxy_queue = self.pending_proxy_queues.get(hb_frame.request_id)
        if proxy_queue is None:
            logger.debug(
                "Rejecting inference heartbeat for inactive/unknown proxy request %s.",
                hb_frame.request_id,
            )
            raise UnknownInferenceRequestError(
                f"Unknown or inactive proxy request {hb_frame.request_id}"
            )
        self._require_head_sender_peer("inference heartbeat", hb_frame.request_id)
        self._enqueue_proxy_frame(proxy_queue, hb_frame)

    async def handle_incoming_decoded_token(self, token_frame: DecodedTokenFrame) -> None:
        """Callback triggered when a Tail Node or Head Node returns a decoded token."""
        proxy_queue = self.pending_proxy_queues.get(token_frame.request_id)
        if proxy_queue is not None:
            self._require_head_sender_peer("proxied decoded token", token_frame.request_id)
            self._enqueue_proxy_frame(proxy_queue, token_frame)
            return

        queue = self.pending_token_queues.get(token_frame.request_id)
        if queue is None:
            logger.debug(
                "Rejecting decoded token for inactive/unknown request %s (step %d).",
                token_frame.request_id,
                token_frame.step_index,
            )
            raise UnknownInferenceRequestError(
                f"Unknown or inactive inference request {token_frame.request_id}"
            )

        self._require_tail_sender_peer(token_frame.request_id)

        expected_step: int | None = self.active_request_steps.get(token_frame.request_id)
        if expected_step is not None and token_frame.step_index != expected_step:
            logger.warning(
                "Discarding stale/out-of-order decoded token for request %s: "
                "expected step %d, got step %d.",
                token_frame.request_id,
                expected_step,
                token_frame.step_index,
            )
            return

        if queue.full():
            try:
                dropped = queue.get_nowait()
                logger.warning(
                    "Token queue full for request %s; dropped oldest queued token (step %d).",
                    token_frame.request_id,
                    dropped.step_index,
                )
            except asyncio.QueueEmpty:
                pass
        queue.put_nowait(token_frame)

    async def handle_incoming_inference_error(
        self, error_frame: InferenceErrorFrame
    ) -> None:
        """Callback triggered when a downstream/Head peer returns a terminal inference error."""
        bundle_queue = self.pending_tensor_bundle_queues.get(error_frame.request_id)
        if bundle_queue is not None:
            self._resolve_authenticated_sender_peers()
            if not bundle_queue.full():
                bundle_queue.put_nowait(error_frame)
            return
        self._require_head_sender_peer("inference error", error_frame.request_id)
        proxy_queue = self.pending_proxy_queues.get(error_frame.request_id)
        if proxy_queue is None:
            logger.debug(
                "Dropping inference error frame for inactive/unknown proxy request %s (status=%d).",
                error_frame.request_id,
                error_frame.status_code,
            )
            return
        self._enqueue_proxy_frame(proxy_queue, error_frame)

    async def handle_incoming_inference_request(
        self, frame: InferenceRequestFrame
    ) -> None:
        """Callback triggered on a Head Node when a non-Head peer proxies an inference request."""
        if self.model_runner is None or self.state != NodeState.RUNNING:
            logger.warning(
                "Rejecting incoming proxied inference request because node is not RUNNING."
            )
            raise RuntimeError(
                "Node is not RUNNING and cannot process incoming proxied inference requests."
            )

        if not self.model_runner.is_head_node:
            logger.warning(
                "Rejecting incoming proxied inference request on non-Head node (layers %d..%d).",
                self.shard_layer_start,
                self.shard_layer_end,
            )
            raise RuntimeError(
                "Non-Head node cannot accept proxied inference requests."
            )

        if not self._is_authorized_peer_endpoint(
            frame.requester_ip,
            frame.requester_port,
            requester_peer_id=frame.requester_peer_id,
        ):
            self._sync_lan_peers_from_zeroconf_cache()
            if not self._is_authorized_peer_endpoint(
                frame.requester_ip,
                frame.requester_port,
                requester_peer_id=frame.requester_peer_id,
            ) and (
                self._get_authenticated_peer_id() is not None
                or self.network_status == NetworkStatus.ONLINE
            ):
                await self._refresh_peers_on_demand_for_auth()
        if not self._is_authorized_peer_endpoint(
            frame.requester_ip,
            frame.requester_port,
            requester_peer_id=frame.requester_peer_id,
        ):
            logger.warning(
                "Rejecting incoming proxied inference request from unauthorized peer %s:%d (peer=%s).",
                frame.requester_ip,
                frame.requester_port,
                frame.requester_peer_id,
            )
            raise RuntimeError(
                f"Rejected proxied inference request from unauthorized peer "
                f"{frame.requester_ip}:{frame.requester_port}."
            )

        if len(self._proxied_inference_tasks) >= _MAX_CONCURRENT_PROXIED_TASKS:
            logger.warning(
                "Rejecting incoming proxied inference request %s: reached max concurrent limit (%d).",
                frame.request_id,
                _MAX_CONCURRENT_PROXIED_TASKS,
            )
            raise RuntimeError(
                "Head Node reached maximum concurrent proxied inference capacity."
            )

        requester_peer_id: str | None = (
            self._get_authenticated_peer_id() or frame.requester_peer_id
        )
        if requester_peer_id is None:
            matched_requester = self._peer_for_endpoint(
                frame.requester_ip, frame.requester_port
            )
            if matched_requester is not None:
                requester_peer_id = matched_requester.peer_id
        try:
            self.validate_pipeline_preflight(
                has_image_attachments=messages_contain_image(frame.messages)
            )
        except HTTPException as exc:
            err_packet: bytes = serialize_inference_error(
                request_id=frame.request_id,
                status_code=exc.status_code,
                detail=str(exc.detail),
            )
            await self._send_to_endpoint(
                ip=frame.requester_ip,
                port=frame.requester_port,
                frame=err_packet,
                timeout_seconds=15.0,
                target_peer_id=requester_peer_id,
            )
            return

        task: asyncio.Task[None] = asyncio.create_task(
            self._run_proxied_inference_task(frame, requester_peer_id=requester_peer_id)
        )
        self._proxied_inference_tasks.add(task)
        task.add_done_callback(self._proxied_inference_tasks.discard)

    async def _run_proxied_inference_task(
        self,
        frame: InferenceRequestFrame,
        requester_peer_id: str | None = None,
    ) -> None:
        """Run a proxied inference request on the Head Node and stream tokens back to the requester."""
        proxy_stop_event = threading.Event()
        saw_eos: bool = False
        send_failed: bool = False
        last_step_idx: int = -1
        hb_interval: float = max(0.05, float(self.proxy_heartbeat_interval_seconds))

        async def _heartbeat_loop() -> None:
            """Send periodic keep-alive heartbeats while queued or running slow prefill/decode.

            A rejected (NACK) or failed heartbeat means the requester is gone (e.g. the
            client aborted the proxied stream), so stop generation and release the
            pipeline turn instead of computing up to `max_tokens` for nobody.
            """
            nonlocal send_failed
            try:
                while not proxy_stop_event.is_set() and not send_failed and not saw_eos:
                    await asyncio.sleep(hb_interval)
                    if proxy_stop_event.is_set() or send_failed or saw_eos:
                        break
                    is_computing_now = last_step_idx >= 0 or self._queued_pipeline_requests == 0
                    hb_packet = serialize_inference_heartbeat(
                        request_id=frame.request_id,
                        is_computing=is_computing_now,
                        progress_index=max(0, last_step_idx + 1),
                    )
                    try:
                        await self._send_to_endpoint(
                            ip=frame.requester_ip,
                            port=frame.requester_port,
                            frame=hb_packet,
                            timeout_seconds=15.0,
                            target_peer_id=requester_peer_id,
                        )
                    except Exception as hb_exc:
                        if proxy_stop_event.is_set() or saw_eos:
                            break
                        send_failed = True
                        proxy_stop_event.set()
                        logger.warning(
                            "Proxied heartbeat to %s:%d for request %s failed (%s); "
                            "stopping proxied generation.",
                            frame.requester_ip,
                            frame.requester_port,
                            frame.request_id,
                            hb_exc,
                        )
                        break
            except asyncio.CancelledError:
                pass

        hb_task: asyncio.Task[None] = asyncio.create_task(_heartbeat_loop())

        async def _send_error_back(status_code: int, detail: str) -> None:
            if send_failed:
                return
            err_packet: bytes = serialize_inference_error(
                request_id=frame.request_id,
                status_code=status_code,
                detail=detail,
            )
            try:
                await self._send_to_endpoint(
                    ip=frame.requester_ip,
                    port=frame.requester_port,
                    frame=err_packet,
                    timeout_seconds=15.0,
                    target_peer_id=requester_peer_id,
                )
            except Exception as err_send_exc:
                logger.warning(
                    "Failed to return InferenceErrorFrame to %s:%d for request %s: %s",
                    frame.requester_ip,
                    frame.requester_port,
                    frame.request_id,
                    err_send_exc,
                )

        try:
            async with aclosing(
                self.stream_p2p_pipeline_tokens(
                    prompt=frame.prompt,
                    max_tokens=frame.max_tokens,
                    compress_activations=frame.compress_activations,
                    messages=frame.messages,
                    temperature=frame.temperature,
                    stop_event=proxy_stop_event,
                    media_params=frame.media_params,
                    _is_proxied_request=True,
                )
            ) as token_stream:
                async for _req_id, step_idx, token_id, token_text, is_eos in token_stream:
                    if send_failed or proxy_stop_event.is_set():
                        break
                    last_step_idx = step_idx
                    if is_eos:
                        saw_eos = True
                    token_packet: bytes = serialize_decoded_token(
                        request_id=frame.request_id,
                        step_index=step_idx,
                        token_id=token_id,
                        token_text=token_text,
                        is_eos=is_eos,
                    )
                    try:
                        await self._send_to_endpoint(
                            ip=frame.requester_ip,
                            port=frame.requester_port,
                            frame=token_packet,
                            timeout_seconds=15.0,
                            target_peer_id=requester_peer_id,
                        )
                    except Exception as send_exc:
                        send_failed = True
                        proxy_stop_event.set()
                        logger.warning(
                            "Failed to stream proxied token to %s:%d for request %s: %s",
                            frame.requester_ip,
                            frame.requester_port,
                            frame.request_id,
                            send_exc,
                        )
                        break
                    if is_eos:
                        break

            if not saw_eos and not send_failed and not proxy_stop_event.is_set():
                eos_packet: bytes = serialize_decoded_token(
                    request_id=frame.request_id,
                    step_index=last_step_idx + 1,
                    token_id=0,
                    token_text="",
                    is_eos=True,
                )
                try:
                    await self._send_to_endpoint(
                        ip=frame.requester_ip,
                        port=frame.requester_port,
                        frame=eos_packet,
                        timeout_seconds=15.0,
                        target_peer_id=requester_peer_id,
                    )
                except Exception as eos_send_exc:
                    send_failed = True
                    logger.warning(
                        "Failed to send final EOS token to %s:%d for request %s: %s",
                        frame.requester_ip,
                        frame.requester_port,
                        frame.request_id,
                        eos_send_exc,
                    )
        except asyncio.CancelledError:
            proxy_stop_event.set()
            raise
        except HTTPException as exc:
            proxy_stop_event.set()
            await _send_error_back(exc.status_code, str(exc.detail))
        except Exception as exc:
            proxy_stop_event.set()
            logger.error(
                "Proxied inference task failed for request %s: %s",
                frame.request_id,
                exc,
                exc_info=True,
            )
            await _send_error_back(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                _format_diagnostic_runtime_error(exc),
            )
        finally:
            proxy_stop_event.set()
            if not hb_task.done():
                hb_task.cancel()
            try:
                await hb_task
            except (asyncio.CancelledError, Exception):
                pass

    @staticmethod
    def _drain_token_queue_for_step(
        token_queue: asyncio.Queue[DecodedTokenFrame],
        request_id: str,
        expected_step: int,
        *,
        discard_all: bool = False,
    ) -> int:
        """Drain stale or leftover frames from a request's token queue before sending a hop."""
        retained: list[DecodedTokenFrame] = []
        discarded: int = 0
        while True:
            try:
                queued = token_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if (
                not discard_all
                and queued.request_id == request_id
                and queued.step_index == expected_step
            ):
                retained.append(queued)
            else:
                discarded += 1
                logger.warning(
                    "Drained stale/leftover token frame for request %s "
                    "(got step %d, expected step %d).",
                    request_id,
                    queued.step_index,
                    expected_step,
                )
        for item in retained:
            if not token_queue.full():
                token_queue.put_nowait(item)
        return discarded

    @staticmethod
    async def _wait_for_step_token(
        token_queue: asyncio.Queue[DecodedTokenFrame],
        request_id: str,
        expected_step: int,
        timeout_seconds: float,
        stop_event: threading.Event | None = None,
    ) -> DecodedTokenFrame:
        """Await a `DecodedTokenFrame` matching `(request_id, expected_step)` within a fixed deadline."""
        deadline: float = time.monotonic() + timeout_seconds
        while True:
            if stop_event is not None and stop_event.is_set():
                raise _PipelineStopRequested()
            remaining: float = deadline - time.monotonic()
            if remaining <= 0.0:
                raise asyncio.TimeoutError(
                    f"Timed out waiting for decoded token at step {expected_step} "
                    f"for request {request_id}."
                )
            wait_slice: float = min(0.2, remaining) if stop_event is not None else remaining
            try:
                candidate_frame: DecodedTokenFrame = await asyncio.wait_for(
                    token_queue.get(),
                    timeout=wait_slice,
                )
            except asyncio.TimeoutError:
                if stop_event is not None:
                    continue
                raise
            if (
                candidate_frame.request_id != request_id
                or candidate_frame.step_index != expected_step
            ):
                logger.warning(
                    "Skipped mismatched token frame in queue for request %s: "
                    "expected step %d, got step %d (req=%s).",
                    request_id,
                    expected_step,
                    candidate_frame.step_index,
                    candidate_frame.request_id,
                )
                continue
            return candidate_frame

    def _raise_if_unsupported_gguf_sharding(
        self, next_peer: PeerNodeInfo | None
    ) -> None:
        """Reject multi-node hidden-state pipeline sharding when running a GGUF llama_cpp model."""
        if self.model_runner is None:
            return
        if (
            self.model_runner.has_native_llama
            and not self.model_runner.supports_pipeline_sharding
            and (
                next_peer is not None
                or self.shard_layer_end < (self.total_layers - 1)
            )
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "Multi-node hidden-state pipeline sharding is not supported for GGUF "
                    "(llama_cpp) models. Distributed layer sharding requires Safetensors/PyTorch "
                    "weights or single-node GGUF execution."
                ),
            )

    def validate_pipeline_preflight(
        self,
        *,
        has_image_attachments: bool = False,
    ) -> None:
        """Validate node readiness, Head Node role, and downstream peer availability before streaming.

        Must be called prior to returning a `StreamingResponse` so HTTP 400 / 422 / 503 errors
        are returned with proper HTTP status codes instead of raising after HTTP 200 OK.
        """
        if self.state != NodeState.RUNNING or self.model_runner is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Node must be RUNNING before invoking pipeline inference.",
            )
        if not self.model_runner.is_real_model:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Model weights are not loaded or failed to initialize. "
                    "Please reload the model and try again."
                ),
            )
        if not self.model_runner.is_head_node:
            head_peers = self.find_head_node_peers()
            if not head_peers:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"This node hosts layers {self.shard_layer_start}..{self.shard_layer_end}. "
                        "Inference requests must enter via a Head Node holding layer 0, "
                        "and no Head Node peer is currently registered."
                    ),
                )
            if not has_image_attachments:
                self._raise_if_unsupported_gguf_sharding(head_peers[0])
            return

        next_peer_initial: PeerNodeInfo | None = self.find_next_hop_peer(
            self.shard_layer_end
        )
        if not has_image_attachments and not getattr(self.model_runner, "is_media_model", False):
            self._raise_if_unsupported_gguf_sharding(next_peer_initial)
        if (
            not getattr(self.model_runner, "is_media_model", False)
            and self.shard_layer_end < (self.total_layers - 1)
            and next_peer_initial is None
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"This node hosts layers {self.shard_layer_start}..{self.shard_layer_end} of "
                    f"{self.total_layers}, and no downstream peer is registered for layer "
                    f"{self.shard_layer_end + 1}. Register peers via POST /peers/register or "
                    "allocate enough RAM to host all layers."
                ),
            )

    async def _stream_native_async(
        self,
        prompt: str,
        messages: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        stop_event: threading.Event | None = None,
    ) -> AsyncIterator[tuple[int, str, bool]]:
        """Stream native llama_cpp tokens asynchronously, serialized by `get_compute_lock()` with cancellation."""
        cancel_event: threading.Event = (
            stop_event if stop_event is not None else threading.Event()
        )
        if cancel_event.is_set() or self.model_runner is None:
            return

        async with self.get_compute_lock():
            runner = self.model_runner
            if cancel_event.is_set() or runner is None:
                return

            queue_maxsize: int = max(1, int(self.native_stream_queue_maxsize))
            # Reserve 1 extra slot so terminal sentinel (None or Exception) never drops on QueueFull
            queue: asyncio.Queue[tuple[int, str, bool] | None | Exception] = asyncio.Queue(
                maxsize=queue_maxsize + 1
            )
            loop = asyncio.get_running_loop()
            slot_cond: threading.Condition = threading.Condition()
            in_flight: int = 0
            consumer_closed: bool = False

            def _release_slot() -> None:
                nonlocal in_flight
                with slot_cond:
                    if in_flight > 0:
                        in_flight -= 1
                    slot_cond.notify_all()

            def _put_if_active(
                payload: tuple[int, str, bool] | None | Exception,
                is_token: bool,
            ) -> None:
                if consumer_closed or (is_token and cancel_event.is_set()):
                    if is_token:
                        _release_slot()
                    return
                try:
                    queue.put_nowait(payload)
                except asyncio.QueueFull:
                    if is_token:
                        _release_slot()

            def _enqueue_threadsafe(
                payload: tuple[int, str, bool] | None | Exception,
                *,
                is_token: bool,
            ) -> bool:
                if loop.is_closed():
                    if is_token:
                        _release_slot()
                    return False
                try:
                    loop.call_soon_threadsafe(_put_if_active, payload, is_token)
                    return True
                except RuntimeError:
                    if is_token:
                        _release_slot()
                    return False

            def _worker() -> None:
                nonlocal in_flight
                sent_terminal: bool = False
                try:
                    stream_fn = runner.stream_native
                    kwargs: dict[str, Any] = {
                        "prompt": prompt,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    }
                    try:
                        sig = inspect.signature(stream_fn)
                        has_var_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD
                            for p in sig.parameters.values()
                        )
                        if "stop_event" in sig.parameters or has_var_kw:
                            kwargs["stop_event"] = cancel_event
                        elif "cancel_event" in sig.parameters:
                            kwargs["cancel_event"] = cancel_event
                    except (TypeError, ValueError):
                        pass

                    with closing(stream_fn(**kwargs)) as native_gen:
                        for step, text, is_eos in native_gen:
                            if cancel_event.is_set():
                                break
                            with slot_cond:
                                while (
                                    in_flight >= queue_maxsize
                                    and not cancel_event.is_set()
                                ):
                                    slot_cond.wait(timeout=0.05)
                                if cancel_event.is_set():
                                    break
                                in_flight += 1
                            if not _enqueue_threadsafe((step, text, is_eos), is_token=True):
                                break
                            if is_eos or cancel_event.is_set():
                                break
                except Exception as exc:
                    if not cancel_event.is_set():
                        sent_terminal = True
                        _enqueue_threadsafe(exc, is_token=False)
                    else:
                        logger.debug(
                            "Ignoring post-cancel native worker exception: %s", exc
                        )
                finally:
                    if not sent_terminal:
                        _enqueue_threadsafe(None, is_token=False)

            fut: asyncio.Future[None] = loop.run_in_executor(None, _worker)

            def _consume_future_exception(done_fut: asyncio.Future[None]) -> None:
                if not done_fut.cancelled():
                    done_fut.exception()

            fut.add_done_callback(_consume_future_exception)

            try:
                while True:
                    if cancel_event.is_set():
                        break
                    if not queue.empty():
                        item = queue.get_nowait()
                    else:
                        get_task: asyncio.Task[
                            tuple[int, str, bool] | None | Exception
                        ] = asyncio.create_task(queue.get())
                        try:
                            while not get_task.done():
                                if cancel_event.is_set():
                                    break
                                await asyncio.wait({get_task}, timeout=0.05)
                            if not get_task.done():
                                get_task.cancel()
                                try:
                                    await get_task
                                except asyncio.CancelledError:
                                    pass
                                break
                            item = get_task.result()
                        except BaseException:
                            if not get_task.done():
                                get_task.cancel()
                                try:
                                    await get_task
                                except asyncio.CancelledError:
                                    pass
                            elif not get_task.cancelled():
                                get_task.exception()
                            raise

                    if item is None:
                        break
                    if isinstance(item, Exception):
                        raise item
                    _release_slot()
                    if cancel_event.is_set():
                        break
                    yield item
            finally:
                consumer_closed = True
                cancel_event.set()
                with slot_cond:
                    slot_cond.notify_all()
                while not queue.empty():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                if not fut.done():
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(fut),
                            timeout=self.native_cancel_wait_timeout_seconds,
                        )
                    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                        pass
                while not queue.empty():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break

    async def _stream_via_head_node_proxy(
        self,
        prompt: str,
        max_tokens: int,
        compress_activations: bool = True,
        messages: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        stop_event: threading.Event | None = None,
        media_params: dict[str, Any] | None = None,
    ) -> AsyncIterator[tuple[str, int, int, str, bool]]:
        """Proxy an inference request from a non-Head node to an authorized Head Node peer."""
        head_peers = self.find_head_node_peers()
        if not head_peers:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"This node hosts layers {self.shard_layer_start}..{self.shard_layer_end}. "
                    "Inference requests must enter via a Head Node holding layer 0, "
                    "and no Head Node peer is currently registered."
                ),
            )
        if self.p2p_listen_port is None:
            raise RuntimeError(
                "Local P2P listener port is not bound; cannot receive proxied tokens from Head Node."
            )

        effective_max_tokens: int = max(1, min(int(max_tokens), MAX_PROXIED_TOKENS))
        proxy_request_id: str = str(uuid.uuid4())
        proxy_queue: asyncio.Queue[
            DecodedTokenFrame | InferenceErrorFrame | InferenceHeartbeatFrame
        ] = asyncio.Queue(maxsize=1024)
        self.pending_proxy_queues[proxy_request_id] = proxy_queue

        try:
            selected_head: PeerNodeInfo | None = None
            last_exc: Exception | None = None
            failed_heads: list[PeerNodeInfo] = []

            for idx, candidate in enumerate(head_peers):
                if stop_event is not None and stop_event.is_set():
                    return
                advertise_ip: str = _resolve_advertise_ip(
                    candidate.ip_address,
                    candidate.port,
                    public_ip=self.public_ip,
                )
                req_bytes: bytes = serialize_inference_request(
                    request_id=proxy_request_id,
                    requester_ip=advertise_ip,
                    requester_port=self.p2p_listen_port,
                    prompt=prompt,
                    messages=messages,
                    max_tokens=effective_max_tokens,
                    temperature=temperature,
                    compress_activations=compress_activations,
                    requester_peer_id=self.node_id,
                    media_params=media_params,
                )
                try:
                    await self.send_frame_to_peer(
                        peer=candidate,
                        frame=req_bytes,
                        timeout_seconds=15.0,
                        ack_timeout_seconds=30.0,
                    )
                    selected_head = candidate
                    if idx > 0:
                        self._promote_failover_peer(
                            promoted_peer=candidate,
                            failed_peers=failed_heads,
                        )
                    break
                except (TimeoutError, asyncio.TimeoutError, OSError, RuntimeError) as exc:
                    last_exc = exc
                    failed_heads.append(candidate)
                    logger.warning(
                        "Head Node %s (%s:%d) failed to accept proxied request (%s); trying backup Head...",
                        candidate.peer_id,
                        candidate.ip_address,
                        candidate.port,
                        exc,
                    )

            if selected_head is None:
                raise RuntimeError(
                    f"All Head Node peers failed to accept proxied inference request: {last_exc}"
                ) from last_exc

            current_step = 0
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                idle_timeout = self.resolve_step_timeout(
                    current_step, 1, selected_head.peer_id
                )
                deadline: float = time.monotonic() + idle_timeout
                frame: (
                    DecodedTokenFrame | InferenceErrorFrame | InferenceHeartbeatFrame | None
                ) = None
                while True:
                    if stop_event is not None and stop_event.is_set():
                        return
                    remaining: float = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise RuntimeError(
                            f"Timed out waiting for proxied inference token from Head Node "
                            f"{selected_head.peer_id} ({selected_head.ip_address}:{selected_head.port}) "
                            f"for request {proxy_request_id}."
                        )
                    wait_slice: float = min(0.25, remaining)
                    try:
                        frame = await asyncio.wait_for(
                            proxy_queue.get(),
                            timeout=wait_slice,
                        )
                    except asyncio.TimeoutError:
                        continue
                    if isinstance(frame, InferenceHeartbeatFrame):
                        deadline = time.monotonic() + idle_timeout
                        continue
                    break

                if isinstance(frame, InferenceErrorFrame):
                    if (
                        400 <= frame.status_code < 500
                        or frame.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
                    ):
                        raise HTTPException(
                            status_code=frame.status_code,
                            detail=frame.detail,
                        )
                    raise RuntimeError(frame.detail)

                current_step = frame.step_index + 1
                yield (
                    proxy_request_id,
                    frame.step_index,
                    frame.token_id,
                    frame.token_text,
                    frame.is_eos,
                )
                if frame.is_eos:
                    break
        finally:
            self.pending_proxy_queues.pop(proxy_request_id, None)

    def _record_inference_telemetry(self, summary: InferenceTelemetrySummary) -> None:
        """Store and log structured latency/throughput telemetry for the latest completed request."""
        self.last_inference_telemetry = summary
        logger.info("INFERENCE_TELEMETRY %s", summary.model_dump_json())

    async def stream_p2p_pipeline_tokens(
        self,
        prompt: str,
        max_tokens: int,
        compress_activations: bool = True,
        messages: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        stop_event: threading.Event | None = None,
        media_params: dict[str, Any] | None = None,
        _is_proxied_request: bool = False,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> AsyncIterator[tuple[str, int, int, str, bool]]:
        """Execute distributed P2P pipeline inference and yield `(request_id, step, token_id, text, is_eos)`."""
        has_images: bool = messages_contain_image(messages)
        self.validate_pipeline_preflight(has_image_attachments=has_images)
        assert self.model_runner is not None

        if media_params is not None:
            if not getattr(self.model_runner, "is_media_model", False):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Active model '{self.model_id}' is not a generative media model."
                    ),
                )
            expected_kind = media_params.get("media_kind")
            actual_kind = getattr(self.model_runner, "media_kind", None)
            if expected_kind is not None and actual_kind != expected_kind:
                error_code = (
                    "model_not_image_generator"
                    if expected_kind == "image"
                    else "model_not_video_generator"
                )
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Active model '{self.model_id}' is a '{actual_kind}' generator, "
                        f"not a '{expected_kind}' generator ({error_code})."
                    ),
                )

        if not self.model_runner.is_head_node:
            async with aclosing(
                self._stream_via_head_node_proxy(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    compress_activations=compress_activations,
                    messages=messages,
                    temperature=temperature,
                    stop_event=stop_event,
                    media_params=media_params,
                )
            ) as proxied_stream:
                async for item in proxied_stream:
                    yield item
            return

        async with self._acquire_pipeline_turn(stop_event=stop_event) as turn_acquired:
            if not turn_acquired or self.model_runner is None:
                return

            next_peer_initial: PeerNodeInfo | None = self.find_next_hop_peer(
                self.shard_layer_end
            )
            if not has_images and not getattr(self.model_runner, "is_media_model", False):
                self._raise_if_unsupported_gguf_sharding(next_peer_initial)

            request_id: str = str(uuid.uuid4())
            if getattr(self.model_runner, "is_media_model", False):
                ref_image_urls: list[str] = []
                if messages:
                    _, ref_image_urls = extract_image_urls_and_template_messages(
                        messages, "<image>"
                    )
                count = int(media_params.get("n", 1)) if media_params else 1
                width = media_params.get("width") if media_params else None
                height = media_params.get("height") if media_params else None
                negative_prompt = (
                    media_params.get("negative_prompt") if media_params else None
                )
                steps = media_params.get("steps") if media_params else None
                guidance_scale = (
                    media_params.get("guidance_scale") if media_params else None
                )
                num_frames = media_params.get("num_frames") if media_params else None

                recorded_media_steps = [0]

                def _media_progress_wrapper(evt: dict[str, Any]) -> None:
                    if evt.get("stage") == "media_denoise":
                        total_st = evt.get("total_steps") or evt.get("step") or 0
                        recorded_media_steps[0] = max(recorded_media_steps[0], int(total_st))
                    if on_progress is not None:
                        on_progress(evt)

                media_stages_set = set(getattr(self.model_runner, "media_stages", []) or [])
                media_mode: Literal["solo_media", "stage_sharded"] = (
                    "solo_media"
                    if (
                        {"text_encode", "denoise", "vae_decode"}.issubset(media_stages_set)
                        or next_peer_initial is None
                        or self.shard_layer_end >= (self.total_layers - 1)
                    )
                    else "stage_sharded"
                )

                if media_params is not None:
                    step_idx = 0
                    for item_idx in range(count):
                        if stop_event is not None and stop_event.is_set():
                            return
                        item_req_id = request_id if item_idx == 0 else str(uuid.uuid4())
                        recorded_media_steps[0] = 0
                        media_t0 = time.perf_counter()
                        artifact = await self._execute_distributed_media_generation(
                            request_id=item_req_id,
                            prompt=prompt,
                            negative_prompt=negative_prompt,
                            input_image_urls=ref_image_urls or None,
                            width=width,
                            height=height,
                            num_inference_steps=steps,
                            num_frames=num_frames,
                            guidance_scale=guidance_scale,
                            stop_event=stop_event,
                            on_progress=_media_progress_wrapper if on_progress is not None else None,
                        )
                        media_elapsed_s = max(0.001, time.perf_counter() - media_t0)
                        used_steps = recorded_media_steps[0] or (int(steps) if steps else 0)
                        self._record_inference_telemetry(
                            InferenceTelemetrySummary(
                                request_id=item_req_id,
                                kind="video" if artifact.media_kind == "video" else "image",
                                mode=media_mode,
                                ttft_ms=round(media_elapsed_s * 1000.0, 2),
                                total_elapsed_ms=round(media_elapsed_s * 1000.0, 2),
                                media_steps=used_steps or None,
                                sec_per_step=round(media_elapsed_s / used_steps, 3) if used_steps > 0 else None,
                                peak_allocated_ram_mb=self.memory_manager.allocated_ram_mb,
                            )
                        )
                        raw_bytes, file_size = _read_bounded_p2p_media_bytes(
                            artifact.file_path
                        )
                        b64_str = base64.b64encode(raw_bytes).decode("ascii")
                        del raw_bytes
                        b64_chunks = _chunk_str(b64_str, MAX_P2P_MEDIA_STREAM_CHUNK_BYTES)
                        del b64_str
                        start_env = json.dumps(
                            {
                                "type": "media_start",
                                "index": item_idx,
                                "count": count,
                                "media_kind": artifact.media_kind,
                                "mime_type": artifact.mime_type,
                                "width": artifact.width,
                                "height": artifact.height,
                                "num_frames": artifact.num_frames,
                                "byte_length": file_size,
                                "total_chunks": len(b64_chunks),
                            },
                            separators=(",", ":"),
                        )
                        yield request_id, step_idx, 0, start_env, False
                        step_idx += 1
                        for chunk_idx, chunk_data in enumerate(b64_chunks):
                            chunk_env = json.dumps(
                                {
                                    "type": "media_chunk",
                                    "index": item_idx,
                                    "chunk_index": chunk_idx,
                                    "data": chunk_data,
                                },
                                separators=(",", ":"),
                            )
                            yield request_id, step_idx, 0, chunk_env, False
                            step_idx += 1
                        end_env = json.dumps(
                            {"type": "media_end", "index": item_idx},
                            separators=(",", ":"),
                        )
                        yield request_id, step_idx, 0, end_env, item_idx == (count - 1)
                        step_idx += 1
                    return

                media_t0 = time.perf_counter()
                artifact = await self._execute_distributed_media_generation(
                    request_id=request_id,
                    prompt=prompt,
                    input_image_urls=ref_image_urls or None,
                    stop_event=stop_event,
                    on_progress=_media_progress_wrapper,
                )
                media_elapsed_s = max(0.001, time.perf_counter() - media_t0)
                used_steps = recorded_media_steps[0]
                self._record_inference_telemetry(
                    InferenceTelemetrySummary(
                        request_id=request_id,
                        kind="video" if artifact.media_kind == "video" else "image",
                        mode=media_mode,
                        ttft_ms=round(media_elapsed_s * 1000.0, 2),
                        total_elapsed_ms=round(media_elapsed_s * 1000.0, 2),
                        media_steps=used_steps or None,
                        sec_per_step=round(media_elapsed_s / used_steps, 3) if used_steps > 0 else None,
                        peak_allocated_ram_mb=self.memory_manager.allocated_ram_mb,
                    )
                )
                if _is_proxied_request:
                    raw_bytes, file_size = _read_bounded_p2p_media_bytes(
                        artifact.file_path
                    )
                    if file_size <= MAX_INLINE_P2P_MEDIA_BYTES:
                        del raw_bytes
                        md_output = format_generated_media_markdown(
                            artifact,
                            api_base_url=self.api_base_url,
                            embed_inline_data_url=True,
                        )
                    else:
                        label = (
                            f"Generated Image ({artifact.width}x{artifact.height})"
                            if artifact.media_kind == "image"
                            else f"Generated Video ({artifact.width}x{artifact.height}, {artifact.num_frames} frames)"
                        )
                        b64_str = base64.b64encode(raw_bytes).decode("ascii")
                        del raw_bytes
                        md_output = (
                            f"![{label}](data:{artifact.mime_type};base64,{b64_str})"
                        )
                        del b64_str
                    md_chunks = _chunk_str(md_output, MAX_P2P_MEDIA_STREAM_CHUNK_BYTES)
                    del md_output
                    last_chunk_idx = len(md_chunks) - 1
                    for chunk_idx, md_chunk in enumerate(md_chunks):
                        yield (
                            request_id,
                            chunk_idx,
                            0,
                            md_chunk,
                            chunk_idx == last_chunk_idx,
                        )
                    return

                md_output = format_generated_media_markdown(
                    artifact,
                    api_base_url=self.api_base_url,
                    embed_inline_data_url=False,
                )
                yield request_id, 0, 0, md_output, True
                return

            token_queue: asyncio.Queue[DecodedTokenFrame] = asyncio.Queue(maxsize=64)
            self.pending_token_queues[request_id] = token_queue
            self.active_request_steps[request_id] = 0
            if self.model_runner.has_native_llama and next_peer_initial is None:
                native_t0 = time.perf_counter()
                native_ttft_ms: float | None = None
                native_tokens_emitted = 0
                if has_images and on_progress is not None:
                    on_progress(
                        {
                            "stage": "vision_encode",
                            "message": "Encoding visual attachment(s) & prefilling context...",
                            "step": 0,
                            "total_steps": 1,
                            "eta_seconds": None,
                        }
                    )
                try:
                    async with aclosing(
                        self._stream_native_async(
                            prompt=prompt,
                            messages=messages,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            stop_event=stop_event,
                        )
                    ) as native_stream:
                        async for step_idx, token_text, is_eos in native_stream:
                            self.active_request_steps[request_id] = step_idx
                            if token_text or is_eos:
                                if native_ttft_ms is None:
                                    native_ttft_ms = round(
                                        (time.perf_counter() - native_t0) * 1000.0, 2
                                    )
                                if token_text:
                                    native_tokens_emitted += 1
                            yield request_id, step_idx, 0, token_text, is_eos
                            if is_eos:
                                break
                finally:
                    if native_tokens_emitted > 0:
                        total_ms = round((time.perf_counter() - native_t0) * 1000.0, 2)
                        tps = round(
                            native_tokens_emitted / max(0.001, total_ms / 1000.0), 2
                        )
                        self._record_inference_telemetry(
                            InferenceTelemetrySummary(
                                request_id=request_id,
                                kind="vision" if has_images else "text",
                                mode="solo_native",
                                ttft_ms=native_ttft_ms,
                                total_elapsed_ms=total_ms,
                                completion_tokens=native_tokens_emitted,
                                tokens_per_sec=tps,
                                peak_allocated_ram_mb=self.memory_manager.allocated_ram_mb,
                            )
                        )
                    self.pending_token_queues.pop(request_id, None)
                    self.active_request_steps.pop(request_id, None)
                    if self.model_runner is not None:
                        self.model_runner.release_request_cache(request_id)
                return

            pipe_t0 = time.perf_counter()
            pipe_ttft_ms: float | None = None
            pipe_tokens_emitted = 0
            pipe_bytes_sent = 0
            prompt_token_count = 0
            use_sharded_vision_prefill = False
            try:
                use_sharded_vision_prefill = bool(
                    has_images
                    and messages
                    and getattr(self.model_runner, "supports_sharded_vision", False)
                )
                if has_images and not use_sharded_vision_prefill:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            "Multimodal image attachments require single-node native vision execution "
                            "or an active Head-Node vision projector (mmproj) and cannot be flattened "
                            "into text-only sharded token IDs."
                        ),
                    )
                if (
                    has_images
                    and use_sharded_vision_prefill
                    and (
                        next_peer_initial is not None
                        or not (self.shard_layer_start == 0 and self.shard_layer_end >= (self.total_layers - 1))
                    )
                    and getattr(self.model_runner, "requires_unsupported_sharded_vision_layout", False)
                ):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"Model '{self.model_id}' requires spatial M-RoPE / bidirectional vision "
                            "attention, which is temporarily disabled in multi-node sharded mode to "
                            "prevent corrupted outputs and hangs. Run this model in Solo mode on a "
                            "node with sufficient RAM, or switch to a compact Vision model "
                            "(e.g. Qwen3-VL 8B or Gemma 3 4B/12B)."
                        ),
                    )
                if use_sharded_vision_prefill:
                    token_ids: list[int] = []
                elif messages and self.model_runner.is_real_model:
                    token_ids = await asyncio.to_thread(
                        self.model_runner.tokenize_chat, messages
                    )
                else:
                    token_ids = await asyncio.to_thread(self.model_runner.tokenize, prompt)
                prompt_token_count = len(token_ids)
                origin_port: int = self.p2p_listen_port or 49152
                spec_mode = resolve_speculative_mode()
                spec_proposer = NgramDraftProposer(max_n=4, min_n=1)
                spec_tracker = SpeculativeSessionTracker(max_k=4, current_k=4)

                while pipe_tokens_emitted < max_tokens:
                    step_idx = pipe_tokens_emitted
                    if stop_event is not None and stop_event.is_set():
                        break
                    self.active_request_steps[request_id] = step_idx

                    # Try lossless greedy Speculative Decoding over distributed multi-peer links.
                    can_speculate = (
                        step_idx >= 1
                        and next_peer_initial is not None
                        and self.model_runner.is_real_model
                        and temperature <= 0.05
                        and not use_sharded_vision_prefill
                        and spec_mode != "off"
                        and (spec_mode == "on" or self.network_status != NetworkStatus.LAN_ONLY)
                        and (max_tokens - pipe_tokens_emitted) >= 3
                        and self.shard_layer_end < (self.total_layers - 1)
                        and spec_tracker.should_speculate()
                    )
                    if can_speculate:
                        max_draft = min(
                            spec_tracker.current_k,
                            (max_tokens - pipe_tokens_emitted - 1),
                        )
                        draft_tokens = spec_proposer.propose(token_ids, k=max_draft)
                        candidates = (
                            self.find_candidate_peers_for_next_layer(self.shard_layer_end)
                            if len(draft_tokens) >= 2
                            else []
                        )
                        if len(draft_tokens) >= 2 and candidates:
                            verify_input = [token_ids[-1], *draft_tokens]
                            async with self.get_compute_lock():
                                pre_spec_kv_len = self.model_runner.get_request_kv_length(
                                    request_id
                                )
                                spec_bytes, spec_shape = await asyncio.to_thread(
                                    self.model_runner.forward_pass,
                                    verify_input,
                                    request_id=request_id,
                                    step_index=step_idx,
                                )
                            candidates = self.find_candidate_peers_for_next_layer(
                                self.shard_layer_end
                            )
                            if (
                                not candidates
                                or len(spec_bytes) > MAX_UNCOMPRESSED_TENSOR_BYTES
                            ):
                                async with self.get_compute_lock():
                                    await asyncio.to_thread(
                                        self.model_runner.rollback_request_cache,
                                        request_id,
                                        pre_spec_kv_len,
                                    )
                            else:
                                spec_queue: asyncio.Queue[
                                    TensorBundleFrame | InferenceErrorFrame
                                ] = asyncio.Queue(maxsize=8)
                                self.pending_tensor_bundle_queues[request_id] = spec_queue
                                spec_target_peer: PeerNodeInfo | None = None
                                spec_resp_frame: TensorBundleFrame | InferenceErrorFrame | None = None
                                spec_send_failed = False
                                try:
                                    hidden_arr = (
                                        np.frombuffer(spec_bytes, dtype=np.float32)
                                        .reshape(spec_shape)
                                        .copy()
                                    )
                                    failed_spec_cands: list[PeerNodeInfo] = []
                                    last_spec_err: Exception | None = None
                                    spec_timeout = self.resolve_step_timeout(
                                        step_idx, len(candidates), candidates[0].peer_id
                                    )
                                    for c_idx, cand in enumerate(candidates):
                                        adv_ip = _resolve_advertise_ip(
                                            cand.ip_address,
                                            cand.port,
                                            public_ip=self.public_ip,
                                        )
                                        step_timeout = self.resolve_step_timeout(
                                            step_idx, len(candidates), cand.peer_id
                                        )
                                        spec_bundle = serialize_tensor_bundle(
                                            request_id=request_id,
                                            stage_kind="spec_verify_in",
                                            tensors={"hidden_states": hidden_arr},
                                            origin_ip=adv_ip,
                                            origin_port=origin_port,
                                            current_layer=self.shard_layer_end,
                                            total_layers=self.total_layers,
                                            metadata={
                                                "step_index": step_idx,
                                                "max_tokens": max_tokens,
                                                "total_layers": self.total_layers,
                                                "draft_tokens": draft_tokens,
                                            },
                                            origin_peer_id=self.node_id,
                                            use_bfloat16_wire=False,
                                            force_compression=(
                                                compress_activations
                                                and self.network_status != NetworkStatus.LAN_ONLY
                                            ),
                                        )
                                        try:
                                            await self.send_frame_to_peer(
                                                peer=cand,
                                                frame=spec_bundle,
                                                timeout_seconds=15.0,
                                                ack_timeout_seconds=step_timeout,
                                            )
                                            pipe_bytes_sent += len(spec_bundle)
                                            spec_target_peer = cand
                                            spec_timeout = step_timeout
                                            if c_idx > 0:
                                                spec_target_peer = self._promote_failover_peer(
                                                    promoted_peer=cand,
                                                    failed_peers=failed_spec_cands,
                                                )
                                            break
                                        except (
                                            TimeoutError,
                                            asyncio.TimeoutError,
                                            OSError,
                                            RuntimeError,
                                        ) as send_exc:
                                            last_spec_err = send_exc
                                            failed_spec_cands.append(cand)
                                            logger.warning(
                                                "Speculative send to %s (%s) failed at step %d (%s); trying backup...",
                                                cand.peer_id,
                                                cand.role.value,
                                                step_idx,
                                                send_exc,
                                            )

                                    if spec_target_peer is None:
                                        spec_send_failed = True
                                        logger.warning(
                                            "All peers failed speculative send at step %d (%s); "
                                            "rolling back Head KV cache and falling back to standard step.",
                                            step_idx,
                                            last_spec_err,
                                        )
                                    else:
                                        spec_resp_frame = await asyncio.wait_for(
                                            spec_queue.get(),
                                            timeout=spec_timeout,
                                        )
                                        if isinstance(spec_resp_frame, InferenceErrorFrame):
                                            raise RuntimeError(
                                                "Speculative verification failed "
                                                f"(status={spec_resp_frame.status_code}): "
                                                f"{spec_resp_frame.detail}"
                                            )
                                except BaseException:
                                    async with self.get_compute_lock():
                                        await asyncio.to_thread(
                                            self.model_runner.rollback_request_cache,
                                            request_id,
                                            pre_spec_kv_len,
                                        )
                                    raise
                                finally:
                                    self.pending_tensor_bundle_queues.pop(request_id, None)

                                if spec_send_failed:
                                    async with self.get_compute_lock():
                                        await asyncio.to_thread(
                                            self.model_runner.rollback_request_cache,
                                            request_id,
                                            pre_spec_kv_len,
                                        )
                                else:
                                    assert spec_resp_frame is not None
                                    assert spec_target_peer is not None
                                    accepted = spec_resp_frame.metadata.get("accepted") or []
                                    rollback_cnt = int(
                                        spec_resp_frame.metadata.get("rollback_count", 0) or 0
                                    )
                                    verified_kv_len = int(
                                        spec_resp_frame.metadata.get("verified_kv_len", 0) or 0
                                    )
                                    if rollback_cnt > 0:
                                        async with self.get_compute_lock():
                                            await asyncio.to_thread(
                                                self.model_runner.rollback_request_cache,
                                                request_id,
                                                verified_kv_len,
                                            )
                                        # If middle peer exists before Tail, roll back intermediate layers too.
                                        if spec_target_peer.shard_layer_end < (
                                            self.total_layers - 1
                                        ):
                                            rb_middle_candidates = [
                                                spec_target_peer,
                                                *[
                                                    c
                                                    for c in self.find_candidate_peers_for_next_layer(
                                                        self.shard_layer_end
                                                    )
                                                    if c.shard_layer_end
                                                    < (self.total_layers - 1)
                                                    and c.peer_id != spec_target_peer.peer_id
                                                ],
                                            ]
                                            await self._send_spec_verify_rollback_to_candidates(
                                                request_id=request_id,
                                                candidates=rb_middle_candidates,
                                                total_layers=self.total_layers,
                                                metadata={
                                                    "target_kv_len": verified_kv_len,
                                                    "total_layers": self.total_layers,
                                                },
                                                origin_ip=None,
                                                origin_port=origin_port,
                                                origin_peer_id=self.node_id,
                                            )
                                    accepted_drafts = max(0, len(accepted) - 1)
                                    spec_tracker.record_step(
                                        len(draft_tokens), accepted_drafts
                                    )
                                    self.active_request_steps[request_id] = step_idx + len(
                                        accepted
                                    )
                                    hit_eos = False
                                    for tid, txt, t_eos in accepted:
                                        emit_idx = pipe_tokens_emitted
                                        pipe_tokens_emitted += 1
                                        yield request_id, emit_idx, int(tid), str(txt), bool(t_eos)
                                        token_ids.append(int(tid))
                                        if bool(t_eos) or pipe_tokens_emitted >= max_tokens:
                                            hit_eos = True
                                            break
                                    if hit_eos:
                                        break
                                    continue

                    mrope_positions: np.ndarray | None = None
                    non_causal_spans: list[tuple[int, int]] = []
                    async with self.get_compute_lock():
                        if step_idx == 0 and use_sharded_vision_prefill and messages is not None:
                            if on_progress is not None:
                                on_progress(
                                    {
                                        "stage": "vision_encode",
                                        "message": "Encoding visual attachment(s) & prefilling context...",
                                        "step": 0,
                                        "total_steps": 1,
                                        "eta_seconds": None,
                                    }
                                )
                            (
                                hidden_bytes,
                                tensor_shape,
                                mrope_positions,
                                non_causal_spans,
                            ) = await asyncio.to_thread(
                                self.model_runner.forward_multimodal_prefill_with_layout,
                                messages,
                                request_id=request_id,
                                approved_media_dir=get_media_output_dir(),
                            )
                            prompt_token_count = int(tensor_shape[0])
                        else:
                            step_input_ids: list[int] = (
                                token_ids
                                if (step_idx == 0 or not self.model_runner.is_real_model)
                                else [token_ids[-1]]
                            )
                            hidden_bytes, tensor_shape = await asyncio.to_thread(
                                self.model_runner.forward_pass,
                                step_input_ids,
                                request_id=request_id,
                                step_index=step_idx,
                            )

                    next_peer: PeerNodeInfo | None = self.find_next_hop_peer(
                        self.shard_layer_end
                    )

                    if (
                        next_peer is not None
                        and self.shard_layer_end < (self.total_layers - 1)
                    ):
                        if len(hidden_bytes) > MAX_UNCOMPRESSED_TENSOR_BYTES:
                            raise ValueError(
                                f"Prompt and attachment context ({tensor_shape[0]} tokens) exceeds "
                                f"maximum P2P activation payload ({MAX_UNCOMPRESSED_TENSOR_BYTES // (1024 * 1024)} MB). "
                                "Shorten the prompt or reduce attached images."
                            )
                        candidates = self.find_candidate_peers_for_next_layer(
                            self.shard_layer_end
                        )
                        decoded_frame: DecodedTokenFrame | None = None
                        last_step_err: Exception | None = None
                        failed_candidates: list[PeerNodeInfo] = []
                        use_bf16 = self._should_use_bf16_wire(hidden_bytes)
                        use_int8 = self._should_use_int8_wire(hidden_bytes, step_index=step_idx)
                        effective_force_compression = compress_activations and not (
                            self.network_status == NetworkStatus.LAN_ONLY
                            and not congestion_monitor.is_congested
                            and os.getenv("SHARDAI_FORCE_LAN_COMPRESSION", "false").lower() != "true"
                        )

                        for idx, candidate in enumerate(candidates):
                            if stop_event is not None and stop_event.is_set():
                                return
                            step_timeout = self.resolve_step_timeout(
                                step_idx, len(candidates), candidate.peer_id
                            )
                            advertise_ip: str = _resolve_advertise_ip(
                                candidate.ip_address,
                                candidate.port,
                                public_ip=self.public_ip,
                            )
                            if step_idx == 0 and (
                                mrope_positions is not None or bool(non_causal_spans)
                            ):
                                hop_tensors: dict[str, np.ndarray] = {
                                    "hidden_states": np.frombuffer(
                                        hidden_bytes, dtype=np.float32
                                    )
                                    .reshape(tensor_shape)
                                    .copy()
                                }
                                if mrope_positions is not None:
                                    hop_tensors["mrope_positions"] = np.asarray(
                                        mrope_positions, dtype=np.int64
                                    )
                                binary_frame = serialize_tensor_bundle(
                                    request_id=request_id,
                                    stage_kind="vlm_prefill_hop",
                                    tensors=hop_tensors,
                                    origin_ip=advertise_ip,
                                    origin_port=origin_port,
                                    current_layer=self.shard_layer_end,
                                    total_layers=self.total_layers,
                                    metadata={
                                        "step_index": step_idx,
                                        "max_tokens": max_tokens,
                                        "temperature": temperature,
                                        "total_layers": self.total_layers,
                                        "non_causal_spans": [
                                            [int(a), int(b)] for a, b in non_causal_spans
                                        ],
                                    },
                                    origin_peer_id=self.node_id,
                                    use_bfloat16_wire=use_bf16,
                                    force_compression=effective_force_compression,
                                )
                            else:
                                binary_frame = serialize_activation_tensor(
                                    tensor_data=hidden_bytes,
                                    shape=tensor_shape,
                                    request_id=request_id,
                                    origin_ip=advertise_ip,
                                    origin_port=origin_port,
                                    current_layer=self.shard_layer_end,
                                    total_layers=self.total_layers,
                                    step_index=step_idx,
                                    max_tokens=max_tokens,
                                    network_congested=congestion_monitor.is_congested,
                                    force_compression=effective_force_compression,
                                    temperature=temperature,
                                    use_bfloat16_wire=use_bf16,
                                    use_int8_wire=use_int8,
                                    origin_peer_id=self.node_id,
                                )
                            self._drain_token_queue_for_step(
                                token_queue,
                                request_id=request_id,
                                expected_step=step_idx,
                                discard_all=(idx > 0),
                            )
                            if step_idx == 0 and idx == 0 and on_progress is not None and tensor_shape[0] > 1:
                                on_progress(
                                    {
                                        "stage": "p2p_prefill",
                                        "message": f"Streaming prefill ({tensor_shape[0]} tokens) across swarm peers...",
                                        "step": 0,
                                        "total_steps": 1,
                                        "eta_seconds": None,
                                    }
                                )
                            step_t0 = time.perf_counter()
                            try:
                                await self.send_frame_to_peer(
                                    peer=candidate,
                                    frame=binary_frame,
                                    timeout_seconds=15.0,
                                    ack_timeout_seconds=step_timeout,
                                )
                                pipe_bytes_sent += len(binary_frame)
                                decoded_frame = await self._wait_for_step_token(
                                    token_queue,
                                    request_id=request_id,
                                    expected_step=step_idx,
                                    timeout_seconds=step_timeout,
                                    stop_event=stop_event,
                                )
                                elapsed_step_ms = (time.perf_counter() - step_t0) * 1000.0
                                self.record_peer_step_latency(
                                    candidate.peer_id, elapsed_step_ms
                                )
                                if idx > 0:
                                    promoted = self._promote_failover_peer(
                                        promoted_peer=candidate,
                                        failed_peers=failed_candidates,
                                    )
                                    logger.info(
                                        "Pipeline failover succeeded via %s peer %s (%s:%d); "
                                        "promoted to primary and evicted %d failed peer(s)",
                                        candidate.role.value,
                                        promoted.peer_id,
                                        promoted.ip_address,
                                        promoted.port,
                                        len(failed_candidates),
                                    )
                                break
                            except _PipelineStopRequested:
                                return
                            except (
                                TimeoutError,
                                asyncio.TimeoutError,
                                OSError,
                                RuntimeError,
                            ) as step_exc:
                                last_step_err = step_exc
                                failed_candidates.append(candidate)
                                logger.warning(
                                    "Peer %s (%s) dropped/timed out at step %d (%s); attempting backup failover...",
                                    candidate.peer_id,
                                    candidate.role.value,
                                    step_idx,
                                    step_exc,
                                )

                        if decoded_frame is None:
                            raise RuntimeError(
                                f"All primary and backup peers failed at step {step_idx}: {last_step_err}"
                            )
                        self.active_request_steps[request_id] = step_idx + 1
                        token_id = decoded_frame.token_id
                        token_text = decoded_frame.token_text
                        is_eos = decoded_frame.is_eos
                    else:
                        async with self.get_compute_lock():
                            token_id, token_text, is_eos = await asyncio.to_thread(
                                self.model_runner.decode_final_layer_to_token,
                                hidden_bytes,
                                step_index=step_idx,
                                max_tokens=max_tokens,
                                request_id=request_id,
                                temperature=temperature,
                            )
                        if not self.model_runner.is_real_model:
                            await asyncio.sleep(0.015)

                    if pipe_ttft_ms is None:
                        pipe_ttft_ms = round((time.perf_counter() - pipe_t0) * 1000.0, 2)
                    pipe_tokens_emitted += 1
                    yield request_id, step_idx, token_id, token_text, is_eos

                    token_ids.append(token_id)
                    if is_eos:
                        break
            finally:
                if pipe_tokens_emitted > 0:
                    total_ms = round((time.perf_counter() - pipe_t0) * 1000.0, 2)
                    tps = round(pipe_tokens_emitted / max(0.001, total_ms / 1000.0), 2)
                    proj = (
                        getattr(self.model_runner, "_sharded_vision_projector", None)
                        if (use_sharded_vision_prefill and self.model_runner is not None)
                        else None
                    )
                    pipe_mode: Literal["solo_native", "layer_sharded", "simulated"] = (
                        "layer_sharded"
                        if next_peer_initial is not None
                        else (
                            "solo_native"
                            if (self.model_runner is not None and self.model_runner.is_real_model)
                            else "simulated"
                        )
                    )
                    self._record_inference_telemetry(
                        InferenceTelemetrySummary(
                            request_id=request_id,
                            kind="vision" if (has_images or use_sharded_vision_prefill) else "text",
                            mode=pipe_mode,
                            ttft_ms=pipe_ttft_ms,
                            total_elapsed_ms=total_ms,
                            vision_encode_ms=getattr(proj, "last_encode_ms", None) if proj is not None else None,
                            vision_tokens=getattr(proj, "last_vision_tokens", None) if proj is not None else None,
                            prompt_tokens=prompt_token_count,
                            completion_tokens=pipe_tokens_emitted,
                            tokens_per_sec=tps,
                            p2p_bytes_sent=pipe_bytes_sent,
                            peak_allocated_ram_mb=self.memory_manager.allocated_ram_mb,
                        )
                    )
                self.pending_token_queues.pop(request_id, None)
                self.active_request_steps.pop(request_id, None)
                if self.model_runner is not None:
                    self.model_runner.release_request_cache(request_id)

    async def start_p2p_listener(
        self,
        port: int,
        network_mode: NetworkMode = NetworkMode.INTERNET,
    ) -> int:
        """Start the async TCP P2P listener (`receive_activations`) and return the bound port."""
        await self.stop_p2p_listener()
        default_bind = (
            "0.0.0.0"
            if network_mode in (NetworkMode.LAN, NetworkMode.INTERNET)
            else "127.0.0.1"
        )
        env_bind = os.getenv("SHARDAI_P2P_BIND_HOST", "").strip()
        bind_host: str = env_bind or default_bind

        candidates = [port] + [
            port + offset for offset in range(1, 32) if port + offset <= 65535
        ] + [0]
        last_exc: OSError | None = None
        for candidate_port in candidates:
            try:
                self.p2p_server = await receive_activations(
                    host=bind_host,
                    port=candidate_port,
                    on_activation_frame=self.handle_incoming_activation,
                    on_token_frame=self.handle_incoming_decoded_token,
                    on_inference_request=self.handle_incoming_inference_request,
                    on_inference_error=self.handle_incoming_inference_error,
                    on_inference_heartbeat=self.handle_incoming_inference_heartbeat,
                    on_tensor_bundle=self.handle_incoming_tensor_bundle,
                    authorize_peer_ip=self._is_authorized_tcp_peer_ip,
                )
                self.p2p_bind_host = bind_host
                actual_port = (
                    int(self.p2p_server.sockets[0].getsockname()[1])
                    if self.p2p_server is not None and self.p2p_server.sockets
                    else candidate_port
                )
                self.p2p_listen_port = actual_port
                if actual_port != port:
                    logger.info(
                        "Requested P2P port %d unavailable; bound P2P listener on %s:%d",
                        port,
                        bind_host,
                        actual_port,
                    )
                return actual_port
            except OSError as exc:
                last_exc = exc
                logger.debug(
                    "Could not bind P2P listener on %s:%d (%s); trying next port...",
                    bind_host,
                    candidate_port,
                    exc,
                )

        assert last_exc is not None
        raise last_exc

    async def stop_p2p_listener(self) -> None:
        """Close the async TCP P2P listener cleanly."""
        if self.p2p_server is not None:
            try:
                self.p2p_server.close()
                await asyncio.wait_for(self.p2p_server.wait_closed(), timeout=2.0)
            except Exception as exc:
                logger.debug("Error while closing P2P server: %s", exc)
            finally:
                self.p2p_server = None
                self.p2p_bind_host = None
                self.p2p_listen_port = None
        else:
            self.p2p_bind_host = None
            self.p2p_listen_port = None

    async def start_lan_seed_server(
        self,
        *,
        bind_host: str = "0.0.0.0",
        room_id: str = "public",
        room_key_hash: str | None = None,
        is_private: bool = False,
    ) -> int | None:
        """Start dedicated LAN HTTP Range seed server for authenticated room peers."""
        if not _is_lan_seed_enabled():
            return None
        await self.stop_lan_seed_server()
        req_port = _safe_beacon_int(
            os.getenv("SHARDAI_LAN_SEED_PORT", "0"),
            default=0,
            minimum=0,
            maximum=65535,
        )
        effective_room_key_hash = (
            room_key_hash.strip()
            if isinstance(room_key_hash, str) and room_key_hash.strip()
            else None
        )
        srv = LanSeedHttpServer(
            models_dir=self.model_downloader.models_dir,
            peer_id_fn=lambda: self.node_id or f"peer-{self.p2p_listen_port or 49152}",
            room_id_fn=lambda: room_id or self.room_id or "public",
            room_hash_fn=lambda: _resolve_lan_seed_room_hash_for_room(
                room_id or self.room_id or "public",
                room_key_hash=(
                    effective_room_key_hash
                    if effective_room_key_hash is not None
                    else self.room_key_hash
                ),
                is_private=bool(
                    is_private
                    or self.is_private
                    or effective_room_key_hash is not None
                    or self.room_key_hash is not None
                ),
            ),
        )
        port = await srv.start(bind_host=bind_host, port=req_port)
        self._lan_seed_server = srv
        self.lan_seed_port = port
        return port

    async def stop_lan_seed_server(self) -> None:
        """Close the dedicated LAN HTTP Range seed server cleanly."""
        srv = self._lan_seed_server
        self._lan_seed_server = None
        self.lan_seed_port = None
        if srv is not None:
            await srv.stop()

    def recompute_local_coverage(self) -> float:
        """Compute current model layer coverage percentage from this node + known peers."""
        if self.state != NodeState.RUNNING or self.total_layers <= 0:
            self.coverage_percent = 0.0
            self.is_swarm_ready = False
            return 0.0

        covered: set[int] = set(
            range(
                max(0, self.shard_layer_start),
                min(self.total_layers, self.shard_layer_end + 1),
            )
        )
        for peer in self.peers:
            p_start = max(0, peer.shard_layer_start)
            p_end = min(self.total_layers - 1, peer.shard_layer_end)
            covered.update(range(p_start, p_end + 1))

        pct = round((len(covered) / float(self.total_layers)) * 100.0, 1)
        self.coverage_percent = min(100.0, max(0.0, pct))
        self.is_swarm_ready = self.coverage_percent >= 100.0
        return self.coverage_percent

    def _build_heartbeat_request(self) -> StartNodeRequest | None:
        """Build a sanitized StartNodeRequest snapshot for periodic tracker heartbeats."""
        if self._active_start_request is not None:
            return self._active_start_request.model_copy(
                update={
                    "node_id": self.node_id or self._active_start_request.node_id,
                    "model_id": self.model_id or self._active_start_request.model_id,
                    "room_id": self.room_id or self._active_start_request.room_id,
                    "room_key": None,
                    "p2p_listen_port": (
                        self.p2p_listen_port
                        or self._active_start_request.p2p_listen_port
                    ),
                    "shard_layer_start": self.shard_layer_start,
                    "shard_layer_end": self.shard_layer_end,
                    "total_layers": self.total_layers,
                }
            )
        if (
            self.node_id is None
            or self.model_id is None
            or self.room_id is None
            or self.p2p_listen_port is None
        ):
            return None
        ram_gb = min(256, max(2, (self.memory_manager.allocated_ram_mb + 1023) // 1024))
        return StartNodeRequest(
            node_id=self.node_id,
            model_id=self.model_id,
            source_type=self.source_type or ModelSourceType.CATALOG,
            network_mode=self.network_mode or NetworkMode.INTERNET,
            room_id=self.room_id,
            room_key=None,
            is_unlisted=self.is_unlisted,
            ram_gb=ram_gb,
            shared_ram_gb=ram_gb,
            max_ram_mb=ram_gb * 1024,
            max_vram_mb=self.memory_manager.allocated_vram_mb,
            p2p_listen_port=self.p2p_listen_port,
            shard_layer_start=self.shard_layer_start,
            shard_layer_end=self.shard_layer_end,
            total_layers=self.total_layers,
        )

    async def _send_tracker_heartbeat(
        self, force: bool = False
    ) -> tuple[bool, list[PeerNodeInfo] | None]:
        """Execute heartbeat re-announce and return `(sent, authoritative_peers)`."""
        if (
            self.state != NodeState.RUNNING
            or self.network_status != NetworkStatus.ONLINE
            or not _is_tracker_enabled()
            or self.room_id is None
        ):
            return False, None

        now = time.monotonic()
        if not force and (now - self._last_heartbeat_at) < _heartbeat_interval_seconds():
            return False, None

        heartbeat_req = self._build_heartbeat_request()
        if heartbeat_req is None:
            return False, None

        max_layers = self._active_max_layers_can_hold or max(1, self.n_layers)
        quic_kwargs: dict[str, str] = {}
        if self.quic_transport.is_running:
            ep_id = self.quic_transport.endpoint_id
            ticket = self.quic_transport.get_ticket()
            if ep_id:
                quic_kwargs["p2p_endpoint_id"] = ep_id
            if ticket:
                quic_kwargs["p2p_ticket"] = ticket
        try:
            assignment = await self.tracker_client.register_node_with_assignment(
                heartbeat_req,
                total_model_layers=self.total_layers,
                max_layers_can_hold=max_layers,
                model_fingerprint=self.model_fingerprint,
                room_key_hash=self.room_key_hash,
                modality=self.modality,
                **quic_kwargs,
            )
            if self.state != NodeState.RUNNING:
                return False, None
            self._last_heartbeat_at = time.monotonic()
            self.last_tracker_reachable = True
            await self._apply_tracker_assignment_network_info(
                assignment, heartbeat_req.node_id
            )
            hb_peers: list[PeerNodeInfo] | None = (
                self._apply_peer_failover_overrides(
                    [p for p in assignment.peers if p.peer_id != self.node_id]
                )
                if assignment.peers is not None and assignment.peers_authoritative
                else None
            )
            return True, hb_peers
        except Exception as exc:
            self.last_tracker_reachable = False
            logger.warning("Background tracker heartbeat re-announce failed: %s", exc)
            return False, None

    async def maybe_send_tracker_heartbeat(self, force: bool = False) -> bool:
        """Periodically re-announce this node via `POST /announce` before the 60s TTL expires."""
        sent, hb_peers = await self._send_tracker_heartbeat(force=force)
        if sent and hb_peers is not None and self.state == NodeState.RUNNING:
            self.peers = self._merge_cloud_and_lan_peers(
                hb_peers, self._last_lan_peers
            )
            self.recompute_local_coverage()
        return sent

    async def refresh_room_coverage(self) -> None:
        """Refresh heartbeat registration, `coverage_percent`, and `is_swarm_ready`."""
        if self.state != NodeState.RUNNING:
            return

        wants_cloud_tracker: bool = (
            _is_tracker_enabled()
            and self.room_id is not None
            and (
                self.network_mode == NetworkMode.INTERNET
                or (
                    self.network_mode is None
                    and self.network_status == NetworkStatus.ONLINE
                )
            )
        )
        is_online_effective: bool = False
        cloud_coverage: float | None = None
        cloud_room_total_ram_gb: float | None = None
        cloud_peers: list[PeerNodeInfo] | None = None
        if wants_cloud_tracker:
            if self.network_status == NetworkStatus.ONLINE:
                sent, hb_peers = await self._send_tracker_heartbeat()
                if self.state != NodeState.RUNNING:
                    return
                if sent and hb_peers is not None:
                    cloud_peers = hb_peers
                    self.peers = self._merge_cloud_and_lan_peers(
                        hb_peers, self._last_lan_peers
                    )
                    self.recompute_local_coverage()
            try:
                rooms = await self.tracker_client.fetch_available_rooms()
                if self.state != NodeState.RUNNING:
                    return
                for room in rooms:
                    if room.room_id == self.room_id and (
                        self.model_id is None
                        or _normalize_model_key(room.model)
                        == _normalize_model_key(self.model_id)
                    ):
                        cloud_coverage = room.coverage_percent
                        cloud_room_total_ram_gb = room.total_shared_ram_gb
                        break
                if self.network_status != NetworkStatus.ONLINE:
                    prev_status = self.network_status
                    self.network_status = NetworkStatus.ONLINE
                    logger.info(
                        "Tracker connectivity restored; transitioning %s -> %s.",
                        prev_status,
                        NetworkStatus.ONLINE,
                    )
                    await self.maybe_send_tracker_heartbeat(force=True)
                    if self.state != NodeState.RUNNING:
                        return
                    if (
                        lan_mdns_service._active_beacon is not None
                        and not lan_mdns_service._active_beacon.announced_to_cloud
                    ):
                        active_beacon = lan_mdns_service._active_beacon
                        refreshed_auth_token = active_beacon.room_auth_token
                        refreshed_auth_tokens_by_ip = active_beacon.room_auth_tokens_by_ip
                        if self.is_private and self.room_key_hash:
                            (
                                refreshed_auth_token,
                                refreshed_auth_tokens_by_ip,
                            ) = _build_private_lan_auth(
                                room_key_hash=self.room_key_hash,
                                room_id=active_beacon.room_id,
                                node_id=active_beacon.node_id,
                                model=active_beacon.model,
                                p2p_port=active_beacon.p2p_port,
                                shard_layer_start=active_beacon.shard_layer_start,
                                shard_layer_end=active_beacon.shard_layer_end,
                                seed_port=active_beacon.seed_port,
                            )
                        updated_beacon = dataclasses.replace(
                            active_beacon,
                            announced_to_cloud=True,
                            room_auth_token=refreshed_auth_token,
                            room_auth_tokens_by_ip=refreshed_auth_tokens_by_ip,
                        )
                        await lan_mdns_service.start_advertising(updated_beacon)
                        if zeroconf_discovery.is_advertising:
                            await zeroconf_discovery.start_advertising(updated_beacon)
                        if self.state != NodeState.RUNNING:
                            return
                # Also refresh peer routing table for this room/model without invalidating active peers on transient errors
                if self.model_id is not None:
                    try:
                        refreshed_peers = await self.tracker_client.fetch_peers(
                            model_id=self.model_id,
                            room_id=self.room_id,
                            room_key_hash=self.room_key_hash,
                            node_id=self.node_id,
                        )
                        if self.state != NodeState.RUNNING:
                            return
                        if refreshed_peers is not None:
                            cloud_peers = self._apply_peer_failover_overrides(
                                [p for p in refreshed_peers if p.peer_id != self.node_id]
                            )
                    except Exception as peer_exc:
                        if self.state != NodeState.RUNNING:
                            return
                        logger.warning(
                            "Background peer refresh failed transiently (%s); preserving existing peers.",
                            peer_exc,
                        )
                self.last_tracker_reachable = True
                is_online_effective = True
            except Exception as exc:
                if self.state != NodeState.RUNNING:
                    return
                self.last_tracker_reachable = False
                is_online_effective = False
                logger.warning(
                    "Background coverage poll failed reaching Cloud Tracker (%s); falling back to LAN/Solo.",
                    exc,
                )

        if self.state != NodeState.RUNNING:
            return

        # LAN peers (UDP beacon + zeroconf). Offline/degraded nodes rebuild the routing table from
        # the LAN on every tick so stale remote peers and departed Wi-Fi peers are dropped cleanly.
        lan_peers: list[PeerNodeInfo] | None = None
        try:
            lan_beacons = await _scan_all_lan_beacons(udp_timeout_seconds=0.15)
            if self.state != NodeState.RUNNING:
                return
            lan_peers = self._apply_peer_failover_overrides(
                _lan_peers_for_room(
                    lan_beacons,
                    room_id=self.room_id or "public",
                    self_node_id=self.node_id,
                    total_layers=self.total_layers,
                    model_id=self.model_id,
                    is_private=self.is_private,
                    room_key_hash=self.room_key_hash,
                )
            )
            self._last_lan_peers = list(lan_peers)
        except Exception as exc:
            logger.debug("Background LAN scan error: %s", exc)

        if self.state != NodeState.RUNNING:
            return

        if is_online_effective:
            effective_lan_peers_for_merge = (
                lan_peers if lan_peers is not None else self._last_lan_peers
            )
            if cloud_peers is not None:
                self.peers = self._merge_cloud_and_lan_peers(
                    cloud_peers, effective_lan_peers_for_merge
                )
            elif lan_peers:
                self.peers = self._merge_cloud_and_lan_peers(
                    self.peers, lan_peers
                )
        else:
            effective_lan_peers = lan_peers if lan_peers is not None else []
            self.peers = list(effective_lan_peers)
            new_status = (
                NetworkStatus.LAN_ONLY
                if effective_lan_peers
                else NetworkStatus.OFFLINE_SOLO
            )
            if new_status != self.network_status:
                logger.info(
                    "Network status changed: %s -> %s (%d LAN peers)",
                    self.network_status,
                    new_status,
                    len(effective_lan_peers),
                )
                self.network_status = new_status

        if self.state != NodeState.RUNNING:
            return
        local_pct = self.recompute_local_coverage()
        self_ram_gb = (
            float(self._active_start_request.shared_ram_gb)
            if self._active_start_request is not None
            else 0.0
        )
        if cloud_room_total_ram_gb is not None and cloud_room_total_ram_gb > 0.0:
            self.room_total_shared_ram_gb = round(
                max(self_ram_gb, float(cloud_room_total_ram_gb)), 2
            )
        else:
            peer_ram_gb = sum(
                coerce_non_negative_float(p.available_ram_gb) for p in self.peers
            )
            self.room_total_shared_ram_gb = round(self_ram_gb + peer_ram_gb, 2)
        if cloud_coverage is not None:
            self.coverage_percent = round(min(100.0, max(0.0, cloud_coverage)), 1)
            self.is_swarm_ready = self.coverage_percent >= 100.0
        else:
            self.coverage_percent = local_pct
            self.is_swarm_ready = local_pct >= 100.0

    async def _poll_room_coverage_loop(self, interval_seconds: float = 5.0) -> None:
        """Background loop polling Cloud room coverage every 5 seconds."""
        try:
            while self.state == NodeState.RUNNING:
                await asyncio.sleep(interval_seconds)
                if self.state != NodeState.RUNNING:
                    break
                await self.refresh_room_coverage()
        except asyncio.CancelledError:
            pass

    def start_coverage_monitor(self, interval_seconds: float = 5.0) -> None:
        """Launch the 5-second background room coverage polling task."""
        if self._coverage_poll_task is not None and not self._coverage_poll_task.done():
            self._coverage_poll_task.cancel()
        self._coverage_poll_task = asyncio.create_task(
            self._poll_room_coverage_loop(interval_seconds=interval_seconds)
        )

    async def stop_coverage_monitor(self) -> None:
        """Cancel the background room coverage polling task cleanly."""
        if self._coverage_poll_task is not None:
            self._coverage_poll_task.cancel()
            try:
                await self._coverage_poll_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            self._coverage_poll_task = None

    def to_status_response(
        self,
        message: str = "",
        *,
        include_session_token: bool = True,
    ) -> NodeStatusResponse:
        """Build a typed status snapshot for the Tauri UI."""
        is_running: bool = self.state == NodeState.RUNNING
        hide_private_room: bool = not include_session_token and (
            self.is_private or self.is_unlisted
        )
        return NodeStatusResponse(
            state=self.state,
            node_id=self.node_id,
            model_id=self.model_id,
            model_path=self.model_path if include_session_token else None,
            mmproj_path=self.mmproj_path if include_session_token else None,
            network_mode=self.network_mode,
            room_id=None if hide_private_room else self.room_id,
            is_private=self.is_private,
            is_unlisted=self.is_unlisted,
            role=self.role,
            backend=self.backend,
            n_layers=self.n_layers,
            total_layers=self.total_layers,
            shard_layer_start=self.shard_layer_start if is_running else None,
            shard_layer_end=self.shard_layer_end if is_running else None,
            allocated_ram_mb=self.memory_manager.allocated_ram_mb,
            allocated_vram_mb=self.memory_manager.allocated_vram_mb,
            p2p_listen_port=self.p2p_listen_port,
            connected_peers_count=len(self.peers),
            peers=self.peers if include_session_token else [],
            session_token=(
                self.session_token if (is_running and include_session_token) else None
            ),
            api_base_url=self.api_base_url if is_running else None,
            coverage_percent=self.coverage_percent if is_running else 0.0,
            is_swarm_ready=self.is_swarm_ready if is_running else False,
            network_status=self.network_status if is_running else None,
            is_solo_mode=is_running and self.network_status == NetworkStatus.OFFLINE_SOLO,
            use_mmap=self.use_mmap if is_running else False,
            ssd_offload_active=self.ssd_offload_active if is_running else False,
            source_type=self.source_type if is_running else None,
            model_fingerprint=self.model_fingerprint if is_running else None,
            public_ip=self.public_ip if (is_running and include_session_token) else None,
            upnp_mapped=(self.upnp_mapped_port is not None) if is_running else False,
            relay_connected=self.relay_client.is_connected if is_running else False,
            p2p_quic_enabled=self.quic_transport.is_running if is_running else False,
            p2p_endpoint_id=(
                self.quic_transport.endpoint_id
                if (is_running and include_session_token)
                else None
            ),
            p2p_direct_peers_count=(
                self.quic_transport.get_direct_peers_count() if is_running else 0
            ),
            room_total_shared_ram_gb=(
                self.room_total_shared_ram_gb
                if (is_running and self.room_total_shared_ram_gb > 0.0)
                else (
                    float(self._active_start_request.shared_ram_gb)
                    if (is_running and self._active_start_request is not None)
                    else 0.0
                )
            ),
            p2p_rtt_ms=self.last_p2p_rtt_ms if is_running else None,
            p2p_throughput_mbps=self.p2p_throughput_mbps if is_running else None,
            active_p2p_transport=self._resolve_active_p2p_transport(),
            media_stage_label=(
                getattr(self.model_runner, "media_stage_label", None)
                if (is_running and self.model_runner is not None)
                else None
            ),
            media_stages=(
                list(getattr(self.model_runner, "media_stages", []) or [])
                if (is_running and self.model_runner is not None)
                else []
            ),
            compute_tier=(
                self._resolve_cached_compute_tier()
                if is_running
                else None
            ),
            last_inference_telemetry=(
                self.last_inference_telemetry
                if (is_running and include_session_token)
                else None
            ),
            message=message,
        )


runtime = LocalNodeRuntime()


async def verify_openai_bearer_token(
    authorization: str | None = Header(default=None),
) -> str:
    """FastAPI Dependency enforcing active node status and Bearer session token auth."""
    if runtime.state != NodeState.RUNNING or runtime.session_token is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ShardAi node is not active. Start sharing RAM to unlock the Local OpenAI Gateway.",
        )

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header. Expected 'Bearer <session_token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    provided_token: str = authorization[len("Bearer ") :].strip()
    if not provided_token or not secrets.compare_digest(
        provided_token, runtime.session_token
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid session token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return provided_token


def _get_configured_local_ipc_token() -> str | None:
    """Return the configured local IPC token from `SHARDAI_LOCAL_IPC_TOKEN` or `SHARDAI_LOCAL_TOKEN`."""
    return resolve_local_ipc_token()


def _is_local_ipc_authorized(provided_header: str | None) -> bool:
    """Return True when local IPC auth is disabled or the provided header matches the configured token."""
    expected_token = _get_configured_local_ipc_token()
    if expected_token is None:
        return True
    provided_token = (provided_header or "").strip()
    return bool(provided_token) and secrets.compare_digest(provided_token, expected_token)


async def verify_local_ipc_token(
    x_shardai_local_token: str | None = Header(
        default=None, alias="X-ShardAi-Local-Token"
    ),
) -> None:
    """Enforce `X-ShardAi-Local-Token` on sensitive control routes when configured."""
    if not _is_local_ipc_authorized(x_shardai_local_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Missing or invalid X-ShardAi-Local-Token header.",
        )


async def _release_model_runner_async() -> None:
    """Detach and release the active model runner off the asyncio event loop."""
    runner_to_release = runtime.model_runner
    runtime.model_runner = None
    if runner_to_release is not None:
        await asyncio.to_thread(runner_to_release.release)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Ensure model shards, session tokens, and P2P listeners are released on shutdown."""
    logger.info("ShardAi P2P AI Gateway starting up on loopback interface...")
    yield
    logger.info("ShardAi P2P AI Gateway shutting down; releasing RAM/VRAM and session token...")
    async with runtime.get_lifecycle_lock():
        runtime.session_token = None
        runtime.is_swarm_ready = False
        runtime.coverage_percent = 0.0
        runtime._active_start_request = None
        runtime._active_max_layers_can_hold = 0
        runtime._last_heartbeat_at = 0.0
        await runtime.stop_coverage_monitor()
        await runtime.quic_transport.stop()
        await runtime.relay_client.stop()
        try:
            await asyncio.wait_for(runtime.upnp_mapper.cleanup(), timeout=2.0)
        except Exception:
            pass
        await lan_mdns_service.stop_advertising()
        await zeroconf_discovery.close()
        await runtime.stop_p2p_listener()
        await runtime.cleanup_proxy_state()
        await _release_model_runner_async()
        runtime.memory_manager.release_all()
        runtime._peer_routes.clear()
        runtime._peer_step_ema_ms.clear()
        runtime._queued_pipeline_requests = 0
        runtime.public_ip = None
        runtime.upnp_mapped_port = None
        runtime.last_p2p_rtt_ms = None
        runtime.p2p_throughput_mbps = None
        runtime.room_total_shared_ram_gb = 0.0
        runtime.state = NodeState.STOPPED


app = FastAPI(
    title="ShardAi Local P2P AI Gateway",
    description="Local OpenAI-compatible AI Gateway backed by distributed P2P LLM sharding.",
    version="0.3.0",
    lifespan=lifespan,
)

# Restrict CORS exclusively to local Tauri Webview and local Vite dev server
ALLOWED_ORIGINS: list[str] = [
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "http://localhost:1420",
    "http://127.0.0.1:1420",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-ShardAi-Local-Token"],
)


# ==============================================================================
# Control Plane Endpoints (Tauri UI <-> Python Core)
# ==============================================================================


@app.get("/health", response_model=dict[str, str])
async def health_check() -> dict[str, str]:
    """Lightweight liveness probe for Tauri sidecar supervision."""
    return {"status": "ok", "service": "shardai-core-engine"}


@app.get("/status", response_model=NodeStatusResponse)
async def get_node_status(
    x_shardai_local_token: str | None = Header(
        default=None, alias="X-ShardAi-Local-Token"
    ),
) -> NodeStatusResponse:
    """Return current node state, RAM/VRAM usage, active session token (when IPC-authorized), and peers."""
    return runtime.to_status_response(
        message="Node status retrieved successfully.",
        include_session_token=_is_local_ipc_authorized(x_shardai_local_token),
    )


@app.get("/system/memory", response_model=SystemMemoryResponse)
async def get_host_system_memory() -> SystemMemoryResponse:
    """Return host OS total/free RAM and safe max shareable RAM (free RAM - 1 GB)."""
    total_gb, avail_gb, max_shareable_gb = await asyncio.to_thread(get_system_memory_info)
    return SystemMemoryResponse(
        total_ram_gb=total_gb,
        available_ram_gb=avail_gb,
        max_shareable_ram_gb=max_shareable_gb,
    )


def _is_tracker_enabled() -> bool:
    """Return True when outbound Cloudflare Signaling Tracker calls are enabled."""
    return os.getenv("SHARDAI_ENABLE_TRACKER", "true").lower() == "true" and not is_offline_mode()


@app.get("/network-status", response_model=NetworkStatusResponse)
async def get_network_status() -> NetworkStatusResponse:
    """Probe connectivity for the UI indicator: Online (Cloud) / LAN Only / Offline (Solo).

    While the node is running the authoritative `runtime.network_status` decided at start-up
    (and refreshed by the 5s monitor) is returned; when stopped, a fresh probe is performed.
    """
    lan_beacons = await _scan_all_lan_beacons(udp_timeout_seconds=0.15)
    lan_count = len(
        [b for b in lan_beacons if str(b.get("node_id") or "") != (runtime.node_id or "")]
    )

    if runtime.state == NodeState.RUNNING and runtime.network_status is not None:
        tracker_ok = runtime.network_status == NetworkStatus.ONLINE
        effective = runtime.network_status
    else:
        tracker_ok = _is_tracker_enabled() and await runtime.tracker_client.ping(
            timeout_seconds=3.0
        )
        runtime.last_tracker_reachable = tracker_ok
        if tracker_ok:
            effective = NetworkStatus.ONLINE
        elif lan_count > 0:
            effective = NetworkStatus.LAN_ONLY
        else:
            effective = NetworkStatus.OFFLINE_SOLO

    return NetworkStatusResponse(
        network_status=effective,
        tracker_reachable=tracker_ok,
        tracker_url=runtime.tracker_client.base_url,
        lan_peers_count=lan_count,
        zeroconf_available=ZEROCONF_AVAILABLE and is_zeroconf_enabled(),
    )


def _resolve_node_modality(
    model_id: str,
    mmproj_path: str | None = None,
    mmproj_filename: str | None = None,
) -> CatalogModelModality:
    """Resolve effective node modality ('vision' when mmproj is active or catalog matches, else 'text')."""
    if (isinstance(mmproj_path, str) and mmproj_path.strip()) or (
        isinstance(mmproj_filename, str) and mmproj_filename.strip()
    ):
        return "vision"
    if runtime.model_downloader.get_resolved_mmproj_path(model_id) is not None:
        return "vision"
    catalog_entry = runtime.model_downloader.lookup_catalog_entry(model_id)
    if catalog_entry is not None:
        entry_modality = normalize_model_modality(catalog_entry.get("modality"))
        if entry_modality is not None:
            return entry_modality
        if catalog_entry.get("mmproj_filename"):
            return "vision"
    return "text"


def _resolve_lan_group_modality(
    beacons: list[dict[str, Any]],
    model: str,
) -> CatalogModelModality | None:
    """Resolve effective room modality from discovered LAN beacons or catalog fallback."""
    candidates: list[CatalogModelModality] = []
    for beacon in beacons:
        mod = normalize_model_modality(beacon.get("modality"))
        if mod is not None:
            candidates.append(mod)
    for preferred in ("multimodal", "vision", "audio", "text"):
        if preferred in candidates:
            return preferred  # type: ignore[return-value]
    catalog_entry = runtime.model_downloader.lookup_catalog_entry(model)
    if catalog_entry is not None:
        entry_modality = normalize_model_modality(catalog_entry.get("modality"))
        if entry_modality is not None:
            return entry_modality
        if catalog_entry.get("mmproj_filename"):
            return "vision"
    return None


def _summarize_lan_beacon_group(
    beacons: list[dict[str, Any]],
) -> tuple[str, float, bool, float, int, CatalogModelModality | None]:
    """Aggregate model, RAM, privacy, layer coverage, redundancy, and modality for a beacon list."""
    model = str(beacons[0].get("model") or "meta-llama/Llama-3.1-8B-Instruct")
    total_ram = round(
        sum(_safe_beacon_float(b.get("ram_gb")) for b in beacons),
        2,
    )
    is_private = any(bool(b.get("is_private", False)) for b in beacons)
    total_layers = _safe_beacon_int(
        beacons[0].get("total_layers"),
        default=32,
        minimum=1,
        maximum=MAX_MODEL_LAYERS,
    )

    layer_replication: dict[int, int] = {idx: 0 for idx in range(total_layers)}
    for beacon in beacons:
        raw_start = beacon.get("shard_layer_start")
        raw_end = beacon.get("shard_layer_end")
        try:
            b_start = (
                0
                if raw_start is None
                else _parse_beacon_int(raw_start, minimum=0, maximum=total_layers - 1)
            )
            b_end = (
                total_layers - 1
                if raw_end is None
                else _parse_beacon_int(raw_end, minimum=0, maximum=total_layers - 1)
            )
        except (TypeError, ValueError, OverflowError):
            continue
        if b_start > b_end:
            continue
        for layer_idx in range(b_start, b_end + 1):
            layer_replication[layer_idx] = layer_replication.get(layer_idx, 0) + 1

    covered_layers = sum(1 for cnt in layer_replication.values() if cnt > 0)
    coverage_pct = round((covered_layers / float(total_layers)) * 100.0, 1)
    min_rep = min(layer_replication.values()) if covered_layers == total_layers else 1
    redundancy = max(1, min_rep)
    lan_modality = _resolve_lan_group_modality(beacons, model)
    return model, total_ram, is_private, coverage_pct, redundancy, lan_modality


@app.get("/available-rooms", response_model=list[RoomLobbyItem])
async def get_available_rooms() -> list[RoomLobbyItem]:
    """Fetch active rooms from Cloudflare Tracker (GET /rooms) merged with LAN mDNS scan."""
    merged: dict[tuple[str, str], RoomLobbyItem] = {}

    # 1. Query Cloudflare Signaling Tracker when enabled (skipped while running offline)
    node_is_offline = (
        runtime.state == NodeState.RUNNING
        and runtime.network_status not in (None, NetworkStatus.ONLINE)
    )
    if _is_tracker_enabled() and not node_is_offline:
        try:
            cloud_rooms = await runtime.tracker_client.fetch_available_rooms()
            for item in cloud_rooms:
                room_key = (
                    item.room_id.strip() or "public",
                    _normalize_model_key(item.model),
                )
                merged[room_key] = item
            runtime.last_tracker_reachable = True
        except Exception as exc:
            runtime.last_tracker_reachable = False
            logger.warning("Failed to fetch rooms from Cloudflare Tracker: %s", exc)

    # 2. Scan local LAN subnet via UDP beacon + zeroconf and aggregate layer coverage/redundancy
    lan_beacons = await _scan_all_lan_beacons(udp_timeout_seconds=0.25)
    lan_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for beacon in lan_beacons:
        r_id = str(beacon.get("room_id") or "public").strip() or "public"
        raw_model = str(beacon.get("model") or "meta-llama/Llama-3.1-8B-Instruct")
        group_key = (r_id, _normalize_model_key(raw_model))
        lan_groups.setdefault(group_key, []).append(beacon)

    for group_key, beacons in lan_groups.items():
        r_id, _ = group_key
        if group_key in merged:
            existing = merged[group_key]
            lan_only_beacons = [
                b
                for b in beacons
                if not bool(b.get("announced_to_cloud", False))
                and not (
                    runtime.state == NodeState.RUNNING
                    and runtime.network_status == NetworkStatus.ONLINE
                    and str(b.get("node_id") or "") == (runtime.node_id or "")
                )
            ]
            if not lan_only_beacons:
                if existing.modality is None:
                    backfilled_modality = _resolve_lan_group_modality(beacons, existing.model)
                    if backfilled_modality is not None:
                        merged[group_key] = existing.model_copy(
                            update={"modality": backfilled_modality}
                        )
                continue

            (
                _,
                lan_only_ram,
                lan_only_is_private,
                lan_only_coverage_pct,
                lan_only_redundancy,
                lan_only_modality,
            ) = _summarize_lan_beacon_group(lan_only_beacons)
            merged[group_key] = RoomLobbyItem(
                room_id=existing.room_id,
                model=existing.model,
                modality=existing.modality or lan_only_modality,
                nodes_online=existing.nodes_online + len(lan_only_beacons),
                total_shared_ram_gb=round(existing.total_shared_ram_gb + lan_only_ram, 2),
                is_private=existing.is_private or lan_only_is_private,
                network_scope="hybrid",
                coverage_percent=max(existing.coverage_percent, lan_only_coverage_pct),
                redundancy_factor=max(existing.redundancy_factor, lan_only_redundancy),
            )
        else:
            model, total_ram, is_private, coverage_pct, redundancy, lan_modality = (
                _summarize_lan_beacon_group(beacons)
            )
            merged[group_key] = RoomLobbyItem(
                room_id=r_id,
                model=model,
                modality=lan_modality,
                nodes_online=len(beacons),
                total_shared_ram_gb=total_ram,
                is_private=is_private,
                network_scope="lan",
                coverage_percent=coverage_pct,
                redundancy_factor=redundancy,
            )

    rooms_list = sorted(merged.values(), key=lambda r: r.nodes_online, reverse=True)
    return rooms_list


async def _verify_cloud_room_join_permission_with_peers(
    room_id: str,
    model_id: str,
    network_mode: NetworkMode = NetworkMode.INTERNET,
    room_key: str | None = None,
) -> tuple[bool, str, list[PeerNodeInfo]]:
    """Verify room join eligibility and return discovered active peers in `room_id`.

    Raises `HTTPException` (403 or 409) immediately on deterministic tracker rejection so
    no model download or offline fallback occurs. Genuine network/5xx errors allow
    continuation into the existing LAN / Offline Solo fallback chain.
    """
    if not _is_tracker_enabled() or network_mode != NetworkMode.INTERNET:
        return True, "Cloud pre-flight skipped for LAN/offline mode.", []

    try:
        existing_peers = await runtime.tracker_client.check_room_join(
            model_id=model_id,
            room_id=room_id,
            room_key=room_key,
        )
        runtime.last_tracker_reachable = True
        return True, f"Room '{room_id}' is available to join.", existing_peers
    except httpx.HTTPStatusError as http_exc:
        status_code = http_exc.response.status_code
        if status_code == status.HTTP_403_FORBIDDEN:
            detail = extract_tracker_error_detail(
                http_exc.response,
                f"Invalid room key for private room '{room_id}'.",
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=detail,
            ) from http_exc
        if status_code == status.HTTP_409_CONFLICT:
            detail = extract_tracker_error_detail(
                http_exc.response,
                f"Room '{room_id}' is full or currently busy and cannot be joined.",
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=detail,
            ) from http_exc
        logger.warning(
            "Tracker room check returned HTTP %d; allowing offline/LAN fallback.",
            status_code,
        )
        return True, "Cloud tracker returned a transient error; offline/LAN fallback enabled.", []
    except (TrackerUnreachableError, httpx.HTTPError, OSError) as tracker_exc:
        runtime.last_tracker_reachable = False
        logger.warning(
            "Cloudflare Tracker unreachable during room pre-flight (%s); allowing offline/LAN fallback.",
            tracker_exc,
        )
        return True, "Cloud tracker unreachable; offline/LAN fallback enabled.", []


async def _verify_cloud_room_join_permission(
    room_id: str,
    model_id: str,
    network_mode: NetworkMode = NetworkMode.INTERNET,
    room_key: str | None = None,
) -> tuple[bool, str]:
    """Verify with the Cloud Signaling Tracker whether this node may join `room_id`."""
    allowed, msg, _peers = await _verify_cloud_room_join_permission_with_peers(
        room_id=room_id,
        model_id=model_id,
        network_mode=network_mode,
        room_key=room_key,
    )
    return allowed, msg


@app.post(
    "/rooms/check-join",
    response_model=CheckRoomJoinResponse,
    status_code=status.HTTP_200_OK,
)
async def check_room_join(
    request: CheckRoomJoinRequest,
    _ipc_auth: None = Depends(verify_local_ipc_token),
) -> CheckRoomJoinResponse:
    """Pre-flight admission check before downloading model weights or joining a room."""
    allowed, msg = await _verify_cloud_room_join_permission(
        room_id=request.room_id,
        model_id=request.model_id,
        network_mode=request.network_mode,
        room_key=request.room_key,
    )
    return CheckRoomJoinResponse(
        allowed=allowed,
        room_id=request.room_id,
        message=msg,
    )


@app.get("/models/catalog", response_model=ModelCatalogResponse)
async def get_model_catalog() -> ModelCatalogResponse:
    """Sync enabled models from Cloud `GET /config/models` and cache to `~/.shardai/models_cache.json`."""
    raw_models: list[dict[str, Any]] = []
    source: Literal["cloud", "cache", "default"] = "default"

    if _is_tracker_enabled():
        try:
            cloud_models = await runtime.tracker_client.fetch_model_catalog()
            sanitized_cloud = sanitize_catalog_entries(cloud_models)
            if sanitized_cloud:
                await asyncio.to_thread(
                    runtime.model_downloader.save_catalog_cache, sanitized_cloud
                )
                raw_models = sanitized_cloud
                source = "cloud"
                runtime.last_tracker_reachable = True
        except Exception as exc:
            logger.warning("Failed to fetch /config/models from Cloud (%s); using local cache.", exc)

    if not raw_models:
        cached = await asyncio.to_thread(runtime.model_downloader.load_catalog_cache)
        if cached:
            raw_models = cached
            source = "cache"
        else:
            raw_models = sanitize_catalog_entries(DEFAULT_CATALOG_MODELS)
            source = "default"

    def _build_catalog_items(entries: list[dict[str, Any]]) -> list[CatalogModelItem]:
        built: list[CatalogModelItem] = []
        for entry in entries:
            cleaned = sanitize_catalog_entry(entry)
            if cleaned is None:
                continue
            try:
                built.append(CatalogModelItem.model_validate(cleaned))
            except Exception as exc:
                logger.warning(
                    "Skipping malformed catalog entry '%s': %s",
                    cleaned.get("repo_id"),
                    exc,
                )
        return built

    items = _build_catalog_items(raw_models)
    if not items:
        items = _build_catalog_items(sanitize_catalog_entries(DEFAULT_CATALOG_MODELS))
        source = "default"

    return ModelCatalogResponse(source=source, count=len(items), models=items)


@app.get("/models/supported", response_model=list[str])
async def list_supported_models() -> list[str]:
    """Return suggested model IDs available in the UI dropdown."""
    return list(SUPPORTED_MODELS.keys())


def _resolve_effective_mmproj_filename(
    model_id: str,
    explicit_mmproj: str | None = None,
) -> str | None:
    """Resolve an explicit or catalog-declared vision `mmproj` filename for `model_id`."""
    if explicit_mmproj is not None and explicit_mmproj.strip():
        return explicit_mmproj.strip()
    try:
        entry = runtime.model_downloader.lookup_catalog_entry(model_id)
    except Exception:
        entry = None
    if isinstance(entry, dict):
        modality = str(entry.get("modality") or "").strip().lower()
        task = str(entry.get("task") or "").strip().lower()
        raw_mmproj = entry.get("mmproj_filename")
        if (
            modality == "vision"
            and task not in ("image", "video")
            and isinstance(raw_mmproj, str)
            and raw_mmproj.strip()
        ):
            return raw_mmproj.strip()
    return None


def _invoke_calculate_max_layers(**kwargs: Any) -> Any:
    """Invoke `calculate_max_layers`, gracefully dropping `mmproj_*` if monkeypatched."""
    mmproj_path = kwargs.pop("mmproj_path", None)
    mmproj_filename = kwargs.pop("mmproj_filename", None)
    extra: dict[str, Any] = {}
    if mmproj_path is not None:
        extra["mmproj_path"] = mmproj_path
    if mmproj_filename is not None:
        extra["mmproj_filename"] = mmproj_filename
    if extra:
        try:
            return calculate_max_layers(**kwargs, **extra)
        except TypeError:
            pass
    return calculate_max_layers(**kwargs)


def _measure_physical_media_bytes(model_path: Path) -> int:
    """Measure real weight bytes on disk for a generative image/video model artifact."""
    try:
        if model_path.is_file():
            return int(model_path.stat().st_size)
        if model_path.is_dir():
            total = 0
            for ext in ("*.safetensors", "*.gguf", "*.bin"):
                for p in model_path.rglob(ext):
                    if p.is_file():
                        total += int(p.stat().st_size)
            return total
    except OSError:
        return 0
    return 0


def _estimate_solo_media_peak_stage_gb(model_id: str, model_path: Path) -> float:
    """Estimate peak single-stage physical RAM (GB) for Solo image/video generation."""
    if model_path.is_file():
        return round((float(model_path.stat().st_size) / float(1024**3)) + 0.8, 2)
    graph = build_media_execution_graph(model_id, model_path)
    peak_seg_gb = max((seg.estimated_ram_gb for seg in graph.segments), default=4.0)
    return round(peak_seg_gb + 0.6, 2)


@app.get("/models/download-stream")
async def stream_model_download(
    model_id: str,
    shard_layer_start: int | None = None,
    shard_layer_end: int | None = None,
    ram_gb: int | None = None,
    allow_ssd_offload: bool = False,
    source_type: ModelSourceType = ModelSourceType.CATALOG,
    filename: str | None = None,
    mmproj_filename: str | None = None,
    room_id: str | None = None,
    room_key: str | None = None,
    network_mode: NetworkMode = NetworkMode.INTERNET,
    _ipc_auth: None = Depends(verify_local_ipc_token),
) -> StreamingResponse:
    """Ensure any requested catalog, HF repo, direct URL, or local `.gguf` model is ready."""
    cleaned_room_id = ""
    if room_id is not None and room_id.strip():
        try:
            cleaned_room_id = validate_room_id(room_id)
        except ValueError as val_exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(val_exc),
            ) from val_exc

    preflight_peers: list[PeerNodeInfo] = []
    if cleaned_room_id:
        _allowed, _msg, preflight_peers = await _verify_cloud_room_join_permission_with_peers(
            room_id=cleaned_room_id,
            model_id=model_id.strip(),
            network_mode=network_mode,
            room_key=room_key,
        )
        if not preflight_peers and network_mode == NetworkMode.LAN and not is_offline_mode():
            try:
                lan_beacons = await _scan_all_lan_beacons(
                    udp_timeout_seconds=0.1,
                    zeroconf_wait_seconds=0.25,
                )
                preflight_peers = _lan_peers_for_room(
                    lan_beacons,
                    room_id=cleaned_room_id,
                    self_node_id=runtime.node_id or "",
                    total_layers=MAX_MODEL_LAYERS,
                    model_id=model_id.strip(),
                )
            except Exception:
                preflight_peers = []

    try:
        cleaned_id = model_id.strip()
        if not cleaned_id:
            raise ValueError("model_id cannot be empty.")
        if source_type == ModelSourceType.DIRECT_URL or (
            source_type in (ModelSourceType.CATALOG, ModelSourceType.HUGGINGFACE)
            and is_direct_gguf_url(cleaned_id)
        ):
            runtime.model_downloader.resolve_direct_url_path(cleaned_id, filename=filename)
        elif source_type == ModelSourceType.LOCAL_FILE or (
            source_type in (ModelSourceType.CATALOG, ModelSourceType.HUGGINGFACE)
            and Path(cleaned_id).suffix.lower() == ".gguf"
            and (
                Path(cleaned_id).is_absolute()
                or Path(cleaned_id).expanduser().exists()
                or cleaned_id.startswith((".", "~"))
                or "\\" in cleaned_id
            )
        ):
            runtime.model_downloader.resolve_safe_local_model_path(cleaned_id)
        elif not is_offline_mode() and Path(cleaned_id).suffix.lower() != ".gguf":
            runtime.model_downloader.resolve_safe_model_dir(cleaned_id)
        else:
            runtime.model_downloader.resolve_safe_gguf_path(cleaned_id)
        runtime.model_downloader.validate_mmproj_preflight(
            model_id=cleaned_id,
            source_type=source_type.value,
            mmproj_filename=mmproj_filename,
        )
    except PermissionError as perm_exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(perm_exc),
        ) from perm_exc
    except FileNotFoundError as not_found_exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(not_found_exc),
        ) from not_found_exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    resolved_start = shard_layer_start
    resolved_end = shard_layer_end
    shard_range_resolver: Callable[[int, float], tuple[int, int] | None] | None = None

    if resolved_start is None and resolved_end is None and ram_gb is not None:
        effective_dl_ram = max(2, int(ram_gb))
        dl_mmproj_name = _resolve_effective_mmproj_filename(model_id, mmproj_filename)
        est_init = await asyncio.to_thread(
            _invoke_calculate_max_layers,
            model_id=model_id,
            ram_gb=effective_dl_ram,
            mmproj_filename=dl_mmproj_name,
        )
        if allow_ssd_offload and not preflight_peers:
            resolved_start = None
            resolved_end = None
        elif preflight_peers:
            s_init, e_init, _role = _allocate_swarm_layer_range(
                est_init.total_layers,
                est_init.n_layers,
                preflight_peers,
            )
            resolved_start, resolved_end = s_init, e_init
        else:
            resolved_start = est_init.shard_layer_start
            resolved_end = est_init.shard_layer_end

        def _resolve_gguf_shard_bounds(
            actual_total_layers: int,
            actual_size_gb: float,
        ) -> tuple[int, int] | None:
            if allow_ssd_offload and not preflight_peers:
                return None
            cap_plan = _invoke_calculate_max_layers(
                model_id=model_id,
                ram_gb=effective_dl_ram,
                explicit_total_layers=actual_total_layers,
                explicit_model_size_gb=actual_size_gb,
                mmproj_filename=dl_mmproj_name,
            )
            if preflight_peers:
                alloc_start, alloc_end, _alloc_role = _allocate_swarm_layer_range(
                    actual_total_layers,
                    cap_plan.n_layers,
                    preflight_peers,
                )
            else:
                alloc_start = cap_plan.shard_layer_start
                alloc_end = cap_plan.shard_layer_end
            if alloc_start <= 0 and alloc_end >= actual_total_layers - 1:
                return None
            return (alloc_start, alloc_end)

        shard_range_resolver = _resolve_gguf_shard_bounds

    progress_queue: asyncio.Queue[DownloadProgressEvent | None] = asyncio.Queue()

    def _on_progress(event: DownloadProgressEvent) -> None:
        progress_queue.put_nowait(event)

    async def _run_download() -> None:
        try:
            await runtime.model_downloader.ensure_model_downloaded(
                model_id=model_id,
                on_event=_on_progress,
                shard_layer_start=resolved_start,
                shard_layer_end=resolved_end,
                source_type=source_type.value,
                filename=filename,
                mmproj_filename=mmproj_filename,
                shard_range_resolver=shard_range_resolver,
            )
        except Exception as exc:
            progress_queue.put_nowait(
                DownloadProgressEvent(
                    model_id=model_id,
                    status="error",
                    progress_percent=0.0,
                    message=f"Download failed: {exc}",
                )
            )
        finally:
            progress_queue.put_nowait(None)

    download_task = asyncio.create_task(_run_download())

    async def _sse_generator() -> AsyncIterator[str]:
        try:
            while True:
                evt = await progress_queue.get()
                if evt is None:
                    break
                payload = json.dumps(
                    {
                        "model_id": evt.model_id,
                        "status": evt.status,
                        "progress": evt.progress_percent,
                        "downloaded_bytes": evt.downloaded_bytes,
                        "total_bytes": evt.total_bytes,
                        "local_path": evt.local_path,
                        "mmproj_path": evt.mmproj_path,
                        "message": evt.message,
                    }
                )
                yield f"data: {payload}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            if not download_task.done():
                download_task.cancel()

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post(
    "/start-node",
    response_model=NodeStatusResponse,
    status_code=status.HTTP_200_OK,
)
async def start_node(
    request: StartNodeRequest,
    _ipc_auth: None = Depends(verify_local_ipc_token),
) -> NodeStatusResponse:
    """Load model shard, join LAN/Internet room, and issue an OpenAI Gateway session token."""
    if request.shard_layer_end < request.shard_layer_start:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="shard_layer_end must be greater than or equal to shard_layer_start.",
        )

    async with runtime.get_lifecycle_lock():
        return await _start_node_unlocked(request)


async def _cleanup_upnp_mapping_bounded() -> None:
    """Best-effort bounded UPnP port-mapping teardown."""
    try:
        await asyncio.wait_for(runtime.upnp_mapper.cleanup(), timeout=2.0)
    except Exception:
        pass


async def _release_runtime_resources(target_state: NodeState) -> None:
    """Release all local runtime resources, listeners, and metadata cleanly."""
    runtime.session_token = None
    runtime.is_swarm_ready = False
    runtime.coverage_percent = 0.0
    runtime._active_start_request = None
    runtime._active_max_layers_can_hold = 0
    runtime._last_heartbeat_at = 0.0
    try:
        for cleanup_step in (
            runtime.stop_coverage_monitor,
            runtime.quic_transport.stop,
            runtime.relay_client.stop,
            _cleanup_upnp_mapping_bounded,
            lan_mdns_service.stop_advertising,
            zeroconf_discovery.stop_advertising,
            runtime.stop_lan_seed_server,
            runtime.stop_p2p_listener,
        ):
            try:
                await cleanup_step()
            except Exception as cleanup_exc:
                logger.debug(
                    "Runtime cleanup step %s failed: %s",
                    cleanup_step.__name__,
                    cleanup_exc,
                )
    finally:
        await runtime.cleanup_proxy_state()
        await _release_model_runner_async()
        runtime.memory_manager.release_all()
        runtime.pending_token_queues.clear()
        runtime.active_request_steps.clear()
        runtime._evicted_peers.clear()
        runtime._promoted_peer_ids.clear()
        runtime._peer_routes.clear()
        runtime._peer_step_ema_ms.clear()
        runtime._queued_pipeline_requests = 0
        runtime.public_ip = None
        runtime.upnp_mapped_port = None
        runtime.peers = []
        runtime._last_lan_peers = []
        runtime.node_id = None
        runtime.model_id = None
        runtime.model_path = None
        runtime.mmproj_path = None
        runtime.modality = None
        runtime.last_cluster_plan = None
        runtime.is_entry_only = False
        runtime.model_downloader.configure_lan_seed_peers([], "")
        runtime.network_mode = None
        runtime.room_id = None
        runtime.room_key_hash = None
        runtime.network_status = None
        runtime.use_mmap = False
        runtime.ssd_offload_active = False
        runtime.source_type = None
        runtime.model_fingerprint = None
        runtime.is_private = False
        runtime.is_unlisted = False
        runtime.role = PeerRole.PRIMARY
        runtime.backend = None
        runtime.p2p_listen_port = None
        runtime.n_layers = 0
        runtime.last_inference_telemetry = None
        runtime.state = target_state


def _path_has_partial_gguf_shard(model_path: Path) -> bool:
    """Return True if `model_path` is a `.gguf` (single or split) with any partial shard manifest."""
    if not model_path.is_file() or model_path.suffix.lower() != ".gguf":
        return False
    try:
        part_paths, _ = resolve_split_gguf_part_paths(model_path)
    except Exception:
        part_paths = [model_path]
    return any(is_partial_gguf_shard(part_path) for part_path in part_paths)


_REMOTE_DOWNLOAD_ERROR_TYPES: list[type[BaseException]] = [
    httpx.HTTPError,
    ConnectionError,
    TimeoutError,
    socket.gaierror,
]
try:
    import httpx2  # type: ignore[import-not-found]

    _REMOTE_DOWNLOAD_ERROR_TYPES.append(httpx2.HTTPError)
except ImportError:
    pass
try:
    from huggingface_hub.errors import (  # type: ignore[import-not-found]
        HfHubHTTPError,
        LocalEntryNotFoundError,
        OfflineModeIsEnabled,
    )

    _REMOTE_DOWNLOAD_ERROR_TYPES.extend(
        (HfHubHTTPError, LocalEntryNotFoundError, OfflineModeIsEnabled)
    )
except ImportError:
    pass
_REMOTE_DOWNLOAD_UNAVAILABLE_ERRORS: tuple[type[BaseException], ...] = tuple(
    _REMOTE_DOWNLOAD_ERROR_TYPES
)


def _is_partial_gguf_error(exc: BaseException, model_path: Path | None = None) -> bool:
    """Return True if `exc` reflects an incomplete/unfillable partial GGUF shard."""
    if model_path is not None and _path_has_partial_gguf_shard(model_path):
        return True
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "partial layer shard",
            "missing required byte intervals",
            "missing required header/fingerprint prefix",
            "shard manifest",
        )
    )


def _http_exception_for_model_error(
    exc: PermissionError | FileNotFoundError | ValueError,
) -> HTTPException:
    """Translate model path/download validation errors into 403/404/422 HTTP responses."""
    if isinstance(exc, PermissionError):
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        )
    if isinstance(exc, FileNotFoundError):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    return HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=str(exc),
    )


async def _download_model_with_http_errors(
    request: StartNodeRequest,
    *,
    shard_layer_start: int | None,
    shard_layer_end: int | None,
) -> Path:
    """Resolve/download model weights and translate validation, partial-shard, and network errors."""
    try:
        return await runtime.model_downloader.ensure_model_downloaded(
            request.model_id,
            shard_layer_start=shard_layer_start,
            shard_layer_end=shard_layer_end,
            source_type=request.source_type.value,
            filename=request.filename,
            mmproj_filename=request.mmproj_filename,
        )
    except _REMOTE_DOWNLOAD_UNAVAILABLE_ERRORS as net_exc:
        if (
            request.source_type == ModelSourceType.LOCAL_FILE
            and isinstance(net_exc, FileNotFoundError)
        ):
            raise _http_exception_for_model_error(net_exc) from net_exc
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Remote model download unavailable for '{request.model_id}': {net_exc}",
        ) from net_exc
    except (PermissionError, FileNotFoundError, ValueError) as exc:
        raise _http_exception_for_model_error(exc) from exc
    except RuntimeError as rt_exc:
        if _is_partial_gguf_error(rt_exc):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(rt_exc),
            ) from rt_exc
        raise


async def _start_node_unlocked(request: StartNodeRequest) -> NodeStatusResponse:
    """Execute node startup while caller holds `runtime.get_lifecycle_lock()`."""
    if runtime.state != NodeState.STOPPED:
        await _stop_node_unlocked()

    effective_ram_gb: int = request.ram_gb
    request.shared_ram_gb = effective_ram_gb
    request.max_ram_mb = effective_ram_gb * 1024

    runtime.state = NodeState.STARTING
    runtime._last_lan_peers = []
    announced_to_tracker: bool = False
    announced_room_key_hash: str | None = hash_room_key(request.room_key)

    async def _rollback_failed_start(target_state: NodeState) -> None:
        """Deregister an announced node (if any) and release all local startup resources."""
        try:
            if announced_to_tracker and _is_tracker_enabled():
                try:
                    await runtime.tracker_client.unregister_node(
                        request.node_id,
                        room_id=request.room_id,
                        model_id=request.model_id,
                        room_key_hash=announced_room_key_hash,
                    )
                except Exception as unreg_exc:
                    logger.warning(
                        "Failed to unregister node '%s' from signaling tracker during startup rollback: %s",
                        request.node_id,
                        unreg_exc,
                    )
        finally:
            await _release_runtime_resources(target_state)

    try:
        # 1. Inspect existing local model metadata (GGUF header / config.json) & compute
        #    initial `model_fingerprint` (SHA-256 of first 10MB + total size) when cached/local.
        probe_path: Path | None = None
        initial_fingerprint: str | None = None
        if request.source_type == ModelSourceType.LOCAL_FILE:
            try:
                probe_path = runtime.model_downloader.resolve_safe_local_model_path(
                    request.model_id
                )
            except PermissionError as perm_exc:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=str(perm_exc),
                ) from perm_exc
            except FileNotFoundError as not_found_exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(not_found_exc),
                ) from not_found_exc
            except ValueError as val_exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(val_exc),
                ) from val_exc
        elif request.source_type == ModelSourceType.DIRECT_URL:
            try:
                direct_target = runtime.model_downloader.resolve_direct_url_path(
                    request.model_id, filename=request.filename
                )
            except PermissionError as perm_exc:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=str(perm_exc),
                ) from perm_exc
            except ValueError as val_exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(val_exc),
                ) from val_exc
            min_gguf_bytes = (
                len(GGUF_MAGIC) if is_offline_mode() else MIN_ONLINE_GGUF_BYTES
            )
            if is_valid_gguf_file(direct_target, min_bytes=min_gguf_bytes):
                probe_path = direct_target
        else:
            try:
                min_gguf_bytes = (
                    len(GGUF_MAGIC) if is_offline_mode() else MIN_ONLINE_GGUF_BYTES
                )
                in_models = runtime.model_downloader.resolve_gguf_in_models_dir(
                    request.model_id, request.filename
                )
                if is_valid_gguf_file(in_models, min_bytes=min_gguf_bytes):
                    probe_path = in_models
                else:
                    _, candidate_gguf = runtime.model_downloader.resolve_safe_gguf_path(
                        request.model_id
                    )
                    if is_valid_gguf_file(candidate_gguf, min_bytes=min_gguf_bytes):
                        probe_path = candidate_gguf
                    else:
                        _, candidate_dir = runtime.model_downloader.resolve_safe_model_dir(
                            request.model_id
                        )
                        if (candidate_dir / "config.json").is_file():
                            probe_path = candidate_dir
            except PermissionError as perm_exc:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=str(perm_exc),
                ) from perm_exc
            except Exception:
                probe_path = None

        try:
            runtime.model_downloader.validate_mmproj_preflight(
                model_id=request.model_id.strip(),
                source_type=request.source_type.value,
                mmproj_filename=request.mmproj_filename,
            )
        except (PermissionError, FileNotFoundError, ValueError) as mmproj_exc:
            raise _http_exception_for_model_error(mmproj_exc) from mmproj_exc

        if probe_path is not None and probe_path.exists():
            try:
                initial_fingerprint = await asyncio.to_thread(
                    compute_model_fingerprint, probe_path
                )
            except Exception:
                initial_fingerprint = None

        effective_mmproj_name = _resolve_effective_mmproj_filename(
            request.model_id,
            request.mmproj_filename,
        )
        pre_plan = await asyncio.to_thread(
            _invoke_calculate_max_layers,
            model_id=request.model_id,
            ram_gb=effective_ram_gb,
            model_path=probe_path,
            requested_start=request.shard_layer_start,
            mmproj_filename=effective_mmproj_name,
        )
        total_model_layers: int = pre_plan.total_layers
        max_layers_can_hold: int = pre_plan.n_layers

        target_start: int = pre_plan.shard_layer_start
        target_end: int = pre_plan.shard_layer_end
        if request.exact_shard_range:
            max_allowed_end = min(
                total_model_layers - 1,
                request.shard_layer_start + max_layers_can_hold - 1,
            )
            target_start = request.shard_layer_start
            target_end = min(request.shard_layer_end, max_allowed_end)

        # 2. Bind P2P listening port before announcing so Tracker gets the active port
        bound_port = await runtime.start_p2p_listener(
            request.p2p_listen_port,
            network_mode=request.network_mode,
        )
        request.p2p_listen_port = bound_port
        runtime.upnp_mapped_port = None
        if request.network_mode == NetworkMode.INTERNET:
            try:
                mapped = await asyncio.wait_for(
                    runtime.upnp_mapper.ensure_port_mapped(bound_port),
                    timeout=3.0,
                )
                runtime.upnp_mapped_port = bound_port if mapped else None
            except Exception:
                runtime.upnp_mapped_port = None
        if is_quic_p2p_enabled() and (
            request.network_mode == NetworkMode.INTERNET
            or os.getenv("SHARDAI_P2P_QUIC_LAN", "false").strip().lower() == "true"
        ):
            try:
                quic_relay_mode: str | None = (
                    "disabled"
                    if (is_offline_mode() and not os.getenv("SHARDAI_IROH_RELAY_MODE"))
                    else None
                )
                await runtime.quic_transport.start(
                    on_frame=runtime._handle_quic_frame,
                    relay_mode=quic_relay_mode,
                )
            except Exception as quic_exc:
                logger.warning(
                    "Could not start Iroh QUIC P2P transport (%s); continuing with TCP/Relay.",
                    quic_exc,
                )
        request.node_id = disambiguate_default_node_id(
            request.node_id,
            bound_port,
            instance_suffix=runtime.instance_id_suffix,
        )

        # 3. Announce to Cloudflare Tracker with `total_model_layers` + `max_layers_can_hold`
        #    and receive Cloud-orchestrated `assigned_start_layer`, `assigned_end_layer`, `role`.
        #    AUTO-FALLBACK: timeout / DNS / no route -> OFFLINE_MODE (LAN zeroconf or Solo).
        assigned_role: PeerRole = PeerRole.PRIMARY
        discovered_peers: list[PeerNodeInfo] = []
        cloud_online: bool = False
        last_announce_monotonic: float = 0.0
        latest_assignment: AnnounceAssignment | None = None
        initial_modality: CatalogModelModality = _resolve_node_modality(
            request.model_id,
            mmproj_filename=request.mmproj_filename,
        )
        initial_quic_kwargs: dict[str, str] = {}
        if runtime.quic_transport.is_running:
            if runtime.quic_transport.endpoint_id:
                initial_quic_kwargs["p2p_endpoint_id"] = runtime.quic_transport.endpoint_id
            initial_ticket = runtime.quic_transport.get_ticket()
            if initial_ticket:
                initial_quic_kwargs["p2p_ticket"] = initial_ticket
        if _is_tracker_enabled() and request.network_mode == NetworkMode.INTERNET:
            try:
                assignment: AnnounceAssignment = (
                    await runtime.tracker_client.register_node_with_assignment(
                        request,
                        total_model_layers=total_model_layers,
                        max_layers_can_hold=max_layers_can_hold,
                        model_fingerprint=initial_fingerprint,
                        modality=initial_modality,
                        **initial_quic_kwargs,
                    )
                )
                latest_assignment = assignment
                cloud_online = True
                announced_to_tracker = True
                last_announce_monotonic = time.monotonic()
                discovered_peers = [
                    peer for peer in assignment.peers if peer.peer_id != request.node_id
                ]
                assigned_role = assignment.role
                if not request.exact_shard_range:
                    target_start = assignment.assigned_start_layer
                    target_end = min(
                        assignment.assigned_end_layer,
                        min(total_model_layers - 1, target_start + max_layers_can_hold - 1),
                    )
            except httpx.HTTPStatusError as http_exc:
                if http_exc.response.status_code == status.HTTP_400_BAD_REQUEST:
                    detail = extract_tracker_error_detail(
                        http_exc.response,
                        "Tracker rejected node registration payload (HTTP 400).",
                    )
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=detail,
                    ) from http_exc
                if http_exc.response.status_code == status.HTTP_403_FORBIDDEN:
                    detail = extract_tracker_error_detail(
                        http_exc.response,
                        f"Invalid room key for private room '{request.room_id}'.",
                    )
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=detail,
                    ) from http_exc
                if http_exc.response.status_code == status.HTTP_409_CONFLICT:
                    detail = extract_tracker_error_detail(
                        http_exc.response,
                        f"Room '{request.room_id}' is full or currently busy and cannot be joined.",
                    )
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=detail,
                    ) from http_exc
                logger.warning(
                    "Tracker rejected announce (HTTP %d); falling back to OFFLINE_MODE.",
                    http_exc.response.status_code,
                )
            except (TrackerUnreachableError, httpx.HTTPError, OSError) as tracker_exc:
                logger.warning(
                    "Cloudflare Tracker unreachable (%s); switching to OFFLINE_MODE "
                    "(LAN zeroconf discovery -> Solo fallback).",
                    tracker_exc,
                )
            except Exception as tracker_exc:  # malformed response etc. — never block the node
                logger.warning(
                    "Unexpected Tracker error (%s); falling back to OFFLINE_MODE.", tracker_exc
                )
        runtime.last_tracker_reachable = cloud_online

        # 3b. OFFLINE_MODE: discover LAN peers via zeroconf (+ UDP beacon) before choosing
        #     which layers to load. No peers -> SOLO MODE (this node hosts 100% of layers).
        network_status: NetworkStatus = NetworkStatus.ONLINE
        use_mmap: bool = False
        ssd_offload_active: bool = False
        if not cloud_online:
            env_bind = os.getenv("SHARDAI_P2P_BIND_HOST", "").strip()
            if not env_bind and runtime.p2p_bind_host != "0.0.0.0":
                # Re-bind P2P listener on 0.0.0.0 so LAN peers can reach this node.
                bound_port = await runtime.start_p2p_listener(
                    bound_port, network_mode=NetworkMode.LAN
                )
                request.p2p_listen_port = bound_port

            lan_beacons = await _scan_all_lan_beacons(
                udp_timeout_seconds=0.25,
                zeroconf_wait_seconds=_lan_discovery_wait_seconds(),
            )
            discovered_peers = _lan_peers_for_room(
                lan_beacons,
                room_id=request.room_id,
                self_node_id=request.node_id,
                total_layers=total_model_layers,
                model_id=request.model_id,
                is_private=announced_room_key_hash is not None,
                room_key_hash=announced_room_key_hash,
            )

            if discovered_peers:
                network_status = NetworkStatus.LAN_ONLY
                if not request.exact_shard_range:
                    # Fill the first uncovered layer gap, or reinforce the lowest-redundancy
                    # window as a Backup replica when coverage is already 100%.
                    target_start, target_end, assigned_role = _allocate_swarm_layer_range(
                        total_model_layers,
                        max_layers_can_hold,
                        discovered_peers,
                    )
                logger.info(
                    "LAN Room '%s': %d peer(s) found; hosting layers %d..%d as %s.",
                    request.room_id,
                    len(discovered_peers),
                    target_start,
                    target_end,
                    assigned_role.value,
                )
            else:
                network_status = NetworkStatus.OFFLINE_SOLO
                fits_in_ram = max_layers_can_hold >= total_model_layers
                if not request.exact_shard_range:
                    if fits_in_ram or request.allow_ssd_offload:
                        target_start = 0
                        target_end = total_model_layers - 1
                    else:
                        target_start = 0
                        target_end = max_layers_can_hold - 1
                if not fits_in_ram and request.allow_ssd_offload:
                    # RAM < model size: memory-map the GGUF so llama_cpp pages the missing
                    # weights from SSD on demand instead of crashing with OOM.
                    use_mmap = True
                    ssd_offload_active = True
                logger.info(
                    "SOLO MODE: no Cloud, no LAN peers. Layers %d..%d/%d (ram_gb=%d, "
                    "fits_in_ram=%s, use_mmap=%s).",
                    target_start,
                    target_end,
                    total_model_layers,
                    effective_ram_gb,
                    fits_in_ram,
                    use_mmap,
                )

        # 4. Download/resolve ONLY the Cloud-assigned shard layers [target_start..target_end]
        #    In LAN/Hybrid discovery, pre-configure authenticated LAN seed URLs when peers
        #    advertise a `seed_port` so GGUF/mmproj transfers use Gigabit LAN before HF Hub.
        lan_seed_urls: list[str] = []
        if not cloud_online and _is_lan_seed_enabled() and discovered_peers:
            lan_seed_urls = _extract_lan_seed_urls(
                lan_beacons,
                room_id=request.room_id,
                self_node_id=request.node_id,
                model_id=request.model_id,
                is_private=announced_room_key_hash is not None,
                room_key_hash=announced_room_key_hash,
            )
        seed_room_hash = _resolve_lan_seed_room_hash_for_room(
            request.room_id,
            room_key_hash=announced_room_key_hash,
            is_private=announced_room_key_hash is not None,
        )
        if lan_seed_urls and seed_room_hash:
            runtime.model_downloader.configure_lan_seed_peers(
                lan_seed_urls,
                compute_lan_seed_token(seed_room_hash),
            )
        else:
            runtime.model_downloader.configure_lan_seed_peers([], "")

        downloaded_start = target_start
        downloaded_end = target_end
        local_model_path = await _download_model_with_http_errors(
            request,
            shard_layer_start=target_start,
            shard_layer_end=target_end,
        )
        model_fingerprint: str = await asyncio.to_thread(
            compute_model_fingerprint, local_model_path
        )
        downloaded_mmproj_path = runtime.model_downloader.get_resolved_mmproj_path(
            request.model_id
        )
        post_download_modality: CatalogModelModality = _resolve_node_modality(
            request.model_id,
            mmproj_path=(
                str(downloaded_mmproj_path) if downloaded_mmproj_path is not None else None
            ),
            mmproj_filename=request.mmproj_filename,
        )

        # 5. Recompute final layer bounds from actual downloaded config.json / GGUF metadata
        layer_plan = await asyncio.to_thread(
            _invoke_calculate_max_layers,
            model_id=request.model_id,
            ram_gb=effective_ram_gb,
            model_path=local_model_path,
            requested_start=target_start,
            mmproj_path=downloaded_mmproj_path,
            mmproj_filename=effective_mmproj_name,
        )
        final_total_layers = layer_plan.total_layers
        if local_model_path.is_dir():
            cfg_total = (
                await asyncio.to_thread(read_hf_config_summary, local_model_path)
            )[0]
            if cfg_total > 0:
                final_total_layers = cfg_total

        max_layers_can_hold = layer_plan.n_layers
        final_start = max(0, min(target_start, final_total_layers - 1))
        is_generative_media_solo = (
            not discovered_peers
            and not request.exact_shard_range
            and final_start == 0
            and detect_generative_media_kind(request.model_id, str(local_model_path)) is not None
        )
        if is_generative_media_solo:
            physical_media_bytes = await asyncio.to_thread(
                _measure_physical_media_bytes, local_model_path
            )
            if physical_media_bytes >= (64 * 1024 * 1024) and not request.allow_ssd_offload:
                peak_stage_gb = await asyncio.to_thread(
                    _estimate_solo_media_peak_stage_gb,
                    request.model_id,
                    local_model_path,
                )
                if (float(effective_ram_gb) + 0.25) < peak_stage_gb:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"Insufficient RAM to run '{request.model_id}' solo without OS swap "
                            f"thrashing (peak stage requires ~{peak_stage_gb:.1f} GB RAM, allocated "
                            f"{effective_ram_gb} GB). Increase the RAM slider, invite a peer node "
                            "to share stages, or switch to a smaller quantized model (e.g. FLUX.2 Klein 4B Q4)."
                        ),
                    )
            # Generative Diffusion/Video models run the full pipeline on Head (with sequential stage offload)
            max_layers_can_hold = final_total_layers
            target_end = final_total_layers - 1
        ram_capped_end = min(
            final_total_layers - 1,
            final_start + max_layers_can_hold - 1,
        )
        # Re-check with the REAL on-disk model size: Solo + SSD offload consent -> mmap all layers.
        if (
            network_status == NetworkStatus.OFFLINE_SOLO
            and request.allow_ssd_offload
            and ram_capped_end < final_total_layers - 1
        ):
            use_mmap = True
            ssd_offload_active = True
            if not request.exact_shard_range:
                target_end = final_total_layers - 1
        max_allowed_end = final_total_layers - 1 if ssd_offload_active else ram_capped_end
        final_end = max(final_start, min(target_end, max_allowed_end))
        final_n_layers = final_end - final_start + 1

        request.total_layers = final_total_layers
        request.shard_layer_start = final_start
        request.shard_layer_end = final_end

        if cloud_online and (
            model_fingerprint != initial_fingerprint
            or post_download_modality != initial_modality
            or final_total_layers != total_model_layers
            or final_start != target_start
            or final_end != target_end
        ):
            try:
                post_quic_kwargs: dict[str, str] = {}
                if runtime.quic_transport.is_running:
                    if runtime.quic_transport.endpoint_id:
                        post_quic_kwargs["p2p_endpoint_id"] = (
                            runtime.quic_transport.endpoint_id
                        )
                    post_ticket = runtime.quic_transport.get_ticket()
                    if post_ticket:
                        post_quic_kwargs["p2p_ticket"] = post_ticket
                post_assignment: AnnounceAssignment = (
                    await runtime.tracker_client.register_node_with_assignment(
                        request,
                        total_model_layers=final_total_layers,
                        max_layers_can_hold=max_layers_can_hold,
                        model_fingerprint=model_fingerprint,
                        modality=post_download_modality,
                        **post_quic_kwargs,
                    )
                )
                latest_assignment = post_assignment
                last_announce_monotonic = time.monotonic()
                discovered_peers = [
                    peer for peer in post_assignment.peers if peer.peer_id != request.node_id
                ]
                assigned_role = post_assignment.role
                if not request.exact_shard_range:
                    final_start = max(
                        0,
                        min(post_assignment.assigned_start_layer, final_total_layers - 1),
                    )
                    ram_capped_end = min(
                        final_total_layers - 1,
                        final_start + max_layers_can_hold - 1,
                    )
                    max_allowed_end = (
                        final_total_layers - 1 if ssd_offload_active else ram_capped_end
                    )
                    final_end = max(
                        final_start,
                        min(post_assignment.assigned_end_layer, max_allowed_end),
                    )
                    final_n_layers = final_end - final_start + 1
                    request.shard_layer_start = final_start
                    request.shard_layer_end = final_end
            except Exception as fp_exc:
                logger.debug("Optional post-download tracker sync skipped: %s", fp_exc)

        is_solo_full_model = final_start == 0 and final_end >= (final_total_layers - 1)
        needs_full_weights = ssd_offload_active or is_solo_full_model
        bounds_changed = final_start != downloaded_start or final_end != downloaded_end
        has_partial_shard = _path_has_partial_gguf_shard(local_model_path)
        if (has_partial_shard and (bounds_changed or needs_full_weights)) or (
            local_model_path.is_dir()
            and (final_start < downloaded_start or final_end > downloaded_end)
        ):
            local_model_path = await _download_model_with_http_errors(
                request,
                shard_layer_start=None if needs_full_weights else final_start,
                shard_layer_end=None if needs_full_weights else final_end,
            )

        final_est_ram = min(
            request.max_ram_mb,
            round((0.6 + (final_n_layers * (layer_plan.per_layer_mb / 1024.0))) * 1024.0),
        )

        # 6. Allocate local RAM/VRAM & load ONLY the assigned layers into llama_cpp / PyTorch
        runtime.memory_manager.allocate_shard(
            request,
            estimated_ram_mb=final_est_ram,
        )
        local_mmproj_path = runtime.model_downloader.get_resolved_mmproj_path(
            request.model_id
        )
        active_mmproj_path: str | None = (
            str(local_mmproj_path)
            if (final_start == 0 and local_mmproj_path is not None)
            else None
        )
        try:
            runtime.model_runner = await asyncio.to_thread(
                ShardModelRunner,
                model_id=request.model_id,
                model_path=str(local_model_path),
                mmproj_path=active_mmproj_path,
                shard_layer_start=final_start,
                shard_layer_end=final_end,
                total_layers=final_total_layers,
                n_layers=final_n_layers,
                max_ram_mb=request.max_ram_mb,
                use_mmap=use_mmap,
            )
        except (ValueError, RuntimeError) as load_exc:
            if _is_partial_gguf_error(load_exc, local_model_path):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Cannot load partial GGUF shard for '{request.model_id}': {load_exc}",
                ) from load_exc
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to load model '{request.model_id}': {load_exc}",
            ) from load_exc
        except Exception as load_exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to load model '{request.model_id}': {load_exc}",
            ) from load_exc

        if not is_offline_mode() and not runtime.model_runner.is_real_model:
            if _path_has_partial_gguf_shard(local_model_path):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        f"Model '{request.model_id}' is only a partial GGUF shard on disk "
                        "and cannot be loaded for Solo full-model inference."
                    ),
                )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=(
                    f"Model '{request.model_id}' weights failed to load "
                    "(incomplete or unsupported file). Please reload the model."
                ),
            )

        effective_backend = (
            ComputeBackend.PYTORCH
            if runtime.model_runner.is_real_model
            else request.backend
        )

        room_key_hash: str | None = announced_room_key_hash
        is_private_room: bool = room_key_hash is not None
        node_modality: CatalogModelModality = _resolve_node_modality(
            request.model_id,
            mmproj_path=(
                active_mmproj_path
                or runtime.model_runner.mmproj_path
                or (str(local_mmproj_path) if local_mmproj_path is not None else None)
            ),
            mmproj_filename=request.mmproj_filename,
        )

        # 7. Advertise on LAN (UDP beacon always; zeroconf DNS-SD broadcast in OFFLINE_MODE or
        #    explicit LAN mode) & merge LAN-discovered peers (preserving primary/backup roles).
        lan_seed_port: int | None = None
        if (
            _is_lan_seed_enabled()
            and not request.is_unlisted
            and (network_status == NetworkStatus.LAN_ONLY or request.network_mode == NetworkMode.LAN)
        ):
            try:
                lan_seed_port = await runtime.start_lan_seed_server(
                    bind_host=runtime.p2p_bind_host or "0.0.0.0",
                    room_id=request.room_id,
                    room_key_hash=room_key_hash,
                    is_private=is_private_room,
                )
            except Exception as seed_exc:
                logger.debug("Could not start LAN seed HTTP server: %s", seed_exc)

        room_auth_token: str | None = None
        room_auth_tokens_by_ip: Mapping[str, str] | None = None
        if is_private_room and room_key_hash:
            room_auth_token, room_auth_tokens_by_ip = _build_private_lan_auth(
                room_key_hash=room_key_hash,
                room_id=request.room_id,
                node_id=request.node_id,
                model=request.model_id,
                p2p_port=bound_port,
                shard_layer_start=final_start,
                shard_layer_end=final_end,
                seed_port=lan_seed_port,
            )

        lan_beacon = LanRoomBeacon(
            node_id=request.node_id,
            room_id=request.room_id,
            model=request.model_id,
            ram_gb=float(effective_ram_gb),
            is_private=is_private_room,
            is_unlisted=request.is_unlisted,
            p2p_port=bound_port,
            shard_layer_start=final_start,
            shard_layer_end=final_end,
            total_layers=final_total_layers,
            role=assigned_role.value,
            modality=node_modality,
            announced_to_cloud=(network_status == NetworkStatus.ONLINE),
            seed_port=lan_seed_port,
            room_auth_token=room_auth_token,
            room_auth_tokens_by_ip=room_auth_tokens_by_ip,
        )
        await lan_mdns_service.start_advertising(lan_beacon)
        if network_status != NetworkStatus.ONLINE or request.network_mode == NetworkMode.LAN:
            await zeroconf_discovery.start_advertising(lan_beacon)

        lan_peers: list[PeerNodeInfo] = []
        if network_status == NetworkStatus.ONLINE:
            lan_peers = _lan_peers_for_room(
                await _scan_all_lan_beacons(udp_timeout_seconds=0.2),
                room_id=request.room_id,
                self_node_id=request.node_id,
                total_layers=final_total_layers,
                model_id=request.model_id,
                is_private=is_private_room,
                room_key_hash=room_key_hash,
            )
        elif network_status == NetworkStatus.LAN_ONLY:
            lan_peers = list(discovered_peers)

        # 8. Issue cryptographic Session Token stored strictly in process RAM
        #    (issued in every mode — Online, LAN Only and Offline Solo).
        runtime.session_token = f"sk-shard-{secrets.token_urlsafe(24)}"
        runtime.network_status = network_status
        runtime.use_mmap = use_mmap
        runtime.ssd_offload_active = ssd_offload_active
        runtime.source_type = request.source_type
        runtime.model_fingerprint = model_fingerprint
        runtime.node_id = request.node_id
        runtime.model_id = request.model_id
        runtime.model_path = str(local_model_path)
        runtime.mmproj_path = active_mmproj_path
        runtime.modality = node_modality
        runtime.network_mode = request.network_mode
        runtime.room_id = request.room_id
        runtime.room_key_hash = room_key_hash
        runtime.is_private = is_private_room
        runtime.is_unlisted = request.is_unlisted
        runtime.role = assigned_role
        runtime.backend = effective_backend
        runtime.p2p_listen_port = request.p2p_listen_port
        runtime.n_layers = final_n_layers
        runtime.shard_layer_start = final_start
        runtime.shard_layer_end = final_end
        runtime.total_layers = final_total_layers
        runtime._evicted_peers.clear()
        runtime._promoted_peer_ids.clear()
        runtime._peer_routes.clear()
        runtime._peer_step_ema_ms.clear()
        runtime._queued_pipeline_requests = 0
        runtime.public_ip = (
            latest_assignment.observed_ip
            if latest_assignment is not None
            else None
        )
        runtime._last_lan_peers = list(lan_peers)
        if network_status == NetworkStatus.ONLINE:
            discovered_peers = runtime._merge_cloud_and_lan_peers(
                discovered_peers, lan_peers
            )
        runtime.peers = discovered_peers
        runtime._active_start_request = request.model_copy(update={"room_key": None})
        runtime._active_max_layers_can_hold = max_layers_can_hold
        runtime.is_entry_only = bool(
            not request.exact_shard_range
            and max_layers_can_hold <= 0
            and discovered_peers
            and _first_uncovered_layer(discovered_peers, final_total_layers) is None
        )
        runtime.last_cluster_plan = runtime.build_cluster_plan(
            total_layers=final_total_layers
        )
        runtime._last_heartbeat_at = last_announce_monotonic if cloud_online else 0.0
        runtime._last_ondemand_peer_refresh_at = 0.0
        runtime.state = NodeState.RUNNING

        if cloud_online and (time.monotonic() - last_announce_monotonic) >= 15.0:
            sent_hb, hb_peers = await runtime._send_tracker_heartbeat(force=True)
            if sent_hb and hb_peers is not None:
                runtime.peers = runtime._merge_cloud_and_lan_peers(
                    hb_peers, runtime._last_lan_peers
                )
            elif latest_assignment is not None:
                await runtime._apply_tracker_assignment_network_info(
                    latest_assignment, request.node_id
                )
        elif latest_assignment is not None:
            await runtime._apply_tracker_assignment_network_info(
                latest_assignment, request.node_id
            )

        # Compute initial coverage_percent & is_swarm_ready, then monitor every 5s
        await runtime.refresh_room_coverage()
        runtime.start_coverage_monitor(interval_seconds=5.0)

        role_display = (
            "Primary Seeder" if assigned_role == PeerRole.PRIMARY else "Backup Node"
        )
        status_label = {
            NetworkStatus.ONLINE: "Online (Cloud)",
            NetworkStatus.LAN_ONLY: "LAN Only",
            NetworkStatus.OFFLINE_SOLO: "Offline (Solo)",
        }[network_status]
        offload_note = " + SSD Offload (use_mmap)" if ssd_offload_active else ""
        return runtime.to_status_response(
            message=(
                f"Gateway Active [{status_label}] (Room: '{request.room_id}') — "
                f"Role: {role_display} (Layers {final_start}..{final_end}/{final_total_layers}) "
                f"[{effective_backend.value}{offload_note}]."
            )
        )
    except asyncio.CancelledError:
        await _rollback_failed_start(NodeState.STOPPED)
        raise
    except HTTPException as http_err:
        target_state = (
            NodeState.STOPPED
            if http_err.status_code
            in (
                status.HTTP_400_BAD_REQUEST,
                status.HTTP_403_FORBIDDEN,
                status.HTTP_409_CONFLICT,
            )
            else NodeState.ERROR
        )
        await _rollback_failed_start(target_state)
        raise
    except Exception as exc:
        await _rollback_failed_start(NodeState.ERROR)
        logger.exception("Failed to start ShardAi node: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start node: {exc}",
        ) from exc


@app.post(
    "/stop-node",
    response_model=NodeStatusResponse,
    status_code=status.HTTP_200_OK,
)
async def stop_node(
    _ipc_auth: None = Depends(verify_local_ipc_token),
) -> NodeStatusResponse:
    """Stop P2P listener, invalidate session_token, and release all RAM/VRAM shards."""
    async with runtime.get_lifecycle_lock():
        return await _stop_node_unlocked()


async def _stop_node_unlocked() -> NodeStatusResponse:
    """Stop node and release all resources while caller holds `runtime.get_lifecycle_lock()`."""
    if runtime.state == NodeState.STOPPED:
        return runtime.to_status_response(message="Node is already stopped.")

    runtime.state = NodeState.STOPPING
    active_node_id: str | None = runtime.node_id
    active_room_id: str | None = runtime.room_id
    active_model_id: str | None = runtime.model_id
    active_room_key_hash: str | None = runtime.room_key_hash

    try:
        if (
            active_node_id is not None
            and _is_tracker_enabled()
        ):
            await runtime.tracker_client.unregister_node(
                active_node_id,
                room_id=active_room_id,
                model_id=active_model_id,
                room_key_hash=active_room_key_hash,
            )
    except Exception as exc:
        logger.warning("Could not unregister node from signaling tracker: %s", exc)
    finally:
        await _release_runtime_resources(NodeState.STOPPED)

    return runtime.to_status_response(
        message="Node stopped, session token revoked, and all RAM/VRAM shards released."
    )


@app.get("/peers", response_model=list[PeerNodeInfo])
async def list_peers(
    _ipc_auth: None = Depends(verify_local_ipc_token),
) -> list[PeerNodeInfo]:
    """Return the list of direct P2P peers currently known to this node."""
    return runtime.peers


@app.post("/peers/register", response_model=list[PeerNodeInfo])
async def register_peer(
    peer: PeerNodeInfo,
    _ipc_auth: None = Depends(verify_local_ipc_token),
) -> list[PeerNodeInfo]:
    """Register or update a direct P2P peer in the local routing table."""
    runtime._evicted_peers.pop(peer.peer_id, None)
    runtime.peers = [p for p in runtime.peers if p.peer_id != peer.peer_id]
    runtime.peers.append(peer)
    runtime.peers.sort(key=lambda p: p.shard_layer_start)
    runtime.recompute_local_coverage()
    return runtime.peers


@app.get("/cluster/plan", response_model=ClusterExecutionPlan)
async def get_cluster_plan(
    total_layers: int | None = None,
    per_layer_ram_gb: float = 0.25,
    head_overhead_gb: float = 0.0,
    _ipc_auth: None = Depends(verify_local_ipc_token),
) -> ClusterExecutionPlan:
    """Return the masterless deterministic execution plan for the active swarm."""
    return runtime.build_cluster_plan(
        total_layers=total_layers,
        per_layer_ram_gb=per_layer_ram_gb,
        head_overhead_gb=head_overhead_gb,
    )


def _is_lan_seed_enabled() -> bool:
    """Return True unless `SHARDAI_LAN_SEED_ENABLED` disables LAN peer seeding."""
    return os.getenv("SHARDAI_LAN_SEED_ENABLED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _resolve_lan_seed_room_hash_for_room(
    room_id: str,
    *,
    room_key_hash: str | None = None,
    is_private: bool = False,
) -> str:
    """Resolve the HMAC key material for `X-ShardAi-Room-Auth` verification.

    Private rooms strictly use their secret `room_key_hash` (never falling back
    to the plaintext `room_id`). Public rooms derive a deterministic digest from
    `room_id`.
    """
    cleaned_key_hash = (
        room_key_hash.strip()
        if isinstance(room_key_hash, str) and room_key_hash.strip()
        else None
    )
    if cleaned_key_hash is not None:
        return cleaned_key_hash
    if is_private:
        return ""
    room_val = (room_id or "public").strip() or "public"
    hashed = hash_room_key(room_val)
    if hashed:
        return hashed
    return hashlib.sha256(room_val.encode("utf-8")).hexdigest()


def _resolve_lan_seed_room_hash() -> str:
    """Resolve deterministic LAN seed room secret hash for the active runtime room."""
    return _resolve_lan_seed_room_hash_for_room(
        runtime.room_id or "public",
        room_key_hash=runtime.room_key_hash,
        is_private=bool(runtime.is_private or runtime.room_key_hash),
    )


@app.get("/p2p/seed/manifest", response_model=SeedManifestResponse)
async def get_lan_seed_manifest(
    x_shardai_room_auth: str | None = Header(default=None, alias="X-ShardAi-Room-Auth"),
) -> SeedManifestResponse:
    """List verified local GGUF/Safetensors files available to authenticated LAN room peers."""
    if not _is_lan_seed_enabled():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="LAN model seeding is disabled on this node.",
        )
    if runtime.state != NodeState.RUNNING:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LAN model seeding is unavailable while node is not running.",
        )
    room_hash = _resolve_lan_seed_room_hash()
    if not verify_lan_seed_token(x_shardai_room_auth, room_hash):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing X-ShardAi-Room-Auth token.",
        )
    seeder = LanModelSeeder(runtime.model_downloader.models_dir)
    peer_id = runtime.node_id or f"peer-{runtime.p2p_listen_port}"
    room_id = runtime.room_id or "public"
    return await asyncio.to_thread(
        seeder.build_manifest,
        peer_id=peer_id,
        room_id=room_id,
    )


@app.get("/p2p/seed/file")
async def get_lan_seed_file(
    rel_path: str,
    range_header: str | None = Header(default=None, alias="Range"),
    x_shardai_room_auth: str | None = Header(default=None, alias="X-ShardAi-Room-Auth"),
) -> StreamingResponse:
    """Serve bounded HTTP Range slices of cached model weights to authenticated LAN peers."""
    if not _is_lan_seed_enabled():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="LAN model seeding is disabled on this node.",
        )
    if runtime.state != NodeState.RUNNING:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LAN model seeding is unavailable while node is not running.",
        )
    room_hash = _resolve_lan_seed_room_hash()
    if not verify_lan_seed_token(x_shardai_room_auth, room_hash):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing X-ShardAi-Room-Auth token.",
        )

    seeder = LanModelSeeder(runtime.model_downloader.models_dir)
    try:
        file_path = await asyncio.to_thread(seeder.resolve_safe_file, rel_path)
    except PermissionError as perm_exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(perm_exc),
        ) from perm_exc
    except FileNotFoundError as not_found_exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(not_found_exc),
        ) from not_found_exc

    total_size = await asyncio.to_thread(lambda: int(file_path.stat().st_size))
    try:
        byte_range = parse_http_range_header(range_header, total_size)
    except ValueError as range_exc:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail=str(range_exc),
            headers={"Content-Range": f"bytes */{total_size}"},
        ) from range_exc

    start_pos = 0 if byte_range is None else byte_range.start
    remaining_len = total_size if byte_range is None else byte_range.length
    chunk_bytes = 256 * 1024

    def _stream_file_slice() -> Iterator[bytes]:
        left = remaining_len
        with file_path.open("rb") as fh:
            fh.seek(start_pos)
            while left > 0:
                to_read = min(chunk_bytes, left)
                buf = fh.read(to_read)
                if not buf:
                    break
                left -= len(buf)
                yield buf

    resp_headers: dict[str, str] = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(remaining_len),
    }
    status_code = status.HTTP_200_OK
    if byte_range is not None:
        status_code = status.HTTP_206_PARTIAL_CONTENT
        resp_headers["Content-Range"] = (
            f"bytes {byte_range.start}-{byte_range.end}/{total_size}"
        )

    return StreamingResponse(
        _stream_file_slice(),
        status_code=status_code,
        media_type="application/octet-stream",
        headers=resp_headers,
    )


# ==============================================================================
# OpenAI-Compatible Local AI Gateway Endpoints (/v1/models, /v1/chat/completions)
# ==============================================================================


@app.get("/v1/models", response_model=OpenAIModelListResponse)
async def openai_list_models(
    _token: str = Depends(verify_openai_bearer_token),
) -> OpenAIModelListResponse:
    """OpenAI-compatible model listing protected by active Bearer session token."""
    active_model: str = runtime.model_id or "shardai-p2p-model"
    return OpenAIModelListResponse(
        data=[
            OpenAIModelObject(
                id=active_model,
                created=int(time.time()),
                owned_by="shardai-p2p",
            )
        ]
    )


def _build_swarm_not_ready_response() -> JSONResponse:
    """Build standard OpenAI 503 JSON error payload when room RAM/layer coverage < 100%."""
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "error": {
                "message": (
                    f"Swarm is not ready (current layer coverage: {runtime.coverage_percent:.0f}%). "
                    f"Room '{runtime.room_id or 'public'}' needs additional RAM/nodes to cover all "
                    f"{runtime.total_layers} layers of '{runtime.model_id}'. Invite more nodes to join."
                    + (
                        " Running Offline (Solo): restart with 'allow_ssd_offload' enabled to "
                        "page the remaining layers from SSD (use_mmap)."
                        if runtime.network_status == NetworkStatus.OFFLINE_SOLO
                        else ""
                    )
                ),
                "type": "service_unavailable_error",
                "param": None,
                "code": "swarm_insufficient_ram",
            }
        },
    )


def _resolve_chat_finish_reason(
    *,
    normalizer_stopped: bool,
    native_finish_reason: str | None,
    completion_tokens: int,
    last_step_idx: int,
    max_tokens: int,
    last_step_was_empty_eos: bool,
) -> Literal["stop", "length"]:
    """Determine OpenAI `finish_reason` (`"stop"` vs `"length"` when hitting `max_tokens` / `n_ctx`)."""
    if normalizer_stopped:
        return "stop"
    if native_finish_reason == "length":
        return "length"
    if native_finish_reason == "stop":
        return "stop"
    if not last_step_was_empty_eos and (
        completion_tokens >= max_tokens or last_step_idx >= (max_tokens - 1)
    ):
        return "length"
    return "stop"


@app.post("/v1/chat/completions", response_model=None)
async def openai_chat_completions(
    request: OpenAIChatCompletionRequest,
    _token: str = Depends(verify_openai_bearer_token),
) -> StreamingResponse | JSONResponse | dict[str, Any]:
    """OpenAI-compatible Chat Completions endpoint routed through P2P Pipeline Inference.

    Rejects inference with standard OpenAI 503 JSON error while `is_swarm_ready == False`
    (room RAM/layer coverage < 100%), and runs pre-flight role/peer checks before committing
    HTTP 200 OK SSE headers.
    """
    if not runtime.is_swarm_ready:
        return _build_swarm_not_ready_response()

    prompt_text: str = _extract_prompt_from_messages(request.messages)
    raw_chat_messages: list[dict[str, Any]] = _extract_chat_messages_dicts(request.messages)
    chat_messages: list[dict[str, Any]] = (
        sanitize_chat_messages_for_model(raw_chat_messages) or raw_chat_messages
    )
    has_images: bool = messages_contain_image(chat_messages)

    # Validate Head Node role & downstream peer availability BEFORE committing HTTP 200 SSE
    runtime.validate_pipeline_preflight(has_image_attachments=has_images)

    max_tokens: int = request.max_tokens or DEFAULT_CHAT_MAX_TOKENS
    temperature: float = request.temperature if request.temperature is not None else 0.7
    completion_id: str = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created_ts: int = int(time.time())
    served_model: str = request.model or runtime.model_id or "shardai-p2p-model"

    if has_images:
        is_media_runner = bool(
            runtime.model_runner is not None
            and getattr(runtime.model_runner, "is_media_model", False)
        )
        can_proxy_vision_to_head = bool(
            is_media_runner
            or runtime.modality in ("vision", "multimodal")
            or bool(runtime.mmproj_path)
        )
        if runtime.model_runner is not None and not runtime.model_runner.is_head_node:
            if not can_proxy_vision_to_head:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "error": {
                            "message": (
                                f"Model '{served_model}' cannot process image or vision attachments while "
                                "running on a non-Head text-only peer."
                            ),
                            "type": "invalid_request_error",
                            "param": "messages",
                            "code": "vision_sharded_mode_not_supported",
                        }
                    },
                )
            if not is_media_runner and requires_unsupported_sharded_vision_layout(served_model):
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "error": {
                            "message": (
                                f"Model '{served_model}' requires spatial M-RoPE / bidirectional vision "
                                "attention, which is temporarily disabled in multi-node sharded mode to "
                                "prevent corrupted outputs and hangs. Run this model in Solo mode on a "
                                "node with sufficient RAM, or switch to a compact Vision model "
                                "(e.g. Qwen3-VL 8B or Gemma 3 4B/12B)."
                            ),
                            "type": "invalid_request_error",
                            "param": "messages",
                            "code": "vision_mrope_sharding_not_supported",
                        }
                    },
                )
        else:
            if runtime.model_runner is None or not runtime.model_runner.has_vision_support:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "error": {
                            "message": (
                                f"Model '{served_model}' does not support image or vision attachments "
                                "(no vision projector loaded). Please switch to a Vision/Multimodal "
                                "model (e.g. Qwen2.5-VL, Gemma 3 Vision, MiniCPM-V) or remove the image attachment."
                            ),
                            "type": "invalid_request_error",
                            "param": "messages",
                            "code": "model_vision_not_supported",
                        }
                    },
                )
            has_sharded_vision = bool(
                getattr(runtime.model_runner, "supports_sharded_vision", False)
            )
            is_multinode_sharded = (
                runtime.find_next_hop_peer(runtime.shard_layer_end) is not None
                or not (
                    runtime.shard_layer_start == 0
                    and runtime.shard_layer_end >= (runtime.total_layers - 1)
                )
            )
            if (
                not is_media_runner
                and not has_sharded_vision
                and (
                    not runtime.model_runner.has_native_llama
                    or runtime.find_next_hop_peer(runtime.shard_layer_end) is not None
                )
            ):
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "error": {
                            "message": (
                                f"Model '{served_model}' cannot process image or vision attachments while "
                                "running in multi-peer sharded pipeline mode without an active vision projector. "
                                "Multimodal vision inference requires single-node (Solo) native GGUF execution "
                                "or a Head Node with an mmproj vision encoder."
                            ),
                            "type": "invalid_request_error",
                            "param": "messages",
                            "code": "vision_sharded_mode_not_supported",
                        }
                    },
                )
            if (
                not is_media_runner
                and has_sharded_vision
                and is_multinode_sharded
                and getattr(runtime.model_runner, "requires_unsupported_sharded_vision_layout", False)
            ):
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "error": {
                            "message": (
                                f"Model '{served_model}' requires spatial M-RoPE / bidirectional vision "
                                "attention, which is temporarily disabled in multi-node sharded mode to "
                                "prevent corrupted outputs and hangs. Run this model in Solo mode on a "
                                "node with sufficient RAM, or switch to a compact Vision model "
                                "(e.g. Qwen3-VL 8B or Gemma 3 4B/12B)."
                            ),
                            "type": "invalid_request_error",
                            "param": "messages",
                            "code": "vision_mrope_sharding_not_supported",
                        }
                    },
                )

    if request.stream:
        stream_stop_event: threading.Event = threading.Event()

        async def _openai_sse_stream() -> AsyncIterator[str]:
            streamed_completion_tokens = 0
            last_step_idx = -1
            last_step_was_empty_eos = False
            is_media_stream = bool(
                runtime.model_runner is not None
                and getattr(runtime.model_runner, "is_media_model", False)
            )
            normalizer = ChatStreamNormalizer()
            if runtime.model_runner is not None:
                runtime.model_runner.last_native_finish_reason = None
            # Emit initial assistant role delta chunk per OpenAI streaming spec
            role_chunk = json.dumps(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": served_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }
                    ],
                }
            )
            yield f"data: {role_chunk}\n\n"

            try:
                loop = asyncio.get_running_loop()
                progress_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)

                def _push_progress(evt: dict[str, Any]) -> None:
                    def _enqueue() -> None:
                        if progress_queue.full():
                            try:
                                progress_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                        try:
                            progress_queue.put_nowait(evt)
                        except asyncio.QueueFull:
                            pass

                    try:
                        running = asyncio.get_running_loop()
                    except RuntimeError:
                        running = None
                    if running is loop:
                        _enqueue()
                        return
                    try:
                        loop.call_soon_threadsafe(_enqueue)
                    except RuntimeError:
                        pass

                stream_kwargs: dict[str, Any] = {
                    "prompt": prompt_text,
                    "max_tokens": max_tokens,
                    "compress_activations": True,
                    "messages": chat_messages,
                    "temperature": temperature,
                    "stop_event": stream_stop_event,
                }
                try:
                    stream_sig = inspect.signature(runtime.stream_p2p_pipeline_tokens).parameters
                    if "on_progress" in stream_sig or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in stream_sig.values()
                    ):
                        stream_kwargs["on_progress"] = _push_progress
                except (TypeError, ValueError):
                    pass

                async with aclosing(
                    runtime.stream_p2p_pipeline_tokens(**stream_kwargs)
                ) as token_stream:
                    keepalive_interval: float = max(
                        0.05, float(runtime.sse_keepalive_interval_seconds)
                    )
                    next_task: asyncio.Task[tuple[str, int, int, str, bool]] | None = None
                    progress_task: asyncio.Task[dict[str, Any]] | None = None
                    try:
                        while True:
                            while not progress_queue.empty():
                                try:
                                    queued_evt = progress_queue.get_nowait()
                                    yield (
                                        f": shardai_progress "
                                        f"{json.dumps(queued_evt, separators=(',', ':'))}\n\n"
                                    )
                                except asyncio.QueueEmpty:
                                    break
                            if next_task is None:
                                next_task = asyncio.create_task(token_stream.__anext__())
                            if progress_task is None:
                                progress_task = asyncio.create_task(progress_queue.get())
                            done, _pending = await asyncio.wait(
                                {next_task, progress_task},
                                timeout=keepalive_interval,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if not done:
                                yield ": keepalive\n\n"
                                continue
                            if progress_task in done:
                                finished_prog = progress_task
                                progress_task = None
                                try:
                                    prog_evt = finished_prog.result()
                                    yield (
                                        f": shardai_progress "
                                        f"{json.dumps(prog_evt, separators=(',', ':'))}\n\n"
                                    )
                                except Exception:
                                    pass
                                if next_task not in done:
                                    continue
                            finished_task = next_task
                            next_task = None
                            try:
                                _req_id, step_idx, _tok_id, token_text, is_eos = (
                                    finished_task.result()
                                )
                            except StopAsyncIteration:
                                break
                            last_step_idx = step_idx
                            if not token_text:
                                if is_eos:
                                    last_step_was_empty_eos = True
                                    break
                                continue
                            last_step_was_empty_eos = False
                            streamed_completion_tokens += 1
                            clean_delta = (
                                token_text
                                if is_media_stream
                                else normalizer.feed(token_text)
                            )
                            if clean_delta:
                                content_chunk = json.dumps(
                                    {
                                        "id": completion_id,
                                        "object": "chat.completion.chunk",
                                        "created": created_ts,
                                        "model": served_model,
                                        "choices": [
                                            {
                                                "index": 0,
                                                "delta": {"content": clean_delta},
                                                "finish_reason": None,
                                            }
                                        ],
                                    }
                                )
                                yield f"data: {content_chunk}\n\n"
                            if not is_media_stream and normalizer.stopped:
                                stream_stop_event.set()
                                break
                            if is_eos:
                                break
                    finally:
                        for pending_task in (next_task, progress_task):
                            if pending_task is not None and not pending_task.done():
                                pending_task.cancel()
                                try:
                                    await pending_task
                                except (BaseException, asyncio.CancelledError):
                                    pass
                    tail_delta = "" if is_media_stream else normalizer.flush()
                    if tail_delta:
                        tail_chunk = json.dumps(
                            {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": served_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": tail_delta},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                        yield f"data: {tail_chunk}\n\n"
            except asyncio.CancelledError:
                stream_stop_event.set()
                raise
            except HTTPException as exc:
                logger.warning(
                    "OpenAI SSE stream aborted with HTTP %d: %s",
                    exc.status_code,
                    exc.detail,
                )
                error_chunk = json.dumps(
                    {
                        "error": {
                            "message": str(exc.detail),
                            "type": "service_unavailable_error"
                            if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
                            else "invalid_request_error",
                            "param": None,
                            "code": "pipeline_stream_error",
                        }
                    }
                )
                yield f"data: {error_chunk}\n\n"
                yield "data: [DONE]\n\n"
                return
            except ValueError as exc:
                logger.warning("OpenAI SSE stream rejected multimodal/invalid input: %s", exc)
                error_chunk = json.dumps(
                    {
                        "error": {
                            "message": str(exc),
                            "type": "invalid_request_error",
                            "param": "messages",
                            "code": "model_vision_not_supported",
                        }
                    }
                )
                yield f"data: {error_chunk}\n\n"
                yield "data: [DONE]\n\n"
                return
            except Exception as exc:
                logger.error("OpenAI SSE stream failed mid-generation: %s", exc, exc_info=True)
                error_chunk = json.dumps(
                    {
                        "error": {
                            "message": _format_diagnostic_runtime_error(exc),
                            "type": "server_error",
                            "param": None,
                            "code": "pipeline_stream_error",
                        }
                    }
                )
                yield f"data: {error_chunk}\n\n"
                yield "data: [DONE]\n\n"
                return
            finally:
                stream_stop_event.set()

            prompt_token_count: int = max(1, len(prompt_text.split()))
            stream_finish_reason = _resolve_chat_finish_reason(
                normalizer_stopped=normalizer.stopped,
                native_finish_reason=(
                    getattr(runtime.model_runner, "last_native_finish_reason", None)
                    if runtime.model_runner is not None
                    else None
                ),
                completion_tokens=streamed_completion_tokens,
                last_step_idx=last_step_idx,
                max_tokens=max_tokens,
                last_step_was_empty_eos=last_step_was_empty_eos,
            )
            stop_chunk = json.dumps(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": served_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": stream_finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_token_count,
                        "completion_tokens": streamed_completion_tokens,
                        "total_tokens": prompt_token_count + streamed_completion_tokens,
                    },
                }
            )
            yield f"data: {stop_chunk}\n\n"
            yield "data: [DONE]\n\n"

        return _ClosableStreamingResponse(
            _openai_sse_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Content-Type-Options": "nosniff",
            },
            on_close=stream_stop_event.set,
        )

    # Non-streaming completion: aggregate tokens from P2P pipeline with universal stop boundary
    collected_tokens: list[str] = []
    non_stream_last_step_idx: int = -1
    non_stream_last_empty_eos: bool = False
    non_stream_stop_event: threading.Event = threading.Event()
    is_media_completion = bool(
        runtime.model_runner is not None
        and getattr(runtime.model_runner, "is_media_model", False)
    )
    non_stream_normalizer = ChatStreamNormalizer()
    if runtime.model_runner is not None:
        runtime.model_runner.last_native_finish_reason = None
    try:
        async with aclosing(
            runtime.stream_p2p_pipeline_tokens(
                prompt=prompt_text,
                max_tokens=max_tokens,
                compress_activations=True,
                messages=chat_messages,
                temperature=temperature,
                stop_event=non_stream_stop_event,
            )
        ) as token_stream:
            async for _req_id, step_idx, _tok_id, token_text, is_eos in token_stream:
                non_stream_last_step_idx = step_idx
                if not token_text:
                    if is_eos:
                        non_stream_last_empty_eos = True
                        break
                    continue
                non_stream_last_empty_eos = False
                collected_tokens.append(token_text)
                if not is_media_completion:
                    non_stream_normalizer.feed(token_text)
                    if non_stream_normalizer.stopped:
                        non_stream_stop_event.set()
                        break
                if is_eos:
                    break
    except asyncio.CancelledError:
        non_stream_stop_event.set()
        raise
    except HTTPException as exc:
        logger.warning(
            "Non-streaming chat completion aborted with HTTP %d: %s",
            exc.status_code,
            exc.detail,
        )
        error_type = (
            "service_unavailable_error"
            if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            else ("server_error" if exc.status_code >= 500 else "invalid_request_error")
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": str(exc.detail),
                    "type": error_type,
                    "param": None,
                    "code": "pipeline_stream_error",
                }
            },
        )
    except ValueError as exc:
        logger.warning("Non-streaming chat completion rejected multimodal/invalid input: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "param": "messages",
                    "code": "model_vision_not_supported",
                }
            },
        )
    except (RuntimeError, TimeoutError, OSError) as exc:
        logger.error("Non-streaming chat completion failed: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": {
                    "message": str(exc) or exc.__class__.__name__,
                    "type": "service_unavailable_error",
                    "param": None,
                    "code": "pipeline_peer_failure",
                }
            },
        )
    except Exception as exc:
        logger.error("Non-streaming chat completion failed unexpectedly: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "message": _format_diagnostic_runtime_error(exc),
                    "type": "server_error",
                    "param": None,
                    "code": "pipeline_stream_error",
                }
            },
        )

    raw_joined: str = "".join(collected_tokens)
    if is_media_completion:
        full_text = raw_joined.strip()
    else:
        normalized_full, _ = normalize_assistant_text(
            raw_joined,
            wrap_orphan_close_think=True,
        )
        full_text = normalized_full.strip()
    prompt_token_count: int = max(1, len(prompt_text.split()))
    completion_token_count: int = len(collected_tokens)
    non_stream_finish_reason = _resolve_chat_finish_reason(
        normalizer_stopped=non_stream_normalizer.stopped,
        native_finish_reason=(
            getattr(runtime.model_runner, "last_native_finish_reason", None)
            if runtime.model_runner is not None
            else None
        ),
        completion_tokens=completion_token_count,
        last_step_idx=non_stream_last_step_idx,
        max_tokens=max_tokens,
        last_step_was_empty_eos=non_stream_last_empty_eos,
    )

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": served_model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": full_text,
                },
                "finish_reason": non_stream_finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_token_count,
            "completion_tokens": completion_token_count,
            "total_tokens": prompt_token_count + completion_token_count,
        },
    }


def _parse_dimensions_spec(size_str: str, default_w: int, default_h: int) -> tuple[int, int]:
    """Parse `'WxH'` dimension string with safe `[128, 2048]` bounds."""
    match = re.match(r"^\s*(\d{2,4})\s*[xX]\s*(\d{2,4})\s*$", size_str or "")
    if not match:
        return default_w, default_h
    w = max(128, min(2048, int(match.group(1))))
    h = max(128, min(2048, int(match.group(2))))
    return w - (w % 8), h - (h % 8)


def _build_range_not_satisfiable_response(file_size: int) -> Response:
    """Build RFC 9110 `416 Range Not Satisfiable` response for `/v1/media/{filename}`."""
    return Response(
        status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
        headers={
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes */{file_size}",
            "Cache-Control": "private, no-store",
        },
    )


def _parse_http_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    """Parse an RFC 9110 `bytes=...` Range header into inclusive `(start, end)`, or None for 416."""
    if file_size <= 0:
        return None
    spec = range_header.strip()[6:].split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_str, _, end_str = spec.partition("-")
    if not start_str and not end_str:
        return None
    if not start_str:
        if not (end_str.isascii() and end_str.isdigit()):
            return None
        suffix_len = int(end_str)
        if suffix_len <= 0:
            return None
        return max(0, file_size - suffix_len), file_size - 1
    if not (start_str.isascii() and start_str.isdigit()):
        return None
    if end_str and not (end_str.isascii() and end_str.isdigit()):
        return None
    start = int(start_str)
    raw_end = int(end_str) if end_str else (file_size - 1)
    if start >= file_size or start > raw_end:
        return None
    return start, min(raw_end, file_size - 1)


async def _iter_media_byte_range(
    media_path: Path,
    start: int,
    end: int,
    chunk_size: int = 262_144,
) -> AsyncIterator[bytes]:
    """Stream inclusive `[start, end]` bytes in bounded chunks without blocking the event loop."""
    remaining = end - start + 1
    if remaining <= 0:
        return

    def _open_and_seek() -> Any:
        fh = media_path.open("rb")
        try:
            fh.seek(start)
            return fh
        except Exception:
            fh.close()
            raise

    fh = await asyncio.to_thread(_open_and_seek)
    try:
        while remaining > 0:
            to_read = min(chunk_size, remaining)
            chunk = await asyncio.to_thread(fh.read, to_read)
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk
    finally:
        try:
            await asyncio.to_thread(fh.close)
        except BaseException:
            fh.close()


@app.get("/v1/media/{filename}", response_model=None)
async def get_generated_media(filename: str, request: Request) -> Response:
    """Serve generated PNG/MP4 media artifacts from `~/.shardai/media` with HTTP Range support."""
    if runtime.state != NodeState.RUNNING:
        return _build_swarm_not_ready_response()

    media_path = resolve_safe_media_file(filename)
    if media_path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media artifact not found.")

    ext = media_path.suffix.lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".mp4": "video/mp4",
        ".webm": "video/webm",
    }
    media_type = mime_map.get(ext, "application/octet-stream")
    file_size = media_path.stat().st_size

    range_header = request.headers.get("range")
    if range_header and range_header.strip().lower().startswith("bytes="):
        parsed = _parse_http_byte_range(range_header, file_size)
        if parsed is None:
            return _build_range_not_satisfiable_response(file_size)
        start, end = parsed
        return StreamingResponse(
            _iter_media_byte_range(media_path, start, end),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            media_type=media_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(end - start + 1),
                "Cache-Control": "private, no-store",
            },
        )

    return FileResponse(
        path=str(media_path),
        media_type=media_type,
        headers={"Accept-Ranges": "bytes", "Cache-Control": "private, no-store"},
    )


async def _collect_proxied_media_artifacts(
    *,
    prompt: str,
    media_params: dict[str, Any],
    messages: list[dict[str, Any]] | None = None,
) -> list[tuple[dict[str, Any], str, bytes]]:
    """Collect structured JSON + chunked base64 media artifacts from a proxied Head stream."""
    in_flight: dict[int, dict[str, Any]] = {}
    completed: list[tuple[dict[str, Any], str, bytes]] = []
    expected_count: int = int(media_params.get("n", 1))

    async with aclosing(
        runtime.stream_p2p_pipeline_tokens(
            prompt=prompt,
            max_tokens=64,
            messages=messages,
            media_params=media_params,
        )
    ) as proxied:
        async for _req_id, _step, _tid, text, _eos in proxied:
            if not text:
                continue
            try:
                envelope = json.loads(text)
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Malformed proxied media envelope from Head Node: {exc}",
                ) from exc
            if not isinstance(envelope, dict):
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Proxied media envelope from Head Node must be a JSON object.",
                )

            env_type = envelope.get("type")
            idx_raw = envelope.get("index")
            if isinstance(idx_raw, bool) or not isinstance(idx_raw, int) or idx_raw < 0:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Proxied media envelope is missing a valid integer 'index'.",
                )

            if env_type == "media_start":
                if "count" in envelope and not isinstance(envelope["count"], bool):
                    expected_count = int(envelope["count"])
                in_flight[idx_raw] = {"meta": envelope, "chunks": []}
            elif env_type == "media_chunk":
                state = in_flight.get(idx_raw)
                if state is None:
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"Received media_chunk for uninitialized artifact index {idx_raw}.",
                    )
                chunk_idx = envelope.get("chunk_index")
                chunk_data = envelope.get("data")
                if chunk_idx != len(state["chunks"]) or not isinstance(chunk_data, str):
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"Out-of-order or invalid media_chunk for artifact {idx_raw}.",
                    )
                state["chunks"].append(chunk_data)
            elif env_type == "media_end":
                state = in_flight.pop(idx_raw, None)
                if state is None:
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"Received media_end for uninitialized artifact index {idx_raw}.",
                    )
                meta = state["meta"]
                total_chunks = meta.get("total_chunks")
                if total_chunks is not None and len(state["chunks"]) != total_chunks:
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=(
                            f"Incomplete proxied media artifact {idx_raw}: "
                            f"expected {total_chunks} chunks, got {len(state['chunks'])}."
                        ),
                    )
                b64_str = "".join(state["chunks"])
                state["chunks"].clear()
                try:
                    raw_bytes = base64.b64decode(b64_str, validate=True)
                except Exception as exc:
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"Invalid base64 payload for proxied media artifact {idx_raw}: {exc}",
                    ) from exc
                byte_length = meta.get("byte_length")
                if isinstance(byte_length, int) and len(raw_bytes) != byte_length:
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=(
                            f"Byte length mismatch for proxied media artifact {idx_raw}: "
                            f"expected {byte_length}, got {len(raw_bytes)}."
                        ),
                    )
                completed.append((meta, b64_str, raw_bytes))
            else:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Unsupported proxied media envelope type: {env_type!r}",
                )

    if in_flight or len(completed) != expected_count:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                f"Incomplete proxied media response from Head Node: "
                f"expected {expected_count} artifact(s), received {len(completed)}."
            ),
        )
    return completed


def _save_proxied_media_file(raw_bytes: bytes, mime_type: str, default_ext: str) -> str:
    """Persist a proxied media artifact into this peer's `media_dir` and return its filename."""
    media_dir = get_media_output_dir()
    prune_media_directory(media_dir)
    ext = _MIME_TO_MEDIA_EXT.get(mime_type.lower().strip(), default_ext)
    local_filename = f"gen_{secrets.token_hex(16)}{ext}"
    (media_dir / local_filename).write_bytes(raw_bytes)
    return local_filename


@app.post("/v1/images/generations", response_model=None)
async def openai_images_generations(
    request: OpenAIImageGenerationRequest,
    _token: str = Depends(verify_openai_bearer_token),
) -> JSONResponse | dict[str, Any]:
    """OpenAI-compatible Image Generation endpoint (`POST /v1/images/generations`)."""
    if not runtime.is_swarm_ready:
        return _build_swarm_not_ready_response()
    runtime.validate_pipeline_preflight()
    if (
        runtime.model_runner is None
        or not getattr(runtime.model_runner, "is_media_model", False)
        or getattr(runtime.model_runner, "media_kind", None) != "image"
    ):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": {
                    "message": (
                        f"Active model '{runtime.model_id}' is not an image generation model. "
                        "Select an image model (e.g. FLUX.1, Stable Diffusion 3.5, SDXL) first."
                    ),
                    "type": "invalid_request_error",
                    "code": "model_not_image_generator",
                }
            },
        )

    width, height = _parse_dimensions_spec(request.size, 512, 512)
    try:
        if not runtime.model_runner.is_head_node:
            artifacts = await _collect_proxied_media_artifacts(
                prompt=request.prompt,
                media_params={
                    "media_kind": "image",
                    "n": request.n,
                    "width": width,
                    "height": height,
                    "negative_prompt": request.negative_prompt,
                    "steps": request.steps,
                    "guidance_scale": request.guidance_scale,
                },
            )
            items: list[dict[str, Any]] = []
            for meta, b64_str, raw_bytes in artifacts:
                if request.response_format == "b64_json":
                    items.append({"b64_json": b64_str})
                else:
                    local_filename = _save_proxied_media_file(
                        raw_bytes,
                        str(meta.get("mime_type") or "image/png"),
                        default_ext=".png",
                    )
                    items.append({"url": f"{runtime.api_base_url}/media/{local_filename}"})
            return {"created": int(time.time()), "data": items}

        items = []
        for _ in range(request.n):
            artifact = await runtime._execute_distributed_media_generation(
                request_id=str(uuid.uuid4()),
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                width=width,
                height=height,
                num_inference_steps=request.steps,
                guidance_scale=request.guidance_scale,
            )
            if request.response_format == "b64_json":
                b64 = base64.b64encode(artifact.file_path.read_bytes()).decode("ascii")
                items.append({"b64_json": b64})
            else:
                items.append({"url": f"{runtime.api_base_url}/media/{artifact.filename}"})
        return {"created": int(time.time()), "data": items}
    except HTTPException:
        raise
    except ValueError as exc:
        logger.warning("Image generation rejected invalid input: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "image_generation_invalid_request",
                }
            },
        )
    except Exception as exc:
        logger.error("Image generation failed unexpectedly: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "message": _format_diagnostic_runtime_error(exc),
                    "type": "server_error",
                    "param": None,
                    "code": "image_generation_error",
                }
            },
        )


@app.post("/v1/videos/generations", response_model=None)
async def openai_videos_generations(
    request: OpenAIVideoGenerationRequest,
    _token: str = Depends(verify_openai_bearer_token),
) -> JSONResponse | dict[str, Any]:
    """Video Generation endpoint (`POST /v1/videos/generations`) for T2V and I2V models."""
    if not runtime.is_swarm_ready:
        return _build_swarm_not_ready_response()
    runtime.validate_pipeline_preflight()
    if (
        runtime.model_runner is None
        or not getattr(runtime.model_runner, "is_media_model", False)
        or getattr(runtime.model_runner, "media_kind", None) != "video"
    ):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": {
                    "message": (
                        f"Active model '{runtime.model_id}' is not a video generation model. "
                        "Select a video model (e.g. Wan 2.1, CogVideoX, LTX-Video) first."
                    ),
                    "type": "invalid_request_error",
                    "code": "model_not_video_generator",
                }
            },
        )

    width, height = _parse_dimensions_spec(request.size, 480, 320)
    try:
        if not runtime.model_runner.is_head_node:
            msgs: list[dict[str, Any]] | None = None
            if request.image_url:
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": request.prompt},
                            {"type": "image_url", "image_url": {"url": request.image_url}},
                        ],
                    }
                ]
            artifacts = await _collect_proxied_media_artifacts(
                prompt=request.prompt,
                messages=msgs,
                media_params={
                    "media_kind": "video",
                    "n": 1,
                    "width": width,
                    "height": height,
                    "negative_prompt": request.negative_prompt,
                    "steps": request.steps,
                    "guidance_scale": request.guidance_scale,
                    "num_frames": request.num_frames,
                },
            )
            meta, _b64_str, raw_bytes = artifacts[0]
            mime_type = str(meta.get("mime_type") or "video/mp4")
            local_filename = _save_proxied_media_file(
                raw_bytes,
                mime_type,
                default_ext=".mp4",
            )
            return {
                "created": int(time.time()),
                "data": [
                    {
                        "url": f"{runtime.api_base_url}/media/{local_filename}",
                        "mime_type": mime_type,
                        "width": int(meta.get("width") or width),
                        "height": int(meta.get("height") or height),
                        "num_frames": int(meta.get("num_frames") or (request.num_frames or 1)),
                    }
                ],
            }

        ref_imgs = [request.image_url] if request.image_url else None
        artifact = await runtime._execute_distributed_media_generation(
            request_id=str(uuid.uuid4()),
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            input_image_urls=ref_imgs,
            width=width,
            height=height,
            num_inference_steps=request.steps,
            num_frames=request.num_frames,
            guidance_scale=request.guidance_scale,
        )
        return {
            "created": int(time.time()),
            "data": [
                {
                    "url": f"{runtime.api_base_url}/media/{artifact.filename}",
                    "mime_type": artifact.mime_type,
                    "width": artifact.width,
                    "height": artifact.height,
                    "num_frames": artifact.num_frames,
                }
            ],
        }
    except HTTPException:
        raise
    except ValueError as exc:
        logger.warning("Video generation rejected invalid input: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "video_generation_invalid_request",
                }
            },
        )
    except Exception as exc:
        logger.error("Video generation failed unexpectedly: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "message": _format_diagnostic_runtime_error(exc),
                    "type": "server_error",
                    "param": None,
                    "code": "video_generation_error",
                }
            },
        )


@app.post("/generate", response_model=None)
async def generate_stream(
    request: GenerateRequest,
    _token: str = Depends(verify_openai_bearer_token),
) -> StreamingResponse | JSONResponse:
    """Internal SSE token stream endpoint backed by the P2P Pipeline Inference runner.

    Enforces Bearer session token authentication, `is_swarm_ready` 503 readiness guard,
    and Head Node / downstream peer pre-flight checks before committing HTTP 200 OK.
    """
    if not runtime.is_swarm_ready:
        return _build_swarm_not_ready_response()

    # Validate Head Node role & downstream peer availability BEFORE committing HTTP 200 SSE
    runtime.validate_pipeline_preflight()

    stream_stop_event: threading.Event = threading.Event()

    async def _sse_token_generator() -> AsyncIterator[str]:
        try:
            async with aclosing(
                runtime.stream_p2p_pipeline_tokens(
                    prompt=request.prompt,
                    max_tokens=request.max_tokens,
                    compress_activations=request.compress_activations,
                    temperature=request.temperature,
                    stop_event=stream_stop_event,
                )
            ) as token_stream:
                async for req_id, step_idx, token_id, token_text, is_eos in token_stream:
                    event_payload: str = json.dumps(
                        {
                            "request_id": req_id,
                            "step": step_idx,
                            "token_id": token_id,
                            "token": token_text,
                            "is_eos": is_eos,
                        }
                    )
                    yield f"data: {event_payload}\n\n"
        except asyncio.CancelledError:
            stream_stop_event.set()
            raise
        except HTTPException as exc:
            logger.warning(
                "/generate SSE stream aborted with HTTP %d: %s",
                exc.status_code,
                exc.detail,
            )
            error_payload: str = json.dumps(
                {
                    "error": {
                        "message": str(exc.detail),
                        "type": "service_unavailable_error"
                        if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
                        else "invalid_request_error",
                        "code": "pipeline_stream_error",
                    }
                }
            )
            yield f"data: {error_payload}\n\n"
        except Exception as exc:
            logger.error("/generate SSE stream failed mid-generation: %s", exc)
            error_payload = json.dumps(
                {
                    "error": {
                        "message": str(exc),
                        "type": "server_error",
                        "code": "pipeline_stream_error",
                    }
                }
            )
            yield f"data: {error_payload}\n\n"
        finally:
            stream_stop_event.set()
        yield "data: [DONE]\n\n"

    return _ClosableStreamingResponse(
        _sse_token_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Content-Type-Options": "nosniff",
        },
        on_close=stream_stop_event.set,
    )


from shard_engine.cli import cli_app, run_cli


if __name__ == "__main__":
    multiprocessing.freeze_support()
    prog_stem = Path(sys.argv[0]).stem.lower()
    default_action: Literal["help", "daemon"] = (
        "help" if prog_stem.startswith("shardai") else "daemon"
    )
    run_cli(
        default_no_subcommand=default_action,
        engine_module=sys.modules[__name__],
    )
