"""Hugging Face Hub Model & Shard Downloader with Real-Time SSE Progress Broadcasting.

Complies with `.antigravity/rules.md` and `.antigravity/review.md`:
- Uses `huggingface_hub.hf_hub_download` to fetch `.safetensors` layer shards (or `.gguf` files).
- Supports selective shard downloading via `model.safetensors.index.json` so each peer only
  downloads the `.safetensors` files containing its assigned transformer layers.
- Verifies canonical paths (`Path.resolve()`) inside `cache_models/` to prevent Path Traversal.
- Broadcasts live percentage updates (`0%` .. `100%`) over Server-Sent Events (SSE) for the UI.
"""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import platform
import re
import socket
import sys
import time
from typing import Any, BinaryIO
from urllib.parse import unquote, urljoin, urlparse, urlunparse

import httpx

try:
    from huggingface_hub import (  # type: ignore[import-not-found]
        HfApi,
        hf_hub_download,
        hf_hub_url,
        list_repo_files,
        snapshot_download,
    )
    from huggingface_hub.utils import build_hf_headers  # type: ignore[import-not-found]
except ImportError:
    HfApi = None
    hf_hub_download = None
    hf_hub_url = None
    list_repo_files = None
    snapshot_download = None
    build_hf_headers = None

_ORIG_HF_HUB_DOWNLOAD = hf_hub_download

ShardRangeResolver = Callable[[int, float], tuple[int, int] | None]

logger = logging.getLogger("shardai.models.downloader")

_HF_ESSENTIAL_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
)


def is_offline_mode() -> bool:
    """Return True when strict offline simulation mode is enabled via `SHARDAI_OFFLINE_MODE`."""
    return os.getenv("SHARDAI_OFFLINE_MODE", "false").lower() == "true"


@dataclass(frozen=True, slots=True)
class GgufModelSpec:
    """Mapping from logical `model_id` to its Hugging Face repository and hardware specs."""

    model_id: str
    hf_repo_id: str
    gguf_filename: str
    total_layers: int
    estimated_total_size_gb: float
    base_overhead_gb: float = 0.6


SUPPORTED_MODELS: dict[str, GgufModelSpec] = {
    "Qwen/Qwen2.5-0.5B-Instruct": GgufModelSpec(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        hf_repo_id="unsloth/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        gguf_filename="Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
        total_layers=24,
        estimated_total_size_gb=0.4,
        base_overhead_gb=0.35,
    ),
    "HuggingFaceTB/SmolLM2-360M-Instruct": GgufModelSpec(
        model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        hf_repo_id="unsloth/SmolLM2-360M-Instruct-GGUF",
        gguf_filename="SmolLM2-360M-Instruct-Q4_K_M.gguf",
        total_layers=32,
        estimated_total_size_gb=0.3,
        base_overhead_gb=0.30,
    ),
    "meta-llama/Llama-3.1-8B-Instruct": GgufModelSpec(
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        hf_repo_id="unsloth/Llama-3.1-8B-Instruct-GGUF",
        gguf_filename="Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        total_layers=32,
        estimated_total_size_gb=4.6,
        base_overhead_gb=0.6,
    ),
    "Qwen/Qwen2.5-7B-Instruct": GgufModelSpec(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        hf_repo_id="unsloth/Qwen2.5-Coder-7B-Instruct-GGUF",
        gguf_filename="Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        total_layers=28,
        estimated_total_size_gb=4.4,
        base_overhead_gb=0.6,
    ),
}

FINGERPRINT_HEAD_BYTES: int = 10 * 1024 * 1024  # 10 MB prefix for fast fingerprint hashing
FINGERPRINT_CHUNK_BYTES: int = 1_048_576  # 1 MiB bounded read buffer
GGUF_MAGIC: bytes = b"GGUF"
MIN_ONLINE_GGUF_BYTES: int = 1_048_576
MAX_DIRECT_URL_REDIRECTS: int = 5
_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_FORBIDDEN_DIRECT_URL_HOSTS: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)


def is_forbidden_ssrf_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if `ip_obj` is private, loopback, link-local, multicast, reserved, or non-global."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return is_forbidden_ssrf_ip(ip_obj.ipv4_mapped)
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _resolve_hostname_ips(hostname: str, port: int) -> list[str]:
    """Resolve `hostname:port` via system DNS into deduplicated IP strings."""
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    seen: list[str] = []
    for _family, _socktype, _proto, _canonname, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        if raw_ip and raw_ip not in seen:
            seen.append(raw_ip)
    return seen


def validate_direct_url_syntax_and_host(url: str) -> tuple[str, int]:
    """Validate HTTP/HTTPS `direct_url` syntax and reject restricted hostnames and IP literals."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Direct URL must be a valid http:// or https:// URL: '{url}'")

    host = parsed.hostname.rstrip(".").lower()
    if host in _FORBIDDEN_DIRECT_URL_HOSTS or host.endswith(
        (".localhost", ".local", ".internal")
    ):
        raise PermissionError(f"Rejected restricted direct_url hostname '{host}'.")

    try:
        ip_obj = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        ip_obj = None

    if ip_obj is not None and is_forbidden_ssrf_ip(ip_obj):
        raise PermissionError(f"Rejected non-public direct_url IP address '{host}'.")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return host, port


def normalize_direct_gguf_url(raw_url: str) -> str:
    """Normalize direct `.gguf` download URLs (e.g., rewriting Hugging Face `/blob/` links to `/resolve/`)."""
    cleaned = raw_url.strip()
    if not cleaned:
        return cleaned
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").rstrip(".").lower()
    if host in ("huggingface.co", "www.huggingface.co") and "/blob/" in parsed.path:
        segments = [seg for seg in parsed.path.split("/") if seg]
        if len(segments) >= 5 and segments[2] == "blob":
            rewritten_path = "/" + "/".join([segments[0], segments[1], "resolve", *segments[3:]])
            return urlunparse(
                (
                    parsed.scheme,
                    parsed.netloc,
                    rewritten_path,
                    parsed.params,
                    parsed.query,
                    parsed.fragment,
                )
            )
    return cleaned


def is_direct_gguf_url(raw_input: str) -> bool:
    """Return True when `raw_input` is a direct HTTP(S) `.gguf` download URL rather than an HF repo page."""
    cleaned = raw_input.strip()
    lowered = cleaned.lower()
    if not (lowered.startswith("http://") or lowered.startswith("https://")):
        return False
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").rstrip(".").lower()
    path_lower = parsed.path.lower()
    if host not in ("huggingface.co", "www.huggingface.co"):
        return True
    return (
        "/resolve/" in path_lower
        or "/blob/" in path_lower
        or path_lower.endswith(".gguf")
    )


def _build_pinned_request_target(
    url: str,
    pinned_ip: str | None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Build a DNS-pinned `(request_url, headers, extensions)` tuple for `httpx.AsyncClient`."""
    if pinned_ip is None:
        return url, {}, {}

    parsed = urlparse(url.strip())
    if not parsed.scheme or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Direct URL must be a valid http:// or https:// URL: '{url}'")

    ip_obj = ipaddress.ip_address(pinned_ip.split("%", 1)[0])
    pinned_host = f"[{ip_obj}]" if ip_obj.version == 6 else str(ip_obj)
    pinned_netloc = f"{pinned_host}:{parsed.port}" if parsed.port is not None else pinned_host

    pinned_url = urlunparse(
        (
            parsed.scheme,
            pinned_netloc,
            parsed.path,
            parsed.params,
            parsed.query,
            parsed.fragment,
        )
    )

    host_header = parsed.netloc.rsplit("@", 1)[-1]
    headers: dict[str, str] = {"Host": host_header}
    original_host = parsed.hostname.rstrip(".").lower()
    extensions: dict[str, Any] = (
        {"sni_hostname": original_host} if parsed.scheme.lower() == "https" else {}
    )
    return pinned_url, headers, extensions


def has_gguf_magic(file_path: Path) -> bool:
    """Return True iff `file_path` exists and begins with the 4-byte `GGUF` magic header."""
    if not file_path.is_file():
        return False
    try:
        with file_path.open("rb") as handle:
            return handle.read(len(GGUF_MAGIC)) == GGUF_MAGIC
    except OSError:
        return False


def is_valid_gguf_file(file_path: Path, min_bytes: int = MIN_ONLINE_GGUF_BYTES) -> bool:
    """Return True iff `file_path` meets `min_bytes` and begins with the `GGUF` magic header."""
    if not file_path.is_file():
        return False
    try:
        required_bytes = max(len(GGUF_MAGIC), min_bytes)
        if file_path.stat().st_size < required_bytes:
            return False
    except OSError:
        return False
    return has_gguf_magic(file_path)


_SHARD_MANIFEST_VERSION: int = 1
_INITIAL_GGUF_HEADER_PROBE_BYTES: int = 16 * 1024 * 1024  # 16 MiB covers 10 MB fingerprint + header
_INITIAL_SPLIT_HEADER_PROBE_BYTES: int = 2 * 1024 * 1024  # 2 MiB for split parts 2..N
_MAX_GGUF_HEADER_PROBE_BYTES: int = 128 * 1024 * 1024
_CONTENT_RANGE_RE: re.Pattern[str] = re.compile(
    r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$",
    re.IGNORECASE,
)


def is_partial_gguf_download_enabled() -> bool:
    """Return True unless `SHARDAI_PARTIAL_GGUF_DOWNLOAD` is explicitly disabled."""
    return os.getenv("SHARDAI_PARTIAL_GGUF_DOWNLOAD", "true").strip().lower() != "false"


def shard_manifest_path(gguf_path: Path) -> Path:
    """Return the hidden sidecar manifest path tracking downloaded byte ranges of `gguf_path`."""
    return gguf_path.parent / f".{gguf_path.name}.shard.json"


def is_partial_gguf_shard(gguf_path: Path) -> bool:
    """Return True iff `gguf_path` has a partial-shard sidecar manifest on disk."""
    try:
        return shard_manifest_path(gguf_path).is_file()
    except OSError:
        return False


def is_complete_gguf_file(file_path: Path, min_bytes: int = MIN_ONLINE_GGUF_BYTES) -> bool:
    """Return True iff `file_path` is a valid GGUF binary with all bytes present (not partial)."""
    return is_valid_gguf_file(file_path, min_bytes=min_bytes) and not is_partial_gguf_shard(
        file_path
    )


def merge_byte_intervals(
    intervals: Sequence[tuple[int, int]],
    *,
    upper_bound: int | None = None,
    gap: int = 0,
) -> list[tuple[int, int]]:
    """Sort, clamp, and merge overlapping or adjacent `[start, end)` byte intervals."""
    normalized: list[tuple[int, int]] = []
    for raw_start, raw_end in intervals:
        s = max(0, int(raw_start))
        e = max(s, int(raw_end))
        if upper_bound is not None:
            s = min(s, int(upper_bound))
            e = min(e, int(upper_bound))
        if e > s:
            normalized.append((s, e))
    if not normalized:
        return []
    normalized.sort(key=lambda pair: (pair[0], pair[1]))
    safe_gap = max(0, int(gap))
    merged: list[tuple[int, int]] = [normalized[0]]
    for s, e in normalized[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + safe_gap:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def missing_byte_intervals(
    required: Sequence[tuple[int, int]],
    present: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return sorted disjoint `[start, end)` intervals in `required` not covered by `present`."""
    req = merge_byte_intervals(required)
    have = merge_byte_intervals(present)
    if not req:
        return []
    if not have:
        return req

    missing: list[tuple[int, int]] = []
    have_idx = 0
    have_len = len(have)
    for r_start, r_end in req:
        while have_idx < have_len and have[have_idx][1] <= r_start:
            have_idx += 1
        cursor = r_start
        scan = have_idx
        while scan < have_len and have[scan][0] < r_end:
            h_start, h_end = have[scan]
            if h_start > cursor:
                missing.append((cursor, min(r_end, h_start)))
            cursor = max(cursor, h_end)
            if cursor >= r_end:
                break
            scan += 1
        if cursor < r_end:
            missing.append((cursor, r_end))
    return missing


def sum_byte_intervals(intervals: Sequence[tuple[int, int]]) -> int:
    """Return total byte length across `[start, end)` intervals."""
    return sum(max(0, int(e) - int(s)) for s, e in intervals)


def _load_shard_manifest(
    gguf_path: Path,
) -> tuple[int, str | None, list[tuple[int, int]]] | None:
    """Load `(total_size, etag, intervals)` from `.{name}.shard.json`, or `None` if invalid."""
    m_path = shard_manifest_path(gguf_path)
    if not m_path.is_file():
        return None
    try:
        raw = json.loads(m_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("version") != _SHARD_MANIFEST_VERSION:
            return None
        total_size = int(raw.get("total_size", 0))
        if total_size <= 0:
            return None
        raw_etag = raw.get("etag")
        etag = raw_etag.strip() if isinstance(raw_etag, str) and raw_etag.strip() else None
        raw_intervals = raw.get("intervals", [])
        if not isinstance(raw_intervals, list):
            return None
        pairs: list[tuple[int, int]] = []
        for item in raw_intervals:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((int(item[0]), int(item[1])))
        merged = merge_byte_intervals(pairs, upper_bound=total_size, gap=0)
        return total_size, etag, merged
    except Exception:
        return None


def _save_shard_manifest(
    gguf_path: Path,
    *,
    total_size: int,
    etag: str | None,
    intervals: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Persist updated shard intervals or remove the manifest once `[0, total_size)` is complete."""
    merged = merge_byte_intervals(intervals, upper_bound=total_size, gap=0)
    m_path = shard_manifest_path(gguf_path)
    if total_size > 0 and merged == [(0, total_size)]:
        m_path.unlink(missing_ok=True)
        return merged

    m_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = m_path.with_suffix(m_path.suffix + ".tmp")
    payload = {
        "version": _SHARD_MANIFEST_VERSION,
        "total_size": int(total_size),
        "etag": etag,
        "intervals": [[s, e] for s, e in merged],
    }
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, m_path)
    return merged


def _parse_content_range(header_val: str | None) -> tuple[int, int, int | None] | None:
    """Parse HTTP `Content-Range: bytes start-end/total` into `(start, end, total)`."""
    if not header_val:
        return None
    match = _CONTENT_RANGE_RE.match(header_val.strip())
    if match is None:
        return None
    start_s, end_s, total_s = match.groups()
    start = int(start_s)
    end = int(end_s)
    total = None if total_s == "*" else int(total_s)
    if start < 0 or end < start:
        return None
    if total is not None and (total <= 0 or end >= total):
        return None
    return start, end, total


class _RemoteArtifactChangedError(RuntimeError):
    """Raised when upstream ETag/size changed between partial HTTP Range sessions."""


@dataclass(frozen=True, slots=True)
class _RangeFetchOutcome:
    """Result of a single HTTP `Range` request against a GGUF artifact URL."""

    supported: bool
    start: int = 0
    end_exclusive: int = 0
    total_size: int = 0
    etag: str | None = None


def parse_estimated_ram_gb(value: Any, default: float = 5.0) -> float:
    """Parse `estimated_ram_gb` defensively, falling back to `default` on malformed input."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return default
        try:
            parsed = float(cleaned)
        except ValueError:
            return default
    else:
        return default

    if not math.isfinite(parsed) or parsed <= 0.0:
        return default
    return max(0.1, parsed)


VALID_CATALOG_TASKS: frozenset[str] = frozenset({"text", "image", "video", "multimodal"})
VALID_CATALOG_MODALITIES: frozenset[str] = frozenset({"text", "vision", "audio", "multimodal"})


def sanitize_catalog_entry(entry: Any) -> dict[str, Any] | None:
    """Normalize a raw catalog dictionary, returning `None` when disabled or missing `repo_id`."""
    if not isinstance(entry, dict):
        return None
    if entry.get("enabled", True) is not True:
        return None

    raw_repo_id = entry.get("repo_id")
    if not isinstance(raw_repo_id, str) or not raw_repo_id.strip():
        return None
    repo_id = raw_repo_id.strip()

    raw_id = entry.get("id")
    entry_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else repo_id

    raw_name = entry.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else repo_id

    raw_filename = entry.get("filename")
    filename = raw_filename.strip() if isinstance(raw_filename, str) and raw_filename.strip() else None

    raw_mmproj = entry.get("mmproj_filename")
    mmproj_filename = (
        raw_mmproj.strip() if isinstance(raw_mmproj, str) and raw_mmproj.strip() else None
    )
    if (
        mmproj_filename is not None
        and filename is not None
        and Path(mmproj_filename).name.lower() == Path(filename).name.lower()
    ):
        mmproj_filename = None

    raw_task = entry.get("task")
    normalized_task = raw_task.strip().lower() if isinstance(raw_task, str) else ""
    task: str | None = normalized_task if normalized_task in VALID_CATALOG_TASKS else None

    repo_lower = f"{entry_id} {repo_id}".lower()
    if mmproj_filename is None and any(
        img_tok in repo_lower
        for img_tok in ("qwen-image", "qwen_image", "flux.", "flux-", "flux1", "flux2", "z-image")
    ):
        task = "image"
    elif mmproj_filename is None and any(
        vid_tok in repo_lower for vid_tok in ("wan2", "wan-2", "ti2v", "ltx-2", "ltx2", "cogvideo")
    ):
        task = "video"
    if task in ("image", "video"):
        mmproj_filename = None

    raw_modality = entry.get("modality")
    normalized_modality = (
        raw_modality.strip().lower() if isinstance(raw_modality, str) else ""
    )
    modality: str | None = (
        (
            normalized_modality
            if normalized_modality in VALID_CATALOG_MODALITIES and normalized_modality != "vision"
            else None
        )
        if task in ("image", "video")
        else (
            normalized_modality
            if normalized_modality in VALID_CATALOG_MODALITIES
            else ("vision" if mmproj_filename is not None else None)
        )
    )

    raw_category = entry.get("category")
    category: str | None = (
        "image-generation"
        if (task == "image" and (not isinstance(raw_category, str) or raw_category.strip().lower() == "vision"))
        else (
            raw_category.strip() if isinstance(raw_category, str) and raw_category.strip() else None
        )
    )

    return {
        "id": entry_id,
        "name": name,
        "repo_id": repo_id,
        "filename": filename,
        "mmproj_filename": mmproj_filename,
        "estimated_ram_gb": parse_estimated_ram_gb(entry.get("estimated_ram_gb"), default=5.0),
        "enabled": True,
        "task": task,
        "modality": modality,
        "category": category,
    }


def _upgrade_legacy_catalog_dict(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Upgrade unmodified pre-Unsloth or stale-size catalog entries; return None for retired 404 repos."""
    raw_id = str(entry.get("id") or "").strip()
    raw_repo = str(entry.get("repo_id") or "").strip()
    raw_name = str(entry.get("name") or "").strip()
    raw_cat = entry.get("category")
    norm_cat = raw_cat.strip().lower() if isinstance(raw_cat, str) and raw_cat.strip() else None

    if raw_repo == "bartowski/MiniMax-Text-01-GGUF" or raw_id == "minimax-01":
        if raw_repo in ("", "bartowski/MiniMax-Text-01-GGUF"):
            return None

    if raw_id == "qwen-image-2.1" and raw_repo in ("", "unsloth/Qwen-Image-2.1-GGUF"):
        return None

    # Preserve custom admin/test overrides (e.g. enabled=False, custom names, or custom categories)
    if entry.get("enabled", True) is not True or "override" in raw_name.lower():
        return entry

    legacy_pair = (raw_id, raw_repo)
    if legacy_pair in _LEGACY_PAIR_UPGRADES:
        expected_cats, replacement_id = _LEGACY_PAIR_UPGRADES[legacy_pair]
        if norm_cat in expected_cats:
            replacement = _DEFAULT_CATALOG_BY_ID.get(replacement_id)
            if replacement is not None:
                return dict(replacement)

    # Refresh legacy inflated sizes/filenames on unmodified existing Unsloth entries
    default_item = _DEFAULT_CATALOG_BY_ID.get(raw_id)
    if (
        default_item is not None
        and raw_repo == default_item["repo_id"]
        and raw_name == default_item["name"]
        and norm_cat in (None, str(default_item.get("category") or "").lower())
    ):
        raw_ram = entry.get("estimated_ram_gb")
        if raw_ram in _LEGACY_INFLATED_UNSLOTH_RAMS.get(raw_id, ()):
            return dict(default_item)

    return entry


def sanitize_catalog_entries(entries: Any) -> list[dict[str, Any]]:
    """Filter, upgrade legacy entries, deduplicate by `id`, and normalize a raw catalog sequence."""
    if not isinstance(entries, list):
        return []
    sanitized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw_entry in entries:
        if not isinstance(raw_entry, dict):
            continue
        upgraded = _upgrade_legacy_catalog_dict(raw_entry)
        if upgraded is None:
            continue
        cleaned = sanitize_catalog_entry(upgraded)
        if cleaned is not None and cleaned["id"] not in seen_ids:
            seen_ids.add(cleaned["id"])
            sanitized.append(cleaned)
    return sanitized


DEFAULT_CATALOG_MODELS: list[dict[str, Any]] = [
    # 1. Text & Chat (sorted by estimated RAM)
    {
        "id": "deepseek-r1-distill-llama-8b",
        "name": "DeepSeek-R1 Distill Llama 8B",
        "repo_id": "unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF",
        "filename": "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
        "estimated_ram_gb": 4.6,
        "enabled": True,
        "task": "text",
        "category": "llm",
    },
    {
        "id": "llama-3.1-8b",
        "name": "Llama 3.1 8B Instruct",
        "repo_id": "unsloth/Llama-3.1-8B-Instruct-GGUF",
        "filename": "Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "estimated_ram_gb": 4.6,
        "enabled": True,
        "task": "text",
        "category": "llm",
    },
    {
        "id": "nemotron-nano-8b",
        "name": "NVIDIA Nemotron Nano 8B",
        "repo_id": "unsloth/Llama-3.1-Nemotron-Nano-8B-v1-GGUF",
        "filename": "Llama-3.1-Nemotron-Nano-8B-v1-Q4_K_M.gguf",
        "estimated_ram_gb": 4.6,
        "enabled": True,
        "task": "text",
        "category": "llm",
    },
    {
        "id": "deepseek-r1-14b",
        "name": "DeepSeek-R1 Distill Qwen 14B",
        "repo_id": "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        "filename": "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        "estimated_ram_gb": 8.4,
        "enabled": True,
        "task": "text",
        "category": "llm",
    },
    {
        "id": "nemotron-3.5-lightning-30b-a3b",
        "name": "Nemotron 3.5 Lightning-30B-A3B",
        "repo_id": "unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
        "filename": "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf",
        "estimated_ram_gb": 23.5,
        "enabled": True,
        "task": "text",
        "category": "llm",
    },
    {
        "id": "deepseek-v4-flash-0731",
        "name": "DeepSeek V4-Flash-0731",
        "repo_id": "unsloth/DeepSeek-V4-Flash-0731-GGUF",
        "filename": "UD-IQ4_XS/DeepSeek-V4-Flash-0731-UD-IQ4_XS-00001-of-00004.gguf",
        "estimated_ram_gb": 127.3,
        "enabled": True,
        "task": "text",
        "category": "llm",
    },
    {
        "id": "deepseek-v4-pro-0813",
        "name": "DeepSeek V4-Pro-0813",
        "repo_id": "unsloth/DeepSeek-V4-Pro-0813-GGUF",
        "filename": "UD-Q4_K_XL/DeepSeek-V4-Pro-0813-UD-Q4_K_XL-00001-of-00020.gguf",
        "estimated_ram_gb": 791.3,
        "enabled": True,
        "task": "text",
        "category": "llm",
    },
    {
        "id": "qwen-3.8-2.4t-a95b",
        "name": "Qwen3.8-2.4T-A95B",
        "repo_id": "unsloth/Qwen3.8-2.4T-A95B-GGUF",
        "filename": "UD-IQ4_XS/Qwen3.8-2.4T-A95B-UD-IQ4_XS-00001-of-00029.gguf",
        "estimated_ram_gb": 1220.8,
        "enabled": True,
        "task": "text",
        "category": "llm",
    },
    # 2. Coding (sorted by estimated RAM)
    {
        "id": "qwen-2.5-coder-0.5b",
        "name": "Qwen 2.5 Coder 0.5B",
        "repo_id": "unsloth/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        "filename": "Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf",
        "estimated_ram_gb": 0.4,
        "enabled": True,
        "task": "text",
        "category": "coding",
    },
    {
        "id": "qwen-2.5-coder-7b",
        "name": "Qwen 2.5 Coder 7B",
        "repo_id": "unsloth/Qwen2.5-Coder-7B-Instruct-GGUF",
        "filename": "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        "estimated_ram_gb": 4.4,
        "enabled": True,
        "task": "text",
        "category": "coding",
    },
    {
        "id": "qwen-2.5-coder-32b",
        "name": "Qwen 2.5 Coder 32B",
        "repo_id": "unsloth/Qwen2.5-Coder-32B-Instruct-GGUF",
        "filename": "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
        "estimated_ram_gb": 18.5,
        "enabled": True,
        "task": "text",
        "category": "coding",
    },
    # 3. Vision & Multimodal (sorted by estimated RAM)
    {
        "id": "gemma-3-4b-vision",
        "name": "Gemma 3 4B Instruct (Multimodal)",
        "repo_id": "unsloth/gemma-3-4b-it-GGUF",
        "filename": "gemma-3-4b-it-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-F16.gguf",
        "modality": "vision",
        "estimated_ram_gb": 2.3,
        "enabled": True,
        "task": "multimodal",
        "category": "vision",
    },
    {
        "id": "qwen2.5-vl-7b",
        "name": "Qwen2.5-VL 7B Instruct (Vision/Video)",
        "repo_id": "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
        "filename": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-F16.gguf",
        "modality": "vision",
        "estimated_ram_gb": 4.4,
        "enabled": True,
        "task": "multimodal",
        "category": "vision",
    },
    {
        "id": "qwen3-vl-8b",
        "name": "Qwen3-VL 8B Instruct (Vision/Video)",
        "repo_id": "unsloth/Qwen3-VL-8B-Instruct-GGUF",
        "filename": "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-F16.gguf",
        "modality": "vision",
        "estimated_ram_gb": 4.7,
        "enabled": True,
        "task": "multimodal",
        "category": "vision",
    },
    {
        "id": "qwen-3.5-9b",
        "name": "Qwen 3.5 9B (Multimodal)",
        "repo_id": "unsloth/Qwen3.5-9B-GGUF",
        "filename": "Qwen3.5-9B-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-F16.gguf",
        "modality": "vision",
        "estimated_ram_gb": 5.3,
        "enabled": True,
        "task": "multimodal",
        "category": "llm",
    },
    {
        "id": "glm-4.6v-flash",
        "name": "GLM-4.6V Flash 9B (Multimodal)",
        "repo_id": "unsloth/GLM-4.6V-Flash-GGUF",
        "filename": "GLM-4.6V-Flash-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-F16.gguf",
        "modality": "vision",
        "estimated_ram_gb": 5.7,
        "enabled": True,
        "task": "multimodal",
        "category": "llm",
    },
    {
        "id": "gemma-3-12b-vision",
        "name": "Gemma 3 12B Instruct (Multimodal)",
        "repo_id": "unsloth/gemma-3-12b-it-GGUF",
        "filename": "gemma-3-12b-it-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-F16.gguf",
        "modality": "vision",
        "estimated_ram_gb": 6.8,
        "enabled": True,
        "task": "multimodal",
        "category": "vision",
    },
    {
        "id": "muse-glimmer-30b",
        "name": "Muse Glimmer-30B",
        "repo_id": "unsloth/Muse-Glimmer-30B-GGUF",
        "filename": "Muse-Glimmer-30B-UD-Q4_K_XL.gguf",
        "mmproj_filename": "mmproj-Muse-Glimmer-30B-Q8_0.gguf",
        "modality": "vision",
        "estimated_ram_gb": 14.8,
        "enabled": True,
        "task": "multimodal",
        "category": "llm",
    },
    {
        "id": "qwen-3.8-27b",
        "name": "Qwen3.8-27B",
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "filename": "Qwen3.8-27B-UD-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-F16.gguf",
        "modality": "vision",
        "estimated_ram_gb": 15.4,
        "enabled": True,
        "task": "multimodal",
        "category": "llm",
    },
    {
        "id": "minimax-h3",
        "name": "MiniMax H3 (Omni-Modal Image & Video)",
        "repo_id": "unsloth/MiniMax-H3-GGUF",
        "filename": "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "modality": "vision",
        "estimated_ram_gb": 17.0,
        "enabled": True,
        "task": "multimodal",
        "category": "vision",
    },
    {
        "id": "deepseek-v4.1-flash",
        "name": "DeepSeek V4.1 Flash",
        "repo_id": "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        "filename": "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf",
        "mmproj_filename": "mmproj-F16.gguf",
        "modality": "vision",
        "estimated_ram_gb": 466.3,
        "enabled": True,
        "task": "multimodal",
        "category": "llm",
    },
    # 4. Text to Image (sorted by estimated RAM)
    {
        "id": "flux-2-klein-4b",
        "name": "FLUX.2 Klein 4B (Fast Image)",
        "repo_id": "unsloth/FLUX.2-klein-4B-GGUF",
        "filename": "flux-2-klein-4b-Q4_K_M.gguf",
        "estimated_ram_gb": 2.4,
        "enabled": True,
        "task": "image",
        "category": "image-generation",
    },
    {
        "id": "flux-1-schnell",
        "name": "FLUX.1 Schnell",
        "repo_id": "unsloth/FLUX.1-schnell-GGUF",
        "filename": "flux1-schnell-Q4_K_M.gguf",
        "estimated_ram_gb": 6.9,
        "enabled": True,
        "task": "image",
        "category": "image-generation",
    },
    # 5. Text to Video (sorted by estimated RAM)
    {
        "id": "wan-2.2-ti2v-5b",
        "name": "Wan 2.2 TI2V 5B (Text/Image to Video)",
        "repo_id": "unsloth/Wan2.2-TI2V-5B-GGUF",
        "filename": "Wan2.2-TI2V-5B-Q4_K_M.gguf",
        "estimated_ram_gb": 3.2,
        "enabled": True,
        "task": "video",
        "category": "video-generation",
    },
    {
        "id": "ltx-2.3-22b",
        "name": "LTX-2.3 Distilled (Video Generation)",
        "repo_id": "unsloth/LTX-2.3-GGUF",
        "filename": "distilled-1.1/ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf",
        "estimated_ram_gb": 13.2,
        "enabled": True,
        "task": "video",
        "category": "video-generation",
    },
]

_DEFAULT_CATALOG_BY_ID: dict[str, dict[str, Any]] = {
    str(item["id"]): item for item in DEFAULT_CATALOG_MODELS
}

_LEGACY_PAIR_UPGRADES: dict[tuple[str, str], tuple[tuple[str | None, ...], str]] = {
    ("deepseek-r1-distill-llama-8b", "bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF"): (
        (None, "llm"),
        "deepseek-r1-distill-llama-8b",
    ),
    ("deepseek-r1-14b", "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF"): (
        (None, "llm"),
        "deepseek-r1-14b",
    ),
    ("qwen-2.5-coder-0.5b", "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF"): (
        (None, "coding"),
        "qwen-2.5-coder-0.5b",
    ),
    ("qwen-2.5-coder-7b", "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"): (
        (None, "coding"),
        "qwen-2.5-coder-7b",
    ),
    ("qwen-2.5-coder-32b", "Qwen/Qwen2.5-Coder-32B-Instruct-GGUF"): (
        (None, "coding"),
        "qwen-2.5-coder-32b",
    ),
    ("llama-3.1-8b", "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF"): (
        (None, "llm"),
        "llama-3.1-8b",
    ),
    ("gemma-2-9b", "bartowski/gemma-2-9b-it-GGUF"): (
        (None, "llm"),
        "gemma-3-4b-vision",
    ),
    ("glm-4-9b", "bartowski/glm-4-9b-chat-GGUF"): (
        (None, "llm"),
        "glm-4.6v-flash",
    ),
    ("nemotron-8b", "bartowski/Mistral-NeMo-Minitron-8B-Instruct-GGUF"): (
        (None, "llm"),
        "nemotron-nano-8b",
    ),
    ("flux-1-schnell", "city96/FLUX.1-schnell-gguf"): (
        (None, "image-generation"),
        "flux-1-schnell",
    ),
    ("sd-3.5-medium", "city96/SD3.5M-gguf"): (
        (None, "image-generation"),
        "flux-2-klein-4b",
    ),
    ("wan-2.1-t2v-1.4b", "city96/Wan2.1-T2V-1.4B-gguf"): (
        (None, "video-generation"),
        "wan-2.2-ti2v-5b",
    ),
    ("cogvideox-2b", "city96/CogVideoX-2b-gguf"): (
        (None, "video-generation"),
        "ltx-2.3-22b",
    ),
    ("qwen2.5-vl-7b", "bartowski/Qwen2.5-VL-7B-Instruct-GGUF"): (
        (None, "vision"),
        "qwen2.5-vl-7b",
    ),
    ("gemma-3-12b-vision", "bartowski/google_gemma-3-12b-it-GGUF"): (
        (None, "vision"),
        "gemma-3-12b-vision",
    ),
    ("minicpm-v-2.6", "openbmb/MiniCPM-V-2_6-gguf"): (
        (None, "vision"),
        "qwen3-vl-8b",
    ),
}

_LEGACY_INFLATED_UNSLOTH_RAMS: dict[str, tuple[float, ...]] = {
    "deepseek-v4.1-flash": (470.0,),
    "qwen-3.8-27b": (18.0,),
    "deepseek-v4-pro-0813": (795.0,),
    "nemotron-3.5-lightning-30b-a3b": (24.5,),
    "qwen-3.8-2.4t-a95b": (1225.0,),
    "muse-glimmer-30b": (17.0,),
    "deepseek-v4-flash-0731": (146.0,),
    "minimax-h3": (18.0,),
}


def get_shardai_home() -> Path:
    """Return the per-user ShardAi data directory (`~/.shardai` or `SHARDAI_HOME_DIR`)."""
    override = os.getenv("SHARDAI_HOME_DIR", "").strip()
    base = Path(override).expanduser() if override else (Path.home() / ".shardai")
    return base.resolve()


def resolve_default_cache_dir(shardai_home: Path | None = None) -> Path:
    """Resolve a persistent, writable default directory for cached model weights.

    Precedence:
    1. Explicit `SHARDAI_CACHE_DIR` environment override.
    2. Frozen PyInstaller executables (`<shardai_home>/cache_models`) to avoid ephemeral `_MEI` dirs.
    3. Repository `core-engine/cache_models` when writable during local development/tests.
    4. Linux `$XDG_CACHE_HOME/shardai/cache_models` or `<shardai_home>/cache_models` fallback.
    """
    env_cache = os.getenv("SHARDAI_CACHE_DIR", "").strip()
    if env_cache:
        return Path(env_cache).expanduser().resolve()

    resolved_home = shardai_home if shardai_home is not None else get_shardai_home()
    if getattr(sys, "frozen", False):
        return (resolved_home / "cache_models").resolve()

    source_cache = (Path(__file__).resolve().parent.parent / "cache_models").resolve()
    try:
        source_cache.mkdir(parents=True, exist_ok=True)
        if os.access(source_cache, os.W_OK):
            return source_cache
    except OSError:
        pass

    if platform.system() == "Linux":
        xdg_cache = os.getenv("XDG_CACHE_HOME", "").strip()
        if xdg_cache:
            return (Path(xdg_cache).expanduser() / "shardai" / "cache_models").resolve()

    return (resolved_home / "cache_models").resolve()


def _feed_file_prefix(
    file_path: Path,
    max_bytes: int,
    update: Callable[[bytes], None],
) -> None:
    """Stream up to `max_bytes` from `file_path` into `update` using bounded chunks."""
    remaining = max(0, max_bytes)
    if remaining == 0:
        return
    with file_path.open("rb") as handle:
        while remaining > 0:
            chunk = handle.read(min(remaining, FINGERPRINT_CHUNK_BYTES))
            if not chunk:
                break
            update(chunk)
            remaining -= len(chunk)


def resolve_split_gguf_part_paths(model_path: Path) -> tuple[list[Path], bool]:
    """Resolve ordered sibling split GGUF paths for `model_path` and whether it is a split set."""
    if model_path.is_dir():
        return [model_path], False
    part_names = expand_split_gguf_filenames(model_path.name)
    if len(part_names) <= 1:
        return [model_path], False
    return [model_path.parent / part_name for part_name in part_names], True


def compute_model_fingerprint(
    model_path: Path,
    approved_roots: Sequence[Path] | None = None,
) -> str:
    """Compute a fast SHA-256 fingerprint from the first 10 MB + total size of a model artifact."""
    normalized_roots: tuple[Path, ...] | None = (
        tuple(root.expanduser().resolve() for root in approved_roots)
        if approved_roots is not None
        else None
    )
    target_path = model_path
    if normalized_roots is not None:
        target_path = model_path.expanduser().resolve()
        if not any(target_path.is_relative_to(root) for root in normalized_roots):
            raise PermissionError(
                "Rejected model path outside approved model directories."
            )

    hasher = hashlib.sha256()
    if target_path.is_file():
        part_paths, is_split = resolve_split_gguf_part_paths(target_path)
        if is_split:
            manifest_entries: list[str] = []
            resolved_parts: list[Path] = []
            for part_path in part_paths:
                if normalized_roots is not None:
                    canonical_part = part_path.resolve()
                    if not any(
                        canonical_part.is_relative_to(root) for root in normalized_roots
                    ):
                        raise PermissionError(
                            "Rejected split local model part outside approved model directories."
                        )
                    candidate_part = canonical_part
                else:
                    candidate_part = part_path
                resolved_parts.append(candidate_part)
                if candidate_part.is_file():
                    manifest_entries.append(
                        f"{part_path.name}:{candidate_part.stat().st_size}"
                    )
                else:
                    manifest_entries.append(f"{part_path.name}:missing")
            manifest = "|".join(manifest_entries)
            hasher.update(f"split_gguf:{manifest}:".encode("utf-8"))
            if resolved_parts[0].is_file():
                _feed_file_prefix(
                    resolved_parts[0], FINGERPRINT_HEAD_BYTES, hasher.update
                )
            return hasher.hexdigest()

        total_size = target_path.stat().st_size
        hasher.update(f"file:{total_size}:".encode("utf-8"))
        _feed_file_prefix(target_path, FINGERPRINT_HEAD_BYTES, hasher.update)
        return hasher.hexdigest()

    if target_path.is_dir():
        raw_entries = sorted(
            p for p in target_path.iterdir() if not p.name.startswith(".")
        )
        weight_files: list[Path] = []
        for entry in raw_entries:
            if normalized_roots is not None:
                canonical_entry = entry.resolve()
                if not any(
                    canonical_entry.is_relative_to(root) for root in normalized_roots
                ):
                    raise PermissionError(
                        "Rejected model directory entry outside approved model directories."
                    )
                if canonical_entry.is_file():
                    weight_files.append(entry)
            elif entry.is_file():
                weight_files.append(entry)

        manifest = "|".join(f"{p.name}:{p.stat().st_size}" for p in weight_files)
        hasher.update(f"dir:{manifest}:".encode("utf-8"))
        for p in weight_files:
            if p.suffix.lower() in (".safetensors", ".gguf") or p.name in (
                "config.json",
                "model_index.json",
            ):
                _feed_file_prefix(
                    p,
                    min(FINGERPRINT_HEAD_BYTES, FINGERPRINT_CHUNK_BYTES),
                    hasher.update,
                )
                break
        return hasher.hexdigest()

    raise FileNotFoundError(
        f"Cannot compute model_fingerprint; path not found: {model_path}"
    )


async def compute_model_fingerprint_async(
    model_path: Path,
    approved_roots: Sequence[Path] | None = None,
) -> str:
    """Offload `compute_model_fingerprint` to a worker thread to avoid blocking the event loop."""
    if approved_roots is None:
        return await asyncio.to_thread(compute_model_fingerprint, model_path)
    return await asyncio.to_thread(
        compute_model_fingerprint,
        model_path,
        approved_roots=approved_roots,
    )


_SPLIT_GGUF_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$", re.IGNORECASE)
MAX_SPLIT_GGUF_PARTS: int = 1024


def expand_split_gguf_filenames(filename: str) -> list[str]:
    """Expand a split GGUF filename (`*-00001-of-0000N.gguf`) into all ordered part filenames."""
    cleaned = filename.strip()
    if not cleaned:
        return [filename]
    match = _SPLIT_GGUF_RE.match(cleaned)
    if match is None:
        return [cleaned]
    prefix, raw_idx, raw_total, ext = match.groups()
    part_idx = int(raw_idx)
    total_parts = int(raw_total)
    if (
        total_parts < 2
        or total_parts > MAX_SPLIT_GGUF_PARTS
        or part_idx < 1
        or part_idx > total_parts
    ):
        return [cleaned]
    return [
        f"{prefix}-{idx:05d}-of-{total_parts:05d}{ext}"
        for idx in range(1, total_parts + 1)
    ]


def select_best_gguf_filename(repo_files: list[str]) -> str | None:
    """Pick the best `.gguf` file from a Hugging Face repo, prioritizing Unsloth UD-Q4 / `Q4_K_M`."""
    gguf_files = [
        f
        for f in repo_files
        if f.lower().endswith(".gguf") and not f.lower().endswith(".gguf.part")
    ]
    if not gguf_files:
        return None

    def _is_auxiliary_gguf(path_str: str) -> bool:
        base_name = Path(path_str).name.lower()
        return (
            "mmproj" in base_name
            or "imatrix" in base_name
            or base_name.startswith(("mtp-", "dspark-", "dflash-"))
        )

    main_candidates = [f for f in gguf_files if not _is_auxiliary_gguf(f)]
    pool = main_candidates or gguf_files

    primary_parts = [
        f
        for f in pool
        if not (
            (m := _SPLIT_GGUF_RE.match(f)) is not None
            and int(m.group(3)) >= 2
            and int(m.group(2)) != 1
        )
    ]
    if primary_parts:
        pool = primary_parts

    quant_ranks: tuple[str, ...] = (
        "ud-q4_k_m",
        "q4_k_m",
        "ud-q4_k_xl",
        "ud-iq4_xs",
        "q4_k_s",
        "q4_k",
        "q5_k_m",
        "q4_0",
        "q5_k_s",
        "q6_k",
        "q8_0",
    )

    def _score(filename: str) -> tuple[int, int, int, str]:
        lowered = filename.lower()
        split_match = _SPLIT_GGUF_RE.match(filename)
        split_penalty = 1 if split_match is not None else 0
        split_part_num = int(split_match.group(2)) if split_match is not None else 0
        quant_rank = len(quant_ranks)
        for idx, token in enumerate(quant_ranks):
            if token in lowered:
                quant_rank = idx
                break
        return (quant_rank, split_penalty, split_part_num, filename)

    return min(pool, key=_score)


def select_best_mmproj_filename(repo_files: list[str]) -> str | None:
    """Pick the best multimodal projector (`*mmproj*.gguf`) file from a Hugging Face repo."""
    mmproj_files = [
        f
        for f in repo_files
        if f.lower().endswith(".gguf")
        and not f.lower().endswith(".gguf.part")
        and "mmproj" in Path(f).name.lower()
    ]
    if not mmproj_files:
        return None

    precision_ranks: tuple[str, ...] = ("f16", "bf16", "q8_0", "f32")

    def _score(filename: str) -> tuple[int, str]:
        lowered = Path(filename).name.lower()
        rank = len(precision_ranks)
        for idx, token in enumerate(precision_ranks):
            if re.search(rf"(?:^|[^a-z0-9]){re.escape(token)}(?:[^a-z0-9]|$)", lowered):
                rank = idx
                break
        return (rank, filename)

    return min(mmproj_files, key=_score)


def _read_gguf_header_safe(gguf_path: Path) -> Any | None:
    """Parse GGUF header metadata when readable, returning `None` on minimal stubs or errors."""
    try:
        from models.gguf_shard_loader import read_gguf_header_and_tensors

        return read_gguf_header_and_tensors(gguf_path)
    except Exception:
        return None


def _as_positive_gguf_int(val: Any) -> int | None:
    """Return `int(val)` when `val` is a non-boolean positive integer, else None."""
    if not isinstance(val, bool) and isinstance(val, int) and val > 0:
        return int(val)
    return None


def _read_gguf_llm_embedding_length(gguf_path: Path) -> int | None:
    """Read `<arch>.embedding_length` from a local LLM GGUF header when readable."""
    index = _read_gguf_header_safe(gguf_path)
    if index is None:
        return None
    arch = str(index.metadata.get("general.architecture") or "").strip().lower()
    if arch:
        direct = _as_positive_gguf_int(index.metadata.get(f"{arch}.embedding_length"))
        if direct is not None:
            return direct
    for key, val in index.metadata.items():
        if key.endswith(".embedding_length") and not key.startswith("clip."):
            parsed = _as_positive_gguf_int(val)
            if parsed is not None:
                return parsed
    return None


def _read_gguf_mmproj_projection_dim(mmproj_path: Path) -> int | None:
    """Read `clip.vision.projection_dim` (or `*.projection_dim`) from an mmproj GGUF header."""
    index = _read_gguf_header_safe(mmproj_path)
    if index is None:
        return None
    direct = _as_positive_gguf_int(index.metadata.get("clip.vision.projection_dim"))
    if direct is not None:
        return direct
    for key, val in index.metadata.items():
        if key.endswith(".projection_dim"):
            parsed = _as_positive_gguf_int(val)
            if parsed is not None:
                return parsed
    return None


def _is_vision_repo_hint(repo_id: str) -> bool:
    """Return True when a custom Hugging Face repo ID appears to host a vision/multimodal model."""
    lowered = repo_id.strip().lower()
    markers: tuple[str, ...] = (
        "-vl",
        "_vl",
        "llava",
        "vision",
        "minicpm-v",
        "pixtral",
        "internvl",
        "gemma-3",
        "gemma3",
    )
    return any(marker in lowered for marker in markers)


def _list_hf_repo_files(repo_id: str) -> list[str]:
    """List files in a Hugging Face repo via `HfApi().list_repo_files(repo_id)`."""
    if HfApi is not None:
        return list(HfApi().list_repo_files(repo_id=repo_id))
    if list_repo_files is not None:
        return list(list_repo_files(repo_id=repo_id))
    raise RuntimeError("`huggingface_hub` is not installed.")


@dataclass(frozen=True, slots=True)
class DownloadedModelArtifacts:
    """Resolved local paths for a primary model artifact and optional vision mmproj GGUF."""

    model_path: Path
    mmproj_path: Path | None = None


@dataclass(frozen=True, slots=True)
class DownloadProgressEvent:
    """Progress snapshot pushed to the React UI via Server-Sent Events (SSE)."""

    model_id: str
    status: str  # "checking" | "downloading" | "cached" | "completed" | "error"
    progress_percent: float
    downloaded_bytes: int = 0
    total_bytes: int = 0
    local_path: str | None = None
    message: str = ""
    mmproj_path: str | None = None


class _HfTqdmProgressBridge:
    """Custom `tqdm_class` hook passed to `hf_hub_download` to capture byte-level progress."""

    def __init__(
        self,
        *args: Any,  # Untyped args forwarded by huggingface_hub tqdm callback
        on_progress: Callable[[int, int], None] | None = None,
        **kwargs: Any,  # Untyped kwargs forwarded by huggingface_hub tqdm callback
    ) -> None:
        self.total: int = int(kwargs.get("total") or 0)
        self.n: int = int(kwargs.get("initial") or 0)
        self.transfer_n: int = self.n
        self._reported_n: int = self.n
        self.desc: str = str(kwargs.get("desc") or "")
        self.postfix: str = str(kwargs.get("postfix") or "")
        self.disable: bool = bool(kwargs.get("disable", False))
        self.pos: int = int(kwargs.get("position") or 0)
        self._failed: bool = False
        self._on_progress: Callable[[int, int], None] | None = on_progress
        if self._on_progress is not None and self.total > 0:
            self._emit_progress()

    @classmethod
    def with_callback(
        cls,
        on_progress: Callable[[int, int], None],
    ) -> type["_HfTqdmProgressBridge"]:
        """Return a `tqdm_class` subclass with `on_progress` bound at class level."""

        class _BoundHfTqdmProgressBridge(_HfTqdmProgressBridge):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs.setdefault("on_progress", on_progress)
                super().__init__(*args, **kwargs)

        return _BoundHfTqdmProgressBridge

    def _emit_progress(self) -> None:
        if self._on_progress is None:
            return
        total = int(self.total or 0)
        best_n = max(self.n, self.transfer_n)
        if total > 0:
            best_n = min(best_n, total)
        self._reported_n = max(self._reported_n, best_n)
        self._on_progress(self._reported_n, total)

    def update(self, n: int | float | None = 1) -> None:
        delta = int(n or 0)
        self.n = max(0, self.n + delta)
        if delta < 0:
            self._reported_n = min(self._reported_n, self.n)
        self._emit_progress()

    def update_transfer(self, n: int | float | None = 1) -> None:
        delta = int(n or 0)
        self.transfer_n = max(0, self.transfer_n + delta)
        if delta < 0:
            self._reported_n = min(self._reported_n, max(self.n, self.transfer_n))
        self._emit_progress()

    def refresh(self, *args: Any, **kwargs: Any) -> None:
        self._emit_progress()

    def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
        self.postfix = s
        if refresh:
            self.refresh()

    def set_transfer_postfix_str(self, s: str = "", refresh: bool = True) -> None:
        self.postfix = s
        if refresh:
            self.refresh()

    def set_postfix(
        self,
        ordered_dict: Any = None,
        refresh: bool = True,
        **kwargs: Any,
    ) -> None:
        if ordered_dict is not None:
            self.postfix = str(ordered_dict)
        elif kwargs:
            self.postfix = ", ".join(f"{k}={v}" for k, v in kwargs.items())
        if refresh:
            self.refresh()

    def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
        if desc is not None:
            self.desc = desc
        if refresh:
            self.refresh()

    def set_description_str(self, desc: str | None = None, refresh: bool = True) -> None:
        if desc is not None:
            self.desc = desc
        if refresh:
            self.refresh()

    def clear(self, *args: Any, **kwargs: Any) -> None:
        pass

    def display(self, *args: Any, **kwargs: Any) -> None:
        pass

    def reset(self, total: int | None = None) -> None:
        self.n = 0
        self.transfer_n = 0
        self._reported_n = 0
        if total is not None:
            self.total = int(total)

    @property
    def format_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "total": self.total,
            "rate": None,
            "elapsed": 0.0,
        }

    def close(self) -> None:
        total = int(self.total or 0)
        if not self._failed and self._on_progress is not None and total > 0:
            self._reported_n = total
            self._on_progress(total, total)

    def __enter__(self) -> "_HfTqdmProgressBridge":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is not None:
            self._failed = True
        self.close()


def normalize_hf_repo_id(model_id: str) -> str:
    """Normalize a Hugging Face repo ID or full URL into `owner/repo` format."""
    cleaned: str = model_id.strip()
    if cleaned.startswith("https://huggingface.co/") or cleaned.startswith(
        "http://huggingface.co/"
    ):
        lowered = cleaned.lower()
        if "/resolve/" not in lowered and "/blob/" not in lowered and not lowered.endswith(".gguf"):
            parts = cleaned.split("huggingface.co/", 1)[1].strip("/").split("/")
            if len(parts) >= 2:
                return f"{parts[0]}/{parts[1]}"
    return cleaned


def filter_required_safetensors_files(
    weight_map: dict[str, str],
    shard_layer_start: int,
    shard_layer_end: int,
    total_layers: int,
    tie_word_embeddings: bool = False,
) -> list[str]:
    """Select only the `.safetensors` filenames required for `[shard_layer_start..shard_layer_end]`."""
    is_head: bool = shard_layer_start == 0
    is_tail: bool = shard_layer_end >= (total_layers - 1)
    layer_prefixes: tuple[str, ...] = tuple(
        f"model.layers.{idx}."
        for idx in range(shard_layer_start, shard_layer_end + 1)
    )

    selected_files: set[str] = set()
    for tensor_name, shard_file in weight_map.items():
        if tensor_name.startswith(layer_prefixes):
            selected_files.add(shard_file)
        elif tensor_name.startswith("model.rotary_emb."):
            selected_files.add(shard_file)
        elif is_head and (
            tensor_name.startswith("model.embed_tokens.")
            or (tie_word_embeddings and tensor_name.startswith("lm_head."))
        ):
            selected_files.add(shard_file)
        elif is_tail and (
            tensor_name.startswith("model.norm.")
            or tensor_name.startswith("lm_head.")
            or (tie_word_embeddings and tensor_name.startswith("model.embed_tokens."))
        ):
            selected_files.add(shard_file)

    return sorted(selected_files)


def read_hf_config_summary(model_dir: Path) -> tuple[int, bool]:
    """Read `(num_hidden_layers, tie_word_embeddings)` from a cached `config.json`."""
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return 32, False
    data = json.loads(config_path.read_text(encoding="utf-8"))
    num_layers = int(data.get("num_hidden_layers") or 32)
    tie_embeddings = bool(data.get("tie_word_embeddings", False))
    return num_layers, tie_embeddings


class ModelDownloader:
    """Manages local `.safetensors` / `.gguf` cache resolution, multi-source downloads, and catalog cache."""

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        models_dir: Path | str | None = None,
        catalog_cache_path: Path | str | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
        allowed_local_dirs: list[Path | str] | None = None,
    ) -> None:
        self.shardai_home: Path = get_shardai_home()
        default_dir = resolve_default_cache_dir(self.shardai_home)
        self.cache_dir: Path = Path(cache_dir).resolve() if cache_dir else default_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir: Path = (
            Path(models_dir).resolve()
            if models_dir
            else (self.shardai_home / "models").resolve()
        )
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.catalog_cache_path: Path = (
            Path(catalog_cache_path).resolve()
            if catalog_cache_path
            else (self.shardai_home / "models_cache.json").resolve()
        )
        self.hf_shards_dir: Path = (self.cache_dir / "hf_shards").resolve()
        self.hf_shards_dir.mkdir(parents=True, exist_ok=True)
        self._http_transport: httpx.AsyncBaseTransport | None = http_transport
        self._extra_allowed_local_dirs: list[Path] = [
            Path(p).expanduser().resolve() for p in (allowed_local_dirs or [])
        ]
        self._lan_seed_peers: list[str] = []
        self._lan_seed_token: str = ""
        self._subscribers: list[asyncio.Queue[DownloadProgressEvent]] = []
        self._latest_event: dict[str, DownloadProgressEvent] = {}
        self._resolved_mmproj_paths: dict[str, Path | None] = {}

    def configure_lan_seed_peers(
        self,
        peer_urls: Sequence[str],
        room_auth_token: str,
    ) -> None:
        """Configure authenticated LAN peer base URLs for local seed pre-fetching."""
        self._lan_seed_peers = [u.strip().rstrip("/") for u in peer_urls if u and u.strip()]
        self._lan_seed_token = room_auth_token.strip()

    def get_resolved_mmproj_path(self, model_id: str) -> Path | None:
        """Return the cached/downloaded mmproj GGUF path resolved for `model_id`, if any."""
        cleaned = model_id.strip()
        if not cleaned:
            return None
        if cleaned in self._resolved_mmproj_paths:
            return self._resolved_mmproj_paths[cleaned]
        normalized = normalize_hf_repo_id(cleaned)
        return self._resolved_mmproj_paths.get(normalized)

    def get_approved_local_roots(self) -> list[Path]:
        """Return canonical directories permitted for local model file/directory loading."""
        roots: list[Path] = [
            self.models_dir,
            self.cache_dir,
            *self._extra_allowed_local_dirs,
        ]
        env_dirs = os.getenv("SHARDAI_ALLOWED_MODEL_DIRS", "").strip()
        if env_dirs:
            for raw_dir in env_dirs.split(os.pathsep):
                cleaned = raw_dir.strip()
                if cleaned:
                    roots.append(Path(cleaned).expanduser().resolve())
        unique_roots: list[Path] = []
        for root in roots:
            if root not in unique_roots:
                unique_roots.append(root)
        return unique_roots

    def resolve_safe_local_model_path(self, raw_path: str) -> Path:
        """Validate canonical containment within approved roots and `.gguf`/HF directory format."""
        cleaned = raw_path.strip()
        if not cleaned or "\x00" in cleaned:
            raise ValueError("Local model path cannot be empty or contain NUL bytes.")

        resolved = Path(cleaned).expanduser().resolve()
        approved_roots = self.get_approved_local_roots()
        if not any(resolved.is_relative_to(root) for root in approved_roots):
            raise PermissionError(
                "Rejected local model path outside approved model directories."
            )

        if resolved.is_dir():
            has_hf_or_diffusers_cfg = (resolved / "config.json").is_file() or (
                resolved / "model_index.json"
            ).is_file()
            has_valid_gguf = any(
                has_gguf_magic(p) for p in sorted(resolved.glob("*.gguf")) if p.is_file()
            )
            if not has_hf_or_diffusers_cfg and not has_valid_gguf:
                raise FileNotFoundError(
                    f"Local model directory missing config.json, model_index.json, or .gguf file: {resolved}"
                )
            return resolved

        if not resolved.is_file():
            raise FileNotFoundError(f"Local .gguf model file not found: {resolved}")
        if resolved.suffix.lower() != ".gguf":
            raise ValueError(f"Expected a .gguf model file, got: {resolved.name}")
        if not has_gguf_magic(resolved):
            raise ValueError(
                f"Local model file '{resolved.name}' is not a valid GGUF binary "
                "(missing 4-byte GGUF magic header)."
            )

        part_paths, is_split = resolve_split_gguf_part_paths(resolved)
        if not is_split:
            return resolved

        for part_path in part_paths:
            canonical_part = part_path.resolve()
            if not any(canonical_part.is_relative_to(root) for root in approved_roots):
                raise PermissionError(
                    "Rejected split local model part outside approved model directories."
                )
            if not canonical_part.is_file():
                raise FileNotFoundError(f"Missing split GGUF part: {part_path.name}")
            if not has_gguf_magic(canonical_part):
                raise ValueError(
                    f"Split local model part '{part_path.name}' is not a valid GGUF binary "
                    "(missing 4-byte GGUF magic header)."
                )

        return part_paths[0].resolve()

    def save_catalog_cache(self, models: list[dict[str, Any]]) -> None:
        """Persist synchronized online model catalog to `~/.shardai/models_cache.json`."""
        self.catalog_cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": int(time.time()),
            "models": models,
        }
        tmp_path = self.catalog_cache_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.catalog_cache_path)

    def load_catalog_cache(self) -> list[dict[str, Any]]:
        """Read cached model catalog from `~/.shardai/models_cache.json`, or empty list."""
        if not self.catalog_cache_path.is_file():
            return []
        try:
            raw = json.loads(self.catalog_cache_path.read_text(encoding="utf-8"))
            items = raw.get("models", []) if isinstance(raw, dict) else raw
            return sanitize_catalog_entries(items)
        except Exception as exc:
            logger.warning("Failed to read models cache %s: %s", self.catalog_cache_path, exc)
            return []

    def lookup_catalog_entry(self, model_id: str) -> dict[str, Any] | None:
        """Match a catalog `id` or `repo_id` from `~/.shardai/models_cache.json` or fallback defaults."""
        cleaned = model_id.strip()
        if not cleaned:
            return None
        normalized = normalize_hf_repo_id(cleaned)
        for entry in [*self.load_catalog_cache(), *DEFAULT_CATALOG_MODELS]:
            if entry.get("id") in (cleaned, normalized) or entry.get("repo_id") in (
                cleaned,
                normalized,
            ):
                return entry
        return None

    def subscribe(self) -> asyncio.Queue[DownloadProgressEvent]:
        """Register an SSE consumer queue to receive live download progress events."""
        queue: asyncio.Queue[DownloadProgressEvent] = asyncio.Queue()
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[DownloadProgressEvent]) -> None:
        """Remove an SSE consumer queue on disconnect."""
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    def _broadcast(self, event: DownloadProgressEvent) -> None:
        """Push a progress update to all active SSE subscribers."""
        self._latest_event[event.model_id] = event
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass

    def resolve_safe_model_dir(self, model_id: str) -> tuple[str, Path]:
        """Validate and resolve a canonical directory for Hugging Face Safetensors shards."""
        cleaned_id: str = model_id.strip()
        if not cleaned_id:
            raise ValueError("model_id cannot be empty.")

        local_candidate = Path(cleaned_id)
        if local_candidate.is_dir() and (local_candidate / "config.json").is_file():
            resolved_local = self.resolve_safe_local_model_path(cleaned_id)
            return cleaned_id, resolved_local

        repo_id: str = normalize_hf_repo_id(cleaned_id)
        safe_slug: str = re.sub(r"[^A-Za-z0-9._-]+", "_", repo_id).strip("_")
        if not safe_slug:
            raise ValueError(f"Invalid model identifier: '{model_id}'")

        target_dir: Path = (self.hf_shards_dir / safe_slug).resolve()
        if not target_dir.is_relative_to(self.cache_dir):
            raise PermissionError("Rejected model directory outside designated cache directory.")
        return repo_id, target_dir

    def is_pytorch_model_cached(self, model_id: str) -> tuple[bool, Path]:
        """Check whether `config.json` and at least one `.safetensors` file exist locally."""
        _, model_dir = self.resolve_safe_model_dir(model_id)
        if not (model_dir / "config.json").is_file():
            return False, model_dir
        safetensor_files = list(model_dir.glob("*.safetensors"))
        has_weights = any(p.is_file() and p.stat().st_size > 1_048_576 for p in safetensor_files)
        return has_weights, model_dir

    def resolve_safe_gguf_path(self, model_id: str) -> tuple[GgufModelSpec, Path]:
        """Validate `model_id` (preset, custom HF repo/URL, or local `.gguf` path).

        Enforces Path Traversal protection and `.gguf` allowlist as required by `.antigravity/review.md`.
        """
        cleaned_id: str = model_id.strip()
        if not cleaned_id:
            raise ValueError("model_id cannot be empty.")

        # 1. Preset models
        spec = SUPPORTED_MODELS.get(cleaned_id)
        if spec is not None:
            candidate_path: Path = (self.cache_dir / spec.gguf_filename).resolve()
            if not candidate_path.is_relative_to(self.cache_dir):
                raise PermissionError("Rejected model path outside designated cache directory.")
            return spec, candidate_path

        # 2. Custom local `.gguf` file path
        local_candidate = Path(cleaned_id)
        if local_candidate.suffix.lower() == ".gguf" and (
            local_candidate.is_absolute()
            or local_candidate.expanduser().exists()
            or cleaned_id.startswith((".", "~"))
            or "\\" in cleaned_id
        ):
            resolved_local = self.resolve_safe_local_model_path(cleaned_id)
            part_paths, _ = resolve_split_gguf_part_paths(resolved_local)
            total_size_bytes = sum(p.resolve().stat().st_size for p in part_paths)
            custom_spec = GgufModelSpec(
                model_id=cleaned_id,
                hf_repo_id="local",
                gguf_filename=resolved_local.name,
                total_layers=32,
                estimated_total_size_gb=max(1.0, total_size_bytes / float(1024**3)),
                base_overhead_gb=0.6,
            )
            return custom_spec, resolved_local

        # 3. Custom HuggingFace Repo ID or URL
        repo_id = normalize_hf_repo_id(cleaned_id)
        safe_slug: str = re.sub(r"[^A-Za-z0-9._-]+", "_", repo_id).strip("_")
        if not safe_slug:
            raise ValueError(f"Invalid model identifier: '{model_id}'")

        custom_filename: str = f"{safe_slug}.gguf"
        candidate_path = (self.cache_dir / custom_filename).resolve()
        if not candidate_path.is_relative_to(self.cache_dir):
            raise PermissionError("Rejected model path outside designated cache directory.")

        custom_spec = GgufModelSpec(
            model_id=cleaned_id,
            hf_repo_id=repo_id,
            gguf_filename=custom_filename,
            total_layers=32,
            estimated_total_size_gb=5.0,
            base_overhead_gb=0.6,
        )
        return custom_spec, candidate_path

    def is_model_cached(self, model_id: str) -> tuple[bool, Path]:
        """Check whether a real `.gguf` (>= 1 MB or offline stub) with `GGUF` magic exists locally."""
        _, target_path = self.resolve_safe_gguf_path(model_id)
        min_bytes = len(GGUF_MAGIC) if is_offline_mode() else MIN_ONLINE_GGUF_BYTES
        return is_complete_gguf_file(target_path, min_bytes=min_bytes), target_path

    def _find_cached_pytorch_shard_files(
        self,
        model_dir: Path,
        shard_layer_start: int | None,
        shard_layer_end: int | None,
    ) -> tuple[list[Path], int, int]:
        """Return locally cached `.safetensors` files for the requested layer range, if complete."""
        if not (model_dir / "config.json").is_file():
            return [], 0, 0

        total_layers, tie_embeddings = read_hf_config_summary(model_dir)
        start_layer: int = max(0, shard_layer_start if shard_layer_start is not None else 0)
        end_layer: int = min(
            total_layers - 1,
            shard_layer_end if shard_layer_end is not None else (total_layers - 1),
        )

        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            try:
                index_data = json.loads(index_path.read_text(encoding="utf-8"))
                weight_map: dict[str, str] = index_data.get("weight_map", {})
                required_files = filter_required_safetensors_files(
                    weight_map=weight_map,
                    shard_layer_start=start_layer,
                    shard_layer_end=end_layer,
                    total_layers=total_layers,
                    tie_word_embeddings=tie_embeddings,
                )
                if not required_files:
                    required_files = sorted(set(weight_map.values()))
                resolved = [(model_dir / fname).resolve() for fname in required_files]
                cached = [
                    p
                    for p in resolved
                    if p.is_relative_to(model_dir) and p.is_file() and p.stat().st_size > 0
                ]
                if required_files and len(cached) == len(required_files):
                    return cached, start_layer, end_layer
            except Exception:
                return [], start_layer, end_layer
            return [], start_layer, end_layer

        cached_weights = sorted(
            p for p in model_dir.glob("*.safetensors") if p.is_file() and p.stat().st_size > 0
        )
        return cached_weights, start_layer, end_layer

    async def ensure_diffusers_model_downloaded(
        self,
        repo_id: str,
        on_event: Callable[[DownloadProgressEvent], None] | None = None,
    ) -> Path:
        """Download a Hugging Face `diffusers` image/video repository (`model_index.json`)."""
        clean_repo = normalize_hf_repo_id(repo_id)
        safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", clean_repo).strip("_")
        if not safe_slug:
            raise ValueError(f"Invalid Hugging Face Diffusers repo ID: '{repo_id}'")
        target_dir = (self.models_dir / safe_slug).resolve()
        if not target_dir.is_relative_to(self.models_dir):
            raise PermissionError("Rejected Diffusers directory outside models directory.")
        target_dir.mkdir(parents=True, exist_ok=True)

        def _emit(evt: DownloadProgressEvent) -> None:
            self._broadcast(evt)
            if on_event is not None:
                on_event(evt)

        _emit(
            DownloadProgressEvent(
                model_id=repo_id,
                status="checking",
                progress_percent=5.0,
                message=f"Inspecting Diffusers pipeline '{clean_repo}'...",
            )
        )

        if (target_dir / "model_index.json").is_file() and any(
            p.is_file() and p.stat().st_size > 0 for p in target_dir.rglob("*.safetensors")
        ):
            total_bytes = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
            _emit(
                DownloadProgressEvent(
                    model_id=repo_id,
                    status="cached",
                    progress_percent=100.0,
                    downloaded_bytes=total_bytes,
                    total_bytes=total_bytes,
                    local_path=str(target_dir),
                    message=f"Diffusers model '{clean_repo}' ready from ~/.shardai/models/{safe_slug}.",
                )
            )
            return target_dir

        if is_offline_mode() or snapshot_download is None:
            raise RuntimeError(
                "Online Hugging Face Diffusers download is disabled (`SHARDAI_OFFLINE_MODE=true`) "
                "or `huggingface_hub` is not installed."
            )

        _emit(
            DownloadProgressEvent(
                model_id=repo_id,
                status="downloading",
                progress_percent=15.0,
                message=f"Downloading Diffusers pipeline '{clean_repo}'...",
            )
        )
        await asyncio.to_thread(
            snapshot_download,
            repo_id=clean_repo,
            local_dir=str(target_dir),
            ignore_patterns=["*.ckpt", "*.msgpack", "*.onnx", "*.onnx_data", "*.bin.index.json"],
        )
        total_bytes = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
        _emit(
            DownloadProgressEvent(
                model_id=repo_id,
                status="completed",
                progress_percent=100.0,
                downloaded_bytes=total_bytes,
                total_bytes=total_bytes,
                local_path=str(target_dir),
                message=f"Diffusers model '{clean_repo}' ready at ~/.shardai/models/{safe_slug}.",
            )
        )
        return target_dir

    async def ensure_pytorch_shard_downloaded(
        self,
        model_id: str,
        shard_layer_start: int | None = None,
        shard_layer_end: int | None = None,
        on_event: Callable[[DownloadProgressEvent], None] | None = None,
    ) -> Path:
        """Download only the config, tokenizer, and `.safetensors` files needed for this shard."""
        repo_id, model_dir = self.resolve_safe_model_dir(model_id)
        model_dir.mkdir(parents=True, exist_ok=True)

        def _emit(evt: DownloadProgressEvent) -> None:
            self._broadcast(evt)
            if on_event is not None:
                on_event(evt)

        _emit(
            DownloadProgressEvent(
                model_id=model_id,
                status="checking",
                progress_percent=0.0,
                message=f"Inspecting Hugging Face repository '{repo_id}'...",
            )
        )

        cached_files, start_layer, end_layer = self._find_cached_pytorch_shard_files(
            model_dir=model_dir,
            shard_layer_start=shard_layer_start,
            shard_layer_end=shard_layer_end,
        )
        if cached_files:
            total_bytes = sum(p.stat().st_size for p in cached_files)
            _emit(
                DownloadProgressEvent(
                    model_id=model_id,
                    status="cached",
                    progress_percent=100.0,
                    downloaded_bytes=total_bytes,
                    total_bytes=total_bytes,
                    local_path=str(model_dir),
                    message=(
                        f"Shard ready from cache for '{repo_id}' (layers {start_layer}..{end_layer}, "
                        f"{len(cached_files)} weight file(s))."
                    ),
                )
            )
            return model_dir

        if is_offline_mode() or hf_hub_download is None or list_repo_files is None:
            raise RuntimeError(
                "Online Hugging Face download is disabled (`SHARDAI_OFFLINE_MODE=true`) "
                "or `huggingface_hub` is not installed."
            )

        repo_files: list[str] = await asyncio.to_thread(list_repo_files, repo_id=repo_id)
        repo_file_set: set[str] = set(repo_files)

        if "config.json" not in repo_file_set:
            raise FileNotFoundError(
                f"Hugging Face repo '{repo_id}' does not contain config.json for PyTorch sharding."
            )

        loop = asyncio.get_running_loop()

        async def _download_file(filename: str, base_pct: float, span_pct: float) -> Path:
            local_file = (model_dir / filename).resolve()
            if not local_file.is_relative_to(model_dir):
                raise PermissionError(f"Rejected unsafe filename '{filename}'.")
            if local_file.is_file() and local_file.stat().st_size > 0:
                return local_file

            def _progress_hook(downloaded: int, total: int) -> None:
                ratio = (downloaded / total) if total > 0 else 0.0
                pct = min(99.9, round(base_pct + (ratio * span_pct), 1))
                evt = DownloadProgressEvent(
                    model_id=model_id,
                    status="downloading",
                    progress_percent=pct,
                    downloaded_bytes=downloaded,
                    total_bytes=total,
                    message=f"Downloading {filename} ({pct:.1f}%)...",
                )
                loop.call_soon_threadsafe(_emit, evt)

            tqdm_bridge_cls = _HfTqdmProgressBridge.with_callback(_progress_hook)

            logger.info("Downloading %s/%s into %s", repo_id, filename, model_dir)
            downloaded_str: str = await asyncio.to_thread(
                hf_hub_download,
                repo_id=repo_id,
                filename=filename,
                local_dir=str(model_dir),
                tqdm_class=tqdm_bridge_cls,
            )
            return Path(downloaded_str).resolve()

        # 1. Download config + tokenizer metadata
        for meta_file in _HF_ESSENTIAL_FILES:
            if meta_file in repo_file_set:
                await _download_file(meta_file, base_pct=2.0, span_pct=8.0)

        total_layers, tie_embeddings = read_hf_config_summary(model_dir)
        start_layer: int = max(0, shard_layer_start if shard_layer_start is not None else 0)
        end_layer: int = min(
            total_layers - 1,
            shard_layer_end if shard_layer_end is not None else (total_layers - 1),
        )

        # 2. Select either sharded `.safetensors` files for this layer range or single `model.safetensors`
        weight_files: list[str]
        if "model.safetensors.index.json" in repo_file_set:
            index_path = await _download_file(
                "model.safetensors.index.json", base_pct=10.0, span_pct=5.0
            )
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map: dict[str, str] = index_data.get("weight_map", {})
            weight_files = filter_required_safetensors_files(
                weight_map=weight_map,
                shard_layer_start=start_layer,
                shard_layer_end=end_layer,
                total_layers=total_layers,
                tie_word_embeddings=tie_embeddings,
            )
            if not weight_files:
                weight_files = sorted(set(weight_map.values()))
        elif "model.safetensors" in repo_file_set:
            weight_files = ["model.safetensors"]
        else:
            safetensors_candidates = sorted(
                f for f in repo_files if f.lower().endswith(".safetensors")
            )
            if not safetensors_candidates:
                raise FileNotFoundError(
                    f"No .safetensors weights found in Hugging Face repo '{repo_id}'."
                )
            weight_files = safetensors_candidates

        # 3. Download required weight files
        per_file_span = 80.0 / float(max(1, len(weight_files)))
        total_bytes = 0
        for idx, wf in enumerate(weight_files):
            downloaded_path = await _download_file(
                wf,
                base_pct=15.0 + (idx * per_file_span),
                span_pct=per_file_span,
            )
            if downloaded_path.is_file():
                total_bytes += downloaded_path.stat().st_size

        _emit(
            DownloadProgressEvent(
                model_id=model_id,
                status="completed",
                progress_percent=100.0,
                downloaded_bytes=total_bytes,
                total_bytes=total_bytes,
                local_path=str(model_dir),
                message=(
                    f"Shard ready for '{repo_id}' (layers {start_layer}..{end_layer}, "
                    f"{len(weight_files)} weight file(s))."
                ),
            )
        )
        return model_dir

    def resolve_direct_url_path(self, url: str, filename: str | None = None) -> Path:
        """Validate an HTTP/HTTPS `.gguf` URL and resolve a safe destination inside `~/.shardai/models/`."""
        normalized_url = normalize_direct_gguf_url(url)
        validate_direct_url_syntax_and_host(normalized_url)
        parsed = urlparse(normalized_url)

        raw_name = (filename or "").strip() or unquote(Path(parsed.path).name)
        safe_base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).name).strip("._")
        if not safe_base or not safe_base.lower().endswith(".gguf"):
            url_tag = hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()[:12]
            stem = safe_base[:-5] if safe_base.lower().endswith(".gguf") else (safe_base or "model")
            safe_base = f"{stem}_{url_tag}.gguf"

        target_path = (self.models_dir / safe_base).resolve()
        if not target_path.is_relative_to(self.models_dir):
            raise PermissionError("Rejected direct_url destination outside ~/.shardai/models.")
        return target_path

    async def _validate_direct_url_target(self, url: str) -> str | None:
        """Resolve `url` hostname, reject restricted IPs, and return the pinned IP (or None for `.test` mocks)."""
        host, port = validate_direct_url_syntax_and_host(url)
        if self._http_transport is not None and host.endswith(".test"):
            return None

        cleaned_host_ip = host.split("%", 1)[0]
        try:
            literal_ip = ipaddress.ip_address(cleaned_host_ip)
        except ValueError:
            literal_ip = None
        if literal_ip is not None:
            if is_forbidden_ssrf_ip(literal_ip):
                raise PermissionError(f"Rejected non-public direct_url IP address '{host}'.")
            return str(literal_ip)

        try:
            resolved_ips = await asyncio.to_thread(_resolve_hostname_ips, host, port)
        except OSError as exc:
            raise PermissionError(
                f"Could not safely resolve direct_url host '{host}': {exc}"
            ) from exc

        if not resolved_ips:
            raise PermissionError(f"direct_url host '{host}' did not resolve to any IP address.")

        pinned_ip: str | None = None
        for raw_ip in resolved_ips:
            cleaned_ip = raw_ip.split("%", 1)[0]
            try:
                ip_obj = ipaddress.ip_address(cleaned_ip)
            except ValueError as exc:
                raise PermissionError(
                    f"Resolved direct_url IP '{raw_ip}' is invalid."
                ) from exc
            if is_forbidden_ssrf_ip(ip_obj):
                raise PermissionError(
                    f"Rejected direct_url host '{host}' resolving to restricted IP '{cleaned_ip}'."
                )
            if pinned_ip is None:
                pinned_ip = cleaned_ip

        return pinned_ip

    def resolve_gguf_in_models_dir(self, repo_id: str, filename: str | None) -> Path:
        """Resolve a safe `.gguf` target inside `~/.shardai/models/` (or `cache_dir` fallback)."""
        effective_repo_id: str = repo_id.strip()
        effective_filename: str | None = (
            filename.strip() if filename and filename.strip() else None
        )
        if effective_filename is None:
            catalog_entry = self.lookup_catalog_entry(effective_repo_id)
            if catalog_entry is not None:
                entry_filename = catalog_entry.get("filename")
                if isinstance(entry_filename, str) and entry_filename.strip():
                    effective_filename = entry_filename.strip()
                entry_repo_id = catalog_entry.get("repo_id")
                if isinstance(entry_repo_id, str) and entry_repo_id.strip():
                    effective_repo_id = entry_repo_id.strip()

        if effective_filename:
            raw_parts = [
                part
                for part in effective_filename.replace("\\", "/").split("/")
                if part not in ("", ".", "..")
            ]
            safe_parts = [
                cleaned
                for cleaned in (
                    re.sub(r"[^A-Za-z0-9._-]+", "_", part).strip(".") for part in raw_parts
                )
                if cleaned
            ]
            if safe_parts:
                in_models = (self.models_dir / Path(*safe_parts)).resolve()
                if in_models.is_relative_to(self.models_dir) and in_models.suffix.lower() == ".gguf":
                    return in_models

        _, legacy_path = self.resolve_safe_gguf_path(effective_repo_id)
        fallback_target = (self.models_dir / legacy_path.name).resolve()
        if not fallback_target.is_relative_to(self.models_dir):
            raise PermissionError("Rejected model destination outside ~/.shardai/models.")
        return fallback_target

    def _resolve_mmproj_repo_dir(self, repo_id: str) -> Path:
        """Resolve the per-repo subdirectory in `~/.shardai/models/` for cached mmproj files."""
        effective_repo_id: str = repo_id.strip()
        catalog_entry = self.lookup_catalog_entry(effective_repo_id)
        if catalog_entry is not None:
            entry_repo_id = catalog_entry.get("repo_id")
            if isinstance(entry_repo_id, str) and entry_repo_id.strip():
                effective_repo_id = entry_repo_id.strip()
        normalized_repo_id = normalize_hf_repo_id(effective_repo_id)
        safe_repo_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", normalized_repo_id).strip("._")
        if not safe_repo_slug:
            raise ValueError(f"Invalid repo_id for mmproj destination: '{repo_id}'")
        repo_dir = (self.models_dir / safe_repo_slug).resolve()
        if not repo_dir.is_relative_to(self.models_dir) or repo_dir == self.models_dir.resolve():
            raise PermissionError("Rejected mmproj repo directory outside ~/.shardai/models.")
        return repo_dir

    def resolve_mmproj_in_models_dir(self, repo_id: str, mmproj_filename: str) -> Path:
        """Resolve a repo-namespaced `.gguf` mmproj destination inside `~/.shardai/models/`."""
        cleaned_filename = mmproj_filename.strip() if mmproj_filename else ""
        if not cleaned_filename or "\x00" in cleaned_filename:
            raise ValueError("mmproj_filename cannot be empty or contain NUL bytes.")

        raw_segments = cleaned_filename.replace("\\", "/").split("/")
        if cleaned_filename.startswith(("/", "\\")) or ".." in raw_segments:
            raise PermissionError(
                f"Rejected unsafe mmproj_filename outside repo directory: '{mmproj_filename}'"
            )

        raw_parts = [part for part in raw_segments if part not in ("", ".")]
        safe_parts = [
            cleaned
            for cleaned in (
                re.sub(r"[^A-Za-z0-9._-]+", "_", part).strip(".") for part in raw_parts
            )
            if cleaned
        ]
        if not safe_parts:
            raise ValueError(f"Invalid mmproj_filename: '{mmproj_filename}'")

        repo_mmproj_dir = self._resolve_mmproj_repo_dir(repo_id)
        target_path = (repo_mmproj_dir / Path(*safe_parts)).resolve()
        if (
            not target_path.is_relative_to(repo_mmproj_dir)
            or not target_path.is_relative_to(self.models_dir)
        ):
            raise PermissionError("Rejected mmproj destination outside ~/.shardai/models.")
        if target_path.suffix.lower() != ".gguf":
            raise ValueError(f"Expected a .gguf mmproj filename, got: '{mmproj_filename}'")
        return target_path

    def validate_mmproj_preflight(
        self,
        *,
        model_id: str,
        source_type: str,
        mmproj_filename: str | None,
    ) -> None:
        """Validate `mmproj_filename` before starting SSE streaming or node startup."""
        cleaned_mmproj = mmproj_filename.strip() if mmproj_filename else ""
        if not cleaned_mmproj:
            return

        cleaned_id = model_id.strip()
        effective_source = (source_type or "catalog").strip().lower()
        if effective_source in ("catalog", "huggingface"):
            if is_direct_gguf_url(cleaned_id):
                effective_source = "direct_url"
            elif Path(cleaned_id).suffix.lower() == ".gguf" and (
                Path(cleaned_id).is_absolute()
                or Path(cleaned_id).expanduser().exists()
                or cleaned_id.startswith((".", "~"))
                or "\\" in cleaned_id
            ):
                effective_source = "local_file"

        if cleaned_mmproj.lower().startswith(("http://", "https://")):
            normalized_url = normalize_direct_gguf_url(cleaned_mmproj)
            self.resolve_direct_url_path(normalized_url)
            parsed = urlparse(normalized_url)
            raw_name = unquote(Path(parsed.path).name).lower()
            suffix = Path(raw_name).suffix
            if (
                not is_direct_gguf_url(normalized_url)
                or (suffix and suffix != ".gguf")
                or (not raw_name.endswith(".gguf") and ".gguf" not in normalized_url.lower())
            ):
                raise ValueError(
                    f"Expected a direct .gguf URL for mmproj_filename, got: '{cleaned_mmproj}'"
                )
            return

        if effective_source == "direct_url":
            direct_path = self.resolve_direct_url_path(cleaned_id)
            if cleaned_mmproj not in (direct_path.name, str(direct_path)):
                self.resolve_safe_local_model_path(cleaned_mmproj)
            return

        raw_mmproj = Path(cleaned_mmproj).expanduser()
        is_explicit_local_path = (
            raw_mmproj.is_absolute()
            or cleaned_mmproj.startswith((".", "~"))
            or "\\" in cleaned_mmproj
        )
        if effective_source == "local_file" or is_explicit_local_path:
            if (
                is_explicit_local_path
                or effective_source != "local_file"
                or "/" in cleaned_mmproj
            ):
                self.resolve_safe_local_model_path(cleaned_mmproj)
            else:
                local_path = self.resolve_safe_local_model_path(cleaned_id)
                if cleaned_mmproj not in (local_path.name, str(local_path)):
                    base_dir = local_path if local_path.is_dir() else local_path.parent
                    self.resolve_safe_local_model_path(str(base_dir / raw_mmproj.name))
            return

        catalog_entry = self.lookup_catalog_entry(cleaned_id)
        repo_id = normalize_hf_repo_id(
            str(catalog_entry["repo_id"])
            if catalog_entry and catalog_entry.get("repo_id")
            else cleaned_id
        )
        self.resolve_mmproj_in_models_dir(repo_id, cleaned_mmproj)

    def _emit_helper(
        self,
        on_event: Callable[[DownloadProgressEvent], None] | None,
    ) -> Callable[[DownloadProgressEvent], None]:
        def _emit(evt: DownloadProgressEvent) -> None:
            self._broadcast(evt)
            if on_event is not None:
                on_event(evt)

        return _emit

    async def _simulate_offline_gguf(
        self,
        model_id: str,
        target_path: Path,
        _emit: Callable[[DownloadProgressEvent], None],
    ) -> Path:
        """Produce a lightweight deterministic GGUF stub when `SHARDAI_OFFLINE_MODE=true`."""
        if is_partial_gguf_shard(target_path):
            target_path = target_path.with_suffix(".offline-stub.gguf")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        simulated_total = 4_680_000_000
        for step_pct in (15.0, 40.0, 70.0, 95.0):
            await asyncio.sleep(0.05)
            _emit(
                DownloadProgressEvent(
                    model_id=model_id,
                    status="downloading",
                    progress_percent=step_pct,
                    downloaded_bytes=int(simulated_total * (step_pct / 100.0)),
                    total_bytes=simulated_total,
                    message=f"Downloading {target_path.name} ({step_pct:.0f}%)...",
                )
            )
        target_path.write_bytes(b"GGUF\x03\x00\x00\x00" + model_id.encode("utf-8"))
        final_size = target_path.stat().st_size
        _emit(
            DownloadProgressEvent(
                model_id=model_id,
                status="completed",
                progress_percent=100.0,
                downloaded_bytes=final_size,
                total_bytes=final_size,
                local_path=str(target_path),
                message=f"Model '{model_id}' ready at {target_path.name}.",
            )
        )
        return target_path

    async def _stream_http_range_into_file(
        self,
        client: httpx.AsyncClient,
        *,
        logical_url: str,
        base_headers: Mapping[str, str] | None,
        range_start: int,
        range_end_inclusive: int,
        handle: BinaryIO,
        artifact_name: str,
        expected_etag: str | None = None,
        verify_magic_at_zero: bool = False,
        on_chunk_bytes: Callable[[int], None] | None = None,
        redirect_cache: dict[str, tuple[str, str | None, dict[str, str]]] | None = None,
    ) -> _RangeFetchOutcome:
        """Fetch an inclusive byte range `[range_start..range_end_inclusive]` with SSRF pinning."""
        if range_end_inclusive < range_start or range_start < 0:
            raise ValueError(
                f"Invalid HTTP Range [{range_start}..{range_end_inclusive}] for '{artifact_name}'."
            )

        origin_host = (urlparse(logical_url.strip()).hostname or "").rstrip(".").lower()
        use_cached_hop = redirect_cache is not None and logical_url in redirect_cache

        for _retry_stale_redirect in range(2):
            if use_cached_hop and redirect_cache is not None and logical_url in redirect_cache:
                current_url, pinned_ip, hop_base_headers = redirect_cache[logical_url]
            else:
                current_url = logical_url.strip()
                pinned_ip = await self._validate_direct_url_target(current_url)
                hop_base_headers = dict(base_headers) if base_headers else {}

            redirects_followed = 0
            stale_cached_auth = False

            while True:
                request_url, pinned_headers, req_extensions = _build_pinned_request_target(
                    current_url,
                    pinned_ip,
                )
                req_headers: dict[str, str] = {
                    **hop_base_headers,
                    **pinned_headers,
                    "Range": f"bytes={range_start}-{range_end_inclusive}",
                }
                async with client.stream(
                    "GET",
                    request_url,
                    headers=req_headers,
                    extensions=req_extensions,
                ) as response:
                    if response.status_code in _REDIRECT_STATUS_CODES:
                        location = response.headers.get("location", "").strip()
                        if not location:
                            raise ValueError(
                                f"Redirect response (HTTP {response.status_code}) missing Location header."
                            )
                        redirects_followed += 1
                        if redirects_followed > MAX_DIRECT_URL_REDIRECTS:
                            raise PermissionError(
                                f"Exceeded maximum direct_url redirects ({MAX_DIRECT_URL_REDIRECTS})."
                            )
                        next_url = urljoin(current_url, location)
                        pinned_ip = await self._validate_direct_url_target(next_url)
                        next_host = (urlparse(next_url).hostname or "").rstrip(".").lower()
                        if next_host != origin_host:
                            hop_base_headers = {
                                k: v
                                for k, v in hop_base_headers.items()
                                if k.lower() != "authorization"
                            }
                        current_url = next_url
                        continue

                    if (
                        use_cached_hop
                        and response.status_code in (401, 403)
                        and redirect_cache is not None
                    ):
                        redirect_cache.pop(logical_url, None)
                        use_cached_hop = False
                        stale_cached_auth = True
                        break

                    if response.status_code == 200:
                        await response.aclose()
                        return _RangeFetchOutcome(supported=False)

                    if response.status_code != 206:
                        response.raise_for_status()
                        await response.aclose()
                        return _RangeFetchOutcome(supported=False)

                    parsed_cr = _parse_content_range(response.headers.get("content-range"))
                    if (
                        parsed_cr is None
                        or parsed_cr[0] != range_start
                        or parsed_cr[2] is None
                    ):
                        await response.aclose()
                        return _RangeFetchOutcome(supported=False)

                    resp_start, resp_end, resp_total = parsed_cr[0], parsed_cr[1], parsed_cr[2]
                    raw_etag = response.headers.get("etag")
                    resp_etag = raw_etag.strip() if isinstance(raw_etag, str) and raw_etag.strip() else None
                    if (
                        expected_etag is not None
                        and resp_etag is not None
                        and resp_etag != expected_etag
                    ):
                        await response.aclose()
                        raise _RemoteArtifactChangedError(
                            f"Remote ETag changed for '{artifact_name}' ({expected_etag} -> {resp_etag})."
                        )

                    if redirect_cache is not None:
                        redirect_cache[logical_url] = (
                            current_url,
                            pinned_ip,
                            dict(hop_base_headers),
                        )

                    expected_len = resp_end - resp_start + 1
                    received = 0
                    magic_buf = bytearray()
                    magic_checked = not verify_magic_at_zero
                    invalid_magic = False

                    handle.seek(resp_start)
                    async for chunk in response.aiter_bytes():
                        if not chunk:
                            continue
                        if not magic_checked:
                            needed = len(GGUF_MAGIC) - len(magic_buf)
                            magic_buf.extend(chunk[:needed])
                            if bytes(magic_buf) != GGUF_MAGIC[: len(magic_buf)]:
                                invalid_magic = True
                                break
                            if len(magic_buf) == len(GGUF_MAGIC):
                                magic_checked = True
                        remaining = expected_len - received
                        if remaining <= 0:
                            break
                        slice_bytes = chunk if len(chunk) <= remaining else chunk[:remaining]
                        handle.write(slice_bytes)
                        received += len(slice_bytes)
                        if on_chunk_bytes is not None:
                            on_chunk_bytes(len(slice_bytes))

                    if invalid_magic or (verify_magic_at_zero and not magic_checked):
                        await response.aclose()
                        raise ValueError(
                            f"Downloaded file '{artifact_name}' is not a valid GGUF binary "
                            "(missing 4-byte GGUF magic header)."
                        )
                    if received != expected_len:
                        raise RuntimeError(
                            f"Incomplete GGUF range download for '{artifact_name}': "
                            f"received {received} of {expected_len} bytes."
                        )
                    handle.flush()
                    return _RangeFetchOutcome(
                        supported=True,
                        start=resp_start,
                        end_exclusive=resp_end + 1,
                        total_size=resp_total,
                        etag=resp_etag,
                    )

            if not stale_cached_auth:
                break

        return _RangeFetchOutcome(supported=False)

    async def _ensure_gguf_shard_via_http_range(
        self,
        *,
        model_id: str,
        part_urls: Sequence[str],
        part_paths: Sequence[Path],
        base_headers: Mapping[str, str] | None,
        min_bytes: int,
        shard_layer_start: int | None,
        shard_layer_end: int | None,
        shard_range_resolver: ShardRangeResolver | None,
        _emit: Callable[[DownloadProgressEvent], None],
        emit_terminal_completed: bool = True,
        _allow_stale_reset: bool = True,
    ) -> tuple[str, int, str] | None:
        """Download only the required GGUF header + assigned layer byte intervals via HTTP `Range`.

        Returns `(status, total_required_bytes, shard_desc)` when the GGUF artifact (partial shard
        or gap-filled full model) is ready on disk, or `None` if the upstream server does not
        support `206 Partial Content` so the caller can seamlessly fall back to full downloading.
        """
        if not is_partial_gguf_download_enabled() or not part_urls or len(part_urls) != len(part_paths):
            return None

        from models.gguf_shard_loader import (
            SUPPORTED_GGUF_ARCHITECTURES,
            _read_single_gguf_part,
            compute_gguf_shard_byte_ranges,
            read_gguf_header_and_tensors,
        )
        from models.gguf_reader import read_gguf_total_layers

        present_intervals: dict[Path, list[tuple[int, int]]] = {}
        part_etags: dict[Path, str | None] = {}
        part_total_sizes: dict[Path, int] = {}
        freshly_created_parts: list[Path] = []
        redirect_cache: dict[str, tuple[str, str | None, dict[str, str]]] = {}

        try:
            async with httpx.AsyncClient(
                follow_redirects=False,
                timeout=httpx.Timeout(timeout=None, connect=15.0, read=60.0),
                transport=self._http_transport,
            ) as client:
                # 1. Ensure GGUF header + tensor table exists on disk for every part
                for idx_p, (p_url, p_path) in enumerate(zip(part_urls, part_paths, strict=True)):
                    if is_complete_gguf_file(p_path, min_bytes=min_bytes):
                        p_size = p_path.stat().st_size
                        present_intervals[p_path] = [(0, p_size)]
                        part_etags[p_path] = None
                        part_total_sizes[p_path] = p_size
                        continue

                    if is_partial_gguf_shard(p_path) and is_valid_gguf_file(p_path, min_bytes=24):
                        manifest = _load_shard_manifest(p_path)
                        if manifest is not None and p_path.stat().st_size == manifest[0]:
                            try:
                                await asyncio.to_thread(_read_single_gguf_part, p_path)
                                present_intervals[p_path] = manifest[2]
                                part_etags[p_path] = manifest[1]
                                part_total_sizes[p_path] = manifest[0]
                                continue
                            except Exception:
                                pass
                        p_path.unlink(missing_ok=True)
                        shard_manifest_path(p_path).unlink(missing_ok=True)
                    elif p_path.is_file():
                        p_path.unlink(missing_ok=True)
                        shard_manifest_path(p_path).unlink(missing_ok=True)

                    p_path.parent.mkdir(parents=True, exist_ok=True)
                    probe_tmp = p_path.with_suffix(p_path.suffix + ".hdr.part")
                    probe_tmp.unlink(missing_ok=True)
                    probe_len = (
                        _INITIAL_GGUF_HEADER_PROBE_BYTES
                        if idx_p == 0
                        else _INITIAL_SPLIT_HEADER_PROBE_BYTES
                    )

                    try:
                        with probe_tmp.open("w+b") as hdr_handle:
                            first_out = await self._stream_http_range_into_file(
                                client,
                                logical_url=p_url,
                                base_headers=base_headers,
                                range_start=0,
                                range_end_inclusive=probe_len - 1,
                                handle=hdr_handle,
                                artifact_name=p_path.name,
                                verify_magic_at_zero=True,
                                redirect_cache=redirect_cache,
                            )
                            if not first_out.supported:
                                hdr_handle.close()
                                probe_tmp.unlink(missing_ok=True)
                                for created in freshly_created_parts:
                                    created.unlink(missing_ok=True)
                                    shard_manifest_path(created).unlink(missing_ok=True)
                                return None

                            remote_total = first_out.total_size
                            received_end = first_out.end_exclusive
                            remote_etag = first_out.etag

                            while True:
                                try:
                                    part_hdr = await asyncio.to_thread(
                                        _read_single_gguf_part,
                                        probe_tmp,
                                        logical_file_size=remote_total,
                                        header_bytes_limit=received_end,
                                    )
                                    break
                                except EOFError:
                                    if (
                                        received_end >= remote_total
                                        or received_end >= _MAX_GGUF_HEADER_PROBE_BYTES
                                    ):
                                        raise
                                    next_target = min(
                                        remote_total,
                                        max(received_end * 2, received_end + 4 * 1024 * 1024),
                                    )
                                    grow_out = await self._stream_http_range_into_file(
                                        client,
                                        logical_url=p_url,
                                        base_headers=base_headers,
                                        range_start=received_end,
                                        range_end_inclusive=next_target - 1,
                                        handle=hdr_handle,
                                        artifact_name=p_path.name,
                                        expected_etag=remote_etag,
                                        redirect_cache=redirect_cache,
                                    )
                                    if not grow_out.supported:
                                        raise RuntimeError(
                                            f"Upstream dropped HTTP Range support while reading '{p_path.name}' header."
                                        )
                                    received_end = grow_out.end_exclusive

                            min_required_prefix = min(
                                remote_total,
                                max(
                                    FINGERPRINT_HEAD_BYTES if idx_p == 0 else 4096,
                                    part_hdr.data_offset,
                                ),
                            )
                            if received_end < min_required_prefix:
                                tail_hdr_out = await self._stream_http_range_into_file(
                                    client,
                                    logical_url=p_url,
                                    base_headers=base_headers,
                                    range_start=received_end,
                                    range_end_inclusive=min_required_prefix - 1,
                                    handle=hdr_handle,
                                    artifact_name=p_path.name,
                                    expected_etag=remote_etag,
                                    redirect_cache=redirect_cache,
                                )
                                if tail_hdr_out.supported:
                                    received_end = tail_hdr_out.end_exclusive

                            if received_end < remote_total:
                                hdr_handle.truncate(remote_total)

                        if received_end >= remote_total:
                            shard_manifest_path(p_path).unlink(missing_ok=True)
                            os.replace(probe_tmp, p_path)
                            present_intervals[p_path] = [(0, remote_total)]
                        else:
                            saved_intervals = _save_shard_manifest(
                                p_path,
                                total_size=remote_total,
                                etag=remote_etag,
                                intervals=[(0, received_end)],
                            )
                            os.replace(probe_tmp, p_path)
                            present_intervals[p_path] = saved_intervals

                        part_etags[p_path] = remote_etag
                        part_total_sizes[p_path] = remote_total
                        freshly_created_parts.append(p_path)
                    except BaseException:
                        probe_tmp.unlink(missing_ok=True)
                        raise

                # 2. Compute exact required byte intervals for the assigned shard layer range
                full_index = await asyncio.to_thread(read_gguf_header_and_tensors, part_paths[0])
                arch = str(full_index.metadata.get("general.architecture") or "").strip().lower()
                total_logical_bytes = sum(part_total_sizes[p] for p in part_paths)
                actual_size_gb = total_logical_bytes / float(1024**3)

                resolved_bounds: tuple[int, int] | None = None
                if arch in SUPPORTED_GGUF_ARCHITECTURES:
                    if shard_range_resolver is not None:
                        hdr_layers = (
                            await asyncio.to_thread(read_gguf_total_layers, part_paths[0])
                        ) or 32
                        resolved_bounds = shard_range_resolver(hdr_layers, actual_size_gb)
                    elif shard_layer_start is not None and shard_layer_end is not None:
                        resolved_bounds = (int(shard_layer_start), int(shard_layer_end))

                label_layers: tuple[int, int] | None = None
                if resolved_bounds is not None:
                    try:
                        required_by_part, actual_layers, is_full_model = await asyncio.to_thread(
                            compute_gguf_shard_byte_ranges,
                            full_index,
                            resolved_bounds[0],
                            resolved_bounds[1],
                            min_prefix_bytes=FINGERPRINT_HEAD_BYTES,
                        )
                        if not is_full_model:
                            c_start = max(0, min(resolved_bounds[0], actual_layers - 1))
                            c_end = max(c_start, min(resolved_bounds[1], actual_layers - 1))
                            label_layers = (c_start, c_end)
                    except Exception as shard_calc_exc:
                        logger.debug(
                            "Falling back to full GGUF byte range for '%s' (%s)",
                            part_paths[0].name,
                            shard_calc_exc,
                        )
                        required_by_part = {
                            p: ([(0, part_total_sizes[p])] if part_total_sizes[p] > 0 else [])
                            for p in part_paths
                        }
                else:
                    required_by_part = {
                        p: ([(0, part_total_sizes[p])] if part_total_sizes[p] > 0 else [])
                        for p in part_paths
                    }

                missing_by_part: dict[Path, list[tuple[int, int]]] = {
                    p: missing_byte_intervals(required_by_part.get(p, []), present_intervals[p])
                    for p in part_paths
                }
                total_required_bytes = sum(
                    sum_byte_intervals(required_by_part.get(p, [])) for p in part_paths
                )
                total_missing_bytes = sum(
                    sum_byte_intervals(missing_by_part[p]) for p in part_paths
                )

                shard_desc = (
                    f" [layers {label_layers[0]}..{label_layers[1]}]"
                    if label_layers is not None
                    else ""
                )

                # Already cached before this call -> emit "cached" and return immediately
                if total_missing_bytes == 0 and not freshly_created_parts:
                    msg = (
                        f"Model shard (layers {label_layers[0]}..{label_layers[1]}) ready from ~/.shardai/models."
                        if label_layers is not None
                        else f"Model '{part_paths[0].name}' ready from ~/.shardai/models."
                    )
                    if emit_terminal_completed:
                        _emit(
                            DownloadProgressEvent(
                                model_id=model_id,
                                status="cached",
                                progress_percent=100.0,
                                downloaded_bytes=total_required_bytes,
                                total_bytes=total_required_bytes,
                                local_path=str(part_paths[0]),
                                message=msg,
                            )
                        )
                    return ("cached", total_required_bytes, shard_desc)

                # 3. Stream only the missing byte intervals into each sparse part file
                transferred_bytes = max(0, total_required_bytes - total_missing_bytes)
                last_emit_ts = 0.0

                for p_url, p_path in zip(part_urls, part_paths, strict=True):
                    part_missing = missing_by_part[p_path]
                    if not part_missing:
                        continue
                    with p_path.open("r+b") as part_handle:
                        for m_start, m_end in part_missing:
                            def _on_chunk(n_bytes: int, _name: str = p_path.name) -> None:
                                nonlocal transferred_bytes, last_emit_ts
                                transferred_bytes += n_bytes
                                now = time.monotonic()
                                if now - last_emit_ts >= 0.15 or (
                                    total_required_bytes > 0
                                    and transferred_bytes >= total_required_bytes
                                ):
                                    last_emit_ts = now
                                    pct = (
                                        min(
                                            99.9,
                                            round(
                                                (transferred_bytes / float(total_required_bytes))
                                                * 100.0,
                                                1,
                                            ),
                                        )
                                        if total_required_bytes > 0
                                        else 0.0
                                    )
                                    _emit(
                                        DownloadProgressEvent(
                                            model_id=model_id,
                                            status="downloading",
                                            progress_percent=pct,
                                            downloaded_bytes=transferred_bytes,
                                            total_bytes=total_required_bytes,
                                            message=f"Downloading {_name}{shard_desc} ({pct:.1f}%)...",
                                        )
                                    )

                            seg_out = await self._stream_http_range_into_file(
                                client,
                                logical_url=p_url,
                                base_headers=base_headers,
                                range_start=m_start,
                                range_end_inclusive=m_end - 1,
                                handle=part_handle,
                                artifact_name=p_path.name,
                                expected_etag=part_etags[p_path],
                                on_chunk_bytes=_on_chunk,
                                redirect_cache=redirect_cache,
                            )
                            if not seg_out.supported:
                                raise RuntimeError(
                                    f"Server dropped HTTP Range support while downloading '{p_path.name}'."
                                )
                            if part_etags[p_path] is None and seg_out.etag is not None:
                                part_etags[p_path] = seg_out.etag

                            present_intervals[p_path] = _save_shard_manifest(
                                p_path,
                                total_size=part_total_sizes[p_path],
                                etag=part_etags[p_path],
                                intervals=[*present_intervals[p_path], (m_start, m_end)],
                            )

                if emit_terminal_completed:
                    done_msg = (
                        f"Downloaded {part_paths[0].name}{shard_desc} into ~/.shardai/models."
                    )
                    _emit(
                        DownloadProgressEvent(
                            model_id=model_id,
                            status="completed",
                            progress_percent=100.0,
                            downloaded_bytes=total_required_bytes,
                            total_bytes=total_required_bytes,
                            local_path=str(part_paths[0]),
                            message=done_msg,
                        )
                    )
                return ("completed", total_required_bytes, shard_desc)
        except _RemoteArtifactChangedError:
            if not _allow_stale_reset:
                raise
            logger.warning(
                "Upstream GGUF changed since partial shard cache was created; resetting '%s'.",
                part_paths[0].name,
            )
            for p_path in part_paths:
                p_path.unlink(missing_ok=True)
                shard_manifest_path(p_path).unlink(missing_ok=True)
            return await self._ensure_gguf_shard_via_http_range(
                model_id=model_id,
                part_urls=part_urls,
                part_paths=part_paths,
                base_headers=base_headers,
                min_bytes=min_bytes,
                shard_layer_start=shard_layer_start,
                shard_layer_end=shard_layer_end,
                shard_range_resolver=shard_range_resolver,
                _emit=_emit,
                emit_terminal_completed=emit_terminal_completed,
                _allow_stale_reset=False,
            )

    async def _ensure_direct_url_downloaded(
        self,
        url: str,
        filename: str | None,
        _emit: Callable[[DownloadProgressEvent], None],
        shard_layer_start: int | None = None,
        shard_layer_end: int | None = None,
        shard_range_resolver: ShardRangeResolver | None = None,
    ) -> Path:
        """Stream a `.gguf` file from a validated public HTTP/HTTPS URL into `~/.shardai/models/`."""
        url = normalize_direct_gguf_url(url)
        target_path = self.resolve_direct_url_path(url, filename=filename)
        initial_pinned_ip = await self._validate_direct_url_target(url)
        min_bytes = (
            len(GGUF_MAGIC)
            if (is_offline_mode() and self._http_transport is None)
            else MIN_ONLINE_GGUF_BYTES
        )

        _emit(
            DownloadProgressEvent(
                model_id=url,
                status="checking",
                progress_percent=0.0,
                message=f"Checking ~/.shardai/models for {target_path.name}...",
            )
        )

        if is_complete_gguf_file(target_path, min_bytes=min_bytes):
            size_bytes = target_path.stat().st_size
            _emit(
                DownloadProgressEvent(
                    model_id=url,
                    status="cached",
                    progress_percent=100.0,
                    downloaded_bytes=size_bytes,
                    total_bytes=size_bytes,
                    local_path=str(target_path),
                    message=f"Model ready from ~/.shardai/models/{target_path.name}.",
                )
            )
            return target_path

        wants_range_or_gap_fill = (
            shard_range_resolver is not None
            or (shard_layer_start is not None and shard_layer_end is not None)
            or is_partial_gguf_shard(target_path)
        )
        if wants_range_or_gap_fill and not (is_offline_mode() and self._http_transport is None):
            range_ok = await self._ensure_gguf_shard_via_http_range(
                model_id=url,
                part_urls=[url.strip()],
                part_paths=[target_path],
                base_headers=None,
                min_bytes=min_bytes,
                shard_layer_start=shard_layer_start,
                shard_layer_end=shard_layer_end,
                shard_range_resolver=shard_range_resolver,
                _emit=_emit,
                emit_terminal_completed=True,
            )
            if range_ok is not None:
                return target_path

        if target_path.is_file() and not (
            is_offline_mode() and self._http_transport is None and is_partial_gguf_shard(target_path)
        ):
            logger.warning(
                "Cached file '%s' failed GGUF validation (size=%d); re-downloading.",
                target_path.name,
                target_path.stat().st_size,
            )
            shard_manifest_path(target_path).unlink(missing_ok=True)

        if is_offline_mode() and self._http_transport is None:
            sim_target = (
                target_path.with_suffix(".offline-stub.gguf")
                if is_partial_gguf_shard(target_path)
                else target_path
            )
            return await self._simulate_offline_gguf(url, sim_target, _emit)

        target_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = target_path.with_suffix(target_path.suffix + ".part")
        last_emit_ts = 0.0
        downloaded = 0
        total_bytes = 0

        try:
            async with httpx.AsyncClient(
                follow_redirects=False,
                timeout=httpx.Timeout(timeout=None, connect=15.0, read=60.0),
                transport=self._http_transport,
            ) as client:
                current_url = url.strip()
                pinned_ip = initial_pinned_ip
                redirects_followed = 0
                while True:
                    request_url, req_headers, req_extensions = _build_pinned_request_target(
                        current_url,
                        pinned_ip,
                    )
                    async with client.stream(
                        "GET",
                        request_url,
                        headers=req_headers,
                        extensions=req_extensions,
                    ) as response:
                        if response.status_code in _REDIRECT_STATUS_CODES:
                            location = response.headers.get("location", "").strip()
                            if not location:
                                raise ValueError(
                                    f"Redirect response (HTTP {response.status_code}) missing Location header."
                                )
                            redirects_followed += 1
                            if redirects_followed > MAX_DIRECT_URL_REDIRECTS:
                                raise PermissionError(
                                    f"Exceeded maximum direct_url redirects ({MAX_DIRECT_URL_REDIRECTS})."
                                )
                            next_url = urljoin(current_url, location)
                            pinned_ip = await self._validate_direct_url_target(next_url)
                            current_url = next_url
                            continue

                        response.raise_for_status()
                        raw_content_length = response.headers.get("content-length")
                        if raw_content_length:
                            try:
                                parsed_len = int(raw_content_length)
                                if parsed_len > 0:
                                    total_bytes = parsed_len
                            except ValueError:
                                total_bytes = 0
                        invalid_magic = False
                        header_prefix = bytearray()
                        header_verified = False
                        with part_path.open("wb") as handle:
                            async for chunk in response.aiter_bytes():
                                if not chunk:
                                    continue
                                if not header_verified:
                                    needed = len(GGUF_MAGIC) - len(header_prefix)
                                    header_prefix.extend(chunk[:needed])
                                    if bytes(header_prefix) != GGUF_MAGIC[: len(header_prefix)]:
                                        invalid_magic = True
                                        break
                                    if len(header_prefix) == len(GGUF_MAGIC):
                                        header_verified = True
                                handle.write(chunk)
                                downloaded += len(chunk)
                                now = time.monotonic()
                                if now - last_emit_ts >= 0.15 or (total_bytes > 0 and downloaded >= total_bytes):
                                    last_emit_ts = now
                                    pct = (
                                        min(99.9, round((downloaded / float(total_bytes)) * 100.0, 1))
                                        if total_bytes > 0
                                        else 0.0
                                    )
                                    _emit(
                                        DownloadProgressEvent(
                                            model_id=url,
                                            status="downloading",
                                            progress_percent=pct,
                                            downloaded_bytes=downloaded,
                                            total_bytes=total_bytes,
                                            message=f"Downloading {target_path.name} ({pct:.1f}%)...",
                                        )
                                    )
                        if invalid_magic:
                            await response.aclose()
                            raise ValueError(
                                f"Downloaded file '{target_path.name}' is not a valid GGUF binary "
                                "(missing 4-byte GGUF magic header)."
                            )
                        break
            if total_bytes > 0 and downloaded != total_bytes:
                raise RuntimeError(
                    f"Incomplete GGUF download for '{target_path.name}': "
                    f"received {downloaded} of {total_bytes} bytes."
                )
            if not has_gguf_magic(part_path):
                raise ValueError(
                    f"Downloaded file '{target_path.name}' is not a valid GGUF binary "
                    "(missing 4-byte GGUF magic header)."
                )
            os.replace(part_path, target_path)
        except BaseException:
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            raise

        final_size = target_path.stat().st_size
        _emit(
            DownloadProgressEvent(
                model_id=url,
                status="completed",
                progress_percent=100.0,
                downloaded_bytes=final_size,
                total_bytes=final_size,
                local_path=str(target_path),
                message=f"Downloaded {target_path.name} to ~/.shardai/models.",
            )
        )
        return target_path

    async def _ensure_mmproj_downloaded(
        self,
        *,
        model_id: str,
        repo_id: str,
        mmproj_filename: str | None,
        repo_files: list[str] | None,
        is_vision_catalog: bool,
        _emit: Callable[[DownloadProgressEvent], None],
    ) -> Path | None:
        """Ensure an associated vision `mmproj-*.gguf` file is cached or downloaded if applicable."""
        effective_mmproj: str | None = (
            mmproj_filename.strip()
            if mmproj_filename and mmproj_filename.strip()
            else None
        )
        if effective_mmproj is None and repo_files is not None:
            effective_mmproj = select_best_mmproj_filename(repo_files)
        if (
            effective_mmproj is None
            and repo_files is None
            and not is_offline_mode()
            and hf_hub_download is not None
            and (is_vision_catalog or _is_vision_repo_hint(repo_id))
        ):
            try:
                listed_files = await asyncio.to_thread(_list_hf_repo_files, repo_id)
                effective_mmproj = select_best_mmproj_filename(listed_files)
            except Exception as exc:
                logger.debug("Skipping mmproj auto-discovery for '%s': %s", repo_id, exc)

        if effective_mmproj is None:
            return None

        if effective_mmproj.lower().startswith(("http://", "https://")):
            return await self._ensure_direct_url_downloaded(
                url=normalize_direct_gguf_url(effective_mmproj),
                filename=None,
                _emit=_emit,
            )

        repo_mmproj_dir = self._resolve_mmproj_repo_dir(repo_id)
        target_path = self.resolve_mmproj_in_models_dir(repo_id, effective_mmproj)
        if is_offline_mode():
            if is_valid_gguf_file(target_path, min_bytes=len(GGUF_MAGIC)):
                return target_path
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(
                b"GGUF\x03\x00\x00\x00" + f"{repo_id}:{effective_mmproj}".encode("utf-8")
            )
            return target_path

        if hf_hub_download is None:
            raise RuntimeError("`huggingface_hub` is not installed.")

        if is_complete_gguf_file(target_path, min_bytes=MIN_ONLINE_GGUF_BYTES):
            return target_path

        if (
            self._lan_seed_peers
            and self._lan_seed_token
            and os.getenv("SHARDAI_LAN_SEED_ENABLED", "1").strip().lower()
            not in ("0", "false", "no", "off")
        ):
            from p2p.lan_seeder import try_prefetch_from_lan_peers

            resolved_models_dir = self.models_dir.resolve()
            resolved_target = target_path.resolve()
            rel_mmproj_path = (
                resolved_target.relative_to(resolved_models_dir).as_posix()
                if resolved_target.is_relative_to(resolved_models_dir)
                else effective_mmproj
            )
            seeded = await try_prefetch_from_lan_peers(
                peer_urls=self._lan_seed_peers,
                target_filename=rel_mmproj_path,
                dest_path=target_path,
                room_auth_token=self._lan_seed_token,
            )
            if seeded is not None and is_complete_gguf_file(
                seeded, min_bytes=MIN_ONLINE_GGUF_BYTES
            ):
                return seeded
            if seeded is not None and seeded.is_file() and not is_partial_gguf_shard(seeded):
                seeded.unlink(missing_ok=True)

        if target_path.is_file():
            logger.warning(
                "Cached mmproj GGUF '%s' failed validation (size=%d); re-downloading.",
                target_path.name,
                target_path.stat().st_size,
            )
            target_path.unlink(missing_ok=True)

        repo_mmproj_dir.mkdir(parents=True, exist_ok=True)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        loop = asyncio.get_running_loop()

        def _mmproj_progress_hook(downloaded: int, total: int) -> None:
            ratio = (downloaded / float(total)) if total > 0 else 0.0
            pct = min(99.9, round(90.0 + (ratio * 9.9), 1))
            evt = DownloadProgressEvent(
                model_id=model_id,
                status="downloading",
                progress_percent=pct,
                downloaded_bytes=downloaded,
                total_bytes=total,
                message=f"Downloading vision projector {effective_mmproj} ({pct:.1f}%)...",
            )
            loop.call_soon_threadsafe(_emit, evt)

        tqdm_bridge_cls = _HfTqdmProgressBridge.with_callback(_mmproj_progress_hook)
        downloaded_str: str = await asyncio.to_thread(
            hf_hub_download,
            repo_id=repo_id,
            filename=effective_mmproj,
            local_dir=str(repo_mmproj_dir),
            tqdm_class=tqdm_bridge_cls,
        )
        final_mmproj_path = Path(downloaded_str).resolve()
        if (
            not final_mmproj_path.is_relative_to(repo_mmproj_dir)
            or not final_mmproj_path.is_relative_to(self.models_dir)
        ):
            raise PermissionError("Rejected downloaded mmproj path outside repo directory.")
        if not has_gguf_magic(final_mmproj_path):
            if final_mmproj_path.is_file() and final_mmproj_path.is_relative_to(self.models_dir):
                final_mmproj_path.unlink(missing_ok=True)
            raise ValueError(
                f"Downloaded mmproj file '{final_mmproj_path.name}' is not a valid GGUF binary "
                "(missing 4-byte GGUF magic header)."
            )
        if final_mmproj_path != target_path and final_mmproj_path.is_file():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(final_mmproj_path, target_path)
            final_mmproj_path = target_path
        return final_mmproj_path

    async def _ensure_hf_or_catalog_downloaded(
        self,
        model_id: str,
        filename: str | None,
        shard_layer_start: int | None,
        shard_layer_end: int | None,
        _emit: Callable[[DownloadProgressEvent], None],
        mmproj_filename: str | None = None,
        shard_range_resolver: ShardRangeResolver | None = None,
    ) -> DownloadedModelArtifacts:
        """Download `.gguf` (+ optional `mmproj-*.gguf`) or Safetensors from Hugging Face/Catalog."""
        catalog_entry = self.lookup_catalog_entry(model_id)
        repo_id = normalize_hf_repo_id(
            str(catalog_entry["repo_id"]) if catalog_entry else model_id.strip()
        )
        resolved_filename = (
            filename.strip()
            if filename and filename.strip()
            else (
                str(catalog_entry["filename"]).strip()
                if catalog_entry and catalog_entry.get("filename")
                else None
            )
        )
        resolved_mmproj = (
            mmproj_filename.strip()
            if mmproj_filename and mmproj_filename.strip()
            else (
                str(catalog_entry["mmproj_filename"]).strip()
                if catalog_entry and catalog_entry.get("mmproj_filename")
                else None
            )
        )
        if (
            resolved_mmproj is not None
            and resolved_filename is not None
            and Path(resolved_mmproj).name.lower() == Path(resolved_filename).name.lower()
        ):
            resolved_mmproj = None
        if catalog_entry and str(catalog_entry.get("task") or "").strip().lower() in (
            "image",
            "video",
        ):
            resolved_mmproj = None
        is_vision_catalog = bool(
            catalog_entry
            and (
                str(catalog_entry.get("modality") or "").strip().lower() == "vision"
                or bool(catalog_entry.get("mmproj_filename"))
            )
        )

        # In offline simulation mode, check both ~/.shardai/models and legacy cache_models
        if is_offline_mode():
            needs_full_weights = shard_layer_start is None or shard_layer_end is None
            split_filenames = (
                expand_split_gguf_filenames(resolved_filename)
                if resolved_filename is not None
                else []
            )
            part_paths = (
                [
                    self.resolve_gguf_in_models_dir(repo_id, part_fn)
                    for part_fn in split_filenames
                ]
                if split_filenames
                else [self.resolve_gguf_in_models_dir(repo_id, None)]
            )
            target_path = part_paths[0]
            has_partial_cached = any(is_partial_gguf_shard(p) for p in part_paths)
            _emit(
                DownloadProgressEvent(
                    model_id=model_id,
                    status="checking",
                    progress_percent=0.0,
                    message=f"Checking local cache for {target_path.name}...",
                )
            )
            mmproj_path = await self._ensure_mmproj_downloaded(
                model_id=model_id,
                repo_id=repo_id,
                mmproj_filename=resolved_mmproj,
                repo_files=None,
                is_vision_catalog=is_vision_catalog,
                _emit=_emit,
            )
            self._resolved_mmproj_paths[model_id] = mmproj_path
            self._resolved_mmproj_paths[repo_id] = mmproj_path
            mmproj_str = str(mmproj_path) if mmproj_path is not None else None

            if not (needs_full_weights and has_partial_cached) and all(
                is_valid_gguf_file(p, min_bytes=len(GGUF_MAGIC)) for p in part_paths
            ):
                size_bytes = sum(p.stat().st_size for p in part_paths)
                _emit(
                    DownloadProgressEvent(
                        model_id=model_id,
                        status="cached",
                        progress_percent=100.0,
                        downloaded_bytes=size_bytes,
                        total_bytes=size_bytes,
                        local_path=str(target_path),
                        mmproj_path=mmproj_str,
                        message=f"Model '{model_id}' ready from cache ({target_path.name}).",
                    )
                )
                return DownloadedModelArtifacts(model_path=target_path, mmproj_path=mmproj_path)

            for part_path in part_paths:
                if (
                    part_path.is_file()
                    and not is_partial_gguf_shard(part_path)
                    and not is_valid_gguf_file(part_path, min_bytes=len(GGUF_MAGIC))
                ):
                    logger.warning(
                        "Offline cached GGUF '%s' failed validation (size=%d); regenerating stub.",
                        part_path.name,
                        part_path.stat().st_size,
                    )
                    part_path.unlink(missing_ok=True)

            if needs_full_weights and has_partial_cached:
                # Never hand a sparse partial shard to Solo full-model startup and never
                # unlink/overwrite the user's real partial GGUF on disk.
                stub_path = target_path.with_suffix(".offline-stub.gguf")
                if is_complete_gguf_file(stub_path, min_bytes=len(GGUF_MAGIC)):
                    size_bytes = stub_path.stat().st_size
                    _emit(
                        DownloadProgressEvent(
                            model_id=model_id,
                            status="cached",
                            progress_percent=100.0,
                            downloaded_bytes=size_bytes,
                            total_bytes=size_bytes,
                            local_path=str(stub_path),
                            mmproj_path=mmproj_str,
                            message=(
                                f"Model '{model_id}' ready from offline simulation stub "
                                f"({stub_path.name})."
                            ),
                        )
                    )
                    return DownloadedModelArtifacts(
                        model_path=stub_path, mmproj_path=mmproj_path
                    )
                sim_path = await self._simulate_offline_gguf(model_id, stub_path, _emit)
                return DownloadedModelArtifacts(model_path=sim_path, mmproj_path=mmproj_path)

            if len(part_paths) == 1:
                cached, existing_path = self.is_model_cached(model_id)
                if cached and not (needs_full_weights and is_partial_gguf_shard(existing_path)):
                    size_bytes = existing_path.stat().st_size
                    _emit(
                        DownloadProgressEvent(
                            model_id=model_id,
                            status="cached",
                            progress_percent=100.0,
                            downloaded_bytes=size_bytes,
                            total_bytes=size_bytes,
                            local_path=str(existing_path),
                            mmproj_path=mmproj_str,
                            message=f"Model '{model_id}' ready from cache ({existing_path.name}).",
                        )
                    )
                    return DownloadedModelArtifacts(
                        model_path=existing_path, mmproj_path=mmproj_path
                    )
                sim_target = (
                    target_path.with_suffix(".offline-stub.gguf")
                    if is_partial_gguf_shard(target_path)
                    else target_path
                )
                sim_path = await self._simulate_offline_gguf(model_id, sim_target, _emit)
                return DownloadedModelArtifacts(model_path=sim_path, mmproj_path=mmproj_path)

            total_parts = len(part_paths)
            simulated_total = 4_680_000_000 * total_parts
            for idx, part_path in enumerate(part_paths):
                part_path.parent.mkdir(parents=True, exist_ok=True)
                if not is_valid_gguf_file(
                    part_path, min_bytes=len(GGUF_MAGIC)
                ) and not is_partial_gguf_shard(part_path):
                    await asyncio.sleep(0.02)
                    step_pct = min(
                        99.0,
                        round(((idx + 0.8) / float(total_parts)) * 100.0, 1),
                    )
                    _emit(
                        DownloadProgressEvent(
                            model_id=model_id,
                            status="downloading",
                            progress_percent=step_pct,
                            downloaded_bytes=int(simulated_total * (step_pct / 100.0)),
                            total_bytes=simulated_total,
                            message=(
                                f"Downloading {part_path.name} "
                                f"(part {idx + 1}/{total_parts}, {step_pct:.0f}%)..."
                            ),
                        )
                    )
                    part_path.write_bytes(
                        b"GGUF\x03\x00\x00\x00"
                        + f"{model_id}:{part_path.name}".encode("utf-8")
                    )
            final_size = sum(p.stat().st_size for p in part_paths)
            _emit(
                DownloadProgressEvent(
                    model_id=model_id,
                    status="completed",
                    progress_percent=100.0,
                    downloaded_bytes=final_size,
                    total_bytes=final_size,
                    local_path=str(target_path),
                    mmproj_path=mmproj_str,
                    message=(
                        f"Model '{model_id}' ready at {target_path.name} "
                        f"({total_parts} split GGUF parts)."
                    ),
                )
            )
            return DownloadedModelArtifacts(model_path=target_path, mmproj_path=mmproj_path)

        if hf_hub_download is None:
            raise RuntimeError("`huggingface_hub` is not installed.")

        repo_files: list[str] | None = None
        # Auto-discover best .gguf (UD-Q4 / Q4_K_M priority) if caller only gave repo_id
        if resolved_filename is None:
            _emit(
                DownloadProgressEvent(
                    model_id=model_id,
                    status="checking",
                    progress_percent=0.0,
                    message=f"Listing files in '{repo_id}' via HfApi...",
                )
            )
            repo_files = await asyncio.to_thread(_list_hf_repo_files, repo_id)
            best_gguf = select_best_gguf_filename(repo_files)
            if best_gguf is not None:
                resolved_filename = best_gguf
            elif "model_index.json" in repo_files:
                diffusers_dir = await self.ensure_diffusers_model_downloaded(
                    repo_id=repo_id,
                    on_event=_emit,
                )
                self._resolved_mmproj_paths[model_id] = None
                self._resolved_mmproj_paths[repo_id] = None
                return DownloadedModelArtifacts(model_path=diffusers_dir, mmproj_path=None)
            elif "config.json" in repo_files:
                pytorch_dir = await self.ensure_pytorch_shard_downloaded(
                    model_id=repo_id,
                    shard_layer_start=shard_layer_start,
                    shard_layer_end=shard_layer_end,
                    on_event=_emit,
                )
                self._resolved_mmproj_paths[model_id] = None
                self._resolved_mmproj_paths[repo_id] = None
                return DownloadedModelArtifacts(model_path=pytorch_dir, mmproj_path=None)
            else:
                raise FileNotFoundError(
                    f"No .gguf, Diffusers pipeline, or Safetensors weights found in Hugging Face repo '{repo_id}'."
                )

        assert resolved_filename is not None
        split_filenames = expand_split_gguf_filenames(resolved_filename)
        part_paths = [
            self.resolve_gguf_in_models_dir(repo_id, part_fn)
            for part_fn in split_filenames
        ]
        target_path = part_paths[0]
        total_parts = len(part_paths)
        _emit(
            DownloadProgressEvent(
                model_id=model_id,
                status="checking",
                progress_percent=0.0,
                message=f"Checking ~/.shardai/models for {target_path.name}...",
            )
        )
        if all(is_complete_gguf_file(p, min_bytes=MIN_ONLINE_GGUF_BYTES) for p in part_paths):
            mmproj_path = await self._ensure_mmproj_downloaded(
                model_id=model_id,
                repo_id=repo_id,
                mmproj_filename=resolved_mmproj,
                repo_files=repo_files,
                is_vision_catalog=is_vision_catalog,
                _emit=_emit,
            )
            self._resolved_mmproj_paths[model_id] = mmproj_path
            self._resolved_mmproj_paths[repo_id] = mmproj_path
            size_bytes = sum(p.stat().st_size for p in part_paths)
            _emit(
                DownloadProgressEvent(
                    model_id=model_id,
                    status="cached",
                    progress_percent=100.0,
                    downloaded_bytes=size_bytes,
                    total_bytes=size_bytes,
                    local_path=str(target_path),
                    mmproj_path=str(mmproj_path) if mmproj_path is not None else None,
                    message=f"Model '{resolved_filename}' ready from ~/.shardai/models.",
                )
            )
            return DownloadedModelArtifacts(model_path=target_path, mmproj_path=mmproj_path)

        lan_seed_configured = bool(
            self._lan_seed_peers
            and self._lan_seed_token
            and os.getenv("SHARDAI_LAN_SEED_ENABLED", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        wants_hf_range = (
            shard_range_resolver is not None
            or (shard_layer_start is not None and shard_layer_end is not None)
            or any(is_partial_gguf_shard(p) for p in part_paths)
        )
        can_use_hf_range = (
            hf_hub_url is not None
            and (self._http_transport is not None or hf_hub_download is _ORIG_HF_HUB_DOWNLOAD)
        )
        range_fallback_from_error = False
        if wants_hf_range and can_use_hf_range:
            assert hf_hub_url is not None
            part_urls = [
                hf_hub_url(repo_id=repo_id, filename=part_fn)
                for part_fn in split_filenames
            ]
            hf_headers: dict[str, str] = (
                dict(build_hf_headers()) if build_hf_headers is not None else {}
            )
            range_res: tuple[str, int, str] | None = None
            try:
                range_res = await self._ensure_gguf_shard_via_http_range(
                    model_id=model_id,
                    part_urls=part_urls,
                    part_paths=part_paths,
                    base_headers=hf_headers,
                    min_bytes=MIN_ONLINE_GGUF_BYTES,
                    shard_layer_start=shard_layer_start,
                    shard_layer_end=shard_layer_end,
                    shard_range_resolver=shard_range_resolver,
                    _emit=_emit,
                    emit_terminal_completed=False,
                )
            except (httpx.HTTPError, OSError) as range_exc:
                if not lan_seed_configured:
                    raise
                logger.warning(
                    "HF Range download failed for '%s' (%s); checking LAN seed peers.",
                    target_path.name,
                    range_exc,
                )
                range_fallback_from_error = True
            if range_res is not None:
                range_status, range_total_bytes, shard_desc = range_res
                mmproj_path = await self._ensure_mmproj_downloaded(
                    model_id=model_id,
                    repo_id=repo_id,
                    mmproj_filename=resolved_mmproj,
                    repo_files=repo_files,
                    is_vision_catalog=is_vision_catalog,
                    _emit=_emit,
                )
                self._resolved_mmproj_paths[model_id] = mmproj_path
                self._resolved_mmproj_paths[repo_id] = mmproj_path
                msg = (
                    f"Model '{resolved_filename}'{shard_desc} ready from ~/.shardai/models."
                    if range_status == "cached"
                    else f"Downloaded {target_path.name}{shard_desc} into ~/.shardai/models."
                )
                _emit(
                    DownloadProgressEvent(
                        model_id=model_id,
                        status=range_status,
                        progress_percent=100.0,
                        downloaded_bytes=range_total_bytes,
                        total_bytes=range_total_bytes,
                        local_path=str(target_path),
                        mmproj_path=str(mmproj_path) if mmproj_path is not None else None,
                        message=msg,
                    )
                )
                return DownloadedModelArtifacts(model_path=target_path, mmproj_path=mmproj_path)

        if (
            len(part_paths) == 1
            and not is_complete_gguf_file(target_path, min_bytes=MIN_ONLINE_GGUF_BYTES)
            and (not wants_hf_range or not can_use_hf_range or range_fallback_from_error)
            and (not is_partial_gguf_shard(target_path) or range_fallback_from_error)
            and lan_seed_configured
        ):
            from p2p.lan_seeder import try_prefetch_from_lan_peers

            resolved_models_dir = self.models_dir.resolve()
            resolved_target = target_path.resolve()
            rel_target_path = (
                resolved_target.relative_to(resolved_models_dir).as_posix()
                if resolved_target.is_relative_to(resolved_models_dir)
                else target_path.name
            )
            seeded = await try_prefetch_from_lan_peers(
                peer_urls=self._lan_seed_peers,
                target_filename=rel_target_path,
                dest_path=target_path,
                room_auth_token=self._lan_seed_token,
            )
            if seeded is not None and is_complete_gguf_file(
                seeded, min_bytes=MIN_ONLINE_GGUF_BYTES
            ):
                mmproj_path = await self._ensure_mmproj_downloaded(
                    model_id=model_id,
                    repo_id=repo_id,
                    mmproj_filename=resolved_mmproj,
                    repo_files=repo_files,
                    is_vision_catalog=is_vision_catalog,
                    _emit=_emit,
                )
                self._resolved_mmproj_paths[model_id] = mmproj_path
                self._resolved_mmproj_paths[repo_id] = mmproj_path
                return DownloadedModelArtifacts(model_path=seeded, mmproj_path=mmproj_path)
            if seeded is not None and seeded.is_file() and not is_partial_gguf_shard(seeded):
                seeded.unlink(missing_ok=True)

        loop = asyncio.get_running_loop()
        final_part_paths: list[Path] = []
        completed_bytes_before_part = 0

        for part_idx, (part_fn, part_path) in enumerate(
            zip(split_filenames, part_paths, strict=True)
        ):
            if is_complete_gguf_file(part_path, min_bytes=MIN_ONLINE_GGUF_BYTES):
                completed_bytes_before_part += part_path.stat().st_size
                final_part_paths.append(part_path)
                continue

            if part_path.is_file() and not is_partial_gguf_shard(part_path):
                logger.warning(
                    "Cached GGUF file '%s' failed validation (size=%d); removing and re-downloading.",
                    part_path.name,
                    part_path.stat().st_size,
                )
                part_path.unlink(missing_ok=True)
                shard_manifest_path(part_path).unlink(missing_ok=True)

            part_path.parent.mkdir(parents=True, exist_ok=True)
            base_pct = (part_idx / float(total_parts)) * 100.0
            span_pct = 100.0 / float(total_parts)
            prior_bytes = completed_bytes_before_part
            part_label = (
                f"{part_fn} (part {part_idx + 1}/{total_parts})"
                if total_parts > 1
                else part_fn
            )

            def _make_progress_hook(
                _base_pct: float = base_pct,
                _span_pct: float = span_pct,
                _prior_bytes: int = prior_bytes,
                _label: str = part_label,
            ) -> Callable[[int, int], None]:
                def _progress_hook(downloaded: int, total: int) -> None:
                    ratio = (downloaded / float(total)) if total > 0 else 0.0
                    pct = min(99.9, round(_base_pct + (ratio * _span_pct), 1))
                    evt = DownloadProgressEvent(
                        model_id=model_id,
                        status="downloading",
                        progress_percent=pct,
                        downloaded_bytes=_prior_bytes + downloaded,
                        total_bytes=(_prior_bytes + total) if total > 0 else 0,
                        message=f"Downloading {_label} ({pct:.1f}%)...",
                    )
                    loop.call_soon_threadsafe(_emit, evt)

                return _progress_hook

            tqdm_bridge_cls = _HfTqdmProgressBridge.with_callback(_make_progress_hook())
            downloaded_str: str = await asyncio.to_thread(
                hf_hub_download,
                repo_id=repo_id,
                filename=part_fn,
                local_dir=str(self.models_dir),
                tqdm_class=tqdm_bridge_cls,
            )
            downloaded_part_path = Path(downloaded_str).resolve()
            if not has_gguf_magic(downloaded_part_path):
                if downloaded_part_path.is_file() and downloaded_part_path.is_relative_to(
                    self.models_dir
                ):
                    downloaded_part_path.unlink(missing_ok=True)
                raise ValueError(
                    f"Downloaded file '{downloaded_part_path.name}' is not a valid GGUF binary "
                    "(missing 4-byte GGUF magic header)."
                )
            if downloaded_part_path.is_file():
                completed_bytes_before_part += downloaded_part_path.stat().st_size
            final_part_paths.append(downloaded_part_path)

        final_path = final_part_paths[0]
        mmproj_path = await self._ensure_mmproj_downloaded(
            model_id=model_id,
            repo_id=repo_id,
            mmproj_filename=resolved_mmproj,
            repo_files=repo_files,
            is_vision_catalog=is_vision_catalog,
            _emit=_emit,
        )
        self._resolved_mmproj_paths[model_id] = mmproj_path
        self._resolved_mmproj_paths[repo_id] = mmproj_path

        final_size = sum(p.stat().st_size for p in final_part_paths if p.is_file())
        _emit(
            DownloadProgressEvent(
                model_id=model_id,
                status="completed",
                progress_percent=100.0,
                downloaded_bytes=final_size,
                total_bytes=final_size,
                local_path=str(final_path),
                mmproj_path=str(mmproj_path) if mmproj_path is not None else None,
                message=f"Downloaded {final_path.name} into ~/.shardai/models.",
            )
        )
        return DownloadedModelArtifacts(model_path=final_path, mmproj_path=mmproj_path)

    async def ensure_model_artifacts_downloaded(
        self,
        model_id: str,
        on_event: Callable[[DownloadProgressEvent], None] | None = None,
        shard_layer_start: int | None = None,
        shard_layer_end: int | None = None,
        source_type: str = "catalog",
        filename: str | None = None,
        mmproj_filename: str | None = None,
        shard_range_resolver: ShardRangeResolver | None = None,
    ) -> DownloadedModelArtifacts:
        """Prepare model artifacts (`model_path` and optional `mmproj_path`) for any source."""
        cleaned_id: str = model_id.strip()
        if not cleaned_id:
            raise ValueError("model_id cannot be empty.")

        _emit = self._emit_helper(on_event)
        lowered = cleaned_id.lower()
        effective_source = (source_type or "catalog").strip().lower()

        # Infer direct_url or local_file when caller uses default source_type with a URL / .gguf path
        if effective_source in ("catalog", "huggingface"):
            if is_direct_gguf_url(cleaned_id):
                effective_source = "direct_url"
            elif Path(cleaned_id).suffix.lower() == ".gguf" and (
                Path(cleaned_id).is_absolute()
                or Path(cleaned_id).expanduser().exists()
                or cleaned_id.startswith((".", "~"))
                or "\\" in cleaned_id
            ):
                effective_source = "local_file"

        if effective_source == "local_file":
            local_path = self.resolve_safe_local_model_path(cleaned_id)
            if local_path.is_dir():
                if (local_path / "config.json").is_file() or (
                    local_path / "model_index.json"
                ).is_file():
                    self._resolved_mmproj_paths[cleaned_id] = None
                    _emit(
                        DownloadProgressEvent(
                            model_id=model_id,
                            status="cached",
                            progress_percent=100.0,
                            local_path=str(local_path),
                            message=f"Local model directory ready ({local_path.name}).",
                        )
                    )
                    return DownloadedModelArtifacts(model_path=local_path, mmproj_path=None)

                # Directory containing .gguf weights without HF/Diffusers JSON: pick primary .gguf
                gguf_candidates = [
                    p
                    for p in sorted(local_path.glob("*.gguf"))
                    if p.is_file() and has_gguf_magic(p)
                ]
                primary_ggufs = [
                    p for p in gguf_candidates if "mmproj" not in p.name.lower()
                ]
                chosen_gguf: Path | None = None
                if filename and filename.strip():
                    wanted_name = Path(filename.strip()).name
                    chosen_gguf = next(
                        (p for p in gguf_candidates if p.name == wanted_name),
                        None,
                    )
                    if chosen_gguf is None:
                        raise FileNotFoundError(
                            f"Requested .gguf filename '{wanted_name}' not found in {local_path}"
                        )
                elif primary_ggufs:
                    chosen_gguf = primary_ggufs[0]
                elif gguf_candidates:
                    chosen_gguf = gguf_candidates[0]
                if chosen_gguf is None:
                    raise FileNotFoundError(f"No valid .gguf file found in {local_path}")
                local_path = self.resolve_safe_local_model_path(str(chosen_gguf))

            from models.media_generator import detect_generative_media_kind

            is_generative_media = (
                detect_generative_media_kind(cleaned_id, str(local_path)) is not None
            )

            resolved_local_mmproj: Path | None = None
            if mmproj_filename and mmproj_filename.strip():
                clean_mmproj = mmproj_filename.strip()
                if clean_mmproj not in (local_path.name, str(local_path)):
                    if clean_mmproj.lower().startswith(("http://", "https://")):
                        resolved_local_mmproj = await self._ensure_direct_url_downloaded(
                            url=normalize_direct_gguf_url(clean_mmproj),
                            filename=None,
                            _emit=_emit,
                        )
                    else:
                        raw_mmproj = Path(clean_mmproj).expanduser()
                        candidate_mmproj = (
                            raw_mmproj
                            if (
                                raw_mmproj.is_absolute()
                                or clean_mmproj.startswith((".", "~"))
                                or "/" in clean_mmproj
                                or "\\" in clean_mmproj
                            )
                            else (local_path.parent / raw_mmproj.name)
                        )
                        resolved_local_mmproj = self.resolve_safe_local_model_path(
                            str(candidate_mmproj)
                        )
            elif (
                not is_generative_media
                and "mmproj" not in local_path.name.lower()
            ):
                in_shared_models_dir = (
                    local_path.parent.resolve() == self.models_dir.resolve()
                )
                llm_embedding_length = _read_gguf_llm_embedding_length(local_path)
                model_stem_lower = re.sub(
                    r"[-_]?(q\d[_a-z0-9]*|iq\d[_a-z0-9]*|bf16|fp16|f16|f32)$",
                    "",
                    local_path.stem.lower(),
                )
                sibling_names: list[str] = []
                for p in sorted(local_path.parent.glob("*.gguf")):
                    if p.resolve() == local_path or "mmproj" not in p.name.lower():
                        continue
                    mmproj_proj_dim = _read_gguf_mmproj_projection_dim(p)
                    if in_shared_models_dir:
                        if (
                            llm_embedding_length is None
                            or mmproj_proj_dim != llm_embedding_length
                            or not model_stem_lower
                            or model_stem_lower not in p.stem.lower()
                        ):
                            continue
                    elif llm_embedding_length is not None:
                        if mmproj_proj_dim is not None and mmproj_proj_dim != llm_embedding_length:
                            logger.debug(
                                "Skipping incompatible sibling mmproj '%s' "
                                "(projection_dim=%d != embedding_length=%d).",
                                p.name,
                                mmproj_proj_dim,
                                llm_embedding_length,
                            )
                            continue
                    sibling_names.append(p.name)
                best_sibling = select_best_mmproj_filename(sibling_names)
                if best_sibling is not None:
                    try:
                        resolved_local_mmproj = self.resolve_safe_local_model_path(
                            str(local_path.parent / best_sibling)
                        )
                    except Exception as exc:
                        logger.debug("Ignoring invalid sibling mmproj '%s': %s", best_sibling, exc)

            self._resolved_mmproj_paths[cleaned_id] = resolved_local_mmproj
            part_paths, _ = resolve_split_gguf_part_paths(local_path)
            partial_parts = [p for p in part_paths if is_partial_gguf_shard(p)]
            if partial_parts:
                if shard_layer_start is None or shard_layer_end is None:
                    raise ValueError(
                        f"Local GGUF '{local_path.name}' is a partial layer shard; "
                        "full weights are required."
                    )
                from models.gguf_shard_loader import (
                    SUPPORTED_GGUF_ARCHITECTURES,
                    compute_gguf_shard_byte_ranges,
                    read_gguf_header_and_tensors,
                    validate_gguf_shard_manifest_coverage,
                )

                try:
                    local_index = await asyncio.to_thread(read_gguf_header_and_tensors, local_path)
                except Exception as exc:
                    raise ValueError(
                        f"Failed to read local partial GGUF header for '{local_path.name}': {exc}"
                    ) from exc

                arch = str(local_index.metadata.get("general.architecture") or "").strip().lower()
                if arch not in SUPPORTED_GGUF_ARCHITECTURES:
                    raise ValueError(
                        f"Local partial GGUF '{local_path.name}' uses unsupported architecture "
                        f"'{arch}' for partial layer sharding; full weights are required."
                    )

                try:
                    required_by_part, actual_layers, is_full_model = await asyncio.to_thread(
                        compute_gguf_shard_byte_ranges,
                        local_index,
                        int(shard_layer_start),
                        int(shard_layer_end),
                        min_prefix_bytes=FINGERPRINT_HEAD_BYTES,
                    )
                except Exception as exc:
                    raise ValueError(
                        f"Failed to compute required byte ranges for local partial GGUF "
                        f"'{local_path.name}': {exc}"
                    ) from exc

                if is_full_model:
                    raise ValueError(
                        f"Local GGUF '{local_path.name}' is a partial layer shard; full weights "
                        f"are required for Solo full-model execution (layers 0..{actual_layers - 1})."
                    )

                try:
                    await asyncio.to_thread(
                        validate_gguf_shard_manifest_coverage,
                        local_index,
                        int(shard_layer_start),
                        int(shard_layer_end),
                    )
                except RuntimeError as exc:
                    raise ValueError(str(exc)) from exc

                part1_path = part_paths[0]
                if is_partial_gguf_shard(part1_path):
                    part1_manifest = await asyncio.to_thread(_load_shard_manifest, part1_path)
                    if part1_manifest is None:
                        raise ValueError(
                            f"Local partial GGUF shard '{part1_path.name}' has a missing or "
                            "corrupted shard manifest."
                        )
                    part1_size = part1_path.resolve().stat().st_size
                    if part1_size != part1_manifest[0]:
                        raise ValueError(
                            f"Local partial GGUF shard '{part1_path.name}' size ({part1_size}) "
                            f"does not match shard manifest total_size ({part1_manifest[0]})."
                        )
                    prefix_end = min(
                        part1_size,
                        max(FINGERPRINT_HEAD_BYTES, int(local_index.data_offset)),
                    )
                    if prefix_end > 0:
                        missing_prefix = missing_byte_intervals(
                            [(0, prefix_end)], part1_manifest[2]
                        )
                        if missing_prefix:
                            raise ValueError(
                                f"Local partial GGUF shard '{part1_path.name}' is missing "
                                f"required header/fingerprint prefix bytes {missing_prefix}."
                            )

                c_start = max(0, min(int(shard_layer_start), actual_layers - 1))
                c_end = max(c_start, min(int(shard_layer_end), actual_layers - 1))
                size_bytes = sum(
                    sum_byte_intervals(required_by_part.get(p, [])) for p in part_paths
                )
                ready_message = (
                    f"Local partial GGUF shard ready ({local_path.name} "
                    f"[layers {c_start}..{c_end}])."
                )
            else:
                size_bytes = sum(p.resolve().stat().st_size for p in part_paths)
                ready_message = f"Local GGUF ready ({local_path.name})."
            _emit(
                DownloadProgressEvent(
                    model_id=model_id,
                    status="cached",
                    progress_percent=100.0,
                    downloaded_bytes=size_bytes,
                    total_bytes=size_bytes,
                    local_path=str(local_path),
                    mmproj_path=(
                        str(resolved_local_mmproj) if resolved_local_mmproj is not None else None
                    ),
                    message=ready_message,
                )
            )
            return DownloadedModelArtifacts(
                model_path=local_path,
                mmproj_path=resolved_local_mmproj,
            )

        if effective_source == "direct_url":
            normalized_url = normalize_direct_gguf_url(cleaned_id)
            direct_path = await self._ensure_direct_url_downloaded(
                url=normalized_url,
                filename=filename,
                _emit=_emit,
                shard_layer_start=shard_layer_start,
                shard_layer_end=shard_layer_end,
                shard_range_resolver=shard_range_resolver,
            )
            resolved_url_mmproj: Path | None = None
            if mmproj_filename and mmproj_filename.strip():
                clean_mmproj = mmproj_filename.strip()
                if clean_mmproj.lower().startswith(("http://", "https://")):
                    norm_mmproj_url = normalize_direct_gguf_url(clean_mmproj)
                    if norm_mmproj_url != normalized_url:
                        resolved_url_mmproj = await self._ensure_direct_url_downloaded(
                            url=norm_mmproj_url,
                            filename=None,
                            _emit=_emit,
                        )
                elif clean_mmproj not in (direct_path.name, str(direct_path)):
                    resolved_url_mmproj = self.resolve_safe_local_model_path(clean_mmproj)
            self._resolved_mmproj_paths[cleaned_id] = resolved_url_mmproj
            self._resolved_mmproj_paths[normalized_url] = resolved_url_mmproj
            return DownloadedModelArtifacts(
                model_path=direct_path,
                mmproj_path=resolved_url_mmproj,
            )

        # Support already-downloaded local HF Safetensors directories inside approved roots
        local_candidate = Path(cleaned_id)
        if local_candidate.is_dir() and (local_candidate / "config.json").is_file():
            resolved_dir = self.resolve_safe_local_model_path(cleaned_id)
            self._resolved_mmproj_paths[cleaned_id] = None
            _emit(
                DownloadProgressEvent(
                    model_id=model_id,
                    status="cached",
                    progress_percent=100.0,
                    local_path=str(resolved_dir),
                    message=f"Local model directory ready ({resolved_dir.name}).",
                )
            )
            return DownloadedModelArtifacts(model_path=resolved_dir, mmproj_path=None)

        artifacts = await self._ensure_hf_or_catalog_downloaded(
            model_id=cleaned_id,
            filename=filename,
            shard_layer_start=shard_layer_start,
            shard_layer_end=shard_layer_end,
            _emit=_emit,
            mmproj_filename=mmproj_filename,
            shard_range_resolver=shard_range_resolver,
        )
        self._resolved_mmproj_paths[cleaned_id] = artifacts.mmproj_path
        return artifacts

    async def ensure_model_downloaded(
        self,
        model_id: str,
        on_event: Callable[[DownloadProgressEvent], None] | None = None,
        shard_layer_start: int | None = None,
        shard_layer_end: int | None = None,
        source_type: str = "catalog",
        filename: str | None = None,
        mmproj_filename: str | None = None,
        shard_range_resolver: ShardRangeResolver | None = None,
    ) -> Path:
        """Prepare any model source (`catalog`, `huggingface`, `direct_url`, or `local_file`)."""
        artifacts = await self.ensure_model_artifacts_downloaded(
            model_id=model_id,
            on_event=on_event,
            shard_layer_start=shard_layer_start,
            shard_layer_end=shard_layer_end,
            source_type=source_type,
            filename=filename,
            mmproj_filename=mmproj_filename,
            shard_range_resolver=shard_range_resolver,
        )
        return artifacts.model_path
