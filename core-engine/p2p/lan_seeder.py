"""Authenticated LAN Peer Model & GGUF Range Seeder (`core-engine/p2p/lan_seeder.py`).

Allows office/LAN peers in the same private room to pull already-cached GGUF
or `mmproj` model slices directly over high-speed Gigabit/10GbE LAN via HTTP
Range requests instead of saturating the office Internet gateway with redundant
multi-gigabyte HuggingFace downloads.

Security guarantees:
- Strict path traversal protection (`Path.resolve().is_relative_to(models_dir)`).
- Restricted strictly to model extensions (`.gguf`, `.safetensors`, `.json`).
- Manifest/file endpoints are gated by room authentication token (`X-ShardAi-Room-Auth`).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
from typing import BinaryIO, Callable, Iterable
from urllib.parse import parse_qs, urlsplit

import httpx  # type: ignore[import-not-found]
from pydantic import BaseModel, Field

logger = logging.getLogger("shardai.p2p.lan_seeder")

_ALLOWED_SEED_SUFFIXES: frozenset[str] = frozenset({".gguf", ".safetensors", ".json"})
_MAX_SEED_CHUNK_BYTES: int = 8 * 1024 * 1024  # 8 MiB per streaming chunk


def compute_lan_seed_token(room_key_hash: str) -> str:
    """Derive a deterministic HMAC-SHA256 LAN seed token scoped to `room_key_hash`."""
    if not isinstance(room_key_hash, str) or not room_key_hash.strip():
        return ""
    return hmac.new(
        room_key_hash.strip().encode("utf-8"),
        b"shardai-lan-seed-v1",
        hashlib.sha256,
    ).hexdigest()


def verify_lan_seed_token(provided: str | None, room_key_hash: str) -> bool:
    """Constant-time verification of `X-ShardAi-Room-Auth` for LAN model seeding."""
    if (
        not provided
        or not isinstance(provided, str)
        or not isinstance(room_key_hash, str)
        or not room_key_hash.strip()
    ):
        return False
    expected = compute_lan_seed_token(room_key_hash.strip())
    if not expected:
        return False
    return hmac.compare_digest(provided.strip(), expected)


class SeedFileEntry(BaseModel):
    """Metadata describing one shareable model file in a peer's cache."""

    rel_path: str = Field(..., min_length=1)
    size_bytes: int = Field(..., ge=1)
    sha256_prefix: str = Field(..., min_length=8, max_length=16)


class SeedManifestResponse(BaseModel):
    """Authenticated LAN seed catalog exported by a peer node."""

    peer_id: str
    room_id: str
    files: list[SeedFileEntry] = Field(default_factory=list)


@dataclass(frozen=True)
class ByteRangeSpec:
    """Validated inclusive byte range `(start, end)` for HTTP 206 responses."""

    start: int
    end: int

    @property
    def length(self) -> int:
        return (self.end - self.start) + 1


def parse_http_range_header(range_header: str | None, total_size: int) -> ByteRangeSpec | None:
    """Parse a single `Range: bytes=start-end` header against `total_size`.

    Returns `None` when no `Range` header is present, or raises `ValueError` for
    unsatisfiable/malformed ranges so callers can respond with HTTP 416.
    """
    if not range_header or not range_header.strip():
        return None
    m = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", range_header, flags=re.IGNORECASE)
    if m is None:
        raise ValueError(f"Unsupported Range header: {range_header!r}")
    start_s, end_s = m.group(1), m.group(2)
    if not start_s and not end_s:
        raise ValueError("Empty byte range.")
    if not start_s:
        suffix_len = int(end_s)
        if suffix_len <= 0 or total_size <= 0:
            raise ValueError("Invalid suffix byte range.")
        start = max(0, total_size - suffix_len)
        end = total_size - 1
        return ByteRangeSpec(start=start, end=end)
    start = int(start_s)
    end = int(end_s) if end_s else (total_size - 1)
    if start < 0 or end < start or start >= total_size:
        raise ValueError(f"Range {start}-{end} outside size {total_size}.")
    return ByteRangeSpec(start=start, end=min(end, total_size - 1))


def _is_non_seedable_filename(filename: str) -> bool:
    """Return True for hidden files, temp artifacts, and shard sidecar manifests."""
    return (
        not filename
        or filename.startswith(".")
        or filename.endswith((".tmp", ".part", ".shard.json"))
    )


def _has_partial_shard_sidecar(file_path: Path) -> bool:
    """Return True if `file_path` has an accompanying `.shard.json` partial manifest."""
    try:
        return (file_path.parent / f".{file_path.name}.shard.json").is_file()
    except OSError:
        return False


def _fast_sha256_prefix(file_path: Path, sample_bytes: int = 65536) -> str:
    """Compute a 16-char hex digest of header + file size without hashing multi-GB files."""
    st = file_path.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode("ascii"))
    with file_path.open("rb") as fh:
        h.update(fh.read(sample_bytes))
    return h.hexdigest()[:16]


class LanModelSeeder:
    """Lists and safely resolves cached model files within a bounded `models_dir`."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir: Path = models_dir.resolve()

    def resolve_safe_file(self, rel_path: str) -> Path:
        """Resolve `rel_path` strictly inside `self.models_dir`, rejecting traversal."""
        cleaned = (rel_path or "").strip().replace("\\", "/").lstrip("/")
        if not cleaned or ".." in Path(cleaned).parts:
            raise PermissionError("Path traversal rejected in LAN seed request.")
        candidate = (self.models_dir / cleaned).resolve()
        if not candidate.is_relative_to(self.models_dir):
            raise PermissionError("Target file escapes models directory.")
        if _is_non_seedable_filename(candidate.name):
            raise PermissionError(f"File '{candidate.name}' is not shareable.")
        if candidate.suffix.lower() not in _ALLOWED_SEED_SUFFIXES:
            raise PermissionError(f"File extension {candidate.suffix!r} is not shareable.")
        if not candidate.is_file():
            raise FileNotFoundError(f"Seed file not found: {cleaned}")
        if _has_partial_shard_sidecar(candidate):
            raise PermissionError(
                f"Partial GGUF shard '{candidate.name}' cannot be seeded as a complete file."
            )
        return candidate

    def build_manifest(self, *, peer_id: str, room_id: str) -> SeedManifestResponse:
        """Scan `self.models_dir` cleanly without following outside symlinks."""
        entries: list[SeedFileEntry] = []
        if not self.models_dir.is_dir():
            return SeedManifestResponse(peer_id=peer_id, room_id=room_id, files=entries)

        for root, dirs, files in os.walk(self.models_dir, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            root_path = Path(root).resolve()
            if not root_path.is_relative_to(self.models_dir):
                continue
            for fname in sorted(files):
                if _is_non_seedable_filename(fname):
                    continue
                fpath = (root_path / fname).resolve()
                if not fpath.is_file() or not fpath.is_relative_to(self.models_dir):
                    continue
                if fpath.suffix.lower() not in _ALLOWED_SEED_SUFFIXES:
                    continue
                if _has_partial_shard_sidecar(fpath):
                    continue
                size = int(fpath.stat().st_size)
                if size <= 0:
                    continue
                rel = fpath.relative_to(self.models_dir).as_posix()
                entries.append(
                    SeedFileEntry(
                        rel_path=rel,
                        size_bytes=size,
                        sha256_prefix=_fast_sha256_prefix(fpath),
                    )
                )
        return SeedManifestResponse(peer_id=peer_id, room_id=room_id, files=entries)


def _normalize_seed_rel_path(raw_path: str) -> str:
    """Normalize a relative model path for repo-scoped manifest matching."""
    return (raw_path or "").strip().replace("\\", "/").lstrip("/")


async def try_prefetch_from_lan_peers(
    *,
    peer_urls: Iterable[str],
    target_filename: str,
    dest_path: Path,
    room_auth_token: str,
    byte_range: tuple[int, int] | None = None,
    timeout_seconds: float = 10.0,
) -> Path | None:
    """Attempt to download a model file (or byte range) from an authenticated LAN peer.

    `target_filename` must match a manifest entry's normalized relative path inside
    `models_dir` (exact repo-scoped match, never a bare basename fallback). Returns
    `dest_path` on success after verifying `Content-Length`, transferred byte count,
    and `sha256_prefix`, or `None` so the caller falls back cleanly.
    """
    if not room_auth_token or not room_auth_token.strip():
        return None
    normalized_target = _normalize_seed_rel_path(target_filename)
    if (
        not normalized_target
        or ".." in Path(normalized_target).parts
        or _is_non_seedable_filename(Path(normalized_target).name)
    ):
        return None
    if byte_range is not None:
        req_start, req_end = int(byte_range[0]), int(byte_range[1])
        if req_start < 0 or req_end < req_start:
            return None

    headers: dict[str, str] = {"X-ShardAi-Room-Auth": room_auth_token.strip()}
    timeout = httpx.Timeout(timeout_seconds, connect=min(3.0, timeout_seconds))

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        for base_url in peer_urls:
            base = base_url.strip().rstrip("/")
            if not base:
                continue
            tmp_path = dest_path.with_name(f"{dest_path.name}.lanseed.tmp")
            replaced = False
            try:
                man_resp = await client.get(f"{base}/p2p/seed/manifest", headers=headers)
                if man_resp.status_code != 200:
                    continue
                manifest = SeedManifestResponse.model_validate(man_resp.json())
                matched = next(
                    (
                        f
                        for f in manifest.files
                        if _normalize_seed_rel_path(f.rel_path) == normalized_target
                    ),
                    None,
                )
                if matched is None or _is_non_seedable_filename(Path(matched.rel_path).name):
                    continue

                req_headers = dict(headers)
                clamped_end = 0
                req_start = 0
                if byte_range is not None:
                    req_start, req_end = int(byte_range[0]), int(byte_range[1])
                    if req_start >= matched.size_bytes:
                        continue
                    clamped_end = min(req_end, matched.size_bytes - 1)
                    expected_bytes = (clamped_end - req_start) + 1
                    req_headers["Range"] = f"bytes={req_start}-{clamped_end}"
                else:
                    expected_bytes = matched.size_bytes

                await asyncio.to_thread(dest_path.parent.mkdir, parents=True, exist_ok=True)
                await asyncio.to_thread(tmp_path.unlink, missing_ok=True)

                async with client.stream(
                    "GET",
                    f"{base}/p2p/seed/file",
                    params={"rel_path": matched.rel_path},
                    headers=req_headers,
                ) as stream_resp:
                    expected_status = 206 if byte_range is not None else 200
                    if stream_resp.status_code != expected_status:
                        continue

                    raw_cl = stream_resp.headers.get("content-length")
                    if raw_cl is None:
                        logger.debug(
                            "LAN peer seed response missing Content-Length from %s", base
                        )
                        continue
                    try:
                        content_len = int(raw_cl.strip())
                    except ValueError:
                        logger.debug(
                            "LAN peer seed invalid Content-Length %r from %s", raw_cl, base
                        )
                        continue
                    if content_len != expected_bytes:
                        logger.debug(
                            "LAN peer seed Content-Length mismatch for '%s': got %d, expected %d",
                            matched.rel_path,
                            content_len,
                            expected_bytes,
                        )
                        continue

                    if byte_range is not None:
                        raw_cr = stream_resp.headers.get("content-range", "")
                        expected_cr = f"bytes {req_start}-{clamped_end}/{matched.size_bytes}"
                        if raw_cr.strip().lower() != expected_cr.lower():
                            logger.debug(
                                "LAN peer seed Content-Range mismatch for '%s': got %r, expected %r",
                                matched.rel_path,
                                raw_cr,
                                expected_cr,
                            )
                            continue

                    bytes_written = 0
                    exceeded = False
                    out_fh = await asyncio.to_thread(tmp_path.open, "wb")
                    try:
                        async for chunk in stream_resp.aiter_bytes(_MAX_SEED_CHUNK_BYTES):
                            if not chunk:
                                continue
                            bytes_written += len(chunk)
                            if bytes_written > expected_bytes:
                                exceeded = True
                                break
                            await asyncio.to_thread(out_fh.write, chunk)
                    finally:
                        try:
                            await asyncio.to_thread(out_fh.close)
                        except BaseException:
                            out_fh.close()
                            raise

                    if exceeded or bytes_written != expected_bytes:
                        logger.debug(
                            "LAN peer seed byte count mismatch for '%s': wrote %d, expected %d",
                            matched.rel_path,
                            bytes_written,
                            expected_bytes,
                        )
                        continue

                if byte_range is None:
                    actual_prefix = await asyncio.to_thread(_fast_sha256_prefix, tmp_path)
                    if not hmac.compare_digest(actual_prefix, matched.sha256_prefix):
                        logger.warning(
                            "LAN peer seed sha256_prefix mismatch for '%s' from %s",
                            matched.rel_path,
                            base,
                        )
                        continue
                elif req_start == 0 and bytes_written >= min(65536, matched.size_bytes):
                    def _compute_range_prefix() -> str:
                        h = hashlib.sha256()
                        h.update(str(matched.size_bytes).encode("ascii"))
                        with tmp_path.open("rb") as fh:
                            h.update(fh.read(65536))
                        return h.hexdigest()[:16]

                    actual_prefix = await asyncio.to_thread(_compute_range_prefix)
                    if not hmac.compare_digest(actual_prefix, matched.sha256_prefix):
                        logger.warning(
                            "LAN peer seed range sha256_prefix mismatch for '%s' from %s",
                            matched.rel_path,
                            base,
                        )
                        continue

                def _finalize_replace() -> None:
                    os.replace(tmp_path, dest_path)
                    if byte_range is None:
                        sidecar = dest_path.parent / f".{dest_path.name}.shard.json"
                        sidecar.unlink(missing_ok=True)

                await asyncio.to_thread(_finalize_replace)
                replaced = True
                logger.info(
                    "Pre-fetched '%s' (%d bytes) over LAN peer seed %s",
                    matched.rel_path,
                    bytes_written,
                    base,
                )
                return dest_path
            except Exception as exc:
                logger.debug("LAN peer seed fetch skipped for %s: %s", base, exc)
            finally:
                if not replaced:
                    try:
                        await asyncio.to_thread(tmp_path.unlink, missing_ok=True)
                    except BaseException:
                        tmp_path.unlink(missing_ok=True)
    return None


_MAX_HTTP_HEADER_BYTES: int = 16 * 1024
_STREAM_READ_CHUNK_BYTES: int = 256 * 1024


class LanSeedHttpServer:
    """Dedicated read-only HTTP Range server exposing cached models to authenticated LAN peers.

    Unlike the control/gateway FastAPI app (which binds strictly to `127.0.0.1`), this
    server binds on `bind_host` (e.g. `0.0.0.0` in LAN/Hybrid mode) and exposes ONLY:
    - `GET /p2p/seed/manifest`
    - `GET /p2p/seed/file?rel_path=...`
    Every request is authenticated with constant-time `X-ShardAi-Room-Auth` verification
    and sandboxed inside `models_dir` via `LanModelSeeder.resolve_safe_file`.
    """

    def __init__(
        self,
        *,
        models_dir: Path,
        peer_id_fn: Callable[[], str],
        room_id_fn: Callable[[], str],
        room_hash_fn: Callable[[], str],
    ) -> None:
        self._models_dir: Path = models_dir.resolve()
        self._peer_id_fn = peer_id_fn
        self._room_id_fn = room_id_fn
        self._room_hash_fn = room_hash_fn
        self._server: asyncio.AbstractServer | None = None
        self.port: int | None = None

    async def start(self, bind_host: str = "0.0.0.0", port: int = 0) -> int:
        """Start listening on `bind_host:port` and return the actual bound TCP port."""
        await self.stop()
        self._server = await asyncio.start_server(
            self._handle_client,
            host=bind_host,
            port=port,
        )
        sockets = self._server.sockets or []
        if not sockets:
            await self.stop()
            raise RuntimeError("LanSeedHttpServer failed to acquire a listening socket.")
        self.port = int(sockets[0].getsockname()[1])
        logger.info("LAN model seed HTTP server listening on %s:%d", bind_host, self.port)
        return self.port

    async def stop(self) -> None:
        """Stop listening and close server sockets deterministically."""
        srv = self._server
        self._server = None
        self.port = None
        if srv is not None:
            srv.close()
            try:
                await asyncio.wait_for(srv.wait_closed(), timeout=2.0)
            except Exception:
                pass

    @staticmethod
    async def _send_json_or_error(
        writer: asyncio.StreamWriter,
        status_code: int,
        reason: str,
        body: bytes,
        content_type: str = "application/json",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        headers = [
            f"HTTP/1.1 {status_code} {reason}",
            f"Content-Type: {content_type}",
            f"Content-Length: {len(body)}",
            "Connection: close",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                headers.append(f"{k}: {v}")
        raw = ("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body
        writer.write(raw)
        await writer.drain()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_hdr = bytearray()
            while b"\r\n\r\n" not in raw_hdr:
                chunk = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                if not chunk:
                    return
                raw_hdr.extend(chunk)
                if len(raw_hdr) > _MAX_HTTP_HEADER_BYTES:
                    await self._send_json_or_error(
                        writer, 431, "Request Header Fields Too Large", b'{"detail":"Headers too large"}'
                    )
                    return

            head_bytes = bytes(raw_hdr.split(b"\r\n\r\n", 1)[0])
            lines = head_bytes.decode("latin-1").split("\r\n")
            if not lines or len(lines[0].split(" ")) < 2:
                await self._send_json_or_error(writer, 400, "Bad Request", b'{"detail":"Bad request"}')
                return

            method, target = lines[0].split(" ", 2)[:2]
            if method.upper() != "GET":
                await self._send_json_or_error(
                    writer, 405, "Method Not Allowed", b'{"detail":"Method not allowed"}'
                )
                return

            req_headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    req_headers[k.strip().lower()] = v.strip()

            room_hash = self._room_hash_fn()
            if not verify_lan_seed_token(req_headers.get("x-shardai-room-auth"), room_hash):
                await self._send_json_or_error(
                    writer, 403, "Forbidden", b'{"detail":"Invalid or missing X-ShardAi-Room-Auth"}'
                )
                return

            parsed = urlsplit(target)
            seeder = LanModelSeeder(self._models_dir)
            if parsed.path == "/p2p/seed/manifest":
                peer_id = self._peer_id_fn()
                room_id = self._room_id_fn()
                manifest = await asyncio.to_thread(
                    seeder.build_manifest,
                    peer_id=peer_id,
                    room_id=room_id,
                )
                await self._send_json_or_error(
                    writer,
                    200,
                    "OK",
                    manifest.model_dump_json().encode("utf-8"),
                )
                return

            if parsed.path != "/p2p/seed/file":
                await self._send_json_or_error(writer, 404, "Not Found", b'{"detail":"Not found"}')
                return

            query = parse_qs(parsed.query, keep_blank_values=False)
            rel_path = (query.get("rel_path") or [""])[0]
            try:
                file_path = await asyncio.to_thread(seeder.resolve_safe_file, rel_path)
            except PermissionError as perm_exc:
                await self._send_json_or_error(
                    writer,
                    403,
                    "Forbidden",
                    json.dumps({"detail": str(perm_exc)}).encode("utf-8"),
                )
                return
            except FileNotFoundError:
                await self._send_json_or_error(
                    writer, 404, "Not Found", b'{"detail":"Seed file not found"}'
                )
                return

            total_size = await asyncio.to_thread(lambda: int(file_path.stat().st_size))
            try:
                byte_range = parse_http_range_header(req_headers.get("range"), total_size)
            except ValueError as range_exc:
                await self._send_json_or_error(
                    writer,
                    416,
                    "Range Not Satisfiable",
                    json.dumps({"detail": str(range_exc)}).encode("utf-8"),
                    extra_headers={"Content-Range": f"bytes */{total_size}"},
                )
                return

            start_pos = 0 if byte_range is None else byte_range.start
            remaining = total_size if byte_range is None else byte_range.length
            status_code = 206 if byte_range is not None else 200
            reason = "Partial Content" if byte_range is not None else "OK"
            resp_hdrs = [
                f"HTTP/1.1 {status_code} {reason}",
                "Content-Type: application/octet-stream",
                "Accept-Ranges: bytes",
                f"Content-Length: {remaining}",
                "Connection: close",
            ]
            if byte_range is not None:
                resp_hdrs.append(
                    f"Content-Range: bytes {byte_range.start}-{byte_range.end}/{total_size}"
                )
            writer.write(("\r\n".join(resp_hdrs) + "\r\n\r\n").encode("ascii"))
            await writer.drain()

            def _open_and_seek() -> BinaryIO:
                handle = file_path.open("rb")
                try:
                    handle.seek(start_pos)
                    return handle
                except Exception:
                    handle.close()
                    raise

            fh = await asyncio.to_thread(_open_and_seek)
            try:
                left = remaining
                while left > 0:
                    data = await asyncio.to_thread(
                        fh.read, min(_STREAM_READ_CHUNK_BYTES, left)
                    )
                    if not data:
                        break
                    left -= len(data)
                    writer.write(data)
                    await writer.drain()
            finally:
                try:
                    await asyncio.to_thread(fh.close)
                except BaseException:
                    fh.close()
                    raise
        except Exception as exc:
            logger.debug("LanSeedHttpServer client connection error: %s", exc)
        finally:
            try:
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
            except Exception:
                pass

