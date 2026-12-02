"""Regression tests for Issue #120: async Range streaming, RFC 9110 bounds, lifecycle/cache privacy, and image decode ceilings."""

from __future__ import annotations

import asyncio
import base64
import io
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("SHARDAI_OFFLINE_MODE", "true")

import httpx
from PIL import Image
import pytest

from main import _iter_media_byte_range, app, runtime
from models.media_generator import MAX_INPUT_IMAGE_PIXELS, UniversalMediaGenerator
from models.vision_projector import (
    MAX_DECODED_IMAGE_BYTES,
    MAX_ENCODED_IMAGE_B64_CHARS,
    decode_safe_image_data_url,
)
from shard_engine.schemas import NodeState


@pytest.fixture(autouse=True)
def reset_runtime_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    media_dir = tmp_path / "media_out"
    media_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SHARDAI_MEDIA_DIR", str(media_dir))
    runtime.session_token = None
    runtime.is_swarm_ready = False
    runtime.coverage_percent = 0.0
    runtime.peers = []
    runtime.modality = "text"
    runtime.mmproj_path = None
    runtime.pending_token_queues.clear()
    runtime.pending_proxy_queues.clear()
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.memory_manager.release_all()
    runtime.state = NodeState.STOPPED
    runtime.node_id = None
    yield media_dir
    runtime.session_token = None
    runtime.is_swarm_ready = False
    runtime.coverage_percent = 0.0
    runtime.peers = []
    runtime.modality = "text"
    runtime.mmproj_path = None
    runtime.pending_token_queues.clear()
    runtime.pending_proxy_queues.clear()
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.memory_manager.release_all()
    runtime.state = NodeState.STOPPED
    runtime.node_id = None


@pytest.mark.asyncio
async def test_get_generated_media_requires_running_state_and_sets_private_cache_headers(
    reset_runtime_state: Path,
) -> None:
    """Stopped nodes must return 503 on `/v1/media/{filename}`; running nodes serve `private, no-store`."""
    media_file = reset_runtime_state / "gen_testclip01.mp4"
    payload = b"ftypmp42" + b"\x01\x02\x03\x04" * 250
    media_file.write_bytes(payload)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        # Stopped node -> 503 for both full and range requests
        runtime.state = NodeState.STOPPED
        stopped_full = await client.get(f"/v1/media/{media_file.name}")
        assert stopped_full.status_code == 503
        assert stopped_full.json()["error"]["code"] == "swarm_insufficient_ram"

        stopped_range = await client.get(
            f"/v1/media/{media_file.name}",
            headers={"Range": "bytes=0-15"},
        )
        assert stopped_range.status_code == 503

        # Running node -> 200 with private, no-store
        runtime.state = NodeState.RUNNING
        running_full = await client.get(f"/v1/media/{media_file.name}")
        assert running_full.status_code == 200
        assert running_full.headers["cache-control"] == "private, no-store"
        assert running_full.headers["accept-ranges"] == "bytes"
        assert running_full.content == payload


@pytest.mark.asyncio
async def test_get_generated_media_rfc9110_suffix_explicit_and_416_ranges(
    reset_runtime_state: Path,
) -> None:
    """Verify RFC 9110 suffix ranges, clamped open-ended ranges, and 416 responses."""
    runtime.state = NodeState.RUNNING
    media_file = reset_runtime_state / "gen_range01.mp4"
    payload = bytes((i % 251 for i in range(2048)))
    media_file.write_bytes(payload)
    file_size = len(payload)

    empty_file = reset_runtime_state / "gen_empty01.mp4"
    empty_file.write_bytes(b"")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        # 1. Suffix range: last 500 bytes
        suffix_res = await client.get(
            f"/v1/media/{media_file.name}",
            headers={"Range": "bytes=-500"},
        )
        assert suffix_res.status_code == 206
        assert suffix_res.headers["content-range"] == f"bytes 1548-{file_size - 1}/{file_size}"
        assert suffix_res.headers["content-length"] == "500"
        assert suffix_res.headers["accept-ranges"] == "bytes"
        assert suffix_res.headers["cache-control"] == "private, no-store"
        assert suffix_res.content == payload[-500:]

        # 2. Oversized suffix range clamped to full file [0, size-1]
        clamped_suffix = await client.get(
            f"/v1/media/{media_file.name}",
            headers={"Range": "bytes=-999999"},
        )
        assert clamped_suffix.status_code == 206
        assert clamped_suffix.headers["content-range"] == f"bytes 0-{file_size - 1}/{file_size}"
        assert clamped_suffix.headers["content-length"] == str(file_size)
        assert clamped_suffix.headers["cache-control"] == "private, no-store"
        assert clamped_suffix.content == payload

        # 3. Explicit range with end past EOF clamped to size - 1
        clamped_end = await client.get(
            f"/v1/media/{media_file.name}",
            headers={"Range": "bytes=1900-999999"},
        )
        assert clamped_end.status_code == 206
        assert clamped_end.headers["content-range"] == f"bytes 1900-{file_size - 1}/{file_size}"
        assert clamped_end.headers["content-length"] == str(file_size - 1900)
        assert clamped_end.content == payload[1900:]

        # 4. Unsatisfiable & malformed Range headers -> 416 with Content-Range: bytes */{file_size}
        bad_ranges = [
            "bytes=999999999-",
            f"bytes={file_size}-",
            "bytes=100-50",
            "bytes=-0",
            "bytes=invalid",
            "bytes=-",
            "bytes=+0-5",
            "bytes=--5",
            "bytes=0 - 5",
        ]
        for hdr in bad_ranges:
            res = await client.get(f"/v1/media/{media_file.name}", headers={"Range": hdr})
            assert res.status_code == 416, f"Expected 416 for Range={hdr!r}, got {res.status_code}"
            assert res.headers["content-range"] == f"bytes */{file_size}"
            assert res.headers["accept-ranges"] == "bytes"
            assert res.headers["cache-control"] == "private, no-store"

        # 5. Empty 0-byte file with any bytes Range -> 416 with Content-Range: bytes */0
        for hdr in ("bytes=0-", "bytes=-1"):
            res = await client.get(f"/v1/media/{empty_file.name}", headers={"Range": hdr})
            assert res.status_code == 416
            assert res.headers["content-range"] == "bytes */0"
            assert res.headers["accept-ranges"] == "bytes"
            assert res.headers["cache-control"] == "private, no-store"


@pytest.mark.asyncio
async def test_get_generated_media_streams_large_range_nonblocking_via_to_thread(
    reset_runtime_state: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Range: bytes=0-` streams multi-chunk files via `asyncio.to_thread` without blocking concurrent tasks."""
    runtime.state = NodeState.RUNNING
    media_file = reset_runtime_state / "gen_large01.mp4"
    # 3 full 256 KiB chunks + 1234 trailing bytes = 787,666 bytes
    chunk_size = 262_144
    total_size = chunk_size * 3 + 1234
    payload = os.urandom(total_size)
    media_file.write_bytes(payload)

    to_thread_calls = 0
    real_to_thread = asyncio.to_thread

    async def _counting_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _counting_to_thread)

    # Verify direct chunk sizes produced by _iter_media_byte_range
    direct_chunks: list[bytes] = []
    async for chunk in _iter_media_byte_range(media_file, 0, total_size - 1, chunk_size=chunk_size):
        direct_chunks.append(chunk)
    assert [len(c) for c in direct_chunks] == [chunk_size, chunk_size, chunk_size, 1234]
    assert b"".join(direct_chunks) == payload
    assert to_thread_calls >= 5  # open+seek + 4 reads (+ close)

    # Concurrent streaming + background heartbeat task via ASGI
    to_thread_calls = 0
    heartbeat_ticks = 0

    async def _heartbeat() -> None:
        nonlocal heartbeat_ticks
        for _ in range(10):
            heartbeat_ticks += 1
            await asyncio.sleep(0)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        async def _stream_range() -> bytes:
            async with client.stream(
                "GET",
                f"/v1/media/{media_file.name}",
                headers={"Range": "bytes=0-"},
            ) as resp:
                assert resp.status_code == 206
                assert resp.headers["content-range"] == f"bytes 0-{total_size - 1}/{total_size}"
                assert resp.headers["content-length"] == str(total_size)
                assert resp.headers["cache-control"] == "private, no-store"
                chunks: list[bytes] = []
                async for part in resp.aiter_bytes():
                    chunks.append(part)
                return b"".join(chunks)

        streamed_bytes, _ = await asyncio.gather(_stream_range(), _heartbeat())
        assert streamed_bytes == payload
        assert heartbeat_ticks == 10
        assert to_thread_calls >= 5


def test_decode_safe_image_data_url_enforces_pre_decode_b64_and_stat_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject oversized base64 payloads before `b64decode` and oversized local files before `read_bytes`."""
    called_b64 = False

    def _forbid_b64decode(*_args: Any, **_kwargs: Any) -> bytes:
        nonlocal called_b64
        called_b64 = True
        raise AssertionError("base64.b64decode must not be called for oversized or empty payloads")

    monkeypatch.setattr(base64, "b64decode", _forbid_b64decode)

    oversized_b64 = "A" * (MAX_ENCODED_IMAGE_B64_CHARS + 1)
    with pytest.raises(ValueError, match="exceeds"):
        decode_safe_image_data_url(f"data:image/png;base64,{oversized_b64}")
    assert called_b64 is False

    with pytest.raises(ValueError, match="Empty base64"):
        decode_safe_image_data_url("data:image/png;base64,   ")
    assert called_b64 is False

    # Oversized local /v1/media/ file must fail on stat() before read_bytes()
    media_dir = tmp_path / "approved_media"
    media_dir.mkdir(parents=True, exist_ok=True)
    huge_local = media_dir / "gen_huge01.png"
    with huge_local.open("wb") as fh:
        fh.truncate(MAX_DECODED_IMAGE_BYTES + 1)

    called_read_bytes = False
    real_read_bytes = Path.read_bytes

    def _guarded_read_bytes(self: Path) -> bytes:
        nonlocal called_read_bytes
        if self == huge_local.resolve():
            called_read_bytes = True
            raise AssertionError("Path.read_bytes must not be called when st_size exceeds limit")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _guarded_read_bytes)

    with pytest.raises(ValueError, match="exceeds"):
        decode_safe_image_data_url("/v1/media/gen_huge01.png", approved_media_dir=media_dir)
    assert called_read_bytes is False


def test_media_generator_rejects_oversized_input_image_pixels_before_convert(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`UniversalMediaGenerator.generate` rejects `w * h > MAX_INPUT_IMAGE_PIXELS` before `convert('RGB')`."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")

    # 6000x6000 = 36,000,000 pixels (> 33,554,432), below Pillow's default 89.5MP DecompressionBombError
    oversized_img = Image.new("1", (6000, 6000), 0)
    buf = io.BytesIO()
    oversized_img.save(buf, format="PNG")
    oversized_data_url = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
    assert 6000 * 6000 > MAX_INPUT_IMAGE_PIXELS

    convert_called = False
    real_convert = Image.Image.convert

    def _guarded_convert(self: Image.Image, *args: Any, **kwargs: Any) -> Image.Image:
        nonlocal convert_called
        convert_called = True
        return real_convert(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "convert", _guarded_convert)

    gen = UniversalMediaGenerator(
        model_id="city96/FLUX.1-schnell-gguf",
        model_path=None,
        media_kind="image",
        media_dir=tmp_path / "media",
    )
    with pytest.raises(ValueError, match="pixel limit"):
        gen.generate(
            prompt="Test oversized image guard",
            input_image_urls=[oversized_data_url],
        )
    assert convert_called is False

    # Also verify Pillow DecompressionBombError is normalized to ValueError before convert()
    small_img = Image.new("RGB", (8, 8), (10, 20, 30))
    small_buf = io.BytesIO()
    small_img.save(small_buf, format="PNG")
    small_data_url = f"data:image/png;base64,{base64.b64encode(small_buf.getvalue()).decode('ascii')}"

    bomb_exc_cls = getattr(Image, "DecompressionBombError", ValueError)

    def _raise_bomb(*_args: Any, **_kwargs: Any) -> Any:
        raise bomb_exc_cls("simulated decompression bomb")

    monkeypatch.setattr(Image, "open", _raise_bomb)
    with pytest.raises(ValueError, match="pixel bounds"):
        gen.generate(
            prompt="Test decompression bomb normalization",
            input_image_urls=[small_data_url],
        )
    assert convert_called is False
