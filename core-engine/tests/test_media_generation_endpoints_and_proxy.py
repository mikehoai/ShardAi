"""Tests for Issue #119: strict media_kind guards and full non-Head P2P media proxy."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any
import uuid

os.environ.setdefault("SHARDAI_OFFLINE_MODE", "true")

from fastapi import HTTPException
from fastapi.testclient import TestClient
import httpx
from PIL import Image
import pytest

from main import LocalNodeRuntime, MAX_P2P_MEDIA_ARTIFACT_BYTES, app, runtime
from models.media_generator import (
    GeneratedMediaArtifact,
    MAX_INLINE_P2P_MEDIA_BYTES,
    format_generated_media_markdown,
)
from models.shard_runner import ShardModelRunner
from p2p.serializer import (
    MAX_DECODED_TOKEN_TEXT_BYTES,
    InferenceRequestFrame,
    deserialize_decoded_token,
    deserialize_inference_request,
    serialize_decoded_token,
    serialize_inference_request,
)
from shard_engine.schemas import NetworkMode, NodeState, PeerNodeInfo, PeerRole

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_runtime_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    worker_media_dir = tmp_path / "worker_media"
    worker_media_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SHARDAI_MEDIA_DIR", str(worker_media_dir))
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
    yield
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


def _make_sample_png_data_url(color: tuple[int, int, int] = (30, 140, 210)) -> str:
    img = Image.new("RGB", (32, 32), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _make_valid_png_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_serializer_media_params_roundtrip_validation_and_token_caps() -> None:
    """Verify `media_params` serialization/validation and `DecodedTokenFrame` payload bounds."""
    req_id = str(uuid.uuid4())
    params = {
        "media_kind": "image",
        "n": 2,
        "width": 640,
        "height": 384,
        "negative_prompt": "blurry, watermark",
        "steps": 12,
        "guidance_scale": 6.5,
        "num_frames": None,
    }
    raw = serialize_inference_request(
        request_id=req_id,
        requester_ip="127.0.0.1",
        requester_port=49155,
        prompt="A misty alpine lake",
        messages=None,
        max_tokens=64,
        media_params=params,
    )
    frame = deserialize_inference_request(raw)
    assert isinstance(frame, InferenceRequestFrame)
    assert frame.media_params == params

    # Reject unknown or out-of-range media_params fields
    for bad_params in (
        {"media_kind": "audio"},
        {"media_kind": "image", "n": 0},
        {"media_kind": "image", "n": 11},
        {"media_kind": "image", "n": True},
        {"media_kind": "image", "width": 0},
        {"media_kind": "image", "height": 99999},
        {"media_kind": "image", "steps": 0},
        {"media_kind": "image", "guidance_scale": float("nan")},
        {"media_kind": "video", "num_frames": 0},
        {"media_kind": "image", "unexpected": "x"},
    ):
        with pytest.raises(ValueError):
            serialize_inference_request(
                request_id=req_id,
                requester_ip="127.0.0.1",
                requester_port=49155,
                prompt="test",
                media_params=bad_params,
            )

    # DecodedTokenFrame payload cap check
    tok_bytes = serialize_decoded_token(req_id, 0, 0, "ok", True)
    assert deserialize_decoded_token(tok_bytes).token_text == "ok"
    with pytest.raises(ValueError):
        serialize_decoded_token(req_id, 0, 0, "x" * (MAX_DECODED_TOKEN_TEXT_BYTES + 1), True)


def test_format_generated_media_markdown_inline_never_falls_back_to_loopback(tmp_path: Path) -> None:
    """`embed_inline_data_url=True` must never fall back to `http://127.0.0.1:8000/...`."""
    missing_art = GeneratedMediaArtifact(
        media_id="gen_missing0001",
        filename="gen_missing0001.mp4",
        media_kind="video",
        mime_type="video/mp4",
        file_path=tmp_path / "gen_missing0001.mp4",
        width=480,
        height=320,
        num_frames=17,
    )
    with pytest.raises(FileNotFoundError):
        format_generated_media_markdown(missing_art, embed_inline_data_url=True)

    oversize_path = tmp_path / "gen_oversize0001.mp4"
    with oversize_path.open("wb") as fh:
        fh.truncate(MAX_INLINE_P2P_MEDIA_BYTES + 1024)
    oversize_art = GeneratedMediaArtifact(
        media_id="gen_oversize0001",
        filename="gen_oversize0001.mp4",
        media_kind="video",
        mime_type="video/mp4",
        file_path=oversize_path,
        width=480,
        height=320,
        num_frames=17,
    )
    with pytest.raises(ValueError, match="exceeds inline limit"):
        format_generated_media_markdown(oversize_art, embed_inline_data_url=True)


def test_cross_kind_media_rejection_head_and_non_head() -> None:
    """Reject `/v1/images/generations` on video models and `/v1/videos/generations` on image models."""
    headers = {"Authorization": "Bearer sk-shard-kind-guard"}
    runtime.state = NodeState.RUNNING
    runtime.session_token = "sk-shard-kind-guard"
    runtime.total_layers = 32
    runtime.n_layers = 16
    runtime.is_swarm_ready = True
    runtime.coverage_percent = 100.0

    # 1. Head node running VIDEO model rejects /v1/images/generations with 400
    runtime.node_id = "head-video"
    runtime.model_id = "city96/Wan2.1-T2V-1.4B-gguf"
    runtime.shard_layer_start = 0
    runtime.shard_layer_end = 31
    runtime.model_runner = ShardModelRunner(
        model_id="city96/Wan2.1-T2V-1.4B-gguf",
        shard_layer_start=0,
        shard_layer_end=31,
        total_layers=32,
    )
    res_img_on_vid_head = client.post(
        "/v1/images/generations",
        headers=headers,
        json={"prompt": "A red barn"},
    )
    assert res_img_on_vid_head.status_code == 400
    assert res_img_on_vid_head.json()["error"]["code"] == "model_not_image_generator"

    # 2. Non-Head node running VIDEO model (with Head peer registered) rejects /v1/images/generations
    runtime.model_runner.release()
    runtime.node_id = "worker-video"
    runtime.shard_layer_start = 16
    runtime.shard_layer_end = 31
    runtime.peers = [
        PeerNodeInfo(
            peer_id="head-video",
            ip_address="127.0.0.1",
            port=49901,
            shard_layer_start=0,
            shard_layer_end=15,
            role=PeerRole.PRIMARY,
        )
    ]
    runtime.model_runner = ShardModelRunner(
        model_id="city96/Wan2.1-T2V-1.4B-gguf",
        shard_layer_start=16,
        shard_layer_end=31,
        total_layers=32,
    )
    res_img_on_vid_worker = client.post(
        "/v1/images/generations",
        headers=headers,
        json={"prompt": "A red barn"},
    )
    assert res_img_on_vid_worker.status_code == 400
    assert res_img_on_vid_worker.json()["error"]["code"] == "model_not_image_generator"

    # 3. Head node running IMAGE model rejects /v1/videos/generations with 400
    runtime.model_runner.release()
    runtime.node_id = "head-image"
    runtime.model_id = "city96/FLUX.1-schnell-gguf"
    runtime.shard_layer_start = 0
    runtime.shard_layer_end = 31
    runtime.peers = []
    runtime.model_runner = ShardModelRunner(
        model_id="city96/FLUX.1-schnell-gguf",
        shard_layer_start=0,
        shard_layer_end=31,
        total_layers=32,
    )
    res_vid_on_img_head = client.post(
        "/v1/videos/generations",
        headers=headers,
        json={"prompt": "Ocean waves"},
    )
    assert res_vid_on_img_head.status_code == 400
    assert res_vid_on_img_head.json()["error"]["code"] == "model_not_video_generator"

    # 4. Non-Head node running IMAGE model (with Head peer registered) rejects /v1/videos/generations
    runtime.model_runner.release()
    runtime.node_id = "worker-image"
    runtime.shard_layer_start = 16
    runtime.shard_layer_end = 31
    runtime.peers = [
        PeerNodeInfo(
            peer_id="head-image",
            ip_address="127.0.0.1",
            port=49902,
            shard_layer_start=0,
            shard_layer_end=15,
            role=PeerRole.PRIMARY,
        )
    ]
    runtime.model_runner = ShardModelRunner(
        model_id="city96/FLUX.1-schnell-gguf",
        shard_layer_start=16,
        shard_layer_end=31,
        total_layers=32,
    )
    res_vid_on_img_worker = client.post(
        "/v1/videos/generations",
        headers=headers,
        json={"prompt": "Ocean waves"},
    )
    assert res_vid_on_img_worker.status_code == 400
    assert res_vid_on_img_worker.json()["error"]["code"] == "model_not_video_generator"


@pytest.mark.asyncio
async def test_non_head_image_generation_proxy_forwards_params_n_b64_json_and_local_urls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-Head peer forwards n=2, size, negative_prompt, steps, guidance_scale and serves local URLs."""
    head_media_dir = tmp_path / "head_media"
    head_media_dir.mkdir(parents=True, exist_ok=True)

    head = LocalNodeRuntime()
    captured_calls: list[dict[str, Any]] = []
    try:
        head.state = NodeState.RUNNING
        head.node_id = "flux-head-0-15"
        head.model_id = "city96/FLUX.1-schnell-gguf"
        head.shard_layer_start = 0
        head.shard_layer_end = 15
        head.total_layers = 32
        head.n_layers = 16
        head.is_swarm_ready = True
        head.coverage_percent = 100.0
        head.model_runner = ShardModelRunner(
            model_id="city96/FLUX.1-schnell-gguf",
            shard_layer_start=0,
            shard_layer_end=15,
            total_layers=32,
        )

        call_counter = 0

        def _fake_generate_media(**kwargs: Any) -> GeneratedMediaArtifact:
            nonlocal call_counter
            call_counter += 1
            captured_calls.append(kwargs)
            w = int(kwargs.get("width") or 512)
            h = int(kwargs.get("height") or 512)
            color = (220, 40, 40) if call_counter % 2 == 1 else (40, 60, 220)
            png_bytes = _make_valid_png_bytes(w, h, color)
            stem = f"gen_head_img_{call_counter:04d}"
            filename = f"{stem}.png"
            out_path = head_media_dir / filename
            out_path.write_bytes(png_bytes)
            return GeneratedMediaArtifact(
                media_id=stem,
                filename=filename,
                media_kind="image",
                mime_type="image/png",
                file_path=out_path,
                width=w,
                height=h,
                num_frames=1,
            )

        monkeypatch.setattr(head.model_runner, "generate_media", _fake_generate_media)

        runtime.state = NodeState.RUNNING
        runtime.node_id = "flux-worker-16-31"
        runtime.model_id = "city96/FLUX.1-schnell-gguf"
        runtime.session_token = "sk-shard-img-proxy"
        runtime.shard_layer_start = 16
        runtime.shard_layer_end = 31
        runtime.total_layers = 32
        runtime.n_layers = 16
        runtime.is_swarm_ready = True
        runtime.coverage_percent = 100.0
        runtime.model_runner = ShardModelRunner(
            model_id="city96/FLUX.1-schnell-gguf",
            shard_layer_start=16,
            shard_layer_end=31,
            total_layers=32,
        )

        head_port = await head.start_p2p_listener(0, network_mode=NetworkMode.LAN)
        worker_port = await runtime.start_p2p_listener(0, network_mode=NetworkMode.LAN)

        head.peers = [
            PeerNodeInfo(
                peer_id="flux-worker-16-31",
                ip_address="127.0.0.1",
                port=worker_port,
                shard_layer_start=16,
                shard_layer_end=31,
                role=PeerRole.PRIMARY,
            )
        ]
        runtime.peers = [
            PeerNodeInfo(
                peer_id="flux-head-0-15",
                ip_address="127.0.0.1",
                port=head_port,
                shard_layer_start=0,
                shard_layer_end=15,
                role=PeerRole.PRIMARY,
            )
        ]

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8000"
        ) as async_client:
            # 1. `response_format="b64_json"` with n=2 + custom size/steps/guidance/negative_prompt
            b64_res = await async_client.post(
                "/v1/images/generations",
                headers={"Authorization": "Bearer sk-shard-img-proxy"},
                json={
                    "prompt": "Cyberpunk tram in rain",
                    "negative_prompt": "lowres, blurry",
                    "n": 2,
                    "size": "640x384",
                    "steps": 14,
                    "guidance_scale": 6.5,
                    "response_format": "b64_json",
                },
            )
            assert b64_res.status_code == 200
            b64_data = b64_res.json()["data"]
            assert len(b64_data) == 2
            for item in b64_data:
                assert "b64_json" in item
                assert "url" not in item
                raw_png = base64.b64decode(item["b64_json"], validate=True)
                assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")
                with Image.open(io.BytesIO(raw_png)) as im:
                    assert im.size == (640, 384)

            assert len(captured_calls) == 2
            for call in captured_calls:
                assert call["prompt"] == "Cyberpunk tram in rain"
                assert call["negative_prompt"] == "lowres, blurry"
                assert call["width"] == 640
                assert call["height"] == 384
                assert call["num_inference_steps"] == 14
                assert call["guidance_scale"] == 6.5

            # 2. `response_format="url"` with n=2 -> persisted in non-Head media_dir & served 200 OK
            url_res = await async_client.post(
                "/v1/images/generations",
                headers={"Authorization": "Bearer sk-shard-img-proxy"},
                json={
                    "prompt": "Alpine sunrise",
                    "n": 2,
                    "size": "320x256",
                    "steps": 6,
                    "guidance_scale": 3.0,
                    "response_format": "url",
                },
            )
            assert url_res.status_code == 200
            url_data = url_res.json()["data"]
            assert len(url_data) == 2
            seen_filenames: set[str] = set()
            for item in url_data:
                assert item["url"].startswith(f"{runtime.api_base_url}/media/gen_")
                filename = item["url"].rsplit("/", 1)[-1]
                assert filename not in seen_filenames
                seen_filenames.add(filename)
                media_get = await async_client.get(f"/v1/media/{filename}")
                assert media_get.status_code == 200
                assert media_get.headers["content-type"] == "image/png"
                assert media_get.content.startswith(b"\x89PNG\r\n\x1a\n")
                with Image.open(io.BytesIO(media_get.content)) as im:
                    assert im.size == (320, 256)

            # 3. Direct P2P mismatch guard on Head stream_p2p_pipeline_tokens
            with pytest.raises(HTTPException) as exc_info:
                async for _ in head.stream_p2p_pipeline_tokens(
                    prompt="mismatch",
                    max_tokens=16,
                    media_params={"media_kind": "video", "n": 1, "width": 480, "height": 320},
                ):
                    pass
            assert exc_info.value.status_code == 400
    finally:
        await head.stop_p2p_listener()
        await runtime.stop_p2p_listener()
        if head.model_runner is not None:
            head.model_runner.release()


@pytest.mark.asyncio
async def test_non_head_large_video_over_24mib_proxy_returns_reachable_local_url_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-Head proxy transfers >24 MiB MP4 via chunked frames, serves 200/206 locally, and rejects >128 MiB."""
    head_media_dir = tmp_path / "head_video_media"
    head_media_dir.mkdir(parents=True, exist_ok=True)

    large_size = MAX_INLINE_P2P_MEDIA_BYTES + (1024 * 1024) + 123  # 25 MiB + 123 B
    mp4_header = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    large_mp4_bytes = mp4_header + (b"\xAB" * (large_size - len(mp4_header)))
    large_mp4_path = head_media_dir / "gen_large_head_vid.mp4"
    large_mp4_path.write_bytes(large_mp4_bytes)

    oversize_mp4_path = head_media_dir / "gen_too_big_vid.mp4"
    with oversize_mp4_path.open("wb") as fh:
        fh.truncate(MAX_P2P_MEDIA_ARTIFACT_BYTES + 4096)

    head = LocalNodeRuntime()
    captured_video_calls: list[dict[str, Any]] = []
    use_oversize = False
    try:
        head.state = NodeState.RUNNING
        head.node_id = "wan-head-0-15"
        head.model_id = "city96/Wan2.1-T2V-1.4B-gguf"
        head.shard_layer_start = 0
        head.shard_layer_end = 15
        head.total_layers = 32
        head.n_layers = 16
        head.is_swarm_ready = True
        head.coverage_percent = 100.0
        head.model_runner = ShardModelRunner(
            model_id="city96/Wan2.1-T2V-1.4B-gguf",
            shard_layer_start=0,
            shard_layer_end=15,
            total_layers=32,
        )

        def _fake_generate_video(**kwargs: Any) -> GeneratedMediaArtifact:
            captured_video_calls.append(kwargs)
            target_path = oversize_mp4_path if use_oversize else large_mp4_path
            return GeneratedMediaArtifact(
                media_id=target_path.stem,
                filename=target_path.name,
                media_kind="video",
                mime_type="video/mp4",
                file_path=target_path,
                width=int(kwargs.get("width") or 480),
                height=int(kwargs.get("height") or 320),
                num_frames=int(kwargs.get("num_frames") or 17),
            )

        monkeypatch.setattr(head.model_runner, "generate_media", _fake_generate_video)

        runtime.state = NodeState.RUNNING
        runtime.node_id = "wan-worker-16-31"
        runtime.model_id = "city96/Wan2.1-T2V-1.4B-gguf"
        runtime.session_token = "sk-shard-large-vid"
        runtime.shard_layer_start = 16
        runtime.shard_layer_end = 31
        runtime.total_layers = 32
        runtime.n_layers = 16
        runtime.is_swarm_ready = True
        runtime.coverage_percent = 100.0
        runtime.model_runner = ShardModelRunner(
            model_id="city96/Wan2.1-T2V-1.4B-gguf",
            shard_layer_start=16,
            shard_layer_end=31,
            total_layers=32,
        )

        head_port = await head.start_p2p_listener(0, network_mode=NetworkMode.LAN)
        worker_port = await runtime.start_p2p_listener(0, network_mode=NetworkMode.LAN)

        head.peers = [
            PeerNodeInfo(
                peer_id="wan-worker-16-31",
                ip_address="127.0.0.1",
                port=worker_port,
                shard_layer_start=16,
                shard_layer_end=31,
                role=PeerRole.PRIMARY,
            )
        ]
        runtime.peers = [
            PeerNodeInfo(
                peer_id="wan-head-0-15",
                ip_address="127.0.0.1",
                port=head_port,
                shard_layer_start=0,
                shard_layer_end=15,
                role=PeerRole.PRIMARY,
            )
        ]

        ref_frame = _make_sample_png_data_url((40, 180, 90))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8000"
        ) as async_client:
            # 1. `/v1/videos/generations` on non-Head with >24 MiB MP4 + I2V + full params
            res = await async_client.post(
                "/v1/videos/generations",
                headers={"Authorization": "Bearer sk-shard-large-vid"},
                json={
                    "prompt": "Slow pan across neon harbor",
                    "negative_prompt": "flicker, artifacts",
                    "image_url": ref_frame,
                    "size": "640x360",
                    "num_frames": 25,
                    "steps": 18,
                    "guidance_scale": 5.5,
                },
            )
            assert res.status_code == 200
            vid_entry = res.json()["data"][0]
            assert vid_entry["url"].startswith(f"{runtime.api_base_url}/media/gen_")
            assert vid_entry["url"].endswith(".mp4")
            assert vid_entry["mime_type"] == "video/mp4"
            assert vid_entry["width"] == 640
            assert vid_entry["height"] == 360
            assert vid_entry["num_frames"] == 25

            assert len(captured_video_calls) == 1
            call = captured_video_calls[0]
            assert call["prompt"] == "Slow pan across neon harbor"
            assert call["negative_prompt"] == "flicker, artifacts"
            assert call["input_image_urls"] == [ref_frame]
            assert call["width"] == 640
            assert call["height"] == 360
            assert call["num_frames"] == 25
            assert call["num_inference_steps"] == 18
            assert call["guidance_scale"] == 5.5

            # Verify the non-Head peer's local GET /v1/media/{filename} serves the full >24 MiB file
            local_filename = vid_entry["url"].rsplit("/", 1)[-1]
            range_res = await async_client.get(
                f"/v1/media/{local_filename}",
                headers={"Range": "bytes=0-31"},
            )
            assert range_res.status_code == 206
            assert range_res.content == large_mp4_bytes[:32]

            full_res = await async_client.get(f"/v1/media/{local_filename}")
            assert full_res.status_code == 200
            assert full_res.headers["content-type"] == "video/mp4"
            assert len(full_res.content) == large_size
            assert full_res.content == large_mp4_bytes

            # 2. Chat-proxy on non-Head with >24 MiB video must chunk inline data URI, never 127.0.0.1 URL
            chat_res = await async_client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-shard-large-vid"},
                json={
                    "model": "city96/Wan2.1-T2V-1.4B-gguf",
                    "messages": [{"role": "user", "content": "Generate harbor clip"}],
                    "stream": False,
                },
            )
            assert chat_res.status_code == 200
            chat_content = chat_res.json()["choices"][0]["message"]["content"]
            assert chat_content.startswith("![Generated Video (480x320, 17 frames)](data:video/mp4;base64,")
            assert "http://127.0.0.1" not in chat_content

            # 3. Artifacts >128 MiB fail cleanly with HTTP 413
            use_oversize = True
            too_big_res = await async_client.post(
                "/v1/videos/generations",
                headers={"Authorization": "Bearer sk-shard-large-vid"},
                json={"prompt": "Too large"},
            )
            assert too_big_res.status_code == 413
    finally:
        await head.stop_p2p_listener()
        await runtime.stop_p2p_listener()
        if head.model_runner is not None:
            head.model_runner.release()
