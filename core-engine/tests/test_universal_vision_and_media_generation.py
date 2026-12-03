"""End-to-end tests for Universal Sharded Vision/Video Understanding & Image/Video Generation."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("SHARDAI_OFFLINE_MODE", "true")

from fastapi.testclient import TestClient
import httpx
from PIL import Image
import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from main import LocalNodeRuntime, app, runtime
from models.downloader import ModelDownloader, compute_model_fingerprint
from models.media_generator import detect_generative_media_kind
from models.shard_runner import ShardModelRunner
from shard_engine.schemas import NetworkMode, NodeState, PeerNodeInfo, PeerRole

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_runtime_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    media_dir = tmp_path / "media_out"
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
    yield
    runtime.session_token = None
    runtime.is_swarm_ready = False
    runtime.coverage_percent = 0.0
    runtime.peers = []
    runtime.modality = "text"
    runtime.mmproj_path = None
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.memory_manager.release_all()
    runtime.state = NodeState.STOPPED
    runtime.node_id = None


def _make_sample_png_data_url(color: tuple[int, int, int] = (220, 40, 60)) -> str:
    img = Image.new("RGB", (32, 32), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def test_detect_generative_media_kind_universal_sources(tmp_path: Path) -> None:
    """Detects Diffusion/DiT Image & Video models from Diffusers dirs, GGUF names, and excludes VLMs."""
    # 1. Diffusers image directory (`model_index.json`)
    img_dir = tmp_path / "custom_flux_pipe"
    img_dir.mkdir()
    (img_dir / "model_index.json").write_text(
        json.dumps({"_class_name": "FluxPipeline"}), encoding="utf-8"
    )
    assert detect_generative_media_kind("org/custom-model", img_dir) == "image"

    # 2. Diffusers video directory (`model_index.json`)
    vid_dir = tmp_path / "custom_wan_pipe"
    vid_dir.mkdir()
    (vid_dir / "model_index.json").write_text(
        json.dumps({"_class_name": "WanImageToVideoPipeline"}), encoding="utf-8"
    )
    assert detect_generative_media_kind("org/custom-video", vid_dir) == "video"

    # 3. Arbitrary Hugging Face / GGUF names
    assert detect_generative_media_kind("city96/FLUX.1-schnell-gguf") == "image"
    assert detect_generative_media_kind("stabilityai/stable-diffusion-3.5-medium") == "image"
    assert detect_generative_media_kind("city96/Wan2.1-T2V-1.4B-gguf") == "video"
    assert detect_generative_media_kind("THUDM/CogVideoX-5b") == "video"
    assert detect_generative_media_kind("Lightricks/LTX-Video") == "video"

    # 4. VLMs & text LLMs must return None (understand media, not Diffusion generators)
    assert detect_generative_media_kind("Qwen/Qwen2.5-VL-7B-Instruct-GGUF") is None
    assert detect_generative_media_kind("openbmb/MiniCPM-V-2_6-gguf") is None
    assert detect_generative_media_kind("bartowski/google_gemma-3-12b-it-GGUF") is None
    assert detect_generative_media_kind("meta-llama/Llama-3.1-8B-Instruct") is None

    # 5. Downloader accepts local `model_index.json` Diffusers directories
    dl = ModelDownloader(cache_dir=tmp_path / "cache", models_dir=tmp_path)
    resolved = dl.resolve_safe_local_model_path(str(vid_dir))
    assert resolved == vid_dir.resolve()
    fp = compute_model_fingerprint(resolved, approved_roots=[tmp_path])
    assert len(fp) == 64


def test_solo_image_and_video_generation_endpoints_and_range_streaming() -> None:
    """Verify `/v1/chat/completions`, `/v1/images/generations`, `/v1/videos/generations`, and `/v1/media`."""
    headers = {"Authorization": "Bearer sk-shard-media-solo"}

    # --- A. Image Generation Model (FLUX.1) ---
    runtime.state = NodeState.RUNNING
    runtime.node_id = "solo-flux-head"
    runtime.model_id = "city96/FLUX.1-schnell-gguf"
    runtime.session_token = "sk-shard-media-solo"
    runtime.shard_layer_start = 0
    runtime.shard_layer_end = 31
    runtime.total_layers = 32
    runtime.n_layers = 32
    runtime.is_swarm_ready = True
    runtime.coverage_percent = 100.0
    runtime.model_runner = ShardModelRunner(
        model_id="city96/FLUX.1-schnell-gguf",
        shard_layer_start=0,
        shard_layer_end=31,
        total_layers=32,
    )
    assert runtime.model_runner.is_media_model is True
    assert runtime.model_runner.media_kind == "image"

    # Chat completions returns Markdown image `![Generated Image ...](/v1/media/gen_*.png)`
    chat_img_res = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "city96/FLUX.1-schnell-gguf",
            "messages": [{"role": "user", "content": "A futuristic mountain city at dawn"}],
            "stream": False,
        },
    )
    assert chat_img_res.status_code == 200
    content_md = chat_img_res.json()["choices"][0]["message"]["content"]
    assert content_md.startswith("![Generated Image")
    assert "/v1/media/gen_" in content_md and content_md.endswith(".png)")

    # OpenAI `/v1/images/generations` endpoint
    api_img_res = client.post(
        "/v1/images/generations",
        headers=headers,
        json={"prompt": "Neon lighthouse", "size": "256x256"},
    )
    assert api_img_res.status_code == 200
    img_url = api_img_res.json()["data"][0]["url"]
    img_filename = img_url.rsplit("/", 1)[-1]

    media_get = client.get(f"/v1/media/{img_filename}")
    assert media_get.status_code == 200
    assert media_get.headers["content-type"] == "image/png"
    assert media_get.content.startswith(b"\x89PNG\r\n\x1a\n")

    # --- B. Video Generation Model (Wan 2.1 T2V / I2V) ---
    runtime.model_runner.release()
    runtime.model_id = "city96/Wan2.1-T2V-1.4B-gguf"
    runtime.model_runner = ShardModelRunner(
        model_id="city96/Wan2.1-T2V-1.4B-gguf",
        shard_layer_start=0,
        shard_layer_end=31,
        total_layers=32,
    )
    assert runtime.model_runner.is_media_model is True
    assert runtime.model_runner.media_kind == "video"

    api_vid_res = client.post(
        "/v1/videos/generations",
        headers=headers,
        json={
            "prompt": "Ocean waves crashing in slow motion",
            "image_url": _make_sample_png_data_url(),
            "size": "256x256",
            "num_frames": 9,
        },
    )
    assert api_vid_res.status_code == 200
    vid_data = api_vid_res.json()["data"][0]
    assert vid_data["mime_type"] == "video/mp4"
    vid_filename = vid_data["url"].rsplit("/", 1)[-1]

    # Verify HTTP Range 206 Partial Content for `<video controls>` seeking
    range_get = client.get(f"/v1/media/{vid_filename}", headers={"Range": "bytes=0-31"})
    assert range_get.status_code == 206
    assert range_get.headers["content-type"] == "video/mp4"
    assert len(range_get.content) == 32
    assert b"ftyp" in range_get.content


@pytest.mark.asyncio
async def test_two_node_p2p_video_generation_from_non_head_peer_without_nack() -> None:
    """Non-Head peer in a multi-peer Video Generation room proxies to Head with I2V frame and zero NACK."""
    head = LocalNodeRuntime()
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

        runtime.state = NodeState.RUNNING
        runtime.node_id = "wan-worker-16-31"
        runtime.model_id = "city96/Wan2.1-T2V-1.4B-gguf"
        runtime.session_token = "sk-shard-p2p-wan"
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

        ref_frame = _make_sample_png_data_url((40, 120, 220))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8000"
        ) as async_client:
            res = await async_client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-shard-p2p-wan"},
                json={
                    "model": "city96/Wan2.1-T2V-1.4B-gguf",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Animate camera zoom in"},
                                {"type": "image_url", "image_url": {"url": ref_frame}},
                            ],
                        }
                    ],
                    "stream": False,
                },
            )
            assert res.status_code == 200
            reply = res.json()["choices"][0]["message"]["content"]
            assert reply.startswith("![Generated Video")
            assert "data:video/mp4;base64," in reply
    finally:
        await head.stop_p2p_listener()
        await runtime.stop_p2p_listener()
        if head.model_runner is not None:
            head.model_runner.release()


@pytest.mark.asyncio
async def test_two_node_p2p_sharded_vision_multimodal_prefill_and_non_head_proxy() -> None:
    """2-Node PyTorch sharded VLM executes multi-image/video prefill on Head and decodes on Tail over P2P."""
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    full_model = AutoModelForCausalLM.from_config(cfg)
    full_model.eval()

    class _FakeShardedVisionProjector:
        def project_messages_to_embeddings(
            self,
            messages: list[dict[str, Any]],
            embed_token_ids_fn: Any,
            *,
            approved_media_dir: Path | None = None,
        ) -> torch.Tensor:
            _ = approved_media_dir
            text_embd = embed_token_ids_fn([1, 5, 9])
            # Simulate 2 video keyframes -> 8 projected vision tokens each (`16 x 64`)
            vis_embd = torch.ones((16, 64), dtype=torch.float32) * 0.05
            return torch.cat([text_embd, vis_embd], dim=0)

        def close(self) -> None:
            pass

    head = LocalNodeRuntime()
    try:
        head_runner = ShardModelRunner(
            model_id="openbmb/MiniCPM-V-2_6-gguf",
            shard_layer_start=0,
            shard_layer_end=1,
            total_layers=4,
            hf_config=cfg,
            hf_model=full_model,
        )
        head_runner._sharded_vision_projector = _FakeShardedVisionProjector()  # type: ignore[assignment]
        assert head_runner.supports_sharded_vision is True
        assert head_runner.has_vision_support is True

        tail_runner = ShardModelRunner(
            model_id="openbmb/MiniCPM-V-2_6-gguf",
            shard_layer_start=2,
            shard_layer_end=3,
            total_layers=4,
            hf_config=cfg,
            hf_model=full_model,
        )

        head.state = NodeState.RUNNING
        head.node_id = "vlm-head-0-1"
        head.model_id = "openbmb/MiniCPM-V-2_6-gguf"
        head.modality = "vision"
        head.shard_layer_start = 0
        head.shard_layer_end = 1
        head.total_layers = 4
        head.n_layers = 2
        head.is_swarm_ready = True
        head.coverage_percent = 100.0
        head.model_runner = head_runner

        runtime.state = NodeState.RUNNING
        runtime.node_id = "vlm-tail-2-3"
        runtime.model_id = "openbmb/MiniCPM-V-2_6-gguf"
        runtime.modality = "vision"
        runtime.session_token = "sk-shard-sharded-vlm"
        runtime.shard_layer_start = 2
        runtime.shard_layer_end = 3
        runtime.total_layers = 4
        runtime.n_layers = 2
        runtime.is_swarm_ready = True
        runtime.coverage_percent = 100.0
        runtime.model_runner = tail_runner

        head_port = await head.start_p2p_listener(0, network_mode=NetworkMode.LAN)
        tail_port = await runtime.start_p2p_listener(0, network_mode=NetworkMode.LAN)

        head.peers = [
            PeerNodeInfo(
                peer_id="vlm-tail-2-3",
                ip_address="127.0.0.1",
                port=tail_port,
                shard_layer_start=2,
                shard_layer_end=3,
                role=PeerRole.PRIMARY,
            )
        ]
        runtime.peers = [
            PeerNodeInfo(
                peer_id="vlm-head-0-1",
                ip_address="127.0.0.1",
                port=head_port,
                shard_layer_start=0,
                shard_layer_end=1,
                role=PeerRole.PRIMARY,
            )
        ]

        frame_1 = _make_sample_png_data_url((200, 30, 30))
        frame_2 = _make_sample_png_data_url((30, 200, 30))

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8000"
        ) as async_client:
            # Send multi-frame vision chat request directly to the Non-Head Tail peer!
            res = await async_client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-shard-sharded-vlm"},
                json={
                    "model": "openbmb/MiniCPM-V-2_6-gguf",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Describe the motion across these video frames"},
                                {"type": "image_url", "image_url": {"url": frame_1}},
                                {"type": "image_url", "image_url": {"url": frame_2}},
                            ],
                        }
                    ],
                    "max_tokens": 3,
                    "stream": False,
                    "temperature": 0.0,
                },
            )
            assert res.status_code == 200
            body = res.json()
            assert len(body["choices"][0]["message"]["content"]) > 0
            assert body["usage"]["completion_tokens"] == 3
    finally:
        await head.stop_p2p_listener()
        await runtime.stop_p2p_listener()
        if head.model_runner is not None:
            head.model_runner.release()


def test_flux2_klein_gguf_header_override_ungated_config_and_pyinstaller_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`flux-2-klein-4b` GGUF (`general.architecture='flux'`) routes to `Flux2KleinPipeline` with ungated config."""
    import struct
    from PIL import Image
    import diffusers  # type: ignore[import-not-found]
    from models.media_generator import UniversalMediaGenerator, _infer_gguf_media_family_from_header

    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_TORCH_DEVICE", "cpu")

    # Build a valid >1MB GGUF v3 file whose `general.architecture` is `'flux'`
    import gguf  # type: ignore[import-not-found]
    import numpy as np

    gguf_file = tmp_path / "flux-2-klein-4b-Q4_K_M.gguf"
    writer = gguf.GGUFWriter(str(gguf_file), "flux")
    writer.add_tensor("double_blocks.0.img_attn.proj.weight", np.zeros((512, 512), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    kind, fam, _ = _infer_gguf_media_family_from_header(gguf_file)
    assert kind == "image"
    assert fam == "flux2"

    recorded: dict[str, Any] = {}

    class _FakeFlux2Transformer:
        @classmethod
        def from_single_file(cls, path: str, **kwargs: Any) -> "_FakeFlux2Transformer":
            recorded["transformer_path"] = path
            recorded["transformer_kwargs"] = kwargs
            return cls()

    class _FakeFlux2KleinPipeline:
        @classmethod
        def from_pretrained(cls, repo_id: str, **kwargs: Any) -> "_FakeFlux2KleinPipeline":
            recorded["companion_repo"] = repo_id
            recorded["pipe_kwargs"] = kwargs
            return cls()

        def to(self, _device: str) -> "_FakeFlux2KleinPipeline":
            return self

        def __call__(
            self,
            prompt: str = "",
            num_inference_steps: int = 50,
            guidance_scale: float = 4.0,
            width: int = 512,
            height: int = 512,
        ) -> Any:
            recorded["call"] = {
                "prompt": prompt,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "width": width,
                "height": height,
            }

            class _Out:
                images = [Image.new("RGB", (width, height), color=(42, 128, 200))]

            return _Out()

    monkeypatch.setattr(diffusers, "Flux2Transformer2DModel", _FakeFlux2Transformer)
    monkeypatch.setattr(diffusers, "Flux2KleinPipeline", _FakeFlux2KleinPipeline)

    gen = UniversalMediaGenerator(
        model_id="unsloth/FLUX.2-klein-4B-GGUF",
        model_path=gguf_file,
        media_kind="image",
        media_dir=tmp_path / "media",
    )
    artifact = gen.generate(prompt="Two astronauts on Mars")
    assert artifact.file_path.is_file()
    assert recorded["companion_repo"] == "unsloth/FLUX.2-klein-4B"
    assert recorded["transformer_kwargs"]["config"] == "unsloth/FLUX.2-klein-4B"
    assert recorded["transformer_kwargs"]["subfolder"] == "transformer"
    assert recorded["call"]["num_inference_steps"] == 4
    # Klein uses its native default CFG scale (4.0), NOT forced 0.0
    assert recorded["call"]["guidance_scale"] == 4.0

    # Verify PyInstaller scripts bundle diffusers/transformers/gguf submodules & metadata
    repo_root = Path(__file__).resolve().parents[2]
    for script_rel in ("scripts/build_core.sh", "scripts/build_core.ps1"):
        script_text = (repo_root / script_rel).read_text(encoding="utf-8")
        for required_tok in (
            "diffusers",
            "transformers",
            "accelerate",
            "gguf",
            "--collect-submodules",
            "--copy-metadata",
        ):
            assert required_tok in script_text


@pytest.mark.asyncio
async def test_sse_media_stream_breaks_immediately_on_is_eos_and_mps_skips_cpu_offload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """SSE media stream must exit on `is_eos=True` without extra `__anext__` and skip MPS CPU offload."""
    from models.media_generator import UniversalMediaGenerator

    # 1. Verify Apple Silicon MPS places pipeline directly on unified memory without slow CPU offload hooks
    events: list[str] = []

    class _DummyPipe:
        def enable_model_cpu_offload(self, **_kwargs: Any) -> None:
            events.append("cpu_offload")

        def to(self, dev: str) -> "_DummyPipe":
            events.append(f"to:{dev}")
            return self

    mps_gen = UniversalMediaGenerator(
        model_id="unsloth/FLUX.2-klein-4B-GGUF",
        model_path=None,
        media_kind="image",
        max_ram_mb=4096,
        media_dir=tmp_path / "mps_media",
    )
    mps_gen._configure_pipeline_memory(_DummyPipe(), "mps")
    assert events == ["to:mps"]

    # 2. Verify `_openai_sse_stream` breaks immediately on `is_eos=True` and sets `nosniff`
    anext_calls = 0

    async def _fake_media_stream(**_kwargs: Any) -> Any:
        nonlocal anext_calls
        anext_calls += 1
        yield (
            "req-media-1",
            0,
            0,
            "![Generated Image (512x512)](http://127.0.0.1:8000/v1/media/gen_abc123.png)",
            True,
        )
        # If `_openai_sse_stream` failed to `break` on `is_eos=True`, this line would execute!
        anext_calls += 1

    runtime.state = NodeState.RUNNING
    runtime.model_id = "unsloth/FLUX.2-klein-4B-GGUF"
    runtime.session_token = "sk-shard-media-sse"
    runtime.is_swarm_ready = True
    runtime.coverage_percent = 100.0
    runtime.model_runner = ShardModelRunner(
        model_id="unsloth/FLUX.2-klein-4B-GGUF",
        shard_layer_start=0,
        shard_layer_end=31,
        total_layers=32,
    )
    monkeypatch.setattr(runtime, "stream_p2p_pipeline_tokens", _fake_media_stream)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8000"
    ) as async_client:
        res = await async_client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-shard-media-sse"},
            json={
                "model": "unsloth/FLUX.2-klein-4B-GGUF",
                "messages": [{"role": "user", "content": "A cute orange kitten"}],
                "stream": True,
            },
        )
        assert res.status_code == 200
        assert res.headers.get("x-content-type-options") == "nosniff"
        assert "![Generated Image (512x512)](http://127.0.0.1:8000/v1/media/gen_abc123.png)" in res.text
        assert '"finish_reason": "stop"' in res.text or '"finish_reason":"stop"' in res.text
        assert "data: [DONE]" in res.text
        assert anext_calls == 1
