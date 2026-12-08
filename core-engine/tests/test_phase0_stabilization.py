"""Phase 0 Stabilization regression tests for anti-swap guards, VLM bounds, media release, and telemetry."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("SHARDAI_OFFLINE_MODE", "true")

from fastapi.testclient import TestClient
import gguf  # type: ignore[import-not-found]
import httpx
import numpy as np
from PIL import Image  # type: ignore[import-not-found]
import pytest
import torch  # type: ignore[import-not-found]
from transformers import AutoModelForCausalLM, Qwen2Config  # type: ignore[import-not-found]

import main as main_module
from main import app, runtime
from models.downloader import ModelDownloader
from models.gguf_shard_loader import GgufAttention, GgufSimpleKVCache
from models.media_generator import UniversalMediaGenerator
from models.shard_runner import ShardModelRunner
from models.vision_projector import (
    downscale_image_bytes_if_needed,
    prune_and_downscale_vision_messages,
    requires_unsupported_sharded_vision_layout,
)
from shard_engine.memory_manager import (
    calculate_max_layers,
    calculate_room_ram_requirements,
    estimate_vision_mmproj_overhead_gb,
)
from shard_engine.schemas import NodeState, PeerNodeInfo, PeerRole

client = TestClient(app)


def _make_png_data_url(width: int, height: int, color: tuple[int, int, int] = (20, 120, 220)) -> str:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def test_mmproj_overhead_accounting_only_affects_head_vision_nodes(tmp_path: Path) -> None:
    """`mmproj` weights + encoder scratch reduce Head layer budget while leaving text-only/worker unchanged."""
    assert estimate_vision_mmproj_overhead_gb("Qwen/Qwen3-VL-8B-Instruct-GGUF") == 0.0
    assert estimate_vision_mmproj_overhead_gb("Qwen/Qwen3-VL-8B-Instruct-GGUF", mmproj_filename="mmproj-F16.gguf") == 1.15
    assert estimate_vision_mmproj_overhead_gb("Qwen/Qwen3-VL-8B-Instruct-GGUF", mmproj_filename="mmproj-Q8_0.gguf") == 0.90

    mmproj_file = tmp_path / "mmproj-real.gguf"
    mmproj_file.write_bytes(b"GGUF")
    with open(mmproj_file, "ab") as fh:
        fh.truncate(1024 * 1024 * 1024)  # 1.0 GiB sparse file
    assert estimate_vision_mmproj_overhead_gb("qwen3-vl", mmproj_path=mmproj_file) == pytest.approx(1.45, abs=0.01)

    text_plan = calculate_max_layers(
        model_id="Qwen/Qwen3-VL-8B-Instruct-GGUF",
        ram_gb=4,
        explicit_total_layers=32,
        explicit_model_size_gb=5.0,
    )
    head_vision_plan = calculate_max_layers(
        model_id="Qwen/Qwen3-VL-8B-Instruct-GGUF",
        ram_gb=4,
        explicit_total_layers=32,
        explicit_model_size_gb=5.0,
        mmproj_path=mmproj_file,
    )
    worker_vision_plan = calculate_max_layers(
        model_id="Qwen/Qwen3-VL-8B-Instruct-GGUF",
        ram_gb=4,
        requested_start=8,
        explicit_total_layers=32,
        explicit_model_size_gb=5.0,
        mmproj_path=mmproj_file,
    )
    assert head_vision_plan.n_layers < text_plan.n_layers
    assert worker_vision_plan.n_layers == text_plan.n_layers

    room_text = calculate_room_ram_requirements("qwen3-vl-8b", node_count=1, model_size_gb=5.0, total_layers=32)
    room_vis = calculate_room_ram_requirements(
        "qwen3-vl-8b",
        node_count=1,
        model_size_gb=5.0,
        total_layers=32,
        mmproj_filename="mmproj-F16.gguf",
    )
    assert room_vis.min_room_ram_gb == pytest.approx(room_text.min_room_ram_gb + 1.15, abs=0.01)


@pytest.mark.asyncio
async def test_solo_media_anti_swap_guard_rejects_oversized_real_gguf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Solo generative media >= 64 MiB rejects with HTTP 400 when allocated RAM cannot hold peak stage."""
    media_dir = tmp_path / "media_models"
    media_dir.mkdir(parents=True, exist_ok=True)
    big_flux = media_dir / "flux1-schnell-Q4_K_M.gguf"
    wf = gguf.GGUFWriter(str(big_flux), arch="flux")
    wf.add_name("flux1-schnell")
    wf.add_tensor("double_blocks.0.img_attn.proj.weight", np.zeros((4, 4), dtype=np.float32))
    wf.write_header_to_file()
    wf.write_kv_data_to_file()
    wf.write_tensors_to_file()
    wf.close()
    # Expand sparsely to ~6.9 GiB so physical >= 64 MiB anti-swap guard triggers cleanly
    with open(big_flux, "ab") as fh:
        fh.truncate(int(6.9 * 1024 * 1024 * 1024))

    monkeypatch.setenv("SHARDAI_ALLOWED_MODEL_DIRS", str(media_dir))
    monkeypatch.setattr(main_module, "_scan_all_lan_beacons", lambda **_kw: _async_list([]))

    orig_downloader = runtime.model_downloader
    runtime.model_downloader = ModelDownloader(
        cache_dir=tmp_path / "dl_cache",
        models_dir=tmp_path / "dl_models",
        catalog_cache_path=tmp_path / "dl_cat.json",
    )
    try:
        res = client.post(
            "/start-node",
            json={
                "node_id": "weak-solo-media",
                "model_id": str(big_flux),
                "source_type": "local_file",
                "network_mode": "lan",
                "room_id": "solo-swap-guard",
                "ram_gb": 4,
                "max_ram_mb": 4096,
                "allow_ssd_offload": False,
            },
        )
        assert res.status_code == 400
        assert "swap thrashing" in res.json()["detail"].lower()
        assert runtime.state == NodeState.STOPPED
    finally:
        client.post("/stop-node")
        runtime.model_downloader = orig_downloader


async def _async_list(val: list[Any]) -> list[Any]:
    return val


def test_media_generator_disables_dit_block_slicing_and_releases_text_encoders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Partial DiT block slicing fast-fails by default, and Solo <24GB drops text_encoder after encode_prompt."""
    monkeypatch.delenv("SHARDAI_ALLOW_EXPERIMENTAL_DIT_BLOCK_SHARDING", raising=False)
    sharded_gen = UniversalMediaGenerator(
        model_id="black-forest-labs/FLUX.1-dev",
        model_path=None,
        media_kind="image",
        shard_layer_start=18,
        shard_layer_end=23,
        total_layers=32,
        media_dir=tmp_path / "sharded_out",
    )
    with pytest.raises(ValueError, match="DiT block slicing .* is disabled"):
        sharded_gen._ensure_denoise_stage_loaded()

    # Solo text encoder sequential release + cache reuse
    calls: list[dict[str, Any]] = []
    pipe_loads = 0

    class _FakeFluxPipe:
        def __init__(self) -> None:
            self.text_encoder = object()
            self.text_encoder_2 = object()

        def encode_prompt(
            self,
            prompt: str,
            prompt_2: str | None = None,
            device: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            _ = prompt, prompt_2, device
            calls.append({"stage": "encode_prompt"})
            return (
                torch.ones((1, 4, 8), dtype=torch.float32),
                torch.ones((1, 8), dtype=torch.float32),
                torch.zeros((4, 3), dtype=torch.float32),
            )

        def __call__(
            self,
            prompt: str | None = None,
            prompt_embeds: torch.Tensor | None = None,
            pooled_prompt_embeds: torch.Tensor | None = None,
            num_inference_steps: int = 4,
            guidance_scale: float = 0.0,
            width: int = 64,
            height: int = 64,
        ) -> Any:
            _ = num_inference_steps, guidance_scale, width, height
            calls.append(
                {
                    "stage": "call",
                    "prompt": prompt,
                    "has_embeds": prompt_embeds is not None,
                    "has_pooled": pooled_prompt_embeds is not None,
                    "te_is_none": self.text_encoder is None and self.text_encoder_2 is None,
                }
            )
            return type("_Res", (), {"images": [Image.new("RGB", (64, 64), (10, 20, 30))]})()

    gen = UniversalMediaGenerator(
        model_id="black-forest-labs/FLUX.1-schnell",
        model_path=tmp_path / "real_flux_dir",
        media_kind="image",
        max_ram_mb=8192,
        media_dir=tmp_path / "solo_out",
    )
    (tmp_path / "real_flux_dir").mkdir(parents=True, exist_ok=True)
    # Force non-offline synthetic fallback path
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")

    def _fake_load(*, has_input_image: bool = False) -> _FakeFluxPipe:
        nonlocal pipe_loads
        if gen._pipe is not None and gen._loaded_mode_has_image == has_input_image:
            return gen._pipe
        pipe_loads += 1
        gen._pipe = _FakeFluxPipe()
        gen._loaded_family = "flux"
        gen._loaded_mode_has_image = has_input_image
        return gen._pipe

    monkeypatch.setattr(gen, "_ensure_pipeline_loaded", _fake_load)
    try:
        art1 = gen.generate(prompt="sunset mountain", width=64, height=64, num_inference_steps=2)
        assert art1.file_path.is_file()
        assert pipe_loads == 1
        assert calls[0] == {"stage": "encode_prompt"}
        assert calls[1]["has_embeds"] is True
        assert calls[1]["has_pooled"] is True
        assert calls[1]["prompt"] is None
        assert calls[1]["te_is_none"] is True

        # Repeat same prompt -> hits _prompt_embed_cache, zero extra pipe reloads or encode_prompt calls
        art2 = gen.generate(prompt="sunset mountain", width=64, height=64, num_inference_steps=2)
        assert art2.file_path.is_file()
        assert pipe_loads == 1
        assert len(calls) == 3

        # New uncached prompt after TE release triggers clean pipeline reload
        art3 = gen.generate(prompt="cyberpunk neon rain", width=64, height=64, num_inference_steps=2)
        assert art3.file_path.is_file()
        assert pipe_loads == 2
    finally:
        monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
        gen.close()


def test_vision_image_downscale_history_pruning_and_mrope_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Images are bounded to <=1024px (768px multi-image), old turns pruned, and M-RoPE sharding blocked."""
    # 1. Downscale oversized image
    big_url = _make_png_data_url(2048, 1536)
    raw_big = base64.b64decode(big_url.split(",", 1)[1])
    resized = downscale_image_bytes_if_needed(raw_big, max_side=1024)
    with Image.open(io.BytesIO(resized)) as im:
        assert max(im.size) == 1024
        assert im.size == (1024, 768)

    # Synthetic invalid image bytes are returned untouched for downstream validation
    assert downscale_image_bytes_if_needed(b"\x00\x00\x00", max_side=1024) == b"\x00\x00\x00"

    # 2. Prune prior turn images and downscale active multi-image turn to 768px
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Turn 1 image"},
                {"type": "image_url", "image_url": {"url": _make_png_data_url(1600, 1200)}},
            ],
        },
        {"role": "assistant", "content": "I see turn 1."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Turn 2 multi-image"},
                {"type": "image_url", "image_url": {"url": _make_png_data_url(1600, 1200)}},
                {"type": "image_url", "image_url": {"url": _make_png_data_url(1400, 1400)}},
            ],
        },
    ]
    pruned, active_count = prune_and_downscale_vision_messages(messages)
    assert active_count == 2
    assert all(b["type"] == "text" for b in pruned[0]["content"])
    assert "[Previous image attachment omitted]" in pruned[0]["content"][1]["text"]
    for img_blk in pruned[2]["content"][1:]:
        raw_part = base64.b64decode(img_blk["image_url"]["url"].split(",", 1)[1])
        with Image.open(io.BytesIO(raw_part)) as im:
            assert max(im.size) == 768

    # 3. M-RoPE detection & HTTP 400 rejection in sharded mode
    assert requires_unsupported_sharded_vision_layout("unsloth/Qwen3-VL-8B-Instruct-GGUF") is True
    assert requires_unsupported_sharded_vision_layout("openbmb/MiniCPM-V-2_6-gguf") is False

    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = AutoModelForCausalLM.from_config(cfg).eval()
    runner = ShardModelRunner(
        model_id="unsloth/Qwen3-VL-8B-Instruct-GGUF",
        shard_layer_start=0,
        shard_layer_end=1,
        total_layers=4,
        hf_config=cfg,
        hf_model=model,
    )

    class _FakeProj:
        requires_mrope_or_non_causal = True

        def close(self) -> None:
            pass

    runner._sharded_vision_projector = _FakeProj()  # type: ignore[assignment]
    runtime.state = NodeState.RUNNING
    runtime.model_id = "unsloth/Qwen3-VL-8B-Instruct-GGUF"
    runtime.session_token = "sk-mrope-guard"
    runtime.shard_layer_start = 0
    runtime.shard_layer_end = 1
    runtime.total_layers = 4
    runtime.is_swarm_ready = True
    runtime.coverage_percent = 100.0
    runtime.model_runner = runner
    runtime.peers = [
        PeerNodeInfo(
            peer_id="tail-qwen3vl",
            ip_address="192.168.1.99",
            port=49153,
            shard_layer_start=2,
            shard_layer_end=3,
            role=PeerRole.PRIMARY,
        )
    ]
    try:
        res = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-mrope-guard"},
            json={
                "model": "unsloth/Qwen3-VL-8B-Instruct-GGUF",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe"},
                            {"type": "image_url", "image_url": {"url": _make_png_data_url(32, 32)}},
                        ],
                    }
                ],
                "stream": False,
            },
        )
        assert res.status_code == 400
        assert res.json()["error"]["code"] == "vision_mrope_sharding_not_supported"
    finally:
        client.post("/stop-node")


def test_chunked_prefill_and_gqa_sdpa_match_unchunked_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunked prefill (`SHARDAI_LOCAL_PREFILL_CHUNK_TOKENS=3`) matches unchunked output within 1e-5."""
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    hf_model = AutoModelForCausalLM.from_config(cfg).eval()
    tokens = [1, 5, 9, 12, 18, 22, 27, 31, 35, 40]

    runner_full = ShardModelRunner(
        model_id="test/chunked-prefill",
        shard_layer_start=0,
        shard_layer_end=1,
        total_layers=2,
        hf_config=cfg,
        hf_model=hf_model,
    )
    runner_chunked = ShardModelRunner(
        model_id="test/chunked-prefill",
        shard_layer_start=0,
        shard_layer_end=1,
        total_layers=2,
        hf_config=cfg,
        hf_model=hf_model,
    )

    monkeypatch.setenv("SHARDAI_LOCAL_PREFILL_CHUNK_TOKENS", "512")
    raw_full, shape_full = runner_full.forward_pass(tokens, request_id="full", step_index=0)
    next_full, _ = runner_full.forward_pass([41], request_id="full", step_index=1)

    monkeypatch.setenv("SHARDAI_LOCAL_PREFILL_CHUNK_TOKENS", "3")
    raw_chunked, shape_chunked = runner_chunked.forward_pass(tokens, request_id="chunked", step_index=0)
    next_chunked, _ = runner_chunked.forward_pass([41], request_id="chunked", step_index=1)

    assert shape_full == shape_chunked == (10, 32)
    arr_full = np.frombuffer(raw_full, dtype=np.float32)
    arr_chunked = np.frombuffer(raw_chunked, dtype=np.float32)
    assert np.allclose(arr_full, arr_chunked, atol=1e-5)

    step1_full = np.frombuffer(next_full, dtype=np.float32)
    step1_chunked = np.frombuffer(next_chunked, dtype=np.float32)
    assert np.allclose(step1_full, step1_chunked, atol=1e-5)

    # Also exercise GgufAttention native causal + enable_gqa directly
    attn = GgufAttention(
        layer_idx=0,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        rotary_dim=4,
        attn_scale=0.5,
    )
    attn.q_proj = torch.nn.Linear(16, 16, bias=False)
    attn.k_proj = torch.nn.Linear(16, 8, bias=False)
    attn.v_proj = torch.nn.Linear(16, 8, bias=False)
    attn.o_proj = torch.nn.Linear(16, 16, bias=False)
    kv = GgufSimpleKVCache()
    x = torch.randn(1, 6, 16)
    with torch.inference_mode():
        y_native = attn(x, attention_mask=None, past_key_values=kv)
        assert y_native.shape == (1, 6, 16)


@pytest.mark.asyncio
async def test_sse_progress_comments_and_status_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SSE emits `: shardai_progress` comments and `/status` exposes `last_inference_telemetry` until `/stop-node`."""
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    hf_model = AutoModelForCausalLM.from_config(cfg).eval()
    runtime.state = NodeState.RUNNING
    runtime.node_id = "telemetry-node"
    runtime.model_id = "test/telemetry-model"
    runtime.session_token = "sk-telemetry-test"
    runtime.shard_layer_start = 0
    runtime.shard_layer_end = 1
    runtime.total_layers = 2
    runtime.n_layers = 2
    runtime.is_swarm_ready = True
    runtime.coverage_percent = 100.0
    class _TinyTokenizer:
        eos_token_id = 2

        def convert_tokens_to_ids(self, _tok: str) -> int | None:
            return None

        def apply_chat_template(self, messages: list[dict[str, Any]], **_kwargs: Any) -> list[int]:
            _ = messages
            return [1, 5, 9]

        def encode(self, text: str, **_kwargs: Any) -> list[int]:
            _ = text
            return [1, 5, 9]

        def decode(self, ids: list[int], **_kwargs: Any) -> str:
            return " ".join(f"tok{i}" for i in ids)

    runtime.model_runner = ShardModelRunner(
        model_id="test/telemetry-model",
        shard_layer_start=0,
        shard_layer_end=1,
        total_layers=2,
        hf_config=cfg,
        hf_model=hf_model,
        hf_tokenizer=_TinyTokenizer(),
    )
    runtime.peers = []

    orig_stream = runtime.stream_p2p_pipeline_tokens

    async def _progress_injected_stream(**kwargs: Any) -> Any:
        cb = kwargs.get("on_progress")
        if callable(cb):
            cb(
                {
                    "stage": "media_denoise",
                    "message": "Generating image — step 1/4 (~3.0s remaining)",
                    "step": 1,
                    "total_steps": 4,
                    "eta_seconds": 3.0,
                }
            )
        async for item in orig_stream(**kwargs):
            yield item

    monkeypatch.setattr(runtime, "stream_p2p_pipeline_tokens", _progress_injected_stream)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as async_client:
        res = await async_client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-telemetry-test"},
            json={
                "model": "test/telemetry-model",
                "messages": [{"role": "user", "content": "Hello telemetry"}],
                "max_tokens": 3,
                "stream": True,
            },
        )
        assert res.status_code == 200
        assert ": shardai_progress " in res.text
        prog_line = next(
            line for line in res.text.splitlines() if line.startswith(": shardai_progress ")
        )
        prog_json = json.loads(prog_line.split(": shardai_progress ", 1)[1])
        assert prog_json["stage"] == "media_denoise"
        assert prog_json["step"] == 1

        status_res = await async_client.get("/status")
        assert status_res.status_code == 200
        telem = status_res.json()["last_inference_telemetry"]
        assert telem is not None
        assert telem["completion_tokens"] == 3
        assert telem["mode"] == "solo_native"

    stop_res = client.post("/stop-node")
    assert stop_res.status_code == 200
    assert stop_res.json()["last_inference_telemetry"] is None
