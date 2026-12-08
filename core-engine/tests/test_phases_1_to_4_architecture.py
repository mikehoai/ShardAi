"""Comprehensive regression and architecture tests for ShardAi Phases 1–4.

Verifies:
- Phase 1A: Masterless P2P cluster planning, `entry_only` weak Entry assignment,
  deterministic coordinator election across peer permutations, `GET /cluster/plan`,
  and RTT peer sorting strictly preserving `PRIMARY` > `BACKUP`.
- Phase 1B: Sequential Solo Diffusion (`TE` -> drop -> `DiT output_type='latent'`
  -> drop -> `VAE.decode`) and Stage-Split `run_text_encode_stage` + `run_denoise_stage`.
- Phase 2A: `mtmd_decode_use_non_causal` 2-arg call + 1-arg mock fallback, 3D M-RoPE
  `GgufRotaryEmbedding` `(3, B, S)`, `build_causal_mask_with_non_causal_spans`, and
  `ShardModelRunner` `mrope_next_pos` tracking.
- Phase 2B: `GgmlNativeEngine` bucketed prefill graph cache + `fused_swiglu_mlp`
  numerical parity against sequential `eng.matmul` + `GgufMLP.forward`.
- Phase 3: `NgramDraftProposer`, lossless `verify_draft_tokens_greedy`,
  `GgufSimpleKVCache.truncate` rollback parity, `ShardModelRunner.rollback_request_cache`,
  and `decode_multi_step_tokens`.
- Phase 4: `StableDiffusionCppEngine` subprocess step progress + clean cancellation,
  and authenticated `LanModelSeeder` HTTP Range 206/416 + path traversal protection
  on `/p2p/seed/manifest` and `/p2p/seed/file`.
"""

from __future__ import annotations

from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import uuid

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

import main
from models.ggml_native import GgmlNativeEngine
from models.gguf_shard_loader import (
    GgufAttention,
    GgufDecoderLayer,
    GgufMLP,
    GgufQuantizedLinear,
    GgufRMSNorm,
    GgufRotaryEmbedding,
    GgufSimpleKVCache,
    build_causal_mask_with_non_causal_spans,
)
from models.media_generator import UniversalMediaGenerator
from models.media_graph import build_media_execution_graph, resolve_node_media_assignment
from models.sd_cpp_engine import StableDiffusionCppEngine
from models.shard_runner import ShardModelRunner
from models.speculative import (
    NgramDraftProposer,
    SpeculativeSessionTracker,
    verify_draft_tokens_greedy,
)
from models.vision_projector import _probe_use_non_causal
from p2p.lan_seeder import (
    LanModelSeeder,
    LanSeedHttpServer,
    compute_lan_seed_token,
    parse_http_range_header,
    try_prefetch_from_lan_peers,
)
from p2p.serializer import deserialize_tensor_bundle, serialize_tensor_bundle
from shard_engine.planner import (
    NodeCapability,
    elect_deterministic_coordinator,
    plan_cluster_execution,
)
from shard_engine.schemas import NodeState, PeerNodeInfo, PeerRole


# ---------------------------------------------------------------------------
# Phase 1A: Masterless P2P Planner, /cluster/plan, and RTT Peer Sorting
# ---------------------------------------------------------------------------


def test_masterless_planner_entry_only_weak_node_and_deterministic_coordinator() -> None:
    caps_a = [
        NodeCapability(
            node_id="weak-laptop",
            available_ram_gb=1.2,
            compute_tier="cpu",
            rtt_ms=0.0,
            is_primary=True,
            is_entry=True,
            is_local=True,
        ),
        NodeCapability(
            node_id="gpu-workstation",
            available_ram_gb=24.0,
            available_vram_mb=16384,
            compute_tier="cuda",
            rtt_ms=12.0,
            is_primary=True,
        ),
        NodeCapability(
            node_id="mac-studio",
            available_ram_gb=32.0,
            available_vram_mb=24576,
            compute_tier="mps",
            rtt_ms=6.0,
            is_primary=True,
        ),
    ]
    caps_b = list(reversed(caps_a))

    assert elect_deterministic_coordinator(caps_a) == elect_deterministic_coordinator(caps_b)
    assert elect_deterministic_coordinator(caps_a) == "gpu-workstation"

    plan_a = plan_cluster_execution(
        model_id="qwen-32b",
        capabilities=caps_a,
        total_layers=40,
        per_layer_ram_gb=0.6,
        head_overhead_gb=2.0,
        entry_node_id="weak-laptop",
    )
    plan_b = plan_cluster_execution(
        model_id="qwen-32b",
        capabilities=caps_b,
        total_layers=40,
        per_layer_ram_gb=0.6,
        head_overhead_gb=2.0,
        entry_node_id="weak-laptop",
    )
    assert [(a.node_id, a.layer_start, a.layer_end, a.role) for a in plan_a.assignments] == [
        (a.node_id, a.layer_start, a.layer_end, a.role) for a in plan_b.assignments
    ]

    by_id = {a.node_id: a for a in plan_a.assignments}
    assert by_id["weak-laptop"].role == "entry_only"
    assert by_id["weak-laptop"].layer_count == 0
    assert sum(a.layer_count for a in plan_a.assignments) == 40
    assert by_id["gpu-workstation"].layer_count > by_id["mac-studio"].layer_count


def test_rtt_peer_sorting_strictly_preserves_primary_before_backup_and_cluster_plan_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = main.LocalNodeRuntime()
    rt.node_id = "entry-1"
    rt.model_id = "llama-8b"
    rt.total_layers = 32
    rt.allocated_ram_gb = 4.0
    rt.peers = [
        PeerNodeInfo(
            peer_id="backup-fast",
            ip_address="192.168.1.10",
            port=49152,
            shard_layer_start=16,
            shard_layer_end=31,
            role=PeerRole.BACKUP,
            available_vram_mb=8192,
            rtt_ms=1.2,
        ),
        PeerNodeInfo(
            peer_id="primary-slow",
            ip_address="192.168.1.11",
            port=49153,
            shard_layer_start=16,
            shard_layer_end=31,
            role=PeerRole.PRIMARY,
            available_vram_mb=8192,
            rtt_ms=48.0,
        ),
        PeerNodeInfo(
            peer_id="primary-fast",
            ip_address="192.168.1.12",
            port=49154,
            shard_layer_start=16,
            shard_layer_end=31,
            role=PeerRole.PRIMARY,
            available_vram_mb=8192,
            rtt_ms=8.5,
        ),
    ]

    ordered = rt.find_candidate_peers_for_next_layer(15)
    assert [p.peer_id for p in ordered] == ["primary-fast", "primary-slow", "backup-fast"]

    monkeypatch.setattr(main, "runtime", rt)
    client = TestClient(main.app)
    token = main.resolve_local_ipc_token()
    resp = client.get(
        "/cluster/plan?total_layers=32",
        headers={"X-ShardAi-Local-Token": token} if token else {},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["entry_node_id"] == "entry-1"
    assert sum(item["layer_count"] for item in body["assignments"]) == 32


# ---------------------------------------------------------------------------
# Phase 1B: Sequential Solo & Stage-Split Diffusion
# ---------------------------------------------------------------------------


def test_sequential_solo_diffusion_offloads_te_and_dit_before_vae_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    events: list[str] = []

    class _FakeTextEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

    class _FakeDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

    class _FakeVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(scaling_factor=1.0, shift_factor=0.0)
            self.w = nn.Parameter(torch.zeros(1))

        def to(self, *args: object, **kwargs: object) -> _FakeVAE:
            if args:
                events.append(f"vae_to:{args[0]}")
            return self

        def decode(self, latents: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            assert pipe.text_encoder is None
            assert pipe.transformer is None
            events.append("vae_decode")
            img = torch.zeros((latents.shape[0], 3, 16, 16), dtype=torch.float32)
            return (img,) if not return_dict else SimpleNamespace(sample=img)  # type: ignore[return-value]

    class _FakePipe:
        def __init__(self) -> None:
            self.text_encoder: nn.Module | None = _FakeTextEnc()
            self.transformer: nn.Module | None = _FakeDiT()
            self.vae: _FakeVAE = _FakeVAE()

        def encode_prompt(self, prompt: str, device: str = "cpu", dtype: object = None) -> torch.Tensor:
            events.append(f"encode_prompt:{prompt}")
            return torch.ones((1, 4, 8), dtype=torch.float32)

        def __call__(
            self,
            *,
            prompt_embeds: torch.Tensor,
            num_inference_steps: int = 2,
            width: int = 64,
            height: int = 64,
            output_type: str = "pil",
        ) -> SimpleNamespace:
            assert output_type == "latent"
            assert self.text_encoder is None
            events.append(f"denoise:{tuple(prompt_embeds.shape)}")
            return SimpleNamespace(images=torch.zeros((1, 4, 8, 8), dtype=torch.float32))

    pipe = _FakePipe()
    gen = UniversalMediaGenerator(
        model_id="black-forest-labs/FLUX.1-schnell",
        model_path=None,
        media_kind="image",
        max_ram_mb=8192,
        media_dir=tmp_path / "media",
    )
    gen._pipe = pipe
    gen._device = "cpu"
    gen._dtype = torch.float32
    monkeypatch.setattr(gen, "_ensure_pipeline_loaded", lambda has_input_image=False: pipe)

    artifact = gen.generate(prompt="golden retriever in sunlit garden", width=64, height=64)
    assert artifact.file_path.is_file()
    assert events.index("encode_prompt:golden retriever in sunlit garden") < events.index(
        "denoise:(1, 4, 8)"
    )
    assert "vae_to:cpu" in events
    assert events.index("denoise:(1, 4, 8)") < events.index("vae_decode")
    assert pipe.text_encoder is None
    assert pipe.transformer is None


# ---------------------------------------------------------------------------
# Phase 2A: M-RoPE 3D, Non-Causal Vision Mask, and mtmd 2-Arg Probe
# ---------------------------------------------------------------------------


def test_mtmd_non_causal_2arg_and_3d_mrope_and_non_causal_attention_mask() -> None:
    # 1. Verify 2-arg mtmd_decode_use_non_causal works AND 1-arg mock fallback works.
    assert _probe_use_non_causal(lambda ctx, chunk: chunk == "img", "ctx", "img") is True
    assert _probe_use_non_causal(lambda ctx, chunk: chunk == "img", "ctx", "txt") is False
    assert _probe_use_non_causal(lambda ctx: True, "ctx", None) is True

    # 2. Verify 3D M-RoPE matches 1D RoPE exactly when t == y == x, and diverges spatially when 2D.
    rope = GgufRotaryEmbedding(rotary_dim=16, rope_theta=10000.0, mrope_section=(2, 3, 3))
    x = torch.zeros((1, 5, 16), dtype=torch.float32)
    pos_1d = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
    pos_3d_same = torch.stack([pos_1d, pos_1d, pos_1d], dim=0)
    cos_1d, sin_1d = rope(x, pos_1d)
    cos_3d, sin_3d = rope(x, pos_3d_same)
    assert torch.allclose(cos_1d, cos_3d, atol=1e-6)
    assert torch.allclose(sin_1d, sin_3d, atol=1e-6)

    pos_3d_spatial = torch.tensor(
        [
            [[0, 1, 1, 1, 1]],
            [[0, 1, 1, 2, 2]],
            [[0, 1, 2, 1, 2]],
        ],
        dtype=torch.long,
    )
    cos_sp, _ = rope(x, pos_3d_spatial)
    assert not torch.allclose(cos_sp, cos_1d, atol=1e-4)

    # 3. Verify non_causal_spans allows bidirectional attention ONLY inside vision span (1..4).
    mask = build_causal_mask_with_non_causal_spans(
        seq_len=6,
        kv_len=6,
        non_causal_spans=[(1, 4)],
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    # Token 1 (inside vision) can attend forward to token 3 (inside vision): mask == 0.0.
    assert mask[0, 0, 1, 3].item() == 0.0
    # Token 0 (text before vision) CANNOT attend forward to token 2 (vision).
    assert mask[0, 0, 0, 2].item() < -1e10
    # Token 4 (text after vision) can attend backward to tokens 0..4, NOT forward to 5.
    assert mask[0, 0, 4, 2].item() == 0.0
    assert mask[0, 0, 4, 5].item() < -1e10


def test_shard_runner_tracks_mrope_next_pos_across_decode_steps() -> None:
    runner = ShardModelRunner(model_id="qwen3-vl-test", shard_layer_start=0, shard_layer_end=0)
    runner._is_real_pytorch = True
    runner._use_simple_kv_cache = True
    runner._device = "cpu"
    runner._compute_dtype = torch.float32
    runner.hidden_dim = 16
    runner._hf_config = SimpleNamespace(model_type="qwen3_vl", hidden_size=16)

    seen_pos_shapes_and_vals: list[tuple[tuple[int, ...], int]] = []

    class _RecordingRotary(nn.Module):
        def forward(
            self, hidden_states: torch.Tensor, position_ids: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del hidden_states
            seen_pos_shapes_and_vals.append(
                (tuple(position_ids.shape), int(position_ids.max().item()))
            )
            seq = int(position_ids.shape[-1])
            return torch.ones((1, seq, 8)), torch.zeros((1, seq, 8))

    class _IdentityLayer(nn.Module):
        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: GgufSimpleKVCache | None = None,
            use_cache: bool = True,
            cache_position: torch.Tensor | None = None,
            position_embeddings: object = None,
        ) -> tuple[torch.Tensor]:
            del attention_mask, position_ids, use_cache, cache_position, position_embeddings
            if past_key_values is not None:
                k = torch.zeros((1, 2, hidden_states.shape[1], 8))
                v = torch.zeros((1, 2, hidden_states.shape[1], 8))
                past_key_values.update(k, v, 0)
            return (hidden_states,)

    runner._rotary_emb = _RecordingRotary()
    runner._layers = [_IdentityLayer()]

    mrope_pos = np.array(
        [
            [0, 1, 1, 1, 1, 3],
            [0, 1, 1, 2, 2, 3],
            [0, 1, 2, 1, 2, 3],
        ],
        dtype=np.int64,
    )
    emb_bytes = np.zeros((6, 16), dtype=np.float32).tobytes()
    runner.forward_pass(
        emb_bytes,
        shape=(6, 16),
        request_id="vlm-req",
        step_index=0,
        mrope_positions=mrope_pos,
        non_causal_spans=[(1, 5)],
    )
    # Next decode step must continue from max(mrope_pos) + 1 = 4 (NOT linear kv_len=6!).
    step1_bytes = np.zeros((1, 16), dtype=np.float32).tobytes()
    runner.forward_pass(step1_bytes, shape=(1, 16), request_id="vlm-req", step_index=1)

    assert seen_pos_shapes_and_vals[0] == ((3, 1, 6), 3)
    assert seen_pos_shapes_and_vals[1] == ((1, 1), 4)
    runner.release()


# ---------------------------------------------------------------------------
# Phase 2B: GGML Bucketed Prefill Cache & Fused SwiGLU MLP
# ---------------------------------------------------------------------------


def _make_q8_0_weight(out_f: int, in_f: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    n_blocks = (out_f * in_f) // 32
    buf = np.zeros((n_blocks, 34), dtype=np.uint8)
    scale_u16 = int(np.float16(0.02).view(np.uint16))
    buf[:, 0] = scale_u16 & 0xFF
    buf[:, 1] = (scale_u16 >> 8) & 0xFF
    buf[:, 2:] = rng.integers(-32, 32, size=(n_blocks, 32), dtype=np.int8).view(np.uint8)
    return torch.from_numpy(buf.reshape(-1).copy())


def test_ggml_bucketed_prefill_cache_and_fused_swiglu_parity() -> None:
    g_lin = GgufQuantizedLinear(_make_q8_0_weight(32, 32, 11), 32, 32, 8)
    u_lin = GgufQuantizedLinear(_make_q8_0_weight(32, 32, 22), 32, 32, 8)
    d_lin = GgufQuantizedLinear(_make_q8_0_weight(32, 32, 33), 32, 32, 8)

    mlp = GgufMLP(use_gelu_tanh=False)
    mlp.gate_proj, mlp.up_proj, mlp.down_proj = g_lin, u_lin, d_lin

    engine = GgmlNativeEngine()
    try:
        assert g_lin.attach_ggml_engine(engine)
        assert u_lin.attach_ggml_engine(engine)
        assert d_lin.attach_ggml_engine(engine)

        x = torch.randn(1, 5, 32, dtype=torch.float32)
        with torch.inference_mode():
            y_fused = mlp(x)
            # Manual 3-call sequence using the same engine
            g_c = torch.from_numpy(engine.matmul(g_lin._ggml_handle, x[0].numpy()))  # type: ignore[arg-type]
            u_c = torch.from_numpy(engine.matmul(u_lin._ggml_handle, x[0].numpy()))  # type: ignore[arg-type]
            y_seq = torch.from_numpy(
                engine.matmul(
                    d_lin._ggml_handle,  # type: ignore[arg-type]
                    (torch.nn.functional.silu(g_c) * u_c).numpy(),
                )
            ).unsqueeze(0)

        assert torch.allclose(y_fused, y_seq, atol=1e-4)
        assert 8 in g_lin._ggml_handle.prefill_graphs  # type: ignore[union-attr]
        assert len(engine._swiglu_graphs) >= 1
    finally:
        engine.close()
    assert len(engine._swiglu_graphs) == 0


# ---------------------------------------------------------------------------
# Phase 3: Lossless Speculative Decoding & KV-Cache Rollback
# ---------------------------------------------------------------------------


def test_ngram_proposer_greedy_verification_and_kv_rollback() -> None:
    proposer = NgramDraftProposer(max_n=4, min_n=1)
    history = [10, 20, 30, 40, 50, 10, 20]
    draft = proposer.propose(history, k=3)
    assert draft == [30, 40, 50]

    # Case 1: Partial match (draft[0]=30 matches, draft[1]=40 mismatches against 99).
    target_preds = [
        (30, "a", False),
        (99, "b", False),
        (100, "c", False),
        (101, "d", False),
    ]
    emitted, rollback = verify_draft_tokens_greedy(draft, target_preds)
    assert [t[0] for t in emitted] == [30, 99]
    assert rollback == 2  # rolled back draft[1]=40 and draft[2]=50

    # Case 2: All 3 drafts match -> emit 3 drafts + 1 bonus token = 4 tokens, rollback 0.
    all_match = [
        (30, "a", False),
        (40, "b", False),
        (50, "c", False),
        (77, "bonus", False),
    ]
    emitted_all, rollback_all = verify_draft_tokens_greedy(draft, all_match)
    assert [t[0] for t in emitted_all] == [30, 40, 50, 77]
    assert rollback_all == 0

    tracker = SpeculativeSessionTracker(max_k=4, current_k=4)
    tracker.record_step(3, 3)
    assert tracker.acceptance_rate == 1.0

    # Verify GgufSimpleKVCache.truncate rolls back identically to unspeculated state.
    kv = GgufSimpleKVCache()
    k0 = torch.randn(1, 2, 4, 8)
    v0 = torch.randn(1, 2, 4, 8)
    kv.update(k0, v0, 0)
    assert kv.get_seq_length(0) == 4
    kv.truncate(2)
    assert kv.get_seq_length(0) == 2

    # Verify ShardModelRunner rollback + decode_multi_step_tokens.
    runner = ShardModelRunner(model_id="spec-test", shard_layer_start=0, shard_layer_end=0)
    runner._is_real_pytorch = True
    runner._use_simple_kv_cache = True
    runner._device = "cpu"
    runner._compute_dtype = torch.float32
    runner.hidden_dim = 8
    runner._eos_token_ids = {2}
    runner._norm = nn.Identity()  # type: ignore[assignment]
    lm_head = nn.Linear(8, 10, bias=False)
    with torch.no_grad():
        lm_head.weight.zero_()
        lm_head.weight[5, 0] = 10.0
        lm_head.weight[7, 1] = 10.0
    runner._lm_head = lm_head
    sess = runner._get_or_create_session("req-spec", 0)
    sess.past_key_values.update(torch.zeros((1, 2, 5, 4)), torch.zeros((1, 2, 5, 4)), 0)
    assert runner.rollback_request_cache("req-spec", 3) is True
    assert runner.get_request_kv_length("req-spec") == 3

    hidden_batch = np.zeros((2, 8), dtype=np.float32)
    hidden_batch[0, 0] = 1.0
    hidden_batch[1, 1] = 1.0
    decoded = runner.decode_multi_step_tokens(hidden_batch.tobytes(), (2, 8), request_id="req-spec")
    assert [d[0] for d in decoded] == [5, 7]
    runner.release()


# ---------------------------------------------------------------------------
# Phase 4: Native stable-diffusion.cpp Engine & Authenticated LAN Seeding
# ---------------------------------------------------------------------------


def test_sd_cpp_engine_progress_and_clean_cancellation(tmp_path: Path) -> None:
    fake_bin = tmp_path / "fake_sd_cli.py"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import sys, time\n"
        "from PIL import Image\n"
        "args = sys.argv[1:]\n"
        "out_p = args[args.index('-o') + 1]\n"
        "slow = '--slow' in args or 'SLOW' in ' '.join(args)\n"
        "for step in range(1, 4):\n"
        "    print(f'sampling step {step}/3', file=sys.stderr, flush=True)\n"
        "    if slow:\n"
        "        time.sleep(0.5)\n"
        "Image.new('RGB', (64, 64), color=(10, 20, 30)).save(out_p)\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    fake_gguf = tmp_path / "flux-klein.gguf"
    fake_gguf.write_bytes(b"GGUF\x03\x00\x00\x00test")

    engine = StableDiffusionCppEngine(binary_path=fake_bin)
    steps_seen: list[tuple[int, int]] = []
    res = engine.generate_image(
        diffusion_model_path=fake_gguf,
        media_dir=tmp_path / "out",
        prompt="a sunny lighthouse",
        width=64,
        height=64,
        steps=3,
        on_step=lambda cur, tot: steps_seen.append((cur, tot)),
    )
    assert res.output_path.is_file()
    assert steps_seen[-1] == (3, 3)

    stop_evt = threading.Event()
    timer = threading.Timer(0.1, stop_evt.set)
    timer.start()
    try:
        with pytest.raises(RuntimeError, match="cancelled"):
            engine.generate_image(
                diffusion_model_path=fake_gguf,
                media_dir=tmp_path / "out_cancel",
                prompt="SLOW cancel test",
                width=64,
                height=64,
                steps=3,
                stop_event=stop_evt,
            )
    finally:
        timer.cancel()


def test_lan_seeder_auth_range_and_path_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    sample_gguf = models_dir / "qwen-test.gguf"
    payload = b"GGUF\x03\x00\x00\x00" + b"0123456789ABCDEF" * 4
    sample_gguf.write_bytes(payload)
    outside_secret = tmp_path / "secret.gguf"
    outside_secret.write_bytes(b"SECRET")

    seeder = LanModelSeeder(models_dir)
    manifest = seeder.build_manifest(peer_id="p1", room_id="office-a")
    assert len(manifest.files) == 1
    assert manifest.files[0].rel_path == "qwen-test.gguf"
    assert parse_http_range_header("bytes=0-7", len(payload)).length == 8  # type: ignore[union-attr]
    with pytest.raises(PermissionError):
        seeder.resolve_safe_file("../secret.gguf")

    rt = main.LocalNodeRuntime()
    rt.state = NodeState.RUNNING
    rt.node_id = "seed-peer"
    rt.room_id = "office-a"
    monkeypatch.setattr(main, "runtime", rt)
    monkeypatch.setattr(rt.model_downloader, "models_dir", models_dir)

    client = TestClient(main.app)
    room_hash = main._resolve_lan_seed_room_hash()
    valid_tok = compute_lan_seed_token(room_hash)

    assert client.get("/p2p/seed/manifest").status_code == 403
    assert (
        client.get("/p2p/seed/manifest", headers={"X-ShardAi-Room-Auth": "wrong"}).status_code
        == 403
    )

    ok_man = client.get("/p2p/seed/manifest", headers={"X-ShardAi-Room-Auth": valid_tok})
    assert ok_man.status_code == 200
    assert ok_man.json()["files"][0]["rel_path"] == "qwen-test.gguf"

    trav = client.get(
        "/p2p/seed/file",
        params={"rel_path": "../secret.gguf"},
        headers={"X-ShardAi-Room-Auth": valid_tok},
    )
    assert trav.status_code == 403

    r206 = client.get(
        "/p2p/seed/file",
        params={"rel_path": "qwen-test.gguf"},
        headers={"X-ShardAi-Room-Auth": valid_tok, "Range": "bytes=0-7"},
    )
    assert r206.status_code == 206
    assert r206.content == b"GGUF\x03\x00\x00\x00"

    r416 = client.get(
        "/p2p/seed/file",
        params={"rel_path": "qwen-test.gguf"},
        headers={"X-ShardAi-Room-Auth": valid_tok, "Range": "bytes=9999-10050"},
    )
    assert r416.status_code == 416


# ---------------------------------------------------------------------------
# Phase 5 Final Closing Tests: 4-Node Rollback, Real TCP LAN Seed, Start-Node Plan
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_4node_multihop_speculative_kv_rollback_stops_before_tail() -> None:
    """Verify `spec_verify_rollback` cascades Head -> Middle1 -> Middle2 and skips Tail."""
    # Chain: Head [0..7] -> Middle1 [8..15] -> Middle2 [16..23] -> Tail [24..31]
    middle1 = main.LocalNodeRuntime()
    middle1.state = NodeState.RUNNING
    middle1.node_id = "middle-1"
    middle1.shard_layer_start = 8
    middle1.shard_layer_end = 15
    middle1.total_layers = 32
    middle1.peers = [
        PeerNodeInfo(
            peer_id="middle-2",
            ip_address="127.0.0.1",
            port=49202,
            shard_layer_start=16,
            shard_layer_end=23,
            role=PeerRole.PRIMARY,
        ),
        PeerNodeInfo(
            peer_id="tail-node",
            ip_address="127.0.0.1",
            port=49203,
            shard_layer_start=24,
            shard_layer_end=31,
            role=PeerRole.PRIMARY,
        ),
    ]
    middle2 = main.LocalNodeRuntime()
    middle2.state = NodeState.RUNNING
    middle2.node_id = "middle-2"
    middle2.shard_layer_start = 16
    middle2.shard_layer_end = 23
    middle2.total_layers = 32
    middle2.peers = [
        PeerNodeInfo(
            peer_id="tail-node",
            ip_address="127.0.0.1",
            port=49203,
            shard_layer_start=24,
            shard_layer_end=31,
            role=PeerRole.PRIMARY,
        ),
    ]

    rollback_calls: list[tuple[str, str, int]] = []
    forwarded: list[tuple[str, str, str]] = []

    class _MockRunner:
        def rollback_request_cache(self, req_id: str, new_len: int) -> bool:
            rollback_calls.append(("called", req_id, new_len))
            return True

    r1 = _MockRunner()
    r2 = _MockRunner()

    class _TrackedRunner1:
        def rollback_request_cache(self, req_id: str, new_len: int) -> bool:
            rollback_calls.append(("middle-1", req_id, new_len))
            return r1.rollback_request_cache(req_id, new_len)

    class _TrackedRunner2:
        def rollback_request_cache(self, req_id: str, new_len: int) -> bool:
            rollback_calls.append(("middle-2", req_id, new_len))
            return r2.rollback_request_cache(req_id, new_len)

    middle1.model_runner = _TrackedRunner1()  # type: ignore[assignment]
    middle2.model_runner = _TrackedRunner2()  # type: ignore[assignment]

    async def _send_from_m1(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 10.0, ack_timeout_seconds: float = 10.0
    ) -> None:
        del timeout_seconds, ack_timeout_seconds
        decoded = deserialize_tensor_bundle(frame)
        forwarded.append(("middle-1", peer.peer_id, decoded.stage_kind))
        if peer.peer_id == "middle-2":
            await middle2._run_tensor_bundle_stage(decoded, set())

    async def _send_from_m2(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 10.0, ack_timeout_seconds: float = 10.0
    ) -> None:
        del timeout_seconds, ack_timeout_seconds
        forwarded.append(("middle-2", peer.peer_id, deserialize_tensor_bundle(frame).stage_kind))

    middle1.send_frame_to_peer = _send_from_m1  # type: ignore[method-assign]
    middle2.send_frame_to_peer = _send_from_m2  # type: ignore[method-assign]

    req_id = str(uuid.uuid4())
    initial_rb = deserialize_tensor_bundle(
        serialize_tensor_bundle(
            request_id=req_id,
            stage_kind="spec_verify_rollback",
            tensors={},
            origin_ip="127.0.0.1",
            origin_port=49200,
            current_layer=7,
            total_layers=32,
            metadata={"target_kv_len": 12, "total_layers": 32},
            origin_peer_id="head-node",
            use_bfloat16_wire=False,
            force_compression=False,
        )
    )
    await middle1._run_tensor_bundle_stage(initial_rb, set())

    assert ("middle-1", req_id, 12) in rollback_calls
    assert ("middle-2", req_id, 12) in rollback_calls
    # Middle1 forwards to Middle2; Middle2 sees only Tail next, so stops cleanly!
    assert forwarded == [("middle-1", "middle-2", "spec_verify_rollback")]


@pytest.mark.asyncio
async def test_lan_seed_http_server_real_tcp_range_and_prefetch_e2e(tmp_path: Path) -> None:
    """Start real TCP LanSeedHttpServer and pull a cached GGUF shard from a second peer."""
    import httpx

    src_models = tmp_path / "peer_a_models"
    dst_models = tmp_path / "peer_b_models"
    src_models.mkdir(parents=True)
    dst_models.mkdir(parents=True)
    model_file = src_models / "tiny-lan-model.gguf"
    expected_bytes = b"GGUF\x03\x00\x00\x00" + bytes(range(256)) * 16
    model_file.write_bytes(expected_bytes)
    outside = tmp_path / "host_secret.gguf"
    outside.write_bytes(b"TOP_SECRET")

    room_hash = main._resolve_lan_seed_room_hash_for_room("office-sync")
    auth_token = compute_lan_seed_token(room_hash)

    srv = LanSeedHttpServer(
        models_dir=src_models,
        peer_id_fn=lambda: "peer-a",
        room_id_fn=lambda: "office-sync",
        room_hash_fn=lambda: room_hash,
    )
    port = await srv.start(bind_host="127.0.0.1", port=0)
    base_url = f"http://127.0.0.1:{port}"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            unauth = await client.get(f"{base_url}/p2p/seed/manifest")
            assert unauth.status_code == 403

            trav = await client.get(
                f"{base_url}/p2p/seed/file",
                params={"rel_path": "../host_secret.gguf"},
                headers={"X-ShardAi-Room-Auth": auth_token},
            )
            assert trav.status_code == 403

            part = await client.get(
                f"{base_url}/p2p/seed/file",
                params={"rel_path": "tiny-lan-model.gguf"},
                headers={"X-ShardAi-Room-Auth": auth_token, "Range": "bytes=0-15"},
            )
            assert part.status_code == 206
            assert part.content == expected_bytes[:16]

            oob = await client.get(
                f"{base_url}/p2p/seed/file",
                params={"rel_path": "tiny-lan-model.gguf"},
                headers={"X-ShardAi-Room-Auth": auth_token, "Range": "bytes=99999-100010"},
            )
            assert oob.status_code == 416

        dest_file = dst_models / "tiny-lan-model.gguf"
        fetched = await try_prefetch_from_lan_peers(
            peer_urls=[base_url],
            target_filename="tiny-lan-model.gguf",
            dest_path=dest_file,
            room_auth_token=auth_token,
        )
        assert fetched == dest_file
        assert dest_file.read_bytes() == expected_bytes
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_start_node_populates_cluster_plan_and_lan_seed_peers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `/start-node` configures LAN seed peers from beacons & stores `last_cluster_plan`."""
    from models.downloader import ModelDownloader

    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    monkeypatch.setenv("SHARDAI_TRACKER_ENABLED", "false")
    rt = main.LocalNodeRuntime()
    rt.model_downloader = ModelDownloader(
        cache_dir=tmp_path / "dl_cache",
        models_dir=tmp_path / "dl_models",
        catalog_cache_path=tmp_path / "dl_cat.json",
    )
    monkeypatch.setattr(main, "runtime", rt)

    async def _fake_beacons(**_kwargs: object) -> list[dict[str, object]]:
        return [
            {
                "node_id": "seeder-peer",
                "room_id": "lan-office",
                "model": "qwen-test-lan",
                "ram_gb": 16.0,
                "is_private": False,
                "p2p_port": 49188,
                "seed_port": 51234,
                "shard_layer_start": 0,
                "shard_layer_end": 15,
                "total_layers": 32,
                "role": "primary",
                "ip_address": "127.0.0.1",
            }
        ]

    async def _noop_async(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(main, "_scan_all_lan_beacons", _fake_beacons)
    monkeypatch.setattr(main.lan_mdns_service, "start_advertising", _noop_async)
    monkeypatch.setattr(main.zeroconf_discovery, "start_advertising", _noop_async)
    monkeypatch.setattr(rt, "start_coverage_monitor", lambda *_a, **_kw: None)

    client = TestClient(main.app)
    try:
        res = client.post(
            "/start-node",
            json={
                "node_id": "worker-lan-2",
                "model_id": "qwen-test-lan",
                "source_type": "huggingface",
                "network_mode": "lan",
                "room_id": "lan-office",
                "ram_gb": 8,
                "p2p_listen_port": 49189,
            },
        )
        assert res.status_code == 200, res.text
        assert rt.last_cluster_plan is not None
        assert rt.last_cluster_plan.model_id == "qwen-test-lan"
        assert sum(a.layer_count for a in rt.last_cluster_plan.assignments) == rt.total_layers
        assert rt.model_downloader._lan_seed_peers == ["http://127.0.0.1:51234"]
        assert rt.lan_seed_port is not None and rt.lan_seed_port > 0
    finally:
        stop_res = client.post("/stop-node")
        assert stop_res.status_code == 200
        assert rt.lan_seed_port is None
        assert rt.last_cluster_plan is None
