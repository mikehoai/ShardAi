"""Regression tests for Issue #132:
1. Chunked prefill in `ShardModelRunner.forward_pass` must not split `non_causal_spans`
   across chunk boundaries.
2. `GgufMLP.forward` must fall back cleanly to modular SwiGLU when `engine._api.has_silu_mul`
   is `False` (or missing) or when `fused_swiglu_mlp` raises `RuntimeError`.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch  # type: ignore[import-not-found]
import torch.nn as nn  # type: ignore[import-not-found]

from models.ggml_native import GgmlNativeEngine
from models.gguf_shard_loader import (
    GgufAttention,
    GgufDecoderLayer,
    GgufMLP,
    GgufQuantizedLinear,
    GgufRMSNorm,
    GgufRotaryEmbedding,
)
from models.shard_runner import ShardModelRunner, _resolve_prefill_chunk_ranges


def _make_q8_0_weight(out_f: int, in_f: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    n_blocks = (out_f * in_f) // 32
    buf = np.zeros((n_blocks, 34), dtype=np.uint8)
    scale_u16 = int(np.float16(0.025).view(np.uint16))
    buf[:, 0] = scale_u16 & 0xFF
    buf[:, 1] = (scale_u16 >> 8) & 0xFF
    buf[:, 2:] = rng.integers(-32, 32, size=(n_blocks, 32), dtype=np.int8).view(np.uint8)
    return torch.from_numpy(buf.reshape(-1).copy())


def _make_f32_linear(in_f: int, out_f: int, seed: int) -> nn.Linear:
    gen = torch.Generator().manual_seed(seed)
    lin = nn.Linear(in_f, out_f, bias=False, dtype=torch.float32)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.15)
    return lin


def _build_test_runner(seed: int = 100) -> ShardModelRunner:
    hidden_dim = 16
    num_heads = 2
    num_kv_heads = 2
    head_dim = 8
    inter_dim = 24

    runner = ShardModelRunner(model_id="vlm-chunk-test", shard_layer_start=0, shard_layer_end=1)
    runner._is_real_pytorch = True
    runner._use_simple_kv_cache = True
    runner._device = "cpu"
    runner._compute_dtype = torch.float32
    runner.hidden_dim = hidden_dim
    runner._hf_config = SimpleNamespace(model_type="qwen3_vl", hidden_size=hidden_dim)
    runner._rotary_emb = GgufRotaryEmbedding(rotary_dim=head_dim, rope_theta=10000.0)

    layers: list[nn.Module] = []
    for layer_idx in range(2):
        s_base = seed + layer_idx * 20
        attn = GgufAttention(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rotary_dim=head_dim,
            attn_scale=head_dim**-0.5,
        )
        attn.q_proj = _make_f32_linear(hidden_dim, hidden_dim, s_base + 1)
        attn.k_proj = _make_f32_linear(hidden_dim, hidden_dim, s_base + 2)
        attn.v_proj = _make_f32_linear(hidden_dim, hidden_dim, s_base + 3)
        attn.o_proj = _make_f32_linear(hidden_dim, hidden_dim, s_base + 4)

        mlp = GgufMLP(use_gelu_tanh=False)
        mlp.gate_proj = _make_f32_linear(hidden_dim, inter_dim, s_base + 5)
        mlp.up_proj = _make_f32_linear(hidden_dim, inter_dim, s_base + 6)
        mlp.down_proj = _make_f32_linear(inter_dim, hidden_dim, s_base + 7)

        layers.append(
            GgufDecoderLayer(
                self_attn=attn,
                mlp=mlp,
                input_layernorm=GgufRMSNorm(torch.ones(hidden_dim, dtype=torch.float32)),
                post_attention_layernorm=GgufRMSNorm(torch.ones(hidden_dim, dtype=torch.float32)),
            )
        )
    runner._layers = layers
    return runner


def test_resolve_prefill_chunk_ranges_preserves_non_causal_spans() -> None:
    assert _resolve_prefill_chunk_ranges(0, 512, [(0, 10)]) == []
    assert _resolve_prefill_chunk_ranges(1000, 512, None) == [(0, 512), (512, 1000)]

    # Span exceeding chunk_size crossing 512 snaps back to 200, then executes [200, 800) whole.
    assert _resolve_prefill_chunk_ranges(1000, 512, [(200, 800)]) == [
        (0, 200),
        (200, 800),
        (800, 1000),
    ]

    # Smaller span crossing 512 snaps back to 400 so every chunk stays <= 512.
    assert _resolve_prefill_chunk_ranges(1000, 512, [(400, 600)]) == [
        (0, 400),
        (400, 912),
        (912, 1000),
    ]

    # Span starting at 0 larger than chunk_size extends to span_end.
    assert _resolve_prefill_chunk_ranges(1000, 512, [(0, 600)]) == [(0, 600), (600, 1000)]

    # Touching spans at 512 do not split either bidirectional block.
    assert _resolve_prefill_chunk_ranges(1000, 512, [(100, 512), (512, 900)]) == [
        (0, 512),
        (512, 1000),
    ]

    # Strictly overlapping spans merge so neither is ever split across chunks.
    assert _resolve_prefill_chunk_ranges(1000, 512, [(500, 900), (100, 550)]) == [
        (0, 100),
        (100, 900),
        (900, 1000),
    ]

    # Out-of-bounds and inverted spans are normalized safely.
    assert _resolve_prefill_chunk_ranges(100, 512, [(80, 40), (-5, 20), (90, 200)]) == [(0, 100)]


def test_shard_runner_chunked_prefill_matches_unchunked_with_boundary_non_causal_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _build_test_runner()
    try:
        seq_len = 16
        hidden_dim = 16
        rng = np.random.default_rng(42)
        emb = rng.standard_normal((seq_len, hidden_dim)).astype(np.float32)
        emb_bytes = emb.tobytes()
        spans = [(2, 11)]  # Crosses chunk_size=6 boundary and exceeds chunk_size=6.

        # 3D M-RoPE positions for text + vision block + text.
        mrope = np.zeros((3, seq_len), dtype=np.int64)
        for t in range(seq_len):
            if 2 <= t < 11:
                idx = t - 2
                mrope[0, t] = 2
                mrope[1, t] = 2 + (idx // 3)
                mrope[2, t] = 2 + (idx % 3)
            elif t < 2:
                mrope[:, t] = t
            else:
                mrope[:, t] = 5 + (t - 11)

        # 1. Reference unchunked prefill + decode step.
        monkeypatch.setenv("SHARDAI_LOCAL_PREFILL_CHUNK_TOKENS", "64")
        ref_bytes, ref_shape = runner.forward_pass(
            emb_bytes,
            shape=(seq_len, hidden_dim),
            request_id="unchunked-req",
            step_index=0,
            mrope_positions=mrope,
            non_causal_spans=spans,
        )
        step1_emb = rng.standard_normal((1, hidden_dim)).astype(np.float32).tobytes()
        ref_step1_bytes, _ = runner.forward_pass(
            step1_emb, shape=(1, hidden_dim), request_id="unchunked-req", step_index=1
        )

        # 2. Causal-only control (no non_causal_spans) must differ inside [2, 11).
        causal_bytes, _ = runner.forward_pass(
            emb_bytes,
            shape=(seq_len, hidden_dim),
            request_id="causal-only-req",
            step_index=0,
            mrope_positions=mrope,
            non_causal_spans=None,
        )

        # 3. Chunked prefill with chunk_size=6 must align chunk edges around [2, 11)
        #    and match unchunked execution within float32 tolerance.
        monkeypatch.setenv("SHARDAI_LOCAL_PREFILL_CHUNK_TOKENS", "6")
        chunk_bytes, chunk_shape = runner.forward_pass(
            emb_bytes,
            shape=(seq_len, hidden_dim),
            request_id="chunked-req",
            step_index=0,
            mrope_positions=mrope,
            non_causal_spans=spans,
        )
        chunk_step1_bytes, _ = runner.forward_pass(
            step1_emb, shape=(1, hidden_dim), request_id="chunked-req", step_index=1
        )

        assert chunk_shape == ref_shape == (seq_len, hidden_dim)
        ref_arr = np.frombuffer(ref_bytes, dtype=np.float32).reshape(ref_shape)
        chunk_arr = np.frombuffer(chunk_bytes, dtype=np.float32).reshape(chunk_shape)
        causal_arr = np.frombuffer(causal_bytes, dtype=np.float32).reshape(ref_shape)

        # Confirm token 2 genuinely attended to tokens [6..10] inside the bidirectional span.
        assert not np.allclose(ref_arr[2], causal_arr[2], atol=1e-4)
        assert np.allclose(chunk_arr, ref_arr, atol=1e-5)

        ref_s1 = np.frombuffer(ref_step1_bytes, dtype=np.float32)
        chunk_s1 = np.frombuffer(chunk_step1_bytes, dtype=np.float32)
        assert np.allclose(chunk_s1, ref_s1, atol=1e-5)
    finally:
        runner.release()


def test_gguf_mlp_falls_back_when_has_silu_mul_is_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g_lin = GgufQuantizedLinear(_make_q8_0_weight(32, 32, 101), 32, 32, 8)
    u_lin = GgufQuantizedLinear(_make_q8_0_weight(32, 32, 102), 32, 32, 8)
    d_lin = GgufQuantizedLinear(_make_q8_0_weight(32, 32, 103), 32, 32, 8)

    mlp = GgufMLP(use_gelu_tanh=False)
    mlp.gate_proj, mlp.up_proj, mlp.down_proj = g_lin, u_lin, d_lin

    engine = GgmlNativeEngine()
    try:
        assert g_lin.attach_ggml_engine(engine)
        assert u_lin.attach_ggml_engine(engine)
        assert d_lin.attach_ggml_engine(engine)

        gen = torch.Generator().manual_seed(77)
        x = torch.randn((1, 5, 32), generator=gen, dtype=torch.float32)
        with torch.inference_mode():
            expected = d_lin(torch.nn.functional.silu(g_lin(x)) * u_lin(x))

        # Simulate libggml-base build lacking ggml_silu/ggml_mul.
        monkeypatch.setattr(engine._api, "has_silu_mul", False)

        def _unexpected_fused(*args: Any, **kwargs: Any) -> np.ndarray:
            raise AssertionError("fused_swiglu_mlp must not be called when has_silu_mul is False")

        monkeypatch.setattr(engine, "fused_swiglu_mlp", _unexpected_fused)

        with torch.inference_mode():
            actual = mlp(x)

        assert torch.allclose(actual, expected, atol=1e-5)
    finally:
        engine.close()


def test_gguf_mlp_falls_back_when_api_missing_or_fused_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g_lin = GgufQuantizedLinear(_make_q8_0_weight(32, 32, 201), 32, 32, 8)
    u_lin = GgufQuantizedLinear(_make_q8_0_weight(32, 32, 202), 32, 32, 8)
    d_lin = GgufQuantizedLinear(_make_q8_0_weight(32, 32, 203), 32, 32, 8)

    mlp = GgufMLP(use_gelu_tanh=False)
    mlp.gate_proj, mlp.up_proj, mlp.down_proj = g_lin, u_lin, d_lin

    engine = GgmlNativeEngine()
    try:
        assert g_lin.attach_ggml_engine(engine)
        assert u_lin.attach_ggml_engine(engine)
        assert d_lin.attach_ggml_engine(engine)

        gen = torch.Generator().manual_seed(88)
        x = torch.randn((1, 3, 32), generator=gen, dtype=torch.float32)
        with torch.inference_mode():
            expected = d_lin(torch.nn.functional.silu(g_lin(x)) * u_lin(x))

        # Case 1: `fused_swiglu_mlp` raises RuntimeError at runtime -> clean modular fallback.
        def _failing_fused(*args: Any, **kwargs: Any) -> np.ndarray:
            raise RuntimeError("simulated libggml fused SwiGLU failure")

        monkeypatch.setattr(engine, "fused_swiglu_mlp", _failing_fused)
        with torch.inference_mode():
            actual_rt = mlp(x)
        assert torch.allclose(actual_rt, expected, atol=1e-5)
    finally:
        engine.close()

    # Case 2: custom/stub engine missing `_api` (or `_api=None`) skips fused path cleanly.
    for fake_api_present in (False, True):
        stub_engine = SimpleNamespace(is_closed=False)
        if fake_api_present:
            stub_engine._api = None

        def _forbid_fused(*args: Any, **kwargs: Any) -> np.ndarray:
            raise AssertionError("fused_swiglu_mlp must not be called without _api.has_silu_mul")

        stub_engine.fused_swiglu_mlp = _forbid_fused

        stub_mlp = GgufMLP(use_gelu_tanh=False)
        stub_mlp.gate_proj = _make_f32_linear(8, 12, 301)
        stub_mlp.up_proj = _make_f32_linear(8, 12, 302)
        stub_mlp.down_proj = _make_f32_linear(12, 8, 303)
        for proj in (stub_mlp.gate_proj, stub_mlp.up_proj, stub_mlp.down_proj):
            proj._ggml_engine = stub_engine  # type: ignore[attr-defined]
            proj._ggml_handle = SimpleNamespace(out_features=proj.out_features)  # type: ignore[attr-defined]

        x_stub = torch.randn((1, 4, 8), dtype=torch.float32)
        with torch.inference_mode():
            expected_stub = stub_mlp.down_proj(
                torch.nn.functional.silu(stub_mlp.gate_proj(x_stub)) * stub_mlp.up_proj(x_stub)
            )
            actual_stub = stub_mlp(x_stub)
        assert torch.allclose(actual_stub, expected_stub, atol=1e-6)
