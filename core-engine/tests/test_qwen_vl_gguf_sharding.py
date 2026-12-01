"""Regression tests for Issue #109: Qwen-VL / MiniMax-H3 multi-node GGUF sharding."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import struct
import sys
import types
from typing import Any

os.environ.setdefault("SHARDAI_OFFLINE_MODE", "true")

import numpy as np
import pytest
import torch  # type: ignore[import-not-found]
from transformers import (  # type: ignore[import-not-found]
    AutoModelForCausalLM,
    Qwen2Config,
    Qwen3Config,
)

from main import LocalNodeRuntime
from models.gguf_shard_loader import (
    GGML_TYPE_F32,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q8_0,
    can_load_gguf_pytorch_shard,
    load_gguf_pytorch_shard,
)
from models.shard_runner import ShardModelRunner
from shard_engine.schemas import NodeState, PeerNodeInfo, PeerRole


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_kv(key: str, val_type: int, value: Any) -> bytes:
    out = _pack_gguf_str(key) + struct.pack("<I", val_type)
    if val_type == 4:
        return out + struct.pack("<I", int(value))
    if val_type == 6:
        return out + struct.pack("<f", float(value))
    if val_type == 7:
        return out + struct.pack("<?", bool(value))
    if val_type == 8:
        return out + _pack_gguf_str(str(value))
    if val_type == 9:
        items = list(value)
        body = bytearray(struct.pack("<IQ", 8, len(items)))
        for item in items:
            body.extend(_pack_gguf_str(str(item)))
        return out + bytes(body)
    raise ValueError(f"Unsupported test KV type: {val_type}")


def _encode_q8_0(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Quantize a float32 array to Q8_0 (block=32, 34B) and return (bytes, ref_f32)."""
    flat = arr.astype(np.float32).reshape(-1, 32)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / 127.0, 0.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    quants = np.where(
        scales_f32 > 0, np.clip(np.round(flat / scales_f32), -127, 127), 0
    ).astype(np.int8)
    blocks = bytearray()
    for i in range(flat.shape[0]):
        blocks.extend(scales[i].tobytes())
        blocks.extend(quants[i].tobytes())
    ref = (scales_f32 * quants.astype(np.float32)).reshape(arr.shape)
    return bytes(blocks), ref


def _encode_q4_k(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Encode float32 array into Q4_K (block=256, 144B) with exact reference values."""
    flat = arr.astype(np.float32).reshape(-1, 256)
    blocks = bytearray()
    refs = np.zeros_like(flat, dtype=np.float32)
    for b in range(flat.shape[0]):
        row = flat[b].reshape(8, 32)
        d = np.float16(0.25)
        dmin = np.float16(0.1)
        d_f = float(d)
        dmin_f = float(dmin)
        scales_u6 = np.full(8, 4, dtype=np.uint8)
        mins_u6 = np.full(8, 2, dtype=np.uint8)
        scales_bytes = bytearray(12)
        for j in range(4):
            scales_bytes[j] = int(scales_u6[j]) & 63
            scales_bytes[j + 4] = int(mins_u6[j]) & 63
            scales_bytes[j + 8] = (int(scales_u6[j + 4]) & 0x0F) | (
                (int(mins_u6[j + 4]) & 0x0F) << 4
            )
            scales_bytes[j] |= (int(scales_u6[j + 4]) >> 4) << 6
            scales_bytes[j + 4] |= (int(mins_u6[j + 4]) >> 4) << 6
        q_vals = np.zeros((8, 32), dtype=np.uint8)
        for g in range(8):
            sc = d_f * float(scales_u6[g])
            mn = dmin_f * float(mins_u6[g])
            q_vals[g] = np.clip(np.round((row[g] + mn) / sc), 0, 15).astype(np.uint8)
            refs[b, g * 32 : (g + 1) * 32] = sc * q_vals[g].astype(np.float32) - mn
        qs = bytearray()
        for pair in range(4):
            lo = q_vals[2 * pair]
            hi = q_vals[2 * pair + 1]
            qs.extend((lo | (hi << 4)).astype(np.uint8).tobytes())
        blocks.extend(d.tobytes())
        blocks.extend(dmin.tobytes())
        blocks.extend(scales_bytes)
        blocks.extend(qs)
    return bytes(blocks), refs.reshape(arr.shape)


def _write_gguf_file(
    path: Path,
    *,
    kvs: list[tuple[str, int, Any]],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
    min_size_bytes: int = 0,
) -> None:
    """Write a valid GGUF v3 binary file, optionally padded to `min_size_bytes`."""
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs))
    kv_blob = bytearray()
    for key, vtype, val in kvs:
        kv_blob.extend(_pack_gguf_kv(key, vtype, val))

    tensor_hdr = bytearray()
    data_blob = bytearray()
    for name, shape_pt, ggml_type, raw_bytes in tensors:
        dims_gguf = tuple(reversed(shape_pt))
        rel_offset = len(data_blob)
        tensor_hdr.extend(_pack_gguf_str(name))
        tensor_hdr.extend(struct.pack("<I", len(dims_gguf)))
        tensor_hdr.extend(struct.pack(f"<{len(dims_gguf)}Q", *dims_gguf))
        tensor_hdr.extend(struct.pack("<IQ", ggml_type, rel_offset))
        data_blob.extend(raw_bytes)
        pad = (-len(data_blob)) % alignment
        if pad:
            data_blob.extend(b"\x00" * pad)

    pre_data_len = len(header) + len(kv_blob) + len(tensor_hdr)
    hdr_pad = (-pre_data_len) % alignment
    with path.open("wb") as f:
        f.write(header)
        f.write(kv_blob)
        f.write(tensor_hdr)
        if hdr_pad:
            f.write(b"\x00" * hdr_pad)
        f.write(data_blob)
        written = f.tell()
        if min_size_bytes > written:
            f.write(b"\x00" * (min_size_bytes - written))


def _build_qwen_vl_gguf(
    path: Path,
    *,
    arch: str,
    seed: int = 41,
    quantized: bool = True,
    include_vision_tensors: bool = True,
    min_size_bytes: int = 0,
) -> tuple[Any, Any]:
    """Synthesize a 4-layer `qwen3vl` (with q/k norms) or `qwen2vl`/`qwen25vl` (with qkv biases) GGUF."""
    torch.manual_seed(seed)
    use_qk_norm = arch == "qwen3vl"
    if use_qk_norm:
        cfg: Any = Qwen3Config(
            vocab_size=256,
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            rope_parameters={"rope_theta": 1000000.0, "rope_type": "default"},
        )
    else:
        cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=256,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            max_position_embeddings=128,
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            rope_parameters={"rope_theta": 1000000.0, "rope_type": "default"},
        )

    ref_model = AutoModelForCausalLM.from_config(cfg).eval()
    with torch.no_grad():
        for name, param in ref_model.named_parameters():
            if "q_norm" in name or "k_norm" in name:
                param.uniform_(0.75, 1.25)
            elif "norm" in name:
                param.fill_(1.0)
            else:
                param.mul_(0.25)

    vocab_tokens = [f"<tok_{i}>" for i in range(256)]
    vocab_tokens[0] = "<unk>"
    vocab_tokens[1] = "<s>"
    vocab_tokens[2] = "<|im_end|>"
    vocab_tokens[3] = "Hello"
    vocab_tokens[4] = " "
    vocab_tokens[5] = "vision"

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, arch),
        ("general.alignment", 4, 32),
        (f"{arch}.block_count", 4, cfg.num_hidden_layers),
        (f"{arch}.embedding_length", 4, cfg.hidden_size),
        (f"{arch}.feed_forward_length", 4, cfg.intermediate_size),
        (f"{arch}.context_length", 4, cfg.max_position_embeddings),
        (f"{arch}.attention.head_count", 4, cfg.num_attention_heads),
        (f"{arch}.attention.head_count_kv", 4, cfg.num_key_value_heads),
        (f"{arch}.attention.key_length", 4, cfg.head_dim),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, float(cfg.rms_norm_eps)),
        (f"{arch}.rope.freq_base", 6, 1000000.0),
        (f"{arch}.rope.dimension_count", 4, cfg.head_dim),
        ("tokenizer.ggml.tokens", 9, vocab_tokens),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.ggml.add_bos_token", 7, False),
    ]

    hf_to_gguf = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    }
    leaf_map = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.q_proj.bias": "attn_q.bias",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.k_proj.bias": "attn_k.bias",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.v_proj.bias": "attn_v.bias",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }

    gguf_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    updated_state: dict[str, torch.Tensor] = {}

    for hf_name, tensor in ref_model.state_dict().items():
        if hf_name in hf_to_gguf:
            g_name = hf_to_gguf[hf_name]
        else:
            parts = hf_name.split(".", 3)
            g_name = f"blk.{parts[2]}.{leaf_map[parts[3]]}"

        arr = tensor.detach().cpu().to(torch.float32).numpy()
        if not quantized or tensor.ndim == 1:
            gtype = GGML_TYPE_F32
            raw = arr.astype("<f4").tobytes()
            ref_t = torch.from_numpy(arr)
        elif "gate_proj" in hf_name or "up_proj" in hf_name:
            gtype = GGML_TYPE_Q4_K
            raw, ref_arr = _encode_q4_k(arr)
            ref_t = torch.from_numpy(ref_arr)
        else:
            gtype = GGML_TYPE_Q8_0
            raw, ref_arr = _encode_q8_0(arr)
            ref_t = torch.from_numpy(ref_arr)

        gguf_tensors.append((g_name, tuple(tensor.shape), gtype, raw))
        updated_state[hf_name] = ref_t

    if include_vision_tensors:
        # Vision encoder tensors embedded in multimodal GGUFs must be safely skipped by decoder sharding.
        dummy_vis = np.zeros((16, 16), dtype=np.float32).astype("<f4").tobytes()
        gguf_tensors.append(("v.blk.0.attn_qkv.weight", (16, 16), GGML_TYPE_F32, dummy_vis))
        gguf_tensors.append(("mm.model.mlp.0.weight", (16, 16), GGML_TYPE_F32, dummy_vis))

    ref_model.load_state_dict(updated_state)
    _write_gguf_file(
        path,
        kvs=kvs,
        tensors=gguf_tensors,
        min_size_bytes=min_size_bytes,
    )
    return cfg, ref_model


@pytest.mark.parametrize("arch", ["qwen2vl", "qwen25vl", "qwen3vl"])
def test_can_load_gguf_pytorch_shard_accepts_qwen_vl_architectures(
    tmp_path: Path,
    arch: str,
) -> None:
    """`can_load_gguf_pytorch_shard` accepts valid `qwen2vl`, `qwen25vl`, and `qwen3vl` GGUFs."""
    gguf_path = tmp_path / f"tiny-{arch}.gguf"
    _build_qwen_vl_gguf(gguf_path, arch=arch, quantized=True)
    assert can_load_gguf_pytorch_shard(gguf_path) is True


def test_can_load_gguf_pytorch_shard_rejects_mmproj_and_missing_decoder_ggufs(
    tmp_path: Path,
) -> None:
    """`can_load_gguf_pytorch_shard` rejects mmproj-only, MoE/exotic, and incomplete-metadata GGUFs."""
    dummy_weight = np.ones((8, 8), dtype=np.float32).astype("<f4").tobytes()
    dummy_vec = np.ones((8,), dtype=np.float32).astype("<f4").tobytes()

    # 1. Standard CLIP mmproj projector-only GGUF
    mmproj_clip = tmp_path / "mmproj-model-f16.gguf"
    _write_gguf_file(
        mmproj_clip,
        kvs=[
            ("general.architecture", 8, "clip"),
            ("clip.vision.block_count", 4, 24),
        ],
        tensors=[("v.blk.0.attn_qkv.weight", (8, 8), GGML_TYPE_F32, dummy_weight)],
    )
    assert can_load_gguf_pytorch_shard(mmproj_clip) is False

    # 2. Projector-only GGUF tagged with qwen3vl arch but lacking decoder tensors/metadata
    mmproj_qwen3vl = tmp_path / "mmproj-qwen3vl-f16.gguf"
    _write_gguf_file(
        mmproj_qwen3vl,
        kvs=[
            ("general.architecture", 8, "qwen3vl"),
            ("qwen3vl.block_count", 4, 24),
            ("qwen3vl.embedding_length", 4, 1024),
            ("qwen3vl.feed_forward_length", 4, 4096),
            ("qwen3vl.attention.head_count", 4, 16),
        ],
        tensors=[("v.blk.0.attn_qkv.weight", (8, 8), GGML_TYPE_F32, dummy_weight)],
    )
    assert can_load_gguf_pytorch_shard(mmproj_qwen3vl) is False

    # 3. Exotic/MoE GGUF missing dense feed_forward_length or MoE arch name
    moe_gguf = tmp_path / "qwen3moe-test.gguf"
    _write_gguf_file(
        moe_gguf,
        kvs=[
            ("general.architecture", 8, "qwen3moe"),
            ("qwen3moe.block_count", 4, 4),
            ("qwen3moe.embedding_length", 4, 64),
            ("qwen3moe.attention.head_count", 4, 4),
        ],
        tensors=[
            ("token_embd.weight", (16, 8), GGML_TYPE_F32, np.ones((16, 8), dtype=np.float32).tobytes()),
            ("output_norm.weight", (8,), GGML_TYPE_F32, dummy_vec),
            ("blk.0.attn_q.weight", (8, 8), GGML_TYPE_F32, dummy_weight),
        ],
    )
    assert can_load_gguf_pytorch_shard(moe_gguf) is False

    # 4. Supported arch missing required dense metadata key (feed_forward_length)
    missing_meta = tmp_path / "qwen3vl-missing-ffn-len.gguf"
    _write_gguf_file(
        missing_meta,
        kvs=[
            ("general.architecture", 8, "qwen3vl"),
            ("qwen3vl.block_count", 4, 4),
            ("qwen3vl.embedding_length", 4, 8),
            ("qwen3vl.attention.head_count", 4, 2),
        ],
        tensors=[
            ("token_embd.weight", (16, 8), GGML_TYPE_F32, np.ones((16, 8), dtype=np.float32).tobytes()),
            ("output_norm.weight", (8,), GGML_TYPE_F32, dummy_vec),
            ("blk.0.attn_q.weight", (8, 8), GGML_TYPE_F32, dummy_weight),
        ],
    )
    assert can_load_gguf_pytorch_shard(missing_meta) is False

    # 5. Supported arch missing output_norm.weight
    missing_norm = tmp_path / "qwen2vl-missing-output-norm.gguf"
    _write_gguf_file(
        missing_norm,
        kvs=[
            ("general.architecture", 8, "qwen2vl"),
            ("qwen2vl.block_count", 4, 4),
            ("qwen2vl.embedding_length", 4, 8),
            ("qwen2vl.feed_forward_length", 4, 16),
            ("qwen2vl.attention.head_count", 4, 2),
        ],
        tensors=[
            ("token_embd.weight", (16, 8), GGML_TYPE_F32, np.ones((16, 8), dtype=np.float32).tobytes()),
            ("blk.0.attn_q.weight", (8, 8), GGML_TYPE_F32, dummy_weight),
        ],
    )
    assert can_load_gguf_pytorch_shard(missing_norm) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arch", "filename"),
    [
        ("qwen3vl", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
        ("qwen2vl", "qwen2vl_7b-Q4_K_M.gguf"),
    ],
)
async def test_qwen_vl_two_node_gguf_p2p_pipeline_matches_single_node_without_nack(
    tmp_path: Path,
    arch: str,
    filename: str,
) -> None:
    """Two-node `qwen3vl` (MiniMax-H3) and `qwen2vl` GGUF shards run P2P pipeline matching single-node output."""
    gguf_path = tmp_path / filename
    # Pad > 1 MiB to exercise the real multi-node production GGUF runner path.
    _cfg, ref_model = _build_qwen_vl_gguf(
        gguf_path,
        arch=arch,
        seed=77 if arch == "qwen3vl" else 88,
        quantized=True,
        include_vision_tensors=True,
        min_size_bytes=1_100_000,
    )
    assert gguf_path.stat().st_size > 1_048_576
    assert can_load_gguf_pytorch_shard(gguf_path) is True

    head_shard = load_gguf_pytorch_shard(gguf_path, shard_layer_start=0, shard_layer_end=1, device="cpu")
    tail_shard = load_gguf_pytorch_shard(gguf_path, shard_layer_start=2, shard_layer_end=3, device="cpu")
    try:
        assert len(head_shard.layers) == 2
        assert len(tail_shard.layers) == 2
        if arch == "qwen3vl":
            assert head_shard.layers[0].self_attn.q_norm is not None
            assert head_shard.layers[0].self_attn.k_norm is not None
        else:
            assert head_shard.layers[0].self_attn.q_proj.bias is not None
            assert head_shard.layers[0].self_attn.k_proj.bias is not None
            assert head_shard.layers[0].self_attn.v_proj.bias is not None
    finally:
        if head_shard.tokenizer is not None:
            head_shard.tokenizer.close()
        if tail_shard.tokenizer is not None:
            tail_shard.tokenizer.close()
        if head_shard.ggml_engine is not None:
            head_shard.ggml_engine.close()
        if tail_shard.ggml_engine is not None:
            tail_shard.ggml_engine.close()

    head = LocalNodeRuntime()
    tail = LocalNodeRuntime()
    head.state = NodeState.RUNNING
    head.model_id = f"test/{arch}-multinode"
    head.shard_layer_start = 0
    head.shard_layer_end = 1
    head.total_layers = 4
    head.model_runner = ShardModelRunner(
        model_id=head.model_id,
        model_path=str(gguf_path),
        shard_layer_start=0,
        shard_layer_end=1,
        total_layers=4,
        max_ram_mb=2048,
    )

    tail.state = NodeState.RUNNING
    tail.model_id = head.model_id
    tail.shard_layer_start = 2
    tail.shard_layer_end = 3
    tail.total_layers = 4
    tail.model_runner = ShardModelRunner(
        model_id=tail.model_id,
        model_path=str(gguf_path),
        shard_layer_start=2,
        shard_layer_end=3,
        total_layers=4,
        max_ram_mb=2048,
    )

    assert head.model_runner.is_real_model is True
    assert head.model_runner.has_native_llama is False
    assert head.model_runner.supports_pipeline_sharding is True
    assert tail.model_runner.is_real_model is True
    assert tail.model_runner.has_native_llama is False
    assert tail.model_runner.supports_pipeline_sharding is True

    prompt_ids = head.model_runner.tokenize("Hello vision")
    expected_ids: list[int] = []
    with torch.inference_mode():
        cur_ids = torch.tensor([prompt_ids], dtype=torch.long)
        for _ in range(4):
            logits = ref_model(cur_ids).logits[:, -1, :]
            next_id = int(torch.argmax(logits, dim=-1).item())
            expected_ids.append(next_id)
            cur_ids = torch.cat([cur_ids, torch.tensor([[next_id]])], dim=1)

    head_port = await head.start_p2p_listener(port=0)
    tail_port = await tail.start_p2p_listener(port=0)
    head.p2p_listen_port = head_port
    tail.p2p_listen_port = tail_port
    head.peers = [
        PeerNodeInfo(
            peer_id="vl-tail",
            ip_address="127.0.0.1",
            port=tail_port,
            shard_layer_start=2,
            shard_layer_end=3,
            role=PeerRole.PRIMARY,
        )
    ]
    tail.peers = [
        PeerNodeInfo(
            peer_id="vl-head",
            ip_address="127.0.0.1",
            port=head_port,
            shard_layer_start=0,
            shard_layer_end=1,
            role=PeerRole.PRIMARY,
        )
    ]

    try:
        produced_ids: list[int] = []
        async for _rid, _step, tok_id, _text, _eos in head.stream_p2p_pipeline_tokens(
            prompt="Hello vision",
            max_tokens=4,
            temperature=0.0,
        ):
            produced_ids.append(tok_id)
        assert produced_ids == expected_ids
    finally:
        await head.stop_p2p_listener()
        await tail.stop_p2p_listener()
        head.model_runner.release()
        tail.model_runner.release()


def test_unsupported_multinode_gguf_logs_warning_and_preserves_small_synthetic_gguf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unsupported >1 MiB multi-node GGUF logs diagnostic warning on llama_cpp fallback; <1 MiB stub stays dummy."""
    small_stub = tmp_path / "small-synthetic.gguf"
    small_stub.write_bytes(b"GGUF" + b"\x00" * 128)
    small_runner = ShardModelRunner(
        model_id="test/small-stub",
        model_path=str(small_stub),
        shard_layer_start=0,
        shard_layer_end=1,
        total_layers=4,
    )
    assert small_runner.is_real_model is False
    assert small_runner.supports_pipeline_sharding is False

    large_unsupported = tmp_path / "unsupported-moe.gguf"
    _write_gguf_file(
        large_unsupported,
        kvs=[
            ("general.architecture", 8, "qwen3moe"),
            ("qwen3moe.block_count", 4, 4),
        ],
        tensors=[("blk.0.attn_norm.weight", (8,), GGML_TYPE_F32, np.ones(8, dtype=np.float32).tobytes())],
        min_size_bytes=1_100_000,
    )
    assert can_load_gguf_pytorch_shard(large_unsupported) is False

    fake_llama_cpp = types.ModuleType("llama_cpp")

    def _failing_llama(**_kwargs: Any) -> Any:
        raise RuntimeError("unsupported arch")

    fake_llama_cpp.Llama = _failing_llama  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_llama_cpp)

    with caplog.at_level(logging.WARNING, logger="shardai.models.runner"):
        with pytest.raises(RuntimeError, match="unsupported arch"):
            ShardModelRunner(
                model_id="test/unsupported-moe",
                model_path=str(large_unsupported),
                shard_layer_start=0,
                shard_layer_end=1,
                total_layers=4,
            )

    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("unsupported by PyTorch layer sharding" in msg for msg in warnings)
    assert any("_native_handle is None" in msg for msg in warnings)
