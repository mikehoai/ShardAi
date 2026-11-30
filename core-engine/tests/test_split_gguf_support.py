"""Unit tests for Issue #89: split GGUF sizing, fingerprinting, and multi-part shard loading."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
import struct
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch  # type: ignore[import-not-found]
from transformers import AutoModelForCausalLM, Qwen2Config  # type: ignore[import-not-found]

import main as main_module
from main import app, runtime
import models.downloader as downloader_module
import models.gguf_shard_loader as gguf_shard_loader_module
from models.downloader import (
    FINGERPRINT_HEAD_BYTES,
    GGUF_MAGIC,
    DownloadProgressEvent,
    ModelDownloader,
    compute_model_fingerprint,
    resolve_split_gguf_part_paths,
)
from models.gguf_shard_loader import (
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q8_0,
    GgufSimpleKVCache,
    can_load_gguf_pytorch_shard,
    load_gguf_pytorch_shard,
    read_gguf_header_and_tensors,
)
from shard_engine.memory_manager import calculate_max_layers
from shard_engine.schemas import NodeState


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_kv(key: str, val_type: int, value: Any) -> bytes:
    out = _pack_gguf_str(key) + struct.pack("<I", val_type)
    if val_type == 4:  # uint32
        return out + struct.pack("<I", int(value))
    if val_type == 6:  # float32
        return out + struct.pack("<f", float(value))
    if val_type == 7:  # bool
        return out + struct.pack("<?", bool(value))
    if val_type == 8:  # string
        return out + _pack_gguf_str(str(value))
    if val_type == 9:  # array of strings
        items = list(value)
        body = bytearray(struct.pack("<IQ", 8, len(items)))
        for item in items:
            body.extend(_pack_gguf_str(str(item)))
        return out + bytes(body)
    raise ValueError(f"Unsupported test KV type: {val_type}")


def _encode_q8_0(arr: np.ndarray) -> bytes:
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
    return bytes(blocks)


def _encode_q4_0(arr: np.ndarray) -> bytes:
    flat = arr.astype(np.float32).reshape(-1, 32)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / 7.0, 0.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    q = np.where(
        scales_f32 > 0, np.clip(np.round(flat / scales_f32) + 8, 0, 15), 8
    ).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << 4)
    blocks = bytearray()
    for i in range(flat.shape[0]):
        blocks.extend(scales[i].tobytes())
        blocks.extend(packed[i].tobytes())
    return bytes(blocks)


def _encode_q5_0(arr: np.ndarray) -> bytes:
    flat = arr.astype(np.float32).reshape(-1, 32)
    max_abs = np.max(np.abs(flat), axis=1, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / 15.0, 0.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    q = np.where(
        scales_f32 > 0, np.clip(np.round(flat / scales_f32) + 16, 0, 31), 16
    ).astype(np.uint32)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    blocks = bytearray()
    for i in range(flat.shape[0]):
        qh = 0
        for bit in range(32):
            if int(q[i, bit]) & 0x10:
                qh |= 1 << bit
        blocks.extend(scales[i].tobytes())
        blocks.extend(struct.pack("<I", qh))
        blocks.extend(packed[i].astype(np.uint8).tobytes())
    return bytes(blocks)


def _write_gguf_part(
    path: Path,
    *,
    kvs: list[tuple[str, int, Any]],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> None:
    """Write a valid GGUF v3 binary file or split part."""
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


def _build_minimal_header_gguf(
    path: Path,
    *,
    block_count: int = 48,
    pad_to_bytes: int = 0,
) -> None:
    """Write a minimal GGUF v3 file with `<arch>.block_count` and optional size padding."""
    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "llama"),
        ("llama.block_count", 4, block_count),
    ]
    dummy_tensor = np.ones((1, 32), dtype=np.float32).tobytes()
    _write_gguf_part(
        path,
        kvs=kvs,
        tensors=[("blk.0.attn_norm.weight", (32,), GGML_TYPE_F32, dummy_tensor)],
    )
    if pad_to_bytes > path.stat().st_size:
        with path.open("r+b") as f:
            f.truncate(pad_to_bytes)


def _build_tiny_qwen2_single_and_split(
    base_dir: Path,
    *,
    seed: int = 23,
) -> tuple[Path, list[Path], Qwen2Config]:
    """Create identical single-file and 3-part split Qwen2 GGUF models."""
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        rope_parameters={"rope_theta": 1000000.0, "rope_type": "default"},
    )
    ref_model = AutoModelForCausalLM.from_config(cfg).eval()
    with torch.no_grad():
        for name, param in ref_model.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                param.mul_(0.25)

    vocab_tokens = [f"<tok_{i}>" for i in range(cfg.vocab_size)]
    vocab_tokens[0] = "<unk>"
    vocab_tokens[1] = "<s>"
    vocab_tokens[2] = "<|im_end|>"

    kvs: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "qwen2"),
        ("general.alignment", 4, 32),
        ("qwen2.block_count", 4, cfg.num_hidden_layers),
        ("qwen2.embedding_length", 4, cfg.hidden_size),
        ("qwen2.feed_forward_length", 4, cfg.intermediate_size),
        ("qwen2.context_length", 4, cfg.max_position_embeddings),
        ("qwen2.attention.head_count", 4, cfg.num_attention_heads),
        ("qwen2.attention.head_count_kv", 4, cfg.num_key_value_heads),
        ("qwen2.attention.key_length", 4, cfg.head_dim),
        ("qwen2.attention.layer_norm_rms_epsilon", 6, float(cfg.rms_norm_eps)),
        ("qwen2.rope.freq_base", 6, 1000000.0),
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
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }

    all_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for hf_name, tensor in ref_model.state_dict().items():
        if hf_name in hf_to_gguf:
            g_name = hf_to_gguf[hf_name]
        else:
            parts = hf_name.split(".", 3)
            g_name = f"blk.{parts[2]}.{leaf_map[parts[3]]}"

        arr = tensor.detach().cpu().to(torch.float32).numpy()
        if tensor.ndim == 1:
            gtype, raw = GGML_TYPE_F32, arr.astype("<f4").tobytes()
        elif "embed_tokens" in hf_name:
            gtype, raw = GGML_TYPE_Q5_0, _encode_q5_0(arr)
        elif "lm_head" in hf_name or "v_proj" in hf_name:
            gtype, raw = GGML_TYPE_Q8_0, _encode_q8_0(arr)
        else:
            gtype, raw = GGML_TYPE_Q4_0, _encode_q4_0(arr)
        all_tensors.append((g_name, tuple(tensor.shape), gtype, raw))

    single_path = base_dir / "tiny-qwen2.gguf"
    _write_gguf_part(single_path, kvs=kvs, tensors=all_tensors)

    # Partition tensors across 3 split parts, including splitting blk.1 across part 1 and part 2.
    part1_tensors = [
        t
        for t in all_tensors
        if t[0] == "token_embd.weight"
        or t[0].startswith("blk.0.")
        or (t[0].startswith("blk.1.") and "attn_" in t[0])
    ]
    part2_tensors = [
        t
        for t in all_tensors
        if (t[0].startswith("blk.1.") and "attn_" not in t[0])
        or t[0].startswith("blk.2.")
    ]
    part3_tensors = [
        t
        for t in all_tensors
        if t[0].startswith("blk.3.")
        or t[0] in ("output_norm.weight", "output.weight")
    ]
    assert len(part1_tensors) + len(part2_tensors) + len(part3_tensors) == len(all_tensors)

    part_paths = [
        base_dir / f"tiny-qwen2-{idx:05d}-of-00003.gguf"
        for idx in range(1, 4)
    ]
    _write_gguf_part(part_paths[0], kvs=kvs, tensors=part1_tensors, alignment=32)
    _write_gguf_part(
        part_paths[1],
        kvs=[("split.no", 4, 1), ("split.count", 4, 3)],
        tensors=part2_tensors,
        alignment=32,
    )
    _write_gguf_part(
        part_paths[2],
        kvs=[("general.alignment", 4, 64)],
        tensors=part3_tensors,
        alignment=64,
    )
    return single_path, part_paths, cfg


# ---------------------------------------------------------------------------
# 1. Split GGUF Part Resolution & Cache Fingerprinting
# ---------------------------------------------------------------------------


def test_resolve_split_gguf_part_paths(tmp_path: Path) -> None:
    """`resolve_split_gguf_part_paths` expands multi-part GGUFs and leaves single files/dirs intact."""
    single_file = tmp_path / "Qwen2.5-7B-Q4_K_M.gguf"
    assert resolve_split_gguf_part_paths(single_file) == ([single_file], False)

    single_part = tmp_path / "Model-00001-of-00001.gguf"
    assert resolve_split_gguf_part_paths(single_part) == ([single_part], False)

    split_dir = tmp_path / "dir-00001-of-00003.gguf"
    split_dir.mkdir()
    assert resolve_split_gguf_part_paths(split_dir) == ([split_dir], False)

    part1 = tmp_path / "DeepSeek-00001-of-00003.gguf"
    part2 = tmp_path / "DeepSeek-00002-of-00003.gguf"
    part3 = tmp_path / "DeepSeek-00003-of-00003.gguf"
    assert resolve_split_gguf_part_paths(part1) == ([part1, part2, part3], True)
    assert resolve_split_gguf_part_paths(part2) == ([part1, part2, part3], True)


def test_compute_model_fingerprint_split_gguf_and_single_gguf(tmp_path: Path) -> None:
    """Split GGUFs hash all part names/sizes (or `missing`) + part-1 prefix while preserving single-file hashes."""
    single_path = tmp_path / "single.gguf"
    single_bytes = b"GGUF" + (b"\x55" * 1024)
    single_path.write_bytes(single_bytes)
    expected_single = hashlib.sha256(
        f"file:{len(single_bytes)}:".encode("utf-8") + single_bytes
    ).hexdigest()
    assert compute_model_fingerprint(single_path) == expected_single

    part1 = tmp_path / "SplitModel-00001-of-00003.gguf"
    part2 = tmp_path / "SplitModel-00002-of-00003.gguf"
    part3 = tmp_path / "SplitModel-00003-of-00003.gguf"

    p1_payload = (
        (b"GGUF" + (b"\x11" * (FINGERPRINT_HEAD_BYTES - 4)))
        + (b"\x22" * 4096)
    )
    p2_payload = b"GGUF" + (b"\x33" * 2048)
    p3_payload = b"GGUF" + (b"\x44" * 4096)

    part1.write_bytes(p1_payload)
    part2.write_bytes(p2_payload)
    part3.write_bytes(p3_payload)

    manifest = f"{part1.name}:{len(p1_payload)}|{part2.name}:{len(p2_payload)}|{part3.name}:{len(p3_payload)}"
    expected_split = hashlib.sha256(
        f"split_gguf:{manifest}:".encode("utf-8") + p1_payload[:FINGERPRINT_HEAD_BYTES]
    ).hexdigest()
    fp_all = compute_model_fingerprint(part1)
    assert fp_all == expected_split
    assert compute_model_fingerprint(part2) == expected_split

    # Tail mutation beyond FINGERPRINT_HEAD_BYTES in part 1 (same size) keeps digest unchanged
    part1.write_bytes(p1_payload[:-128] + (b"\xaa" * 128))
    assert compute_model_fingerprint(part1) == expected_split

    # Prefix mutation inside first 10 MB of part 1 changes digest
    mutated_p1 = bytearray(p1_payload)
    mutated_p1[4096] ^= 0xFF
    part1.write_bytes(bytes(mutated_p1))
    assert compute_model_fingerprint(part1) != expected_split
    part1.write_bytes(p1_payload)

    # Changing sibling part size changes digest
    part3.write_bytes(p3_payload + b"\x00")
    assert compute_model_fingerprint(part1) != expected_split

    # Missing sibling part records "missing" cleanly instead of raising
    part2.unlink()
    missing_manifest = f"{part1.name}:{len(p1_payload)}|{part2.name}:missing|{part3.name}:{len(p3_payload) + 1}"
    expected_missing = hashlib.sha256(
        f"split_gguf:{missing_manifest}:".encode("utf-8")
        + p1_payload[:FINGERPRINT_HEAD_BYTES]
    ).hexdigest()
    assert compute_model_fingerprint(part1) == expected_missing


# ---------------------------------------------------------------------------
# 2. Split GGUF Sizing in `calculate_max_layers`
# ---------------------------------------------------------------------------


def test_calculate_max_layers_split_gguf_complete_and_missing_parts(tmp_path: Path) -> None:
    """`calculate_max_layers` sums all N parts when complete and avoids shrinking to part 1 when incomplete."""
    gib = 1024**3
    part1 = tmp_path / "DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf"
    parts = [
        tmp_path / f"DeepSeek-V4-Flash-0731-UD-Q4_K_XL-{idx:05d}-of-00005.gguf"
        for idx in range(1, 6)
    ]

    # Create part 1 alone (~2 GiB sparse) while parts 2..5 are missing; catalog size is 146.0 GB.
    _build_minimal_header_gguf(part1, block_count=60, pad_to_bytes=2 * gib)
    incomplete_plan = calculate_max_layers(
        model_id="deepseek-v4-flash-0731",
        ram_gb=64,
        model_path=part1,
    )
    assert incomplete_plan.total_layers == 60
    assert incomplete_plan.model_size_gb == pytest.approx(146.0, abs=0.01)
    assert incomplete_plan.n_layers < 60

    # If present parts already exceed catalog/default estimate, use max(model_size_gb, present_bytes).
    _build_minimal_header_gguf(parts[1], block_count=60, pad_to_bytes=4 * gib)
    partial_unlisted = calculate_max_layers(
        model_id="custom/unlisted-split",
        ram_gb=64,
        model_path=part1,
    )
    assert partial_unlisted.total_layers == 60
    assert partial_unlisted.model_size_gb == pytest.approx(6.0, abs=0.01)

    # When all 5 parts exist on disk, sum all 5 part sizes (2 + 4 + 3 + 3 + 4 = 16 GiB).
    _build_minimal_header_gguf(parts[2], block_count=60, pad_to_bytes=3 * gib)
    _build_minimal_header_gguf(parts[3], block_count=60, pad_to_bytes=3 * gib)
    _build_minimal_header_gguf(parts[4], block_count=60, pad_to_bytes=4 * gib)

    complete_plan = calculate_max_layers(
        model_id="deepseek-v4-flash-0731",
        ram_gb=64,
        model_path=part1,
    )
    assert complete_plan.total_layers == 60
    assert complete_plan.model_size_gb == pytest.approx(16.0, abs=0.01)
    assert complete_plan.n_layers == 60


# ---------------------------------------------------------------------------
# 3. Multi-Part Header Indexing & Selective Shard Loading
# ---------------------------------------------------------------------------


def test_split_gguf_header_index_and_missing_part_error(tmp_path: Path) -> None:
    """`read_gguf_header_and_tensors` indexes all split parts and raises `FileNotFoundError` if any is absent."""
    single_path, part_paths, _ = _build_tiny_qwen2_single_and_split(tmp_path)

    single_index = read_gguf_header_and_tensors(single_path)
    split_index = read_gguf_header_and_tensors(part_paths[0])

    assert split_index.path == part_paths[0]
    assert split_index.part_paths == tuple(part_paths)
    assert split_index.tensor_count == single_index.tensor_count
    assert set(split_index.tensors.keys()) == set(single_index.tensors.keys())
    assert split_index.tensors["token_embd.weight"].file_path == part_paths[0]
    assert split_index.tensors["blk.1.ffn_gate.weight"].file_path == part_paths[1]
    assert split_index.tensors["output.weight"].file_path == part_paths[2]
    assert split_index.tensors["output.weight"].data_offset % 64 == 0
    assert can_load_gguf_pytorch_shard(part_paths[0]) is True

    # Reading starting from part 2 also resolves full index anchored at part 1
    from_part2 = read_gguf_header_and_tensors(part_paths[1])
    assert from_part2.path == part_paths[0]
    assert from_part2.tensor_count == single_index.tensor_count

    # Removing part 2 fails cleanly with FileNotFoundError
    part_paths[1].unlink()
    assert can_load_gguf_pytorch_shard(part_paths[0]) is False
    with pytest.raises(FileNotFoundError, match="00002-of-00003"):
        read_gguf_header_and_tensors(part_paths[0])
    with pytest.raises(FileNotFoundError, match="00002-of-00003"):
        load_gguf_pytorch_shard(part_paths[0], shard_layer_start=0, shard_layer_end=3, device="cpu")


def _run_shard_forward(
    shard: Any,
    *,
    input_ids: torch.Tensor | None = None,
    hidden_states: torch.Tensor | None = None,
    cache: GgufSimpleKVCache | None = None,
) -> torch.Tensor:
    with torch.inference_mode():
        if shard.embed_tokens is not None:
            assert input_ids is not None
            h = shard.embed_tokens(input_ids)
        else:
            assert hidden_states is not None
            h = hidden_states

        seq_len = int(h.shape[1])
        past_len = cache.get_seq_length(shard.shard_layer_start) if cache is not None else 0
        position_ids = torch.arange(past_len, past_len + seq_len, dtype=torch.long).unsqueeze(0)
        pos_emb = shard.rotary_emb(h, position_ids)

        q_pos = torch.arange(past_len, past_len + seq_len).unsqueeze(1)
        k_pos = torch.arange(past_len + seq_len).unsqueeze(0)
        causal = torch.zeros((1, 1, seq_len, past_len + seq_len), dtype=h.dtype)
        causal.masked_fill_((k_pos > q_pos).unsqueeze(0).unsqueeze(0), torch.finfo(h.dtype).min)

        for layer in shard.layers:
            (h,) = layer(
                h,
                attention_mask=causal,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=cache is not None,
                position_embeddings=pos_emb,
            )

        if shard.norm is not None and shard.lm_head is not None:
            h = shard.lm_head(shard.norm(h))
        return h


def test_load_gguf_pytorch_shard_multipart_equivalence(tmp_path: Path) -> None:
    """`load_gguf_pytorch_shard` loads embeddings, split layers, norm, and lm_head identically to single-file GGUF."""
    single_path, part_paths, _ = _build_tiny_qwen2_single_and_split(tmp_path)
    prompt_ids = torch.tensor([[1, 3, 4, 5]], dtype=torch.long)

    # Full shard (0..3) across all 3 split parts vs single-file GGUF
    single_full = load_gguf_pytorch_shard(
        single_path, shard_layer_start=0, shard_layer_end=3, device="cpu"
    )
    split_full = load_gguf_pytorch_shard(
        part_paths[0], shard_layer_start=0, shard_layer_end=3, device="cpu"
    )
    try:
        assert split_full.embed_tokens is not None
        assert split_full.norm is not None
        assert split_full.lm_head is not None
        assert len(split_full.layers) == 4

        single_logits = _run_shard_forward(single_full, input_ids=prompt_ids)
        split_logits = _run_shard_forward(split_full, input_ids=prompt_ids)
        torch.testing.assert_close(split_logits, single_logits, atol=1e-5, rtol=1e-5)
    finally:
        single_full.close()
        split_full.close()

    # Pipeline split: Head (0..1 across part 1 + part 2) -> Tail (2..3 across part 2 + part 3)
    split_head = load_gguf_pytorch_shard(
        part_paths[0], shard_layer_start=0, shard_layer_end=1, device="cpu"
    )
    split_tail = load_gguf_pytorch_shard(
        part_paths[0], shard_layer_start=2, shard_layer_end=3, device="cpu"
    )
    try:
        assert split_head.embed_tokens is not None
        assert split_head.norm is None
        assert split_head.lm_head is None
        assert len(split_head.layers) == 2

        assert split_tail.embed_tokens is None
        assert split_tail.norm is not None
        assert split_tail.lm_head is not None
        assert len(split_tail.layers) == 2

        head_cache = GgufSimpleKVCache()
        tail_cache = GgufSimpleKVCache()
        hidden = _run_shard_forward(split_head, input_ids=prompt_ids, cache=head_cache)
        pipe_logits = _run_shard_forward(split_tail, hidden_states=hidden, cache=tail_cache)
        torch.testing.assert_close(pipe_logits, single_logits, atol=1e-5, rtol=1e-5)
    finally:
        split_head.close()
        split_tail.close()


# ---------------------------------------------------------------------------
# 4. Split Local GGUF Containment, Normalization & Summed Byte Sizing
# ---------------------------------------------------------------------------


def _make_local_downloader(tmp_path: Path) -> ModelDownloader:
    return ModelDownloader(
        cache_dir=tmp_path / "cache_models",
        models_dir=tmp_path / "models",
        catalog_cache_path=tmp_path / "models_cache.json",
    )


def _write_gguf_stub(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, 0, 0))
    if size > len(header):
        header.extend(b"\x00" * (size - len(header)))
    path.write_bytes(bytes(header[: max(size, len(GGUF_MAGIC))]))
    return path


@pytest.mark.asyncio
async def test_split_local_gguf_rejects_outside_sibling_symlink_before_stat_or_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sibling split symlinks pointing outside approved roots fail before reading or statting target."""
    downloader = _make_local_downloader(tmp_path)
    outside_dir = tmp_path / "outside"
    outside_target = _write_gguf_stub(outside_dir / "secret-00002-of-00002.gguf", size=2048)

    part1 = _write_gguf_stub(
        downloader.models_dir / "SplitGuard-00001-of-00002.gguf",
        size=1024,
    )
    part2 = downloader.models_dir / "SplitGuard-00002-of-00002.gguf"
    part2.symlink_to(outside_target)

    resolved_outside = outside_target.resolve()
    touched_outside: list[str] = []
    orig_stat = Path.stat
    orig_is_file = Path.is_file
    orig_open = Path.open
    orig_has_magic = downloader_module.has_gguf_magic
    orig_read_single = gguf_shard_loader_module._read_single_gguf_part

    def _spy_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == resolved_outside:
            caller = inspect.stack()[1].filename
            if not caller.endswith("pathlib.py"):
                touched_outside.append(f"stat:{caller}")
        return orig_stat(self, *args, **kwargs)

    def _spy_is_file(self: Path) -> bool:
        if self == resolved_outside:
            touched_outside.append("is_file")
        return orig_is_file(self)

    def _spy_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == resolved_outside:
            touched_outside.append("open")
        return orig_open(self, *args, **kwargs)

    def _spy_magic(file_path: Path) -> bool:
        if file_path == resolved_outside:
            touched_outside.append("has_gguf_magic")
        return orig_has_magic(file_path)

    def _spy_read_single(gguf_path: Path) -> Any:
        if gguf_path == resolved_outside:
            touched_outside.append("_read_single_gguf_part")
        return orig_read_single(gguf_path)

    monkeypatch.setattr(Path, "stat", _spy_stat)
    monkeypatch.setattr(Path, "is_file", _spy_is_file)
    monkeypatch.setattr(Path, "open", _spy_open)
    monkeypatch.setattr(downloader_module, "has_gguf_magic", _spy_magic)
    monkeypatch.setattr(gguf_shard_loader_module, "_read_single_gguf_part", _spy_read_single)

    with pytest.raises(
        PermissionError,
        match="Rejected split local model part outside approved model directories",
    ):
        downloader.resolve_safe_local_model_path(str(part1))

    events: list[DownloadProgressEvent] = []
    with pytest.raises(
        PermissionError,
        match="Rejected split local model part outside approved model directories",
    ):
        await downloader.ensure_model_artifacts_downloaded(
            str(part1),
            source_type="local_file",
            on_event=events.append,
        )
    assert events == []

    approved_roots = downloader.get_approved_local_roots()
    with pytest.raises(
        PermissionError,
        match="Rejected split local model part outside approved model directories",
    ):
        compute_model_fingerprint(part1, approved_roots=approved_roots)

    with pytest.raises(
        PermissionError,
        match="Rejected split local model part outside approved model directories",
    ):
        read_gguf_header_and_tensors(part1, approved_roots=approved_roots)

    assert touched_outside == []


@pytest.mark.asyncio
async def test_split_local_gguf_missing_and_corrupt_sibling_parts(tmp_path: Path) -> None:
    """Missing or corrupt split sibling parts raise FileNotFoundError/ValueError without emitting cached events."""
    downloader = _make_local_downloader(tmp_path)
    part1 = _write_gguf_stub(
        downloader.models_dir / "BrokenSplit-00001-of-00002.gguf",
        size=1024,
    )
    part2 = downloader.models_dir / "BrokenSplit-00002-of-00002.gguf"

    # Missing part 2 -> FileNotFoundError and no cached event
    events_missing: list[DownloadProgressEvent] = []
    with pytest.raises(FileNotFoundError, match=r"Missing split GGUF part: .*00002-of-00002\.gguf"):
        downloader.resolve_safe_local_model_path(str(part1))
    with pytest.raises(FileNotFoundError, match=r"Missing split GGUF part: .*00002-of-00002\.gguf"):
        await downloader.ensure_model_artifacts_downloaded(
            str(part1),
            source_type="local_file",
            on_event=events_missing.append,
        )
    assert events_missing == []

    # Corrupt part 2 (missing 4-byte GGUF magic) -> ValueError and no cached event
    part2.write_bytes(b"HTML_ERROR_NOT_GGUF")
    events_corrupt: list[DownloadProgressEvent] = []
    with pytest.raises(ValueError, match="missing 4-byte GGUF magic header"):
        downloader.resolve_safe_local_model_path(str(part1))
    with pytest.raises(ValueError, match="missing 4-byte GGUF magic header"):
        await downloader.ensure_model_artifacts_downloaded(
            str(part1),
            source_type="local_file",
            on_event=events_corrupt.append,
        )
    assert events_corrupt == []


@pytest.mark.asyncio
async def test_split_local_gguf_normalizes_to_part1_and_sums_all_part_bytes(
    tmp_path: Path,
) -> None:
    """Selecting part 2+ normalizes to part 1 and reports summed byte size across all parts."""
    downloader = _make_local_downloader(tmp_path)
    part1 = _write_gguf_stub(
        downloader.models_dir / "GoodSplit-00001-of-00003.gguf",
        size=1024,
    )
    part2 = _write_gguf_stub(
        downloader.models_dir / "GoodSplit-00002-of-00003.gguf",
        size=2048,
    )
    part3 = _write_gguf_stub(
        downloader.models_dir / "GoodSplit-00003-of-00003.gguf",
        size=4096,
    )
    expected_total = part1.stat().st_size + part2.stat().st_size + part3.stat().st_size
    assert expected_total == 1024 + 2048 + 4096

    # Passing part 2 normalizes cleanly to part 1
    normalized = downloader.resolve_safe_local_model_path(str(part2))
    assert normalized == part1.resolve()

    spec, gguf_resolved = downloader.resolve_safe_gguf_path(str(part2))
    assert gguf_resolved == part1.resolve()
    assert spec.gguf_filename == part1.name

    events: list[DownloadProgressEvent] = []
    artifacts = await downloader.ensure_model_artifacts_downloaded(
        str(part2),
        source_type="local_file",
        on_event=events.append,
    )
    assert artifacts.model_path == part1.resolve()
    assert len(events) == 1
    assert events[0].status == "cached"
    assert events[0].progress_percent == 100.0
    assert events[0].downloaded_bytes == expected_total
    assert events[0].total_bytes == expected_total
    assert events[0].local_path == str(part1.resolve())

    # Approved-root enforcement in compute_model_fingerprint and read_gguf_header_and_tensors succeeds when inside roots
    approved_roots = downloader.get_approved_local_roots()
    assert compute_model_fingerprint(part2, approved_roots=approved_roots) == compute_model_fingerprint(part1)

    valid_split_dir = downloader.models_dir / "valid_split"
    valid_split_dir.mkdir(parents=True, exist_ok=True)
    _, valid_parts, _ = _build_tiny_qwen2_single_and_split(valid_split_dir)
    idx = read_gguf_header_and_tensors(valid_parts[1], approved_roots=approved_roots)
    assert idx.path == valid_parts[0].resolve()
    assert idx.part_paths == tuple(p.resolve() for p in valid_parts)


def test_split_local_gguf_http_error_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/models/download-stream` and `/start-node` map PermissionError->403, FileNotFoundError->404, ValueError->422."""
    orig_downloader = runtime.model_downloader
    orig_state = runtime.state
    orig_node_id = runtime.node_id
    orig_peers = list(runtime.peers)
    orig_session_token = runtime.session_token

    monkeypatch.delenv("SHARDAI_LOCAL_IPC_TOKEN", raising=False)
    monkeypatch.delenv("SHARDAI_LOCAL_TOKEN", raising=False)

    downloader = _make_local_downloader(tmp_path)
    outside_target = _write_gguf_stub(tmp_path / "outside" / "leak-00002-of-00002.gguf", size=512)
    runtime.model_downloader = downloader
    runtime.state = NodeState.STOPPED
    runtime.node_id = None
    runtime.peers = []
    runtime.session_token = None

    client = TestClient(app)
    try:
        # 1. Outside symlink -> 403
        sym_p1 = _write_gguf_stub(downloader.models_dir / "Sym-00001-of-00002.gguf", size=512)
        (downloader.models_dir / "Sym-00002-of-00002.gguf").symlink_to(outside_target)
        assert (
            client.get(
                "/models/download-stream",
                params={"model_id": str(sym_p1), "source_type": "local_file"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/start-node",
                json={
                    "node_id": "split-403-node",
                    "model_id": str(sym_p1),
                    "source_type": "local_file",
                    "network_mode": "lan",
                    "ram_gb": 4,
                },
            ).status_code
            == 403
        )

        # 2. Missing sibling part -> 404
        miss_p1 = _write_gguf_stub(downloader.models_dir / "Miss-00001-of-00002.gguf", size=512)
        assert (
            client.get(
                "/models/download-stream",
                params={"model_id": str(miss_p1), "source_type": "local_file"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/start-node",
                json={
                    "node_id": "split-404-node",
                    "model_id": str(miss_p1),
                    "source_type": "local_file",
                    "network_mode": "lan",
                    "ram_gb": 4,
                },
            ).status_code
            == 404
        )

        # 3. Corrupt sibling part -> 422
        corr_p1 = _write_gguf_stub(downloader.models_dir / "Corr-00001-of-00002.gguf", size=512)
        (downloader.models_dir / "Corr-00002-of-00002.gguf").write_bytes(b"BAD_MAGIC")
        assert (
            client.get(
                "/models/download-stream",
                params={"model_id": str(corr_p1), "source_type": "local_file"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/start-node",
                json={
                    "node_id": "split-422-node",
                    "model_id": str(corr_p1),
                    "source_type": "local_file",
                    "network_mode": "lan",
                    "ram_gb": 4,
                },
            ).status_code
            == 422
        )
    finally:
        runtime.model_downloader = orig_downloader
        runtime.state = orig_state
        runtime.node_id = orig_node_id
        runtime.peers = orig_peers
        runtime.session_token = orig_session_token
