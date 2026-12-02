"""Regression tests for Issue #118: repo-namespaced mmproj caching & mtmd output bounds."""

from __future__ import annotations

import ctypes
from pathlib import Path
import struct
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

import models.downloader as downloader_module
from models.downloader import GGUF_MAGIC, ModelDownloader
from models.gguf_shard_loader import GGML_TYPE_F32
from models.vision_projector import MtmdShardedVisionProjector


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_kv(key: str, val_type: int, value: Any) -> bytes:
    out = _pack_gguf_str(key) + struct.pack("<I", val_type)
    if val_type == 4:
        return out + struct.pack("<I", int(value))
    if val_type == 8:
        return out + _pack_gguf_str(str(value))
    raise ValueError(f"Unsupported test KV type: {val_type}")


def _write_valid_gguf(
    target_path: Path,
    *,
    kvs: list[tuple[str, int, Any]],
    tensors: list[tuple[str, tuple[int, ...], bytes]],
    min_total_size: int = 0,
) -> Path:
    """Write a complete GGUF v3 binary with valid tensor offsets and metadata."""
    alignment = 32
    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for key, val_type, val in kvs:
        header.extend(_pack_gguf_kv(key, val_type, val))

    data_blob = bytearray()
    for name, dims_gguf, payload in tensors:
        rel_offset = len(data_blob)
        header.extend(_pack_gguf_str(name))
        header.extend(struct.pack("<I", len(dims_gguf)))
        for dim in dims_gguf:
            header.extend(struct.pack("<Q", int(dim)))
        header.extend(struct.pack("<IQ", GGML_TYPE_F32, rel_offset))
        data_blob.extend(payload)
        pad = (alignment - (len(data_blob) % alignment)) % alignment
        if pad:
            data_blob.extend(b"\x00" * pad)

    hdr_pad = (alignment - (len(header) % alignment)) % alignment
    if hdr_pad:
        header.extend(b"\x00" * hdr_pad)

    content = bytearray(header) + data_blob
    if min_total_size > len(content):
        content.extend(b"\x00" * (min_total_size - len(content)))

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(bytes(content))
    return target_path


def _write_minimal_stub_gguf(target_path: Path, payload: bytes, total_size: int = 1_100_000) -> Path:
    """Write a minimal GGUF stub with magic header + identifiable payload."""
    data = bytearray(b"GGUF\x03\x00\x00\x00" + payload)
    if total_size > len(data):
        data.extend(b"\x00" * (total_size - len(data)))
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(bytes(data))
    return target_path


def _make_downloader(tmp_path: Path) -> ModelDownloader:
    return ModelDownloader(
        cache_dir=tmp_path / "cache",
        models_dir=tmp_path / "models",
        catalog_cache_path=tmp_path / "models_cache.json",
    )


def test_resolve_mmproj_in_models_dir_namespaces_and_validates(tmp_path: Path) -> None:
    """`resolve_mmproj_in_models_dir()` isolates identical filenames per repo and blocks traversal."""
    dl = _make_downloader(tmp_path)

    p1 = dl.resolve_mmproj_in_models_dir(
        "unsloth/DeepSeek-V4.1-Flash-1017-GGUF", "mmproj-F16.gguf"
    )
    p2 = dl.resolve_mmproj_in_models_dir("unsloth/Qwen3.8-27B-GGUF", "mmproj-F16.gguf")
    p_nested = dl.resolve_mmproj_in_models_dir(
        "unsloth/Qwen3.8-27B-GGUF", "vision/mmproj-F16.gguf"
    )

    assert p1 != p2
    assert p1.is_relative_to(dl.models_dir)
    assert p2.is_relative_to(dl.models_dir)
    assert p_nested.is_relative_to(dl.models_dir)
    assert p1.parent != dl.models_dir
    assert p2.parent != dl.models_dir
    assert p1.name == "mmproj-F16.gguf"
    assert p2.name == "mmproj-F16.gguf"
    assert p_nested == p2.parent / "vision" / "mmproj-F16.gguf"

    # Catalog ID resolves to same repo-namespaced path as its repo_id
    assert (
        dl.resolve_mmproj_in_models_dir("deepseek-v4.1-flash", "mmproj-F16.gguf") == p1
    )

    with pytest.raises(PermissionError):
        dl.resolve_mmproj_in_models_dir("unsloth/Qwen3.8-27B-GGUF", "../evil.gguf")
    with pytest.raises(PermissionError):
        dl.resolve_mmproj_in_models_dir("unsloth/Qwen3.8-27B-GGUF", "/tmp/evil.gguf")
    with pytest.raises(ValueError):
        dl.resolve_mmproj_in_models_dir("unsloth/Qwen3.8-27B-GGUF", "mmproj-F16.bin")


@pytest.mark.asyncio
async def test_two_catalog_vision_models_sharing_mmproj_f16_never_collide(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Two catalog vision repos sharing `mmproj-F16.gguf` download & cache independently."""
    # 1. Online mode via hf_hub_download
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    dl = _make_downloader(tmp_path / "online")
    download_records: list[tuple[str, str, str]] = []

    def _fake_hf_hub_download(
        *,
        repo_id: str,
        filename: str,
        local_dir: str,
        **_kwargs: Any,
    ) -> str:
        download_records.append((repo_id, filename, local_dir))
        out = Path(local_dir) / filename
        tag = f"{repo_id}:{filename}".encode("utf-8")
        _write_minimal_stub_gguf(out, payload=tag)
        return str(out)

    monkeypatch.setattr(downloader_module, "hf_hub_download", _fake_hf_hub_download)

    ds_artifacts = await dl.ensure_model_artifacts_downloaded(
        model_id="deepseek-v4.1-flash",
        source_type="catalog",
        filename="DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL.gguf",
        mmproj_filename="mmproj-F16.gguf",
    )
    qwen_artifacts = await dl.ensure_model_artifacts_downloaded(
        model_id="qwen-3.8-27b",
        source_type="catalog",
        filename="Qwen3.8-27B-UD-Q4_K_XL.gguf",
        mmproj_filename="mmproj-F16.gguf",
    )

    assert ds_artifacts.mmproj_path is not None
    assert qwen_artifacts.mmproj_path is not None
    assert ds_artifacts.mmproj_path != qwen_artifacts.mmproj_path
    assert ds_artifacts.mmproj_path.is_file()
    assert qwen_artifacts.mmproj_path.is_file()
    assert b"DeepSeek-V4.1-Flash-1017-GGUF:mmproj-F16.gguf" in ds_artifacts.mmproj_path.read_bytes()
    assert b"Qwen3.8-27B-GGUF:mmproj-F16.gguf" in qwen_artifacts.mmproj_path.read_bytes()

    # Both repos must have triggered their own mmproj download (never reused each other's file)
    mmproj_calls = [(r, f) for (r, f, _ld) in download_records if f == "mmproj-F16.gguf"]
    assert ("unsloth/DeepSeek-V4.1-Flash-1017-GGUF", "mmproj-F16.gguf") in mmproj_calls
    assert ("unsloth/Qwen3.8-27B-GGUF", "mmproj-F16.gguf") in mmproj_calls

    # Re-running hits each repo's own cached projector without re-downloading
    download_records.clear()
    qwen_cached = await dl.ensure_model_artifacts_downloaded(
        model_id="qwen-3.8-27b",
        source_type="catalog",
        filename="Qwen3.8-27B-UD-Q4_K_XL.gguf",
        mmproj_filename="mmproj-F16.gguf",
    )
    assert download_records == []
    assert qwen_cached.mmproj_path == qwen_artifacts.mmproj_path

    # 2. Nested mmproj filename (`vision/mmproj-F16.gguf`) places file at exact target_path
    nested_artifacts = await dl.ensure_model_artifacts_downloaded(
        model_id="custom/nested-vl-gguf",
        source_type="huggingface",
        filename="nested-vl-q4_k_m.gguf",
        mmproj_filename="vision/mmproj-F16.gguf",
    )
    expected_nested = dl.resolve_mmproj_in_models_dir(
        "custom/nested-vl-gguf", "vision/mmproj-F16.gguf"
    )
    assert nested_artifacts.mmproj_path == expected_nested
    assert expected_nested.is_file()

    # 3. Offline mode also namespaces per repo
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    offline_dl = _make_downloader(tmp_path / "offline")
    off_ds = await offline_dl.ensure_model_artifacts_downloaded(
        model_id="deepseek-v4.1-flash",
        source_type="catalog",
        filename="DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL.gguf",
        mmproj_filename="mmproj-F16.gguf",
    )
    off_qwen = await offline_dl.ensure_model_artifacts_downloaded(
        model_id="qwen-3.8-27b",
        source_type="catalog",
        filename="Qwen3.8-27B-UD-Q4_K_XL.gguf",
        mmproj_filename="mmproj-F16.gguf",
    )
    assert off_ds.mmproj_path is not None and off_qwen.mmproj_path is not None
    assert off_ds.mmproj_path != off_qwen.mmproj_path


@pytest.mark.asyncio
async def test_local_file_ignores_shared_root_mmproj_and_filters_mismatched_subdirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`local_file` skips sibling auto-glob in `models_dir` root and checks dims in subdirs."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    dl = _make_downloader(tmp_path)

    # 1. Shared ~/.shardai/models/ root: sibling mmproj-F16.gguf must NOT be auto-attached
    root_llm = _write_minimal_stub_gguf(dl.models_dir / "my-text-llm.gguf", b"llm-root")
    _write_minimal_stub_gguf(dl.models_dir / "mmproj-F16.gguf", b"unrelated-mmproj")

    root_artifacts = await dl.ensure_model_artifacts_downloaded(
        model_id=str(root_llm),
        source_type="local_file",
    )
    assert root_artifacts.model_path == root_llm.resolve()
    assert root_artifacts.mmproj_path is None

    # Explicit mmproj_filename in shared root still attaches when explicitly requested
    explicit_root = await dl.ensure_model_artifacts_downloaded(
        model_id=str(root_llm),
        source_type="local_file",
        mmproj_filename="mmproj-F16.gguf",
    )
    assert explicit_root.mmproj_path == (dl.models_dir / "mmproj-F16.gguf").resolve()

    # 2. Dedicated subdir: skip mismatched clip.vision.projection_dim, pick compatible match
    dummy_tensor = np.ones((4, 4), dtype=np.float32).astype("<f4").tobytes()
    subdir = dl.models_dir / "qwen-vl-local"
    sub_llm = _write_valid_gguf(
        subdir / "qwen-vl-Q4_K_M.gguf",
        kvs=[
            ("general.architecture", 8, "qwen2vl"),
            ("qwen2vl.embedding_length", 4, 2560),
        ],
        tensors=[("token_embd.weight", (4, 4), dummy_tensor)],
    )
    _write_valid_gguf(
        subdir / "mmproj-wrong-f16.gguf",
        kvs=[
            ("general.architecture", 8, "clip"),
            ("clip.vision.projection_dim", 4, 4096),
        ],
        tensors=[("v.blk.0.weight", (4, 4), dummy_tensor)],
    )
    matching_mmproj = _write_valid_gguf(
        subdir / "mmproj-match-q8_0.gguf",
        kvs=[
            ("general.architecture", 8, "clip"),
            ("clip.vision.projection_dim", 4, 2560),
        ],
        tensors=[("v.blk.0.weight", (4, 4), dummy_tensor)],
    )

    sub_artifacts = await dl.ensure_model_artifacts_downloaded(
        model_id=str(sub_llm),
        source_type="local_file",
    )
    assert sub_artifacts.mmproj_path == matching_mmproj.resolve()

    # 3. Dedicated subdir where only mismatched mmproj exists -> mmproj_path=None
    only_mismatch_dir = dl.models_dir / "mismatch-only"
    mismatch_llm = _write_valid_gguf(
        only_mismatch_dir / "model-Q4_K_M.gguf",
        kvs=[
            ("general.architecture", 8, "llama"),
            ("llama.embedding_length", 4, 2048),
        ],
        tensors=[("token_embd.weight", (4, 4), dummy_tensor)],
    )
    _write_valid_gguf(
        only_mismatch_dir / "mmproj-F16.gguf",
        kvs=[
            ("general.architecture", 8, "clip"),
            ("clip.vision.projection_dim", 4, 4096),
        ],
        tensors=[("v.blk.0.weight", (4, 4), dummy_tensor)],
    )
    mismatch_artifacts = await dl.ensure_model_artifacts_downloaded(
        model_id=str(mismatch_llm),
        source_type="local_file",
    )
    assert mismatch_artifacts.mmproj_path is None


def _install_fake_llama_cpp_for_projector(
    monkeypatch: pytest.MonkeyPatch,
    *,
    vocab_n_embd: int | None,
    encoded_dim: int = 8,
    n_img_tokens: int = 2,
    closed_log: list[str] | None = None,
    freed_log: list[str] | None = None,
) -> tuple[list[tuple[Any, ...]], Any]:
    """Install a mock `llama_cpp` + `mtmd_cpp` module and spy on `np.ctypeslib.as_array`."""
    as_array_calls: list[tuple[Any, ...]] = []
    orig_as_array = np.ctypeslib.as_array

    def _spy_as_array(obj: Any, shape: Any = None) -> np.ndarray:
        as_array_calls.append((obj, shape))
        return orig_as_array(obj, shape=shape)

    monkeypatch.setattr(np.ctypeslib, "as_array", _spy_as_array)

    embd_storage = (ctypes.c_float * (n_img_tokens * encoded_dim))(
        *([0.25] * (n_img_tokens * encoded_dim))
    )
    tok_storage = (ctypes.c_int32 * 2)(11, 22)

    class _FakeLlama:
        def __init__(self, **_kwargs: Any) -> None:
            self.model = ctypes.c_void_p(0x1234)
            self.n_threads = 2
            self.metadata: dict[str, Any] = {}

        def n_embd(self) -> int | None:
            return vocab_n_embd

        def close(self) -> None:
            if closed_log is not None:
                closed_log.append("closed")

    class _FakeInputText(ctypes.Structure):
        _fields_ = [
            ("text", ctypes.c_char_p),
            ("text_len", ctypes.c_size_t),
            ("add_special", ctypes.c_bool),
            ("parse_special", ctypes.c_bool),
        ]

    fake_mtmd = types.ModuleType("llama_cpp.mtmd_cpp")
    fake_mtmd.MTMD_INPUT_CHUNK_TYPE_TEXT = 0  # type: ignore[attr-defined]
    fake_mtmd.MTMD_INPUT_CHUNK_TYPE_IMAGE = 1  # type: ignore[attr-defined]
    fake_mtmd.mtmd_bitmap_p_ctypes = ctypes.c_void_p  # type: ignore[attr-defined]
    fake_mtmd.mtmd_input_text = _FakeInputText  # type: ignore[attr-defined]

    def _ctx_params_default() -> types.SimpleNamespace:
        return types.SimpleNamespace(use_gpu=False, print_timings=False, n_threads=1)

    fake_mtmd.mtmd_context_params_default = _ctx_params_default  # type: ignore[attr-defined]
    fake_mtmd.mtmd_init_from_file = lambda _p, _m, _c: ctypes.c_void_p(0x5678)  # type: ignore[attr-defined]
    fake_mtmd.mtmd_support_vision = lambda _ctx: True  # type: ignore[attr-defined]
    fake_mtmd.mtmd_free = lambda _ctx: freed_log.append("freed") if freed_log is not None else None  # type: ignore[attr-defined]
    fake_mtmd.mtmd_default_marker = lambda: b"<__media__>"  # type: ignore[attr-defined]
    fake_mtmd.mtmd_helper_bitmap_init_from_buf = lambda _c, _b, _l, _t: ctypes.c_void_p(0xAAAA)  # type: ignore[attr-defined]
    fake_mtmd.mtmd_bitmap_free = lambda _b: None  # type: ignore[attr-defined]
    fake_mtmd.mtmd_input_chunks_init = lambda: ctypes.c_void_p(0xBBBB)  # type: ignore[attr-defined]
    fake_mtmd.mtmd_input_chunks_free = lambda _c: None  # type: ignore[attr-defined]
    fake_mtmd.mtmd_tokenize = lambda _c, _ch, _it, _ba, _n: 0  # type: ignore[attr-defined]
    fake_mtmd.mtmd_input_chunks_size = lambda _ch: 2  # type: ignore[attr-defined]
    fake_mtmd.mtmd_input_chunks_get = lambda _ch, idx: idx + 1  # type: ignore[attr-defined]
    fake_mtmd.mtmd_input_chunk_get_type = lambda chunk: 0 if chunk == 1 else 1  # type: ignore[attr-defined]

    def _get_tokens_text(_chunk: int, n_out_ptr: Any) -> Any:
        ctypes.cast(n_out_ptr, ctypes.POINTER(ctypes.c_size_t))[0] = 2
        return tok_storage

    fake_mtmd.mtmd_input_chunk_get_tokens_text = _get_tokens_text  # type: ignore[attr-defined]
    fake_mtmd.mtmd_input_chunk_get_n_tokens = lambda _chunk: n_img_tokens  # type: ignore[attr-defined]
    fake_mtmd.mtmd_encode_chunk = lambda _ctx, _chunk: 0  # type: ignore[attr-defined]
    fake_mtmd.mtmd_get_output_embd = lambda _ctx: ctypes.cast(embd_storage, ctypes.c_void_p)  # type: ignore[attr-defined]

    fake_llama_cpp = types.ModuleType("llama_cpp")
    fake_llama_cpp.Llama = _FakeLlama  # type: ignore[attr-defined]
    fake_llama_cpp.mtmd_cpp = fake_mtmd  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "llama_cpp", fake_llama_cpp)
    monkeypatch.setitem(sys.modules, "llama_cpp.mtmd_cpp", fake_mtmd)
    return as_array_calls, embd_storage


def test_mtmd_projector_rejects_mismatched_dims_and_non_positive_hidden_dim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`MtmdShardedVisionProjector` validates dims in `__init__` and before `as_array`."""
    dummy_tensor = np.ones((4, 8), dtype=np.float32).astype("<f4").tobytes()
    model_path = _write_minimal_stub_gguf(tmp_path / "model.gguf", b"llm", total_size=128)
    mmproj_2560 = _write_valid_gguf(
        tmp_path / "mmproj-2560.gguf",
        kvs=[
            ("general.architecture", 8, "clip"),
            ("clip.vision.projection_dim", 4, 2560),
        ],
        tensors=[("v.blk.0.weight", (4, 8), dummy_tensor)],
    )

    closed_log: list[str] = []
    _install_fake_llama_cpp_for_projector(
        monkeypatch, vocab_n_embd=2560, closed_log=closed_log
    )

    # 1. hidden_dim <= 0 rejected immediately
    with pytest.raises(ValueError, match="hidden_dim > 0"):
        MtmdShardedVisionProjector(
            model_path=model_path, mmproj_path=mmproj_2560, hidden_dim=0
        )

    # 2. clip.vision.projection_dim (2560) != hidden_dim (4096) rejected in __init__ & vocab_llama closed
    closed_log.clear()
    _install_fake_llama_cpp_for_projector(
        monkeypatch, vocab_n_embd=4096, closed_log=closed_log
    )
    with pytest.raises(ValueError, match="clip.vision.projection_dim"):
        MtmdShardedVisionProjector(
            model_path=model_path, mmproj_path=mmproj_2560, hidden_dim=4096
        )
    assert closed_log == ["closed"]

    # 3. vocab_llama.n_embd() (1024) != hidden_dim (2560) rejected in __init__ & vocab_llama closed
    closed_log.clear()
    _install_fake_llama_cpp_for_projector(
        monkeypatch, vocab_n_embd=1024, closed_log=closed_log
    )
    with pytest.raises(ValueError, match="n_embd"):
        MtmdShardedVisionProjector(
            model_path=model_path, mmproj_path=mmproj_2560, hidden_dim=2560
        )
    assert closed_log == ["closed"]

    # 4. Projection tensor shape mismatch rejected even without clip.vision.projection_dim
    mmproj_tensor_mismatch = _write_valid_gguf(
        tmp_path / "mmproj-tensor-only.gguf",
        kvs=[("general.architecture", 8, "clip")],
        tensors=[("mm.model.projection.weight", (4, 8), dummy_tensor)],
    )
    closed_log.clear()
    _install_fake_llama_cpp_for_projector(
        monkeypatch, vocab_n_embd=2560, closed_log=closed_log
    )
    with pytest.raises(ValueError, match="mm.model.projection.weight"):
        MtmdShardedVisionProjector(
            model_path=model_path, mmproj_path=mmproj_tensor_mismatch, hidden_dim=2560
        )
    assert closed_log == ["closed"]

    # 5. Re-check fires BEFORE np.ctypeslib.as_array in project_messages_to_embeddings
    mmproj_8 = _write_valid_gguf(
        tmp_path / "mmproj-8.gguf",
        kvs=[
            ("general.architecture", 8, "clip"),
            ("clip.vision.projection_dim", 4, 8),
        ],
        tensors=[("v.blk.0.weight", (4, 8), dummy_tensor)],
    )
    as_array_calls, _ = _install_fake_llama_cpp_for_projector(
        monkeypatch, vocab_n_embd=8, encoded_dim=8, n_img_tokens=2
    )
    proj = MtmdShardedVisionProjector(
        model_path=model_path, mmproj_path=mmproj_8, hidden_dim=8
    )
    try:
        # Simulate mismatched dim discovered/mutated before as_array
        proj.hidden_dim = 16
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ]
        with pytest.raises(ValueError, match="does not match expected hidden_dim=16"):
            proj.project_messages_to_embeddings(
                messages,
                lambda ids: torch.zeros((len(ids), 16), dtype=torch.float32),
            )
        assert as_array_calls == []

        # Restore matching hidden_dim -> as_array is called with exact shape (2, 8)
        proj.hidden_dim = 8
        out = proj.project_messages_to_embeddings(
            messages,
            lambda ids: torch.ones((len(ids), 8), dtype=torch.float32),
        )
        assert out.shape == (4, 8)
        assert len(as_array_calls) == 1
        assert as_array_calls[0][1] == (2, 8)
    finally:
        proj.close()
