"""Security and regression tests for TENSOR_BUNDLE framing, CRC32, and manifest validation (Issue #123)."""

from __future__ import annotations

import json
import socket
from typing import Any
import uuid
import zlib

import lz4.frame as lz4_frame  # type: ignore[import-not-found]
import numpy as np
import pytest

import p2p.serializer as serializer_module
from p2p.serializer import (
    ACTIVATION_ROUTING_EXT_FLAG,
    MAGIC_HEADER,
    MAX_UNCOMPRESSED_TENSOR_BYTES,
    ROUTING_EXT_HEADER_STRUCT,
    TENSOR_BUNDLE_HEADER_STRUCT,
    CompressionCodec,
    PacketType,
    deserialize_tensor_bundle,
    serialize_tensor_bundle,
)


def _pack_custom_tensor_bundle(
    *,
    manifest_obj: dict[str, Any],
    raw_blob: bytes,
    codec: CompressionCodec = CompressionCodec.LZ4,
    origin_ip: str = "127.0.0.1",
    origin_port: int = 50000,
    ext_ip_bytes: bytes | None = None,
    ext_peer_bytes: bytes | None = None,
) -> bytes:
    """Build a CRC32-valid custom TENSOR_BUNDLE frame for adversarial manifest/ext testing."""
    manifest_bytes = json.dumps(
        manifest_obj, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    if codec == CompressionCodec.LZ4:
        wire_blob = lz4_frame.compress(raw_blob)
    elif codec == CompressionCodec.ZLIB:
        wire_blob = zlib.compress(raw_blob, level=zlib.Z_BEST_SPEED)
    else:
        wire_blob = raw_blob

    has_ext = ext_ip_bytes is not None or ext_peer_bytes is not None
    if has_ext:
        ip_b = ext_ip_bytes or b""
        peer_b = ext_peer_bytes or b""
        ext_prefix = ROUTING_EXT_HEADER_STRUCT.pack(len(ip_b), len(peer_b)) + ip_b + peer_b
        ext_flag = ACTIVATION_ROUTING_EXT_FLAG
    else:
        ext_prefix = b""
        ext_flag = 0

    framed_payload = ext_prefix + manifest_bytes + wire_blob
    crc = zlib.crc32(framed_payload) & 0xFFFFFFFF
    header = TENSOR_BUNDLE_HEADER_STRUCT.pack(
        MAGIC_HEADER,
        int(PacketType.TENSOR_BUNDLE),
        int(codec) | ext_flag,
        uuid.UUID(str(uuid.uuid4())).bytes,
        socket.inet_aton(origin_ip),
        origin_port,
        0,
        32,
        0,
        1,
        len(manifest_bytes),
        len(raw_blob),
        crc,
    )
    return header + framed_payload


def test_overlapping_32x_bfloat16_manifest_amplification_rejected_before_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """32x overlapping BF16 manifest entries (2 GiB amplification) fail before decompression or BF16 expand."""
    decompress_called = False
    bf16_expand_called = False

    def _spy_decompress(*_args: Any, **_kwargs: Any) -> bytes:
        nonlocal decompress_called
        decompress_called = True
        return b""

    def _spy_bf16_expand(*_args: Any, **_kwargs: Any) -> bytes:
        nonlocal bf16_expand_called
        bf16_expand_called = True
        return b""

    monkeypatch.setattr(serializer_module, "_decompress_buffer", _spy_decompress)
    monkeypatch.setattr(
        serializer_module, "bfloat16_bytes_to_float32_bytes", _spy_bf16_expand
    )

    # Single 32 MiB BF16 slice (16,777,216 elements -> 64 MiB FP32 each), referenced 32x = 2 GiB
    half_cap_bytes = MAX_UNCOMPRESSED_TENSOR_BYTES // 2
    elems = half_cap_bytes // 2
    assert elems * 4 == MAX_UNCOMPRESSED_TENSOR_BYTES

    raw_blob = b"\x00" * half_cap_bytes
    entries = [
        {
            "name": f"t_{idx}",
            "shape": [elems],
            "dtype": "float32",
            "wire_dtype": "bfloat16",
            "offset": 0,
            "nbytes": half_cap_bytes,
        }
        for idx in range(32)
    ]
    frame = _pack_custom_tensor_bundle(
        manifest_obj={"stage": "denoise_step", "meta": {}, "tensors": entries},
        raw_blob=raw_blob,
        codec=CompressionCodec.LZ4,
    )

    with pytest.raises(ValueError, match="Overlapping tensor byte intervals"):
        deserialize_tensor_bundle(frame)
    assert decompress_called is False
    assert bf16_expand_called is False


def test_partial_overlap_rejected_while_adjacent_and_zero_byte_intervals_allowed() -> None:
    """Any partial overlap in non-empty intervals is rejected; adjacent and empty intervals pass."""
    # Partial overlap: [0, 8) and [4, 12) in a 16-byte float32 blob
    raw_blob = np.arange(4, dtype="<f4").tobytes()
    overlapping = _pack_custom_tensor_bundle(
        manifest_obj={
            "stage": "denoise_step",
            "meta": {},
            "tensors": [
                {
                    "name": "a",
                    "shape": [2],
                    "dtype": "float32",
                    "wire_dtype": "float32",
                    "offset": 0,
                    "nbytes": 8,
                },
                {
                    "name": "b",
                    "shape": [2],
                    "dtype": "float32",
                    "wire_dtype": "float32",
                    "offset": 4,
                    "nbytes": 8,
                },
            ],
        },
        raw_blob=raw_blob,
        codec=CompressionCodec.NONE,
    )
    with pytest.raises(ValueError, match="Overlapping tensor byte intervals"):
        deserialize_tensor_bundle(overlapping)

    # Adjacent non-overlapping (even out-of-order) + two 0-byte tensors at offset 0 must succeed
    adjacent = _pack_custom_tensor_bundle(
        manifest_obj={
            "stage": "denoise_step",
            "meta": {},
            "tensors": [
                {
                    "name": "empty_1",
                    "shape": [0, 2],
                    "dtype": "float32",
                    "wire_dtype": "float32",
                    "offset": 0,
                    "nbytes": 0,
                },
                {
                    "name": "empty_2",
                    "shape": [0, 2],
                    "dtype": "float32",
                    "wire_dtype": "float32",
                    "offset": 0,
                    "nbytes": 0,
                },
                {
                    "name": "second",
                    "shape": [2],
                    "dtype": "float32",
                    "wire_dtype": "float32",
                    "offset": 8,
                    "nbytes": 8,
                },
                {
                    "name": "first",
                    "shape": [2],
                    "dtype": "float32",
                    "wire_dtype": "float32",
                    "offset": 0,
                    "nbytes": 8,
                },
            ],
        },
        raw_blob=raw_blob,
        codec=CompressionCodec.NONE,
    )
    decoded = deserialize_tensor_bundle(adjacent)
    assert np.array_equal(decoded.tensors["first"], np.array([0.0, 1.0], dtype="<f4"))
    assert np.array_equal(decoded.tensors["second"], np.array([2.0, 3.0], dtype="<f4"))
    assert decoded.tensors["empty_1"].shape == (0, 2)
    assert decoded.tensors["empty_2"].shape == (0, 2)


def test_cumulative_reconstructed_output_exceeding_cap_rejected_before_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-overlapping BF16 tensors whose combined float32 output > 64 MiB fail pre-expansion."""
    decompress_called = False
    bf16_expand_called = False

    def _spy_decompress(*_args: Any, **_kwargs: Any) -> bytes:
        nonlocal decompress_called
        decompress_called = True
        return b""

    def _spy_bf16_expand(*_args: Any, **_kwargs: Any) -> bytes:
        nonlocal bf16_expand_called
        bf16_expand_called = True
        return b""

    monkeypatch.setattr(serializer_module, "_decompress_buffer", _spy_decompress)
    monkeypatch.setattr(
        serializer_module, "bfloat16_bytes_to_float32_bytes", _spy_bf16_expand
    )

    # Two non-overlapping 17 MiB BF16 tensors -> 34 MiB wire (<= 64 MiB) -> 68 MiB output (> 64 MiB)
    per_tensor_wire = 17 * 1024 * 1024
    per_tensor_elems = per_tensor_wire // 2
    assert per_tensor_wire * 2 < MAX_UNCOMPRESSED_TENSOR_BYTES
    assert per_tensor_elems * 4 * 2 > MAX_UNCOMPRESSED_TENSOR_BYTES

    raw_blob = b"\x00" * (per_tensor_wire * 2)
    frame = _pack_custom_tensor_bundle(
        manifest_obj={
            "stage": "denoise_step",
            "meta": {},
            "tensors": [
                {
                    "name": "t0",
                    "shape": [per_tensor_elems],
                    "dtype": "float32",
                    "wire_dtype": "bfloat16",
                    "offset": 0,
                    "nbytes": per_tensor_wire,
                },
                {
                    "name": "t1",
                    "shape": [per_tensor_elems],
                    "dtype": "float32",
                    "wire_dtype": "bfloat16",
                    "offset": per_tensor_wire,
                    "nbytes": per_tensor_wire,
                },
            ],
        },
        raw_blob=raw_blob,
        codec=CompressionCodec.LZ4,
    )

    with pytest.raises(ValueError, match="cumulative reconstructed output"):
        deserialize_tensor_bundle(frame)
    assert decompress_called is False
    assert bf16_expand_called is False


@pytest.mark.parametrize(
    "bad_names",
    [
        ["dup", "dup"],
        ["", "ok"],
        ["   ", "ok"],
    ],
)
def test_duplicate_or_blank_tensor_names_rejected(bad_names: list[str]) -> None:
    """Duplicate or empty/whitespace-only tensor names in manifest must raise ValueError."""
    raw_blob = np.zeros((4,), dtype="<f4").tobytes()
    frame = _pack_custom_tensor_bundle(
        manifest_obj={
            "stage": "denoise_step",
            "meta": {},
            "tensors": [
                {
                    "name": bad_names[0],
                    "shape": [2],
                    "dtype": "float32",
                    "wire_dtype": "float32",
                    "offset": 0,
                    "nbytes": 8,
                },
                {
                    "name": bad_names[1],
                    "shape": [2],
                    "dtype": "float32",
                    "wire_dtype": "float32",
                    "offset": 8,
                    "nbytes": 8,
                },
            ],
        },
        raw_blob=raw_blob,
        codec=CompressionCodec.NONE,
    )
    with pytest.raises(ValueError, match="tensor name"):
        deserialize_tensor_bundle(frame)


def test_bit_flip_in_routing_ext_prefix_triggers_crc32_mismatch() -> None:
    """Tampering with origin_ip or origin_peer_id in ext_prefix must fail CRC32 before parsing ext."""
    frame = serialize_tensor_bundle(
        request_id=str(uuid.uuid4()),
        stage_kind="text_encode_out",
        tensors={"x": np.ones((2, 2), dtype=np.float32)},
        origin_ip="2001:db8::42",
        origin_port=50000,
        origin_peer_id="peer-origin-abc",
    )
    hdr_end = TENSOR_BUNDLE_HEADER_STRUCT.size
    ext_ip_len, ext_peer_len = ROUTING_EXT_HEADER_STRUCT.unpack(
        frame[hdr_end : hdr_end + ROUTING_EXT_HEADER_STRUCT.size]
    )
    assert ext_ip_len > 0 and ext_peer_len > 0

    # Flip a byte inside ext_ip (producing invalid UTF-8 as well, proving CRC runs first)
    tampered_ip = bytearray(frame)
    ip_offset = hdr_end + ROUTING_EXT_HEADER_STRUCT.size
    tampered_ip[ip_offset] ^= 0x80
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        deserialize_tensor_bundle(bytes(tampered_ip))

    # Flip a byte inside ext_peer_id
    tampered_peer = bytearray(frame)
    peer_offset = ip_offset + ext_ip_len
    tampered_peer[peer_offset] ^= 0x01
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        deserialize_tensor_bundle(bytes(tampered_peer))

    # Flip a byte inside the 2-byte ROUTING_EXT_HEADER_STRUCT prefix
    tampered_ext_hdr = bytearray(frame)
    tampered_ext_hdr[hdr_end] ^= 0x01
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        deserialize_tensor_bundle(bytes(tampered_ext_hdr))


@pytest.mark.parametrize(
    "bad_peer_bytes",
    [
        b"   ",
        b"\t\n",
        b"peer\x00bad",
        b"\xff\xfe",
    ],
)
def test_blank_or_invalid_ext_peer_id_when_len_gt_zero_rejected(
    bad_peer_bytes: bytes,
) -> None:
    """When ext_peer_len > 0, blank/whitespace, NUL, or invalid UTF-8 peer IDs must raise ValueError."""
    raw_blob = np.array([1.0], dtype="<f4").tobytes()
    frame = _pack_custom_tensor_bundle(
        manifest_obj={
            "stage": "denoise_step",
            "meta": {},
            "tensors": [
                {
                    "name": "x",
                    "shape": [1],
                    "dtype": "float32",
                    "wire_dtype": "float32",
                    "offset": 0,
                    "nbytes": 4,
                }
            ],
        },
        raw_blob=raw_blob,
        codec=CompressionCodec.NONE,
        ext_ip_bytes=b"",
        ext_peer_bytes=bad_peer_bytes,
    )
    with pytest.raises(ValueError):
        deserialize_tensor_bundle(frame)


@pytest.mark.parametrize(
    "field_overrides",
    [
        {"shape": [True]},
        {"shape": [1, False]},
        {"offset": False, "nbytes": 4},
        {"offset": True, "nbytes": 4},
        {"offset": 0, "nbytes": True},
        {"offset": 0, "nbytes": False},
    ],
)
def test_bool_values_in_tensor_descriptor_rejected(
    field_overrides: dict[str, Any],
) -> None:
    """JSON booleans in shape/offset/nbytes must not pass isinstance(..., int) checks."""
    raw_blob = np.array([1.0], dtype="<f4").tobytes()
    entry: dict[str, Any] = {
        "name": "x",
        "shape": [1],
        "dtype": "float32",
        "wire_dtype": "float32",
        "offset": 0,
        "nbytes": 4,
    }
    entry.update(field_overrides)
    frame = _pack_custom_tensor_bundle(
        manifest_obj={"stage": "denoise_step", "meta": {}, "tensors": [entry]},
        raw_blob=raw_blob,
        codec=CompressionCodec.NONE,
    )
    with pytest.raises(ValueError, match="Invalid tensor descriptor"):
        deserialize_tensor_bundle(frame)


@pytest.mark.parametrize(
    "dtype_name,wire_dtype,nbytes",
    [
        ("int64", "bfloat16", 4),
        ("uint8", "bfloat16", 4),
        ("float16", "bfloat16", 4),
        ("bool", "bfloat16", 4),
        ("float32", "int8", 4),
        ("float32", "float16", 4),
        ("float32", "unknown_dtype", 4),
        ("float32", None, 4),
        ("float32", 123, 4),
        (["unhashable"], "float32", 4),
    ],
)
def test_unknown_or_mismatched_wire_dtype_rejected(
    dtype_name: Any,
    wire_dtype: Any,
    nbytes: int,
) -> None:
    """Unknown wire_dtype or mismatched wire_dtype/dtype pairs must raise ValueError."""
    raw_blob = b"\x00" * 16
    frame = _pack_custom_tensor_bundle(
        manifest_obj={
            "stage": "denoise_step",
            "meta": {},
            "tensors": [
                {
                    "name": "x",
                    "shape": [2],
                    "dtype": dtype_name,
                    "wire_dtype": wire_dtype,
                    "offset": 0,
                    "nbytes": nbytes,
                }
            ],
        },
        raw_blob=raw_blob,
        codec=CompressionCodec.NONE,
    )
    with pytest.raises(ValueError):
        deserialize_tensor_bundle(frame)
