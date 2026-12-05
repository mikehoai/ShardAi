"""Ultra-Fast Binary Struct Tensor Serializer with Adaptive LZ4/Zlib Compression.

Complies with `.antigravity/rules.md` and `.antigravity/review.md`:
- Strictly NO JSON and NO `pickle` for tensor serialization.
- Uses fixed-size big-endian binary `struct` framing (`SHRD` magic header).
- Integrates automatic `lz4` (preferred if available) or `zlib` (`Z_BEST_SPEED`)
  compression before socket transmission to eliminate multi-megabyte hidden-state
  latency bottlenecks when network congestion or large tensors are detected.
"""

from dataclasses import dataclass
from enum import IntEnum
import ipaddress
import json
import math
import socket
import struct
from typing import Any
import uuid
import zlib

import numpy as np

try:
    import lz4.frame as lz4_frame  # type: ignore[import-not-found]

    HAS_LZ4: bool = True
except ImportError:
    lz4_frame = None
    HAS_LZ4 = False

MAGIC_HEADER: bytes = b"SHRD"

# Safety cap: reject any P2P frame claiming > 64 MB uncompressed tensor size
MAX_UNCOMPRESSED_TENSOR_BYTES: int = 64 * 1024 * 1024

# Safety caps for proxied inference control frames
MAX_INFERENCE_REQUEST_PAYLOAD_BYTES: int = 32 * 1024 * 1024
MAX_INFERENCE_ERROR_BYTES: int = 16 * 1024
MAX_PROXIED_TOKENS: int = 8192
MAX_DECODED_TOKEN_TEXT_BYTES: int = 48 * 1024 * 1024
MAX_P2P_MEDIA_STREAM_CHUNK_BYTES: int = 4 * 1024 * 1024
_ALLOWED_MEDIA_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "media_kind",
        "n",
        "width",
        "height",
        "negative_prompt",
        "steps",
        "guidance_scale",
        "num_frames",
    }
)

# Automatically compress hidden states >= 32 KB or whenever socket RTT indicates congestion
DEFAULT_COMPRESSION_THRESHOLD_BYTES: int = 32 * 1024

# Codec flag bits for wire tensor compression (50% BF16 / 75% INT8 wire bandwidth reduction)
# and v2+ routing metadata extension (`origin_ip` IPv6 + `origin_peer_id`).
ACTIVATION_ROUTING_EXT_FLAG: int = 0x20
BUNDLE_RESPONSE_FLAG: int = 0x10
TENSOR_DTYPE_BFLOAT16_FLAG: int = 0x40
TENSOR_DTYPE_INT8_FLAG: int = 0x80
AUTO_BF16_WIRE_MIN_BYTES: int = 16 * 1024
AUTO_INT8_WIRE_MIN_BYTES: int = 16 * 1024
MAX_TENSOR_BUNDLE_COUNT: int = 32
MAX_TENSOR_BUNDLE_META_BYTES: int = 64 * 1024

# Strict UTF-8 byte caps for wire endpoint IPs and peer identifiers
MAX_ENDPOINT_IP_BYTES: int = 64
MAX_PEER_ID_BYTES: int = 128
ROUTING_EXT_HEADER_STRUCT = struct.Struct("!BB")


class PacketType(IntEnum):
    """Wire message types for the ShardAi binary P2P protocol."""

    ACTIVATION_TENSOR = 1
    DECODED_TOKEN = 2
    INFERENCE_REQUEST = 3
    INFERENCE_ERROR = 4
    INFERENCE_HEARTBEAT = 5
    TENSOR_BUNDLE = 6


class CompressionCodec(IntEnum):
    """Binary payload compression codec flags."""

    NONE = 0
    ZLIB = 1
    LZ4 = 2


DEFAULT_TEMPERATURE: float = 0.7

# Legacy 52-byte v1 big-endian binary header (no temperature field; kept for backward compatibility)
LEGACY_ACTIVATION_HEADER_STRUCT = struct.Struct("!4sBB16s4sHHHHHIIII")

# 60-byte v2 big-endian binary header for ACTIVATION_TENSOR frames:
# - 4s : magic ("SHRD")
# - B  : packet_type (PacketType.ACTIVATION_TENSOR = 1)
# - B  : compression_codec (0=NONE, 1=ZLIB, 2=LZ4)
# - 16s: request_id (16-byte UUID)
# - 4s : origin_ip (IPv4 packed bytes)
# - H  : origin_port (uint16)
# - H  : current_layer (uint16)
# - H  : total_layers (uint16)
# - H  : step_index (uint16)
# - H  : max_tokens (uint16)
# - I  : shape_dim0 / seq_len (uint32)
# - I  : shape_dim1 / hidden_dim (uint32)
# - I  : uncompressed_bytes (uint32)
# - I  : crc32_checksum (uint32)
# - d  : temperature (IEEE-754 float64)
ACTIVATION_HEADER_STRUCT = struct.Struct("!4sBB16s4sHHHHHIIIId")

# 28-byte big-endian binary header for DECODED_TOKEN return frames:
# - 4s : magic ("SHRD")
# - B  : packet_type (PacketType.DECODED_TOKEN = 2)
# - B  : is_eos (0 or 1)
# - 16s: request_id (16-byte UUID)
# - H  : step_index (uint16)
# - I  : token_id (uint32)
TOKEN_HEADER_STRUCT = struct.Struct("!4sBB16sHI")

# 42-byte big-endian binary header for INFERENCE_REQUEST frames:
# - 4s : magic ("SHRD")
# - B  : packet_type (PacketType.INFERENCE_REQUEST = 3)
# - B  : flags (bit 0 = compress_activations)
# - 16s: request_id (16-byte UUID)
# - 4s : requester_ip (IPv4 packed bytes)
# - H  : requester_port (uint16)
# - H  : max_tokens (uint16)
# - d  : temperature (IEEE-754 float64)
# - I  : crc32_checksum (uint32 of UTF-8 JSON body)
INFERENCE_REQUEST_HEADER_STRUCT = struct.Struct("!4sBB16s4sHHdI")

# 24-byte big-endian binary header for INFERENCE_ERROR frames:
# - 4s : magic ("SHRD")
# - B  : packet_type (PacketType.INFERENCE_ERROR = 4)
# - B  : reserved (0)
# - 16s: request_id (16-byte UUID)
# - H  : status_code (uint16)
INFERENCE_ERROR_HEADER_STRUCT = struct.Struct("!4sBB16sH")

# 24-byte big-endian binary header for INFERENCE_HEARTBEAT frames:
# - 4s : magic ("SHRD")
# - B  : packet_type (PacketType.INFERENCE_HEARTBEAT = 5)
# - B  : status_flag (0=queued, 1=computing)
# - 16s: request_id (16-byte UUID)
# - H  : progress_index (uint16)
INFERENCE_HEARTBEAT_HEADER_STRUCT = struct.Struct("!4sBB16sH")

# 52-byte big-endian binary header for TENSOR_BUNDLE frames:
# - 4s : magic ("SHRD")
# - B  : packet_type (PacketType.TENSOR_BUNDLE = 6)
# - B  : flags (bits 0..3=codec, 0x10=is_response, 0x20=routing_ext)
# - 16s: request_id (16-byte UUID)
# - 4s : origin_ip (IPv4 packed bytes)
# - H  : origin_port (uint16)
# - H  : current_layer (uint16)
# - H  : total_layers (uint16)
# - H  : step_index (uint16)
# - H  : total_steps (uint16)
# - I  : manifest_len (uint32)
# - I  : uncompressed_blob_len (uint32)
# - I  : crc32_checksum (uint32 over optional routing_ext + manifest_bytes + wire_blob)
TENSOR_BUNDLE_HEADER_STRUCT = struct.Struct("!4sBB16s4sHHHHHIII")


@dataclass(frozen=True, slots=True)
class ActivationFrame:
    """Deserialized binary activation tensor frame received from an upstream peer."""

    request_id: str
    origin_ip: str
    origin_port: int
    current_layer: int
    total_layers: int
    step_index: int
    max_tokens: int
    shape: tuple[int, int]
    raw_tensor_bytes: bytes
    compression_used: CompressionCodec
    temperature: float = DEFAULT_TEMPERATURE
    wire_bfloat16: bool = False
    wire_int8: bool = False
    origin_peer_id: str | None = None


@dataclass(frozen=True, slots=True)
class DecodedTokenFrame:
    """Deserialized binary token packet returned from the Tail Node to the Head Node."""

    request_id: str
    step_index: int
    token_id: int
    token_text: str
    is_eos: bool


@dataclass(frozen=True, slots=True)
class InferenceRequestFrame:
    """Deserialized binary inference request proxied from a non-Head peer to a Head Node."""

    request_id: str
    requester_ip: str
    requester_port: int
    prompt: str
    messages: list[dict[str, Any]] | None
    max_tokens: int
    temperature: float
    compress_activations: bool
    requester_peer_id: str | None = None
    media_params: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class InferenceErrorFrame:
    """Deserialized binary inference error packet returned from a Head Node to a requester."""

    request_id: str
    status_code: int
    detail: str


@dataclass(frozen=True, slots=True)
class InferenceHeartbeatFrame:
    """Keep-alive progress heartbeat returned from a Head Node while queuing or computing."""

    request_id: str
    is_computing: bool
    progress_index: int


@dataclass(frozen=True, slots=True)
class TensorBundleFrame:
    """Deserialized named multi-tensor bundle for distributed Diffusion/DiT stages."""

    request_id: str
    stage_kind: str
    step_index: int
    total_steps: int
    current_layer: int
    total_layers: int
    origin_ip: str
    origin_port: int
    origin_peer_id: str | None
    is_response: bool
    tensors: dict[str, np.ndarray]
    metadata: dict[str, Any]
    compressed: bool
    wire_bytes: int


def float32_bytes_to_bfloat16_bytes(raw_f32: bytes) -> bytes:
    """Truncate contiguous little-endian float32 bytes to bfloat16 (round-to-nearest-even)."""
    if not raw_f32:
        return b""
    if len(raw_f32) % 4 != 0:
        raise ValueError(
            f"Float32 buffer length ({len(raw_f32)} bytes) must be a multiple of 4."
        )
    words = np.frombuffer(raw_f32, dtype="<u4")
    is_nan = (words & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = ((words >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    rounded = ((words + rounding_bias) >> np.uint32(16)).astype("<u2")
    nan_vals = (words >> np.uint32(16)).astype("<u2") | np.uint16(0x0040)
    bf16_u16 = np.where(is_nan, nan_vals, rounded).astype("<u2")
    return bf16_u16.tobytes()


def bfloat16_bytes_to_float32_bytes(raw_bf16: bytes) -> bytes:
    """Expand contiguous little-endian bfloat16 bytes back into IEEE-754 float32 bytes."""
    if not raw_bf16:
        return b""
    if len(raw_bf16) % 2 != 0:
        raise ValueError(
            f"BFloat16 buffer length ({len(raw_bf16)} bytes) must be a multiple of 2."
        )
    expanded_bytes = len(raw_bf16) * 2
    if expanded_bytes > MAX_UNCOMPRESSED_TENSOR_BYTES:
        raise ValueError(
            f"Rejected BF16 wire tensor exceeding safety cap after expansion: "
            f"{expanded_bytes} bytes > {MAX_UNCOMPRESSED_TENSOR_BYTES} bytes."
        )
    bf16_u16 = np.frombuffer(raw_bf16, dtype="<u2")
    words_f32 = bf16_u16.astype("<u4") << np.uint32(16)
    return words_f32.tobytes()


def float32_bytes_to_int8_wire(raw_f32: bytes, shape: tuple[int, int]) -> bytes:
    """Quantize contiguous float32 hidden states to per-row symmetric INT8 (`scales || q_i8`)."""
    rows, cols = int(shape[0]), int(shape[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Invalid tensor shape for INT8 wire quantization: {shape}")
    expected_bytes = rows * cols * 4
    if len(raw_f32) != expected_bytes:
        raise ValueError(
            f"Float32 buffer length ({len(raw_f32)} bytes) does not match shape {shape} "
            f"({expected_bytes} bytes)."
        )
    mat = np.nan_to_num(
        np.frombuffer(raw_f32, dtype="<f4").reshape(rows, cols),
        nan=0.0,
        posinf=65504.0,
        neginf=-65504.0,
    )
    max_abs = np.max(np.abs(mat), axis=1, keepdims=True)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype("<f4")
    quantized = np.clip(np.rint(mat / scales), -127.0, 127.0).astype(np.int8)
    return scales.reshape(-1).tobytes() + quantized.tobytes()


def int8_wire_to_float32_bytes(raw_int8: bytes, shape: tuple[int, int]) -> bytes:
    """Dequantize per-row symmetric INT8 wire payload (`scales || q_i8`) back to float32."""
    rows, cols = int(shape[0]), int(shape[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Invalid tensor shape for INT8 wire dequantization: {shape}")
    expanded_f32_bytes = rows * cols * 4
    if expanded_f32_bytes > MAX_UNCOMPRESSED_TENSOR_BYTES:
        raise ValueError(
            f"Rejected INT8 wire tensor exceeding safety cap after expansion: "
            f"{expanded_f32_bytes} bytes > {MAX_UNCOMPRESSED_TENSOR_BYTES} bytes."
        )
    scale_bytes = rows * 4
    expected_bytes = scale_bytes + (rows * cols)
    if len(raw_int8) != expected_bytes:
        raise ValueError(
            f"INT8 wire buffer length ({len(raw_int8)} bytes) does not match shape {shape} "
            f"(expected {expected_bytes} bytes)."
        )
    scales = np.frombuffer(raw_int8[:scale_bytes], dtype="<f4").reshape(rows, 1)
    if not bool(np.all(np.isfinite(scales))) or bool(np.any(scales < 0.0)):
        raise ValueError(
            "Invalid INT8 wire tensor: non-finite or negative per-row scale."
        )
    quantized = np.frombuffer(raw_int8[scale_bytes:], dtype=np.int8).reshape(rows, cols)
    return (quantized.astype(np.float32) * scales).astype("<f4").tobytes()


def extract_contiguous_float32_bytes(
    tensor_or_buffer: bytes | bytearray | memoryview | Any,
) -> bytes:
    """Convert a NumPy ndarray, PyTorch Tensor, or byte buffer into contiguous raw bytes."""
    if isinstance(tensor_or_buffer, bytes):
        return tensor_or_buffer
    if isinstance(tensor_or_buffer, (bytearray, memoryview)):
        return bytes(tensor_or_buffer)

    # Support PyTorch Tensor without hard dependency
    if hasattr(tensor_or_buffer, "detach") and hasattr(tensor_or_buffer, "cpu"):
        cpu_tensor = tensor_or_buffer.detach().contiguous().cpu()
        return bytes(cpu_tensor.numpy().tobytes())

    # Support NumPy ndarray or array.array
    if hasattr(tensor_or_buffer, "tobytes"):
        return bytes(tensor_or_buffer.tobytes())

    raise TypeError(
        f"Unsupported tensor object for binary serialization: {type(tensor_or_buffer)!r}"
    )


def _compress_buffer(
    raw_bytes: bytes,
    prefer_lz4: bool = True,
) -> tuple[bytes, CompressionCodec]:
    """Compress raw tensor bytes using LZ4 (if installed) or fast C-level Zlib (level 1)."""
    if prefer_lz4 and HAS_LZ4 and lz4_frame is not None:
        compressed: bytes = lz4_frame.compress(raw_bytes)
        return compressed, CompressionCodec.LZ4

    # Z_BEST_SPEED (level=1) maximizes throughput for real-time P2P hidden state streaming
    compressed = zlib.compress(raw_bytes, level=zlib.Z_BEST_SPEED)
    return compressed, CompressionCodec.ZLIB


def _decompress_lz4_bounded(payload_bytes: bytes, max_allowed_bytes: int) -> bytes:
    """Stream-decompress an LZ4 frame while capping output to `max_allowed_bytes`."""
    if not HAS_LZ4 or lz4_frame is None:
        raise RuntimeError("Received LZ4-compressed frame but 'lz4' package is not installed.")

    try:
        frame_info: dict[str, Any] = lz4_frame.get_frame_info(payload_bytes)
    except RuntimeError as exc:
        raise ValueError(f"Malformed LZ4 frame header: {exc}") from exc

    if frame_info.get("skippable"):
        raise ValueError("Rejected skippable LZ4 frame in activation tensor payload.")

    declared_content_size: int = int(frame_info.get("content_size", 0))
    if declared_content_size > max_allowed_bytes:
        raise ValueError(
            "Decompressed LZ4 payload exceeded safety limit: "
            f"frame header declares {declared_content_size} bytes > {max_allowed_bytes} bytes."
        )

    decomp = lz4_frame.LZ4FrameDecompressor()
    try:
        raw_out: bytes = decomp.decompress(payload_bytes, max_length=max_allowed_bytes)
    except RuntimeError as exc:
        raise ValueError(f"Corrupted or invalid LZ4 payload: {exc}") from exc

    if not decomp.needs_input:
        raise ValueError(
            f"Decompressed LZ4 payload exceeded safety limit ({max_allowed_bytes} bytes)."
        )
    if not decomp.eof:
        raise ValueError("Incomplete LZ4 frame: missing end-of-frame marker.")
    if decomp.unused_data:
        raise ValueError("Unexpected trailing data after LZ4 frame.")

    return raw_out


def _decompress_zlib_bounded(payload_bytes: bytes, max_allowed_bytes: int) -> bytes:
    """Decompress a zlib stream while capping output to `max_allowed_bytes`."""
    decomp = zlib.decompressobj()
    # zlib.decompressobj.decompress treats max_length=0 as unbounded, so clamp to >= 1.
    zlib_max_length: int = max(1, max_allowed_bytes)
    try:
        raw_out: bytes = decomp.decompress(payload_bytes, max_length=zlib_max_length)
    except zlib.error as exc:
        raise ValueError(f"Corrupted or invalid zlib payload: {exc}") from exc

    if decomp.unconsumed_tail:
        raise ValueError(
            f"Decompressed zlib payload exceeded safety limit ({max_allowed_bytes} bytes)."
        )
    if not decomp.eof:
        raise ValueError("Incomplete zlib stream: missing end-of-stream marker.")
    if decomp.unused_data:
        raise ValueError("Unexpected trailing data after zlib stream.")
    if len(raw_out) > max_allowed_bytes:
        raise ValueError(
            f"Decompressed zlib payload exceeded safety limit ({max_allowed_bytes} bytes)."
        )
    return raw_out


def _decompress_buffer(
    payload_bytes: bytes,
    codec: CompressionCodec,
    expected_uncompressed_size: int,
) -> bytes:
    """Decompress a binary tensor buffer with strict bounds verification."""
    if expected_uncompressed_size < 0 or expected_uncompressed_size > MAX_UNCOMPRESSED_TENSOR_BYTES:
        raise ValueError(
            f"Rejected P2P tensor exceeding safety cap: {expected_uncompressed_size} bytes"
        )
    max_allowed_bytes: int = min(expected_uncompressed_size, MAX_UNCOMPRESSED_TENSOR_BYTES)

    if codec == CompressionCodec.NONE:
        raw_out = payload_bytes
    elif codec == CompressionCodec.LZ4:
        raw_out = _decompress_lz4_bounded(payload_bytes, max_allowed_bytes)
    elif codec == CompressionCodec.ZLIB:
        raw_out = _decompress_zlib_bounded(payload_bytes, max_allowed_bytes)
    else:
        raise ValueError(f"Unsupported compression codec: {codec}")

    if len(raw_out) != expected_uncompressed_size:
        raise ValueError(
            f"Tensor size mismatch after decompression: expected {expected_uncompressed_size}, got {len(raw_out)}"
        )
    return raw_out


def _validate_temperature(temperature: float) -> float:
    """Ensure sampling temperature is a finite non-negative float before packing or decoding."""
    temp_float: float = float(temperature)
    if not math.isfinite(temp_float) or temp_float < 0.0:
        raise ValueError(
            f"Invalid sampling temperature in activation frame: {temperature!r}"
        )
    return temp_float


def _parse_wire_ip(ip_str: str) -> tuple[bytes, str, bool]:
    """Validate and canonicalize an IPv4 or IPv6 literal for binary wire framing.

    Returns `(legacy_ipv4_slot_bytes, canonical_ip_str, is_ipv6)`. Raises `OSError`
    when `ip_str` is not a valid IPv4 or IPv6 address.
    """
    cleaned = ip_str.strip()
    if not cleaned:
        raise OSError("IP address must not be empty.")

    if cleaned.startswith("[") or cleaned.endswith("]"):
        if not (cleaned.startswith("[") and cleaned.endswith("]")):
            raise OSError(f"Malformed bracketed IPv6 address: {ip_str!r}")
        inner = cleaned[1:-1].strip()
        if not inner:
            raise OSError(f"Empty bracketed IPv6 address: {ip_str!r}")
        ip_base, sep, zone = inner.partition("%")
        if sep and not zone:
            raise OSError(f"Empty zone identifier in IPv6 address: {ip_str!r}")
        try:
            addr = ipaddress.ip_address(ip_base)
        except ValueError as exc:
            raise OSError(f"Invalid bracketed IPv6 address: {ip_str!r}") from exc
        if addr.version != 6:
            raise OSError(f"Bracketed address must be IPv6: {ip_str!r}")
        canonical = str(addr)
        if len(canonical.encode("utf-8")) > MAX_ENDPOINT_IP_BYTES:
            raise ValueError(f"Canonical IP exceeds {MAX_ENDPOINT_IP_BYTES} bytes.")
        return b"\x7f\x00\x00\x01", canonical, True

    ip_base, sep, zone = cleaned.partition("%")
    if sep and not zone:
        raise OSError(f"Empty zone identifier in IP address: {ip_str!r}")
    try:
        addr = ipaddress.ip_address(ip_base)
    except ValueError as exc:
        if ":" in cleaned or sep:
            raise OSError(f"Invalid IP address: {ip_str!r}") from exc
        packed = socket.inet_aton(cleaned)
        addr4 = ipaddress.IPv4Address(packed)
        return packed, str(addr4), False

    if sep and addr.version != 6:
        raise OSError(f"Zone identifier is only valid for IPv6 addresses: {ip_str!r}")
    canonical = str(addr)
    if len(canonical.encode("utf-8")) > MAX_ENDPOINT_IP_BYTES:
        raise ValueError(f"Canonical IP exceeds {MAX_ENDPOINT_IP_BYTES} bytes.")
    if addr.version == 4:
        return addr.packed, canonical, False
    return b"\x7f\x00\x00\x01", canonical, True


def _pack_ipv4_or_loopback(ip_str: str) -> bytes:
    """Pack an IPv4 address into 4 bytes, or return legacy `127.0.0.1` slot bytes for IPv6."""
    ipv4_bytes, _canonical, _is_ipv6 = _parse_wire_ip(ip_str)
    return ipv4_bytes


def _validate_peer_id(peer_id: str | None) -> str | None:
    """Validate and normalize an optional peer identifier within `MAX_PEER_ID_BYTES`."""
    if peer_id is None:
        return None
    if not isinstance(peer_id, str):
        raise ValueError("peer_id must be a string or None.")
    cleaned = peer_id.strip()
    if not cleaned:
        return None
    if "\x00" in cleaned:
        raise ValueError("peer_id must not contain NUL bytes.")
    encoded = cleaned.encode("utf-8")
    if len(encoded) > MAX_PEER_ID_BYTES:
        raise ValueError(
            f"peer_id ({len(encoded)} bytes) exceeds {MAX_PEER_ID_BYTES} byte limit."
        )
    return cleaned


def _decode_wire_ip_field(raw_ip_str: str) -> str:
    """Validate and canonicalize a UTF-8 endpoint IP string decoded from a wire frame."""
    encoded_len = len(raw_ip_str.encode("utf-8"))
    if encoded_len == 0 or encoded_len > MAX_ENDPOINT_IP_BYTES:
        raise ValueError(
            f"Invalid wire IP length ({encoded_len} bytes; max {MAX_ENDPOINT_IP_BYTES})."
        )
    cleaned = raw_ip_str.strip()
    if not cleaned or "%" in cleaned or "[" in cleaned or "]" in cleaned:
        raise ValueError(f"Invalid wire IP literal: {raw_ip_str!r}")
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ValueError(f"Malformed wire IP literal: {raw_ip_str!r}") from exc
    return str(addr)


def _encode_routing_ext(
    is_ipv6: bool,
    canonical_origin_ip: str,
    normalized_peer_id: str | None,
) -> tuple[bytes, int]:
    """Encode optional `(origin_ip, origin_peer_id)` routing extension prefix and flag."""
    if not is_ipv6 and normalized_peer_id is None:
        return b"", 0
    ext_ip_bytes = canonical_origin_ip.encode("utf-8") if is_ipv6 else b""
    ext_peer_bytes = (
        normalized_peer_id.encode("utf-8") if normalized_peer_id is not None else b""
    )
    ext_prefix = (
        ROUTING_EXT_HEADER_STRUCT.pack(len(ext_ip_bytes), len(ext_peer_bytes))
        + ext_ip_bytes
        + ext_peer_bytes
    )
    return ext_prefix, ACTIVATION_ROUTING_EXT_FLAG


def _is_strict_int(value: Any) -> bool:
    """Return True only for integer values that are not booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


def serialize_activation_tensor(
    tensor_data: bytes | bytearray | memoryview | Any,
    shape: tuple[int, int],
    request_id: str,
    origin_ip: str,
    origin_port: int,
    current_layer: int,
    total_layers: int,
    step_index: int,
    max_tokens: int = 16,
    network_congested: bool = False,
    force_compression: bool = True,
    temperature: float = DEFAULT_TEMPERATURE,
    use_bfloat16_wire: bool = False,
    use_int8_wire: bool = False,
    origin_peer_id: str | None = None,
) -> bytes:
    """Pack a hidden-state tensor and routing metadata into a compact binary byte stream.

    Automatically engages LZ4 or Zlib compression when `force_compression` is True,
    `network_congested` is True, or the raw tensor size >= 32 KB. Supports `use_int8_wire`
    (75% wire reduction via per-row symmetric INT8), `use_bfloat16_wire` (50% reduction),
    and lossless IPv6 `origin_ip` + `origin_peer_id` routing extension.
    """
    validated_temperature: float = _validate_temperature(temperature)
    origin_ip_bytes, canonical_origin_ip, is_ipv6 = _parse_wire_ip(origin_ip)
    normalized_peer_id: str | None = _validate_peer_id(origin_peer_id)
    raw_bytes: bytes = extract_contiguous_float32_bytes(tensor_data)
    if len(raw_bytes) > MAX_UNCOMPRESSED_TENSOR_BYTES:
        raise ValueError(
            f"Raw tensor buffer ({len(raw_bytes)} bytes) exceeds 64 MB maximum limit."
        )

    wire_int8_active: bool = bool(
        use_int8_wire
        and shape[0] > 0
        and shape[1] > 0
        and len(raw_bytes) == (int(shape[0]) * int(shape[1]) * 4)
    )
    wire_bf16_active: bool = bool(
        not wire_int8_active
        and use_bfloat16_wire
        and len(raw_bytes) >= 4
        and (len(raw_bytes) % 4) == 0
    )
    if wire_int8_active:
        tensor_bytes: bytes = float32_bytes_to_int8_wire(raw_bytes, shape)
    elif wire_bf16_active:
        tensor_bytes = float32_bytes_to_bfloat16_bytes(raw_bytes)
    else:
        tensor_bytes = raw_bytes
    uncompressed_len: int = len(tensor_bytes)

    should_compress: bool = (
        force_compression
        or network_congested
        or uncompressed_len >= DEFAULT_COMPRESSION_THRESHOLD_BYTES
    )

    if should_compress and uncompressed_len > 0:
        wire_payload, codec = _compress_buffer(tensor_bytes)
        # If incompressible noise slightly expands the buffer, send uncompressed
        if len(wire_payload) >= uncompressed_len:
            wire_payload = tensor_bytes
            codec = CompressionCodec.NONE
    else:
        wire_payload = tensor_bytes
        codec = CompressionCodec.NONE

    dtype_flag = (
        TENSOR_DTYPE_INT8_FLAG
        if wire_int8_active
        else (TENSOR_DTYPE_BFLOAT16_FLAG if wire_bf16_active else 0)
    )
    ext_prefix, ext_flag = _encode_routing_ext(
        is_ipv6, canonical_origin_ip, normalized_peer_id
    )
    framed_payload = ext_prefix + wire_payload

    codec_flags: int = int(codec) | dtype_flag | ext_flag
    crc: int = zlib.crc32(framed_payload) & 0xFFFFFFFF
    req_uuid_bytes: bytes = uuid.UUID(request_id).bytes

    header: bytes = ACTIVATION_HEADER_STRUCT.pack(
        MAGIC_HEADER,
        int(PacketType.ACTIVATION_TENSOR),
        codec_flags,
        req_uuid_bytes,
        origin_ip_bytes,
        origin_port,
        current_layer,
        total_layers,
        step_index,
        max_tokens,
        shape[0],
        shape[1],
        uncompressed_len,
        crc,
        validated_temperature,
    )
    return header + framed_payload


def _decode_wire_tensor(
    payload_slice: bytes,
    codec_val: int,
    uncompressed_len: int,
    shape: tuple[int, int],
) -> tuple[bytes, CompressionCodec, bool, bool]:
    """Extract dtype/codec flags, bounded-decompress payload, and expand INT8/BF16 to float32."""
    is_bf16 = bool(codec_val & TENSOR_DTYPE_BFLOAT16_FLAG)
    is_int8 = bool(codec_val & TENSOR_DTYPE_INT8_FLAG)
    if is_bf16 and is_int8:
        raise ValueError("Invalid P2P wire tensor flags: both BF16 and INT8 bits set.")
    codec = CompressionCodec(
        codec_val & ~(TENSOR_DTYPE_BFLOAT16_FLAG | TENSOR_DTYPE_INT8_FLAG)
    )

    dim0, dim1 = int(shape[0]), int(shape[1])
    if dim0 < 0 or dim1 < 0:
        raise ValueError(f"Invalid negative tensor shape in P2P frame: {shape}")

    if dim0 > 0 and dim1 > 0:
        expanded_f32_bytes = dim0 * dim1 * 4
        if expanded_f32_bytes > MAX_UNCOMPRESSED_TENSOR_BYTES:
            raise ValueError(
                f"Rejected P2P tensor exceeding safety cap after expansion: "
                f"{expanded_f32_bytes} bytes > {MAX_UNCOMPRESSED_TENSOR_BYTES} bytes."
            )
        if is_int8:
            expected_wire = (dim0 * 4) + (dim0 * dim1)
            if uncompressed_len != expected_wire:
                raise ValueError(
                    f"INT8 wire length ({uncompressed_len} bytes) does not match shape "
                    f"{shape} (expected {expected_wire} bytes)."
                )
        elif is_bf16:
            expected_wire = dim0 * dim1 * 2
            if uncompressed_len != expected_wire:
                raise ValueError(
                    f"BF16 wire length ({uncompressed_len} bytes) does not match shape "
                    f"{shape} (expected {expected_wire} bytes)."
                )
    else:
        if is_int8:
            raise ValueError(
                f"Invalid tensor shape for INT8 wire dequantization: {shape}"
            )
        if is_bf16:
            if uncompressed_len % 2 != 0:
                raise ValueError(
                    f"BFloat16 buffer length ({uncompressed_len} bytes) must be a multiple of 2."
                )
            if uncompressed_len * 2 > MAX_UNCOMPRESSED_TENSOR_BYTES:
                raise ValueError(
                    f"Rejected BF16 P2P tensor exceeding safety cap after expansion: "
                    f"{uncompressed_len * 2} bytes > {MAX_UNCOMPRESSED_TENSOR_BYTES} bytes."
                )

    raw_wire = _decompress_buffer(payload_slice, codec, uncompressed_len)
    if is_int8:
        return int8_wire_to_float32_bytes(raw_wire, shape), codec, False, True
    if is_bf16:
        return bfloat16_bytes_to_float32_bytes(raw_wire), codec, True, False
    return raw_wire, codec, False, False


def _unpack_activation_routing_ext(
    payload_slice: bytes,
    fallback_ipv4_bytes: bytes,
) -> tuple[str, str | None, bytes]:
    """Unpack bounded `(origin_ip, origin_peer_id)` routing extension prefix before tensor bytes."""
    if len(payload_slice) < ROUTING_EXT_HEADER_STRUCT.size:
        raise ValueError("Truncated activation routing extension header.")
    ip_len, peer_id_len = ROUTING_EXT_HEADER_STRUCT.unpack(
        payload_slice[: ROUTING_EXT_HEADER_STRUCT.size]
    )
    if ip_len > MAX_ENDPOINT_IP_BYTES:
        raise ValueError(
            f"Activation routing origin_ip length ({ip_len} bytes) exceeds "
            f"{MAX_ENDPOINT_IP_BYTES} byte limit."
        )
    if peer_id_len > MAX_PEER_ID_BYTES:
        raise ValueError(
            f"Activation routing origin_peer_id length ({peer_id_len} bytes) exceeds "
            f"{MAX_PEER_ID_BYTES} byte limit."
        )
    ext_end = ROUTING_EXT_HEADER_STRUCT.size + ip_len + peer_id_len
    if len(payload_slice) < ext_end:
        raise ValueError("Truncated activation routing extension payload.")

    cursor = ROUTING_EXT_HEADER_STRUCT.size
    if ip_len > 0:
        try:
            raw_ip = payload_slice[cursor : cursor + ip_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 in activation origin_ip: {exc}") from exc
        resolved_ip = _decode_wire_ip_field(raw_ip)
        cursor += ip_len
    else:
        resolved_ip = socket.inet_ntoa(fallback_ipv4_bytes)

    if peer_id_len > 0:
        try:
            raw_peer_id = payload_slice[cursor : cursor + peer_id_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Invalid UTF-8 in activation origin_peer_id: {exc}"
            ) from exc
        resolved_peer_id = _validate_peer_id(raw_peer_id)
        if resolved_peer_id is None:
            raise ValueError("Activation origin_peer_id extension must not be blank.")
    else:
        resolved_peer_id = None

    return resolved_ip, resolved_peer_id, payload_slice[ext_end:]


def deserialize_activation_tensor(frame_bytes: bytes) -> ActivationFrame:
    """Unpack and verify a binary activation tensor frame from an upstream P2P node.

    Supports 60-byte v2 headers (with optional IPv6 + `origin_peer_id` routing extension)
    and legacy 52-byte v1 headers (defaulting `temperature` to `0.7`) via CRC32 verification.
    """
    if len(frame_bytes) < LEGACY_ACTIVATION_HEADER_STRUCT.size:
        raise ValueError(
            f"Truncated activation frame: expected >= {LEGACY_ACTIVATION_HEADER_STRUCT.size} bytes, "
            f"got {len(frame_bytes)}"
        )

    magic_prefix: bytes = frame_bytes[:4]
    if magic_prefix != MAGIC_HEADER:
        raise ValueError(f"Invalid P2P magic header: {magic_prefix!r}")
    pkt_type_byte: int = frame_bytes[4]
    if pkt_type_byte != int(PacketType.ACTIVATION_TENSOR):
        raise ValueError(
            f"Unexpected packet type for activation frame: {pkt_type_byte}"
        )

    v2_crc_mismatch: tuple[int, int] | None = None
    if len(frame_bytes) >= ACTIVATION_HEADER_STRUCT.size:
        header_slice = frame_bytes[: ACTIVATION_HEADER_STRUCT.size]
        payload_slice = frame_bytes[ACTIVATION_HEADER_STRUCT.size :]
        (
            _magic,
            _pkt_type,
            codec_val,
            req_uuid_bytes,
            origin_ip_bytes,
            origin_port,
            current_layer,
            total_layers,
            step_index,
            max_tokens,
            dim0,
            dim1,
            uncompressed_len,
            expected_crc,
            temperature,
        ) = ACTIVATION_HEADER_STRUCT.unpack(header_slice)

        actual_crc: int = zlib.crc32(payload_slice) & 0xFFFFFFFF
        if actual_crc == expected_crc:
            validated_temperature: float = _validate_temperature(temperature)
            if codec_val & ACTIVATION_ROUTING_EXT_FLAG:
                resolved_origin_ip, resolved_origin_peer_id, tensor_payload = (
                    _unpack_activation_routing_ext(payload_slice, origin_ip_bytes)
                )
                effective_codec_val = codec_val & ~ACTIVATION_ROUTING_EXT_FLAG
            else:
                resolved_origin_ip = socket.inet_ntoa(origin_ip_bytes)
                resolved_origin_peer_id = None
                tensor_payload = payload_slice
                effective_codec_val = codec_val
            raw_tensor, codec, wire_bfloat16, wire_int8 = _decode_wire_tensor(
                tensor_payload, effective_codec_val, uncompressed_len, (dim0, dim1)
            )
            return ActivationFrame(
                request_id=str(uuid.UUID(bytes=req_uuid_bytes)),
                origin_ip=resolved_origin_ip,
                origin_port=origin_port,
                current_layer=current_layer,
                total_layers=total_layers,
                step_index=step_index,
                max_tokens=max_tokens,
                shape=(dim0, dim1),
                raw_tensor_bytes=raw_tensor,
                compression_used=codec,
                temperature=validated_temperature,
                wire_bfloat16=wire_bfloat16,
                wire_int8=wire_int8,
                origin_peer_id=resolved_origin_peer_id,
            )
        v2_crc_mismatch = (expected_crc, actual_crc)

    # Fallback for legacy 52-byte v1 frames without trailing float64 temperature
    legacy_header_slice = frame_bytes[: LEGACY_ACTIVATION_HEADER_STRUCT.size]
    legacy_payload_slice = frame_bytes[LEGACY_ACTIVATION_HEADER_STRUCT.size :]
    (
        _magic,
        _pkt_type,
        codec_val,
        req_uuid_bytes,
        origin_ip_bytes,
        origin_port,
        current_layer,
        total_layers,
        step_index,
        max_tokens,
        dim0,
        dim1,
        uncompressed_len,
        expected_crc,
    ) = LEGACY_ACTIVATION_HEADER_STRUCT.unpack(legacy_header_slice)

    actual_legacy_crc: int = zlib.crc32(legacy_payload_slice) & 0xFFFFFFFF
    if actual_legacy_crc != expected_crc:
        reported_expected, reported_actual = (
            v2_crc_mismatch
            if v2_crc_mismatch is not None
            else (expected_crc, actual_legacy_crc)
        )
        raise ValueError(
            "Corrupted P2P tensor payload: CRC32 mismatch "
            f"(expected {reported_expected:#x}, got {reported_actual:#x})"
        )

    raw_tensor, codec, wire_bfloat16, wire_int8 = _decode_wire_tensor(
        legacy_payload_slice, codec_val, uncompressed_len, (dim0, dim1)
    )

    return ActivationFrame(
        request_id=str(uuid.UUID(bytes=req_uuid_bytes)),
        origin_ip=socket.inet_ntoa(origin_ip_bytes),
        origin_port=origin_port,
        current_layer=current_layer,
        total_layers=total_layers,
        step_index=step_index,
        max_tokens=max_tokens,
        shape=(dim0, dim1),
        raw_tensor_bytes=raw_tensor,
        compression_used=codec,
        temperature=DEFAULT_TEMPERATURE,
        wire_bfloat16=wire_bfloat16,
        wire_int8=wire_int8,
    )


def _validate_media_params(media_params: Any) -> dict[str, Any] | None:
    """Validate optional `media_params` payload for proxied media generation."""
    if media_params is None:
        return None
    if not isinstance(media_params, dict):
        raise ValueError("Inference request 'media_params' must be None or a JSON object.")

    unknown_keys = set(media_params.keys()) - _ALLOWED_MEDIA_PARAM_KEYS
    if unknown_keys:
        raise ValueError(
            f"Unsupported fields in inference request 'media_params': {sorted(unknown_keys)}"
        )

    validated: dict[str, Any] = {}
    if "media_kind" in media_params:
        mk = media_params["media_kind"]
        if not isinstance(mk, str) or mk not in {"image", "video"}:
            raise ValueError(
                "Inference request 'media_params.media_kind' must be 'image' or 'video'."
            )
        validated["media_kind"] = mk

    if "n" in media_params:
        n_val = media_params["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int) or not (1 <= n_val <= 10):
            raise ValueError(
                "Inference request 'media_params.n' must be an int between 1 and 10."
            )
        validated["n"] = n_val

    for dim_key in ("width", "height"):
        if dim_key in media_params:
            dim_val = media_params[dim_key]
            if (
                isinstance(dim_val, bool)
                or not isinstance(dim_val, int)
                or not (1 <= dim_val <= 4096)
            ):
                raise ValueError(
                    f"Inference request 'media_params.{dim_key}' must be an int between 1 and 4096."
                )
            validated[dim_key] = dim_val

    if "negative_prompt" in media_params:
        np_val = media_params["negative_prompt"]
        if np_val is not None:
            if not isinstance(np_val, str) or len(np_val) > 8192:
                raise ValueError(
                    "Inference request 'media_params.negative_prompt' must be None or a string (<= 8192 chars)."
                )
        validated["negative_prompt"] = np_val

    if "steps" in media_params:
        steps_val = media_params["steps"]
        if steps_val is not None:
            if (
                isinstance(steps_val, bool)
                or not isinstance(steps_val, int)
                or not (1 <= steps_val <= 200)
            ):
                raise ValueError(
                    "Inference request 'media_params.steps' must be None or an int between 1 and 200."
                )
        validated["steps"] = steps_val

    if "guidance_scale" in media_params:
        gs_val = media_params["guidance_scale"]
        if gs_val is not None:
            if isinstance(gs_val, bool) or not isinstance(gs_val, (int, float)):
                raise ValueError(
                    "Inference request 'media_params.guidance_scale' must be None or a finite number."
                )
            gs_float = float(gs_val)
            if not math.isfinite(gs_float) or not (0.0 <= gs_float <= 50.0):
                raise ValueError(
                    "Inference request 'media_params.guidance_scale' must be between 0.0 and 50.0."
                )
            validated["guidance_scale"] = gs_float
        else:
            validated["guidance_scale"] = None

    if "num_frames" in media_params:
        nf_val = media_params["num_frames"]
        if nf_val is not None:
            if (
                isinstance(nf_val, bool)
                or not isinstance(nf_val, int)
                or not (1 <= nf_val <= 256)
            ):
                raise ValueError(
                    "Inference request 'media_params.num_frames' must be None or an int between 1 and 256."
                )
        validated["num_frames"] = nf_val

    return validated


def serialize_decoded_token(
    request_id: str,
    step_index: int,
    token_id: int,
    token_text: str,
    is_eos: bool,
) -> bytes:
    """Pack a decoded token into a compact binary frame to send back to the Head Node."""
    if not (0 <= step_index <= 0xFFFF):
        raise ValueError(f"Decoded token step_index out of uint16 range: {step_index}")
    if not (0 <= token_id <= 0xFFFFFFFF):
        raise ValueError(f"Decoded token token_id out of uint32 range: {token_id}")
    req_uuid_bytes: bytes = uuid.UUID(request_id).bytes
    utf8_token: bytes = token_text.encode("utf-8")
    if len(utf8_token) > MAX_DECODED_TOKEN_TEXT_BYTES:
        raise ValueError(
            f"Decoded token payload ({len(utf8_token)} bytes) exceeds "
            f"{MAX_DECODED_TOKEN_TEXT_BYTES} byte limit."
        )
    header: bytes = TOKEN_HEADER_STRUCT.pack(
        MAGIC_HEADER,
        int(PacketType.DECODED_TOKEN),
        1 if is_eos else 0,
        req_uuid_bytes,
        step_index,
        token_id,
    )
    return header + utf8_token


def deserialize_decoded_token(frame_bytes: bytes) -> DecodedTokenFrame:
    """Unpack a binary token frame received from the Tail Node."""
    if len(frame_bytes) < TOKEN_HEADER_STRUCT.size:
        raise ValueError("Truncated decoded token frame.")

    header_slice = frame_bytes[: TOKEN_HEADER_STRUCT.size]
    utf8_slice = frame_bytes[TOKEN_HEADER_STRUCT.size :]
    if len(utf8_slice) > MAX_DECODED_TOKEN_TEXT_BYTES:
        raise ValueError(
            f"Decoded token payload ({len(utf8_slice)} bytes) exceeds "
            f"{MAX_DECODED_TOKEN_TEXT_BYTES} byte limit."
        )

    magic, pkt_type, eos_flag, req_uuid_bytes, step_index, token_id = (
        TOKEN_HEADER_STRUCT.unpack(header_slice)
    )
    if magic != MAGIC_HEADER or pkt_type != int(PacketType.DECODED_TOKEN):
        raise ValueError("Invalid header in decoded token frame.")

    return DecodedTokenFrame(
        request_id=str(uuid.UUID(bytes=req_uuid_bytes)),
        step_index=step_index,
        token_id=token_id,
        token_text=utf8_slice.decode("utf-8", errors="replace"),
        is_eos=bool(eos_flag),
    )


def serialize_inference_request(
    request_id: str,
    requester_ip: str,
    requester_port: int,
    prompt: str,
    messages: list[dict[str, Any]] | None = None,
    max_tokens: int = 2048,
    temperature: float = DEFAULT_TEMPERATURE,
    compress_activations: bool = True,
    requester_peer_id: str | None = None,
    media_params: dict[str, Any] | None = None,
) -> bytes:
    """Pack a proxied inference request into a bounded binary frame for a Head Node peer."""
    if not (1 <= requester_port <= 65535):
        raise ValueError(f"Invalid requester_port in inference request: {requester_port}")
    if not (1 <= max_tokens <= MAX_PROXIED_TOKENS):
        raise ValueError(
            f"max_tokens must be between 1 and {MAX_PROXIED_TOKENS}, got {max_tokens}"
        )
    validated_temperature: float = _validate_temperature(temperature)
    req_uuid_bytes: bytes = uuid.UUID(request_id).bytes
    requester_ip_bytes, canonical_requester_ip, is_ipv6 = _parse_wire_ip(requester_ip)
    normalized_peer_id: str | None = _validate_peer_id(requester_peer_id)
    validated_media_params: dict[str, Any] | None = _validate_media_params(media_params)

    body_dict: dict[str, Any] = {"prompt": prompt, "messages": messages}
    if is_ipv6:
        body_dict["requester_ip"] = canonical_requester_ip
    if normalized_peer_id is not None:
        body_dict["requester_peer_id"] = normalized_peer_id
    if validated_media_params is not None:
        body_dict["media_params"] = validated_media_params

    body_bytes: bytes = json.dumps(
        body_dict,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(body_bytes) > MAX_INFERENCE_REQUEST_PAYLOAD_BYTES:
        raise ValueError(
            f"Inference request payload ({len(body_bytes)} bytes) exceeds "
            f"{MAX_INFERENCE_REQUEST_PAYLOAD_BYTES} byte limit."
        )

    crc: int = zlib.crc32(body_bytes) & 0xFFFFFFFF
    flags: int = 0x01 if compress_activations else 0x00
    header: bytes = INFERENCE_REQUEST_HEADER_STRUCT.pack(
        MAGIC_HEADER,
        int(PacketType.INFERENCE_REQUEST),
        flags,
        req_uuid_bytes,
        requester_ip_bytes,
        requester_port,
        max_tokens,
        validated_temperature,
        crc,
    )
    return header + body_bytes


def deserialize_inference_request(frame_bytes: bytes) -> InferenceRequestFrame:
    """Unpack and validate a binary INFERENCE_REQUEST frame received from a peer."""
    if len(frame_bytes) < INFERENCE_REQUEST_HEADER_STRUCT.size:
        raise ValueError("Truncated inference request frame.")

    header_slice = frame_bytes[: INFERENCE_REQUEST_HEADER_STRUCT.size]
    payload_slice = frame_bytes[INFERENCE_REQUEST_HEADER_STRUCT.size :]

    (
        magic,
        pkt_type,
        flags,
        req_uuid_bytes,
        requester_ip_bytes,
        requester_port,
        max_tokens,
        temperature,
        expected_crc,
    ) = INFERENCE_REQUEST_HEADER_STRUCT.unpack(header_slice)

    if magic != MAGIC_HEADER or pkt_type != int(PacketType.INFERENCE_REQUEST):
        raise ValueError("Invalid header in inference request frame.")

    if len(payload_slice) > MAX_INFERENCE_REQUEST_PAYLOAD_BYTES:
        raise ValueError(
            f"Inference request payload ({len(payload_slice)} bytes) exceeds "
            f"{MAX_INFERENCE_REQUEST_PAYLOAD_BYTES} byte limit."
        )

    actual_crc: int = zlib.crc32(payload_slice) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            "Corrupted inference request payload: CRC32 mismatch "
            f"(expected {expected_crc:#x}, got {actual_crc:#x})"
        )

    if not (1 <= requester_port <= 65535):
        raise ValueError(f"Invalid requester_port in inference request: {requester_port}")
    if not (1 <= max_tokens <= MAX_PROXIED_TOKENS):
        raise ValueError(
            f"Invalid max_tokens in inference request: {max_tokens} (max {MAX_PROXIED_TOKENS})"
        )
    validated_temperature: float = _validate_temperature(temperature)

    try:
        decoded_body: Any = json.loads(payload_slice.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON payload in inference request frame: {exc}") from exc

    if not isinstance(decoded_body, dict):
        raise ValueError("Inference request payload must be a JSON object.")

    prompt = decoded_body.get("prompt")
    if not isinstance(prompt, str):
        raise ValueError("Inference request JSON payload must include a string 'prompt'.")

    messages = decoded_body.get("messages")
    if messages is not None:
        if not isinstance(messages, list) or not all(
            isinstance(item, dict) for item in messages
        ):
            raise ValueError(
                "Inference request 'messages' must be None or a list of JSON objects."
            )

    raw_requester_ip = decoded_body.get("requester_ip")
    if raw_requester_ip is not None:
        if not isinstance(raw_requester_ip, str):
            raise ValueError("Inference request 'requester_ip' must be a string.")
        resolved_requester_ip = _decode_wire_ip_field(raw_requester_ip)
    else:
        resolved_requester_ip = socket.inet_ntoa(requester_ip_bytes)

    raw_requester_peer_id = decoded_body.get("requester_peer_id")
    if raw_requester_peer_id is not None:
        if not isinstance(raw_requester_peer_id, str):
            raise ValueError("Inference request 'requester_peer_id' must be a string.")
        resolved_requester_peer_id = _validate_peer_id(raw_requester_peer_id)
        if resolved_requester_peer_id is None:
            raise ValueError("Inference request 'requester_peer_id' must not be blank.")
    else:
        resolved_requester_peer_id = None

    validated_media_params: dict[str, Any] | None = _validate_media_params(
        decoded_body.get("media_params")
    )

    return InferenceRequestFrame(
        request_id=str(uuid.UUID(bytes=req_uuid_bytes)),
        requester_ip=resolved_requester_ip,
        requester_port=requester_port,
        prompt=prompt,
        messages=messages,
        max_tokens=max_tokens,
        temperature=validated_temperature,
        compress_activations=bool(flags & 0x01),
        requester_peer_id=resolved_requester_peer_id,
        media_params=validated_media_params,
    )


def serialize_inference_error(
    request_id: str,
    status_code: int,
    detail: str,
) -> bytes:
    """Pack a terminal inference error frame to send back to a proxying peer."""
    if not (0 <= status_code <= 65535):
        raise ValueError(f"Invalid status_code in inference error frame: {status_code}")

    req_uuid_bytes: bytes = uuid.UUID(request_id).bytes
    detail_bytes: bytes = detail.encode("utf-8")
    if len(detail_bytes) > MAX_INFERENCE_ERROR_BYTES:
        detail_bytes = (
            detail_bytes[:MAX_INFERENCE_ERROR_BYTES]
            .decode("utf-8", errors="ignore")
            .encode("utf-8")
        )

    header: bytes = INFERENCE_ERROR_HEADER_STRUCT.pack(
        MAGIC_HEADER,
        int(PacketType.INFERENCE_ERROR),
        0,
        req_uuid_bytes,
        status_code,
    )
    return header + detail_bytes


def deserialize_inference_error(frame_bytes: bytes) -> InferenceErrorFrame:
    """Unpack a binary INFERENCE_ERROR frame received from a Head Node peer."""
    if len(frame_bytes) < INFERENCE_ERROR_HEADER_STRUCT.size:
        raise ValueError("Truncated inference error frame.")

    header_slice = frame_bytes[: INFERENCE_ERROR_HEADER_STRUCT.size]
    detail_slice = frame_bytes[INFERENCE_ERROR_HEADER_STRUCT.size :]

    magic, pkt_type, _reserved, req_uuid_bytes, status_code = (
        INFERENCE_ERROR_HEADER_STRUCT.unpack(header_slice)
    )
    if magic != MAGIC_HEADER or pkt_type != int(PacketType.INFERENCE_ERROR):
        raise ValueError("Invalid header in inference error frame.")

    if len(detail_slice) > MAX_INFERENCE_ERROR_BYTES:
        raise ValueError(
            f"Inference error detail ({len(detail_slice)} bytes) exceeds "
            f"{MAX_INFERENCE_ERROR_BYTES} byte limit."
        )

    return InferenceErrorFrame(
        request_id=str(uuid.UUID(bytes=req_uuid_bytes)),
        status_code=status_code,
        detail=detail_slice.decode("utf-8", errors="replace"),
    )


def serialize_inference_heartbeat(
    request_id: str,
    is_computing: bool = True,
    progress_index: int = 0,
) -> bytes:
    """Pack a compact 24-byte INFERENCE_HEARTBEAT progress keep-alive frame."""
    req_uuid_bytes: bytes = uuid.UUID(request_id).bytes
    clamped_progress: int = max(0, min(65535, int(progress_index)))
    return INFERENCE_HEARTBEAT_HEADER_STRUCT.pack(
        MAGIC_HEADER,
        int(PacketType.INFERENCE_HEARTBEAT),
        1 if is_computing else 0,
        req_uuid_bytes,
        clamped_progress,
    )


def deserialize_inference_heartbeat(frame_bytes: bytes) -> InferenceHeartbeatFrame:
    """Unpack a 24-byte INFERENCE_HEARTBEAT frame received from a Head Node peer."""
    if len(frame_bytes) != INFERENCE_HEARTBEAT_HEADER_STRUCT.size:
        raise ValueError(
            f"Invalid heartbeat frame size: expected {INFERENCE_HEARTBEAT_HEADER_STRUCT.size} "
            f"bytes, got {len(frame_bytes)}"
        )

    magic, pkt_type, status_flag, req_uuid_bytes, progress_index = (
        INFERENCE_HEARTBEAT_HEADER_STRUCT.unpack(frame_bytes)
    )
    if magic != MAGIC_HEADER or pkt_type != int(PacketType.INFERENCE_HEARTBEAT):
        raise ValueError("Invalid header in inference heartbeat frame.")

    return InferenceHeartbeatFrame(
        request_id=str(uuid.UUID(bytes=req_uuid_bytes)),
        is_computing=bool(status_flag),
        progress_index=progress_index,
    )


_BUNDLE_SUPPORTED_NP_DTYPES: dict[str, np.dtype[Any]] = {
    "float32": np.dtype("<f4"),
    "float16": np.dtype("<f2"),
    "int64": np.dtype("<i8"),
    "int32": np.dtype("<i4"),
    "uint8": np.dtype("u1"),
    "bool": np.dtype("?"),
}


def _coerce_array_for_bundle(value: Any) -> np.ndarray:
    """Convert a NumPy ndarray or PyTorch tensor cleanly to a contiguous ndarray without pickle."""
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
    elif hasattr(value, "detach") and hasattr(value, "cpu"):
        # Support bfloat16 PyTorch tensors safely by upcasting to float32 before numpy().
        tensor = value.detach().cpu()
        if str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
            arr = np.ascontiguousarray(tensor.float().numpy())
        else:
            arr = np.ascontiguousarray(tensor.numpy())
    else:
        arr = np.ascontiguousarray(np.asarray(value))

    dtype_name = str(arr.dtype)
    if dtype_name not in _BUNDLE_SUPPORTED_NP_DTYPES:
        arr = arr.astype(np.float32, copy=False)
    else:
        arr = arr.astype(_BUNDLE_SUPPORTED_NP_DTYPES[dtype_name], copy=False)
    return np.ascontiguousarray(arr)


def serialize_tensor_bundle(
    *,
    request_id: str,
    stage_kind: str,
    tensors: dict[str, Any],
    origin_ip: str,
    origin_port: int,
    current_layer: int = 0,
    total_layers: int = 32,
    step_index: int = 0,
    total_steps: int = 1,
    metadata: dict[str, Any] | None = None,
    origin_peer_id: str | None = None,
    is_response: bool = False,
    use_bfloat16_wire: bool = True,
    force_compression: bool = True,
) -> bytes:
    """Pack named tensors and JSON metadata into a CRC32-verified binary TENSOR_BUNDLE frame."""
    if not (1 <= int(origin_port) <= 65535):
        raise ValueError(f"Invalid origin_port in tensor bundle: {origin_port}")
    cleaned_stage = str(stage_kind or "").strip()
    if not cleaned_stage or len(cleaned_stage) > 64:
        raise ValueError("TensorBundle stage_kind must be 1..64 characters.")
    if not isinstance(tensors, dict) or len(tensors) > MAX_TENSOR_BUNDLE_COUNT:
        raise ValueError(
            f"TensorBundle tensor count must be 0..{MAX_TENSOR_BUNDLE_COUNT}."
        )

    req_uuid_bytes = uuid.UUID(request_id).bytes
    origin_ip_bytes, canonical_origin_ip, is_ipv6 = _parse_wire_ip(origin_ip)
    normalized_peer_id = _validate_peer_id(origin_peer_id)

    tensor_entries: list[dict[str, Any]] = []
    blob_parts: list[bytes] = []
    offset = 0
    for name, raw_val in tensors.items():
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise ValueError(f"Invalid tensor name in bundle: {name!r}")
        arr = _coerce_array_for_bundle(raw_val)
        logical_dtype = str(arr.dtype)
        raw_bytes = arr.tobytes()
        wire_dtype = logical_dtype
        if (
            use_bfloat16_wire
            and arr.dtype == np.dtype("<f4")
            and len(raw_bytes) >= 4
            and (len(raw_bytes) % 4) == 0
        ):
            wire_bytes_part = float32_bytes_to_bfloat16_bytes(raw_bytes)
            wire_dtype = "bfloat16"
        else:
            wire_bytes_part = raw_bytes
        nbytes = len(wire_bytes_part)
        if offset + nbytes > MAX_UNCOMPRESSED_TENSOR_BYTES:
            raise ValueError(
                f"TensorBundle uncompressed blob exceeds {MAX_UNCOMPRESSED_TENSOR_BYTES} bytes."
            )
        tensor_entries.append(
            {
                "name": name,
                "shape": [int(dim) for dim in arr.shape],
                "dtype": logical_dtype,
                "wire_dtype": wire_dtype,
                "offset": offset,
                "nbytes": nbytes,
            }
        )
        blob_parts.append(wire_bytes_part)
        offset += nbytes

    uncompressed_blob = b"".join(blob_parts)
    uncompressed_blob_len = len(uncompressed_blob)

    manifest_obj = {
        "stage": cleaned_stage,
        "meta": metadata if isinstance(metadata, dict) else {},
        "tensors": tensor_entries,
    }
    manifest_bytes = json.dumps(
        manifest_obj, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    if len(manifest_bytes) > MAX_TENSOR_BUNDLE_META_BYTES:
        raise ValueError(
            f"TensorBundle manifest ({len(manifest_bytes)} bytes) exceeds "
            f"{MAX_TENSOR_BUNDLE_META_BYTES} byte limit."
        )

    should_compress = force_compression or uncompressed_blob_len >= DEFAULT_COMPRESSION_THRESHOLD_BYTES
    if should_compress and uncompressed_blob_len > 0:
        wire_blob, codec = _compress_buffer(uncompressed_blob)
        if len(wire_blob) >= uncompressed_blob_len:
            wire_blob = uncompressed_blob
            codec = CompressionCodec.NONE
    else:
        wire_blob = uncompressed_blob
        codec = CompressionCodec.NONE

    ext_prefix, ext_flag = _encode_routing_ext(
        is_ipv6, canonical_origin_ip, normalized_peer_id
    )
    resp_flag = BUNDLE_RESPONSE_FLAG if is_response else 0
    flags_byte = (int(codec) & 0x0F) | resp_flag | ext_flag

    framed_payload = ext_prefix + manifest_bytes + wire_blob
    crc = zlib.crc32(framed_payload) & 0xFFFFFFFF

    header = TENSOR_BUNDLE_HEADER_STRUCT.pack(
        MAGIC_HEADER,
        int(PacketType.TENSOR_BUNDLE),
        flags_byte,
        req_uuid_bytes,
        origin_ip_bytes,
        int(origin_port),
        max(0, min(65535, int(current_layer))),
        max(1, min(65535, int(total_layers))),
        max(0, min(65535, int(step_index))),
        max(1, min(65535, int(total_steps))),
        len(manifest_bytes),
        uncompressed_blob_len,
        crc,
    )
    return header + framed_payload


def _validate_tensor_bundle_entries(
    tensor_entries: list[Any],
    uncompressed_blob_len: int,
) -> list[tuple[str, tuple[int, ...], str, int, int, np.dtype[Any]]]:
    """Validate TENSOR_BUNDLE descriptors, disjoint byte intervals, and cumulative output cap."""
    validated_specs: list[tuple[str, tuple[int, ...], str, int, int, np.dtype[Any]]] = []
    seen_names: set[str] = set()
    occupied_intervals: list[tuple[int, int]] = []
    cumulative_output_bytes: int = 0

    for entry in tensor_entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid tensor entry in TENSOR_BUNDLE manifest.")
        name = entry.get("name")
        shape_raw = entry.get("shape")
        dtype_name = entry.get("dtype")
        wire_dtype = entry.get("wire_dtype")
        offset = entry.get("offset")
        nbytes = entry.get("nbytes")

        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise ValueError(f"Invalid tensor name in TENSOR_BUNDLE: {name!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate tensor name in TENSOR_BUNDLE manifest: {name!r}")
        seen_names.add(name)

        if (
            not isinstance(shape_raw, list)
            or not all(_is_strict_int(d) and d >= 0 for d in shape_raw)
            or not _is_strict_int(offset)
            or not _is_strict_int(nbytes)
            or offset < 0
            or nbytes < 0
            or (offset + nbytes) > uncompressed_blob_len
            or not isinstance(dtype_name, str)
            or dtype_name not in _BUNDLE_SUPPORTED_NP_DTYPES
        ):
            raise ValueError(f"Invalid tensor descriptor in TENSOR_BUNDLE: {entry!r}")

        if not isinstance(wire_dtype, str) or (
            wire_dtype != dtype_name
            and not (wire_dtype == "bfloat16" and dtype_name == "float32")
        ):
            raise ValueError(
                f"Invalid wire_dtype {wire_dtype!r} for tensor '{name}' "
                f"with dtype {dtype_name!r} in TENSOR_BUNDLE."
            )

        shape = tuple(int(d) for d in shape_raw)
        arr_dtype = (
            np.dtype("<f4")
            if wire_dtype == "bfloat16"
            else _BUNDLE_SUPPORTED_NP_DTYPES[dtype_name]
        )
        expected_elems = math.prod(shape) if shape else 1
        expected_bytes = expected_elems * arr_dtype.itemsize
        expected_wire_bytes = (
            expected_elems * 2 if wire_dtype == "bfloat16" else expected_bytes
        )
        if nbytes != expected_wire_bytes:
            raise ValueError(
                f"Tensor '{name}' wire byte count ({nbytes}) mismatches shape {shape} "
                f"and wire_dtype '{wire_dtype}'."
            )

        cumulative_output_bytes += expected_bytes
        if nbytes > 0:
            occupied_intervals.append((offset, offset + nbytes))
        validated_specs.append((name, shape, wire_dtype, offset, nbytes, arr_dtype))

    if len(occupied_intervals) > 1:
        occupied_intervals.sort()
        prev_end = occupied_intervals[0][1]
        for start, end in occupied_intervals[1:]:
            if start < prev_end:
                raise ValueError(
                    f"Overlapping tensor byte intervals in TENSOR_BUNDLE manifest: "
                    f"[{start}, {end}) overlaps previous interval ending at {prev_end}."
                )
            prev_end = end

    if cumulative_output_bytes > MAX_UNCOMPRESSED_TENSOR_BYTES:
        raise ValueError(
            f"TENSOR_BUNDLE cumulative reconstructed output ({cumulative_output_bytes} bytes) "
            f"exceeds {MAX_UNCOMPRESSED_TENSOR_BYTES} byte limit."
        )

    return validated_specs


def deserialize_tensor_bundle(frame_bytes: bytes) -> TensorBundleFrame:
    """Unpack, verify, and reconstruct named NumPy arrays from a binary TENSOR_BUNDLE frame."""
    if len(frame_bytes) < TENSOR_BUNDLE_HEADER_STRUCT.size:
        raise ValueError("Truncated TENSOR_BUNDLE frame.")

    header_slice = frame_bytes[: TENSOR_BUNDLE_HEADER_STRUCT.size]
    payload_slice = frame_bytes[TENSOR_BUNDLE_HEADER_STRUCT.size :]
    (
        magic,
        pkt_type,
        flags_byte,
        req_uuid_bytes,
        origin_ip_bytes,
        origin_port,
        current_layer,
        total_layers,
        step_index,
        total_steps,
        manifest_len,
        uncompressed_blob_len,
        expected_crc,
    ) = TENSOR_BUNDLE_HEADER_STRUCT.unpack(header_slice)

    if magic != MAGIC_HEADER or pkt_type != int(PacketType.TENSOR_BUNDLE):
        raise ValueError("Invalid header in TENSOR_BUNDLE frame.")
    if not (1 <= origin_port <= 65535):
        raise ValueError(f"Invalid origin_port in TENSOR_BUNDLE: {origin_port}")
    if manifest_len <= 0 or manifest_len > MAX_TENSOR_BUNDLE_META_BYTES:
        raise ValueError(
            f"Invalid TensorBundle manifest length: {manifest_len} bytes"
        )
    if uncompressed_blob_len < 0 or uncompressed_blob_len > MAX_UNCOMPRESSED_TENSOR_BYTES:
        raise ValueError(
            f"Invalid TensorBundle blob length: {uncompressed_blob_len} bytes"
        )

    codec_val = flags_byte & 0x0F
    try:
        codec = CompressionCodec(codec_val)
    except ValueError as exc:
        raise ValueError(f"Unsupported TensorBundle compression codec: {codec_val}") from exc
    is_response = bool(flags_byte & BUNDLE_RESPONSE_FLAG)
    has_routing_ext = bool(flags_byte & ACTIVATION_ROUTING_EXT_FLAG)

    actual_crc = zlib.crc32(payload_slice) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f"Corrupted TENSOR_BUNDLE payload: CRC32 mismatch "
            f"(expected {expected_crc:#x}, got {actual_crc:#x})"
        )

    if has_routing_ext:
        resolved_origin_ip, resolved_peer_id, body_slice = _unpack_activation_routing_ext(
            payload_slice, origin_ip_bytes
        )
    else:
        resolved_origin_ip = socket.inet_ntoa(origin_ip_bytes)
        resolved_peer_id = None
        body_slice = payload_slice

    if len(body_slice) < manifest_len:
        raise ValueError("Truncated manifest in TENSOR_BUNDLE frame.")
    manifest_bytes = body_slice[:manifest_len]
    wire_blob = body_slice[manifest_len:]

    try:
        manifest_obj = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed JSON manifest in TENSOR_BUNDLE: {exc}") from exc
    if not isinstance(manifest_obj, dict):
        raise ValueError("TENSOR_BUNDLE manifest must be a JSON object.")

    raw_stage = manifest_obj.get("stage")
    stage_kind = raw_stage.strip() if isinstance(raw_stage, str) else ""
    metadata_obj = manifest_obj.get("meta")
    tensor_entries = manifest_obj.get("tensors")
    if not stage_kind or not isinstance(metadata_obj, dict) or not isinstance(tensor_entries, list):
        raise ValueError("TENSOR_BUNDLE manifest missing required stage/meta/tensors fields.")
    if len(tensor_entries) > MAX_TENSOR_BUNDLE_COUNT:
        raise ValueError("TENSOR_BUNDLE tensor count exceeded limit.")

    validated_specs = _validate_tensor_bundle_entries(
        tensor_entries, uncompressed_blob_len
    )

    raw_blob = _decompress_buffer(wire_blob, codec, uncompressed_blob_len)
    if len(raw_blob) != uncompressed_blob_len:
        raise ValueError("Decompressed TENSOR_BUNDLE blob length mismatch.")

    reconstructed: dict[str, np.ndarray] = {}
    for name, shape, wire_dtype, offset, nbytes, arr_dtype in validated_specs:
        slice_bytes = raw_blob[offset : offset + nbytes]
        if wire_dtype == "bfloat16":
            slice_bytes = bfloat16_bytes_to_float32_bytes(slice_bytes)
        reconstructed[name] = np.frombuffer(slice_bytes, dtype=arr_dtype).reshape(shape).copy()

    return TensorBundleFrame(
        request_id=str(uuid.UUID(bytes=req_uuid_bytes)),
        stage_kind=stage_kind,
        step_index=step_index,
        total_steps=total_steps,
        current_layer=current_layer,
        total_layers=total_layers,
        origin_ip=resolved_origin_ip,
        origin_port=origin_port,
        origin_peer_id=resolved_peer_id,
        is_response=is_response,
        tensors=reconstructed,
        metadata=metadata_obj,
        compressed=(codec != CompressionCodec.NONE),
        wire_bytes=len(frame_bytes),
    )
