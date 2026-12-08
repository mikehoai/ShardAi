"""Pydantic schemas with strict typing for Tauri UI IPC, Signaling Server, and OpenAI Gateway."""

from collections.abc import Mapping
from enum import StrEnum
import math
import os
import re
import secrets
import socket
from typing import Any, Literal
from urllib.parse import urlparse
from pydantic import BaseModel, Field, field_validator


MAX_MODEL_LAYERS: int = 512


def coerce_non_negative_float(value: Any) -> float:
    """Convert an external numeric value to a finite non-negative float, defaulting to 0.0."""
    if value is None or isinstance(value, bool):
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(parsed) or parsed < 0.0:
        return 0.0
    return parsed


def resolve_local_ipc_token(env: Mapping[str, str] | None = None) -> str | None:
    """Resolve the local IPC auth token from `SHARDAI_LOCAL_IPC_TOKEN` or legacy alias `SHARDAI_LOCAL_TOKEN`."""
    source = os.environ if env is None else env
    for key in ("SHARDAI_LOCAL_IPC_TOKEN", "SHARDAI_LOCAL_TOKEN"):
        raw = source.get(key, "")
        if isinstance(raw, str):
            cleaned = raw.strip()
            if cleaned:
                return cleaned
    return None


class NodeState(StrEnum):
    """Lifecycle states of the local ShardAi Node."""

    STOPPED = "STOPPED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


class ComputeBackend(StrEnum):
    """Supported AI inference backends for executing model shards."""

    LLAMA_CPP = "llama_cpp"
    PYTORCH = "pytorch"


class NetworkMode(StrEnum):
    """Transport scope for P2P node discovery and direct tensor streaming."""

    LAN = "lan"
    INTERNET = "internet"


class PeerRole(StrEnum):
    """Cloud-orchestrated fault-tolerance role assigned to a node."""

    PRIMARY = "primary"
    BACKUP = "backup"


class NetworkStatus(StrEnum):
    """Effective connectivity tier of the node (auto-fallback chain Cloud -> LAN -> Solo)."""

    ONLINE = "online"  # Cloudflare Tracker reachable
    LAN_ONLY = "lan_only"  # Tracker unreachable, but LAN peers discovered via mDNS/zeroconf
    OFFLINE_SOLO = "offline_solo"  # No Tracker, no LAN peers: node hosts 100% of layers


class ModelSourceType(StrEnum):
    """Origin type of the selected LLM artifact."""

    CATALOG = "catalog"
    HUGGINGFACE = "huggingface"
    DIRECT_URL = "direct_url"
    LOCAL_FILE = "local_file"


CatalogModelTask = Literal["text", "image", "video", "multimodal"]
CatalogModelModality = Literal["text", "vision", "audio", "multimodal"]
VALID_MODEL_MODALITIES: frozenset[str] = frozenset({"text", "vision", "audio", "multimodal"})


def normalize_model_modality(value: Any) -> CatalogModelModality | None:
    """Normalize an external modality value to a supported `CatalogModelModality` or `None`."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    if cleaned in VALID_MODEL_MODALITIES:
        return cleaned  # type: ignore[return-value]
    return None


MAX_NODE_ID_BYTES: int = 64


def validate_node_id(value: Any) -> str:
    """Validate and trim `node_id`, rejecting control chars, colons, short IDs, and >64 UTF-8 bytes."""
    if not isinstance(value, str):
        raise ValueError("node_id must be a string.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError("node_id cannot contain ASCII control characters.")
    cleaned = value.strip()
    if len(cleaned) < 3:
        raise ValueError("node_id must be at least 3 non-whitespace characters.")
    if ":" in cleaned:
        raise ValueError("node_id cannot contain ':'.")
    if len(cleaned.encode("utf-8")) > MAX_NODE_ID_BYTES:
        raise ValueError(f"node_id cannot exceed {MAX_NODE_ID_BYTES} UTF-8 bytes.")
    return cleaned


def validate_room_id(value: Any) -> str:
    """Normalize blank/None `room_id` to `'public'` and reject `:` characters."""
    if value is None:
        return "public"
    if not isinstance(value, str):
        raise ValueError("room_id must be a string")
    cleaned = value.strip()
    if ":" in cleaned:
        raise ValueError("room_id must not contain ':'")
    return cleaned if cleaned else "public"


DEFAULT_PLACEHOLDER_NODE_IDS: frozenset[str] = frozenset(
    {"shardai-client-01", "local-node-01", "shardai-cli-node"}
)


def disambiguate_default_node_id(
    node_id: str,
    bound_port: int,
    instance_suffix: str | None = None,
) -> str:
    """Disambiguate placeholder node IDs into unique <=64-byte colon-free instance IDs."""
    cleaned = node_id.strip()
    if cleaned not in DEFAULT_PLACEHOLDER_NODE_IDS:
        return node_id

    raw_host = socket.gethostname().split(".")[0]
    host_slug = (
        re.sub(r"[^A-Za-z0-9-]+", "-", raw_host, flags=re.ASCII).strip("-") or "host"
    )
    raw_suffix = (
        secrets.token_hex(4)
        if instance_suffix is None
        else re.sub(r"[^a-z0-9]+", "", instance_suffix.strip().lower(), flags=re.ASCII)
    )
    suffix = (raw_suffix or secrets.token_hex(4))[:8]
    tail = f"-{bound_port}-{suffix}"
    max_host_len = MAX_NODE_ID_BYTES - len(cleaned) - 1 - len(tail)
    if max_host_len >= 1:
        truncated_host = host_slug[:max_host_len].rstrip("-") or "h"
        return f"{cleaned}-{truncated_host}{tail}"
    return f"{cleaned}{tail}"[:MAX_NODE_ID_BYTES]


class CatalogModelItem(BaseModel):
    """Single model entry synchronized from Cloud `GET /config/models` or local cache."""

    id: str
    name: str
    repo_id: str
    filename: str | None = None
    mmproj_filename: str | None = None
    estimated_ram_gb: float = Field(default=5.0, gt=0.0)
    enabled: bool = True
    task: CatalogModelTask | None = None
    modality: CatalogModelModality | None = None
    category: str | None = None


class ModelCatalogResponse(BaseModel):
    """Catalog payload returned by `GET /models/catalog`."""

    source: Literal["cloud", "cache", "default"]
    count: int = Field(..., ge=0)
    models: list[CatalogModelItem]


class NetworkStatusResponse(BaseModel):
    """Connectivity probe result for the UI Network Status Indicator."""

    network_status: NetworkStatus
    tracker_reachable: bool
    tracker_url: str
    lan_peers_count: int = Field(default=0, ge=0)
    zeroconf_available: bool = False


class PeerNodeInfo(BaseModel):
    """Peer metadata returned by the central Signaling Server (Cloudflare Tracker)."""

    peer_id: str = Field(..., description="Unique identifier of the peer node")
    ip_address: str = Field(..., description="Direct P2P reachable IP address")
    port: int = Field(..., ge=1, le=65535, description="Direct P2P listening port")
    shard_layer_start: int = Field(..., ge=0, description="Starting transformer layer index")
    shard_layer_end: int = Field(..., ge=0, description="Ending transformer layer index")
    role: PeerRole = Field(
        default=PeerRole.PRIMARY,
        description="Fault-tolerance role ('primary' or 'backup') assigned by Tracker",
    )
    available_vram_mb: int = Field(default=0, ge=0, description="Available VRAM shared by peer")
    available_ram_gb: float = Field(
        default=0.0,
        ge=0.0,
        description="Available system RAM (GB) shared by peer",
    )
    room_id: str = Field(
        default="public",
        description="Room identifier ('public' or custom private room passphrase)",
    )
    p2p_endpoint_id: str | None = Field(
        default=None,
        description="Cryptographic Iroh QUIC EndpointId for NAT-traversed P2P",
    )
    p2p_ticket: str | None = Field(
        default=None,
        description="Self-contained Iroh EndpointTicket for QUIC hole punching and relay fallback",
    )
    compute_tier: Literal["cuda", "mps", "cpu"] | None = Field(
        default=None,
        description="Advertised compute backend tier ('cuda', 'mps', or 'cpu').",
    )
    rtt_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="Measured P2P RTT latency in milliseconds for topology ordering.",
    )


class StartNodeRequest(BaseModel):
    """Payload sent from Tauri UI to start the local node and register with the tracker."""

    node_id: str = Field(
        default="local-node-01",
        min_length=3,
        max_length=64,
        description="Unique identifier for this client node",
    )
    model_id: str = Field(
        default="meta-llama/Llama-3.1-8B-Instruct",
        min_length=1,
        max_length=2048,
        description="Catalog repo_id, custom HF repo/URL, direct .gguf URL, or local .gguf path",
    )
    source_type: ModelSourceType = Field(
        default=ModelSourceType.CATALOG,
        description="Model source origin: 'catalog', 'huggingface', 'direct_url', or 'local_file'",
    )
    filename: str | None = Field(
        default=None,
        max_length=512,
        description="Optional specific .gguf filename in a Hugging Face repo",
    )
    mmproj_filename: str | None = Field(
        default=None,
        max_length=2048,
        description="Optional multimodal projector (.gguf) filename, local path, or direct URL for Vision models",
    )
    network_mode: NetworkMode = Field(
        default=NetworkMode.INTERNET,
        description="Network scope: 'lan' or 'internet'",
    )
    room_id: str = Field(
        default="public",
        max_length=128,
        description="Room ID ('public' by default, or custom room name)",
    )
    room_key: str | None = Field(
        default=None,
        max_length=256,
        description="Optional secret key for private rooms; hashed with SHA-256 before transmission",
    )
    is_unlisted: bool = Field(
        default=False,
        description="If true, hide this room from the public Room Lobby browser",
    )
    backend: ComputeBackend = Field(
        default=ComputeBackend.LLAMA_CPP,
        description="Inference runtime used to load the assigned shard",
    )
    ram_gb: int = Field(
        default=4,
        ge=2,
        le=256,
        description="Shared system RAM in GB selected on the UI slider",
    )
    shared_ram_gb: int = Field(
        default=4,
        ge=2,
        le=256,
        description="Alias for ram_gb selected on the Tauri UI slider",
    )
    max_ram_mb: int = Field(
        default=4096,
        ge=512,
        le=262144,
        description="Maximum system RAM (MB) allowed for model shards",
    )
    max_vram_mb: int = Field(
        default=2048,
        ge=0,
        le=131072,
        description="Maximum GPU VRAM (MB) allowed for model shards",
    )
    p2p_listen_port: int = Field(
        default=49152,
        ge=1024,
        le=65535,
        description="Local TCP port for direct P2P tensor transmission",
    )
    shard_layer_start: int = Field(default=0, ge=0, description="First layer hosted locally")
    shard_layer_end: int = Field(default=15, ge=0, description="Last layer hosted locally")
    total_layers: int = Field(
        default=32,
        ge=1,
        le=MAX_MODEL_LAYERS,
        description="Total transformer layers across the distributed model pipeline",
    )
    exact_shard_range: bool = Field(
        default=False,
        description="If true, load exact [shard_layer_start..shard_layer_end] capped by RAM limit",
    )
    allow_ssd_offload: bool = Field(
        default=False,
        description=(
            "If true and ram_gb is smaller than the model, load all layers with llama_cpp "
            "use_mmap=True so missing weights are paged from SSD (slow, but Solo Mode always runs)"
        ),
    )

    @field_validator("node_id", mode="before")
    @classmethod
    def _normalize_node_id(cls, value: Any) -> str:
        return validate_node_id(value)

    @field_validator("room_id", mode="before")
    @classmethod
    def _normalize_room_id(cls, value: Any) -> str:
        return validate_room_id(value)

    @field_validator("room_key", mode="before")
    @classmethod
    def _normalize_room_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("model_id", mode="before")
    @classmethod
    def _normalize_model_id(cls, value: str) -> str:
        cleaned = value.strip()
        # Normalize HuggingFace repository URLs into `owner/repo`, while preserving direct file URLs
        lowered = cleaned.lower()
        parsed_path_lower = urlparse(cleaned).path.lower() if "://" in cleaned else lowered
        if (
            (lowered.startswith("https://huggingface.co/") or lowered.startswith("http://huggingface.co/"))
            and "/resolve/" not in parsed_path_lower
            and "/blob/" not in parsed_path_lower
            and not parsed_path_lower.endswith(".gguf")
        ):
            parts = urlparse(cleaned).path.strip("/").split("/")
            if len(parts) >= 2:
                return f"{parts[0]}/{parts[1]}"
        return cleaned

    @field_validator("filename", "mmproj_filename", mode="before")
    @classmethod
    def _normalize_filename(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class GenerateRequest(BaseModel):
    """Payload to trigger internal P2P pipeline SSE generation."""

    prompt: str = Field(..., min_length=1, max_length=16384)
    max_tokens: int = Field(default=16, ge=1, le=8192)
    compress_activations: bool = Field(default=True)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class SystemMemoryResponse(BaseModel):
    """Host system physical memory snapshot for safe RAM slider bounds."""

    total_ram_gb: float
    available_ram_gb: float
    max_shareable_ram_gb: int


class RoomLobbyItem(BaseModel):
    """Public or Private (locked) room summary displayed in the Network Rooms Lobby."""

    room_id: str
    model: str
    modality: CatalogModelModality | None = None
    nodes_online: int = Field(..., ge=1)
    total_shared_ram_gb: float = Field(..., ge=0.0)
    is_private: bool = False
    network_scope: Literal["internet", "lan", "hybrid"] = "internet"
    coverage_percent: float = Field(
        default=100.0,
        ge=0.0,
        le=100.0,
        description="Percentage of total model layers currently covered by online nodes",
    )
    redundancy_factor: int = Field(
        default=1,
        ge=1,
        description="Minimum replication factor across model layers (e.g. 2x backup redundancy)",
    )


class CheckRoomJoinRequest(BaseModel):
    """Pre-flight request verifying whether a node is permitted to join a room before downloading."""

    room_id: str = Field(
        default="public",
        max_length=128,
        description="Target room ID ('public' or custom room name)",
    )
    model_id: str = Field(
        ...,
        min_length=1,
        max_length=1024,
        description="Target model identifier",
    )
    network_mode: NetworkMode = Field(
        default=NetworkMode.INTERNET,
        description="Network scope: 'lan' or 'internet'",
    )
    room_key: str | None = Field(
        default=None,
        max_length=256,
        description="Optional secret key for private rooms; hashed with SHA-256 before transmission",
    )

    @field_validator("room_id", mode="before")
    @classmethod
    def _normalize_room_id(cls, value: Any) -> str:
        return validate_room_id(value)

    @field_validator("room_key", mode="before")
    @classmethod
    def _normalize_room_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("model_id", mode="before")
    @classmethod
    def _normalize_model_id(cls, value: str) -> str:
        return value.strip()


class CheckRoomJoinResponse(BaseModel):
    """Pre-flight room admission result returned by `POST /rooms/check-join`."""

    allowed: bool = True
    room_id: str
    message: str = "Room is available to join."


class InferenceTelemetrySummary(BaseModel):
    """Structured latency, throughput, and memory telemetry from the latest inference request."""

    request_id: str
    kind: Literal["text", "vision", "image", "video"]
    mode: Literal["solo_native", "solo_media", "stage_sharded", "layer_sharded", "simulated"]
    ttft_ms: float | None = None
    total_elapsed_ms: float = 0.0
    vision_encode_ms: float | None = None
    vision_tokens: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_sec: float | None = None
    media_steps: int | None = None
    sec_per_step: float | None = None
    p2p_bytes_sent: int = 0
    peak_allocated_ram_mb: int = 0


class NodeStatusResponse(BaseModel):
    """Current runtime status of the local ShardAi Node returned to Tauri UI."""

    state: NodeState
    node_id: str | None = None
    model_id: str | None = None
    model_path: str | None = None
    mmproj_path: str | None = None
    network_mode: NetworkMode | None = None
    room_id: str | None = None
    is_private: bool = False
    is_unlisted: bool = False
    role: PeerRole = PeerRole.PRIMARY
    backend: ComputeBackend | None = None
    n_layers: int = 0
    total_layers: int = 32
    shard_layer_start: int | None = None
    shard_layer_end: int | None = None
    allocated_ram_mb: int = 0
    allocated_vram_mb: int = 0
    p2p_listen_port: int | None = None
    connected_peers_count: int = 0
    peers: list[PeerNodeInfo] = Field(default_factory=list)
    session_token: str | None = None
    api_base_url: str | None = None
    coverage_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    is_swarm_ready: bool = False
    network_status: NetworkStatus | None = None
    is_solo_mode: bool = False
    use_mmap: bool = False
    ssd_offload_active: bool = False
    source_type: ModelSourceType | None = None
    model_fingerprint: str | None = None
    public_ip: str | None = None
    upnp_mapped: bool = False
    relay_connected: bool = False
    p2p_quic_enabled: bool = False
    p2p_endpoint_id: str | None = None
    p2p_direct_peers_count: int = 0
    room_total_shared_ram_gb: float = 0.0
    p2p_rtt_ms: float | None = None
    p2p_throughput_mbps: float | None = None
    media_stage_label: str | None = None
    media_stages: list[str] = Field(default_factory=list)
    compute_tier: Literal["cuda", "mps", "cpu"] | None = None
    active_p2p_transport: Literal[
        "solo",
        "lan_direct",
        "quic_direct",
        "quic_relay",
        "ws_relay",
        "tcp_direct",
    ] | None = None
    last_inference_telemetry: InferenceTelemetrySummary | None = None
    message: str = ""


# ==============================================================================
# OpenAI-Compatible API Schemas (/v1/models & /v1/chat/completions)
# ==============================================================================


class ChatMessage(BaseModel):
    """Single message entry in an OpenAI chat completions request."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]]


DEFAULT_CHAT_MAX_TOKENS: int = 2048
MAX_CHAT_MAX_TOKENS: int = 8192


class OpenAIChatCompletionRequest(BaseModel):
    """OpenAI-compatible request payload for POST /v1/chat/completions."""

    model: str = Field(..., min_length=1, description="Model identifier")
    messages: list[ChatMessage] = Field(..., min_length=1)
    stream: bool = Field(default=False, description="Enable OpenAI SSE token streaming")
    max_tokens: int | None = Field(default=DEFAULT_CHAT_MAX_TOKENS, ge=1, le=MAX_CHAT_MAX_TOKENS)
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)


class OpenAIImageGenerationRequest(BaseModel):
    """OpenAI-compatible request payload for POST /v1/images/generations."""

    model: str | None = Field(default=None, description="Model identifier")
    prompt: str = Field(..., min_length=1, max_length=8192)
    negative_prompt: str | None = Field(default=None, max_length=4096)
    n: int = Field(default=1, ge=1, le=4)
    size: str = Field(default="512x512")
    steps: int | None = Field(default=None, ge=1, le=100)
    guidance_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    response_format: Literal["url", "b64_json"] = Field(default="url")


class OpenAIVideoGenerationRequest(BaseModel):
    """Request payload for POST /v1/videos/generations."""

    model: str | None = Field(default=None, description="Model identifier")
    prompt: str = Field(..., min_length=1, max_length=8192)
    negative_prompt: str | None = Field(default=None, max_length=4096)
    image_url: str | None = Field(default=None, description="Optional starting frame data:image/* URL")
    size: str = Field(default="480x320")
    num_frames: int | None = Field(default=17, ge=5, le=81)
    steps: int | None = Field(default=None, ge=1, le=100)
    guidance_scale: float | None = Field(default=None, ge=0.0, le=30.0)


class OpenAIModelObject(BaseModel):
    """OpenAI-compatible model metadata entry."""

    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "shardai-p2p"


class OpenAIModelListResponse(BaseModel):
    """OpenAI-compatible response for GET /v1/models."""

    object: Literal["list"] = "list"
    data: list[OpenAIModelObject]
