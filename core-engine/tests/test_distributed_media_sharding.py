"""Tests for Universal Distributed Media Sharding (Mốc 1 -> 4).

Covers:
1. `PacketType.TENSOR_BUNDLE` wire framing (multi-tensor, BF16/LZ4, CRC32, size cap, IPv6,
   `origin_peer_id`, `is_response`, non-pickle safe serialization).
2. `MediaExecutionGraph` & `resolve_node_media_assignment` across 1/2/3/4 nodes
   (FLUX.1, Qwen-Image, Wan2.2, SDXL).
3. Real PyTorch forward equivalence for `ShardedDiTModule` and `ShardedTextEncoderModule`
   across 2 and 3 shards (output `torch.allclose` + reduced local parameter memory).
4. Live end-to-end TCP P2P distributed media generation via `LocalNodeRuntime`:
   - 2-node (`TextEncode -> Denoise+VAE`)
   - 3-node (`TextEncode -> Denoise -> VAE`)
   - 4-node (`TextEncode -> DiT-1 -> DiT-2 -> VAE`)
   - Backup failover on unreachable primary Denoise peer
   - Unauthorized peer rejection (`NACK_BYTE`)
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import struct
import tempfile
import uuid
from typing import Any

os.environ.setdefault("SHARDAI_OFFLINE_MODE", "true")

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from main import LocalNodeRuntime
from models.media_generator import GeneratedMediaArtifact
from models.media_graph import (
    MediaExecutionGraph,
    NodeMediaAssignment,
    build_media_execution_graph,
    resolve_node_media_assignment,
)
from models.media_sharding import (
    ShardedDiTModule,
    ShardedTextEncoderModule,
    load_safetensors_keys_lazily,
)
from p2p.serializer import (
    MAGIC_HEADER,
    MAX_UNCOMPRESSED_TENSOR_BYTES,
    PacketType,
    TENSOR_BUNDLE_HEADER_STRUCT,
    TensorBundleFrame,
    deserialize_tensor_bundle,
    serialize_tensor_bundle,
)
from p2p.transport import FRAME_LEN_STRUCT, NACK_BYTE
from shard_engine.schemas import (
    NetworkMode,
    NetworkStatus,
    NodeState,
    PeerNodeInfo,
    PeerRole,
)


# ---------------------------------------------------------------------------
# 1. TENSOR_BUNDLE wire framing tests
# ---------------------------------------------------------------------------


def test_tensor_bundle_roundtrip_bf16_lz4_ipv6_and_flags() -> None:
    """Serialize & deserialize multi-tensor bundles without pickle (BF16 + LZ4 + IPv6)."""
    req_id = str(uuid.uuid4())
    prompt_embeds = np.linspace(-2.5, 2.5, num=256, dtype=np.float32).reshape(1, 16, 16)
    mask = np.ones((1, 16), dtype=np.int64)
    timesteps = np.array([999.0, 500.0], dtype=np.float32)

    frame_bytes = serialize_tensor_bundle(
        request_id=req_id,
        stage_kind="text_encode_out",
        tensors={
            "prompt_embeds": prompt_embeds,
            "attention_mask": mask,
            "timesteps": timesteps,
        },
        origin_ip="2001:db8::42",
        origin_port=49155,
        current_layer=5,
        total_layers=32,
        step_index=2,
        total_steps=8,
        metadata={"prompt": "cyberpunk cat", "width": 512, "height": 512},
        origin_peer_id="peer-head-001",
        is_response=True,
        use_bfloat16_wire=True,
        force_compression=True,
    )

    assert frame_bytes[:4] == MAGIC_HEADER
    assert frame_bytes[4] == int(PacketType.TENSOR_BUNDLE)
    # Never rely on Python pickle opcodes anywhere in wire frames
    assert b"pickle" not in frame_bytes

    decoded: TensorBundleFrame = deserialize_tensor_bundle(frame_bytes)
    assert decoded.request_id == req_id
    assert decoded.stage_kind == "text_encode_out"
    assert decoded.origin_ip == "2001:db8::42"
    assert decoded.origin_port == 49155
    assert decoded.origin_peer_id == "peer-head-001"
    assert decoded.current_layer == 5
    assert decoded.total_layers == 32
    assert decoded.step_index == 2
    assert decoded.total_steps == 8
    assert decoded.is_response is True
    assert decoded.metadata["prompt"] == "cyberpunk cat"
    assert decoded.tensors["prompt_embeds"].shape == (1, 16, 16)
    assert np.allclose(decoded.tensors["prompt_embeds"], prompt_embeds, atol=2e-2)
    assert np.array_equal(decoded.tensors["attention_mask"], mask)
    assert np.allclose(decoded.tensors["timesteps"], timesteps, rtol=1e-2, atol=1e-2)


def test_tensor_bundle_rejects_corrupted_crc_and_oversized_payload() -> None:
    """CRC32 tampering and oversized tensor payloads must raise ValueError."""
    req_id = str(uuid.uuid4())
    frame_bytes = bytearray(
        serialize_tensor_bundle(
            request_id=req_id,
            stage_kind="vae_decode_in",
            tensors={"latents": np.ones((1, 4, 8, 8), dtype=np.float32)},
            origin_ip="127.0.0.1",
            origin_port=50000,
        )
    )
    frame_bytes[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        deserialize_tensor_bundle(bytes(frame_bytes))

    # Forge a header claiming >MAX_UNCOMPRESSED_TENSOR_BYTES without allocating 64MB
    valid = serialize_tensor_bundle(
        request_id=req_id,
        stage_kind="vae_decode_in",
        tensors={"x": np.array([1.0], dtype=np.float32)},
        origin_ip="127.0.0.1",
        origin_port=50000,
    )
    hdr = list(TENSOR_BUNDLE_HEADER_STRUCT.unpack(valid[: TENSOR_BUNDLE_HEADER_STRUCT.size]))
    hdr[11] = MAX_UNCOMPRESSED_TENSOR_BYTES + 4  # uncompressed_blob_len
    forged = TENSOR_BUNDLE_HEADER_STRUCT.pack(*hdr) + valid[TENSOR_BUNDLE_HEADER_STRUCT.size :]
    with pytest.raises(ValueError, match="Invalid TensorBundle blob length"):
        deserialize_tensor_bundle(forged)


# ---------------------------------------------------------------------------
# 2. Execution Graph & Stage Planner across 1..4 heterogeneous nodes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_id,expected_kind",
    [
        ("black-forest-labs/FLUX.1-dev", "image"),
        ("Qwen/Qwen-Image-2512", "image"),
        ("Wan-AI/Wan2.2-T2V-14B", "video"),
        ("stabilityai/stable-diffusion-xl-base-1.0", "image"),
    ],
)
def test_media_execution_graph_partitioning_across_1_to_4_nodes(
    model_id: str,
    expected_kind: str,
) -> None:
    """Partitioning [0..total-1] across 1, 2, 3, and 4 nodes covers all stages & blocks cleanly."""
    graph: MediaExecutionGraph = build_media_execution_graph(model_id)
    assert graph.media_kind == expected_kind
    assert graph.total_layers >= 3
    denoise_seg = next(s for s in graph.segments if s.stage_kind == "denoise")

    # 1 node (Solo Full)
    solo = resolve_node_media_assignment(graph, 0, graph.total_layers - 1)
    assert solo.is_solo_full is True
    assert solo.owns_text_encode and solo.owns_denoise and solo.owns_vae_decode

    # 2, 3, and 4 equal contiguous partitions
    for n_nodes in (2, 3, 4):
        step = max(1, graph.total_layers // n_nodes)
        bounds: list[tuple[int, int]] = []
        cur = 0
        for idx in range(n_nodes):
            end = graph.total_layers - 1 if idx == n_nodes - 1 else min(graph.total_layers - 1, cur + step - 1)
            bounds.append((cur, end))
            cur = end + 1

        assignments = [resolve_node_media_assignment(graph, s, e) for s, e in bounds]
        assert assignments[0].owns_text_encode is True
        assert assignments[-1].owns_vae_decode is True
        assert all(not a.is_solo_full for a in assignments)

        covered_blocks: list[int] = []
        for a in assignments:
            if a.denoise_block_range is not None:
                b0, b1 = a.denoise_block_range
                covered_blocks.extend(range(b0, b1 + 1))
        if denoise_seg.total_blocks > 0:
            assert covered_blocks == list(range(denoise_seg.total_blocks))


# ---------------------------------------------------------------------------
# 3. PyTorch Forward Equivalence for ShardedDiT & ShardedTextEncoder
# ---------------------------------------------------------------------------


class _MiniDiTBlock(nn.Module):
    def __init__(self, dim: int, dual_stream: bool = False) -> None:
        super().__init__()
        self.dual_stream = dual_stream
        self.h_proj = nn.Linear(dim, dim)
        self.h_act = nn.SiLU()
        if dual_stream:
            self.e_proj = nn.Linear(dim, dim)
            self.e_act = nn.Tanh()

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        image_rotary_emb: Any | None = None,
    ) -> Any:
        h = hidden_states + self.h_act(self.h_proj(hidden_states))
        if temb is not None:
            h = h + 0.05 * temb.unsqueeze(1)
        if self.dual_stream and encoder_hidden_states is not None:
            e = encoder_hidden_states + self.e_act(self.e_proj(encoder_hidden_states))
            return e, h  # diffusers dual-stream convention: (encoder_hidden_states, hidden_states)
        return h


class _MiniFluxLikeDiT(nn.Module):
    def __init__(self, in_dim: int = 8, dim: int = 16, n_dual: int = 3, n_single: int = 3) -> None:
        super().__init__()
        self.x_embedder = nn.Linear(in_dim, dim)
        self.context_embedder = nn.Linear(in_dim, dim)
        self.time_embed = nn.Sequential(nn.Linear(1, dim), nn.SiLU())
        self.transformer_blocks = nn.ModuleList([_MiniDiTBlock(dim, dual_stream=True) for _ in range(n_dual)])
        self.single_transformer_blocks = nn.ModuleList([_MiniDiTBlock(dim, dual_stream=False) for _ in range(n_single)])
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, in_dim)


def _clone_module_state(model: nn.Module) -> nn.Module:
    import copy

    cloned = copy.deepcopy(model)
    cloned.eval()
    return cloned


@pytest.mark.parametrize("n_shards", [2, 3])
def test_sharded_dit_forward_equivalence_and_param_reduction(n_shards: int) -> None:
    """Splitting a Flux-like DiT into 2 or 3 shards matches full unsharded forward numerically."""
    torch.manual_seed(42)
    full = _MiniFluxLikeDiT(in_dim=8, dim=16, n_dual=3, n_single=3).eval()
    total_params = sum(p.numel() for p in full.parameters())

    full_runner = ShardedDiTModule.slice_in_place(
        _clone_module_state(full),
        block_start=0,
        block_end=5,
        is_first=True,
        is_last=True,
    )

    ranges = [(0, 2), (3, 5)] if n_shards == 2 else [(0, 1), (2, 3), (4, 5)]
    shards = [
        ShardedDiTModule.slice_in_place(
            _clone_module_state(full),
            block_start=b0,
            block_end=b1,
            is_first=(idx == 0),
            is_last=(idx == len(ranges) - 1),
        )
        for idx, (b0, b1) in enumerate(ranges)
    ]

    # Every shard holds strictly fewer weights than the unsharded backbone
    for shard in shards:
        shard_params = sum(p.numel() for p in shard.parameters())
        assert shard_params < total_params

    inputs = {
        "hidden_states": torch.randn(2, 6, 8),
        "encoder_hidden_states": torch.randn(2, 5, 8),
        "timestep": torch.tensor([[0.4], [0.7]], dtype=torch.float32),
    }

    with torch.inference_mode():
        ref_out = full_runner.forward_shard(inputs)["noise_pred"]
        cur: dict[str, torch.Tensor] = inputs
        for shard in shards:
            cur = shard.forward_shard(cur)
        assert "noise_pred" in cur
        assert torch.allclose(cur["noise_pred"], ref_out, atol=1e-5)


class _MiniEncoderLayer(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.ff = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        out = hidden_states + self.ff(hidden_states)
        if attention_mask is not None:
            out = out * attention_mask.unsqueeze(-1).to(out.dtype)
        return out


class _MiniT5LikeEncoder(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, n_layers: int = 4) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.embed_tokens = nn.Embedding(vocab, dim)
        self.encoder.block = nn.ModuleList([_MiniEncoderLayer(dim) for _ in range(n_layers)])
        self.encoder.final_layer_norm = nn.LayerNorm(dim)


def test_sharded_text_encoder_equivalence_and_lazy_safetensors(tmp_path: Path) -> None:
    """2-shard T5-like encoder matches unsharded output & lazy safetensors loader filters keys."""
    torch.manual_seed(7)
    full = _MiniT5LikeEncoder(vocab=32, dim=16, n_layers=4).eval()
    ref_shard = ShardedTextEncoderModule.slice_in_place(
        _clone_module_state(full), layer_start=0, layer_end=3, is_first=True, is_last=True
    )
    shard0 = ShardedTextEncoderModule.slice_in_place(
        _clone_module_state(full), layer_start=0, layer_end=1, is_first=True, is_last=False
    )
    shard1 = ShardedTextEncoderModule.slice_in_place(
        _clone_module_state(full), layer_start=2, layer_end=3, is_first=False, is_last=True
    )
    assert sum(p.numel() for p in shard1.parameters()) < sum(p.numel() for p in full.parameters())

    in_ids = torch.randint(0, 32, (1, 6))
    attn = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.float32)
    with torch.inference_mode():
        ref = ref_shard.forward_shard({"input_ids": in_ids, "attention_mask": attn})["prompt_embeds"]
        mid = shard0.forward_shard({"input_ids": in_ids, "attention_mask": attn})
        out = shard1.forward_shard(mid)["prompt_embeds"]
        assert torch.allclose(out, ref, atol=1e-5)

    # Selective safetensors load helper
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    sf_path = tmp_path / "weights.safetensors"
    save_file({"a": torch.ones(2, 2), "b": torch.zeros(3, 3), "c": torch.eye(2)}, str(sf_path))
    subset = load_safetensors_keys_lazily([sf_path], {"a", "c"})
    assert set(subset.keys()) == {"a", "c"}
    assert torch.equal(subset["a"], torch.ones(2, 2))


# ---------------------------------------------------------------------------
# 4. Live TCP P2P End-to-End Distributed Media Tests (2, 3, 4 nodes, failover, auth)
# ---------------------------------------------------------------------------


class _SyntheticDistributedMediaRunner:
    """Minimal stage-aware media runner verifying multi-node P2P routing without multi-GB weights."""

    def __init__(
        self,
        *,
        model_id: str,
        shard_start: int,
        shard_end: int,
        total_layers: int,
        out_dir: Path,
        fail_on_denoise: bool = False,
    ) -> None:
        self.model_id = model_id
        self.shard_layer_start = shard_start
        self.shard_layer_end = shard_end
        self.total_layers = total_layers
        self.is_head_node = shard_start == 0
        self.is_media_model = True
        self.media_kind = "image"
        self.has_native_llama = False
        self.supports_pipeline_sharding = True
        self.supports_sharded_vision = False
        self.mmproj_path = None
        self.is_real_model = True
        self._out_dir = out_dir
        self._fail_on_denoise = fail_on_denoise

        graph = build_media_execution_graph(model_id, total_layers_hint=total_layers)
        assignment: NodeMediaAssignment = resolve_node_media_assignment(graph, shard_start, shard_end)
        self.media_assignment = assignment
        self.media_stages = list(assignment.stages)
        self.media_stage_label = assignment.display_label

    def run_media_text_encode(self, **kwargs: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        prompt_embeds = np.full((1, 4, 8), 0.5, dtype=np.float32)
        return (
            {"prompt_embeds": prompt_embeds},
            {
                "prompt": kwargs.get("prompt", "test"),
                "width": kwargs.get("width") or 64,
                "height": kwargs.get("height") or 64,
                "steps": kwargs.get("num_inference_steps") or 2,
            },
        )

    def run_media_denoise(
        self,
        conditioning_tensors: dict[str, np.ndarray],
        metadata: dict[str, Any],
        *,
        remote_block_hop: Any | None = None,
        stop_event: Any | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if self._fail_on_denoise:
            raise RuntimeError("Simulated primary Denoise node crash")
        prompt_embeds = np.asarray(conditioning_tensors["prompt_embeds"], dtype=np.float32)
        latents = np.zeros((1, 4, 8, 8), dtype=np.float32) + float(prompt_embeds.mean())
        steps = int(metadata.get("steps") or 2)
        for step_idx in range(steps):
            if remote_block_hop is not None:
                hop_out = remote_block_hop(
                    {"hidden_states": latents + 0.1},
                    metadata,
                    step_idx,
                    steps,
                )
                latents = np.asarray(hop_out["noise_pred"], dtype=np.float32)
            else:
                latents = latents + 0.25
        return {"latents": latents}, dict(metadata)

    def run_media_dit_shard(
        self,
        tensors: dict[str, np.ndarray],
        metadata: dict[str, Any],
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        arr = np.asarray(tensors["hidden_states"], dtype=np.float32) + 0.2
        denoise_seg = next(
            (s for s in self.media_assignment.graph.segments if s.stage_kind == "denoise"),
            None,
        )
        is_last_dit = (
            self.media_assignment.denoise_block_range is not None
            and denoise_seg is not None
            and self.media_assignment.denoise_block_range[1] >= denoise_seg.total_blocks - 1
        )
        key = "noise_pred" if is_last_dit else "hidden_states"
        return {key: arr}, dict(metadata)

    def run_media_vae_decode(
        self,
        latent_tensors: dict[str, np.ndarray],
        metadata: dict[str, Any],
    ) -> GeneratedMediaArtifact:
        latents = np.asarray(latent_tensors["latents"], dtype=np.float32)
        val = int(max(10, min(250, abs(float(latents.mean())) * 100)))
        w = int(metadata.get("width") or 64)
        h = int(metadata.get("height") or 64)
        self._out_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._out_dir / f"vae_{uuid.uuid4().hex[:12]}.png"
        Image.new("RGB", (w, h), color=(val, 128, 200)).save(out_path, format="PNG")
        return GeneratedMediaArtifact(
            media_id=out_path.stem,
            filename=out_path.name,
            media_kind="image",
            mime_type="image/png",
            file_path=out_path,
            width=w,
            height=h,
            num_frames=1,
        )

    def release(self) -> None:
        return None


async def _stop_runtime_node(rt: LocalNodeRuntime) -> None:
    await rt.stop_p2p_listener()
    await rt.cleanup_proxy_state()


async def _start_runtime_node(
    *,
    node_id: str,
    model_id: str,
    shard_start: int,
    shard_end: int,
    total_layers: int,
    out_dir: Path,
    role: PeerRole = PeerRole.PRIMARY,
    fail_on_denoise: bool = False,
) -> LocalNodeRuntime:
    rt = LocalNodeRuntime()
    rt.state = NodeState.RUNNING
    rt.node_id = node_id
    rt.model_id = model_id
    rt.role = role
    rt.shard_layer_start = shard_start
    rt.shard_layer_end = shard_end
    rt.total_layers = total_layers
    rt.n_layers = shard_end - shard_start + 1
    rt.network_status = NetworkStatus.LAN_ONLY
    rt.model_runner = _SyntheticDistributedMediaRunner(  # type: ignore[assignment]
        model_id=model_id,
        shard_start=shard_start,
        shard_end=shard_end,
        total_layers=total_layers,
        out_dir=out_dir,
        fail_on_denoise=fail_on_denoise,
    )
    bound_port = await rt.start_p2p_listener(0, network_mode=NetworkMode.LAN)
    rt.p2p_listen_port = bound_port
    return rt


def _wire_cluster_peers(nodes: list[LocalNodeRuntime]) -> None:
    infos = [
        PeerNodeInfo(
            peer_id=str(n.node_id),
            ip_address="127.0.0.1",
            port=int(n.p2p_listen_port),
            shard_layer_start=n.shard_layer_start,
            shard_layer_end=n.shard_layer_end,
            role=n.role,
            available_vram_mb=4096,
        )
        for n in nodes
    ]
    for node in nodes:
        node.peers = [p for p in infos if p.peer_id != node.node_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "topology",
    [
        # 2-node: Head [TextEncode] -> Worker [Denoise+VAE]
        [(0, 5), (6, 31)],
        # 3-node: Head [TextEncode] -> Worker1 [Denoise] -> Worker2 [VAE]
        [(0, 5), (6, 25), (26, 31)],
        # 4-node aligned with FLUX.1-dev stages: [TextEncode (0..17)] -> [DiT-1 (18..23)] -> [DiT-2 (24..30)] -> [VAE (31..31)]
        [(0, 17), (18, 23), (24, 30), (31, 31)],
    ],
)
async def test_live_tcp_distributed_media_2_3_and_4_nodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    topology: list[tuple[int, int]],
) -> None:
    """End-to-end multi-node TCP P2P media generation across 2, 3, and 4 heterogeneous nodes."""
    monkeypatch.setenv("SHARDAI_MEDIA_DIR", str(tmp_path / "head_media"))
    model_id = "black-forest-labs/FLUX.1-dev"
    total_layers = 32
    nodes: list[LocalNodeRuntime] = []
    try:
        for idx, (s, e) in enumerate(topology):
            nodes.append(
                await _start_runtime_node(
                    node_id=f"node-{idx}",
                    model_id=model_id,
                    shard_start=s,
                    shard_end=e,
                    total_layers=total_layers,
                    out_dir=tmp_path / f"node_{idx}_media",
                )
            )
        _wire_cluster_peers(nodes)

        head = nodes[0]
        status_resp = head.to_status_response()
        assert status_resp.media_stage_label is not None
        assert status_resp.media_stage_label.startswith("Text Encoder")
        assert status_resp.media_stages == ["text_encode"]
        assert status_resp.compute_tier in {"cuda", "mps", "cpu"}

        req_id = str(uuid.uuid4())
        artifact = await head._execute_distributed_media_generation(
            request_id=req_id,
            prompt="a studio photo of a distributed swarm",
            width=64,
            height=64,
            num_inference_steps=2,
        )
        assert artifact.media_kind == "image"
        assert artifact.width == 64
        assert artifact.height == 64
        assert artifact.file_path.is_file()
        assert artifact.file_path.stat().st_size > 0
    finally:
        for n in nodes:
            await _stop_runtime_node(n)


@pytest.mark.asyncio
async def test_live_tcp_distributed_media_backup_failover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If Primary Denoise peer is unreachable, Head automatically fails over to Backup peer."""
    monkeypatch.setenv("SHARDAI_MEDIA_DIR", str(tmp_path / "head_media"))
    model_id = "black-forest-labs/FLUX.1-dev"
    total_layers = 32
    head = await _start_runtime_node(
        node_id="head-0",
        model_id=model_id,
        shard_start=0,
        shard_end=5,
        total_layers=total_layers,
        out_dir=tmp_path / "head_out",
    )
    backup_worker = await _start_runtime_node(
        node_id="backup-denoise-vae",
        model_id=model_id,
        shard_start=6,
        shard_end=31,
        total_layers=total_layers,
        out_dir=tmp_path / "backup_out",
        role=PeerRole.BACKUP,
    )
    # Grab an unused closed port so Primary peer connection refuses immediately
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        dead_port = int(s.getsockname()[1])

    try:
        head.peers = [
            PeerNodeInfo(
                peer_id="dead-primary-denoise-vae",
                ip_address="127.0.0.1",
                port=dead_port,
                shard_layer_start=6,
                shard_layer_end=31,
                role=PeerRole.PRIMARY,
                available_vram_mb=8192,
            ),
            PeerNodeInfo(
                peer_id="backup-denoise-vae",
                ip_address="127.0.0.1",
                port=int(backup_worker.p2p_listen_port),
                shard_layer_start=6,
                shard_layer_end=31,
                role=PeerRole.BACKUP,
                available_vram_mb=4096,
            ),
        ]
        backup_worker.peers = [
            PeerNodeInfo(
                peer_id="head-0",
                ip_address="127.0.0.1",
                port=int(head.p2p_listen_port),
                shard_layer_start=0,
                shard_layer_end=5,
                role=PeerRole.PRIMARY,
                available_vram_mb=4096,
            )
        ]

        artifact = await head._execute_distributed_media_generation(
            request_id=str(uuid.uuid4()),
            prompt="failover resilience test",
            width=48,
            height=48,
            num_inference_steps=2,
        )
        assert artifact.file_path.is_file()
        assert artifact.width == 48 and artifact.height == 48
    finally:
        await _stop_runtime_node(head)
        await _stop_runtime_node(backup_worker)


@pytest.mark.asyncio
async def test_tensor_bundle_rejects_unauthorized_peer_with_nack(tmp_path: Path) -> None:
    """Incoming TENSOR_BUNDLE from an unregistered peer must return NACK_BYTE and not execute."""
    worker = await _start_runtime_node(
        node_id="worker-secure",
        model_id="black-forest-labs/FLUX.1-dev",
        shard_start=6,
        shard_end=31,
        total_layers=32,
        out_dir=tmp_path / "secure_worker",
    )
    try:
        # Note worker.peers is empty (rogue peer is NOT registered)
        rogue_frame = serialize_tensor_bundle(
            request_id=str(uuid.uuid4()),
            stage_kind="text_encode_out",
            tensors={"prompt_embeds": np.ones((1, 4, 8), dtype=np.float32)},
            origin_ip="127.0.0.1",
            origin_port=59999,
            origin_peer_id="rogue-peer",
        )
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", int(worker.p2p_listen_port)
        )
        try:
            writer.write(FRAME_LEN_STRUCT.pack(len(rogue_frame)) + rogue_frame)
            await writer.drain()
            reply = await asyncio.wait_for(reader.readexactly(1), timeout=3.0)
            assert reply == NACK_BYTE
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await _stop_runtime_node(worker)
