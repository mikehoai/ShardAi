"""Universal Execution Graph & Hardware-Aware Stage Planner for Distributed Media Models.

Maps any Diffusion / DiT Image or Video model (`model_index.json` or `.gguf`) onto
ShardAi's contiguous virtual layer space `0 .. total_layers - 1`:

    [text_encode (0..T-1)] -> [denoise (T..T+B-1)] -> [vae_decode (T+B..Total-1)]

This allows any 1..N heterogeneous peers (any OS, GPU/CPU mix, RAM slider, LAN/Cloud)
to share RAM across components and DiT blocks without changing tracker or LAN discovery
contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Literal

MediaStageKind = Literal["text_encode", "denoise", "vae_decode"]
ComputeTier = Literal["cuda", "mps", "cpu"]

_DEFAULT_VIRTUAL_TOTAL_LAYERS: int = 32


@dataclass(frozen=True, slots=True)
class MediaStageSegment:
    """One contiguous stage or block range inside a Diffusion/DiT pipeline."""

    stage_kind: MediaStageKind
    component_names: tuple[str, ...]
    layer_start: int
    layer_end: int
    block_start: int
    block_end: int
    total_blocks: int
    estimated_ram_gb: float


@dataclass(frozen=True, slots=True)
class MediaExecutionGraph:
    """Complete resource & stage execution graph for a Diffusion/DiT model."""

    model_id: str
    media_kind: Literal["image", "video"]
    family: str
    total_layers: int
    total_estimated_ram_gb: float
    segments: tuple[MediaStageSegment, ...]
    supports_block_sharding: bool


@dataclass(frozen=True, slots=True)
class NodeMediaAssignment:
    """Resolved local responsibilities for a single peer hosting `[shard_layer_start..end]`."""

    graph: MediaExecutionGraph
    shard_layer_start: int
    shard_layer_end: int
    stages: tuple[MediaStageKind, ...]
    is_solo_full: bool
    denoise_block_range: tuple[int, int] | None
    text_encoder_layer_range: tuple[int, int] | None
    display_label: str

    @property
    def owns_text_encode(self) -> bool:
        return "text_encode" in self.stages

    @property
    def owns_denoise(self) -> bool:
        return "denoise" in self.stages

    @property
    def owns_vae_decode(self) -> bool:
        return "vae_decode" in self.stages


@dataclass(frozen=True, slots=True)
class _FamilyResourceProfile:
    media_kind: Literal["image", "video"]
    te_ram_gb: float
    denoise_ram_gb: float
    vae_ram_gb: float
    te_layers: int
    denoise_blocks: int
    supports_block_sharding: bool
    te_components: tuple[str, ...] = (
        "tokenizer",
        "text_encoder",
        "tokenizer_2",
        "text_encoder_2",
        "processor",
    )
    denoise_components: tuple[str, ...] = ("scheduler", "transformer", "unet")
    vae_components: tuple[str, ...] = ("vae", "image_processor")


_FAMILY_PROFILES: dict[str, _FamilyResourceProfile] = {
    "flux": _FamilyResourceProfile("image", 10.0, 7.5, 0.4, 24, 57, True),
    "flux2": _FamilyResourceProfile("image", 4.0, 4.2, 0.4, 24, 32, True),
    "flux3": _FamilyResourceProfile("image", 4.5, 6.0, 0.4, 24, 32, True),
    "qwen_image": _FamilyResourceProfile("image", 8.0, 12.0, 0.5, 28, 60, True),
    "qwen_image_21": _FamilyResourceProfile("image", 8.0, 12.0, 0.5, 28, 60, True),
    "sd3": _FamilyResourceProfile("image", 5.0, 4.5, 0.4, 24, 24, True),
    "z_image": _FamilyResourceProfile("image", 4.0, 5.0, 0.4, 24, 30, True),
    "wan": _FamilyResourceProfile("video", 6.0, 6.0, 0.8, 24, 30, True),
    "cogvideox": _FamilyResourceProfile("video", 5.0, 5.5, 0.8, 24, 30, True),
    "ltxv": _FamilyResourceProfile("video", 4.5, 4.0, 0.6, 24, 28, True),
    "ltx": _FamilyResourceProfile("video", 4.5, 4.0, 0.6, 24, 28, True),
    "ltx2": _FamilyResourceProfile("video", 6.0, 8.0, 0.8, 24, 48, True),
    "hunyuan-video": _FamilyResourceProfile("video", 8.0, 14.0, 0.8, 28, 60, True),
    "mochi": _FamilyResourceProfile("video", 6.0, 10.0, 0.6, 24, 48, True),
    "sdxl": _FamilyResourceProfile("image", 1.5, 5.0, 0.4, 12, 0, False),
    "sd1": _FamilyResourceProfile("image", 0.5, 1.7, 0.3, 12, 0, False),
    "generic_dit": _FamilyResourceProfile("image", 4.0, 6.0, 0.5, 24, 32, True),
}


def detect_local_compute_tier() -> tuple[ComputeTier, float]:
    """Safely inspect local accelerator tier (`'cuda'`, `'mps'`, or `'cpu'`) and VRAM (GB)."""
    forced = os.getenv("SHARDAI_TORCH_DEVICE", "auto").strip().lower()
    if forced == "cpu":
        return "cpu", 0.0
    try:
        import torch  # type: ignore[import-not-found]

        if forced in ("cuda", "auto") and torch.cuda.is_available():
            try:
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(float(props.total_memory) / float(1024**3), 2)
            except Exception:
                vram_gb = 0.0
            return "cuda", max(0.0, vram_gb)
        if (
            forced in ("mps", "auto")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return "mps", 0.0
    except Exception:
        pass
    return "cpu", 0.0


def _infer_family_from_identifier(
    model_id: str,
    model_path: Path | None = None,
) -> tuple[str, Literal["image", "video"]]:
    """Infer Diffusion/DiT family and media kind from `model_id` and optional `model_path`."""
    combined = f"{model_id} {model_path.name if model_path else ''}".lower()

    if model_path is not None and model_path.is_file() and model_path.suffix.lower() == ".gguf":
        try:
            from models.gguf_shard_loader import read_gguf_header_and_tensors

            idx = read_gguf_header_and_tensors(model_path)
            arch = str(idx.metadata.get("general.architecture") or "").strip().lower()
            tensor_keys = list(idx.tensors.keys())
            if any("txt_in.text_norm." in k for k in tensor_keys):
                return "qwen_image_21", "image"
            if any("img_mlp.net." in k for k in tensor_keys):
                return "qwen_image", "image"
            if arch in _FAMILY_PROFILES:
                prof = _FAMILY_PROFILES[arch]
                return arch, prof.media_kind
        except Exception:
            pass

    if "flux.2" in combined or "flux-2" in combined or "flux2" in combined:
        return "flux2", "image"
    if "flux.3" in combined or "flux-3" in combined or "flux3" in combined:
        return "flux3", "image"
    if "flux" in combined:
        return "flux", "image"
    if "qwen-image-2.1" in combined or "qwen_image_2.1" in combined or "qwenimage21" in combined:
        return "qwen_image_21", "image"
    if "qwen-image" in combined or "qwen_image" in combined:
        return "qwen_image", "image"
    if "z-image" in combined or "z_image" in combined:
        return "z_image", "image"
    if "sd3" in combined or "sd-3" in combined:
        return "sd3", "image"
    if "sdxl" in combined or "sd-xl" in combined:
        return "sdxl", "image"
    if "sd1" in combined or "v1-5" in combined or "stable-diffusion" in combined:
        return "sd1", "image"
    if "wan" in combined:
        return "wan", "video"
    if "cogvideo" in combined:
        return "cogvideox", "video"
    if "ltx-2" in combined or "ltx2" in combined:
        return "ltx2", "video"
    if "ltx" in combined:
        return "ltxv", "video"
    if "hunyuan" in combined:
        return "hunyuan-video", "video"
    if "mochi" in combined:
        return "mochi", "video"

    video_tokens = ("video", "t2v", "i2v", "ti2v", "animatediff")
    if any(tok in combined for tok in video_tokens):
        return "generic_dit", "video"
    return "generic_dit", "image"


def _inspect_local_component_overrides(
    model_path: Path | None,
    profile: _FamilyResourceProfile,
) -> tuple[float, float, float, int, int, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Refine RAM/block estimates when local `model_index.json` or `.gguf` exists on disk."""
    te_ram = profile.te_ram_gb
    denoise_ram = profile.denoise_ram_gb
    vae_ram = profile.vae_ram_gb
    te_layers = profile.te_layers
    denoise_blocks = profile.denoise_blocks
    te_comps = profile.te_components
    denoise_comps = profile.denoise_components
    vae_comps = profile.vae_components

    if model_path is None:
        return (
            te_ram,
            denoise_ram,
            vae_ram,
            te_layers,
            denoise_blocks,
            te_comps,
            denoise_comps,
            vae_comps,
        )

    if model_path.is_file() and model_path.suffix.lower() == ".gguf":
        size_bytes = model_path.stat().st_size
        if size_bytes > 1_048_576:
            denoise_ram = max(1.0, round((size_bytes / float(1024**3)) * 1.15, 2))
    elif model_path.is_dir() and (model_path / "model_index.json").is_file():
        try:
            idx = json.loads((model_path / "model_index.json").read_text(encoding="utf-8"))
            if isinstance(idx, dict):
                present_te = tuple(
                    k
                    for k in ("tokenizer", "text_encoder", "tokenizer_2", "text_encoder_2", "processor")
                    if k in idx and idx[k] is not None
                )
                if present_te:
                    te_comps = present_te
                present_dn = tuple(
                    k
                    for k in ("scheduler", "transformer", "unet")
                    if k in idx and idx[k] is not None
                )
                if present_dn:
                    denoise_comps = present_dn
                if "unet" in idx and "transformer" not in idx:
                    denoise_blocks = 0
            cfg_path = model_path / "transformer" / "config.json"
            if cfg_path.is_file():
                tcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                n_dual = int(tcfg.get("num_layers") or tcfg.get("n_layers") or 0)
                n_single = int(tcfg.get("num_single_layers") or 0)
                if n_dual + n_single > 0:
                    denoise_blocks = n_dual + n_single
        except Exception:
            pass

    return (
        te_ram,
        denoise_ram,
        vae_ram,
        te_layers,
        denoise_blocks,
        te_comps,
        denoise_comps,
        vae_comps,
    )


def _allocate_stage_layer_counts(
    total_layers: int,
    te_ram: float,
    denoise_ram: float,
    vae_ram: float,
) -> tuple[int, int, int]:
    """Split `total_layers >= 3` across `(te_layers, denoise_layers, vae_layers)` by RAM weight."""
    safe_total = max(3, int(total_layers))
    vae_layers = max(1, min(safe_total - 2, round((vae_ram / max(0.1, te_ram + denoise_ram + vae_ram)) * safe_total)))
    # Ensure text_encode and denoise both get >= 1 virtual layer.
    remaining = safe_total - vae_layers
    te_share = te_ram / max(0.1, te_ram + denoise_ram)
    te_layers = max(1, min(remaining - 1, round(te_share * remaining)))
    denoise_layers = max(1, remaining - te_layers)
    return te_layers, denoise_layers, vae_layers


def build_media_execution_graph(
    model_id: str,
    model_path: str | Path | None = None,
    total_layers_hint: int | None = None,
) -> MediaExecutionGraph:
    """Build the distributed execution graph mapping stages & DiT blocks to `0..total_layers-1`."""
    resolved_path = Path(model_path) if model_path is not None else None
    family, media_kind = _infer_family_from_identifier(model_id, resolved_path)
    profile = _FAMILY_PROFILES.get(family, _FAMILY_PROFILES["generic_dit"])
    if media_kind != profile.media_kind and family == "generic_dit":
        effective_kind: Literal["image", "video"] = media_kind
    else:
        effective_kind = profile.media_kind

    (
        te_ram,
        denoise_ram,
        vae_ram,
        te_layers_count,
        denoise_blocks,
        te_comps,
        denoise_comps,
        vae_comps,
    ) = _inspect_local_component_overrides(resolved_path, profile)

    total_layers = max(
        3,
        int(total_layers_hint)
        if total_layers_hint is not None and int(total_layers_hint) >= 3
        else _DEFAULT_VIRTUAL_TOTAL_LAYERS,
    )
    te_span, dn_span, vae_span = _allocate_stage_layer_counts(
        total_layers=total_layers,
        te_ram=te_ram,
        denoise_ram=denoise_ram,
        vae_ram=vae_ram,
    )

    te_start, te_end = 0, te_span - 1
    dn_start, dn_end = te_end + 1, te_end + dn_span
    vae_start, vae_end = dn_end + 1, total_layers - 1

    supports_block_sharding = bool(profile.supports_block_sharding and denoise_blocks > 0)
    segments = (
        MediaStageSegment(
            stage_kind="text_encode",
            component_names=te_comps,
            layer_start=te_start,
            layer_end=te_end,
            block_start=0,
            block_end=max(0, te_layers_count - 1),
            total_blocks=te_layers_count,
            estimated_ram_gb=round(te_ram, 2),
        ),
        MediaStageSegment(
            stage_kind="denoise",
            component_names=denoise_comps,
            layer_start=dn_start,
            layer_end=dn_end,
            block_start=0,
            block_end=max(0, denoise_blocks - 1),
            total_blocks=denoise_blocks,
            estimated_ram_gb=round(denoise_ram, 2),
        ),
        MediaStageSegment(
            stage_kind="vae_decode",
            component_names=vae_comps,
            layer_start=vae_start,
            layer_end=vae_end,
            block_start=0,
            block_end=0,
            total_blocks=1,
            estimated_ram_gb=round(vae_ram, 2),
        ),
    )

    total_ram = round(te_ram + denoise_ram + vae_ram, 2)
    return MediaExecutionGraph(
        model_id=model_id,
        media_kind=effective_kind,
        family=family,
        total_layers=total_layers,
        total_estimated_ram_gb=total_ram,
        segments=segments,
        supports_block_sharding=supports_block_sharding,
    )


def _proportional_block_slice(
    ov_start: int,
    ov_end: int,
    seg_start: int,
    seg_end: int,
    total_blocks: int,
) -> tuple[int, int] | None:
    """Partition `0..total_blocks-1` deterministically without gaps or overlaps across layers."""
    if total_blocks <= 0:
        return None
    seg_span = max(1, seg_end - seg_start + 1)
    if ov_start <= seg_start and ov_end >= seg_end:
        return 0, total_blocks - 1

    k0 = max(0, ov_start - seg_start)
    k1 = max(k0 + 1, min(seg_span, (ov_end - seg_start) + 1))

    if total_blocks >= seg_span:
        blk_start = (k0 * total_blocks) // seg_span
        blk_end = ((k1 * total_blocks) // seg_span) - 1
        if k1 >= seg_span:
            blk_end = total_blocks - 1
        blk_end = max(blk_start, min(total_blocks - 1, blk_end))
        return blk_start, blk_end

    blk_start = min(total_blocks - 1, (k0 * total_blocks) // seg_span)
    blk_end = max(
        blk_start,
        min(total_blocks - 1, ((k1 * total_blocks + seg_span - 1) // seg_span) - 1),
    )
    return blk_start, blk_end


def _format_assignment_label(
    *,
    is_solo_full: bool,
    stages: tuple[MediaStageKind, ...],
    denoise_block_range: tuple[int, int] | None,
    denoise_total_blocks: int,
    text_encoder_layer_range: tuple[int, int] | None,
    te_total_layers: int,
) -> str:
    """Build a concise human-readable label describing the node's Diffusion responsibility."""
    if is_solo_full:
        return "Full Pipeline"

    parts: list[str] = []
    if "text_encode" in stages:
        if (
            text_encoder_layer_range is not None
            and (
                text_encoder_layer_range[0] > 0
                or text_encoder_layer_range[1] < te_total_layers - 1
            )
        ):
            parts.append(
                f"Text Encoder ({text_encoder_layer_range[0]}..{text_encoder_layer_range[1]})"
            )
        else:
            parts.append("Text Encoder")

    if "denoise" in stages:
        if (
            denoise_block_range is not None
            and denoise_total_blocks > 0
            and (
                denoise_block_range[0] > 0
                or denoise_block_range[1] < denoise_total_blocks - 1
            )
        ):
            parts.append(
                f"DiT Blocks {denoise_block_range[0]}..{denoise_block_range[1]}"
            )
        else:
            parts.append("Denoiser")

    if "vae_decode" in stages:
        parts.append("VAE Decoder")

    return " + ".join(parts) if parts else "Worker Node"


def resolve_node_media_assignment(
    graph: MediaExecutionGraph,
    shard_layer_start: int,
    shard_layer_end: int,
) -> NodeMediaAssignment:
    """Map `[shard_layer_start .. shard_layer_end]` onto active media stages & block slices."""
    clamped_start = max(0, min(graph.total_layers - 1, int(shard_layer_start)))
    clamped_end = max(clamped_start, min(graph.total_layers - 1, int(shard_layer_end)))

    is_solo_full = clamped_start == 0 and clamped_end >= (graph.total_layers - 1)
    owned_stages: list[MediaStageKind] = []
    denoise_block_range: tuple[int, int] | None = None
    text_encoder_layer_range: tuple[int, int] | None = None
    denoise_total_blocks = 0
    te_total_layers = 0

    for seg in graph.segments:
        if clamped_end < seg.layer_start or clamped_start > seg.layer_end:
            continue
        owned_stages.append(seg.stage_kind)
        ov_start = max(clamped_start, seg.layer_start)
        ov_end = min(clamped_end, seg.layer_end)
        if seg.stage_kind == "denoise":
            denoise_total_blocks = seg.total_blocks
            if seg.total_blocks > 0 and graph.supports_block_sharding:
                denoise_block_range = _proportional_block_slice(
                    ov_start,
                    ov_end,
                    seg.layer_start,
                    seg.layer_end,
                    seg.total_blocks,
                )
        elif seg.stage_kind == "text_encode":
            te_total_layers = seg.total_blocks
            if seg.total_blocks > 0:
                text_encoder_layer_range = _proportional_block_slice(
                    ov_start,
                    ov_end,
                    seg.layer_start,
                    seg.layer_end,
                    seg.total_blocks,
                )

    stages_tuple = tuple(owned_stages)
    label = _format_assignment_label(
        is_solo_full=is_solo_full,
        stages=stages_tuple,
        denoise_block_range=denoise_block_range,
        denoise_total_blocks=denoise_total_blocks,
        text_encoder_layer_range=text_encoder_layer_range,
        te_total_layers=te_total_layers,
    )
    return NodeMediaAssignment(
        graph=graph,
        shard_layer_start=clamped_start,
        shard_layer_end=clamped_end,
        stages=stages_tuple,
        is_solo_full=is_solo_full,
        denoise_block_range=denoise_block_range,
        text_encoder_layer_range=text_encoder_layer_range,
        display_label=label,
    )
