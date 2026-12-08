"""Universal Image & Video Generation Engine (`core-engine/models/media_generator.py`).

Supports ANY generative Diffusion / DiT Image or Video model from:
1. Hugging Face / Local `diffusers` directories (`model_index.json` — FLUX, SD 1.5/SDXL/SD3.5,
   PixArt, Sana, AuraFlow, Lumina2, Kolors, Kandinsky, Wan 2.1/2.2, CogVideoX, LTX-Video,
   HunyuanVideo, Mochi, Allegro, AnimateDiff, etc.).
2. Quantized `.gguf` single-file Transformer / UNet weights (`GGUFQuantizationConfig` +
   `from_single_file`, automatically resolving companion VAE/Text-Encoder pipelines from GGUF
   metadata or model family).
3. Single-file `.safetensors` Diffusion checkpoints (`from_single_file`).

Supports Text-to-Image (T2I), Image-to-Image (I2I), Text-to-Video (T2V), and Image-to-Video (I2V),
with live denoising step callbacks, immediate `stop_event` cancellation, bounded `~/.shardai/media`
artifact storage, and inline base64 fallback for cross-peer P2P delivery.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import gc
import inspect
import io
import json
import logging
import os
from pathlib import Path
import re
import secrets
import threading
from typing import Any, Literal

import numpy as np
import torch  # type: ignore[import-not-found]

from models.downloader import get_shardai_home, is_offline_mode
from models.media_graph import (
    MediaExecutionGraph,
    NodeMediaAssignment,
    build_media_execution_graph,
    resolve_node_media_assignment,
)
from models.media_sharding import ShardedDiTModule, ShardedTextEncoderModule
from models.sd_cpp_engine import StableDiffusionCppEngine, is_sd_cpp_enabled
from models.torch_compat import install_torch_numpy_ufuncs_compat_hook
from models.vision_projector import decode_safe_image_data_url

install_torch_numpy_ufuncs_compat_hook()

logger = logging.getLogger("shardai.models.media_generator")

MediaKind = Literal["image", "video"]

MAX_STORED_MEDIA_FILES: int = 100
MAX_PROMPT_EMBED_CACHE: int = 4
MAX_INLINE_P2P_MEDIA_BYTES: int = 24 * 1024 * 1024  # 24 MiB raw (~32 MiB base64, within 68 MB P2P wire cap)
MAX_INPUT_IMAGE_PIXELS: int = 33_554_432  # 32 MP pixel ceiling to block decompression bombs
MEDIA_ID_RE: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9_-]{8,80}\.(?:png|jpg|jpeg|webp|gif|mp4|webm)$")


def is_experimental_dit_block_sharding_enabled() -> bool:
    """Return True only when experimental multi-node DiT block slicing is explicitly opted into."""
    return os.getenv("SHARDAI_ALLOW_EXPERIMENTAL_DIT_BLOCK_SHARDING", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }

VIDEO_GGUF_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "wan",
        "cogvideo",
        "cogvideox",
        "ltxv",
        "ltx",
        "ltx2",
        "ltx-2",
        "hunyuan-video",
        "hunyuan_video",
        "mochi",
        "allegro",
    }
)

IMAGE_GGUF_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "flux",
        "flux2",
        "flux-2",
        "sd3",
        "sdxl",
        "sd1",
        "sd",
        "stable-diffusion",
        "auraflow",
        "lumina2",
        "pixart",
        "sana",
        "kolors",
        "kandinsky",
        "qwen_image",
        "z_image",
    }
)

_VIDEO_NAME_HINTS: tuple[str, ...] = (
    "wan2",
    "wan-2",
    "wan_2",
    "ti2v",
    "cogvideo",
    "ltx-video",
    "ltx_video",
    "ltxv",
    "ltx-2",
    "ltx2",
    "hunyuanvideo",
    "hunyuan-video",
    "mochi-1",
    "allegro",
    "animatediff",
    "stable-video-diffusion",
    "-t2v",
    "-i2v",
    "_t2v",
    "_i2v",
)

_IMAGE_NAME_HINTS: tuple[str, ...] = (
    "flux.1",
    "flux1",
    "flux-1",
    "flux.2",
    "flux2",
    "flux-2",
    "flux-3",
    "qwen-image",
    "qwen_image",
    "z-image",
    "z_image",
    "stable-diffusion",
    "sd3.5",
    "sd3_",
    "sd3-",
    "sd35",
    "sdxl",
    "sd-xl",
    "pixart",
    "auraflow",
    "sana",
    "kolors",
    "kandinsky",
    "lumina-image",
)

_GATED_COMPANION_REPO_MIRRORS: dict[str, str] = {
    "black-forest-labs/flux.1-schnell": "unsloth/FLUX.1-schnell",
    "black-forest-labs/flux.1-dev": "unsloth/FLUX.1-dev",
    "black-forest-labs/flux.2-dev": "unsloth/FLUX.2-klein-4B",
    "stabilityai/stable-diffusion-3.5-medium": "adamo1139/stable-diffusion-3.5-medium-ungated",
    "stabilityai/stable-diffusion-3.5-large": "adamo1139/stable-diffusion-3.5-medium-ungated",
    "stabilityai/stable-diffusion-3-medium-diffusers": "adamo1139/stable-diffusion-3.5-medium-ungated",
}

_DIFFUSION_TENSOR_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "double_blocks.",
    "single_blocks.",
    "joint_blocks.",
    "transformer_blocks.0.",
    "patch_embedding.",
    "patchify_proj.",
    "input_blocks.0.",
    "down_blocks.0.",
    "cap_embedder.",
    "double_stream_blocks.",
    "single_stream_modulation.",
    "early_stream_modulations.",
    "distilled_guidance_layer.",
    "txtfusion.",
    "token_refiner.blocks.",
    "layers.0.adaLN_modulation.",
    "net.x_embedder.",
    "txt_in.individual_token_refiner.",
    "txt_in.text_norm.",
    "av_ca_a2v_gate_adaln_single.",
)


@dataclass(frozen=True, slots=True)
class _TensorShapeStub:
    """Zero-copy tensor stub exposing `.shape` for `diffusers` architecture inference."""

    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class GeneratedMediaArtifact:
    """Metadata and local disk path of a generated PNG image or MP4 video."""

    media_id: str
    filename: str
    media_kind: MediaKind
    mime_type: str
    file_path: Path
    width: int
    height: int
    num_frames: int = 1


def get_media_output_dir(custom_dir: Path | str | None = None) -> Path:
    """Return canonical `~/.shardai/media` directory for generated image/video artifacts."""
    if custom_dir is not None:
        target = Path(custom_dir).expanduser().resolve()
    else:
        env_dir = os.getenv("SHARDAI_MEDIA_DIR", "").strip()
        target = (
            Path(env_dir).expanduser().resolve()
            if env_dir
            else (get_shardai_home() / "media").resolve()
        )
    target.mkdir(parents=True, exist_ok=True)
    return target


def prune_media_directory(media_dir: Path, max_files: int = MAX_STORED_MEDIA_FILES) -> None:
    """Bound disk usage in `~/.shardai/media` by evicting oldest generated files."""
    try:
        files = [
            p
            for p in media_dir.iterdir()
            if p.is_file() and MEDIA_ID_RE.match(p.name) is not None
        ]
        if len(files) <= max_files:
            return
        files.sort(key=lambda p: p.stat().st_mtime)
        for stale in files[: len(files) - max_files]:
            stale.unlink(missing_ok=True)
    except OSError:
        pass


def resolve_safe_media_file(filename: str, media_dir: Path | None = None) -> Path | None:
    """Validate `filename` against `MEDIA_ID_RE` and canonical containment inside `media_dir`."""
    cleaned = filename.strip()
    if not MEDIA_ID_RE.match(cleaned):
        return None
    root = get_media_output_dir(media_dir)
    candidate = (root / cleaned).resolve()
    if not candidate.is_relative_to(root) or not candidate.is_file():
        return None
    return candidate


def _has_diffusion_tensor_signature(tensor_names: Sequence[str]) -> bool:
    """Return True if GGUF tensor keys match Diffusion/DiT/UNet weights (and not LLM/CLIP GGUFs)."""
    if not tensor_names:
        return False
    for name in tensor_names:
        if name == "token_embd.weight" or name.startswith(("blk.0.", "v.blk.", "mm.")):
            return False
    return any(
        any(t.startswith(prefix) for prefix in _DIFFUSION_TENSOR_PREFIXES)
        for t in tensor_names
    )


def _infer_diffusers_signature_from_tensors(
    tensors: Any,
    lowered_name: str,
    base_repo: str | None,
) -> tuple[MediaKind | None, str | None, str | None]:
    """Use `diffusers` single-file tensor signatures + shape stubs to identify ANY DiT/UNet GGUF."""
    tensor_names = list(tensors.keys())
    if not _has_diffusion_tensor_signature(tensor_names):
        return None, None, None

    # Check architectures whose keys are not in `CHECKPOINT_KEY_NAMES` before `infer_diffusers_model_type`
    if any("txt_in.text_norm." in t for t in tensor_names):
        return "image", "qwen_image_21", base_repo or "Qwen/Qwen-Image-2.1"
    if any("img_mlp.net." in t for t in tensor_names):
        return "image", "qwen_image", base_repo or "Qwen/Qwen-Image"
    if any(t.startswith("transformer_blocks.0.") for t in tensor_names) and any(
        "ofs_embed" in t or "patch_embed.proj" in t for t in tensor_names
    ):
        return "video", "cogvideox", base_repo

    try:
        from diffusers.loaders.single_file_utils import (  # type: ignore[import-not-found]
            DIFFUSERS_DEFAULT_PIPELINE_PATHS,
            infer_diffusers_model_type,
        )

        stub_ckpt = {k: _TensorShapeStub(tuple(v.shape_pt)) for k, v in tensors.items()}
        mtype = str(infer_diffusers_model_type(stub_ckpt) or "").strip()
        default_entry = DIFFUSERS_DEFAULT_PIPELINE_PATHS.get(mtype) or {}
        inferred_repo = str(default_entry.get("pretrained_model_name_or_path") or "").strip() or None
    except Exception:
        mtype = ""
        inferred_repo = None

    effective_repo = base_repo or inferred_repo
    if mtype == "qwen-image-2.1":
        return "image", "qwen_image_21", effective_repo or "Qwen/Qwen-Image-2.1"
    if mtype == "flux-2-dev":
        return "image", "flux2", base_repo
    if mtype.startswith("flux-3"):
        return "image", "flux3", effective_repo
    if mtype.startswith("flux"):
        return "image", "flux", effective_repo
    if mtype.startswith("sd3"):
        return "image", "sd3", effective_repo
    if mtype.startswith("wan"):
        return "video", "wan", effective_repo
    if mtype.startswith("ltx2"):
        return "video", "ltx2", effective_repo or "Lightricks/LTX-2"
    if mtype.startswith("ltx-video"):
        return "video", "ltxv", effective_repo
    if mtype == "hunyuan-video":
        return "video", "hunyuan-video", effective_repo
    if mtype.startswith("mochi"):
        return "video", "mochi", effective_repo
    if mtype.startswith("z-image"):
        return "image", "z_image", effective_repo
    if mtype in ("xl_base", "xl_refiner", "xl_inpaint", "playground-v2-5"):
        return "image", "sdxl", effective_repo
    if mtype in ("v1", "v2", "inpainting", "inpainting_v2"):
        if any(
            t.startswith(("input_blocks.0.", "model.diffusion_model.input_blocks.0.", "down_blocks.0."))
            for t in tensor_names
        ):
            if any(t.startswith(("middle_block.", "model.diffusion_model.middle_block.")) for t in tensor_names) and (
                "xl" in lowered_name or mtype.startswith("xl")
            ):
                return "image", "sdxl", effective_repo
            if any(t.startswith("input_blocks.0.") for t in tensor_names) and any(
                t.startswith("middle_block.") for t in tensor_names
            ):
                return "image", "sdxl", effective_repo
            return "image", "sd1", effective_repo
        # Unknown new DiT whose keys aren't SD1 UNet: fall through to generic DiT family
        kind_guess: MediaKind = (
            "video" if any(tok in lowered_name for tok in _VIDEO_NAME_HINTS) else "image"
        )
        return kind_guess, "generic_dit", base_repo
    if mtype:
        mtype_lower = mtype.lower()
        is_vid = any(
            tok in mtype_lower
            for tok in ("video", "wan", "ltx", "mochi", "hunyuan", "animatediff", "v2w", "t2w")
        )
        return ("video" if is_vid else "image"), mtype, effective_repo

    return None, None, base_repo


def _find_primary_weight_file_in_dir(dir_path: Path) -> Path | None:
    """Locate a primary `.gguf` or `.safetensors` model file inside a non-`model_index.json` folder."""
    if not dir_path.is_dir() or (dir_path / "model_index.json").is_file():
        return None
    for pattern in ("*.gguf", "*.safetensors", "*.ckpt"):
        candidates = sorted(
            p
            for p in dir_path.glob(pattern)
            if p.is_file() and "mmproj" not in p.name.lower() and not p.name.startswith(".")
        )
        if candidates:
            return candidates[0]
    return None


def _infer_gguf_media_family_from_header(gguf_path: Path) -> tuple[MediaKind | None, str | None, str | None]:
    """Inspect GGUF header metadata and tensor keys to detect `(media_kind, family, base_repo_hint)`."""
    if not gguf_path.is_file() or gguf_path.stat().st_size < 32:
        return None, None, None
    try:
        from models.gguf_shard_loader import read_gguf_header_and_tensors

        idx = read_gguf_header_and_tensors(gguf_path)
    except Exception:
        return None, None, None

    arch = str(idx.metadata.get("general.architecture") or "").strip().lower()
    base_repo: str | None = None
    for key in ("general.base_model.0.repo_url", "general.repo_url"):
        raw_url = str(idx.metadata.get(key) or "").strip()
        if "huggingface.co/" in raw_url:
            parts = raw_url.split("huggingface.co/", 1)[1].strip("/").split("/")
            if len(parts) >= 2 and not parts[1].lower().endswith("-gguf"):
                base_repo = f"{parts[0]}/{parts[1]}"
                break

    # Reject text LLM / VLM / CLIP mmproj GGUF architectures immediately
    if arch and arch not in VIDEO_GGUF_ARCHITECTURES and arch not in IMAGE_GGUF_ARCHITECTURES:
        return None, None, None

    lowered_name = gguf_path.name.lower()
    sig_kind, sig_family, sig_repo = _infer_diffusers_signature_from_tensors(
        idx.tensors, lowered_name, base_repo
    )

    if arch in VIDEO_GGUF_ARCHITECTURES:
        if sig_family in ("ltx2",):
            return "video", "ltx2", sig_repo or base_repo
        if arch in ("ltx", "ltxv") and ("ltx-2" in lowered_name or "ltx2" in lowered_name):
            return "video", "ltx2", base_repo
        return "video", sig_family or arch, sig_repo or base_repo
    if arch in IMAGE_GGUF_ARCHITECTURES:
        if sig_family in ("flux2", "flux3", "qwen_image_21", "qwen_image"):
            return "image", sig_family, sig_repo or base_repo
        if arch == "flux" and (
            "flux.2" in lowered_name or "flux-2" in lowered_name or "flux2" in lowered_name
        ):
            return "image", "flux2", base_repo
        if arch == "qwen_image" and ("2.1" in lowered_name or "2_1" in lowered_name or "image21" in lowered_name):
            return "image", "qwen_image_21", base_repo or "Qwen/Qwen-Image-2.1"
        return "image", sig_family or arch, sig_repo or base_repo

    if sig_kind is not None:
        return sig_kind, sig_family, sig_repo

    return None, None, base_repo


def detect_generative_media_kind(
    model_id: str,
    model_path: str | Path | None = None,
    catalog_task: str | None = None,
) -> MediaKind | None:
    """Detect whether a model is a generative `"image"` or `"video"` Diffusion/DiT model."""
    if catalog_task:
        norm_task = catalog_task.strip().lower()
        if norm_task in ("image", "video"):
            return "image" if norm_task == "image" else "video"

    if model_path is not None:
        p = Path(model_path)
        if p.is_dir():
            if (p / "model_index.json").is_file():
                try:
                    idx_json = json.loads((p / "model_index.json").read_text(encoding="utf-8"))
                    cls_name = str(idx_json.get("_class_name") or "").lower()
                    if any(
                        tok in cls_name
                        for tok in (
                            "video",
                            "wan",
                            "cogvideo",
                            "ltx",
                            "hunyuanvideo",
                            "mochi",
                            "allegro",
                            "animatediff",
                            "i2v",
                            "t2v",
                        )
                    ):
                        return "video"
                    return "image"
                except Exception:
                    return "image"
            nested_weight = _find_primary_weight_file_in_dir(p)
            if nested_weight is not None and nested_weight.suffix.lower() == ".gguf":
                hdr_kind, _family, _repo = _infer_gguf_media_family_from_header(nested_weight)
                if hdr_kind is not None:
                    return hdr_kind
        elif p.is_file() and p.suffix.lower() == ".gguf":
            hdr_kind, _family, _repo = _infer_gguf_media_family_from_header(p)
            if hdr_kind is not None:
                return hdr_kind

    combined = f"{model_id} {Path(model_path).name if model_path else ''}".lower()
    # Exclude VLMs (`-vl`, `minicpm-v`, `llava`, `gemma-3`, `qwen2.5-vl`, `qwen3vl`) which understand media
    if any(
        vlm_tok in combined
        for vlm_tok in ("-vl", "_vl", "qwen3vl", "qwen2vl", "minicpm-v", "llava", "gemma-3", "gemma3", "pixtral", "moondream")
    ):
        return None

    if any(tok in combined for tok in _VIDEO_NAME_HINTS):
        return "video"
    if any(tok in combined for tok in _IMAGE_NAME_HINTS):
        return "image"
    return None


def _resolve_companion_diffusers_repo(
    family: str,
    model_id: str,
    model_path: Path,
    header_base_repo: str | None,
    has_input_image: bool,
) -> str:
    """Resolve an ungated companion VAE/Text-Encoder/Scheduler repo or local directory for a `.gguf` DiT."""
    env_repo = os.getenv("SHARDAI_DIFFUSION_BASE_REPO", "").strip()
    if env_repo:
        expanded_env = Path(env_repo).expanduser()
        if expanded_env.is_dir() and (expanded_env / "model_index.json").is_file():
            return str(expanded_env.resolve())
        return env_repo

    # Support 100% offline/custom local pipelines when `model_index.json` sits next to the `.gguf`
    if model_path.is_file() and (model_path.parent / "model_index.json").is_file():
        return str(model_path.parent.resolve())

    if header_base_repo:
        cleaned_hdr = header_base_repo.strip()
        mapped = _GATED_COMPANION_REPO_MIRRORS.get(cleaned_hdr.lower())
        return mapped if mapped is not None else cleaned_hdr

    combined = f"{model_id} {model_path.name}".lower()
    if family in ("flux2", "flux-2") or (
        family in ("", "flux", "generic_dit")
        and ("flux.2" in combined or "flux-2" in combined or "flux2" in combined)
    ):
        return "unsloth/FLUX.2-klein-4B"
    if family == "chroma" or (family in ("", "generic_dit") and "chroma" in combined):
        return "lodestones/Chroma"
    if family in ("flux", "krea2"):
        if "dev" in combined or family == "krea2":
            return "unsloth/FLUX.1-dev"
        return "unsloth/FLUX.1-schnell"
    if family in ("qwen_image_21", "qwen-image-2.1") or (
        family in ("", "qwen_image", "generic_dit")
        and (
            "qwen-image-2.1" in combined
            or "qwen_image_2.1" in combined
            or "qwenimage21" in combined
        )
    ):
        return "Qwen/Qwen-Image-2.1"
    if family in ("qwen_image",) or (
        family in ("", "generic_dit")
        and ("qwen-image" in combined or "qwen_image" in combined)
    ):
        return "Qwen/Qwen-Image"
    if family == "sd3":
        return "adamo1139/stable-diffusion-3.5-medium-ungated"
    if family in ("sdxl",):
        return "stabilityai/stable-diffusion-xl-base-1.0"
    if family in ("sd1", "sd", "stable-diffusion"):
        return "runwayml/stable-diffusion-v1-5"
    if family == "hidream" or (family in ("", "generic_dit") and "hidream" in combined):
        return "HiDream-ai/HiDream-I1-Fast"
    if family in ("z_image", "lumina2") or (
        family in ("", "generic_dit")
        and ("lumina" in combined or "z-image" in combined or "z_image" in combined)
    ):
        return "Alpha-VLLM/Lumina-Image-2.0"
    if family == "auraflow" or (family in ("", "generic_dit") and "auraflow" in combined):
        return "fal/AuraFlow-v0.3"
    if family == "sana" or (family in ("", "generic_dit") and "sana" in combined):
        return "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers"
    if family == "wan":
        if "wan2.2" in combined or "ti2v-5b" in combined:
            return "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
        if has_input_image or "i2v" in combined:
            return "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
        if "14b" in combined:
            return "Wan-AI/Wan2.1-T2V-14B-Diffusers"
        return "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    if family in ("cogvideo", "cogvideox"):
        if has_input_image or "i2v" in combined:
            return "THUDM/CogVideoX-5b-I2V"
        if "5b" in combined:
            return "THUDM/CogVideoX-5b"
        return "THUDM/CogVideoX-2b"
    if family in ("ltx2", "ltx-2") or (
        family in ("", "ltx", "ltxv", "generic_dit")
        and ("ltx-2" in combined or "ltx2" in combined)
    ):
        return "Lightricks/LTX-2"
    if family in ("ltx", "ltxv"):
        return "Lightricks/LTX-Video"
    if family in ("hunyuan-video", "hunyuan_video"):
        return "hunyuanvideo-community/HunyuanVideo"
    if family == "mochi" or "mochi" in combined:
        return "genmo/mochi-1-preview"

    # Extract `<owner>/<repo>` if `model_id` is a Hugging Face URL
    raw_id = model_id.strip()
    if raw_id.lower().startswith(("http://", "https://")):
        from urllib.parse import urlparse

        parsed = urlparse(raw_id)
        host = (parsed.hostname or "").rstrip(".").lower()
        if host in ("huggingface.co", "www.huggingface.co"):
            segs = [seg for seg in parsed.path.split("/") if seg]
            if len(segs) >= 2:
                hf_repo = re.sub(r"[-_]?gguf$", "", f"{segs[0]}/{segs[1]}", flags=re.IGNORECASE)
                return _GATED_COMPANION_REPO_MIRRORS.get(hf_repo.lower(), hf_repo)
        raise ValueError(
            f"Could not infer companion Diffusers pipeline (VAE/Text-Encoder/Scheduler) for "
            f"direct URL GGUF '{model_path.name}' (detected family='{family}'). "
            "Set SHARDAI_DIFFUSION_BASE_REPO=<owner/repo-or-local-dir>."
        )

    # Generic fallback ONLY when `model_id` is a valid Hugging Face `owner/repo` identifier
    if (
        not raw_id.lower().endswith(".gguf")
        and "\\" not in raw_id
        and not raw_id.startswith(("/", ".", "~"))
        and re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", raw_id)
    ):
        cleaned_id = re.sub(r"[-_]?gguf$", "", raw_id, flags=re.IGNORECASE)
        return _GATED_COMPANION_REPO_MIRRORS.get(cleaned_id.lower(), cleaned_id)

    raise ValueError(
        f"Could not infer companion Diffusers pipeline (VAE/Text-Encoder/Scheduler) for "
        f"local GGUF '{model_path.name}' (detected family='{family}'). "
        "Place a Diffusers 'model_index.json' pipeline alongside the .gguf file or "
        "set SHARDAI_DIFFUSION_BASE_REPO=<owner/repo-or-local-dir>."
    )


def _select_diffusion_device_and_dtype() -> tuple[str, torch.dtype]:
    """Select optimal accelerator (`cuda`, `mps`, or `cpu`) and compute dtype for Diffusion/Video."""
    choice = os.getenv("SHARDAI_TORCH_DEVICE", "auto").strip().lower()
    if choice in ("cuda", "auto") and torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    if choice in ("mps", "auto") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.float32


def _is_torchvision_available() -> bool:
    """Return True when `torchvision` is importable in the current Python runtime."""
    import importlib.util

    try:
        return importlib.util.find_spec("torchvision") is not None
    except Exception:
        return False


def _build_qwen3vl_image_only_processor(repo_or_dir: str, subfolder: str = "processor") -> Any:
    """Build a `Qwen3VLProcessor` using the PIL image backend when `torchvision` is absent."""
    from transformers import (  # type: ignore[import-not-found]
        AutoImageProcessor,
        AutoTokenizer,
        ProcessorMixin,
        Qwen3VLProcessor,
    )

    class _Qwen3VLImageOnlyProcessor(Qwen3VLProcessor):
        def __init__(
            self,
            image_processor: Any = None,
            tokenizer: Any = None,
            chat_template: str | None = None,
            **kwargs: Any,
        ) -> None:
            self.image_token = (
                "<|image_pad|>" if not hasattr(tokenizer, "image_token") else tokenizer.image_token
            )
            self.video_token = (
                "<|video_pad|>" if not hasattr(tokenizer, "video_token") else tokenizer.video_token
            )
            self.image_token_id = (
                tokenizer.image_token_id
                if getattr(tokenizer, "image_token_id", None)
                else tokenizer.convert_tokens_to_ids(self.image_token)
            )
            self.video_token_id = (
                tokenizer.video_token_id
                if getattr(tokenizer, "video_token_id", None)
                else tokenizer.convert_tokens_to_ids(self.video_token)
            )
            ProcessorMixin.__init__(
                self,
                image_processor,
                tokenizer,
                chat_template=chat_template,
            )
            self.video_processor = None
            self.vision_start_token = (
                "<|vision_start|>"
                if not hasattr(tokenizer, "vision_start_token")
                else tokenizer.vision_start_token
            )
            self.vision_end_token = (
                "<|vision_end|>"
                if not hasattr(tokenizer, "vision_end_token")
                else tokenizer.vision_end_token
            )
            self.vision_start_token_id = (
                tokenizer.vision_start_token_id
                if getattr(tokenizer, "vision_start_token_id", None)
                else tokenizer.convert_tokens_to_ids(self.vision_start_token)
            )
            self.vision_end_token_id = (
                tokenizer.vision_end_token_id
                if getattr(tokenizer, "vision_end_token_id", None)
                else tokenizer.convert_tokens_to_ids(self.vision_end_token)
            )

    local_only = is_offline_mode() or Path(repo_or_dir).is_dir()
    tokenizer = AutoTokenizer.from_pretrained(
        repo_or_dir,
        subfolder=subfolder,
        local_files_only=local_only,
    )
    try:
        image_processor = AutoImageProcessor.from_pretrained(
            repo_or_dir,
            subfolder=subfolder,
            backend="pil",
            local_files_only=local_only,
        )
    except TypeError:
        image_processor = AutoImageProcessor.from_pretrained(
            repo_or_dir,
            subfolder=subfolder,
            use_fast=False,
            local_files_only=local_only,
        )

    chat_template: str | None = None
    repo_dir = Path(repo_or_dir)
    if repo_dir.is_dir():
        tpl_path = repo_dir / subfolder / "chat_template.jinja"
        if tpl_path.is_file():
            chat_template = tpl_path.read_text(encoding="utf-8")
    else:
        try:
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

            tpl_file = hf_hub_download(
                repo_id=repo_or_dir,
                filename=f"{subfolder}/chat_template.jinja",
                local_files_only=is_offline_mode(),
            )
            if Path(tpl_file).is_file():
                chat_template = Path(tpl_file).read_text(encoding="utf-8")
        except Exception:
            pass
    if chat_template is None:
        chat_template = getattr(tokenizer, "chat_template", None)

    return _Qwen3VLImageOnlyProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        chat_template=chat_template,
    )


def _maybe_qwen3vl_processor_kwargs(
    repo_or_dir: str,
    model_index: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Return a PIL-backed `Qwen3VLProcessor` override when `torchvision` is unavailable."""
    if _is_torchvision_available():
        return {}

    needs_qwen3vl = force
    if not needs_qwen3vl:
        effective_index = model_index
        if effective_index is None:
            repo_dir = Path(repo_or_dir)
            if repo_dir.is_dir() and (repo_dir / "model_index.json").is_file():
                try:
                    effective_index = json.loads(
                        (repo_dir / "model_index.json").read_text(encoding="utf-8")
                    )
                except Exception:
                    effective_index = None
        if isinstance(effective_index, dict):
            proc_spec = effective_index.get("processor")
            cls_name = str(effective_index.get("_class_name") or "").strip()
            needs_qwen3vl = (
                cls_name == "QwenImage21Pipeline"
                or (
                    isinstance(proc_spec, list)
                    and len(proc_spec) >= 2
                    and proc_spec[1] == "Qwen3VLProcessor"
                )
            )
    if not needs_qwen3vl:
        return {}

    try:
        return {"processor": _build_qwen3vl_image_only_processor(repo_or_dir, subfolder="processor")}
    except Exception as exc:
        logger.debug("Could not construct PIL fallback Qwen3VLProcessor for '%s': %s", repo_or_dir, exc)
        return {}


def _from_pretrained_with_qwen3vl_fallback(
    pipeline_cls: Any,
    source: str,
    *,
    model_index: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Call `pipeline_cls.from_pretrained`, injecting Qwen3VL PIL processor fallback on missing torchvision."""
    call_kwargs = dict(kwargs)
    if "processor" not in call_kwargs:
        call_kwargs.update(_maybe_qwen3vl_processor_kwargs(source, model_index=model_index))
    try:
        return pipeline_cls.from_pretrained(source, **call_kwargs)
    except ImportError as exc:
        msg = str(exc)
        if (
            "processor" not in call_kwargs
            and not _is_torchvision_available()
            and ("Qwen3VLVideoProcessor" in msg or "Torchvision" in msg)
        ):
            fallback_kwargs = _maybe_qwen3vl_processor_kwargs(source, force=True)
            if fallback_kwargs:
                retry_kwargs = {**call_kwargs, **fallback_kwargs}
                return pipeline_cls.from_pretrained(source, **retry_kwargs)
        raise


def _is_empty_media_output(outputs: Any) -> bool:
    """Return True when pipeline image/frame outputs are None or empty without boolean-evaluating tensors."""
    if outputs is None:
        return True
    if isinstance(outputs, torch.Tensor):
        return int(outputs.numel()) == 0
    if isinstance(outputs, np.ndarray):
        return int(outputs.size) == 0
    if hasattr(outputs, "__len__"):
        return len(outputs) == 0
    return not bool(outputs)


def _tensor_image_to_hwc_numpy(image_tensor: torch.Tensor) -> np.ndarray:
    """Convert a 3D `(C, H, W)` or `(H, W, C)` torch image tensor into `[0, 1]` float or uint8 HWC numpy."""
    t = image_tensor.detach().cpu()
    if t.ndim != 3:
        raise ValueError(f"Expected 3D image tensor, got shape {tuple(t.shape)}.")
    if t.shape[0] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
        t = t.permute(1, 2, 0)
    if t.dtype == torch.uint8:
        return t.numpy()
    t = t.float()
    if float(t.min().item()) < 0.0:
        t = (t.clamp(-1.0, 1.0) + 1.0) / 2.0
    else:
        t = t.clamp(0.0, 1.0)
    return t.numpy()


def _save_pil_image_to_png(image: Any, target_path: Path) -> tuple[int, int]:
    """Save a `PIL.Image.Image` or numpy HWC array to `target_path` as PNG and return `(width, height)`."""
    from PIL import Image  # type: ignore[import-not-found]

    if isinstance(image, np.ndarray):
        arr = np.clip(image * 255.0, 0, 255).astype(np.uint8) if image.dtype.kind == "f" else image.astype(np.uint8)
        pil_img = Image.fromarray(arr)
    elif isinstance(image, Image.Image):
        pil_img = image
    else:
        raise TypeError(f"Unsupported generated image output type: {type(image)!r}")

    pil_img.save(str(target_path), format="PNG")
    return int(pil_img.width), int(pil_img.height)


def _save_frames_to_mp4(frames: Sequence[Any], target_path: Path, fps: int = 12) -> tuple[int, int, int]:
    """Encode a sequence of `PIL.Image` or numpy frames into a browser-compatible H.264 MP4 video."""
    import imageio.v2 as iio  # type: ignore[import-not-found]
    from PIL import Image  # type: ignore[import-not-found]

    np_frames: list[np.ndarray] = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            rgb = frame.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
        elif isinstance(frame, np.ndarray):
            if frame.dtype.kind == "f":
                arr = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = frame.astype(np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.shape[-1] == 4:
                arr = arr[..., :3]
        else:
            continue
        # H.264 `yuv420p` requires even width and height
        h, w = arr.shape[0], arr.shape[1]
        even_h = h - (h % 2)
        even_w = w - (w % 2)
        if even_h != h or even_w != w:
            arr = arr[:even_h, :even_w, :]
        np_frames.append(arr)

    if not np_frames:
        raise RuntimeError("Video generation pipeline produced zero frames.")

    height, width = int(np_frames[0].shape[0]), int(np_frames[0].shape[1])
    with iio.get_writer(
        str(target_path),
        format="FFMPEG",
        mode="I",
        fps=max(1, int(fps)),
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_log_level="error",
    ) as writer:
        for arr in np_frames:
            writer.append_data(arr)

    return width, height, len(np_frames)


def _generate_offline_synthetic_media(
    *,
    prompt: str,
    media_kind: MediaKind,
    media_dir: Path,
    width: int = 512,
    height: int = 512,
) -> GeneratedMediaArtifact:
    """Synthesize a deterministic valid PNG or H.264 MP4 in `SHARDAI_OFFLINE_MODE=true`."""
    from PIL import Image, ImageDraw  # type: ignore[import-not-found]

    seed = sum(prompt.encode("utf-8")) % 255
    media_stem = f"gen_{secrets.token_hex(16)}"
    prune_media_directory(media_dir)

    if media_kind == "image":
        filename = f"{media_stem}.png"
        out_path = media_dir / filename
        img = Image.new("RGB", (width, height), color=((seed * 3) % 180 + 30, (seed * 7) % 180 + 30, 120))
        draw = ImageDraw.Draw(img)
        draw.rectangle([24, 24, width - 24, height - 24], outline=(255, 255, 255), width=3)
        draw.text((40, 48), f"ShardAi Image\n{prompt[:48]}", fill=(255, 255, 255))
        w, h = _save_pil_image_to_png(img, out_path)
        return GeneratedMediaArtifact(
            media_id=media_stem,
            filename=filename,
            media_kind="image",
            mime_type="image/png",
            file_path=out_path,
            width=w,
            height=h,
            num_frames=1,
        )

    filename = f"{media_stem}.mp4"
    out_path = media_dir / filename
    vid_w, vid_h = min(width, 384), min(height, 256)
    frames: list[Any] = []
    for idx in range(12):
        img = Image.new(
            "RGB",
            (vid_w, vid_h),
            color=((seed + idx * 12) % 200 + 20, (seed * 2 + idx * 8) % 200 + 20, 140),
        )
        draw = ImageDraw.Draw(img)
        bar_x = 24 + int(((vid_w - 88) * idx) / 11.0)
        draw.rectangle([bar_x, vid_h // 2 - 20, bar_x + 40, vid_h // 2 + 20], fill=(255, 255, 255))
        frames.append(img)
    w, h, n_frames = _save_frames_to_mp4(frames, out_path, fps=8)
    return GeneratedMediaArtifact(
        media_id=media_stem,
        filename=filename,
        media_kind="video",
        mime_type="video/mp4",
        file_path=out_path,
        width=w,
        height=h,
        num_frames=n_frames,
    )


class UniversalMediaGenerator:
    """Thread-safe universal Diffusion / DiT Image & Video generator (`diffusers` + `GGUF`)."""

    def __init__(
        self,
        *,
        model_id: str,
        model_path: str | Path | None,
        media_kind: MediaKind,
        max_ram_mb: int = 8192,
        media_dir: Path | None = None,
        shard_layer_start: int = 0,
        shard_layer_end: int | None = None,
        total_layers: int = 32,
    ) -> None:
        self.model_id: str = model_id
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.media_kind: MediaKind = media_kind
        self.max_ram_mb: int = max_ram_mb
        self.media_dir: Path = get_media_output_dir(media_dir)
        self.shard_layer_start: int = max(0, int(shard_layer_start))
        self.total_layers: int = max(3, int(total_layers))
        self.shard_layer_end: int = (
            max(self.shard_layer_start, min(self.total_layers - 1, int(shard_layer_end)))
            if shard_layer_end is not None
            else (self.total_layers - 1)
        )
        self.media_graph: MediaExecutionGraph = build_media_execution_graph(
            model_id=model_id,
            model_path=self.model_path,
            total_layers_hint=self.total_layers,
        )
        self.media_assignment: NodeMediaAssignment = resolve_node_media_assignment(
            self.media_graph,
            shard_layer_start=self.shard_layer_start,
            shard_layer_end=self.shard_layer_end,
        )
        self._lock: threading.Lock = threading.Lock()
        self._pipe: Any | None = None
        self._te_components: dict[str, Any] | None = None
        self._denoise_components: dict[str, Any] | None = None
        self._vae_components: dict[str, Any] | None = None
        self._loaded_mode_has_image: bool | None = None
        self._loaded_family: str | None = None
        self._loaded_companion_repo: str | None = None
        self._device: str = "cpu"
        self._dtype: torch.dtype = torch.float32
        self._prompt_embed_cache: OrderedDict[tuple[Any, ...], dict[str, torch.Tensor]] = OrderedDict()
        self._text_encoders_released: bool = False

    def _configure_pipeline_memory(self, pipe: Any, device: str) -> Any:
        """Configure GPU/MPS/CPU placement and VAE/attention slicing for low-RAM resilience."""
        for helper_name in ("enable_vae_slicing", "enable_vae_tiling", "enable_attention_slicing"):
            fn = getattr(pipe, helper_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

        if device == "cuda":
            offload_fn = getattr(pipe, "enable_model_cpu_offload", None)
            if callable(offload_fn) and self.max_ram_mb < 24576:
                try:
                    offload_fn()
                    return pipe
                except Exception:
                    pass
            return pipe.to("cuda")

        if device == "mps":
            # Apple Silicon shares unified physical RAM between CPU and MPS, so
            # `enable_model_cpu_offload` saves no system memory while copying multi-GB
            # text encoders across storage views (~3 minutes overhead per prompt).
            return pipe.to("mps")

        return pipe.to("cpu")

    @staticmethod
    def _load_single_file_transformer(
        transformer_cls: Any,
        gguf_path: Path,
        quant_cfg: Any,
        dtype: torch.dtype,
        companion_repo: str,
        subfolder: str = "transformer",
    ) -> Any:
        """Load a GGUF DiT/UNet component using ungated `companion_repo` config to avoid gated defaults."""
        try:
            return transformer_cls.from_single_file(
                str(gguf_path),
                quantization_config=quant_cfg,
                torch_dtype=dtype,
                config=companion_repo,
                subfolder=subfolder,
            )
        except TypeError:
            # Support simplified test mocks whose `from_single_file` omits `config`/`subfolder`
            return transformer_cls.from_single_file(
                str(gguf_path),
                quantization_config=quant_cfg,
                torch_dtype=dtype,
            )

    def _load_dynamic_diffusers_gguf_pipeline(
        self,
        gguf_path: Path,
        companion_repo: str,
        quant_cfg: Any,
        dtype: torch.dtype,
        has_input_image: bool,
    ) -> Any:
        """Universally load ANY `diffusers` GGUF model by introspecting `companion_repo/model_index.json`."""
        import diffusers  # type: ignore[import-not-found]
        import inspect

        model_index: dict[str, Any] = {}
        repo_path = Path(companion_repo)
        if repo_path.is_dir() and (repo_path / "model_index.json").is_file():
            model_index = json.loads((repo_path / "model_index.json").read_text(encoding="utf-8"))
        else:
            try:
                from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

                idx_file = hf_hub_download(repo_id=companion_repo, filename="model_index.json")
                model_index = json.loads(Path(idx_file).read_text(encoding="utf-8"))
            except Exception as exc:
                logger.debug(
                    "Could not inspect model_index.json for '%s' (%s); falling back to DiffusionPipeline.",
                    companion_repo,
                    exc,
                )

        comp_kwargs: dict[str, Any] = {}
        for comp_key in ("transformer", "unet"):
            spec = model_index.get(comp_key)
            if isinstance(spec, list) and len(spec) >= 2 and isinstance(spec[1], str):
                comp_cls = getattr(diffusers, spec[1], None)
                if comp_cls is not None and hasattr(comp_cls, "from_single_file"):
                    comp_kwargs[comp_key] = self._load_single_file_transformer(
                        comp_cls,
                        gguf_path,
                        quant_cfg,
                        dtype,
                        companion_repo,
                        subfolder=comp_key,
                    )
                    break

        pipe = _from_pretrained_with_qwen3vl_fallback(
            diffusers.DiffusionPipeline,
            companion_repo,
            model_index=model_index,
            torch_dtype=dtype,
            **comp_kwargs,
        )
        if has_input_image and self.media_kind == "image":
            try:
                sig = inspect.signature(pipe.__call__)
                if "image" not in sig.parameters:
                    pipe = diffusers.AutoPipelineForImage2Image.from_pipe(pipe)
            except Exception:
                pass
        return pipe

    def _load_gguf_pipeline(self, gguf_path: Path, has_input_image: bool) -> Any:
        """Load a quantized `.gguf` Diffusion/Video model via `diffusers` `GGUFQuantizationConfig`."""
        from diffusers import GGUFQuantizationConfig  # type: ignore[import-not-found]

        device, dtype = _select_diffusion_device_and_dtype()
        self._device, self._dtype = device, dtype

        _kind, hdr_family, hdr_repo = _infer_gguf_media_family_from_header(gguf_path)
        combined = f"{self.model_id} {gguf_path.name}".lower()
        if hdr_family in (None, "flux") and ("flux.2" in combined or "flux-2" in combined or "flux2" in combined):
            hdr_family = "flux2"
        elif hdr_family in (None, "ltx", "ltxv") and ("ltx-2" in combined or "ltx2" in combined):
            hdr_family = "ltx2"
        elif hdr_family in (None, "qwen_image") and (
            "qwen-image-2.1" in combined
            or "qwen_image_2.1" in combined
            or "qwenimage21" in combined
        ):
            hdr_family = "qwen_image_21"

        family = hdr_family or (
            "flux2"
            if ("flux.2" in combined or "flux-2" in combined or "flux2" in combined)
            else "flux"
            if "flux" in combined
            else "qwen_image_21"
            if (
                "qwen-image-2.1" in combined
                or "qwen_image_2.1" in combined
                or "qwenimage21" in combined
            )
            else "qwen_image"
            if ("qwen-image" in combined or "qwen_image" in combined)
            else "z_image"
            if ("z-image" in combined or "z_image" in combined)
            else "sd3"
            if ("sd3" in combined or "sd-3" in combined)
            else "wan"
            if "wan" in combined
            else "cogvideox"
            if "cogvideo" in combined
            else "ltx2"
            if ("ltx-2" in combined or "ltx2" in combined)
            else "ltxv"
            if "ltx" in combined
            else "hunyuan-video"
            if "hunyuan" in combined
            else "sdxl"
            if "sdxl" in combined
            else "sd1"
            if ("sd1" in combined or "v1-5" in combined or "stable-diffusion" in combined)
            else "generic_dit"
        )
        companion_repo = _resolve_companion_diffusers_repo(
            family=family,
            model_id=self.model_id,
            model_path=gguf_path,
            header_base_repo=hdr_repo,
            has_input_image=has_input_image,
        )
        self._loaded_family = family
        self._loaded_companion_repo = companion_repo
        quant_cfg = GGUFQuantizationConfig(compute_dtype=dtype)

        if family in ("flux2", "flux-2"):
            from diffusers import (  # type: ignore[import-not-found]
                Flux2KleinPipeline,
                Flux2Pipeline,
                Flux2Transformer2DModel,
            )

            transformer = self._load_single_file_transformer(
                Flux2Transformer2DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe_cls = (
                Flux2KleinPipeline
                if ("klein" in combined or "klein" in companion_repo.lower())
                else Flux2Pipeline
            )
            pipe = pipe_cls.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
            )
        elif family == "flux":
            from diffusers import (  # type: ignore[import-not-found]
                FluxImg2ImgPipeline,
                FluxPipeline,
                FluxTransformer2DModel,
            )

            transformer = self._load_single_file_transformer(
                FluxTransformer2DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe_cls = FluxImg2ImgPipeline if has_input_image else FluxPipeline
            pipe = pipe_cls.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
            )
        elif family in ("qwen_image_21", "qwen-image-2.1"):
            from diffusers import (  # type: ignore[import-not-found]
                QwenImage21Pipeline,
                QwenImage21Transformer2DModel,
            )

            transformer = self._load_single_file_transformer(
                QwenImage21Transformer2DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe = QwenImage21Pipeline.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
                **_maybe_qwen3vl_processor_kwargs(companion_repo, force=True),
            )
        elif family == "qwen_image":
            from diffusers import (  # type: ignore[import-not-found]
                QwenImageImg2ImgPipeline,
                QwenImagePipeline,
                QwenImageTransformer2DModel,
            )

            transformer = self._load_single_file_transformer(
                QwenImageTransformer2DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe_cls = QwenImageImg2ImgPipeline if has_input_image else QwenImagePipeline
            pipe = pipe_cls.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
            )
        elif family == "z_image":
            from diffusers import (  # type: ignore[import-not-found]
                ZImagePipeline,
                ZImageTransformer2DModel,
            )

            transformer = self._load_single_file_transformer(
                ZImageTransformer2DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe = ZImagePipeline.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
            )
        elif family == "sd3":
            from diffusers import (  # type: ignore[import-not-found]
                SD3Transformer2DModel,
                StableDiffusion3Img2ImgPipeline,
                StableDiffusion3Pipeline,
            )

            transformer = self._load_single_file_transformer(
                SD3Transformer2DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe_cls = (
                StableDiffusion3Img2ImgPipeline
                if has_input_image
                else StableDiffusion3Pipeline
            )
            pipe = pipe_cls.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
            )
        elif family == "wan":
            from diffusers import (  # type: ignore[import-not-found]
                WanImageToVideoPipeline,
                WanPipeline,
                WanTransformer3DModel,
            )

            transformer = self._load_single_file_transformer(
                WanTransformer3DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            is_ti2v_unified = "wan2.2-ti2v" in companion_repo.lower() or "ti2v-5b" in combined
            pipe_cls = (
                WanPipeline
                if (is_ti2v_unified or not has_input_image)
                else WanImageToVideoPipeline
            )
            pipe = pipe_cls.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
            )
        elif family in ("cogvideo", "cogvideox"):
            from diffusers import (  # type: ignore[import-not-found]
                CogVideoXImageToVideoPipeline,
                CogVideoXPipeline,
                CogVideoXTransformer3DModel,
            )

            transformer = self._load_single_file_transformer(
                CogVideoXTransformer3DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe_cls = (
                CogVideoXImageToVideoPipeline if has_input_image else CogVideoXPipeline
            )
            pipe = pipe_cls.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
            )
        elif family in ("ltx2", "ltx-2"):
            from diffusers import (  # type: ignore[import-not-found]
                LTX2ImageToVideoPipeline,
                LTX2Pipeline,
                LTX2VideoTransformer3DModel,
            )

            transformer = self._load_single_file_transformer(
                LTX2VideoTransformer3DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe_cls = LTX2ImageToVideoPipeline if has_input_image else LTX2Pipeline
            pipe = pipe_cls.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
            )
        elif family in ("ltx", "ltxv"):
            from diffusers import (  # type: ignore[import-not-found]
                LTXImageToVideoPipeline,
                LTXPipeline,
                LTXVideoTransformer3DModel,
            )

            transformer = self._load_single_file_transformer(
                LTXVideoTransformer3DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe_cls = LTXImageToVideoPipeline if has_input_image else LTXPipeline
            pipe = pipe_cls.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
            )
        elif family in ("hunyuan-video", "hunyuan_video"):
            from diffusers import (  # type: ignore[import-not-found]
                HunyuanVideoPipeline,
                HunyuanVideoTransformer3DModel,
            )

            transformer = self._load_single_file_transformer(
                HunyuanVideoTransformer3DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe = HunyuanVideoPipeline.from_pretrained(
                companion_repo,
                transformer=transformer,
                torch_dtype=dtype,
            )
        elif family == "sdxl":
            from diffusers import StableDiffusionXLPipeline  # type: ignore[import-not-found]

            pipe = StableDiffusionXLPipeline.from_single_file(
                str(gguf_path),
                torch_dtype=dtype,
            )
        elif family in ("sd1", "sd", "stable-diffusion"):
            from diffusers import StableDiffusionPipeline  # type: ignore[import-not-found]

            pipe = StableDiffusionPipeline.from_single_file(
                str(gguf_path),
                torch_dtype=dtype,
            )
        else:
            pipe = self._load_dynamic_diffusers_gguf_pipeline(
                gguf_path=gguf_path,
                companion_repo=companion_repo,
                quant_cfg=quant_cfg,
                dtype=dtype,
                has_input_image=has_input_image,
            )

        return self._configure_pipeline_memory(pipe, device)

    def _ensure_pipeline_loaded(self, has_input_image: bool) -> Any:
        """Lazily initialize or adapt the underlying `diffusers` pipeline."""
        if self._pipe is not None and self._loaded_mode_has_image == has_input_image:
            return self._pipe

        self._release_pipe_unlocked()
        device, dtype = _select_diffusion_device_and_dtype()
        self._device, self._dtype = device, dtype

        effective_path = self.model_path
        if effective_path is not None and effective_path.is_dir():
            nested_weight = _find_primary_weight_file_in_dir(effective_path)
            if nested_weight is not None:
                effective_path = nested_weight

        target_source: str = (
            str(effective_path)
            if (effective_path is not None and effective_path.exists())
            else self.model_id
        )

        if effective_path is not None and effective_path.is_file():
            suffix = effective_path.suffix.lower()
            if suffix == ".gguf":
                self._pipe = self._load_gguf_pipeline(effective_path, has_input_image)
                self._loaded_mode_has_image = has_input_image
                return self._pipe
            if suffix in (".safetensors", ".ckpt"):
                from diffusers import (  # type: ignore[import-not-found]
                    StableDiffusionPipeline,
                    StableDiffusionXLPipeline,
                )

                cls_choice = (
                    StableDiffusionXLPipeline
                    if "xl" in effective_path.name.lower()
                    else StableDiffusionPipeline
                )
                pipe = cls_choice.from_single_file(str(effective_path), torch_dtype=dtype)
                self._pipe = self._configure_pipeline_memory(pipe, device)
                self._loaded_mode_has_image = has_input_image
                return self._pipe

        from diffusers import DiffusionPipeline  # type: ignore[import-not-found]

        if self.media_kind == "image":
            try:
                from diffusers import (  # type: ignore[import-not-found]
                    AutoPipelineForImage2Image,
                    AutoPipelineForText2Image,
                )

                auto_cls = (
                    AutoPipelineForImage2Image if has_input_image else AutoPipelineForText2Image
                )
                pipe = _from_pretrained_with_qwen3vl_fallback(
                    auto_cls, target_source, torch_dtype=dtype
                )
            except Exception:
                pipe = _from_pretrained_with_qwen3vl_fallback(
                    DiffusionPipeline, target_source, torch_dtype=dtype
                )
        else:
            pipe = _from_pretrained_with_qwen3vl_fallback(
                DiffusionPipeline, target_source, torch_dtype=dtype
            )

        self._pipe = self._configure_pipeline_memory(pipe, device)
        self._loaded_mode_has_image = has_input_image
        return self._pipe

    def generate(
        self,
        *,
        prompt: str,
        negative_prompt: str | None = None,
        input_image_urls: Sequence[str] | None = None,
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        num_frames: int | None = None,
        guidance_scale: float | None = None,
        stop_event: threading.Event | None = None,
        on_step: Callable[[int, int], None] | None = None,
    ) -> GeneratedMediaArtifact:
        """Generate an image (`.png`) or video (`.mp4`) and persist it into `~/.shardai/media`."""
        cleaned_prompt = prompt.strip() or "High quality detailed scene"
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("Generation cancelled before starting.")

        if is_offline_mode() and (
            self.model_path is None
            or not self.model_path.exists()
            or (self.model_path.is_file() and self.model_path.stat().st_size < 1_048_576)
        ):
            if on_step is not None:
                on_step(1, 1)
            return _generate_offline_synthetic_media(
                prompt=cleaned_prompt,
                media_kind=self.media_kind,
                media_dir=self.media_dir,
                width=width or 512,
                height=height or 512,
            )

        if (
            self.media_kind == "image"
            and not input_image_urls
            and self.model_path is not None
            and self.model_path.is_file()
            and self.model_path.suffix.lower() == ".gguf"
            and is_sd_cpp_enabled()
            and (
                self.max_ram_mb < 24576
                or os.getenv("SHARDAI_PREFER_SD_CPP", "0").strip().lower()
                in ("1", "true", "yes")
            )
        ):
            sd_engine = StableDiffusionCppEngine()
            if sd_engine.is_available:
                try:
                    prune_media_directory(self.media_dir)
                    res = sd_engine.generate_image(
                        diffusion_model_path=self.model_path,
                        media_dir=self.media_dir,
                        prompt=cleaned_prompt,
                        negative_prompt=negative_prompt,
                        width=int(width or 512),
                        height=int(height or 512),
                        steps=int(num_inference_steps or 4),
                        cfg_scale=float(guidance_scale) if guidance_scale is not None else None,
                        stop_event=stop_event,
                        on_step=on_step,
                    )
                    return GeneratedMediaArtifact(
                        media_id=res.media_id,
                        filename=res.output_path.name,
                        media_kind="image",
                        mime_type="image/png",
                        file_path=res.output_path,
                        width=res.width,
                        height=res.height,
                        num_frames=1,
                    )
                except RuntimeError as sd_exc:
                    if stop_event is not None and stop_event.is_set():
                        raise
                    logger.debug(
                        "stable-diffusion.cpp fallback to PyTorch diffusers for '%s': %s",
                        self.model_id,
                        sd_exc,
                    )

        from PIL import Image  # type: ignore[import-not-found]
        import inspect

        init_pil_image: Any | None = None
        if input_image_urls:
            raw_img_bytes = decode_safe_image_data_url(
                input_image_urls[0],
                approved_media_dir=self.media_dir,
            )
            decompression_bomb_err = getattr(Image, "DecompressionBombError", ValueError)
            try:
                with Image.open(io.BytesIO(raw_img_bytes)) as opened_img:
                    w, h = opened_img.size
                    if w <= 0 or h <= 0 or (w * h) > MAX_INPUT_IMAGE_PIXELS:
                        raise ValueError(
                            f"Input image dimensions ({w}x{h} = {w * h} pixels) exceed "
                            f"{MAX_INPUT_IMAGE_PIXELS} pixel limit."
                        )
                    init_pil_image = opened_img.convert("RGB")
            except decompression_bomb_err as exc:
                raise ValueError(
                    f"Input image exceeds maximum allowed pixel bounds ({MAX_INPUT_IMAGE_PIXELS} pixels): {exc}"
                ) from exc

        with self._lock:
            cache_key = (
                self.model_id,
                init_pil_image is not None,
                cleaned_prompt,
                negative_prompt or "",
                float(guidance_scale) if guidance_scale is not None else -1.0,
            )
            if (
                self._pipe is not None
                and self._text_encoders_released
                and cache_key not in self._prompt_embed_cache
            ):
                self._release_pipe_unlocked()
            pipe = self._ensure_pipeline_loaded(has_input_image=init_pil_image is not None)
            combined_name = (
                f"{self.model_id} {self.model_path.name if self.model_path else ''} "
                f"{self._loaded_companion_repo or ''} {type(pipe).__name__}"
            ).lower()
            is_fast_distilled = any(
                tok in combined_name
                for tok in ("schnell", "klein", "distilled", "turbo", "lightning", "hyper", "lcm")
            )
            is_zero_cfg_distilled = any(
                tok in combined_name for tok in ("schnell", "sdxl-turbo", "sd-turbo")
            )

            is_qwen_image_21 = (
                self._loaded_family in ("qwen_image_21", "qwen-image-2.1")
                or "qwenimage21" in type(pipe).__name__.lower()
                or "qwen-image-2.1" in combined_name
                or "qwen_image_2.1" in combined_name
            )
            default_steps = (
                (4 if is_fast_distilled else (12 if is_qwen_image_21 else 20))
                if self.media_kind == "image"
                else (8 if is_fast_distilled else 20)
            )
            steps = max(1, int(num_inference_steps or default_steps))
            call_sig = inspect.signature(pipe.__call__)
            accepted = set(call_sig.parameters.keys())
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in call_sig.parameters.values()
            )

            call_kwargs: dict[str, Any] = {"prompt": cleaned_prompt}
            if "num_inference_steps" in accepted or has_var_kw:
                call_kwargs["num_inference_steps"] = steps
            if negative_prompt and ("negative_prompt" in accepted or has_var_kw):
                call_kwargs["negative_prompt"] = negative_prompt
            if guidance_scale is not None:
                if "guidance_scale" in accepted or has_var_kw:
                    call_kwargs["guidance_scale"] = float(guidance_scale)
                elif "true_cfg_scale" in accepted:
                    call_kwargs["true_cfg_scale"] = float(guidance_scale)
            elif is_zero_cfg_distilled and "guidance_scale" in accepted:
                call_kwargs["guidance_scale"] = 0.0
            if init_pil_image is not None and ("image" in accepted or has_var_kw):
                call_kwargs["image"] = init_pil_image

            if self.media_kind == "image":
                target_w = int(width or 512)
                target_h = int(height or 512)
                if init_pil_image is None:
                    if "width" in accepted:
                        call_kwargs["width"] = target_w
                    if "height" in accepted:
                        call_kwargs["height"] = target_h
            else:
                target_w = int(width or 480)
                target_h = int(height or 320)
                if "width" in accepted:
                    call_kwargs["width"] = target_w
                if "height" in accepted:
                    call_kwargs["height"] = target_h
                if "num_frames" in accepted:
                    # Wan / CogVideoX / LTX typically require `4*k + 1` frame counts (e.g. 17 or 25)
                    raw_frames = int(num_frames or 17)
                    snapped_frames = max(9, ((raw_frames - 1) // 4) * 4 + 1)
                    call_kwargs["num_frames"] = snapped_frames

            if "callback_on_step_end" in accepted:

                def _step_cb(
                    _p: Any,
                    step_idx: int,
                    _ts: Any,
                    cb_kwargs: dict[str, Any],
                ) -> dict[str, Any]:
                    if stop_event is not None and stop_event.is_set():
                        setattr(_p, "_interrupt", True)
                    if on_step is not None:
                        on_step(int(step_idx) + 1, steps)
                    return cb_kwargs

                call_kwargs["callback_on_step_end"] = _step_cb

            if init_pil_image is None and (
                self.max_ram_mb < 24576 or self._is_sequential_solo_enabled()
            ):
                self._try_preencode_and_release_text_encoders(
                    pipe=pipe,
                    cleaned_prompt=cleaned_prompt,
                    negative_prompt=negative_prompt,
                    call_kwargs=call_kwargs,
                    accepted=accepted,
                    cache_key=cache_key,
                )

            sequential_vae: Any | None = None
            denoiser_attrs = ("transformer", "unet", "mmdit")
            has_live_denoiser = any(
                getattr(pipe, attr, None) is not None for attr in denoiser_attrs
            )
            pipe_vae = getattr(pipe, "vae", None)
            if (
                init_pil_image is None
                and (self.max_ram_mb < 24576 or self._is_sequential_solo_enabled())
                and "output_type" in accepted
                and isinstance(pipe_vae, torch.nn.Module)
                and callable(getattr(pipe_vae, "decode", None))
                and has_live_denoiser
                and self._supports_sequential_solo_latent_decode(pipe, pipe_vae)
            ):
                sequential_vae = pipe_vae
                try:
                    sequential_vae.to("cpu")
                    self._flush_device_cache()
                except Exception:
                    pass
                call_kwargs["output_type"] = "latent"

            with torch.inference_mode():
                result = pipe(**call_kwargs)

            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("Media generation cancelled by user.")

            if sequential_vae is not None:
                raw_latents = getattr(result, "images", None)
                if raw_latents is None:
                    raw_latents = getattr(result, "frames", None)
                if isinstance(raw_latents, torch.Tensor):
                    if raw_latents.ndim == 3 and self._has_compatible_unpack_latents(pipe):
                        unpack_h = int(call_kwargs.get("height", target_h))
                        unpack_w = int(call_kwargs.get("width", target_w))
                        vae_scale_factor = self._resolve_pipe_vae_scale_factor(
                            pipe, sequential_vae
                        )
                        raw_latents = pipe._unpack_latents(
                            raw_latents, unpack_h, unpack_w, vae_scale_factor
                        )
                    if raw_latents.ndim not in (4, 5):
                        raise RuntimeError(
                            f"Sequential Solo pipeline '{type(pipe).__name__}' returned unsupported "
                            f"{raw_latents.ndim}D latent tensor of shape {tuple(raw_latents.shape)}."
                        )
                    image_processor = getattr(pipe, "image_processor", None)
                    for attr in denoiser_attrs:
                        if hasattr(pipe, attr) and getattr(pipe, attr, None) is not None:
                            setattr(pipe, attr, None)
                    had_pipe_ref = self._pipe is not None
                    self._release_pipe_unlocked()
                    if not had_pipe_ref:
                        self._flush_device_cache()
                    artifact = self._decode_sequential_solo_latents(
                        vae=sequential_vae,
                        latents=raw_latents,
                        image_processor=image_processor,
                    )
                    del sequential_vae
                    self._flush_device_cache()
                    return artifact

            prune_media_directory(self.media_dir)
            media_stem = f"gen_{secrets.token_hex(16)}"

            if self.media_kind == "image":
                images = getattr(result, "images", None)
                if _is_empty_media_output(images):
                    raise RuntimeError("Image generation pipeline returned no output images.")
                if isinstance(images, torch.Tensor):
                    if images.ndim != 4:
                        raise RuntimeError(
                            f"Image generation pipeline returned unexpected {images.ndim}D tensor output "
                            f"of shape {tuple(images.shape)}."
                        )
                    image_processor = getattr(pipe, "image_processor", None)
                    first_img: Any = None
                    if image_processor is not None and callable(
                        getattr(image_processor, "postprocess", None)
                    ):
                        try:
                            post_imgs = image_processor.postprocess(images, output_type="pil")
                            if not _is_empty_media_output(post_imgs):
                                first_img = post_imgs[0]
                        except Exception:
                            first_img = None
                    if first_img is None:
                        first_img = _tensor_image_to_hwc_numpy(images[0])
                elif isinstance(images, np.ndarray):
                    first_img = images[0] if images.ndim == 4 else images
                else:
                    first_img = images[0]
                filename = f"{media_stem}.png"
                out_path = self.media_dir / filename
                w, h = _save_pil_image_to_png(first_img, out_path)
                return GeneratedMediaArtifact(
                    media_id=media_stem,
                    filename=filename,
                    media_kind="image",
                    mime_type="image/png",
                    file_path=out_path,
                    width=w,
                    height=h,
                    num_frames=1,
                )

            raw_frames = getattr(result, "frames", None)
            if raw_frames is None:
                raw_frames = getattr(result, "images", None)
            if _is_empty_media_output(raw_frames):
                raise RuntimeError("Video generation pipeline returned no video frames.")
            # `result.frames` in diffusers video pipelines is often `list[list[PIL.Image]]` or `(B, F, H, W, C)`
            if isinstance(raw_frames, (list, tuple)) and raw_frames and isinstance(
                raw_frames[0], (list, tuple)
            ):
                frame_seq: Sequence[Any] = raw_frames[0]
            elif isinstance(raw_frames, np.ndarray) and raw_frames.ndim == 5:
                frame_seq = [raw_frames[0, i] for i in range(raw_frames.shape[1])]
            elif isinstance(raw_frames, torch.Tensor):
                if raw_frames.ndim != 5:
                    raise RuntimeError(
                        f"Video generation pipeline returned unexpected {raw_frames.ndim}D tensor output "
                        f"of shape {tuple(raw_frames.shape)}."
                    )
                if raw_frames.shape[-1] in (1, 3, 4):
                    vid_np = raw_frames[0].float().cpu().numpy()
                else:
                    vid_np = raw_frames[0].permute(1, 2, 3, 0).float().cpu().numpy()
                frame_seq = [vid_np[i] for i in range(vid_np.shape[0])]
            else:
                frame_seq = raw_frames

            filename = f"{media_stem}.mp4"
            out_path = self.media_dir / filename
            w, h, n_f = _save_frames_to_mp4(frame_seq, out_path, fps=12)
            return GeneratedMediaArtifact(
                media_id=media_stem,
                filename=filename,
                media_kind="video",
                mime_type="video/mp4",
                file_path=out_path,
                width=w,
                height=h,
                num_frames=n_f,
            )

    def _resolve_stage_repo_and_gguf(self) -> tuple[Path | None, str, str, dict[str, Any]]:
        """Resolve `(gguf_path_or_none, component_repo_or_dir, family, model_index_json)`."""
        effective_path = self.model_path
        if effective_path is not None and effective_path.is_dir():
            nested_weight = _find_primary_weight_file_in_dir(effective_path)
            if nested_weight is not None:
                effective_path = nested_weight

        gguf_path: Path | None = (
            effective_path
            if (effective_path is not None and effective_path.is_file() and effective_path.suffix.lower() == ".gguf")
            else None
        )
        family = self.media_graph.family
        if gguf_path is not None:
            _k, hdr_family, hdr_repo = _infer_gguf_media_family_from_header(gguf_path)
            if hdr_family:
                family = hdr_family
            comp_repo = _resolve_companion_diffusers_repo(
                family=family,
                model_id=self.model_id,
                model_path=gguf_path,
                header_base_repo=hdr_repo,
                has_input_image=False,
            )
        elif effective_path is not None and effective_path.is_dir():
            comp_repo = str(effective_path)
        else:
            comp_repo = self.model_id

        model_index: dict[str, Any] = {}
        repo_dir = Path(comp_repo)
        if repo_dir.is_dir() and (repo_dir / "model_index.json").is_file():
            try:
                model_index = json.loads((repo_dir / "model_index.json").read_text(encoding="utf-8"))
            except Exception:
                model_index = {}
        elif not is_offline_mode():
            try:
                from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

                idx_file = hf_hub_download(repo_id=comp_repo, filename="model_index.json")
                model_index = json.loads(Path(idx_file).read_text(encoding="utf-8"))
            except Exception:
                model_index = {}

        self._loaded_family = family
        self._loaded_companion_repo = comp_repo
        return gguf_path, comp_repo, family, model_index

    def _ensure_text_encoder_stage_loaded(self) -> dict[str, Any]:
        """Selectively load ONLY Tokenizer + Text Encoder(s) for distributed `text_encode` stage."""
        if self._te_components is not None:
            return self._te_components

        device, dtype = _select_diffusion_device_and_dtype()
        self._device, self._dtype = device, dtype
        _gguf, comp_repo, family, model_index = self._resolve_stage_repo_and_gguf()
        local_only = is_offline_mode() or Path(comp_repo).is_dir()

        import transformers  # type: ignore[import-not-found]
        from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]

        loaded: dict[str, Any] = {
            "family": family,
            "repo": comp_repo,
            "pipeline_class": model_index.get("_class_name"),
            "model_index": model_index,
        }
        for key in (
            "tokenizer",
            "tokenizer_2",
            "tokenizer_3",
            "text_encoder",
            "text_encoder_2",
            "text_encoder_3",
        ):
            spec = model_index.get(key)
            if not (isinstance(spec, list) and len(spec) >= 2 and isinstance(spec[1], str)):
                continue
            cls_name = spec[1]
            cls_obj = getattr(transformers, cls_name, None)
            if key.startswith("tokenizer"):
                loader = cls_obj if cls_obj is not None else AutoTokenizer
                loaded[key] = loader.from_pretrained(
                    comp_repo, subfolder=key, local_files_only=local_only
                )
            else:
                loader = cls_obj if cls_obj is not None else AutoModel
                model = loader.from_pretrained(
                    comp_repo,
                    subfolder=key,
                    torch_dtype=dtype,
                    local_files_only=local_only,
                )
                model.to(device)
                model.eval()
                loaded[key] = model

        self._te_components = loaded
        return loaded

    def _ensure_denoise_stage_loaded(self) -> dict[str, Any]:
        """Selectively load ONLY Scheduler + Transformer/UNet (and slice DiT blocks if split)."""
        if self._denoise_components is not None:
            return self._denoise_components

        blk_range = self.media_assignment.denoise_block_range
        dn_seg = next((s for s in self.media_graph.segments if s.stage_kind == "denoise"), None)
        if (
            blk_range is not None
            and dn_seg is not None
            and dn_seg.total_blocks > 0
            and (blk_range[0] > 0 or blk_range[1] < (dn_seg.total_blocks - 1))
            and not is_experimental_dit_block_sharding_enabled()
        ):
            raise ValueError(
                f"Multi-node DiT block slicing for '{self.model_id}' "
                f"(blocks {blk_range[0]}..{blk_range[1]}/{dn_seg.total_blocks}) is disabled in "
                "stabilization mode because per-step latent transfers saturate P2P links without "
                "reducing peak weight RAM. Assign one node with enough RAM to host the full "
                "Denoiser stage (Stage Sharding: Text Encoder -> Denoiser -> VAE), or run Solo "
                "sequential mode."
            )

        device, dtype = _select_diffusion_device_and_dtype()
        self._device, self._dtype = device, dtype
        gguf_path, comp_repo, family, model_index = self._resolve_stage_repo_and_gguf()
        local_only = is_offline_mode() or Path(comp_repo).is_dir()

        import diffusers  # type: ignore[import-not-found]

        sched_spec = model_index.get("scheduler")
        scheduler: Any = None
        if isinstance(sched_spec, list) and len(sched_spec) >= 2 and isinstance(sched_spec[1], str):
            sched_cls = getattr(diffusers, sched_spec[1], None)
            if sched_cls is not None:
                scheduler = sched_cls.from_pretrained(
                    comp_repo, subfolder="scheduler", local_files_only=local_only
                )

        comp_key = "unet" if ("unet" in model_index and "transformer" not in model_index) else "transformer"
        spec = model_index.get(comp_key)
        comp_cls = (
            getattr(diffusers, spec[1], None)
            if (isinstance(spec, list) and len(spec) >= 2 and isinstance(spec[1], str))
            else None
        )
        if comp_cls is None:
            if family in ("flux2", "flux-2"):
                comp_cls = getattr(diffusers, "Flux2Transformer2DModel")
            elif family == "flux":
                comp_cls = getattr(diffusers, "FluxTransformer2DModel")
            elif family in ("qwen_image_21", "qwen-image-2.1"):
                comp_cls = getattr(diffusers, "QwenImage21Transformer2DModel")
            elif family == "qwen_image":
                comp_cls = getattr(diffusers, "QwenImageTransformer2DModel")
            elif family == "sd3":
                comp_cls = getattr(diffusers, "SD3Transformer2DModel")
            elif family == "wan":
                comp_cls = getattr(diffusers, "WanTransformer3DModel")
            elif family in ("cogvideo", "cogvideox"):
                comp_cls = getattr(diffusers, "CogVideoXTransformer3DModel")

        model_obj: Any
        if gguf_path is not None and comp_cls is not None and hasattr(comp_cls, "from_single_file"):
            from diffusers import GGUFQuantizationConfig  # type: ignore[import-not-found]

            quant_cfg = GGUFQuantizationConfig(compute_dtype=dtype)
            model_obj = self._load_single_file_transformer(
                comp_cls, gguf_path, quant_cfg, dtype, comp_repo, subfolder=comp_key
            )
        elif comp_cls is not None:
            model_obj = comp_cls.from_pretrained(
                comp_repo,
                subfolder=comp_key,
                torch_dtype=dtype,
                local_files_only=local_only,
            )
        else:
            raise RuntimeError(f"Could not resolve denoiser component class for '{self.model_id}'.")

        sharded_dit: ShardedDiTModule | None = None
        blk_range = self.media_assignment.denoise_block_range
        dn_seg = next((s for s in self.media_graph.segments if s.stage_kind == "denoise"), None)
        if (
            blk_range is not None
            and dn_seg is not None
            and dn_seg.total_blocks > 0
            and (blk_range[0] > 0 or blk_range[1] < (dn_seg.total_blocks - 1))
        ):
            is_first = blk_range[0] == 0
            is_last = blk_range[1] >= (dn_seg.total_blocks - 1)
            try:
                sharded_dit = ShardedDiTModule.slice_in_place(
                    model_obj,
                    block_start=blk_range[0],
                    block_end=blk_range[1],
                    is_first=is_first,
                    is_last=is_last,
                )
            except Exception as slice_exc:
                logger.debug("Could not slice DiT blocks (%s); using full denoiser.", slice_exc)

        model_obj.to(device)
        model_obj.eval()
        self._denoise_components = {
            "family": family,
            "repo": comp_repo,
            "pipeline_class": model_index.get("_class_name"),
            "scheduler": scheduler,
            "denoiser": model_obj,
            "sharded_dit": sharded_dit,
            "comp_key": comp_key,
        }
        return self._denoise_components

    def _ensure_vae_stage_loaded(self) -> dict[str, Any]:
        """Selectively load ONLY the VAE decoder component for distributed `vae_decode` stage."""
        if self._vae_components is not None:
            return self._vae_components

        device, dtype = _select_diffusion_device_and_dtype()
        self._device, self._dtype = device, dtype
        _gguf, comp_repo, family, model_index = self._resolve_stage_repo_and_gguf()
        local_only = is_offline_mode() or Path(comp_repo).is_dir()

        import diffusers  # type: ignore[import-not-found]

        vae_spec = model_index.get("vae")
        vae_cls = (
            getattr(diffusers, vae_spec[1], None)
            if (isinstance(vae_spec, list) and len(vae_spec) >= 2 and isinstance(vae_spec[1], str))
            else None
        )
        if vae_cls is None:
            vae_cls = getattr(diffusers, "AutoencoderKL")
        vae = vae_cls.from_pretrained(
            comp_repo,
            subfolder="vae",
            torch_dtype=dtype,
            local_files_only=local_only,
        )
        vae.to(device)
        vae.eval()
        enable_tiling = getattr(vae, "enable_tiling", None)
        if callable(enable_tiling):
            try:
                enable_tiling()
            except Exception:
                pass
        self._vae_components = {"family": family, "vae": vae}
        return self._vae_components

    @staticmethod
    def _tensors_to_numpy(tensors: dict[str, Any]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, v in tensors.items():
            if isinstance(v, np.ndarray):
                out[k] = v
            elif isinstance(v, torch.Tensor):
                t = v.detach().cpu()
                if t.dtype == torch.bfloat16:
                    t = t.float()
                out[k] = np.ascontiguousarray(t.numpy())
            else:
                out[k] = np.ascontiguousarray(np.asarray(v))
        return out

    def _tensors_from_numpy(self, tensors: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, arr in tensors.items():
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(device=self._device)
            if t.is_floating_point():
                t = t.to(dtype=self._dtype)
            out[k] = t
        return out

    def run_text_encode_stage(
        self,
        *,
        prompt: str,
        negative_prompt: str | None = None,
        input_image_urls: list[str] | None = None,
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        num_frames: int | None = None,
        guidance_scale: float | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Encode text prompt(s) into compact NumPy embeddings for downstream DENOISE peers."""
        _ = input_image_urls
        cleaned_prompt = prompt.strip() or "High quality detailed scene"
        combined_name = f"{self.model_id} {self.model_path.name if self.model_path else ''}".lower()
        is_fast_distilled = any(
            tok in combined_name
            for tok in ("schnell", "klein", "distilled", "turbo", "lightning", "hyper", "lcm")
        )
        default_steps = (4 if is_fast_distilled else 20) if self.media_kind == "image" else (8 if is_fast_distilled else 20)
        steps = max(1, int(num_inference_steps or default_steps))
        target_w = int(width or (512 if self.media_kind == "image" else 480))
        target_h = int(height or (512 if self.media_kind == "image" else 320))

        with self._lock:
            comps = self._ensure_text_encoder_stage_loaded()
            effective_cfg = (
                float(guidance_scale)
                if guidance_scale is not None
                else (0.0 if is_fast_distilled else 4.5)
            )
            np_tensors = self._encode_prompt_with_stage_components(
                comps=comps,
                cleaned_prompt=cleaned_prompt,
                negative_prompt=negative_prompt,
                guidance_scale=effective_cfg,
            )

        meta: dict[str, Any] = {
            "prompt": cleaned_prompt,
            "negative_prompt": negative_prompt,
            "width": target_w,
            "height": target_h,
            "steps": steps,
            "num_frames": num_frames or 17,
            "guidance_scale": effective_cfg,
            "family": comps.get("family", self.media_graph.family),
            "media_kind": self.media_kind,
        }
        return np_tensors, meta

    def _encode_prompt_with_stage_components(
        self,
        *,
        comps: dict[str, Any],
        cleaned_prompt: str,
        negative_prompt: str | None,
        guidance_scale: float,
    ) -> dict[str, np.ndarray]:
        """Encode prompt(s) using canonical diffusers encode_prompt when available, else fallback."""
        import inspect

        pipe_cls_name = comps.get("pipeline_class")
        if isinstance(pipe_cls_name, str) and pipe_cls_name:
            try:
                import diffusers  # type: ignore[import-not-found]

                pipe_cls = getattr(diffusers, pipe_cls_name, None)
                if pipe_cls is not None and callable(getattr(pipe_cls, "encode_prompt", None)):
                    init_params = set(inspect.signature(pipe_cls.__init__).parameters.keys())
                    shell_kw: dict[str, Any] = {}
                    for attr_name in init_params:
                        if attr_name in ("self", "args", "kwargs"):
                            continue
                        shell_kw[attr_name] = comps.get(attr_name)
                    shell_pipe = pipe_cls(**shell_kw)
                    enc_fn = getattr(shell_pipe, "encode_prompt")
                    enc_params = inspect.signature(enc_fn).parameters
                    enc_kw: dict[str, Any] = {"prompt": cleaned_prompt}
                    if "device" in enc_params:
                        enc_kw["device"] = self._device
                    if "dtype" in enc_params:
                        enc_kw["dtype"] = self._dtype
                    do_cfg = bool(negative_prompt) or guidance_scale > 1.0
                    if "do_classifier_free_guidance" in enc_params:
                        enc_kw["do_classifier_free_guidance"] = do_cfg
                    if negative_prompt and "negative_prompt" in enc_params:
                        enc_kw["negative_prompt"] = negative_prompt
                    call_params = set(inspect.signature(pipe_cls.__call__).parameters.keys())
                    with torch.inference_mode():
                        encoded_out = enc_fn(**enc_kw)
                    mapped = self._map_encode_prompt_outputs(
                        shell_pipe,
                        encoded_out,
                        call_params | {"prompt_embeds", "pooled_prompt_embeds", "text_ids"},
                        is_negative=False,
                    )
                    if mapped and "prompt_embeds" in mapped:
                        return self._tensors_to_numpy(mapped)
            except Exception as exc:
                logger.debug(
                    "Canonical diffusers encode_prompt stage shell fell back for '%s': %s",
                    self.model_id,
                    exc,
                )

        tok1 = comps.get("tokenizer")
        te1 = comps.get("text_encoder")
        tok2 = comps.get("tokenizer_2")
        te2 = comps.get("text_encoder_2")

        encoded: dict[str, torch.Tensor] = {}
        with torch.inference_mode():
            if tok2 is not None and te2 is not None:
                max_len_2 = int(getattr(tok2, "model_max_length", 512) or 512)
                max_len_2 = min(max_len_2, 512)
                inputs_2 = tok2(
                    cleaned_prompt,
                    padding="max_length",
                    max_length=max_len_2,
                    truncation=True,
                    return_tensors="pt",
                )
                out_2 = te2(inputs_2.input_ids.to(self._device), output_hidden_states=False)
                encoded["prompt_embeds"] = out_2[0]
                if tok1 is not None and te1 is not None:
                    inputs_1 = tok1(
                        cleaned_prompt,
                        padding="max_length",
                        max_length=min(int(getattr(tok1, "model_max_length", 77) or 77), 77),
                        truncation=True,
                        return_tensors="pt",
                    )
                    out_1 = te1(inputs_1.input_ids.to(self._device), output_hidden_states=False)
                    if hasattr(out_1, "pooler_output") and out_1.pooler_output is not None:
                        encoded["pooled_prompt_embeds"] = out_1.pooler_output
            elif tok1 is not None and te1 is not None:
                max_len_1 = min(int(getattr(tok1, "model_max_length", 512) or 512), 512)
                inputs_1 = tok1(
                    cleaned_prompt,
                    padding="max_length",
                    max_length=max_len_1,
                    truncation=True,
                    return_tensors="pt",
                )
                out_1 = te1(inputs_1.input_ids.to(self._device), output_hidden_states=False)
                encoded["prompt_embeds"] = out_1[0]
                if hasattr(out_1, "pooler_output") and out_1.pooler_output is not None:
                    encoded["pooled_prompt_embeds"] = out_1.pooler_output
            else:
                raise RuntimeError(f"No tokenizer/text_encoder loaded for '{self.model_id}'.")

            if negative_prompt and tok1 is not None and te1 is not None:
                neg_tok = tok2 if (tok2 is not None and te2 is not None) else tok1
                neg_te = te2 if (tok2 is not None and te2 is not None) else te1
                neg_len = min(int(getattr(neg_tok, "model_max_length", 512) or 512), 512)
                neg_in = neg_tok(
                    negative_prompt,
                    padding="max_length",
                    max_length=neg_len,
                    truncation=True,
                    return_tensors="pt",
                )
                neg_out = neg_te(neg_in.input_ids.to(self._device), output_hidden_states=False)
                encoded["negative_prompt_embeds"] = neg_out[0]

            return self._tensors_to_numpy(encoded)

    def run_denoise_step_shard(
        self,
        tensors: dict[str, np.ndarray],
        metadata: dict[str, Any],
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Execute a partial DiT block slice on a middle or tail denoiser peer."""
        with self._lock:
            comps = self._ensure_denoise_stage_loaded()
            sharded_dit: ShardedDiTModule | None = comps.get("sharded_dit")
            if sharded_dit is None:
                raise RuntimeError("Denoiser stage is not configured as a sharded DiT block slice.")
            with torch.inference_mode():
                torch_in = self._tensors_from_numpy(tensors)
                torch_out = sharded_dit.forward_shard(torch_in, metadata)
                return self._tensors_to_numpy(torch_out), dict(metadata)

    def run_denoise_stage(
        self,
        conditioning_tensors: dict[str, np.ndarray],
        metadata: dict[str, Any],
        *,
        remote_block_hop: Callable[
            [dict[str, np.ndarray], dict[str, Any], int, int],
            dict[str, np.ndarray],
        ]
        | None = None,
        on_step: Callable[[int, int], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Execute Diffusion scheduler loop locally or across DiT-sharded peers."""
        width = int(metadata.get("width") or 512)
        height = int(metadata.get("height") or 512)
        steps = max(1, int(metadata.get("steps") or 4))

        with self._lock:
            comps = self._ensure_denoise_stage_loaded()
            scheduler = comps.get("scheduler")
            denoiser = comps["denoiser"]
            sharded_dit: ShardedDiTModule | None = comps.get("sharded_dit")
            if sharded_dit is not None and not sharded_dit.is_first:
                raise RuntimeError("Non-first DiT denoiser shard cannot drive the scheduler loop.")
            t_cfg = getattr(denoiser, "config", None)
            in_channels = int(getattr(t_cfg, "in_channels", 16) or 16)
            lat_h = max(8, height // 8)
            lat_w = max(8, width // 8)

            torch_cond = self._tensors_from_numpy(conditioning_tensors)
            pipe_cls_name = comps.get("pipeline_class")
            if (
                sharded_dit is None
                and isinstance(pipe_cls_name, str)
                and pipe_cls_name
                and "prompt_embeds" in torch_cond
            ):
                canonical_latents = self._try_canonical_denoise_stage(
                    comps=comps,
                    pipe_cls_name=pipe_cls_name,
                    torch_cond=torch_cond,
                    metadata=metadata,
                    width=width,
                    height=height,
                    steps=steps,
                    on_step=on_step,
                    stop_event=stop_event,
                )
                if canonical_latents is not None:
                    out_np = self._tensors_to_numpy({"latents": canonical_latents})
                    return out_np, {**metadata, "steps": steps}

            prompt_embeds = torch_cond["prompt_embeds"]
            pooled = torch_cond.get("pooled_prompt_embeds")
            batch_size = int(prompt_embeds.shape[0])

            latents = torch.randn(
                (batch_size, in_channels, lat_h, lat_w),
                device=self._device,
                dtype=self._dtype,
            )
            if scheduler is not None:
                set_ts_sig = inspect.signature(scheduler.set_timesteps).parameters
                if "mu" in set_ts_sig:
                    scheduler.set_timesteps(steps, device=self._device, mu=0.5)
                else:
                    scheduler.set_timesteps(steps, device=self._device)
                timesteps = list(scheduler.timesteps)
            else:
                timesteps = [torch.tensor([1000 - int((1000 * i) / steps)], device=self._device) for i in range(steps)]

            is_flux_like = comps.get("family") in ("flux", "flux2", "flux3")
            with torch.inference_mode():
                for step_idx, t in enumerate(timesteps):
                    if stop_event is not None and stop_event.is_set():
                        raise RuntimeError("Distributed denoising cancelled by user.")
                    t_batch = t.expand(batch_size) if getattr(t, "ndim", 0) == 0 else t
                    if sharded_dit is not None and not sharded_dit.is_last:
                        step_in = {
                            "hidden_states": latents,
                            "encoder_hidden_states": prompt_embeds,
                            "timestep": t_batch,
                        }
                        if pooled is not None:
                            step_in["pooled_projections"] = pooled
                        partial_out = sharded_dit.forward_shard(step_in, metadata)
                        if remote_block_hop is None:
                            raise RuntimeError(
                                "Partial DiT denoiser shard requires downstream peer callback."
                            )
                        tail_np = remote_block_hop(
                            self._tensors_to_numpy(partial_out),
                            dict(metadata),
                            step_idx,
                            len(timesteps),
                        )
                        noise_pred = self._tensors_from_numpy(tail_np)["noise_pred"]
                    else:
                        dn_params = inspect.signature(denoiser.forward).parameters
                        call_kw: dict[str, Any] = {
                            "hidden_states" if "hidden_states" in dn_params else "sample": latents,
                            "encoder_hidden_states": prompt_embeds,
                            "timestep": t_batch / 1000.0 if is_flux_like else t_batch,
                        }
                        if "pooled_projections" in dn_params and pooled is not None:
                            call_kw["pooled_projections"] = pooled
                        if "return_dict" in dn_params:
                            call_kw["return_dict"] = False
                        out = denoiser(**call_kw)
                        noise_pred = out[0] if isinstance(out, (tuple, list)) else out.sample

                    if scheduler is not None:
                        latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                    else:
                        latents = latents - (noise_pred / float(len(timesteps)))

                    if on_step is not None:
                        on_step(step_idx + 1, len(timesteps))

            out_np = self._tensors_to_numpy({"latents": latents})
        out_meta = {**metadata, "steps": len(timesteps)}
        return out_np, out_meta

    def run_vae_decode_stage(
        self,
        latent_tensors: dict[str, np.ndarray],
        metadata: dict[str, Any],
    ) -> GeneratedMediaArtifact:
        """Decode final denoised latents via VAE into a PNG image or MP4 video artifact."""
        with self._lock:
            comps = self._ensure_vae_stage_loaded()
            vae = comps["vae"]
            latents = self._tensors_from_numpy(latent_tensors)["latents"]
            with torch.inference_mode():
                scaled = self._denormalize_vae_latents(vae, latents)
                decoded = vae.decode(scaled, return_dict=False)[0]
                if self.media_kind == "image" and decoded.ndim == 5:
                    decoded = decoded[:, :, 0]
                if decoded.ndim == 4:
                    img = ((decoded[0].clamp(-1, 1) + 1.0) / 2.0).permute(1, 2, 0).float().cpu().numpy()
                    prune_media_directory(self.media_dir)
                    stem = f"gen_{secrets.token_hex(16)}"
                    out_path = self.media_dir / f"{stem}.png"
                    w, h = _save_pil_image_to_png(img, out_path)
                    return GeneratedMediaArtifact(
                        media_id=stem,
                        filename=f"{stem}.png",
                        media_kind="image",
                        mime_type="image/png",
                        file_path=out_path,
                        width=w,
                        height=h,
                        num_frames=1,
                    )
                vid = ((decoded[0].clamp(-1, 1) + 1.0) / 2.0).float().cpu().numpy()
                frames = [np.transpose(vid[:, t], (1, 2, 0)) for t in range(vid.shape[1])]
                prune_media_directory(self.media_dir)
                stem = f"gen_{secrets.token_hex(16)}"
                out_path = self.media_dir / f"{stem}.mp4"
                w, h, n_f = _save_frames_to_mp4(frames, out_path, fps=12)
                return GeneratedMediaArtifact(
                    media_id=stem,
                    filename=f"{stem}.mp4",
                    media_kind="video",
                    mime_type="video/mp4",
                    file_path=out_path,
                    width=w,
                    height=h,
                    num_frames=n_f,
                )

    @staticmethod
    def _is_sequential_solo_enabled() -> bool:
        """Return True when true stage-by-stage sequential Solo offload is enabled."""
        val = os.getenv("SHARDAI_SEQUENTIAL_SOLO_DIFFUSION", "1").strip().lower()
        return val not in ("0", "false", "no", "off")

    @staticmethod
    def _has_compatible_unpack_latents(pipe: Any) -> bool:
        """Return True when `pipe._unpack_latents` accepts `(latents, height, width, vae_scale_factor)`."""
        unpack_fn = getattr(pipe, "_unpack_latents", None)
        if not callable(unpack_fn):
            return False
        try:
            sig = inspect.signature(unpack_fn)
        except (TypeError, ValueError):
            return False
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_var_pos = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        required_pos = [p for p in params if p.default is inspect.Parameter.empty]
        if not has_var_pos and len(params) < 4:
            return False
        if len(required_pos) > 4:
            return False
        if len(params) >= 4 and not has_var_pos:
            if params[1].name in ("num_frames", "latent_num_frames"):
                return False
        return True

    @classmethod
    def _supports_sequential_solo_latent_decode(cls, pipe: Any, pipe_vae: Any) -> bool:
        """Return True when `pipe` produces latents decodable by `_decode_sequential_solo_latents`."""
        pipe_name = type(pipe).__name__.lower()
        vae_name = type(pipe_vae).__name__.lower()
        vae_cfg = getattr(pipe_vae, "config", None)

        # Flux2 / Flux2Klein require internal `latent_ids` + `vae.bn` + `_unpatchify_latents`.
        if (
            "flux2" in pipe_name
            or "flux2" in vae_name
            or callable(getattr(pipe, "_unpack_latents_with_ids", None))
            or callable(getattr(pipe, "_unpatchify_latents", None))
            or (
                hasattr(pipe_vae, "bn")
                and getattr(vae_cfg, "batch_norm_eps", None) is not None
            )
        ):
            return False

        # LTX / LTX2 / CogVideoX require pipeline-internal metadata or audio/timestep decode state.
        if (
            "ltx" in pipe_name
            or "ltx" in vae_name
            or "cogvideo" in pipe_name
            or "cogvideo" in vae_name
            or callable(getattr(pipe, "_denormalize_latents", None))
        ):
            return False

        if hasattr(pipe, "_unpack_latents"):
            return cls._has_compatible_unpack_latents(pipe)

        # Packed-latent Flux / QwenImage pipeline classes without `_unpack_latents` must decode natively.
        if "flux" in pipe_name or "qwen" in pipe_name:
            return False

        return True

    @staticmethod
    def _resolve_pipe_vae_scale_factor(pipe: Any, vae: Any) -> int:
        """Resolve spatial VAE downsampling factor for `_unpack_latents`."""
        raw_factor = getattr(pipe, "vae_scale_factor", None)
        if isinstance(raw_factor, (int, float)) and raw_factor > 0:
            return int(raw_factor)
        vae_cfg = getattr(vae, "config", None)
        spatial = getattr(vae_cfg, "scale_factor_spatial", None)
        if isinstance(spatial, (int, float)) and spatial > 0:
            return int(spatial)
        block_out = getattr(vae_cfg, "block_out_channels", None)
        if isinstance(block_out, (list, tuple)) and len(block_out) >= 1:
            return int(2 ** (len(block_out) - 1))
        dim_mult = getattr(vae_cfg, "dim_mult", None)
        if isinstance(dim_mult, (list, tuple)) and len(dim_mult) >= 1:
            return int(2 ** (len(dim_mult) - 1))
        return 8

    @staticmethod
    def _denormalize_vae_latents(vae: Any, latents: torch.Tensor) -> torch.Tensor:
        """Denormalize denoised latents using per-channel `latents_mean`/`latents_std` or scalar scaling."""
        vae_cfg = getattr(vae, "config", None)
        raw_mean = getattr(vae_cfg, "latents_mean", None)
        if raw_mean is None:
            raw_mean = getattr(vae, "latents_mean", None)
        raw_std = getattr(vae_cfg, "latents_std", None)
        if raw_std is None:
            raw_std = getattr(vae, "latents_std", None)

        raw_scaling = getattr(vae_cfg, "scaling_factor", None)
        scaling = float(raw_scaling) if raw_scaling not in (None, 0, 0.0) else 1.0

        if raw_mean is not None and raw_std is not None:
            mean_t = torch.as_tensor(raw_mean, device=latents.device, dtype=latents.dtype)
            std_t = torch.as_tensor(raw_std, device=latents.device, dtype=latents.dtype)
            if mean_t.ndim == 1 and latents.ndim >= 2:
                channels = latents.shape[1]
                if mean_t.numel() == channels or mean_t.numel() == 1:
                    mean_t = mean_t.view(1, mean_t.numel(), *([1] * (latents.ndim - 2)))
                if std_t.numel() == channels or std_t.numel() == 1:
                    std_t = std_t.view(1, std_t.numel(), *([1] * (latents.ndim - 2)))
            return (latents * std_t) / scaling + mean_t

        raw_shift = getattr(vae_cfg, "shift_factor", None)
        shift = float(raw_shift) if raw_shift is not None else 0.0
        return (latents / scaling) + shift

    def _decode_sequential_solo_latents(
        self,
        *,
        vae: Any,
        latents: torch.Tensor,
        image_processor: Any | None = None,
    ) -> GeneratedMediaArtifact:
        """Decode denoised latents using an isolated VAE stage and immediately release it."""
        enable_tiling = getattr(vae, "enable_tiling", None)
        if callable(enable_tiling):
            try:
                enable_tiling()
            except Exception:
                pass
        vae.to(self._device)
        vae.eval()
        vae_dtype = next(vae.parameters()).dtype if any(True for _ in vae.parameters()) else self._dtype
        with torch.inference_mode():
            lat = latents.to(device=self._device, dtype=vae_dtype)
            scaled = self._denormalize_vae_latents(vae, lat)
            decoded = vae.decode(scaled, return_dict=False)[0]
        try:
            vae.to("cpu")
        except Exception:
            pass

        if self.media_kind == "image" and decoded.ndim == 5:
            decoded = decoded[:, :, 0]

        prune_media_directory(self.media_dir)
        stem = f"gen_{secrets.token_hex(16)}"
        if self.media_kind == "image" or decoded.ndim == 4:
            pil_or_arr: Any
            if image_processor is not None and callable(getattr(image_processor, "postprocess", None)):
                try:
                    post_imgs = image_processor.postprocess(decoded, output_type="pil")
                    pil_or_arr = post_imgs[0] if not _is_empty_media_output(post_imgs) else None
                except Exception:
                    pil_or_arr = None
            else:
                pil_or_arr = None
            if pil_or_arr is None:
                pil_or_arr = (
                    ((decoded[0].clamp(-1, 1) + 1.0) / 2.0)
                    .permute(1, 2, 0)
                    .float()
                    .cpu()
                    .numpy()
                )
            out_path = self.media_dir / f"{stem}.png"
            w, h = _save_pil_image_to_png(pil_or_arr, out_path)
            return GeneratedMediaArtifact(
                media_id=stem,
                filename=f"{stem}.png",
                media_kind="image",
                mime_type="image/png",
                file_path=out_path,
                width=w,
                height=h,
                num_frames=1,
            )

        vid = ((decoded[0].clamp(-1, 1) + 1.0) / 2.0).float().cpu().numpy()
        frames = [np.transpose(vid[:, t], (1, 2, 0)) for t in range(vid.shape[1])]
        out_path = self.media_dir / f"{stem}.mp4"
        w, h, n_f = _save_frames_to_mp4(frames, out_path, fps=12)
        return GeneratedMediaArtifact(
            media_id=stem,
            filename=f"{stem}.mp4",
            media_kind="video",
            mime_type="video/mp4",
            file_path=out_path,
            width=w,
            height=h,
            num_frames=n_f,
        )

    def _try_canonical_denoise_stage(
        self,
        *,
        comps: dict[str, Any],
        pipe_cls_name: str,
        torch_cond: dict[str, torch.Tensor],
        metadata: dict[str, Any],
        width: int,
        height: int,
        steps: int,
        on_step: Callable[[int, int], None] | None,
        stop_event: threading.Event | None,
    ) -> torch.Tensor | None:
        """Execute canonical diffusers Stage-Split denoising (`output_type='latent'`) if supported."""
        import inspect

        try:
            import diffusers  # type: ignore[import-not-found]

            pipe_cls = getattr(diffusers, pipe_cls_name, None)
            if pipe_cls is None:
                return None
            init_params = set(inspect.signature(pipe_cls.__init__).parameters.keys())
            comp_key = str(comps.get("comp_key") or "transformer")
            shell_kw: dict[str, Any] = {}
            for attr_name in init_params:
                if attr_name in ("self", "args", "kwargs"):
                    continue
                if attr_name == comp_key:
                    shell_kw[attr_name] = comps["denoiser"]
                elif attr_name == "scheduler":
                    shell_kw[attr_name] = comps.get("scheduler")
                else:
                    shell_kw[attr_name] = None
            shell_pipe = pipe_cls(**shell_kw)
            call_params = set(inspect.signature(shell_pipe.__call__).parameters.keys())
            if "output_type" not in call_params or "prompt_embeds" not in call_params:
                return None

            call_kw: dict[str, Any] = {
                "num_inference_steps": steps,
                "output_type": "latent",
            }
            for cond_key, tensor in torch_cond.items():
                if cond_key in call_params:
                    call_kw[cond_key] = tensor
            if "width" in call_params:
                call_kw["width"] = width
            if "height" in call_params:
                call_kw["height"] = height
            if self.media_kind == "video" and "num_frames" in call_params:
                raw_frames = int(metadata.get("num_frames") or 17)
                call_kw["num_frames"] = max(9, ((raw_frames - 1) // 4) * 4 + 1)
            cfg = metadata.get("guidance_scale")
            if cfg is not None:
                if "guidance_scale" in call_params:
                    call_kw["guidance_scale"] = float(cfg)
                elif "true_cfg_scale" in call_params:
                    call_kw["true_cfg_scale"] = float(cfg)
            if "callback_on_step_end" in call_params:

                def _cb(_p: Any, step_idx: int, _ts: Any, cb_kw: dict[str, Any]) -> dict[str, Any]:
                    if stop_event is not None and stop_event.is_set():
                        setattr(_p, "_interrupt", True)
                    if on_step is not None:
                        on_step(int(step_idx) + 1, steps)
                    return cb_kw

                call_kw["callback_on_step_end"] = _cb

            with torch.inference_mode():
                result = shell_pipe(**call_kw)
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("Distributed denoising cancelled by user.")
            lat = getattr(result, "images", None)
            if lat is None:
                lat = getattr(result, "frames", None)
            if isinstance(lat, torch.Tensor):
                return lat
        except RuntimeError:
            raise
        except Exception as exc:
            logger.debug(
                "Canonical diffusers Stage-Split denoiser shell fell back for '%s': %s",
                self.model_id,
                exc,
            )
        return None

    @staticmethod
    def _flush_device_cache() -> None:
        """Reclaim freed PyTorch weights across CPU, CUDA, and Apple Silicon MPS."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif (
            hasattr(torch, "mps")
            and hasattr(torch.mps, "empty_cache")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            torch.mps.empty_cache()

    def _map_encode_prompt_outputs(
        self,
        pipe: Any,
        encoded: Any,
        accepted: set[str],
        *,
        is_negative: bool = False,
    ) -> dict[str, torch.Tensor] | None:
        """Map `pipe.encode_prompt(...)` return tuple onto pipeline `__call__` embedding kwargs."""
        if isinstance(encoded, torch.Tensor):
            items: tuple[Any, ...] = (encoded,)
        elif isinstance(encoded, tuple):
            items = encoded
        else:
            return None

        if not items or not isinstance(items[0], torch.Tensor):
            return None

        pipe_name = type(pipe).__name__.lower()
        family = (self._loaded_family or "").lower()
        mapped: dict[str, torch.Tensor] = {}

        def _assign_if_tensor(key: str, val: Any) -> None:
            if isinstance(val, torch.Tensor) and key in accepted:
                mapped[key] = val

        if is_negative:
            _assign_if_tensor("negative_prompt_embeds", items[0])
            if len(items) >= 2:
                if "qwen" in pipe_name or "qwen" in family or "ltx" in pipe_name or "ltx" in family:
                    mask_key = (
                        "negative_prompt_attention_mask"
                        if "negative_prompt_attention_mask" in accepted
                        else "negative_prompt_embeds_mask"
                    )
                    _assign_if_tensor(mask_key, items[1])
                else:
                    _assign_if_tensor("negative_pooled_prompt_embeds", items[1])
            return mapped if "negative_prompt_embeds" in mapped else None

        _assign_if_tensor("prompt_embeds", items[0])
        if "prompt_embeds" not in mapped:
            return None

        if "flux2" in pipe_name or "flux2" in family:
            # Flux2Pipeline.encode_prompt -> (prompt_embeds, text_ids)
            return mapped
        if "flux" in pipe_name or family == "flux":
            # FluxPipeline.encode_prompt -> (prompt_embeds, pooled_prompt_embeds, text_ids)
            if len(items) >= 2:
                _assign_if_tensor("pooled_prompt_embeds", items[1])
            return mapped
        if "qwen" in pipe_name or "qwen" in family:
            # QwenImagePipeline.encode_prompt -> (prompt_embeds, prompt_embeds_mask)
            if len(items) >= 2:
                _assign_if_tensor("prompt_embeds_mask", items[1])
            return mapped
        if "wan" in pipe_name or family == "wan":
            # WanPipeline.encode_prompt -> (prompt_embeds, negative_prompt_embeds)
            if len(items) >= 2:
                _assign_if_tensor("negative_prompt_embeds", items[1])
            return mapped
        if "stablediffusion3" in pipe_name or family == "sd3":
            # SD3.encode_prompt -> (prompt_embeds, negative_prompt_embeds, pooled, negative_pooled)
            if len(items) >= 2:
                _assign_if_tensor("negative_prompt_embeds", items[1])
            if len(items) >= 3:
                _assign_if_tensor("pooled_prompt_embeds", items[2])
            if len(items) >= 4:
                _assign_if_tensor("negative_pooled_prompt_embeds", items[3])
            return mapped
        if "ltx" in pipe_name or "ltx" in family:
            # LTX.encode_prompt -> (prompt_embeds, prompt_attention_mask, neg_embeds, neg_mask)
            if len(items) >= 2:
                _assign_if_tensor("prompt_attention_mask", items[1])
            if len(items) >= 3:
                _assign_if_tensor("negative_prompt_embeds", items[2])
            if len(items) >= 4:
                _assign_if_tensor("negative_prompt_attention_mask", items[3])
            return mapped

        if len(items) == 1:
            return mapped
        if len(items) == 2 and isinstance(items[1], torch.Tensor):
            if "pooled_prompt_embeds" in accepted and items[1].ndim == 2:
                mapped["pooled_prompt_embeds"] = items[1]
                return mapped
            if "prompt_embeds_mask" in accepted:
                mapped["prompt_embeds_mask"] = items[1]
                return mapped
            if "negative_prompt_embeds" in accepted and items[1].shape == items[0].shape:
                mapped["negative_prompt_embeds"] = items[1]
                return mapped
        return None

    def _try_preencode_and_release_text_encoders(
        self,
        *,
        pipe: Any,
        cleaned_prompt: str,
        negative_prompt: str | None,
        call_kwargs: dict[str, Any],
        accepted: set[str],
        cache_key: tuple[Any, ...],
    ) -> None:
        """Encode prompt once, cache embeddings, and drop text encoders before DiT denoising."""
        if "prompt_embeds" not in accepted:
            return

        cached = self._prompt_embed_cache.get(cache_key)
        if cached is not None:
            self._prompt_embed_cache.move_to_end(cache_key)
            for k, tensor_cpu in cached.items():
                if k in accepted:
                    target_dtype = self._dtype if tensor_cpu.is_floating_point() else tensor_cpu.dtype
                    call_kwargs[k] = tensor_cpu.to(device=self._device, dtype=target_dtype)
            call_kwargs.pop("prompt", None)
            call_kwargs.pop("negative_prompt", None)
            return

        encode_fn = getattr(pipe, "encode_prompt", None)
        te_attrs = ("text_encoder", "text_encoder_2", "text_encoder_3")
        has_live_te = any(getattr(pipe, attr, None) is not None for attr in te_attrs)
        if not callable(encode_fn) or not has_live_te:
            return

        try:
            enc_params = inspect.signature(encode_fn).parameters
            enc_kw: dict[str, Any] = {"prompt": cleaned_prompt}
            if "device" in enc_params:
                enc_kw["device"] = self._device
            if "dtype" in enc_params:
                enc_kw["dtype"] = self._dtype
            guidance_val = call_kwargs.get("guidance_scale")
            do_cfg = (
                bool(negative_prompt)
                or (isinstance(guidance_val, (int, float)) and float(guidance_val) > 1.0)
            )
            if "do_classifier_free_guidance" in enc_params:
                enc_kw["do_classifier_free_guidance"] = do_cfg
            if negative_prompt and "negative_prompt" in enc_params:
                enc_kw["negative_prompt"] = negative_prompt

            with torch.inference_mode():
                encoded = encode_fn(**enc_kw)
            mapped = self._map_encode_prompt_outputs(pipe, encoded, accepted, is_negative=False)
            if not mapped:
                return

            if negative_prompt and "negative_prompt" not in enc_params and "negative_prompt_embeds" in accepted:
                neg_kw: dict[str, Any] = {"prompt": negative_prompt}
                if "device" in enc_params:
                    neg_kw["device"] = self._device
                if "dtype" in enc_params:
                    neg_kw["dtype"] = self._dtype
                with torch.inference_mode():
                    neg_encoded = encode_fn(**neg_kw)
                neg_mapped = self._map_encode_prompt_outputs(
                    pipe, neg_encoded, accepted, is_negative=True
                )
                if neg_mapped:
                    mapped.update(neg_mapped)
        except Exception as exc:
            logger.debug(
                "Pre-encoding prompt to release text encoder skipped for '%s': %s",
                self.model_id,
                exc,
            )
            return

        cpu_snapshot: dict[str, torch.Tensor] = {
            k: v.detach().to(device="cpu") for k, v in mapped.items()
        }
        self._prompt_embed_cache[cache_key] = cpu_snapshot
        while len(self._prompt_embed_cache) > MAX_PROMPT_EMBED_CACHE:
            self._prompt_embed_cache.popitem(last=False)

        for k, v in mapped.items():
            call_kwargs[k] = v
        call_kwargs.pop("prompt", None)
        call_kwargs.pop("negative_prompt", None)

        released_any = False
        for attr in te_attrs:
            if hasattr(pipe, attr) and getattr(pipe, attr, None) is not None:
                setattr(pipe, attr, None)
                released_any = True
        if released_any:
            self._text_encoders_released = True
            self._flush_device_cache()
            logger.info(
                "Released Diffusion text encoder(s) after prompt encoding for '%s' (max_ram_mb=%d).",
                self.model_id,
                self.max_ram_mb,
            )

    def _release_pipe_unlocked(self) -> None:
        had_loaded = any(
            x is not None
            for x in (
                self._pipe,
                self._te_components,
                self._denoise_components,
                self._vae_components,
            )
        )
        self._pipe = None
        self._te_components = None
        self._denoise_components = None
        self._vae_components = None
        self._loaded_mode_has_image = None
        self._loaded_family = None
        self._loaded_companion_repo = None
        self._text_encoders_released = False
        self._prompt_embed_cache.clear()
        if had_loaded:
            self._flush_device_cache()

    def close(self) -> None:
        """Release loaded Diffusion/Video pipeline weights."""
        with self._lock:
            self._release_pipe_unlocked()


def format_generated_media_markdown(
    artifact: GeneratedMediaArtifact,
    *,
    api_base_url: str = "http://127.0.0.1:8000/v1",
    embed_inline_data_url: bool = False,
) -> str:
    """Format a generated image/video into clean Markdown (`![alt](url)`) for `ChatWindow` & API clients."""
    label = (
        f"Generated Image ({artifact.width}x{artifact.height})"
        if artifact.media_kind == "image"
        else f"Generated Video ({artifact.width}x{artifact.height}, {artifact.num_frames} frames)"
    )
    if embed_inline_data_url:
        if not artifact.file_path.is_file():
            raise FileNotFoundError(
                f"Generated media artifact missing for inline P2P delivery: {artifact.file_path}"
            )
        size_bytes = artifact.file_path.stat().st_size
        if size_bytes <= 0:
            raise ValueError("Generated media artifact is empty.")
        if size_bytes > MAX_INLINE_P2P_MEDIA_BYTES:
            raise ValueError(
                f"Generated media artifact ({size_bytes} bytes) exceeds inline limit "
                f"({MAX_INLINE_P2P_MEDIA_BYTES} bytes)."
            )
        b64 = base64.b64encode(artifact.file_path.read_bytes()).decode("ascii")
        return f"![{label}](data:{artifact.mime_type};base64,{b64})"

    base = api_base_url.rstrip("/")
    return f"![{label}]({base}/media/{artifact.filename})"
