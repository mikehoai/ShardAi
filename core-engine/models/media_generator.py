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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
from models.vision_projector import decode_safe_image_data_url

logger = logging.getLogger("shardai.models.media_generator")

MediaKind = Literal["image", "video"]

MAX_STORED_MEDIA_FILES: int = 100
MAX_INLINE_P2P_MEDIA_BYTES: int = 24 * 1024 * 1024  # 24 MiB raw (~32 MiB base64, within 68 MB P2P wire cap)
MAX_INPUT_IMAGE_PIXELS: int = 33_554_432  # 32 MP pixel ceiling to block decompression bombs
MEDIA_ID_RE: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9_-]{8,80}\.(?:png|jpg|jpeg|webp|gif|mp4|webm)$")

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
    "stabilityai/stable-diffusion-3.5-medium": "adamo1139/stable-diffusion-3.5-medium-ungated",
}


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

    if arch in VIDEO_GGUF_ARCHITECTURES:
        lowered_name = gguf_path.name.lower()
        if arch in ("ltx", "ltxv") and ("ltx-2" in lowered_name or "ltx2" in lowered_name):
            return "video", "ltx2", base_repo
        return "video", arch, base_repo
    if arch in IMAGE_GGUF_ARCHITECTURES:
        lowered_name = gguf_path.name.lower()
        if arch == "flux" and (
            "flux.2" in lowered_name or "flux-2" in lowered_name or "flux2" in lowered_name
        ):
            return "image", "flux2", base_repo
        return "image", arch, base_repo

    tensor_names = list(idx.tensors.keys())
    if any(t.startswith("double_blocks.") for t in tensor_names) and any(
        t.startswith("single_blocks.") for t in tensor_names
    ):
        return "image", "flux", base_repo
    if any(t.startswith("joint_blocks.") for t in tensor_names):
        return "image", "sd3", base_repo
    if any(t.startswith("patch_embedding.") for t in tensor_names) and any(
        t.startswith("blocks.0.self_attn.") for t in tensor_names
    ):
        return "video", "wan", base_repo
    if any(t.startswith("transformer_blocks.0.") for t in tensor_names) and any(
        "ofs_embed" in t or "patch_embed.proj" in t for t in tensor_names
    ):
        return "video", "cogvideox", base_repo
    if any(t.startswith("input_blocks.0.") for t in tensor_names) and any(
        t.startswith("middle_block.") for t in tensor_names
    ):
        return "image", "sdxl", base_repo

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
        if p.is_dir() and (p / "model_index.json").is_file():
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
        if p.is_file() and p.suffix.lower() == ".gguf":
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
    """Resolve an ungated companion VAE/Text-Encoder/Scheduler Hugging Face repo for a `.gguf` DiT."""
    env_repo = os.getenv("SHARDAI_DIFFUSION_BASE_REPO", "").strip()
    if env_repo:
        return env_repo
    if header_base_repo:
        mapped = _GATED_COMPANION_REPO_MIRRORS.get(header_base_repo.strip().lower())
        return mapped if mapped is not None else header_base_repo

    combined = f"{model_id} {model_path.name}".lower()
    if family in ("flux2", "flux-2") or "flux.2" in combined or "flux-2" in combined or "flux2" in combined:
        return "unsloth/FLUX.2-klein-4B"
    if family == "flux":
        if "dev" in combined:
            return "unsloth/FLUX.1-dev"
        return "unsloth/FLUX.1-schnell"
    if family in ("qwen_image",) or "qwen-image" in combined or "qwen_image" in combined:
        return "Qwen/Qwen-Image"
    if family == "sd3":
        return "adamo1139/stable-diffusion-3.5-medium-ungated"
    if family in ("sdxl",):
        return "stabilityai/stable-diffusion-xl-base-1.0"
    if family in ("sd1", "sd", "stable-diffusion"):
        return "runwayml/stable-diffusion-v1-5"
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
    if family in ("ltx2", "ltx-2") or "ltx-2" in combined or "ltx2" in combined:
        return "Lightricks/LTX-2"
    if family in ("ltx", "ltxv"):
        return "Lightricks/LTX-Video"
    if family in ("hunyuan-video", "hunyuan_video"):
        return "hunyuanvideo-community/HunyuanVideo"

    # Generic fallback: strip `-gguf` / `_gguf` suffix if user provided a community GGUF mirror
    cleaned_id = re.sub(r"[-_]?gguf$", "", model_id.strip(), flags=re.IGNORECASE)
    return _GATED_COMPANION_REPO_MIRRORS.get(cleaned_id.lower(), cleaned_id)


def _select_diffusion_device_and_dtype() -> tuple[str, torch.dtype]:
    """Select optimal accelerator (`cuda`, `mps`, or `cpu`) and compute dtype for Diffusion/Video."""
    choice = os.getenv("SHARDAI_TORCH_DEVICE", "auto").strip().lower()
    if choice in ("cuda", "auto") and torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    if choice in ("mps", "auto") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", torch.float32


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
    ) -> None:
        self.model_id: str = model_id
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.media_kind: MediaKind = media_kind
        self.max_ram_mb: int = max_ram_mb
        self.media_dir: Path = get_media_output_dir(media_dir)
        self._lock: threading.Lock = threading.Lock()
        self._pipe: Any | None = None
        self._loaded_mode_has_image: bool | None = None
        self._device: str = "cpu"
        self._dtype: torch.dtype = torch.float32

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
    ) -> Any:
        """Load a GGUF DiT transformer using ungated `companion_repo` config to avoid gated defaults."""
        try:
            return transformer_cls.from_single_file(
                str(gguf_path),
                quantization_config=quant_cfg,
                torch_dtype=dtype,
                config=companion_repo,
                subfolder="transformer",
            )
        except TypeError:
            # Support simplified test mocks whose `from_single_file` omits `config`/`subfolder`
            return transformer_cls.from_single_file(
                str(gguf_path),
                quantization_config=quant_cfg,
                torch_dtype=dtype,
            )

    def _load_gguf_pipeline(self, gguf_path: Path, has_input_image: bool) -> Any:
        """Load a quantized `.gguf` Diffusion/Video model via `diffusers` `GGUFQuantizationConfig`."""
        from diffusers import GGUFQuantizationConfig  # type: ignore[import-not-found]

        device, dtype = _select_diffusion_device_and_dtype()
        self._device, self._dtype = device, dtype

        _kind, hdr_family, hdr_repo = _infer_gguf_media_family_from_header(gguf_path)
        combined = f"{self.model_id} {gguf_path.name}".lower()
        if "flux.2" in combined or "flux-2" in combined or "flux2" in combined:
            hdr_family = "flux2"
        elif "ltx-2" in combined or "ltx2" in combined:
            hdr_family = "ltx2"

        family = hdr_family or (
            "flux2"
            if ("flux.2" in combined or "flux-2" in combined or "flux2" in combined)
            else "flux"
            if "flux" in combined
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
        )
        companion_repo = _resolve_companion_diffusers_repo(
            family=family,
            model_id=self.model_id,
            model_path=gguf_path,
            header_base_repo=hdr_repo,
            has_input_image=has_input_image,
        )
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
            pipe_cls = Flux2KleinPipeline if "klein" in combined else Flux2Pipeline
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
        elif family == "qwen_image":
            from diffusers import (  # type: ignore[import-not-found]
                QwenImagePipeline,
                QwenImageTransformer2DModel,
            )

            transformer = self._load_single_file_transformer(
                QwenImageTransformer2DModel, gguf_path, quant_cfg, dtype, companion_repo
            )
            pipe = QwenImagePipeline.from_pretrained(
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
            from diffusers import DiffusionPipeline  # type: ignore[import-not-found]

            pipe = DiffusionPipeline.from_pretrained(
                companion_repo,
                torch_dtype=dtype,
            )

        return self._configure_pipeline_memory(pipe, device)

    def _ensure_pipeline_loaded(self, has_input_image: bool) -> Any:
        """Lazily initialize or adapt the underlying `diffusers` pipeline."""
        if self._pipe is not None and self._loaded_mode_has_image == has_input_image:
            return self._pipe

        self._release_pipe_unlocked()
        device, dtype = _select_diffusion_device_and_dtype()
        self._device, self._dtype = device, dtype

        target_source: str = (
            str(self.model_path)
            if (self.model_path is not None and self.model_path.exists())
            else self.model_id
        )

        if self.model_path is not None and self.model_path.is_file():
            suffix = self.model_path.suffix.lower()
            if suffix == ".gguf":
                self._pipe = self._load_gguf_pipeline(self.model_path, has_input_image)
                self._loaded_mode_has_image = has_input_image
                return self._pipe
            if suffix in (".safetensors", ".ckpt"):
                from diffusers import (  # type: ignore[import-not-found]
                    StableDiffusionPipeline,
                    StableDiffusionXLPipeline,
                )

                cls_choice = (
                    StableDiffusionXLPipeline
                    if "xl" in self.model_path.name.lower()
                    else StableDiffusionPipeline
                )
                pipe = cls_choice.from_single_file(str(self.model_path), torch_dtype=dtype)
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
                pipe = auto_cls.from_pretrained(target_source, torch_dtype=dtype)
            except Exception:
                pipe = DiffusionPipeline.from_pretrained(target_source, torch_dtype=dtype)
        else:
            pipe = DiffusionPipeline.from_pretrained(target_source, torch_dtype=dtype)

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
            pipe = self._ensure_pipeline_loaded(has_input_image=init_pil_image is not None)
            combined_name = f"{self.model_id} {self.model_path.name if self.model_path else ''}".lower()
            is_fast_distilled = any(
                tok in combined_name
                for tok in ("schnell", "klein", "distilled", "turbo", "lightning", "hyper", "lcm")
            )
            is_zero_cfg_distilled = any(
                tok in combined_name for tok in ("schnell", "sdxl-turbo", "sd-turbo")
            )

            default_steps = (
                (4 if is_fast_distilled else 20)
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
            if guidance_scale is not None and ("guidance_scale" in accepted or has_var_kw):
                call_kwargs["guidance_scale"] = float(guidance_scale)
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

            with torch.inference_mode():
                result = pipe(**call_kwargs)

            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("Media generation cancelled by user.")

            prune_media_directory(self.media_dir)
            media_stem = f"gen_{secrets.token_hex(16)}"

            if self.media_kind == "image":
                images = getattr(result, "images", None)
                if not images:
                    raise RuntimeError("Image generation pipeline returned no output images.")
                filename = f"{media_stem}.png"
                out_path = self.media_dir / filename
                w, h = _save_pil_image_to_png(images[0], out_path)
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
            if raw_frames is None:
                raise RuntimeError("Video generation pipeline returned no video frames.")
            # `result.frames` in diffusers video pipelines is often `list[list[PIL.Image]]` or `(B, F, H, W, C)`
            if isinstance(raw_frames, (list, tuple)) and raw_frames and isinstance(
                raw_frames[0], (list, tuple)
            ):
                frame_seq: Sequence[Any] = raw_frames[0]
            elif isinstance(raw_frames, np.ndarray) and raw_frames.ndim == 5:
                frame_seq = [raw_frames[0, i] for i in range(raw_frames.shape[1])]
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

    def _release_pipe_unlocked(self) -> None:
        if self._pipe is not None:
            self._pipe = None
            self._loaded_mode_has_image = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif (
                hasattr(torch, "mps")
                and hasattr(torch.mps, "empty_cache")
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                torch.mps.empty_cache()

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
