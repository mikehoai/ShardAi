"""Regression tests for Issue #128: Sequential Solo diffusion latent unpacking, Wan VAE scaling, and lifecycle cleanup."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import diffusers  # type: ignore[import-not-found]
from PIL import Image  # type: ignore[import-not-found]
import pytest
import torch
import torch.nn as nn

from models.media_generator import UniversalMediaGenerator


class _FakeTextEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))


class _FakeDenoiser(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))


def test_sequential_solo_flux1_3d_packed_latents_unpacks_and_decodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FluxPipeline 3D packed latents are unpacked to 4D, scaled, decoded, and lifecycle flags reset."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    captured: dict[str, Any] = {}

    class _FluxVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(scaling_factor=0.3611, shift_factor=0.1159)
            self.weight = nn.Parameter(torch.zeros(1))

        def decode(self, latents: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            captured["decoded_input"] = latents.detach().clone()
            img = torch.zeros((latents.shape[0], 3, 32, 32), dtype=torch.float32)
            return (img,) if not return_dict else SimpleNamespace(sample=img)  # type: ignore[return-value]

    class FluxPipeline:
        vae_scale_factor = 8
        _unpack_latents = staticmethod(diffusers.FluxPipeline._unpack_latents)

        def __init__(self) -> None:
            self.text_encoder: nn.Module | None = _FakeTextEncoder()
            self.transformer: nn.Module | None = _FakeDenoiser()
            self.vae = _FluxVAE()

        def encode_prompt(self, prompt: str, device: str = "cpu", dtype: object = None) -> tuple[torch.Tensor, torch.Tensor]:
            _ = prompt, device, dtype
            return torch.ones((1, 4, 8), dtype=torch.float32), torch.ones((1, 8), dtype=torch.float32)

        def __call__(
            self,
            *,
            prompt_embeds: torch.Tensor,
            pooled_prompt_embeds: torch.Tensor | None = None,
            num_inference_steps: int = 4,
            width: int = 64,
            height: int = 64,
            output_type: str = "pil",
        ) -> SimpleNamespace:
            _ = prompt_embeds, pooled_prompt_embeds, num_inference_steps, width, height
            captured["output_type"] = output_type
            # 64x64 with vae_scale_factor=8 -> 8x8 latent -> 4x4=16 patches, 16*4=64 channels
            packed = torch.arange(1 * 16 * 64, dtype=torch.float32).reshape(1, 16, 64) / 100.0
            captured["packed_latents"] = packed.clone()
            return SimpleNamespace(images=packed)

    pipe = FluxPipeline()
    gen = UniversalMediaGenerator(
        model_id="black-forest-labs/FLUX.1-schnell",
        model_path=None,
        media_kind="image",
        max_ram_mb=8192,
        media_dir=tmp_path / "media_flux1",
    )
    gen._pipe = pipe
    gen._loaded_mode_has_image = False
    gen._loaded_family = "flux"
    gen._loaded_companion_repo = "unsloth/FLUX.1-schnell"
    gen._device = "cpu"
    gen._dtype = torch.float32
    monkeypatch.setattr(gen, "_ensure_pipeline_loaded", lambda has_input_image=False: pipe)

    artifact = gen.generate(prompt="alpine lake", width=64, height=64)
    assert artifact.file_path.is_file()
    assert captured["output_type"] == "latent"

    expected_unpacked = diffusers.FluxPipeline._unpack_latents(
        captured["packed_latents"], 64, 64, 8
    )
    assert expected_unpacked.shape == (1, 16, 8, 8)
    expected_scaled = (expected_unpacked / 0.3611) + 0.1159
    assert torch.allclose(captured["decoded_input"], expected_scaled, atol=1e-5)

    assert pipe.text_encoder is None
    assert pipe.transformer is None
    assert gen._pipe is None
    assert gen._text_encoders_released is False
    assert gen._loaded_mode_has_image is None
    assert gen._loaded_family is None
    assert gen._loaded_companion_repo is None


def test_sequential_solo_qwen_image_3d_packed_latents_unpacks_and_slices_5d_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QwenImagePipeline 3D latents unpack to 5D, use latents_mean/std, and slice T=0 for PNG."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    captured: dict[str, Any] = {}
    mean_vals = [float(i) * 0.1 - 0.5 for i in range(16)]
    std_vals = [1.0 + float(i) * 0.05 for i in range(16)]

    class _QwenVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                latents_mean=mean_vals,
                latents_std=std_vals,
                z_dim=16,
            )
            self.weight = nn.Parameter(torch.zeros(1))

        def decode(self, latents: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            captured["decoded_input"] = latents.detach().clone()
            # AutoencoderKLQwenImage outputs 5D (B, 3, 1, H, W)
            img_5d = torch.zeros((latents.shape[0], 3, 1, 32, 32), dtype=torch.float32)
            return (img_5d,) if not return_dict else SimpleNamespace(sample=img_5d)  # type: ignore[return-value]

    class _ImageProcessor:
        def postprocess(self, image: torch.Tensor, output_type: str = "pil") -> list[Image.Image]:
            assert output_type == "pil"
            captured["postprocess_ndim"] = image.ndim
            assert image.ndim == 4
            return [Image.new("RGB", (image.shape[-1], image.shape[-2]), (40, 80, 120))]

    class QwenImagePipeline:
        vae_scale_factor = 8
        _unpack_latents = staticmethod(diffusers.QwenImagePipeline._unpack_latents)

        def __init__(self) -> None:
            self.text_encoder: nn.Module | None = _FakeTextEncoder()
            self.transformer: nn.Module | None = _FakeDenoiser()
            self.vae = _QwenVAE()
            self.image_processor = _ImageProcessor()

        def encode_prompt(self, prompt: str, device: str = "cpu", dtype: object = None) -> tuple[torch.Tensor, torch.Tensor]:
            _ = prompt, device, dtype
            return torch.ones((1, 4, 8), dtype=torch.float32), torch.ones((1, 4), dtype=torch.long)

        def __call__(
            self,
            *,
            prompt_embeds: torch.Tensor,
            prompt_embeds_mask: torch.Tensor | None = None,
            num_inference_steps: int = 4,
            width: int = 64,
            height: int = 64,
            output_type: str = "pil",
        ) -> SimpleNamespace:
            _ = prompt_embeds, prompt_embeds_mask, num_inference_steps, width, height
            captured["output_type"] = output_type
            packed = torch.ones((1, 16, 64), dtype=torch.float32) * 0.5
            captured["packed_latents"] = packed.clone()
            return SimpleNamespace(images=packed)

    pipe = QwenImagePipeline()
    gen = UniversalMediaGenerator(
        model_id="Qwen/Qwen-Image",
        model_path=None,
        media_kind="image",
        max_ram_mb=8192,
        media_dir=tmp_path / "media_qwen",
    )
    gen._pipe = pipe
    gen._loaded_mode_has_image = False
    gen._device = "cpu"
    gen._dtype = torch.float32
    monkeypatch.setattr(gen, "_ensure_pipeline_loaded", lambda has_input_image=False: pipe)

    artifact = gen.generate(prompt="ink wash mountain", width=64, height=64)
    assert artifact.file_path.is_file()
    assert artifact.width == 32 and artifact.height == 32
    assert captured["output_type"] == "latent"
    assert captured["postprocess_ndim"] == 4

    expected_unpacked = diffusers.QwenImagePipeline._unpack_latents(
        captured["packed_latents"], 64, 64, 8
    )
    assert expected_unpacked.shape == (1, 16, 1, 8, 8)
    mean_t = torch.tensor(mean_vals, dtype=torch.float32).view(1, 16, 1, 1, 1)
    std_t = torch.tensor(std_vals, dtype=torch.float32).view(1, 16, 1, 1, 1)
    expected_scaled = expected_unpacked * std_t + mean_t
    assert torch.allclose(captured["decoded_input"], expected_scaled, atol=1e-5)


def test_sequential_solo_avoids_output_type_latent_for_unsupported_packed_pipelines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flux2, LTX, CogVideoX, and Flux mocks without _unpack_latents must not receive output_type='latent'."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")

    class _Flux2VAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(batch_norm_eps=1e-4)
            self.bn = nn.BatchNorm2d(32)

        def decode(self, latents: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            _ = latents, return_dict
            raise AssertionError("Sequential VAE decode must not run directly on Flux2.")

    class Flux2Pipeline:
        def __init__(self) -> None:
            self.text_encoder = _FakeTextEncoder()
            self.transformer = _FakeDenoiser()
            self.vae = _Flux2VAE()
            self.seen_output_types: list[str] = []

        @staticmethod
        def _unpack_latents_with_ids(latents: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            _ = ids
            return latents

        def __call__(self, *, prompt: str, output_type: str = "pil", **_kwargs: Any) -> SimpleNamespace:
            _ = prompt
            self.seen_output_types.append(output_type)
            return SimpleNamespace(images=[Image.new("RGB", (32, 32), (10, 20, 30))])

    class LTXPipeline:
        def __init__(self) -> None:
            self.text_encoder = _FakeTextEncoder()
            self.transformer = _FakeDenoiser()
            self.vae = _Flux2VAE()
            self.seen_output_types: list[str] = []

        @staticmethod
        def _unpack_latents(
            latents: torch.Tensor,
            num_frames: int,
            height: int,
            width: int,
            patch_size: int = 1,
            patch_size_t: int = 1,
        ) -> torch.Tensor:
            _ = num_frames, height, width, patch_size, patch_size_t
            return latents

        def __call__(self, *, prompt: str, output_type: str = "np", **_kwargs: Any) -> SimpleNamespace:
            _ = prompt
            self.seen_output_types.append(output_type)
            return SimpleNamespace(frames=[[Image.new("RGB", (32, 32), (1, 2, 3)) for _ in range(2)]])

    class FluxPipelineWithoutUnpack:
        def __init__(self) -> None:
            self.text_encoder = _FakeTextEncoder()
            self.transformer = _FakeDenoiser()
            self.vae = _Flux2VAE()
            self.seen_output_types: list[str] = []

        def __call__(self, *, prompt: str, output_type: str = "pil", **_kwargs: Any) -> SimpleNamespace:
            _ = prompt
            self.seen_output_types.append(output_type)
            return SimpleNamespace(images=[Image.new("RGB", (32, 32), (99, 88, 77))])

    flux2_pipe = Flux2Pipeline()
    gen_flux2 = UniversalMediaGenerator(
        model_id="black-forest-labs/FLUX.2-dev",
        model_path=None,
        media_kind="image",
        max_ram_mb=8192,
        media_dir=tmp_path / "media_flux2",
    )
    gen_flux2._pipe = flux2_pipe
    monkeypatch.setattr(gen_flux2, "_ensure_pipeline_loaded", lambda has_input_image=False: flux2_pipe)
    art_flux2 = gen_flux2.generate(prompt="neon alley", width=32, height=32)
    assert art_flux2.file_path.is_file()
    assert flux2_pipe.seen_output_types == ["pil"]

    ltx_pipe = LTXPipeline()
    gen_ltx = UniversalMediaGenerator(
        model_id="Lightricks/LTX-Video",
        model_path=None,
        media_kind="video",
        max_ram_mb=8192,
        media_dir=tmp_path / "media_ltx",
    )
    gen_ltx._pipe = ltx_pipe
    monkeypatch.setattr(gen_ltx, "_ensure_pipeline_loaded", lambda has_input_image=False: ltx_pipe)
    art_ltx = gen_ltx.generate(prompt="ocean waves", width=32, height=32, num_frames=9)
    assert art_ltx.file_path.is_file()
    assert ltx_pipe.seen_output_types == ["np"]

    mock_flux_pipe = FluxPipelineWithoutUnpack()
    gen_mock_flux = UniversalMediaGenerator(
        model_id="black-forest-labs/FLUX.1-dev",
        model_path=None,
        media_kind="image",
        max_ram_mb=8192,
        media_dir=tmp_path / "media_mock_flux",
    )
    gen_mock_flux._pipe = mock_flux_pipe
    monkeypatch.setattr(gen_mock_flux, "_ensure_pipeline_loaded", lambda has_input_image=False: mock_flux_pipe)
    art_mock = gen_mock_flux.generate(prompt="forest", width=32, height=32)
    assert art_mock.file_path.is_file()
    assert mock_flux_pipe.seen_output_types == ["pil"]


def test_sequential_solo_wan_vae_denormalizes_with_latents_mean_and_std(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wan AutoencoderKLWan 5D latents must denormalize with per-channel latents_mean/latents_std."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    captured: dict[str, Any] = {}
    mean_vals = [-0.75 + 0.1 * i for i in range(16)]
    std_vals = [1.5 + 0.1 * i for i in range(16)]

    class _WanVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                latents_mean=mean_vals,
                latents_std=std_vals,
                z_dim=16,
            )
            self.weight = nn.Parameter(torch.zeros(1))

        def decode(self, latents: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            captured["decoded_input"] = latents.detach().clone()
            vid = torch.zeros((latents.shape[0], 3, 4, 32, 32), dtype=torch.float32)
            return (vid,) if not return_dict else SimpleNamespace(sample=vid)  # type: ignore[return-value]

    class WanPipeline:
        def __init__(self) -> None:
            self.text_encoder: nn.Module | None = _FakeTextEncoder()
            self.transformer: nn.Module | None = _FakeDenoiser()
            self.vae = _WanVAE()

        def encode_prompt(self, prompt: str, device: str = "cpu", dtype: object = None) -> torch.Tensor:
            _ = prompt, device, dtype
            return torch.ones((1, 4, 8), dtype=torch.float32)

        def __call__(
            self,
            *,
            prompt_embeds: torch.Tensor,
            num_inference_steps: int = 4,
            width: int = 32,
            height: int = 32,
            num_frames: int = 9,
            output_type: str = "np",
        ) -> SimpleNamespace:
            _ = prompt_embeds, num_inference_steps, width, height, num_frames
            captured["output_type"] = output_type
            raw = torch.arange(1 * 16 * 3 * 4 * 4, dtype=torch.float32).reshape(1, 16, 3, 4, 4) / 200.0
            captured["raw_latents"] = raw.clone()
            return SimpleNamespace(frames=raw)

    pipe = WanPipeline()
    gen = UniversalMediaGenerator(
        model_id="Wan-AI/Wan2.2-TI2V-5B",
        model_path=None,
        media_kind="video",
        max_ram_mb=8192,
        media_dir=tmp_path / "media_wan",
    )
    gen._pipe = pipe
    gen._device = "cpu"
    gen._dtype = torch.float32
    monkeypatch.setattr(gen, "_ensure_pipeline_loaded", lambda has_input_image=False: pipe)

    artifact = gen.generate(prompt="drone flying over coast", width=32, height=32, num_frames=9)
    assert artifact.file_path.is_file()
    assert artifact.media_kind == "video"
    assert captured["output_type"] == "latent"

    mean_t = torch.tensor(mean_vals, dtype=torch.float32).view(1, 16, 1, 1, 1)
    std_t = torch.tensor(std_vals, dtype=torch.float32).view(1, 16, 1, 1, 1)
    expected_scaled = captured["raw_latents"] * std_t + mean_t
    assert torch.allclose(captured["decoded_input"], expected_scaled, atol=1e-5)

    # Distributed VAE decode stage shares the same denormalization helper
    captured.clear()
    monkeypatch.setattr(gen, "_ensure_vae_stage_loaded", lambda: {"vae": _WanVAE()})
    dist_art = gen.run_vae_decode_stage(
        {"latents": torch.ones((1, 16, 2, 4, 4), dtype=torch.float32).numpy()},
        {},
    )
    assert dist_art.file_path.is_file()
    assert torch.allclose(captured["decoded_input"], torch.ones((1, 16, 2, 4, 4)) * std_t + mean_t, atol=1e-5)


def test_sequential_solo_resets_lifecycle_flags_between_generations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After sequential Solo decode drops the pipeline, _text_encoders_released and _loaded_mode_has_image must be reset."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    load_count = 0

    class _SimpleVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(scaling_factor=1.0, shift_factor=0.0)
            self.weight = nn.Parameter(torch.zeros(1))

        def decode(self, latents: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            img = torch.zeros((latents.shape[0], 3, 16, 16), dtype=torch.float32)
            return (img,) if not return_dict else SimpleNamespace(sample=img)  # type: ignore[return-value]

    class _ReloadablePipe:
        def __init__(self) -> None:
            self.text_encoder: nn.Module | None = _FakeTextEncoder()
            self.unet: nn.Module | None = _FakeDenoiser()
            self.vae = _SimpleVAE()

        def encode_prompt(self, prompt: str, device: str = "cpu", dtype: object = None) -> torch.Tensor:
            _ = prompt, device, dtype
            return torch.ones((1, 4, 8), dtype=torch.float32)

        def __call__(
            self,
            *,
            prompt: str | None = None,
            prompt_embeds: torch.Tensor | None = None,
            output_type: str = "pil",
            **_kwargs: Any,
        ) -> SimpleNamespace:
            _ = prompt, prompt_embeds
            assert output_type == "latent"
            assert self.text_encoder is None
            return SimpleNamespace(images=torch.zeros((1, 4, 4, 4), dtype=torch.float32))

    gen = UniversalMediaGenerator(
        model_id="stabilityai/sdxl-turbo",
        model_path=None,
        media_kind="image",
        max_ram_mb=8192,
        media_dir=tmp_path / "media_lifecycle",
    )

    def _fake_load(*, has_input_image: bool = False) -> _ReloadablePipe:
        nonlocal load_count
        if gen._pipe is not None and gen._loaded_mode_has_image == has_input_image:
            return gen._pipe
        load_count += 1
        gen._pipe = _ReloadablePipe()
        gen._loaded_mode_has_image = has_input_image
        gen._loaded_family = "sdxl"
        gen._loaded_companion_repo = "stabilityai/sdxl-turbo"
        return gen._pipe

    monkeypatch.setattr(gen, "_ensure_pipeline_loaded", _fake_load)

    art1 = gen.generate(prompt="first prompt", width=32, height=32)
    assert art1.file_path.is_file()
    assert load_count == 1
    assert gen._pipe is None
    assert gen._text_encoders_released is False
    assert gen._loaded_mode_has_image is None
    assert gen._loaded_family is None
    assert gen._loaded_companion_repo is None
    assert len(gen._prompt_embed_cache) == 0

    art2 = gen.generate(prompt="first prompt", width=32, height=32)
    assert art2.file_path.is_file()
    assert load_count == 2
    assert gen._pipe is None
    assert gen._text_encoders_released is False
    assert gen._loaded_mode_has_image is None


def test_generate_never_evaluates_tensor_truthiness_on_images_or_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-element or empty tensor outputs must never raise 'Boolean value of Tensor with more than one value is ambiguous'."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")

    class _TensorOutputImagePipe:
        def __init__(self, out_tensor: torch.Tensor) -> None:
            self._out = out_tensor

        def __call__(self, *, prompt: str, **_kwargs: Any) -> SimpleNamespace:
            _ = prompt
            return SimpleNamespace(images=self._out)

    gen_img = UniversalMediaGenerator(
        model_id="custom/tensor-image-model",
        model_path=None,
        media_kind="image",
        max_ram_mb=32768,
        media_dir=tmp_path / "media_tensor_img",
    )

    # 1. Valid 4D image tensor saves PNG cleanly
    monkeypatch.setattr(
        gen_img,
        "_ensure_pipeline_loaded",
        lambda has_input_image=False: _TensorOutputImagePipe(torch.ones((1, 3, 16, 16), dtype=torch.float32)),
    )
    art = gen_img.generate(prompt="test", width=16, height=16)
    assert art.file_path.is_file()

    # 2. Empty 4D tensor raises explicit empty-output error (not tensor truthiness error)
    monkeypatch.setattr(
        gen_img,
        "_ensure_pipeline_loaded",
        lambda has_input_image=False: _TensorOutputImagePipe(torch.empty((0, 3, 16, 16), dtype=torch.float32)),
    )
    with pytest.raises(RuntimeError, match="no output images"):
        gen_img.generate(prompt="test", width=16, height=16)

    # 3. 3D latent tensor returned in sequential mode without _unpack_latents raises explicit shape error
    class _OpaqueVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))

        def decode(self, latents: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
            return (latents,)

    class _Opaque3DLatentPipe:
        def __init__(self) -> None:
            self.transformer = _FakeDenoiser()
            self.vae = _OpaqueVAE()

        def __call__(self, *, prompt: str, output_type: str = "pil", **_kwargs: Any) -> SimpleNamespace:
            _ = prompt, output_type
            return SimpleNamespace(images=torch.zeros((1, 16, 64), dtype=torch.float32))

    monkeypatch.setattr(
        gen_img,
        "_ensure_pipeline_loaded",
        lambda has_input_image=False: _Opaque3DLatentPipe(),
    )
    with pytest.raises(RuntimeError, match="unsupported 3D latent tensor"):
        gen_img.generate(prompt="test", width=64, height=64)

    # 4. Empty 5D video tensor raises explicit empty-output error
    class _EmptyVideoPipe:
        def __call__(self, *, prompt: str, **_kwargs: Any) -> SimpleNamespace:
            _ = prompt
            return SimpleNamespace(frames=torch.empty((0, 3, 2, 16, 16), dtype=torch.float32))

    gen_vid = UniversalMediaGenerator(
        model_id="custom/tensor-video-model",
        model_path=None,
        media_kind="video",
        max_ram_mb=32768,
        media_dir=tmp_path / "media_tensor_vid",
    )
    monkeypatch.setattr(
        gen_vid,
        "_ensure_pipeline_loaded",
        lambda has_input_image=False: _EmptyVideoPipe(),
    )
    with pytest.raises(RuntimeError, match="no video frames"):
        gen_vid.generate(prompt="test", width=16, height=16)
