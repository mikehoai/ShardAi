"""Regression tests for Issue #129: sd-cli stdout deadlock and GGUF I2I image preservation."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import sys
from typing import Any

from PIL import Image
import pytest

from models.media_generator import MAX_INPUT_IMAGE_PIXELS, UniversalMediaGenerator
from models.sd_cpp_engine import StableDiffusionCppEngine


def _make_png_data_url(width: int = 16, height: int = 16, color: tuple[int, int, int] = (12, 34, 56)) -> str:
    """Create a valid PNG base64 data URL for I2I tests."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def test_sd_cpp_engine_large_stdout_no_deadlock_and_stdout_step_progress(tmp_path: Path) -> None:
    """`sd-cli` writing >128 KiB to stdout must not deadlock and stdout step progress must fire `on_step`."""
    fake_bin = tmp_path / "fake_sd_cli_large_stdout.py"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from PIL import Image\n"
        "args = sys.argv[1:]\n"
        "out_p = args[args.index('-o') + 1]\n"
        "chunk = 'X' * 2048\n"
        "for step in range(1, 5):\n"
        "    for _ in range(16):\n"
        "        print(chunk, file=sys.stdout, flush=True)\n"
        "    print(f'sampling step {step}/4', file=sys.stdout, flush=True)\n"
        "print('stderr banner line', file=sys.stderr, flush=True)\n"
        "Image.new('RGB', (64, 64), color=(15, 25, 35)).save(out_p)\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    fake_gguf = tmp_path / "flux-klein.gguf"
    fake_gguf.write_bytes(b"GGUF\x03\x00\x00\x00test")

    engine = StableDiffusionCppEngine(binary_path=fake_bin)
    steps_seen: list[tuple[int, int]] = []
    res = engine.generate_image(
        diffusion_model_path=fake_gguf,
        media_dir=tmp_path / "out",
        prompt="a coastal cliff",
        width=64,
        height=64,
        steps=4,
        on_step=lambda cur, tot: steps_seen.append((cur, tot)),
        timeout_seconds=10.0,
    )
    assert res.output_path.is_file()
    assert res.output_path.stat().st_size > 0
    assert steps_seen == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_sd_cpp_engine_captures_stdout_error_details_on_failure(tmp_path: Path) -> None:
    """Non-zero exit with >64 KiB stdout and stdout-only error must not deadlock and must surface error detail."""
    fake_bin = tmp_path / "fake_sd_cli_fail_stdout.py"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "for i in range(64):\n"
        "    print(f'log line {i:02d} ' + ('Y' * 2048), file=sys.stdout, flush=True)\n"
        "print('FATAL: out of VRAM during diffusion init', file=sys.stdout, flush=True)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)
    fake_gguf = tmp_path / "flux-klein.gguf"
    fake_gguf.write_bytes(b"GGUF\x03\x00\x00\x00test")

    engine = StableDiffusionCppEngine(binary_path=fake_bin)
    with pytest.raises(RuntimeError, match="FATAL: out of VRAM during diffusion init"):
        engine.generate_image(
            diffusion_model_path=fake_gguf,
            media_dir=tmp_path / "out_err",
            prompt="error test",
            timeout_seconds=10.0,
        )


def test_media_generator_gguf_i2i_preserves_input_image_urls_when_sd_cpp_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GGUF I2I requests must never drop `input_image_urls` onto the `sd-cli` T2I fast path."""
    import diffusers  # type: ignore[import-not-found]
    import gguf  # type: ignore[import-not-found]
    import numpy as np

    gguf_path = tmp_path / "qwen-image-Q4_K_M.gguf"
    writer = gguf.GGUFWriter(str(gguf_path), arch="qwen_image")
    writer.add_name("qwen-image")
    writer.add_tensor(
        "transformer_blocks.0.img_mlp.net.0.proj.weight",
        np.zeros((4, 4), dtype=np.float32),
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    sd_cli_marker = tmp_path / "sd_cli_invoked.txt"
    fake_bin = tmp_path / "fake_sd_cli_t2i.py"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "from PIL import Image\n"
        "args = sys.argv[1:]\n"
        "out_p = args[args.index('-o') + 1]\n"
        f"pathlib.Path({str(sd_cli_marker)!r}).write_text('called', encoding='utf-8')\n"
        "Image.new('RGB', (64, 64), color=(1, 2, 3)).save(out_p)\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)

    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_TORCH_DEVICE", "cpu")
    monkeypatch.setenv("SHARDAI_SD_CPP_ENABLED", "1")
    monkeypatch.setenv("SHARDAI_SD_CPP_BIN", str(fake_bin))

    recorded: dict[str, Any] = {}

    class _FakeQwenTransformer:
        @classmethod
        def from_single_file(cls, path: str, **kwargs: Any) -> str:
            recorded["transformer_path"] = path
            recorded["transformer_kwargs"] = kwargs
            return "fake_qwen_transformer"

    class _FailT2IQwenPipeline:
        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("I2I request must use QwenImageImg2ImgPipeline, not T2I QwenImagePipeline.")

    class _FakeQwenImg2ImgPipeline:
        @classmethod
        def from_pretrained(cls, repo: str, **kwargs: Any) -> "_FakeQwenImg2ImgPipeline":
            recorded["companion_repo"] = repo
            recorded["pipe_kwargs"] = kwargs
            return cls()

        def to(self, _dev: str) -> "_FakeQwenImg2ImgPipeline":
            return self

        def __call__(
            self,
            prompt: str,
            image: Image.Image | None = None,
            num_inference_steps: int = 4,
            guidance_scale: float | None = None,
            **_kwargs: Any,
        ) -> Any:
            recorded["call"] = {
                "prompt": prompt,
                "image": image,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
            }

            class _Out:
                images = [Image.new("RGB", (32, 32), color=(90, 100, 110))]

            return _Out()

    monkeypatch.setattr(diffusers, "QwenImageTransformer2DModel", _FakeQwenTransformer)
    monkeypatch.setattr(diffusers, "QwenImagePipeline", _FailT2IQwenPipeline)
    monkeypatch.setattr(diffusers, "QwenImageImg2ImgPipeline", _FakeQwenImg2ImgPipeline)

    gen = UniversalMediaGenerator(
        model_id="Qwen/Qwen-Image",
        model_path=gguf_path,
        media_kind="image",
        max_ram_mb=8192,
        media_dir=tmp_path / "media",
    )

    ref_color = (201, 44, 88)
    ref_url = _make_png_data_url(width=24, height=18, color=ref_color)
    artifact = gen.generate(
        prompt="Transform into watercolor painting",
        input_image_urls=[ref_url],
    )

    assert artifact.file_path.is_file()
    assert not sd_cli_marker.exists(), "sd-cli T2I fast path must be skipped when input_image_urls is set"
    passed_img = recorded["call"]["image"]
    assert isinstance(passed_img, Image.Image)
    assert passed_img.size == (24, 18)
    assert passed_img.getpixel((0, 0)) == ref_color

    # T2I (no input_image_urls) still uses sd-cli fast path cleanly
    t2i_artifact = gen.generate(prompt="A mountain sunrise")
    assert t2i_artifact.file_path.is_file()
    assert sd_cli_marker.read_text(encoding="utf-8") == "called"


def test_media_generator_gguf_i2i_enforces_pixel_bounds_when_sd_cpp_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized I2I images must be rejected even when `sd-cli` is available for the GGUF model."""
    gguf_path = tmp_path / "flux1-schnell-Q4_K_M.gguf"
    gguf_path.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)

    sd_cli_marker = tmp_path / "sd_cli_should_not_run.txt"
    fake_bin = tmp_path / "fake_sd_cli_unused.py"
    fake_bin.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "from PIL import Image\n"
        "args = sys.argv[1:]\n"
        "out_p = args[args.index('-o') + 1]\n"
        f"pathlib.Path({str(sd_cli_marker)!r}).write_text('called', encoding='utf-8')\n"
        "Image.new('RGB', (64, 64), color=(1, 2, 3)).save(out_p)\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)

    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_SD_CPP_ENABLED", "1")
    monkeypatch.setenv("SHARDAI_SD_CPP_BIN", str(fake_bin))

    oversized_img = Image.new("RGB", (6000, 6000), (0, 0, 0))
    buf = io.BytesIO()
    oversized_img.save(buf, format="PNG")
    oversized_data_url = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
    assert 6000 * 6000 > MAX_INPUT_IMAGE_PIXELS

    gen = UniversalMediaGenerator(
        model_id="unsloth/FLUX.1-schnell-GGUF",
        model_path=gguf_path,
        media_kind="image",
        max_ram_mb=8192,
        media_dir=tmp_path / "media",
    )
    with pytest.raises(ValueError, match="pixel limit"):
        gen.generate(
            prompt="Oversized I2I test",
            input_image_urls=[oversized_data_url],
        )
    assert not sd_cli_marker.exists()
