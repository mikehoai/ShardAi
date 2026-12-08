"""Native `stable-diffusion.cpp` C++ subprocess engine for ultra-low-RAM Diffusion generation.

Executes `.gguf` diffusion/video models (FLUX, Qwen-Image, SD3, SDXL, Wan) via
an isolated `sd-cli` / `sd` subprocess when present on the host, streaming live
step progress and terminating cleanly on user cancellation with zero zombie
processes or PyTorch weight RAM overhead.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import threading
import time
from typing import Any

logger = logging.getLogger("shardai.models.sd_cpp_engine")

_STEP_RE = re.compile(
    r"(?:generating|sampling|step)[^\d]*(\d+)\s*/\s*(\d+)",
    re.IGNORECASE,
)


def is_sd_cpp_enabled() -> bool:
    """Return True unless `SHARDAI_SD_CPP_ENABLED` explicitly disables native `sd.cpp`."""
    raw = os.getenv("SHARDAI_SD_CPP_ENABLED", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def discover_sd_cpp_binary() -> Path | None:
    """Locate an executable `sd-cli` or `sd` binary from env, bundled dir, or `PATH`."""
    explicit = os.getenv("SHARDAI_SD_CPP_BIN", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p

    core_root = Path(__file__).resolve().parent.parent
    bundled_candidates = (
        core_root / "bin" / "sd-cli",
        core_root / "bin" / "sd",
        core_root / "bin" / "sd-cli.exe",
        core_root / "bin" / "sd.exe",
    )
    for cand in bundled_candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    for name in ("sd-cli", "stable-diffusion-cli", "sd"):
        resolved = shutil.which(name)
        if resolved:
            p = Path(resolved)
            if p.is_file() and os.access(p, os.X_OK):
                return p
    return None


@dataclass(frozen=True)
class SdCppRunResult:
    """Output metadata returned by a successful `stable-diffusion.cpp` run."""

    output_path: Path
    media_id: str
    width: int
    height: int
    elapsed_ms: float


class StableDiffusionCppEngine:
    """Subprocess wrapper managing `sd-cli`/`sd` execution, progress, and cancellation."""

    def __init__(self, binary_path: Path | None = None) -> None:
        self.binary_path: Path | None = binary_path or discover_sd_cpp_binary()

    @property
    def is_available(self) -> bool:
        return self.binary_path is not None and self.binary_path.is_file()

    def build_command(
        self,
        *,
        diffusion_model_path: Path,
        output_path: Path,
        prompt: str,
        negative_prompt: str | None = None,
        width: int = 512,
        height: int = 512,
        steps: int = 4,
        cfg_scale: float | None = None,
        vae_path: Path | None = None,
        t5xxl_path: Path | None = None,
        clip_l_path: Path | None = None,
        init_image_path: Path | None = None,
        extra_args: list[str] | None = None,
    ) -> list[str]:
        """Build CLI arguments for `sd-cli` / `sd` avoiding shell injection."""
        if self.binary_path is None:
            raise RuntimeError("stable-diffusion.cpp binary is not available.")

        cmd: list[str] = [
            str(self.binary_path),
            "--diffusion-model",
            str(diffusion_model_path),
            "-p",
            prompt,
            "-W",
            str(max(64, int(width))),
            "-H",
            str(max(64, int(height))),
            "--steps",
            str(max(1, int(steps))),
            "-o",
            str(output_path),
        ]
        if negative_prompt:
            cmd.extend(["-n", negative_prompt])
        if cfg_scale is not None:
            cmd.extend(["--cfg-scale", str(float(cfg_scale))])
        if vae_path is not None and vae_path.is_file():
            cmd.extend(["--vae", str(vae_path)])
        if t5xxl_path is not None and t5xxl_path.is_file():
            cmd.extend(["--t5xxl", str(t5xxl_path)])
        if clip_l_path is not None and clip_l_path.is_file():
            cmd.extend(["--clip_l", str(clip_l_path)])
        if init_image_path is not None and init_image_path.is_file():
            cmd.extend(["-i", str(init_image_path)])
        if extra_args:
            cmd.extend(extra_args)
        return cmd

    def generate_image(
        self,
        *,
        diffusion_model_path: Path,
        media_dir: Path,
        prompt: str,
        negative_prompt: str | None = None,
        width: int = 512,
        height: int = 512,
        steps: int = 4,
        cfg_scale: float | None = None,
        vae_path: Path | None = None,
        t5xxl_path: Path | None = None,
        clip_l_path: Path | None = None,
        init_image_path: Path | None = None,
        stop_event: threading.Event | None = None,
        on_step: Callable[[int, int], None] | None = None,
        timeout_seconds: float = 900.0,
    ) -> SdCppRunResult:
        """Execute `sd-cli` as an isolated child process with clean cancellation cleanup."""
        if not self.is_available:
            raise RuntimeError("stable-diffusion.cpp binary is not available.")
        media_dir.mkdir(parents=True, exist_ok=True)
        media_stem = f"gen_{secrets.token_hex(16)}"
        out_path = (media_dir / f"{media_stem}.png").resolve()
        if not out_path.is_relative_to(media_dir.resolve()):
            raise ValueError("Invalid media output path.")

        cmd = self.build_command(
            diffusion_model_path=diffusion_model_path,
            output_path=out_path,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            vae_path=vae_path,
            t5xxl_path=t5xxl_path,
            clip_l_path=clip_l_path,
            init_image_path=init_image_path,
        )

        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        output_tail: list[str] = []

        def _drain_output() -> None:
            if proc.stdout is None:
                return
            try:
                for line in proc.stdout:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    output_tail.append(stripped[:500])
                    if len(output_tail) > 40:
                        del output_tail[0]
                    m = _STEP_RE.search(stripped)
                    if m and on_step is not None:
                        try:
                            on_step(int(m.group(1)), int(m.group(2)))
                        except Exception:
                            pass
            except ValueError:
                pass

        output_thread = threading.Thread(target=_drain_output, daemon=True)
        output_thread.start()

        try:
            deadline = time.monotonic() + float(timeout_seconds)
            while proc.poll() is None:
                if stop_event is not None and stop_event.is_set():
                    self._terminate_process(proc)
                    raise RuntimeError("Media generation cancelled by user.")
                if time.monotonic() > deadline:
                    self._terminate_process(proc)
                    raise TimeoutError(
                        f"stable-diffusion.cpp timed out after {timeout_seconds:.0f}s."
                    )
                time.sleep(0.05)

            output_thread.join(timeout=2.0)
            rc = int(proc.returncode or 0)
            if rc != 0:
                detail = "; ".join(output_tail[-5:]) or f"exit code {rc}"
                raise RuntimeError(f"stable-diffusion.cpp failed ({detail}).")
            if not out_path.is_file() or out_path.stat().st_size == 0:
                raise RuntimeError("stable-diffusion.cpp completed without producing an output PNG.")

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return SdCppRunResult(
                output_path=out_path,
                media_id=media_stem,
                width=int(width),
                height=int(height),
                elapsed_ms=elapsed_ms,
            )
        except BaseException:
            if proc.poll() is None:
                self._terminate_process(proc)
            output_thread.join(timeout=1.0)
            raise
        finally:
            if not output_thread.is_alive():
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass

    @staticmethod
    def _terminate_process(proc: subprocess.Popen[Any]) -> None:
        """Terminate and reap subprocess cleanly so zero zombie processes linger."""
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
