"""Universal Sharded Multimodal Vision & Video Projector (`core-engine/models/vision_projector.py`).

Enables distributed multi-peer P2P pipeline inference for ANY Vision-Language Model (VLM)
without loading unowned LLM decoder layers on the Head Node:
- **GGUF + `mmproj-*.gguf` Backend (`MtmdShardedVisionProjector`):**
  Uses `llama_cpp.Llama(..., vocab_only=True)` (~0 MB LLM weight RAM, compatible even with
  sparse HTTP-Range partial GGUF shards) paired with `llama_cpp.mtmd_cpp` (`libmtmd` C++/Metal/CUDA)
  to encode single/multiple images and video keyframe sequences into projected `(seq_len, hidden_dim)`
  `float32` embeddings, interleaved with the Head Node's quantized `embed_tokens` text embeddings.
- **Safe Image Payload Decoding:**
  Decodes `data:image/...;base64,...` data URLs (and approved local media artifacts) strictly in-memory
  with bounded size checks and zero external network SSRF exposure.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
import ctypes
import logging
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch  # type: ignore[import-not-found]

from models.chat_normalizer import sanitize_chat_messages_for_model

logger = logging.getLogger("shardai.models.vision_projector")

MAX_DECODED_IMAGE_BYTES: int = 32 * 1024 * 1024  # 32 MiB per decoded image/frame
MAX_ENCODED_IMAGE_B64_CHARS: int = ((MAX_DECODED_IMAGE_BYTES + 2) // 3) * 4 + 4096
MAX_VISION_ATTACHMENTS_PER_TURN: int = 16


def decode_safe_image_data_url(
    raw_url: str,
    *,
    approved_media_dir: Path | None = None,
) -> bytes:
    """Decode a `data:image/...;base64,...` URL (or local `/v1/media/` file) safely without SSRF."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Empty image_url payload in multimodal message.")

    if cleaned.lower().startswith("data:"):
        header_sep = cleaned.find(",")
        if header_sep == -1:
            raise ValueError("Malformed data: URL in image_url (missing comma separator).")
        meta = cleaned[:header_sep].lower()
        if not meta.startswith("data:image/") or ";base64" not in meta:
            raise ValueError(
                "Unsupported image_url data URI format; expected base64-encoded data:image/*."
            )
        b64_payload = cleaned[header_sep + 1 :].strip()
        if not b64_payload:
            raise ValueError("Empty base64 image payload in data URL.")
        if len(b64_payload) > MAX_ENCODED_IMAGE_B64_CHARS:
            raise ValueError(
                f"Base64 image payload ({len(b64_payload)} chars) exceeds "
                f"{MAX_ENCODED_IMAGE_B64_CHARS} char limit."
            )
        try:
            raw_bytes = base64.b64decode(b64_payload, validate=False)
        except Exception as exc:
            raise ValueError(f"Invalid base64 image payload: {exc}") from exc
        if not raw_bytes:
            raise ValueError("Decoded base64 image payload is empty.")
        if len(raw_bytes) > MAX_DECODED_IMAGE_BYTES:
            raise ValueError(
                f"Image attachment ({len(raw_bytes)} bytes) exceeds {MAX_DECODED_IMAGE_BYTES} byte limit."
            )
        return raw_bytes

    if approved_media_dir is not None and "/v1/media/" in cleaned:
        media_name = cleaned.rsplit("/v1/media/", 1)[-1].split("?", 1)[0].strip()
        if media_name and "/" not in media_name and "\\" not in media_name and ".." not in media_name:
            candidate = (approved_media_dir / media_name).resolve()
            root = approved_media_dir.resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                st_size = candidate.stat().st_size
                if st_size > MAX_DECODED_IMAGE_BYTES:
                    raise ValueError(
                        f"Local media image ({st_size} bytes) exceeds {MAX_DECODED_IMAGE_BYTES} byte limit."
                    )
                if 0 < st_size <= MAX_DECODED_IMAGE_BYTES:
                    data = candidate.read_bytes()
                    if 0 < len(data) <= MAX_DECODED_IMAGE_BYTES:
                        return data

    raise ValueError(
        "External HTTP(S) image URLs are disabled on the local P2P gateway for security; "
        "please attach images/videos directly or pass a base64 `data:image/...` URL."
    )


def extract_image_urls_and_template_messages(
    messages: list[dict[str, Any]],
    media_marker: str,
) -> tuple[list[dict[str, str]], list[str]]:
    """Convert multimodal OpenAI `messages` into Jinja-ready text messages + ordered `image_url` list."""
    cleaned_messages = sanitize_chat_messages_for_model(messages) or messages
    rendered_messages: list[dict[str, str]] = []
    image_urls: list[str] = []

    for msg in cleaned_messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            rendered_messages.append({"role": role, "content": content})
            continue
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = str(block.get("type") or "").strip().lower()
                if btype == "image_url":
                    img_field = block.get("image_url")
                    url_val = (
                        str(img_field.get("url") or "").strip()
                        if isinstance(img_field, dict)
                        else str(img_field or "").strip()
                    )
                    if url_val:
                        image_urls.append(url_val)
                        parts.append(media_marker)
                elif "text" in block:
                    text_val = str(block.get("text") or "")
                    if text_val:
                        parts.append(text_val)
            rendered_messages.append({"role": role, "content": "\n".join(parts)})
            continue
        rendered_messages.append({"role": role, "content": str(content or "")})

    if len(image_urls) > MAX_VISION_ATTACHMENTS_PER_TURN:
        raise ValueError(
            f"Too many image/video frame attachments in one turn ({len(image_urls)} > "
            f"{MAX_VISION_ATTACHMENTS_PER_TURN})."
        )
    return rendered_messages, image_urls


def _as_positive_int(value: Any) -> int | None:
    """Return `int(value)` when `value` is a non-boolean positive integer, else None."""
    if not isinstance(value, bool) and isinstance(value, (int, np.integer)) and int(value) > 0:
        return int(value)
    return None


def _verify_mmproj_output_dim(
    mmproj_path: Path,
    vocab_llama: Any,
    expected_hidden_dim: int,
) -> None:
    """Verify `vocab_llama` and `mmproj_path` projection dimensions match `expected_hidden_dim`."""
    expected_dim = int(expected_hidden_dim)
    if expected_dim <= 0:
        raise ValueError(f"Expected hidden_dim must be > 0, got {expected_hidden_dim}.")

    n_embd_fn = getattr(vocab_llama, "n_embd", None)
    if callable(n_embd_fn):
        n_embd_val = _as_positive_int(n_embd_fn())
        if n_embd_val is not None and n_embd_val != expected_dim:
            raise ValueError(
                f"Model vocab_llama.n_embd()={n_embd_val} does not match "
                f"expected hidden_dim={expected_dim}."
            )

    if not mmproj_path.is_file() or mmproj_path.stat().st_size < 24:
        return

    try:
        from models.gguf_shard_loader import read_gguf_header_and_tensors

        gguf_index = read_gguf_header_and_tensors(mmproj_path)
    except Exception as exc:
        logger.debug(
            "Skipping GGUF header metadata verification for '%s': %s",
            mmproj_path.name,
            exc,
        )
        return

    checked_keys: list[str] = []
    if "clip.vision.projection_dim" in gguf_index.metadata:
        checked_keys.append("clip.vision.projection_dim")
    for key in gguf_index.metadata:
        if key.endswith(".projection_dim") and key not in checked_keys:
            checked_keys.append(key)

    for key in checked_keys:
        proj_dim = _as_positive_int(gguf_index.metadata.get(key))
        if proj_dim is not None and proj_dim != expected_dim:
            raise ValueError(
                f"Vision mmproj '{mmproj_path.name}' metadata '{key}'={proj_dim} "
                f"does not match expected hidden_dim={expected_dim}."
            )

    for tensor_name, tensor_info in gguf_index.tensors.items():
        lowered_name = tensor_name.lower()
        is_final_proj_weight = (
            lowered_name == "mm.model.projection.weight"
            or lowered_name.endswith(".mm_projector.weight")
        )
        is_final_proj_bias = (
            lowered_name == "mm.model.projection.bias"
            or lowered_name.endswith(".mm_projector.bias")
        )
        dims = tensor_info.dims_gguf
        if is_final_proj_bias and len(dims) == 1 and int(dims[0]) != expected_dim:
            raise ValueError(
                f"Vision mmproj '{mmproj_path.name}' tensor '{tensor_name}' dim={int(dims[0])} "
                f"does not match expected hidden_dim={expected_dim}."
            )
        if is_final_proj_weight and len(dims) == 2 and expected_dim not in (int(dims[0]), int(dims[1])):
            raise ValueError(
                f"Vision mmproj '{mmproj_path.name}' tensor '{tensor_name}' shape={dims} "
                f"does not match expected hidden_dim={expected_dim}."
            )


class MtmdShardedVisionProjector:
    """Head-Node GGUF Vision/Video projector backed by `llama_cpp.mtmd_cpp` (`vocab_only=True`)."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        mmproj_path: str | Path,
        hidden_dim: int,
        use_gpu: bool = True,
    ) -> None:
        from llama_cpp import Llama, mtmd_cpp  # type: ignore[import-not-found]

        resolved_hidden_dim = int(hidden_dim)
        if resolved_hidden_dim <= 0:
            raise ValueError(
                f"MtmdShardedVisionProjector requires hidden_dim > 0, got {hidden_dim}."
            )

        resolved_model = Path(model_path)
        resolved_mmproj = Path(mmproj_path)
        if not resolved_mmproj.is_file():
            raise FileNotFoundError(f"Vision mmproj file not found: {resolved_mmproj}")

        self.hidden_dim: int = resolved_hidden_dim
        self._mmproj_path: Path = resolved_mmproj
        self._mtmd_cpp: Any = mtmd_cpp
        self._lock: threading.Lock = threading.Lock()
        self._vocab_llama: Any | None = None
        self._mtmd_ctx: Any | None = None

        vocab_llama = Llama(
            model_path=str(resolved_model),
            vocab_only=True,
            use_mmap=True,
            verbose=False,
        )
        mtmd_ctx: Any | None = None
        try:
            _verify_mmproj_output_dim(resolved_mmproj, vocab_llama, self.hidden_dim)
            ctx_params = mtmd_cpp.mtmd_context_params_default()
            ctx_params.use_gpu = bool(use_gpu)
            ctx_params.print_timings = False
            ctx_params.n_threads = max(1, int(getattr(vocab_llama, "n_threads", 4) or 4))

            mtmd_ctx = mtmd_cpp.mtmd_init_from_file(
                str(resolved_mmproj).encode("utf-8"),
                vocab_llama.model,
                ctx_params,
            )
            if not mtmd_ctx:
                raise RuntimeError(
                    f"libmtmd failed to initialize vision context from '{resolved_mmproj.name}'."
                )
            if not mtmd_cpp.mtmd_support_vision(mtmd_ctx):
                raise RuntimeError(
                    f"Projector '{resolved_mmproj.name}' does not expose vision support."
                )
            self._vocab_llama = vocab_llama
            self._mtmd_ctx = mtmd_ctx
        except BaseException:
            if mtmd_ctx:
                try:
                    mtmd_cpp.mtmd_free(mtmd_ctx)
                except Exception:
                    pass
            close_fn = getattr(vocab_llama, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            raise

    @property
    def media_marker(self) -> str:
        raw_marker = self._mtmd_cpp.mtmd_default_marker()
        if isinstance(raw_marker, bytes):
            return raw_marker.decode("utf-8")
        return str(raw_marker)

    def _render_prompt_with_markers(self, templated_messages: list[dict[str, str]]) -> str:
        assert self._vocab_llama is not None
        chat_template = self._vocab_llama.metadata.get("tokenizer.chat_template")
        if isinstance(chat_template, str) and chat_template.strip():
            try:
                from jinja2.sandbox import ImmutableSandboxedEnvironment  # type: ignore[import-not-found]

                env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

                def _raise_exc(msg: str) -> None:
                    raise ValueError(msg)

                bos_id = self._vocab_llama.token_bos()
                eos_id = self._vocab_llama.token_eos()
                bos_str = (
                    self._vocab_llama.detokenize([bos_id]).decode("utf-8", errors="ignore")
                    if bos_id is not None and bos_id >= 0
                    else ""
                )
                eos_str = (
                    self._vocab_llama.detokenize([eos_id]).decode("utf-8", errors="ignore")
                    if eos_id is not None and eos_id >= 0
                    else ""
                )
                tmpl = env.from_string(chat_template)
                return str(
                    tmpl.render(
                        messages=templated_messages,
                        add_generation_prompt=True,
                        bos_token=bos_str,
                        eos_token=eos_str,
                        raise_exception=_raise_exc,
                    )
                )
            except Exception as exc:
                logger.debug("Sharded vision Jinja render fell back to ChatML: %s", exc)

        chunks: list[str] = []
        for msg in templated_messages:
            chunks.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        chunks.append("<|im_start|>assistant\n")
        return "".join(chunks)

    def project_messages_to_embeddings(
        self,
        messages: list[dict[str, Any]],
        embed_token_ids_fn: Callable[[Sequence[int]], torch.Tensor],
        *,
        approved_media_dir: Path | None = None,
    ) -> torch.Tensor:
        """Encode multimodal `messages` into a `(seq_len, hidden_dim)` float32 tensor on CPU."""
        with self._lock:
            if self._mtmd_ctx is None or self._vocab_llama is None:
                raise RuntimeError("Sharded vision projector has been released.")

            marker = self.media_marker
            templated_messages, image_urls = extract_image_urls_and_template_messages(
                messages, marker
            )
            if not image_urls:
                raise ValueError("No image_url blocks found in multimodal messages.")

            rendered_prompt = self._render_prompt_with_markers(templated_messages)
            mtmd_cpp = self._mtmd_cpp
            bitmaps: list[Any] = []
            try:
                for raw_url in image_urls:
                    img_bytes = decode_safe_image_data_url(
                        raw_url,
                        approved_media_dir=approved_media_dir,
                    )
                    c_buf = (ctypes.c_uint8 * len(img_bytes)).from_buffer(bytearray(img_bytes))
                    bmp = mtmd_cpp.mtmd_helper_bitmap_init_from_buf(
                        self._mtmd_ctx,
                        c_buf,
                        len(img_bytes),
                        False,
                    )
                    if not bmp:
                        raise ValueError(
                            "Failed to decode image attachment; supported formats are PNG, JPEG, WebP, BMP, and GIF."
                        )
                    bitmaps.append(bmp)

                input_text = mtmd_cpp.mtmd_input_text()
                prompt_bytes = rendered_prompt.encode("utf-8")
                input_text.text = prompt_bytes
                input_text.text_len = len(prompt_bytes)
                input_text.add_special = True
                input_text.parse_special = True

                chunks = mtmd_cpp.mtmd_input_chunks_init()
                if not chunks:
                    raise RuntimeError("Failed to allocate mtmd_input_chunks.")

                try:
                    bmp_array = (mtmd_cpp.mtmd_bitmap_p_ctypes * len(bitmaps))(*bitmaps)
                    rc = mtmd_cpp.mtmd_tokenize(
                        self._mtmd_ctx,
                        chunks,
                        ctypes.byref(input_text),
                        bmp_array,
                        len(bitmaps),
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"Multimodal vision tokenization failed with mtmd status {rc}."
                        )

                    n_chunks = int(mtmd_cpp.mtmd_input_chunks_size(chunks))
                    embd_segments: list[torch.Tensor] = []
                    output_dim_verified = False

                    for idx in range(n_chunks):
                        chunk = mtmd_cpp.mtmd_input_chunks_get(chunks, idx)
                        if not chunk:
                            continue
                        chunk_type = mtmd_cpp.mtmd_input_chunk_get_type(chunk)
                        if chunk_type == mtmd_cpp.MTMD_INPUT_CHUNK_TYPE_TEXT:
                            n_tok_out = ctypes.c_size_t()
                            tok_ptr = mtmd_cpp.mtmd_input_chunk_get_tokens_text(
                                chunk, ctypes.byref(n_tok_out)
                            )
                            if tok_ptr and n_tok_out.value > 0:
                                token_ids = [int(tok_ptr[j]) for j in range(n_tok_out.value)]
                                text_embd = embed_token_ids_fn(token_ids)
                                if text_embd.ndim == 3:
                                    text_embd = text_embd.squeeze(0)
                                embd_segments.append(
                                    text_embd.detach().to(device="cpu", dtype=torch.float32)
                                )
                        elif chunk_type == mtmd_cpp.MTMD_INPUT_CHUNK_TYPE_IMAGE:
                            n_img_tokens = int(mtmd_cpp.mtmd_input_chunk_get_n_tokens(chunk))
                            if n_img_tokens <= 0:
                                continue
                            enc_rc = mtmd_cpp.mtmd_encode_chunk(self._mtmd_ctx, chunk)
                            if enc_rc != 0:
                                raise RuntimeError(
                                    f"Vision mmproj encoding failed on image chunk {idx} (code {enc_rc})."
                                )
                            embd_ptr = mtmd_cpp.mtmd_get_output_embd(self._mtmd_ctx)
                            if not embd_ptr:
                                raise RuntimeError("mtmd_get_output_embd returned NULL pointer.")
                            if not output_dim_verified:
                                _verify_mmproj_output_dim(
                                    self._mmproj_path,
                                    self._vocab_llama,
                                    self.hidden_dim,
                                )
                                output_dim_verified = True
                            float_ptr = ctypes.cast(embd_ptr, ctypes.POINTER(ctypes.c_float))
                            np_view = np.ctypeslib.as_array(
                                float_ptr,
                                shape=(n_img_tokens, self.hidden_dim),
                            )
                            img_tensor = torch.from_numpy(np_view.copy()).to(dtype=torch.float32)
                            embd_segments.append(img_tensor)

                    if not embd_segments:
                        raise RuntimeError("Multimodal projection produced zero embedding tokens.")
                    return torch.cat(embd_segments, dim=0).contiguous()
                finally:
                    mtmd_cpp.mtmd_input_chunks_free(chunks)
            finally:
                for bmp in bitmaps:
                    mtmd_cpp.mtmd_bitmap_free(bmp)

    def close(self) -> None:
        """Release native `mtmd_context` and `vocab_only` Llama model handles."""
        with self._lock:
            if self._mtmd_ctx is not None:
                try:
                    self._mtmd_cpp.mtmd_free(self._mtmd_ctx)
                except Exception:
                    pass
                self._mtmd_ctx = None
            if self._vocab_llama is not None:
                close_fn = getattr(self._vocab_llama, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
                self._vocab_llama = None
