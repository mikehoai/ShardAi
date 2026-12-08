"""Low-level Shard Forward Pass & Token Decoding Engine (`core-engine/models/`).

Supports true distributed PyTorch pipeline parallelism across transformer layers
(`shard_layer_start` .. `shard_layer_end`) loaded selectively from Hugging Face
`.safetensors` shards, as well as native `llama_cpp` execution for `.gguf` models.

Complies with `.antigravity/rules.md` and `.antigravity/review.md`:
- 100% Python type hints.
- Executes all PyTorch forward/decode operations inside `torch.inference_mode()`.
- Bounds per-request KV-caches with strict LRU capacity and TTL expiration.
- Explicitly releases model handles, KV-caches, and triggers `gc.collect()` on cleanup.
"""

from array import array
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
import gc
import inspect
import json
import logging
import math
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any

import numpy as np

from models.chat_normalizer import (
    UNIVERSAL_NATIVE_STOP_SEQUENCES,
    sanitize_chat_messages_for_model,
)
from models.downloader import (
    is_offline_mode,
    is_partial_gguf_shard,
    resolve_split_gguf_part_paths,
)
from models.gguf_shard_loader import (
    GgufSimpleKVCache,
    build_causal_mask_with_non_causal_spans,
    can_load_gguf_pytorch_shard,
    load_gguf_pytorch_shard,
)
from models.media_generator import (
    GeneratedMediaArtifact,
    MediaKind,
    UniversalMediaGenerator,
    detect_generative_media_kind,
)
from models.vision_projector import (
    MtmdShardedVisionProjector,
    prune_and_downscale_vision_messages,
    requires_unsupported_sharded_vision_layout,
)

logger = logging.getLogger("shardai.models.runner")

DEFAULT_HIDDEN_DIM: int = 4096
DEFAULT_TOTAL_LAYERS: int = 32
DEFAULT_NATIVE_LLAMA_N_CTX: int = 4096
HIGH_RAM_NATIVE_LLAMA_N_CTX: int = 8192
LOCAL_PREFILL_CHUNK_TOKENS: int = 512
MAX_KV_CACHE_ENTRIES: int = 8
KV_CACHE_TTL_SECONDS: float = 120.0


def _resolve_local_prefill_chunk_tokens() -> int:
    """Resolve local PyTorch prefill sub-batch size from `SHARDAI_LOCAL_PREFILL_CHUNK_TOKENS`."""
    raw = os.getenv("SHARDAI_LOCAL_PREFILL_CHUNK_TOKENS", "").strip()
    if raw:
        try:
            return max(1, min(4096, int(raw)))
        except ValueError:
            pass
    return LOCAL_PREFILL_CHUNK_TOKENS


def _resolve_prefill_chunk_ranges(
    seq_len: int,
    chunk_size: int,
    non_causal_spans: Sequence[tuple[int, int]] | None,
) -> list[tuple[int, int]]:
    """Split `[0, seq_len)` into prefill chunks without splitting any `non_causal_spans` block."""
    if seq_len <= 0:
        return []
    effective_chunk = max(1, int(chunk_size))
    clamped: list[tuple[int, int]] = []
    if non_causal_spans:
        for raw_start, raw_end in non_causal_spans:
            s = max(0, int(raw_start))
            e = min(seq_len, int(raw_end))
            if e > s:
                clamped.append((s, e))
    if not clamped:
        return [
            (offset, min(seq_len, offset + effective_chunk))
            for offset in range(0, seq_len, effective_chunk)
        ]

    clamped.sort()
    # Merge only strictly overlapping spans (s < prev_e); touching spans (s == prev_e)
    # can safely be split at their shared boundary without breaking bidirectional attention.
    merged: list[tuple[int, int]] = [clamped[0]]
    for s, e in clamped[1:]:
        prev_s, prev_e = merged[-1]
        if s < prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    ranges: list[tuple[int, int]] = []
    offset = 0
    span_idx = 0
    n_spans = len(merged)
    while offset < seq_len:
        end = min(seq_len, offset + effective_chunk)
        while span_idx < n_spans and merged[span_idx][1] <= offset:
            span_idx += 1
        probe = span_idx
        while probe < n_spans and merged[probe][0] < end:
            s, e = merged[probe]
            if s < end < e:
                # Snap back before the span when possible to bound chunk size; if the span
                # starts at `offset` and exceeds `effective_chunk`, extend to `e` so the
                # entire bidirectional vision block executes in one chunk.
                end = s if s > offset else e
                break
            probe += 1
        ranges.append((offset, end))
        offset = end
    return ranges


def resolve_native_llama_n_ctx(max_ram_mb: int) -> int:
    """Resolve `llama_cpp` context window (`4096` default, `8192` when >= 8 GB RAM, or env override)."""
    raw_override = os.getenv("SHARDAI_LLAMA_N_CTX", "").strip()
    if raw_override:
        try:
            parsed = int(raw_override)
            if 512 <= parsed <= 131072:
                return parsed
        except ValueError:
            pass
    return HIGH_RAM_NATIVE_LLAMA_N_CTX if max_ram_mb >= 8192 else DEFAULT_NATIVE_LLAMA_N_CTX


@dataclass
class _RequestSession:
    """Bounded per-request KV-cache and incremental UTF-8 decoder state."""

    created_at: float
    past_key_values: Any  # `transformers.cache_utils.DynamicCache` when PyTorch is active
    generated_ids: list[int] = field(default_factory=list)
    prev_decoded_text: str = ""
    mrope_next_pos: int | None = None


def _resolve_safetensors_files(model_dir: Path) -> list[Path]:
    """Return sorted `.safetensors` weight files in a cached model directory."""
    return sorted(p for p in model_dir.glob("*.safetensors") if p.is_file() and p.stat().st_size > 0)


def _extract_eos_token_ids(config: Any, tokenizer: Any) -> set[int]:
    """Collect all EOS / stop token IDs from Hugging Face config and tokenizer."""
    eos_ids: set[int] = set()
    cfg_eos = getattr(config, "eos_token_id", None)
    if isinstance(cfg_eos, int):
        eos_ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple, set)):
        for item in cfg_eos:
            if isinstance(item, int):
                eos_ids.add(item)

    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        eos_ids.add(tok_eos)

    for special_tok in (
        "<|im_end|>",
        "<|eot_id|>",
        "</s>",
        "<end_of_turn>",
        "<|endoftext|>",
        "<|end_of_text|>",
        "<|END_OF_TURN_TOKEN|>",
        "<|return|>",
    ):
        tok_id = tokenizer.convert_tokens_to_ids(special_tok)
        if isinstance(tok_id, int) and tok_id >= 0:
            eos_ids.add(tok_id)

    return eos_ids


_VISION_CHAT_HANDLER_FAMILIES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("qwen2.5-vl", "qwen2_5_vl", "qwen2.5_vl", "qwen25-vl", "qwen2-vl", "qwen2_vl", "qwen-vl", "qwen_vl"),
        ("Qwen25VLChatHandler", "MTMDChatHandler", "Llava15ChatHandler"),
    ),
    (
        ("gemma-4", "gemma4", "gemma_4"),
        ("Gemma4ChatHandler", "MTMDChatHandler", "Llava15ChatHandler"),
    ),
    (
        ("gemma-3", "gemma3", "gemma_3", "gemma"),
        ("MTMDChatHandler", "Gemma4ChatHandler", "Llava15ChatHandler"),
    ),
    (
        ("llama-3.2", "llama3.2", "llama_3_2", "llama-3-vision", "llama3-vision", "mllama"),
        ("Llama3VisionAlphaChatHandler", "MTMDChatHandler", "Llava15ChatHandler"),
    ),
    (
        ("minicpm",),
        ("MiniCPMv26ChatHandler", "MTMDChatHandler", "Llava15ChatHandler"),
    ),
    (
        ("moondream",),
        ("MoondreamChatHandler", "MTMDChatHandler", "Llava15ChatHandler"),
    ),
    (
        ("nanollava", "nano-llava", "nano_llava"),
        ("NanoLlavaChatHandler", "MTMDChatHandler", "Llava15ChatHandler"),
    ),
    (
        ("obsidian",),
        ("ObsidianChatHandler", "MTMDChatHandler", "Llava15ChatHandler"),
    ),
    (
        ("llava-1.6", "llava-v1.6", "llava16", "llava_1_6"),
        ("Llava16ChatHandler", "MTMDChatHandler", "Llava15ChatHandler"),
    ),
    (
        ("llava-1.5", "llava-v1.5", "llava15", "llava"),
        ("Llava15ChatHandler", "MTMDChatHandler"),
    ),
)
_DEFAULT_VISION_CHAT_HANDLERS: tuple[str, ...] = ("MTMDChatHandler", "Llava15ChatHandler")


def select_llama_chat_handler(model_id: str, mmproj_path: str) -> Any | None:
    """Select and instantiate the appropriate `llama_cpp` multimodal chat handler for `mmproj_path`."""
    try:
        from llama_cpp import llama_chat_format  # type: ignore[import-not-found]
    except Exception as exc:
        logger.warning("llama_cpp.llama_chat_format unavailable for vision mmproj: %s", exc)
        return None

    combined = f"{model_id} {Path(mmproj_path).name}".lower()
    candidate_names: tuple[str, ...] = _DEFAULT_VISION_CHAT_HANDLERS
    for tokens, candidates in _VISION_CHAT_HANDLER_FAMILIES:
        if any(token in combined for token in tokens):
            candidate_names = candidates
            break

    for cls_name in candidate_names:
        handler_cls = getattr(llama_chat_format, cls_name, None)
        if handler_cls is None:
            continue
        try:
            return handler_cls(clip_model_path=mmproj_path, verbose=False)
        except Exception as exc:
            logger.warning(
                "Failed initializing %s with mmproj %s: %s",
                cls_name,
                mmproj_path,
                exc,
            )
    return None


def messages_contain_image(messages: list[dict[str, Any]] | None) -> bool:
    """Return True if any OpenAI chat message contains an `image_url` content block."""
    if not messages:
        return False
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and str(block.get("type") or "").strip().lower() == "image_url":
                return True
    return False


class ShardModelRunner:
    """Executes forward passes across the transformer layers assigned to this node."""

    def __init__(
        self,
        model_id: str = "meta-llama/Llama-3.1-8B-Instruct",
        model_path: str | None = None,
        mmproj_path: str | None = None,
        shard_layer_start: int = 0,
        shard_layer_end: int = 15,
        total_layers: int = DEFAULT_TOTAL_LAYERS,
        n_layers: int | None = None,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        max_ram_mb: int = 4096,
        use_mmap: bool = False,
        native_handle: Any | None = None,  # Optional external PyTorch/llama_cpp handle
        hf_config: Any | None = None,  # Optional preloaded PretrainedConfig for unit tests
        hf_model: Any | None = None,  # Optional preloaded PreTrainedModel for sharding unit tests
        hf_tokenizer: Any | None = None,  # Optional preloaded tokenizer for unit tests
    ) -> None:
        self.model_id: str = model_id
        self.model_path: str | None = model_path
        self.mmproj_path: str | None = mmproj_path
        self.shard_layer_start: int = shard_layer_start
        self.shard_layer_end: int = shard_layer_end
        self.total_layers: int = total_layers
        self.n_layers: int = (
            n_layers
            if n_layers is not None
            else max(1, shard_layer_end - shard_layer_start + 1)
        )
        self.hidden_dim: int = hidden_dim
        self.max_ram_mb: int = max_ram_mb
        # SSD Disk Offloading: when True, llama_cpp memory-maps the GGUF file so weights that do
        # not fit in `max_ram_mb` are paged on demand from disk instead of triggering OOM.
        self.use_mmap: bool = use_mmap
        self._native_handle: Any | None = native_handle
        self._has_vision_chat_handler: bool = False
        self.last_native_finish_reason: str | None = None
        self._native_lock: threading.Lock = threading.Lock()
        self._stop_events_lock: threading.Lock = threading.Lock()
        self._active_stop_events: set[threading.Event] = set()
        self._closed_event: threading.Event = threading.Event()

        # PyTorch layer-sharded components
        self._is_real_pytorch: bool = False
        self._use_simple_kv_cache: bool = False
        self._hf_config: Any | None = None
        self._tokenizer: Any | None = None
        self._eos_token_ids: set[int] = set()
        self._embed_tokens: Any | None = None
        self._layers: list[Any] = []
        self._rotary_emb: Any | None = None
        self._norm: Any | None = None
        self._lm_head: Any | None = None
        self._shard_container: Any | None = None
        self._compute_dtype: Any | None = None
        self._device: Any = "cpu"
        self._ggml_engine: Any | None = None
        self._sharded_vision_projector: MtmdShardedVisionProjector | None = None
        self._media_generator: UniversalMediaGenerator | None = None
        self.media_kind: MediaKind | None = None
        self._is_media_model: bool = False
        self._sessions: OrderedDict[str, _RequestSession] = OrderedDict()

        detected_media = detect_generative_media_kind(self.model_id, self.model_path)
        if hf_model is not None and hf_config is not None:
            self._init_from_existing_hf_model(
                hf_model=hf_model,
                hf_config=hf_config,
                hf_tokenizer=hf_tokenizer,
            )
        elif self._native_handle is None and detected_media is not None:
            self.media_kind = detected_media
            self._is_media_model = True
            self._media_generator = UniversalMediaGenerator(
                model_id=self.model_id,
                model_path=self.model_path,
                media_kind=detected_media,
                max_ram_mb=self.max_ram_mb,
                shard_layer_start=self.shard_layer_start,
                shard_layer_end=self.shard_layer_end,
                total_layers=self.total_layers,
            )
            logger.info(
                "Initialized universal %s generation runner for %s (role=%s, stage=%s, layers=%d..%d/%d)",
                detected_media,
                self.model_id,
                "HEAD" if self.is_head_node else "WORKER",
                self._media_generator.media_assignment.display_label,
                self.shard_layer_start,
                self.shard_layer_end,
                self.total_layers,
            )
        elif self._native_handle is None and self.model_path is not None:
            candidate = Path(self.model_path)
            if candidate.is_dir() and (candidate / "config.json").is_file():
                self._init_pytorch_shard_from_dir(candidate)
            elif candidate.is_file() and candidate.suffix.lower() == ".gguf":
                is_multinode = not (self.is_head_node and self.is_tail_node)
                if is_multinode and can_load_gguf_pytorch_shard(candidate):
                    self._init_pytorch_shard_from_gguf(candidate)
                else:
                    try:
                        part_paths, _ = resolve_split_gguf_part_paths(candidate)
                    except Exception:
                        part_paths = [candidate]
                    if any(is_partial_gguf_shard(p) for p in part_paths):
                        if not is_multinode and is_offline_mode():
                            logger.warning(
                                "Offline mode active with partial GGUF shard '%s'; "
                                "falling back to offline simulation mode.",
                                candidate.name,
                            )
                        else:
                            raise RuntimeError(
                                f"GGUF file '{candidate.name}' is a partial layer shard; "
                                "full weights must be downloaded before running Solo full-model inference."
                            )
                    elif candidate.stat().st_size > 1_048_576:
                        if is_multinode:
                            logger.warning(
                                "Multi-node GGUF '%s' (layers %d..%d/%d) is unsupported by PyTorch "
                                "layer sharding; falling back to llama_cpp.",
                                candidate.name,
                                self.shard_layer_start,
                                self.shard_layer_end,
                                self.total_layers,
                            )
                        try:
                            self._init_llama_cpp(str(candidate), self.n_layers)
                        except Exception:
                            if is_multinode and self._native_handle is None:
                                logger.warning(
                                    "Multi-node GGUF '%s' fallback to llama_cpp failed (_native_handle is None).",
                                    candidate.name,
                                )
                            raise
                        if is_multinode and self._native_handle is None:
                            logger.warning(
                                "Multi-node GGUF '%s' fallback to llama_cpp completed without a native handle (_native_handle is None).",
                                candidate.name,
                            )

    @property
    def is_real_model(self) -> bool:
        """Return True when executing real PyTorch sharded weights, native llama_cpp, or media Diffusion."""
        return self._is_real_pytorch or (self._native_handle is not None) or self._is_media_model

    @property
    def is_media_model(self) -> bool:
        """Return True when this runner hosts a generative Image or Video Diffusion/DiT model."""
        return self._is_media_model

    @property
    def media_stage_label(self) -> str | None:
        """Return the active distributed Diffusion stage label, or None for LLM models."""
        if self._media_generator is None:
            return None
        return self._media_generator.media_assignment.display_label

    @property
    def media_stages(self) -> list[str]:
        """Return the ordered list of Diffusion stage keys owned by this node."""
        if self._media_generator is None:
            return []
        return list(self._media_generator.media_assignment.stages)

    @property
    def media_assignment(self) -> Any:
        """Return the resolved `NodeMediaAssignment` for this node, if any."""
        if self._media_generator is None:
            return None
        return self._media_generator.media_assignment

    @property
    def has_native_llama(self) -> bool:
        """Return True when llama_cpp.Llama native engine is loaded."""
        return self._native_handle is not None

    @property
    def supports_pipeline_sharding(self) -> bool:
        """Return True when this runner supports multi-node hidden-state layer sharding."""
        return self._is_real_pytorch

    @property
    def supports_sharded_vision(self) -> bool:
        """Return True when the Head Node has an active `MtmdShardedVisionProjector` for P2P sharding."""
        return self._sharded_vision_projector is not None

    @property
    def requires_unsupported_sharded_vision_layout(self) -> bool:
        """Return True when sharded VLM vision requires M-RoPE or bidirectional image attention."""
        if self._is_media_model:
            return False
        arch = getattr(self._hf_config, "model_type", None)
        return requires_unsupported_sharded_vision_layout(
            self.model_id,
            arch=str(arch) if arch else None,
            projector=self._sharded_vision_projector,
        )

    @property
    def has_vision_support(self) -> bool:
        """Return True when multimodal vision/media input is supported on this runner."""
        if self._is_media_model or self._sharded_vision_projector is not None:
            return True
        if self._native_handle is not None and self.model_path is None:
            return True
        return self._has_vision_chat_handler

    @property
    def is_head_node(self) -> bool:
        """Return True if this node holds the embedding + initial transformer layer (layer 0)."""
        return self.shard_layer_start == 0

    @property
    def is_tail_node(self) -> bool:
        """Return True if this node holds the final transformer layer + LM head."""
        return self.shard_layer_end >= (self.total_layers - 1)

    def _init_from_existing_hf_model(
        self,
        hf_model: Any,
        hf_config: Any,
        hf_tokenizer: Any | None = None,
    ) -> None:
        """Slice an in-memory Hugging Face causal LM into only this node's assigned layers."""
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]

        self._hf_config = hf_config
        self.total_layers = int(getattr(hf_config, "num_hidden_layers", self.total_layers))
        self.hidden_dim = int(getattr(hf_config, "hidden_size", self.hidden_dim))
        self.shard_layer_end = min(self.shard_layer_end, self.total_layers - 1)
        self.n_layers = max(1, self.shard_layer_end - self.shard_layer_start + 1)

        inner_model = getattr(hf_model, "model", hf_model)
        all_layers = list(inner_model.layers)
        kept_layers = all_layers[self.shard_layer_start : self.shard_layer_end + 1]

        container = nn.Module()
        self._layers = list(kept_layers)
        container.layers = nn.ModuleList(kept_layers)

        if hasattr(inner_model, "rotary_emb") and inner_model.rotary_emb is not None:
            self._rotary_emb = inner_model.rotary_emb
            container.rotary_emb = self._rotary_emb

        if self.is_head_node and hasattr(inner_model, "embed_tokens"):
            self._embed_tokens = inner_model.embed_tokens
            container.embed_tokens = self._embed_tokens

        if self.is_tail_node:
            if hasattr(inner_model, "norm"):
                self._norm = inner_model.norm
                container.norm = self._norm
            if hasattr(hf_model, "lm_head"):
                self._lm_head = hf_model.lm_head
                container.lm_head = self._lm_head

        container.eval()
        for param in container.parameters():
            param.requires_grad_(False)

        self._compute_dtype = torch.float32
        container.to(dtype=self._compute_dtype, device="cpu")
        self._shard_container = container
        self._tokenizer = hf_tokenizer
        if hf_tokenizer is not None:
            self._eos_token_ids = _extract_eos_token_ids(hf_config, hf_tokenizer)
        else:
            cfg_eos = getattr(hf_config, "eos_token_id", None)
            if isinstance(cfg_eos, int):
                self._eos_token_ids = {cfg_eos}
        self._is_real_pytorch = True

    def _init_pytorch_shard_from_dir(self, model_dir: Path) -> None:
        """Load ONLY the assigned transformer layers from `.safetensors` using a meta skeleton."""
        safetensor_files = _resolve_safetensors_files(model_dir)
        if not safetensor_files:
            raise RuntimeError(
                f"No .safetensors weight files found in '{model_dir}'. Please reload the model."
            )

        config_path = model_dir / "config.json"
        if config_path.is_file():
            try:
                cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
                self.total_layers = int(cfg_data.get("num_hidden_layers") or self.total_layers)
                self.hidden_dim = int(cfg_data.get("hidden_size") or self.hidden_dim)
                self.shard_layer_start = max(
                    0, min(self.shard_layer_start, self.total_layers - 1)
                )
                self.shard_layer_end = max(
                    self.shard_layer_start, min(self.shard_layer_end, self.total_layers - 1)
                )
                self.n_layers = max(1, self.shard_layer_end - self.shard_layer_start + 1)
            except Exception as exc:
                logger.warning("Failed to parse config.json in %s: %s", model_dir, exc)

        try:
            import torch  # type: ignore[import-not-found]
            import torch.nn as nn  # type: ignore[import-not-found]
            from safetensors import safe_open  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoConfig,
                AutoModelForCausalLM,
                AutoTokenizer,
            )

            config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
            self._hf_config = config
            self.total_layers = int(getattr(config, "num_hidden_layers", self.total_layers))
            self.hidden_dim = int(getattr(config, "hidden_size", self.hidden_dim))
            self.shard_layer_start = max(
                0, min(self.shard_layer_start, self.total_layers - 1)
            )
            self.shard_layer_end = max(
                self.shard_layer_start, min(self.shard_layer_end, self.total_layers - 1)
            )
            self.n_layers = max(1, self.shard_layer_end - self.shard_layer_start + 1)

            if self.is_head_node or self.is_tail_node:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    str(model_dir), local_files_only=True
                )
                self._eos_token_ids = _extract_eos_token_ids(config, self._tokenizer)

            # Build zero-RAM model skeleton on PyTorch meta device and discard unowned layers
            with torch.device("meta"):
                meta_model = AutoModelForCausalLM.from_config(config)

            inner_meta = getattr(meta_model, "model", meta_model)
            kept_layers = [
                inner_meta.layers[idx]
                for idx in range(self.shard_layer_start, self.shard_layer_end + 1)
            ]

            container = nn.Module()
            container.layers = nn.ModuleList(kept_layers)
            self._layers = kept_layers

            if hasattr(inner_meta, "rotary_emb") and inner_meta.rotary_emb is not None:
                rotary_cls = type(inner_meta.rotary_emb)
                self._rotary_emb = rotary_cls(config=config)
                container.rotary_emb = self._rotary_emb

            if self.is_head_node and hasattr(inner_meta, "embed_tokens"):
                self._embed_tokens = inner_meta.embed_tokens
                container.embed_tokens = self._embed_tokens

            if self.is_tail_node:
                if hasattr(inner_meta, "norm"):
                    self._norm = inner_meta.norm
                    container.norm = self._norm
                if hasattr(meta_model, "lm_head"):
                    self._lm_head = meta_model.lm_head
                    container.lm_head = self._lm_head

            del meta_model

            # Map safetensors keys strictly for kept submodules so unowned layers never enter RAM
            target_keys: set[str] = set(container.state_dict().keys())
            loaded_state: dict[str, torch.Tensor] = {}

            for sf_path in safetensor_files:
                with safe_open(str(sf_path), framework="pt", device="cpu") as handle:
                    for raw_key in handle.keys():
                        mapped_key: str | None = None
                        if raw_key.startswith("model.layers."):
                            parts = raw_key.split(".", 3)
                            if len(parts) == 4 and parts[2].isdigit():
                                layer_num = int(parts[2])
                                if self.shard_layer_start <= layer_num <= self.shard_layer_end:
                                    local_idx = layer_num - self.shard_layer_start
                                    mapped_key = f"layers.{local_idx}.{parts[3]}"
                        elif self.is_head_node and raw_key.startswith("model.embed_tokens."):
                            mapped_key = raw_key[len("model.") :]
                        elif self.is_tail_node and raw_key.startswith("model.norm."):
                            mapped_key = raw_key[len("model.") :]
                        elif self.is_tail_node and raw_key.startswith("lm_head."):
                            mapped_key = raw_key

                        if mapped_key is not None and mapped_key in target_keys:
                            loaded_state[mapped_key] = handle.get_tensor(raw_key)

                        # Handle bidirectional weight tying (`tie_word_embeddings=True`)
                        if (
                            self.is_tail_node
                            and raw_key == "model.embed_tokens.weight"
                            and "lm_head.weight" in target_keys
                            and "lm_head.weight" not in loaded_state
                        ):
                            loaded_state["lm_head.weight"] = handle.get_tensor(raw_key)
                        elif (
                            self.is_head_node
                            and raw_key == "lm_head.weight"
                            and "embed_tokens.weight" in target_keys
                            and "embed_tokens.weight" not in loaded_state
                        ):
                            loaded_state["embed_tokens.weight"] = handle.get_tensor(raw_key)

            if not loaded_state:
                raise RuntimeError(
                    f"No matching shard tensors found in {model_dir} for layers "
                    f"{self.shard_layer_start}..{self.shard_layer_end}."
                )

            container.load_state_dict(loaded_state, strict=False, assign=True)
            loaded_state.clear()

            # Choose float32 on CPU when budget fits (3x faster on x86), else bfloat16 for half RAM
            shard_bytes_bf16 = sum(
                p.numel() * 2 for p in container.parameters() if p.device.type != "meta"
            )
            shard_mb_f32 = (shard_bytes_bf16 * 2) / (1024.0 * 1024.0)
            self._compute_dtype = (
                torch.float32 if shard_mb_f32 <= (self.max_ram_mb * 0.85) else torch.bfloat16
            )

            container.to(dtype=self._compute_dtype, device="cpu")
            container.eval()
            for param in container.parameters():
                param.requires_grad_(False)

            self._shard_container = container
            self._is_real_pytorch = True
            logger.info(
                "Loaded PyTorch shard for %s: layers %d..%d/%d (dtype=%s, role=%s)",
                self.model_id,
                self.shard_layer_start,
                self.shard_layer_end,
                self.total_layers,
                self._compute_dtype,
                "HEAD+TAIL"
                if (self.is_head_node and self.is_tail_node)
                else ("HEAD" if self.is_head_node else ("TAIL" if self.is_tail_node else "MIDDLE")),
            )
        except Exception as exc:
            logger.error(
                "Failed to load PyTorch model shard for %s (layers %d..%d): %s",
                model_dir,
                self.shard_layer_start,
                self.shard_layer_end,
                exc,
            )
            raise RuntimeError(
                f"Failed to load PyTorch model shard from '{model_dir}': {exc}. Please reload the model."
            ) from exc

    def _init_pytorch_shard_from_gguf(self, gguf_path: Path) -> None:
        """Load ONLY the assigned transformer layers from a `.gguf` file into quantized PyTorch."""
        try:
            loaded = load_gguf_pytorch_shard(
                gguf_path=gguf_path,
                shard_layer_start=self.shard_layer_start,
                shard_layer_end=self.shard_layer_end,
                max_ram_mb=self.max_ram_mb,
            )
        except Exception as exc:
            logger.exception(
                "Failed to load GGUF PyTorch shard for %s (layers %d..%d): %s",
                gguf_path,
                self.shard_layer_start,
                self.shard_layer_end,
                exc,
            )
            raise RuntimeError(
                f"Failed to load GGUF PyTorch shard from '{gguf_path}': {exc}. Please reload the model."
            ) from exc

        self._use_simple_kv_cache = True

        self._hf_config = loaded.hf_config
        self.total_layers = loaded.total_layers
        self.hidden_dim = loaded.hidden_dim
        self.shard_layer_start = loaded.shard_layer_start
        self.shard_layer_end = loaded.shard_layer_end
        self.n_layers = max(1, self.shard_layer_end - self.shard_layer_start + 1)

        self._shard_container = loaded.container
        self._layers = loaded.layers
        self._rotary_emb = loaded.rotary_emb
        self._embed_tokens = loaded.embed_tokens
        self._norm = loaded.norm
        self._lm_head = loaded.lm_head
        self._compute_dtype = loaded.compute_dtype
        self._device = loaded.device
        self._ggml_engine = loaded.ggml_engine
        self._tokenizer = loaded.tokenizer
        if self._tokenizer is not None:
            self._eos_token_ids = _extract_eos_token_ids(self._hf_config, self._tokenizer)
        else:
            cfg_eos = getattr(self._hf_config, "eos_token_id", None)
            if isinstance(cfg_eos, int):
                self._eos_token_ids = {cfg_eos}
        self._is_real_pytorch = True
        if self.is_head_node and self.mmproj_path and Path(self.mmproj_path).is_file():
            try:
                self._sharded_vision_projector = MtmdShardedVisionProjector(
                    model_path=gguf_path,
                    mmproj_path=self.mmproj_path,
                    hidden_dim=self.hidden_dim,
                )
                logger.info(
                    "Attached sharded vision projector '%s' on Head Node for %s",
                    Path(self.mmproj_path).name,
                    self.model_id,
                )
            except Exception as vis_exc:
                logger.warning(
                    "Could not initialize sharded vision projector '%s' (%s); "
                    "continuing with text-only sharded inference.",
                    self.mmproj_path,
                    vis_exc,
                )
        logger.info(
            "Loaded GGUF PyTorch shard for %s: layers %d..%d/%d (dtype=%s, role=%s)",
            self.model_id,
            self.shard_layer_start,
            self.shard_layer_end,
            self.total_layers,
            self._compute_dtype,
            "HEAD+TAIL"
            if (self.is_head_node and self.is_tail_node)
            else ("HEAD" if self.is_head_node else ("TAIL" if self.is_tail_node else "MIDDLE")),
        )

    def _init_llama_cpp(self, gguf_path: str, n_layers: int) -> None:
        """Initialize `llama_cpp.Llama` when an explicit real `.gguf` file is provided."""
        try:
            from llama_cpp import Llama  # type: ignore[import-not-found]

            use_vision_projector = bool(
                self.is_head_node
                and self.mmproj_path
                and Path(self.mmproj_path).is_file()
            )
            resolved_n_ctx = resolve_native_llama_n_ctx(self.max_ram_mb)
            effective_gpu_layers = n_layers
            gguf_file = Path(gguf_path)
            if self.use_mmap and gguf_file.is_file():
                try:
                    gguf_bytes = gguf_file.stat().st_size
                except OSError:
                    gguf_bytes = 0
                if gguf_bytes >= (64 * 1024 * 1024):
                    file_mb = float(gguf_bytes) / (1024.0 * 1024.0)
                    mmproj_mb = 0.0
                    if self.mmproj_path and Path(self.mmproj_path).is_file():
                        try:
                            mmproj_mb = float(Path(self.mmproj_path).stat().st_size) / (1024.0 * 1024.0)
                        except OSError:
                            mmproj_mb = 0.0
                    per_layer_mb = max(1.0, file_mb / float(max(1, self.total_layers)))
                    safe_gpu_budget_mb = max(0.0, (float(self.max_ram_mb) * 0.75) - mmproj_mb - 600.0)
                    effective_gpu_layers = min(n_layers, max(0, int(safe_gpu_budget_mb // per_layer_mb)))

            llama_kwargs: dict[str, Any] = {
                "model_path": gguf_path,
                "n_gpu_layers": effective_gpu_layers,
                "n_ctx": resolved_n_ctx,
                # use_mmap=True -> pages missing weights from SSD (Disk Offload, no OOM);
                # use_mlock must stay False so the OS is free to evict mapped pages.
                "use_mmap": self.use_mmap,
                "use_mlock": False,
                "verbose": False,
            }
            try:
                explicit_llama_params = {
                    name
                    for name, param in inspect.signature(Llama.__init__).parameters.items()
                    if param.kind
                    not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
                }
            except (TypeError, ValueError):
                explicit_llama_params = set()
            if (
                "flash_attn" in explicit_llama_params
                and os.getenv("SHARDAI_LLAMA_FLASH_ATTN", "true").strip().lower() != "false"
            ):
                llama_kwargs["flash_attn"] = True
            if "n_batch" in explicit_llama_params:
                llama_kwargs["n_batch"] = 1024
            if "n_ubatch" in explicit_llama_params:
                llama_kwargs["n_ubatch"] = 512

            if use_vision_projector and self.mmproj_path is not None:
                chat_handler = select_llama_chat_handler(self.model_id, self.mmproj_path)
                if chat_handler is not None:
                    llama_kwargs["chat_handler"] = chat_handler

            self._has_vision_chat_handler = "chat_handler" in llama_kwargs
            self._native_handle = Llama(**llama_kwargs)
            logger.info(
                "Initialized llama_cpp with %s (n_layers=%d, use_mmap=%s, vision=%s)",
                gguf_path,
                n_layers,
                self.use_mmap,
                "chat_handler" in llama_kwargs,
            )
        except Exception as exc:
            logger.error(
                "Failed to initialize llama_cpp for %s (n_layers=%d): %s",
                gguf_path,
                n_layers,
                exc,
            )
            raise RuntimeError(
                f"Failed to load GGUF model '{Path(gguf_path).name}' via llama_cpp: {exc}. Please reload the model."
            ) from exc

    def _is_native_cancelled(
        self,
        stop_event: threading.Event | None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Return True when the runner is releasing or the caller requested cancellation."""
        return (
            self._closed_event.is_set()
            or (stop_event is not None and stop_event.is_set())
            or (cancel_event is not None and cancel_event.is_set())
        )

    def stream_native(
        self,
        prompt: str,
        messages: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        stop_event: threading.Event | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[tuple[int, str, bool]]:
        """Stream real tokens directly from native llama_cpp handle."""
        if self._native_handle is None or self._is_native_cancelled(stop_event, cancel_event):
            return

        tracked_events = [ev for ev in (stop_event, cancel_event) if ev is not None]
        if tracked_events:
            with self._stop_events_lock:
                self._active_stop_events.update(tracked_events)

        try:
            with self._native_lock:
                self.last_native_finish_reason = None
                native_handle = self._native_handle
                if native_handle is None or self._is_native_cancelled(stop_event, cancel_event):
                    return

                use_chat: bool = bool(messages)
                if use_chat:
                    clean_messages = sanitize_chat_messages_for_model(messages) or messages
                    if messages_contain_image(clean_messages):
                        if not self.has_vision_support:
                            raise ValueError(
                                f"Model '{self.model_id}' does not support image or vision attachments "
                                "(no vision projector loaded). Please switch to a Vision/Multimodal "
                                "model or remove the image attachment."
                            )
                        clean_messages, _ = prune_and_downscale_vision_messages(clean_messages)
                    try:
                        stream = native_handle.create_chat_completion(
                            messages=clean_messages,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            stop=list(UNIVERSAL_NATIVE_STOP_SEQUENCES),
                            stream=True,
                        )
                    except TypeError as exc:
                        # Fallback if a mock/custom native_handle does not accept `stop`
                        if "stop" in str(exc):
                            try:
                                stream = native_handle.create_chat_completion(
                                    messages=clean_messages,
                                    max_tokens=max_tokens,
                                    temperature=temperature,
                                    stream=True,
                                )
                            except TypeError as inner_exc:
                                raise ValueError(
                                    f"Model '{self.model_id}' does not support this attachment format "
                                    f"(model error: {inner_exc}). Please switch to a Vision/Multimodal model or send text only."
                                ) from inner_exc
                        else:
                            raise ValueError(
                                f"Model '{self.model_id}' does not support this attachment format "
                                f"(model error: {exc}). Please switch to a Vision/Multimodal model or send text only."
                            ) from exc
                else:
                    stream = native_handle.create_completion(
                        prompt=prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        stream=True,
                    )

                step: int = 0
                try:
                    for chunk in stream:
                        if self._is_native_cancelled(stop_event, cancel_event):
                            break
                        choice = chunk["choices"][0]
                        raw_text = (
                            choice.get("delta", {}).get("content", "")
                            if use_chat
                            else choice.get("text", "")
                        )
                        text: str = raw_text if isinstance(raw_text, str) else ""
                        finish = choice.get("finish_reason")
                        if isinstance(finish, str) and finish:
                            self.last_native_finish_reason = finish
                        is_eos: bool = finish is not None and finish != ""
                        if text or is_eos:
                            yield step, text, bool(is_eos)
                            step += 1
                            if is_eos or self._is_native_cancelled(stop_event, cancel_event):
                                break
                finally:
                    close_stream = getattr(stream, "close", None)
                    if callable(close_stream):
                        close_stream()
        finally:
            if tracked_events:
                with self._stop_events_lock:
                    for ev in tracked_events:
                        self._active_stop_events.discard(ev)

    def _evict_expired_sessions(self) -> None:
        """Enforce TTL and LRU capacity bounds on cached per-request KV states."""
        now = time.monotonic()
        expired = [
            req_id
            for req_id, sess in self._sessions.items()
            if (now - sess.created_at) > KV_CACHE_TTL_SECONDS
        ]
        for req_id in expired:
            self._sessions.pop(req_id, None)

        while len(self._sessions) > MAX_KV_CACHE_ENTRIES:
            self._sessions.popitem(last=False)

    def _get_or_create_session(self, request_id: str, step_index: int) -> _RequestSession:
        """Retrieve or create a bounded KV-cache session for `request_id`."""
        self._evict_expired_sessions()
        if step_index == 0 or request_id not in self._sessions:
            if self._use_simple_kv_cache:
                past_key_values: Any = GgufSimpleKVCache()
            else:
                from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

                try:
                    past_key_values = DynamicCache(config=self._hf_config)
                except TypeError:
                    past_key_values = DynamicCache()

            session = _RequestSession(
                created_at=time.monotonic(),
                past_key_values=past_key_values,
            )
            self._sessions[request_id] = session
            self._evict_expired_sessions()
            return session

        self._sessions.move_to_end(request_id)
        return self._sessions[request_id]

    def release_request_cache(self, request_id: str) -> None:
        """Drop KV-cache and decoding history for a completed/aborted request."""
        self._sessions.pop(request_id, None)

    def get_request_kv_length(self, request_id: str) -> int:
        """Return current KV-cache sequence length on this node for `request_id`."""
        session = self._sessions.get(request_id)
        if session is None or session.past_key_values is None:
            return 0
        try:
            return int(session.past_key_values.get_seq_length(self.shard_layer_start))
        except Exception:
            return 0

    def rollback_request_cache(self, request_id: str, new_seq_len: int) -> bool:
        """Deterministically truncate KV-cache (and M-RoPE offset) for `request_id`."""
        session = self._sessions.get(request_id)
        if session is None or session.past_key_values is None:
            return False
        target_len = max(0, int(new_seq_len))
        cache = session.past_key_values
        cur_len = self.get_request_kv_length(request_id)
        if cur_len <= target_len:
            return False
        if session.mrope_next_pos is not None:
            delta = cur_len - target_len
            session.mrope_next_pos = max(0, session.mrope_next_pos - delta)
        truncate_fn = getattr(cache, "truncate", None)
        if callable(truncate_fn):
            truncate_fn(target_len)
            return True
        if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
            for i in range(len(cache.key_cache)):
                if cache.key_cache[i] is not None and cache.key_cache[i].shape[-2] > target_len:
                    cache.key_cache[i] = cache.key_cache[i][..., :target_len, :]
                    cache.value_cache[i] = cache.value_cache[i][..., :target_len, :]
            if hasattr(cache, "_seen_tokens"):
                cache._seen_tokens = target_len
            return True
        return False

    @staticmethod
    def _flatten_message_content(content: Any) -> str:
        """Flatten string or OpenAI multimodal content blocks into plain text."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = str(block.get("type") or "").strip().lower()
                if btype == "image_url":
                    parts.append("[image]")
                elif "text" in block:
                    text_val = str(block.get("text") or "").strip()
                    if text_val:
                        parts.append(text_val)
            return " ".join(parts).strip()
        return str(content) if content is not None else ""

    def tokenize_chat(self, messages: list[dict[str, Any]]) -> list[int]:
        """Apply chat template (when available) and tokenize chat messages into token IDs."""
        if messages_contain_image(messages):
            raise ValueError(
                "Multimodal image attachments require single-node native vision execution "
                "and cannot be flattened into text-only sharded token IDs."
            )
        cleaned_messages = sanitize_chat_messages_for_model(messages) or messages
        text_messages: list[dict[str, str]] = [
            {
                "role": str(m.get("role") or "user"),
                "content": self._flatten_message_content(m.get("content")),
            }
            for m in cleaned_messages
        ]
        if self._tokenizer is not None:
            if getattr(self._tokenizer, "chat_template", None):
                encoded = self._tokenizer.apply_chat_template(
                    text_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
                if hasattr(encoded, "get") and "input_ids" in encoded:
                    encoded = encoded["input_ids"]
                elif hasattr(encoded, "input_ids"):
                    encoded = encoded.input_ids
                if isinstance(encoded, list) and encoded and isinstance(encoded[0], list):
                    encoded = encoded[0]
                return [int(t) for t in encoded]

            joined = "\n".join(f"[{m['role']}] {m['content']}" for m in text_messages)
            return [int(t) for t in self._tokenizer.encode(joined, add_special_tokens=True)]

        joined_fallback = "\n".join(f"[{m['role']}] {m['content']}" for m in text_messages)
        return self.tokenize(joined_fallback)

    def tokenize(self, prompt: str) -> list[int]:
        """Convert input prompt text into token IDs (Head Node only)."""
        if not prompt.strip():
            return [1]

        if self._tokenizer is not None:
            if getattr(self._tokenizer, "chat_template", None):
                return self.tokenize_chat([{"role": "user", "content": prompt}])
            return [int(t) for t in self._tokenizer.encode(prompt, add_special_tokens=True)]

        if self._native_handle is not None and hasattr(self._native_handle, "tokenize"):
            raw_tokens: list[int] = self._native_handle.tokenize(
                prompt.encode("utf-8"), add_bos=True
            )
            return raw_tokens

        words: list[str] = prompt.strip().split()
        return [1] + [(abs(hash(word)) % 31999) + 2 for word in words]

    def forward_multimodal_prefill(
        self,
        messages: list[dict[str, Any]],
        request_id: str = "default",
        approved_media_dir: Path | None = None,
    ) -> tuple[bytes, tuple[int, int]]:
        """Project multimodal `messages` (text + images/video frames) on Head Node and run Head layers."""
        out_bytes, out_shape, _, _ = self.forward_multimodal_prefill_with_layout(
            messages,
            request_id=request_id,
            approved_media_dir=approved_media_dir,
        )
        return out_bytes, out_shape

    def forward_multimodal_prefill_with_layout(
        self,
        messages: list[dict[str, Any]],
        request_id: str = "default",
        approved_media_dir: Path | None = None,
    ) -> tuple[bytes, tuple[int, int], np.ndarray | None, list[tuple[int, int]]]:
        """Project multimodal `messages` and return `(hidden_bytes, shape, mrope_pos, spans)`."""
        if not self._is_real_pytorch or self._sharded_vision_projector is None:
            raise RuntimeError(
                "Sharded multimodal vision projector is not active on this Head Node."
            )
        if self._embed_tokens is None:
            raise RuntimeError("Head node embedding layer is not loaded for multimodal prefill.")

        import torch  # type: ignore[import-not-found]

        def _embed_ids(token_ids: list[int] | tuple[int, ...]) -> torch.Tensor:
            with torch.inference_mode():
                ids_t = torch.tensor([list(token_ids)], dtype=torch.long)
                return self._embed_tokens(ids_t).squeeze(0).to(device="cpu", dtype=torch.float32)

        clean_messages, _ = prune_and_downscale_vision_messages(
            messages,
            approved_media_dir=approved_media_dir,
        )
        proj = self._sharded_vision_projector
        mrope_positions: np.ndarray | None = None
        non_causal_spans: list[tuple[int, int]] = []
        layout_fn = getattr(proj, "project_messages_with_layout", None)
        if callable(layout_fn):
            layout = layout_fn(
                clean_messages,
                _embed_ids,
                approved_media_dir=approved_media_dir,
            )
            embd_2d = layout.embeddings
            mrope_positions = layout.mrope_positions
            non_causal_spans = list(layout.non_causal_spans)
        else:
            embd_2d = proj.project_messages_to_embeddings(
                clean_messages,
                _embed_ids,
                approved_media_dir=approved_media_dir,
            )

        seq_len, hidden_dim = int(embd_2d.shape[0]), int(embd_2d.shape[1])
        hidden_bytes, out_shape = self.forward_pass(
            embd_2d.numpy().tobytes(),
            shape=(seq_len, hidden_dim),
            request_id=request_id,
            step_index=0,
            mrope_positions=mrope_positions,
            non_causal_spans=non_causal_spans,
        )
        return hidden_bytes, out_shape, mrope_positions, non_causal_spans

    def generate_media(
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
        stop_event: threading.Event | None = None,
        on_step: Any | None = None,
    ) -> GeneratedMediaArtifact:
        """Execute Image or Video generation on the Head Node's `UniversalMediaGenerator`."""
        if self._media_generator is None:
            raise RuntimeError(
                f"Model '{self.model_id}' is not configured as a Head-Node media generator."
            )
        return self._media_generator.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            input_image_urls=input_image_urls,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            num_frames=num_frames,
            guidance_scale=guidance_scale,
            stop_event=stop_event,
            on_step=on_step,
        )

    def run_media_text_encode(self, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute distributed `text_encode` stage on the Head node's media generator."""
        if self._media_generator is None:
            raise RuntimeError(f"Model '{self.model_id}' has no initialized media generator.")
        return self._media_generator.run_text_encode_stage(**kwargs)

    def run_media_denoise(
        self,
        conditioning_tensors: dict[str, Any],
        metadata: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute distributed `denoise` stage (local or DiT-sharded) on this node."""
        if self._media_generator is None:
            raise RuntimeError(f"Model '{self.model_id}' has no initialized media generator.")
        return self._media_generator.run_denoise_stage(conditioning_tensors, metadata, **kwargs)

    def run_media_dit_shard(
        self,
        tensors: dict[str, Any],
        metadata: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute a partial DiT block slice on a middle/tail denoiser worker peer."""
        if self._media_generator is None:
            raise RuntimeError(f"Model '{self.model_id}' has no initialized media generator.")
        return self._media_generator.run_denoise_step_shard(tensors, metadata)

    def run_media_vae_decode(
        self,
        latent_tensors: dict[str, Any],
        metadata: dict[str, Any],
    ) -> GeneratedMediaArtifact:
        """Execute distributed `vae_decode` stage on the Tail VAE node."""
        if self._media_generator is None:
            raise RuntimeError(f"Model '{self.model_id}' has no initialized media generator.")
        return self._media_generator.run_vae_decode_stage(latent_tensors, metadata)

    def embed_tokens_to_raw_tensor(self, token_ids: list[int]) -> tuple[bytes, tuple[int, int]]:
        """Project input token IDs into an initial contiguous float32 tensor buffer."""
        if self._is_real_pytorch and self._embed_tokens is not None:
            import torch  # type: ignore[import-not-found]

            with torch.inference_mode():
                ids_tensor = torch.tensor([token_ids], dtype=torch.long)
                embedded = self._embed_tokens(ids_tensor).squeeze(0).to(torch.float32).contiguous()
                return embedded.numpy().tobytes(), (int(embedded.shape[0]), int(embedded.shape[1]))

        seq_len: int = max(1, min(len(token_ids), 16))
        seed_val: float = float(sum(token_ids) % 997) * 0.001
        base_row = array(
            "f",
            (math.sin(seed_val + (i * 0.01)) * 0.1 for i in range(self.hidden_dim)),
        )
        full_buffer: bytes = base_row.tobytes() * seq_len
        return full_buffer, (seq_len, self.hidden_dim)

    def forward_pass(
        self,
        input_data: bytes | memoryview | list[int],
        shape: tuple[int, int] | None = None,
        request_id: str = "default",
        step_index: int = 0,
        mrope_positions: np.ndarray | None = None,
        non_causal_spans: Sequence[tuple[int, int]] | None = None,
    ) -> tuple[bytes, tuple[int, int]]:
        """Run input tokens or upstream hidden-state tensor through this node's assigned layers."""
        # Real PyTorch Layer-Sharded Execution Path
        if self._is_real_pytorch:
            import torch  # type: ignore[import-not-found]

            with torch.inference_mode():
                session = self._get_or_create_session(request_id, step_index)
                target_device = self._device
                if isinstance(input_data, list):
                    if self._embed_tokens is None:
                        raise RuntimeError("Head node embedding layer is not loaded.")
                    ids_tensor = torch.tensor([input_data], dtype=torch.long)
                    hidden_states = self._embed_tokens(ids_tensor).to(
                        device=target_device, dtype=self._compute_dtype
                    )
                else:
                    raw_in = bytes(input_data)
                    if shape is not None:
                        seq_len, hidden_dim = shape
                    else:
                        seq_len = max(1, (len(raw_in) // 4) // self.hidden_dim)
                        hidden_dim = self.hidden_dim
                    hidden_states = (
                        torch.frombuffer(bytearray(raw_in), dtype=torch.float32)
                        .reshape(1, seq_len, hidden_dim)
                        .to(device=target_device, dtype=self._compute_dtype)
                    )

                seq_len = int(hidden_states.shape[1])
                chunk_size = _resolve_local_prefill_chunk_tokens()
                is_gemma3_text = (
                    getattr(self._hf_config, "model_type", "") == "gemma3_text"
                    and isinstance(getattr(self._hf_config, "layer_types", None), (list, tuple))
                )
                layer_types = getattr(self._hf_config, "layer_types", None)
                chunk_outputs: list[torch.Tensor] = []

                active_spans = non_causal_spans if (non_causal_spans and step_index == 0) else None
                for offset, chunk_end in _resolve_prefill_chunk_ranges(
                    seq_len, chunk_size, active_spans
                ):
                    chunk_hidden = hidden_states[:, offset:chunk_end, :]
                    chunk_seq_len = int(chunk_hidden.shape[1])
                    chunk_past_len = int(
                        session.past_key_values.get_seq_length(self.shard_layer_start)
                    )
                    if mrope_positions is not None and step_index == 0:
                        pos_arr = np.asarray(mrope_positions, dtype=np.int64)
                        pos_slice = pos_arr[:, offset : offset + chunk_seq_len]
                        rope_position_ids = torch.from_numpy(
                            np.ascontiguousarray(pos_slice[:, None, :])
                        ).to(device=target_device, dtype=torch.long)
                        position_ids = torch.arange(
                            chunk_past_len,
                            chunk_past_len + chunk_seq_len,
                            dtype=torch.long,
                            device=target_device,
                        ).unsqueeze(0)
                    elif session.mrope_next_pos is not None:
                        pos_start = session.mrope_next_pos + offset
                        position_ids = torch.arange(
                            pos_start,
                            pos_start + chunk_seq_len,
                            dtype=torch.long,
                            device=target_device,
                        ).unsqueeze(0)
                        rope_position_ids = position_ids
                    else:
                        position_ids = torch.arange(
                            chunk_past_len,
                            chunk_past_len + chunk_seq_len,
                            dtype=torch.long,
                            device=target_device,
                        ).unsqueeze(0)
                        rope_position_ids = position_ids
                    cache_position = torch.arange(
                        chunk_past_len,
                        chunk_past_len + chunk_seq_len,
                        dtype=torch.long,
                        device=target_device,
                    )

                    position_embeddings: Any = None
                    if self._rotary_emb is not None:
                        if is_gemma3_text and isinstance(layer_types, (list, tuple)):
                            position_embeddings = {
                                lt: self._rotary_emb(chunk_hidden, rope_position_ids, lt)
                                for lt in set(layer_types)
                            }
                        else:
                            position_embeddings = self._rotary_emb(chunk_hidden, rope_position_ids)

                    attention_mask: torch.Tensor | None = None
                    if non_causal_spans and step_index == 0:
                        attention_mask = build_causal_mask_with_non_causal_spans(
                            seq_len=chunk_seq_len,
                            kv_len=chunk_past_len + chunk_seq_len,
                            non_causal_spans=non_causal_spans,
                            dtype=chunk_hidden.dtype,
                            device=target_device,
                        )
                    elif chunk_seq_len > 1 and not (
                        self._use_simple_kv_cache and chunk_past_len == 0
                    ):
                        total_kv_len = chunk_past_len + chunk_seq_len
                        min_val = torch.finfo(chunk_hidden.dtype).min
                        mask = torch.full(
                            (1, 1, chunk_seq_len, total_kv_len),
                            fill_value=min_val,
                            dtype=chunk_hidden.dtype,
                            device=target_device,
                        )
                        attention_mask = torch.triu(mask, diagonal=1 + chunk_past_len)

                    for layer in self._layers:
                        layer_pos_emb = (
                            position_embeddings.get(getattr(layer, "attention_type", "full_attention"))
                            if isinstance(position_embeddings, dict)
                            else position_embeddings
                        )
                        layer_out = layer(
                            chunk_hidden,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            past_key_values=session.past_key_values,
                            use_cache=True,
                            cache_position=cache_position,
                            position_embeddings=layer_pos_emb,
                        )
                        chunk_hidden = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                    chunk_outputs.append(chunk_hidden)

                if mrope_positions is not None and step_index == 0:
                    session.mrope_next_pos = int(np.max(mrope_positions)) + 1
                elif session.mrope_next_pos is not None:
                    session.mrope_next_pos += seq_len

                hidden_states = (
                    chunk_outputs[0]
                    if len(chunk_outputs) == 1
                    else torch.cat(chunk_outputs, dim=1)
                )

                out_f32 = (
                    hidden_states.squeeze(0)
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
                )
                return out_f32.numpy().tobytes(), (int(out_f32.shape[0]), int(out_f32.shape[1]))

        if self._native_handle is not None and not self.supports_pipeline_sharding:
            raise RuntimeError(
                "Distributed hidden-state forward_pass is not supported for GGUF "
                "(llama_cpp) models. Distributed layer sharding requires Safetensors/PyTorch "
                "weights or single-node GGUF execution."
            )

        # Simulation / Fallback Path (offline unit tests without physical weights)
        if isinstance(input_data, list):
            raw_bytes, tensor_shape = self.embed_tokens_to_raw_tensor(input_data)
        else:
            raw_bytes = bytes(input_data)
            if shape is not None:
                tensor_shape = shape
            else:
                total_floats = len(raw_bytes) // 4
                seq_len = max(1, total_floats // self.hidden_dim)
                tensor_shape = (seq_len, self.hidden_dim)

        buf = bytearray(raw_bytes)
        if len(buf) >= 16:
            f0, f1, f2, f3 = struct.unpack_from("<ffff", buf, 0)
            layer_span = float(self.shard_layer_end - self.shard_layer_start + 1)
            scale = 1.0 + (layer_span / float(max(1, self.total_layers))) * 0.05
            struct.pack_into(
                "<ffff",
                buf,
                0,
                f0 * scale + 0.001 * self.shard_layer_start,
                f1 * scale + 0.001 * self.shard_layer_end,
                f2 * scale,
                f3 + layer_span * 0.01,
            )

        return bytes(buf), tensor_shape

    def decode_final_layer_to_token(
        self,
        hidden_state_bytes: bytes,
        step_index: int,
        max_tokens: int = 16,
        request_id: str = "default",
        temperature: float = 0.7,
    ) -> tuple[int, str, bool]:
        """Decode the final layer's output hidden-state tensor into a text token (Tail Node only)."""
        if self._is_real_pytorch:
            if self._norm is None or self._lm_head is None:
                raise RuntimeError("Tail node norm/lm_head is not loaded.")

            import torch  # type: ignore[import-not-found]

            with torch.inference_mode():
                num_floats = len(hidden_state_bytes) // 4
                seq_len = max(1, num_floats // self.hidden_dim)
                last_offset = (seq_len - 1) * self.hidden_dim * 4
                last_slice = hidden_state_bytes[last_offset : last_offset + self.hidden_dim * 4]
                last_hidden = (
                    torch.frombuffer(bytearray(last_slice), dtype=torch.float32)
                    .reshape(1, 1, self.hidden_dim)
                    .to(device=self._device, dtype=self._compute_dtype)
                )

                normed = self._norm(last_hidden)
                logits = self._lm_head(normed)[0, -1, :].to(
                    device="cpu", dtype=torch.float32
                )
                softcap = getattr(self._hf_config, "final_logit_softcapping", None)
                if (
                    not isinstance(softcap, bool)
                    and isinstance(softcap, (int, float))
                    and softcap > 0
                ):
                    logits = torch.tanh(logits / float(softcap)) * float(softcap)

                session = self._sessions.get(request_id)
                if session is None:
                    session = self._get_or_create_session(request_id, step_index)

                if temperature <= 0.05:
                    token_id = int(torch.argmax(logits).item())
                else:
                    # Mild repetition penalty during sampling to prevent small models from looping
                    if session.generated_ids:
                        recent_ids = torch.tensor(
                            list(set(session.generated_ids[-32:])), dtype=torch.long
                        )
                        logits_at_recent = logits[recent_ids]
                        logits[recent_ids] = torch.where(
                            logits_at_recent > 0,
                            logits_at_recent / 1.12,
                            logits_at_recent * 1.12,
                        )
                    scaled = logits / float(temperature)
                    top_k = min(40, int(scaled.shape[-1]))
                    top_vals, top_idx = torch.topk(scaled, k=top_k)
                    probs = torch.softmax(top_vals, dim=-1)
                    sampled_pos = int(torch.multinomial(probs, num_samples=1).item())
                    token_id = int(top_idx[sampled_pos].item())

                is_eos: bool = (token_id in self._eos_token_ids) or (
                    (step_index + 1) >= max_tokens
                )

                session.generated_ids.append(token_id)
                if self._tokenizer is not None:
                    full_decoded: str = self._tokenizer.decode(
                        session.generated_ids,
                        skip_special_tokens=True,
                    )
                    token_text: str = full_decoded[len(session.prev_decoded_text) :]
                    session.prev_decoded_text = full_decoded
                else:
                    token_text = "" if token_id in self._eos_token_ids else f"<{token_id}>"

                if is_eos:
                    self.release_request_cache(request_id)

                return token_id, token_text, is_eos

        if self._native_handle is not None:
            raise RuntimeError(
                "Distributed hidden-state token decoding is not supported for GGUF "
                "(llama_cpp) models. Distributed layer sharding requires Safetensors/PyTorch "
                "weights or single-node GGUF execution."
            )

        raise RuntimeError(
            "Model weights are not loaded for inference. Please reload the model and try again."
        )

    def decode_multi_step_tokens(
        self,
        hidden_state_bytes: bytes,
        shape: tuple[int, int] | None = None,
        *,
        step_index: int = 0,
        max_tokens: int = 4096,
        request_id: str = "default",
    ) -> list[tuple[int, str, bool]]:
        """Decode argmax tokens for every position in `hidden_state_bytes` in one `lm_head` call."""
        if not self._is_real_pytorch or self._norm is None or self._lm_head is None:
            raise RuntimeError("Tail node norm/lm_head is not loaded.")

        import torch  # type: ignore[import-not-found]

        with torch.inference_mode():
            if shape is not None:
                seq_len, hidden_dim = shape
            else:
                num_floats = len(hidden_state_bytes) // 4
                seq_len = max(1, num_floats // self.hidden_dim)
                hidden_dim = self.hidden_dim
            hidden = (
                torch.frombuffer(bytearray(hidden_state_bytes), dtype=torch.float32)
                .reshape(1, seq_len, hidden_dim)
                .to(device=self._device, dtype=self._compute_dtype)
            )
            normed = self._norm(hidden)
            logits = self._lm_head(normed)[0].to(device="cpu", dtype=torch.float32)
            softcap = getattr(self._hf_config, "final_logit_softcapping", None)
            if (
                not isinstance(softcap, bool)
                and isinstance(softcap, (int, float))
                and softcap > 0
            ):
                logits = torch.tanh(logits / float(softcap)) * float(softcap)

            token_ids_batch = torch.argmax(logits, dim=-1).tolist()
            results: list[tuple[int, str, bool]] = []
            for idx, raw_id in enumerate(token_ids_batch):
                tid = int(raw_id)
                is_eos = (tid in self._eos_token_ids) or ((step_index + idx + 1) >= max_tokens)
                results.append((tid, "", is_eos))
            return results

    def commit_verified_tokens(
        self,
        request_id: str,
        verified_tokens: list[tuple[int, str, bool]],
        *,
        step_index: int = 0,
    ) -> list[tuple[int, str, bool]]:
        """Record verified tokens on Tail session and decode exact incremental UTF-8 deltas."""
        session = self._sessions.get(request_id)
        if session is None:
            session = self._get_or_create_session(request_id, step_index)
        out: list[tuple[int, str, bool]] = []
        should_release = False
        for tid, _, is_eos in verified_tokens:
            session.generated_ids.append(int(tid))
            if self._tokenizer is not None:
                full_decoded: str = self._tokenizer.decode(
                    session.generated_ids,
                    skip_special_tokens=True,
                )
                delta = full_decoded[len(session.prev_decoded_text) :]
                session.prev_decoded_text = full_decoded
            else:
                delta = "" if tid in self._eos_token_ids else f"<{tid}>"
            out.append((int(tid), delta, bool(is_eos)))
            if is_eos:
                should_release = True
        if should_release:
            self.release_request_cache(request_id)
        return out

    def release(self) -> None:
        """Explicitly release any native model handles and KV-caches to prevent RAM leaks."""
        self._closed_event.set()
        with self._stop_events_lock:
            active_events = list(self._active_stop_events)
        for evt in active_events:
            evt.set()

        self._sessions.clear()
        self._embed_tokens = None
        self._layers = []
        self._rotary_emb = None
        self._norm = None
        self._lm_head = None
        self._shard_container = None
        self._hf_config = None
        tokenizer = self._tokenizer
        self._tokenizer = None
        if tokenizer is not None:
            close_tok = getattr(tokenizer, "close", None)
            if callable(close_tok):
                close_tok()
        self._eos_token_ids.clear()
        self._is_real_pytorch = False
        self._use_simple_kv_cache = False
        ggml_engine = self._ggml_engine
        self._ggml_engine = None
        if ggml_engine is not None:
            close_engine = getattr(ggml_engine, "close", None)
            if callable(close_engine):
                close_engine()

        vis_proj = self._sharded_vision_projector
        self._sharded_vision_projector = None
        if vis_proj is not None:
            vis_proj.close()

        media_gen = self._media_generator
        self._media_generator = None
        self._is_media_model = False
        if media_gen is not None:
            media_gen.close()

        with self._native_lock:
            if self._native_handle is not None:
                close_fn = getattr(self._native_handle, "close", None)
                if callable(close_fn):
                    close_fn()
                self._native_handle = None

        gc.collect()
