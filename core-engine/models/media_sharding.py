"""Block-Level Sharding & Selective Weight Loading for Diffusion/DiT & Text Encoders.

Allows a multi-node cluster to split a single DiT model (FLUX.1, FLUX.2, Qwen-Image,
SD3.5, Wan, CogVideoX, or generic `transformer_blocks`/`blocks` architectures) and
large Transformer Text Encoders (T5 / Llama / Qwen) across any number of machines:
- Each node instantiates only its assigned block range `[block_start .. block_end]`.
- Out-of-range blocks are replaced with zero-parameter `_EmptyBlockStub` modules and
  immediately garbage-collected (or skipped during selective `meta`-device weight loading).
- Shard boundary hops exchange typed tensor dictionaries (`hidden_states`,
  `encoder_hidden_states`, `temb`, `image_rotary_emb`, etc.) compatible with
  `PacketType.TENSOR_BUNDLE`.
"""

from __future__ import annotations

import gc
import inspect
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import torch
import torch.nn as nn


class _EmptyBlockStub(nn.Module):
    """Zero-parameter placeholder replacing Transformer/DiT blocks hosted on remote peers."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - defensive stub
        raise RuntimeError(
            "Attempted to execute a Transformer block belonging to a remote ShardAi peer."
        )


def _replace_attribute_with_stub(parent: nn.Module, attr_name: str) -> None:
    """Release an unused input/output module attribute cleanly."""
    if hasattr(parent, attr_name):
        setattr(parent, attr_name, _EmptyBlockStub())


def _safe_invoke_block(
    block: nn.Module,
    *,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None,
    temb: torch.Tensor | None,
    rotary_emb: tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None,
    encoder_hidden_states_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Call an arbitrary `diffusers` or generic DiT block respecting its forward signature."""
    sig = inspect.signature(block.forward)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "encoder_hidden_states" in params and encoder_hidden_states is not None:
        kwargs["encoder_hidden_states"] = encoder_hidden_states
    if "encoder_hidden_states_mask" in params and encoder_hidden_states_mask is not None:
        kwargs["encoder_hidden_states_mask"] = encoder_hidden_states_mask
    if "temb" in params and temb is not None:
        kwargs["temb"] = temb
    if rotary_emb is not None:
        if "image_rotary_emb" in params:
            kwargs["image_rotary_emb"] = rotary_emb
        elif "rotary_emb" in params:
            kwargs["rotary_emb"] = rotary_emb

    if "hidden_states" in params:
        kwargs["hidden_states"] = hidden_states
        out = block(**kwargs)
    else:
        pos_args = [hidden_states]
        if (
            "encoder_hidden_states" not in kwargs
            and encoder_hidden_states is not None
            and len(params) >= 2
        ):
            pos_args.append(encoder_hidden_states)
        out = block(*pos_args, **kwargs)

    # Normalise block return shapes across HuggingFace `diffusers` families:
    # - Dual-stream blocks (`FluxTransformerBlock`, `QwenImageTransformerBlock`,
    #   `FluxSingleTransformerBlock`) return `(encoder_hidden_states, hidden_states)`
    #   or `(hidden_states, encoder_hidden_states)`. Wait: in `diffusers`, Flux returns
    #   `(encoder_hidden_states, hidden_states)` for double blocks and `hidden_states` or
    #   `(encoder_hidden_states, hidden_states)` for single blocks!
    if isinstance(out, tuple):
        if len(out) == 2:
            first, second = out
            # Match dimensions against inputs when dual-stream widths/seq-lens differ
            if (
                encoder_hidden_states is not None
                and isinstance(first, torch.Tensor)
                and isinstance(second, torch.Tensor)
            ):
                if first.shape == encoder_hidden_states.shape and second.shape == hidden_states.shape:
                    return second, first
                if first.shape == hidden_states.shape and second.shape == encoder_hidden_states.shape:
                    return first, second
                return second, first
            if isinstance(first, torch.Tensor) and second is None:
                return first, encoder_hidden_states
        if len(out) >= 1 and isinstance(out[0], torch.Tensor):
            return out[0], encoder_hidden_states
    if isinstance(out, torch.Tensor):
        return out, encoder_hidden_states
    raise TypeError(f"Unsupported DiT block output type: {type(out)!r}")


class ShardedDiTModule(nn.Module):
    """Wraps a Diffusion Transformer sliced to `[block_start .. block_end]`."""

    def __init__(
        self,
        *,
        backbone: nn.Module,
        dual_count: int,
        single_count: int,
        block_start: int,
        block_end: int,
        total_blocks: int,
        is_first: bool,
        is_last: bool,
        single_list_attr: str = "single_transformer_blocks",
        dual_list_attr: str = "transformer_blocks",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.dual_count = dual_count
        self.single_count = single_count
        self.block_start = block_start
        self.block_end = block_end
        self.total_blocks = total_blocks
        self.is_first = is_first
        self.is_last = is_last
        self.dual_list_attr = dual_list_attr
        self.single_list_attr = single_list_attr

    @staticmethod
    def _inspect_block_lists(model: nn.Module) -> tuple[str, int, str, int]:
        """Return `(dual_attr, dual_len, single_attr, single_len)` for `model`."""
        dual_attr = (
            "transformer_blocks"
            if isinstance(getattr(model, "transformer_blocks", None), nn.ModuleList)
            else ("blocks" if isinstance(getattr(model, "blocks", None), nn.ModuleList) else "")
        )
        dual_len = len(getattr(model, dual_attr)) if dual_attr else 0
        single_attr = (
            "single_transformer_blocks"
            if isinstance(getattr(model, "single_transformer_blocks", None), nn.ModuleList)
            else ""
        )
        single_len = len(getattr(model, single_attr)) if single_attr else 0
        return dual_attr, dual_len, single_attr, single_len

    @classmethod
    def slice_in_place(
        cls,
        model: nn.Module,
        *,
        block_start: int,
        block_end: int,
        is_first: bool,
        is_last: bool,
    ) -> "ShardedDiTModule":
        """Drop all out-of-range DiT blocks and unused head/tail projections from `model`."""
        dual_attr, dual_len, single_attr, single_len = cls._inspect_block_lists(model)
        total_blocks = dual_len + single_len
        if total_blocks <= 0:
            raise ValueError(
                f"Model {type(model).__name__} does not expose shardable transformer block lists."
            )

        clamped_start = max(0, min(total_blocks - 1, int(block_start)))
        clamped_end = max(clamped_start, min(total_blocks - 1, int(block_end)))

        if dual_attr:
            dual_list: nn.ModuleList = getattr(model, dual_attr)
            for idx in range(dual_len):
                if idx < clamped_start or idx > clamped_end:
                    dual_list[idx] = _EmptyBlockStub()

        if single_attr:
            single_list: nn.ModuleList = getattr(model, single_attr)
            for s_idx in range(single_len):
                global_idx = dual_len + s_idx
                if global_idx < clamped_start or global_idx > clamped_end:
                    single_list[s_idx] = _EmptyBlockStub()

        if not is_first:
            for attr_name in (
                "x_embedder",
                "context_embedder",
                "time_text_embed",
                "time_embed",
                "pos_embed",
                "patch_embedding",
            ):
                _replace_attribute_with_stub(model, attr_name)

        if not is_last:
            for attr_name in ("norm_out", "proj_out"):
                _replace_attribute_with_stub(model, attr_name)

        gc.collect()
        return cls(
            backbone=model,
            dual_count=dual_len,
            single_count=single_len,
            block_start=clamped_start,
            block_end=clamped_end,
            total_blocks=total_blocks,
            is_first=is_first,
            is_last=is_last,
            dual_list_attr=dual_attr or "transformer_blocks",
            single_list_attr=single_attr or "single_transformer_blocks",
        )

    def retained_state_dict_prefixes(self) -> tuple[str, ...]:
        """Return parameter/buffer key prefixes needed on disk for this DiT shard."""
        prefixes: list[str] = []
        for idx in range(self.dual_count):
            if self.block_start <= idx <= self.block_end:
                prefixes.append(f"{self.dual_list_attr}.{idx}.")
        for s_idx in range(self.single_count):
            g_idx = self.dual_count + s_idx
            if self.block_start <= g_idx <= self.block_end:
                prefixes.append(f"{self.single_list_attr}.{s_idx}.")
        if self.is_first:
            prefixes.extend(
                [
                    "x_embedder.",
                    "context_embedder.",
                    "time_text_embed.",
                    "time_embed.",
                    "pos_embed.",
                    "patch_embedding.",
                ]
            )
        if self.is_last:
            prefixes.extend(["norm_out.", "proj_out."])
        return tuple(prefixes)

    def _run_head_embeddings(
        self,
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, Any],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None,
    ]:
        """Execute input projections on Shard 0 (supports custom backbones & `diffusers` DiTs)."""
        m = self.backbone
        hidden_states = tensors["hidden_states"]
        encoder_hidden_states = tensors.get("encoder_hidden_states")
        timestep = tensors.get("timestep")
        pooled_projections = tensors.get("pooled_projections")
        guidance = tensors.get("guidance")
        img_ids = tensors.get("img_ids")
        txt_ids = tensors.get("txt_ids")

        prepare_fn = getattr(m, "prepare_shard_inputs", None)
        if callable(prepare_fn):
            prepared = prepare_fn(tensors=tensors, metadata=metadata)
            return (
                prepared["hidden_states"],
                prepared.get("encoder_hidden_states"),
                prepared.get("temb"),
                prepared.get("rotary_emb"),
            )

        if hasattr(m, "x_embedder") and not isinstance(m.x_embedder, _EmptyBlockStub):
            hidden_states = m.x_embedder(hidden_states)
        elif hasattr(m, "patch_embedding") and not isinstance(m.patch_embedding, _EmptyBlockStub):
            hidden_states = m.patch_embedding(hidden_states)

        if (
            encoder_hidden_states is not None
            and hasattr(m, "context_embedder")
            and not isinstance(m.context_embedder, _EmptyBlockStub)
        ):
            encoder_hidden_states = m.context_embedder(encoder_hidden_states)

        temb: torch.Tensor | None = tensors.get("temb")
        if temb is None and hasattr(m, "time_text_embed") and not isinstance(
            m.time_text_embed, _EmptyBlockStub
        ):
            t_in = timestep if timestep is not None else torch.zeros((hidden_states.shape[0],), device=hidden_states.device, dtype=hidden_states.dtype)
            t_sig = inspect.signature(m.time_text_embed.forward).parameters
            t_kw: dict[str, Any] = {}
            if "guidance" in t_sig and guidance is not None:
                t_kw["guidance"] = guidance
            if "pooled_projection" in t_sig and pooled_projections is not None:
                t_kw["pooled_projection"] = pooled_projections
            elif "pooled_projections" in t_sig and pooled_projections is not None:
                t_kw["pooled_projections"] = pooled_projections
            temb = m.time_text_embed(t_in, **t_kw)
        elif temb is None and hasattr(m, "time_embed") and not isinstance(
            m.time_embed, _EmptyBlockStub
        ):
            t_in = timestep if timestep is not None else torch.zeros((hidden_states.shape[0],), device=hidden_states.device, dtype=hidden_states.dtype)
            temb = m.time_embed(t_in)

        rotary_emb: Any = None
        if (
            hasattr(m, "pos_embed")
            and not isinstance(m.pos_embed, _EmptyBlockStub)
            and img_ids is not None
            and txt_ids is not None
        ):
            ids = torch.cat((txt_ids, img_ids), dim=0) if txt_ids.ndim == 2 else torch.cat((txt_ids, img_ids), dim=1)
            rotary_emb = m.pos_embed(ids)

        return hidden_states, encoder_hidden_states, temb, rotary_emb

    def _run_tail_projection(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor | None,
    ) -> torch.Tensor:
        """Execute final norm & linear output projection on the Tail DiT shard."""
        m = self.backbone
        finish_fn = getattr(m, "finish_shard_output", None)
        if callable(finish_fn):
            return finish_fn(hidden_states=hidden_states, temb=temb)

        out = hidden_states
        if hasattr(m, "norm_out") and not isinstance(m.norm_out, _EmptyBlockStub):
            norm_sig = inspect.signature(m.norm_out.forward).parameters
            if ("temb" in norm_sig or len(norm_sig) >= 2) and temb is not None:
                out = m.norm_out(out, temb)
            else:
                out = m.norm_out(out)
        if hasattr(m, "proj_out") and not isinstance(m.proj_out, _EmptyBlockStub):
            out = m.proj_out(out)
        return out

    def forward_shard(
        self,
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run this shard's DiT blocks and return intermediate bundle or final `noise_pred`."""
        meta = metadata or {}
        if self.is_first:
            (
                hidden_states,
                encoder_hidden_states,
                temb,
                rotary_emb,
            ) = self._run_head_embeddings(tensors, meta)
        else:
            hidden_states = tensors["hidden_states"]
            encoder_hidden_states = tensors.get("encoder_hidden_states")
            temb = tensors.get("temb")
            rot_cos = tensors.get("rotary_cos")
            rot_sin = tensors.get("rotary_sin")
            if rot_cos is not None and rot_sin is not None:
                rotary_emb = (rot_cos, rot_sin)
            else:
                rotary_emb = tensors.get("rotary_emb")

        enc_mask = tensors.get("encoder_hidden_states_mask")
        dual_list: nn.ModuleList | None = (
            getattr(self.backbone, self.dual_list_attr, None)
            if self.dual_count > 0
            else None
        )
        single_list: nn.ModuleList | None = (
            getattr(self.backbone, self.single_list_attr, None)
            if self.single_count > 0
            else None
        )

        if dual_list is not None:
            for idx in range(self.dual_count):
                if self.block_start <= idx <= self.block_end:
                    hidden_states, encoder_hidden_states = _safe_invoke_block(
                        dual_list[idx],
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb=temb,
                        rotary_emb=rotary_emb,
                        encoder_hidden_states_mask=enc_mask,
                    )

        if single_list is not None:
            for s_idx in range(self.single_count):
                g_idx = self.dual_count + s_idx
                if self.block_start <= g_idx <= self.block_end:
                    hidden_states, encoder_hidden_states = _safe_invoke_block(
                        single_list[s_idx],
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb=temb,
                        rotary_emb=rotary_emb,
                        encoder_hidden_states_mask=enc_mask,
                    )

        if self.is_last:
            noise_pred = self._run_tail_projection(hidden_states, temb)
            return {"noise_pred": noise_pred}

        out_bundle: dict[str, torch.Tensor] = {"hidden_states": hidden_states}
        if encoder_hidden_states is not None:
            out_bundle["encoder_hidden_states"] = encoder_hidden_states
        if temb is not None:
            out_bundle["temb"] = temb
        if enc_mask is not None:
            out_bundle["encoder_hidden_states_mask"] = enc_mask
        if isinstance(rotary_emb, tuple) and len(rotary_emb) == 2:
            out_bundle["rotary_cos"] = rotary_emb[0]
            out_bundle["rotary_sin"] = rotary_emb[1]
        elif isinstance(rotary_emb, torch.Tensor):
            out_bundle["rotary_emb"] = rotary_emb
        return out_bundle


def load_sharded_dit_from_state_dict(
    *,
    model_cls: type[nn.Module],
    config_dict: Mapping[str, Any],
    state_dict_loader: Callable[[Iterable[str]], Mapping[str, torch.Tensor]],
    block_start: int,
    block_end: int,
    is_first: bool,
    is_last: bool,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ShardedDiTModule:
    """Instantiate `model_cls` on `meta`, slice blocks, and load ONLY matching keys from disk."""
    with torch.device("meta"):
        model = model_cls(**dict(config_dict))

    shard = ShardedDiTModule.slice_in_place(
        model,
        block_start=block_start,
        block_end=block_end,
        is_first=is_first,
        is_last=is_last,
    )
    retained_prefixes = shard.retained_state_dict_prefixes()
    all_param_keys = {k for k, _ in model.named_parameters()} | {
        k for k, _ in model.named_buffers()
    }
    wanted_keys = [
        k for k in all_param_keys if any(k.startswith(pref) for pref in retained_prefixes)
    ]
    loaded_tensors = state_dict_loader(wanted_keys)
    # Materialize meta tensors on target device with selected weights
    model.load_state_dict(dict(loaded_tensors), strict=False, assign=True)
    # Convert any un-initialized meta buffers (non-persistent or missing optional params) to empty real tensors
    for mod in model.modules():
        if isinstance(mod, _EmptyBlockStub):
            continue
        for p_name, param in list(mod.named_parameters(recurse=False)):
            if param.is_meta:
                mod._parameters[p_name] = nn.Parameter(
                    torch.zeros(param.shape, dtype=dtype, device=device),
                    requires_grad=False,
                )
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None and buf.is_meta:
                mod._buffers[b_name] = torch.zeros(buf.shape, dtype=dtype, device=device)

    model.to(device=device, dtype=dtype)
    model.eval()
    return shard


class ShardedTextEncoderModule(nn.Module):
    """Wraps a Transformer Text Encoder (`encoder.block` / `model.layers`) sliced by layer."""

    def __init__(
        self,
        *,
        encoder: nn.Module,
        layers_container_path: tuple[str, str],
        layer_start: int,
        layer_end: int,
        total_layers: int,
        is_first: bool,
        is_last: bool,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.parent_attr, self.list_attr = layers_container_path
        self.layer_start = layer_start
        self.layer_end = layer_end
        self.total_layers = total_layers
        self.is_first = is_first
        self.is_last = is_last

    @classmethod
    def slice_in_place(
        cls,
        encoder: nn.Module,
        *,
        layer_start: int,
        layer_end: int,
        is_first: bool,
        is_last: bool,
    ) -> "ShardedTextEncoderModule":
        """Slice T5 (`encoder.block`) or Decoder/Encoder (`model.layers` / `blocks`) in-place."""
        parent: nn.Module | None = None
        parent_attr = ""
        list_attr = ""
        for p_attr, l_attr in (
            ("encoder", "block"),
            ("model", "layers"),
            ("", "layers"),
            ("", "blocks"),
        ):
            target_parent = getattr(encoder, p_attr, None) if p_attr else encoder
            if target_parent is not None and isinstance(
                getattr(target_parent, l_attr, None), nn.ModuleList
            ):
                parent = target_parent
                parent_attr = p_attr
                list_attr = l_attr
                break

        if parent is None:
            raise ValueError(
                f"Text encoder {type(encoder).__name__} has no supported shardable block list."
            )

        layer_list: nn.ModuleList = getattr(parent, list_attr)
        total_layers = len(layer_list)
        clamped_start = max(0, min(total_layers - 1, int(layer_start)))
        clamped_end = max(clamped_start, min(total_layers - 1, int(layer_end)))
        for idx in range(total_layers):
            if idx < clamped_start or idx > clamped_end:
                layer_list[idx] = _EmptyBlockStub()

        if not is_first:
            for root_obj in (encoder, parent):
                for emb_attr in ("shared", "embed_tokens"):
                    _replace_attribute_with_stub(root_obj, emb_attr)
        if not is_last:
            _replace_attribute_with_stub(parent, "final_layer_norm")
            _replace_attribute_with_stub(parent, "norm")

        gc.collect()
        return cls(
            encoder=encoder,
            layers_container_path=(parent_attr, list_attr),
            layer_start=clamped_start,
            layer_end=clamped_end,
            total_layers=total_layers,
            is_first=is_first,
            is_last=is_last,
        )

    def _get_layer_list(self) -> nn.ModuleList:
        parent = getattr(self.encoder, self.parent_attr) if self.parent_attr else self.encoder
        return getattr(parent, self.list_attr)

    def forward_shard(
        self,
        tensors: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Run assigned encoder layers on `input_ids` (Head) or `hidden_states` (Worker)."""
        parent = getattr(self.encoder, self.parent_attr) if self.parent_attr else self.encoder
        if self.is_first:
            input_ids = tensors["input_ids"]
            embed = getattr(parent, "embed_tokens", None) or getattr(self.encoder, "shared", None)
            if embed is None or isinstance(embed, _EmptyBlockStub):
                raise RuntimeError("First text encoder shard missing embedding table.")
            hidden_states = embed(input_ids)
        else:
            hidden_states = tensors["hidden_states"]

        attn_mask = tensors.get("attention_mask")
        layer_list = self._get_layer_list()
        for idx in range(self.layer_start, self.layer_end + 1):
            blk = layer_list[idx]
            sig = inspect.signature(blk.forward).parameters
            kw: dict[str, Any] = {}
            if "attention_mask" in sig and attn_mask is not None:
                kw["attention_mask"] = attn_mask
            out = blk(hidden_states, **kw) if ("hidden_states" not in sig) else blk(hidden_states=hidden_states, **kw)
            hidden_states = out[0] if isinstance(out, tuple) else out

        if self.is_last:
            final_norm = getattr(parent, "final_layer_norm", None) or getattr(parent, "norm", None)
            if final_norm is not None and not isinstance(final_norm, _EmptyBlockStub):
                hidden_states = final_norm(hidden_states)
            return {"prompt_embeds": hidden_states}

        out_dict: dict[str, torch.Tensor] = {"hidden_states": hidden_states}
        if attn_mask is not None:
            out_dict["attention_mask"] = attn_mask
        return out_dict


def load_safetensors_keys_lazily(
    safetensors_paths: Iterable[Path],
    wanted_keys: Iterable[str],
) -> dict[str, torch.Tensor]:
    """Load strictly `wanted_keys` from safetensors shard files without reading entire model."""
    from safetensors import safe_open  # type: ignore[import-not-found]

    remaining = set(wanted_keys)
    loaded: dict[str, torch.Tensor] = {}
    for sf_path in safetensors_paths:
        if not remaining:
            break
        if not sf_path.is_file():
            continue
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            available = set(f.keys())
            for key in list(remaining & available):
                loaded[key] = f.get_tensor(key)
                remaining.remove(key)
    return loaded
