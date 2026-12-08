"""Lossless Speculative Decoding helpers for distributed P2P ShardAi inference.

Reduces round-trip network latency over high-RTT Internet links by proposing
short candidate continuations locally on the Entry/Head node (via zero-RAM
prompt/suffix n-gram matching or an optional lightweight local draft GGUF model)
and verifying `K` tokens in ONE parallel forward pass + KV-cache truncation on
mismatch. Under greedy (`temperature <= 0`) decoding, verification guarantees
100% token-for-token mathematical equivalence with unassisted autoregressive decoding.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import time
from typing import Any


def resolve_speculative_mode() -> str:
    """Return `auto`, `on`, or `off` from `SHARDAI_SPECULATIVE_DECODING`."""
    raw = os.getenv("SHARDAI_SPECULATIVE_DECODING", "auto").strip().lower()
    if raw in ("on", "true", "1", "yes", "force"):
        return "on"
    if raw in ("off", "false", "0", "no", "disabled"):
        return "off"
    return "auto"


class NgramDraftProposer:
    """Zero-RAM suffix n-gram proposer mining prompt and generated token history.

    Scans backward from the longest match length (`max_n` down to `min_n`) inside
    `history_ids` to propose up to `k` probable continuation tokens in O(len * k)
    microseconds—ideal for code completion, JSON, translation, and repetition.
    """

    def __init__(self, *, max_n: int = 4, min_n: int = 1) -> None:
        self.max_n: int = max(1, int(max_n))
        self.min_n: int = max(1, min(int(min_n), self.max_n))

    def propose(self, history_ids: Sequence[int], *, k: int = 4) -> list[int]:
        """Return up to `k` candidate next token IDs following the current suffix."""
        n_hist = len(history_ids)
        if k <= 0 or n_hist < self.min_n + 1:
            return []

        hist = list(history_ids)
        top_n = min(self.max_n, n_hist - 1)
        for gram_len in range(top_n, self.min_n - 1, -1):
            needle = hist[-gram_len:]
            # Scan newest-to-oldest match before the trailing needle itself.
            for idx in range(n_hist - gram_len - 1, -1, -1):
                if hist[idx : idx + gram_len] == needle:
                    start = idx + gram_len
                    end = min(n_hist, start + k)
                    if end > start:
                        return hist[start:end]
        return []


class LlamaCppDraftProposer:
    """Optional lightweight local GGUF draft proposer (`SHARDAI_DRAFT_MODEL_PATH`)."""

    def __init__(self, model_path: Path, *, n_ctx: int = 2048, n_threads: int = 4) -> None:
        from llama_cpp import Llama  # type: ignore[import-not-found]

        self._lock = threading.Lock()
        self._llm = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=0,
            logits_all=False,
            verbose=False,
        )

    def propose(self, history_ids: Sequence[int], *, k: int = 4) -> list[int]:
        """Autoregressively sample up to `k` greedy draft tokens from the tiny local model."""
        if k <= 0 or not history_ids:
            return []
        with self._lock:
            self._llm.reset()
            draft: list[int] = []
            ctx = list(history_ids[-512:])
            for _ in range(k):
                self._llm.eval(ctx if not draft else [draft[-1]])
                next_id = int(self._llm.sample(temp=0.0))
                draft.append(next_id)
            return draft

    def close(self) -> None:
        with self._lock:
            close_fn = getattr(self._llm, "close", None)
            if callable(close_fn):
                close_fn()


def verify_draft_tokens_greedy(
    draft_tokens: Sequence[int],
    target_outputs: Sequence[tuple[int, str, bool]],
    *,
    eos_token_ids: set[int] | None = None,
) -> tuple[list[tuple[int, str, bool]], int]:
    """Verify `draft_tokens` against target argmax predictions `[p_0 .. p_K]`.

    Target runs `forward(draft_0 .. draft_{K-1})` (or `[last_tok, draft_0 .. draft_{K-1}]`):
    - Position `0` in `target_outputs` was predicted from `last_tok` -> compared vs `draft_tokens[0]`.
    - Wait: if caller passed `[last_tok] + draft_tokens` (length `K + 1`), `target_outputs` has
      length `K + 1`: `target_outputs[i]` matches `draft_tokens[i]` for `0 <= i < K`, and if all
      `K` drafts match, `target_outputs[K]` is the free bonus token (`K + 1` tokens in 1 step!).
    - On first mismatch at index `i`: emit `[target_outputs[0] .. target_outputs[i]]` (since `i` of
      them matched and `target_outputs[i]` is the exact corrected token), stop emitting if EOS,
      and return `rollback_tokens = len(draft_tokens) - i` representing how many trailing KV
      entries from `[draft_0 .. draft_{K-1}]` (plus unused bonus tail) must be rolled back!
    """
    k = len(draft_tokens)
    if len(target_outputs) < k + 1:
        raise ValueError(
            f"Expected at least {k + 1} target predictions for {k} draft tokens, got {len(target_outputs)}"
        )

    eos_set = eos_token_ids or set()
    emitted: list[tuple[int, str, bool]] = []
    for i in range(k):
        tok_id, tok_text, is_eos = target_outputs[i]
        emitted.append((int(tok_id), tok_text, bool(is_eos or tok_id in eos_set)))
        if int(tok_id) in eos_set or is_eos:
            # Stopped at EOS at position `i`: only tokens `[last_tok, draft_0 .. draft_{i-1}]`
            # remain relevant; trailing KV positions `(k - i)` can be discarded cleanly.
            return emitted, k - i
        if int(tok_id) != int(draft_tokens[i]):
            # Mismatch at draft[i]: `target_outputs[i]` is the corrected token (whose own KV
            # entry is NOT in cache yet — `draft[i .. k-1]` were evaluated instead!).
            # So we roll back ALL `k - i` speculatively evaluated draft tokens `[draft[i]..draft[k-1]]`.
            return emitted, k - i

    # All K draft tokens matched! Append the bonus token `target_outputs[K]` (which also wasn't
    # fed through KV cache yet, so next step starts by feeding bonus token — ZERO rollback!).
    bonus_id, bonus_text, bonus_eos = target_outputs[k]
    emitted.append((int(bonus_id), bonus_text, bool(bonus_eos or bonus_id in eos_set)))
    return emitted, 0


@dataclass
class SpeculativeSessionTracker:
    """Tracks per-request draft acceptance rate and adaptive lookahead width `k`."""

    max_k: int = 4
    current_k: int = 4
    min_acceptance_for_boost: float = 0.45
    total_proposed: int = 0
    total_accepted: int = 0
    consecutive_empty_accepts: int = 0
    cooldown_steps_remaining: int = 0
    last_updated_at: float = field(default_factory=time.monotonic)

    def should_speculate(self) -> bool:
        """Return True if speculative drafting is not currently in cooldown."""
        if self.cooldown_steps_remaining > 0:
            self.cooldown_steps_remaining -= 1
            return False
        return self.current_k >= 2

    def record_step(self, proposed_count: int, accepted_drafts: int) -> None:
        """Update cumulative telemetry and adaptively tune lookahead width `k`."""
        self.total_proposed += max(0, proposed_count)
        self.total_accepted += max(0, accepted_drafts)
        self.last_updated_at = time.monotonic()
        if proposed_count <= 0:
            return
        if accepted_drafts == 0:
            self.consecutive_empty_accepts += 1
            self.current_k = max(2, self.current_k - 1)
            if self.consecutive_empty_accepts >= 3:
                self.cooldown_steps_remaining = 4
                self.consecutive_empty_accepts = 0
        else:
            self.consecutive_empty_accepts = 0
            ratio = accepted_drafts / float(proposed_count)
            if ratio >= self.min_acceptance_for_boost and accepted_drafts == proposed_count:
                self.current_k = min(self.max_k, self.current_k + 1)

    @property
    def acceptance_rate(self) -> float:
        if self.total_proposed <= 0:
            return 0.0
        return round(self.total_accepted / float(self.total_proposed), 4)
