"""Model-Agnostic Universal Chat Output Normalizer & Stop-Boundary Detector.

Canonicalizes heterogeneous open-weights LLM output streams (NVIDIA NeMo / Nemotron /
Minitron `<extra_id_*>`, DeepSeek / Qwen ChatML `<|im_*|>`, Meta Llama `<|eot_id|>`,
Google Gemma `<start_of_turn>` / `<thought>`, Cohere `<|START_THINKING|>`, OpenAI
Harmony `<|channel|>analysis<|message|>`, Mistral `</s>`, Phi `<|end|>`) into one
clean, model-independent format:
- Optional `<think>...</think>` reasoning block(s).
- Clean Markdown final answer free of leaked special/control tokens or multi-turn
  role-play hallucinations (`<extra_id_1>User...`).
- Preserves literal token strings inside Markdown fenced code blocks and inline code spans.
"""

from __future__ import annotations

import re
from typing import Any

# Safe unambiguous turn-end stop sequences passed to native `llama_cpp` chat completion.
UNIVERSAL_NATIVE_STOP_SEQUENCES: tuple[str, ...] = (
    "<extra_id_0>",
    "\n<extra_id_1>",
    "<extra_id_1>User",
    "<extra_id_1>System",
    "\n<extra_id_2>",
    "<|im_end|>",
    "<|im_start|>user",
    "<|im_start|>system",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|start_header_id|>user",
    "<|start_header_id|>system",
    "<end_of_turn>",
    "<start_of_turn>user",
    "<|END_OF_TURN_TOKEN|>",
    "<|USER_TOKEN|>",
    "<|return|>",
    "<｜User｜>",
    "<｜end▁of▁sentence｜>",
)

# Leading role-echo or SteerLM attribute headers emitted at token 0 by some models.
_LEADING_ROLE_PREFIX_RE: re.Pattern[str] = re.compile(
    r"^\s*(?:"
    r"<extra_id_1>\s*Assistant\s*:?\s*"
    r"|<extra_id_2>[^\n]*\n"
    r"|<\|im_start\|>\s*assistant\b[^\n]*\n?"
    r"|<\|start_header_id\|>\s*assistant\s*<\|end_header_id\|>\s*"
    r"|<start_of_turn>\s*model\s*"
    r"|<\|assistant\|>\s*"
    r"|<\|CHATBOT_TOKEN\|>\s*"
    r"|<\|start\|>\s*assistant\s*(?:<\|channel\|>(?:final|response)<\|message\|>\s*)?"
    r"|<｜Assistant｜>\s*"
    r")+",
    re.IGNORECASE,
)

# Potential incomplete leading prefix while waiting for first ~96 characters.
_POSSIBLE_LEADING_PREFIX_STARTS: tuple[str, ...] = (
    "<extra_id_1>",
    "<extra_id_2>",
    "<|im_start|>",
    "<|start_header_id|>",
    "<start_of_turn>",
    "<|assistant|>",
    "<|CHATBOT_TOKEN|>",
    "<|start|>",
    "<｜Assistant｜>",
)

# Reasoning open/close variants mapped to canonical `<think>` / `</think>`.
_REASONING_TAG_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"<(?:thought|thinking|reasoning)\s*>", re.IGNORECASE), "<think>"),
    (re.compile(r"</(?:thought|thinking|reasoning)\s*>", re.IGNORECASE), "</think>"),
    (re.compile(r"<\|START_THINKING\|>", re.IGNORECASE), "<think>"),
    (re.compile(r"<\|END_THINKING\|>", re.IGNORECASE), "</think>"),
    (re.compile(r"\[THINK\]", re.IGNORECASE), "<think>"),
    (re.compile(r"\[/THINK\]", re.IGNORECASE), "</think>"),
    (
        re.compile(
            r"(?:<\|start\|>\s*assistant\s*)?<\|channel\|>\s*(?:analysis|thought|commentary)\s*<\|message\|>",
            re.IGNORECASE,
        ),
        "<think>",
    ),
    (
        re.compile(
            r"<\|end\|>\s*(?:<\|start\|>\s*assistant\s*)?<\|channel\|>\s*(?:final|response)\s*<\|message\|>",
            re.IGNORECASE,
        ),
        "</think>\n\n",
    ),
    (
        re.compile(
            r"(?:<\|start\|>\s*assistant\s*)?<\|channel\|>\s*(?:final|response)\s*<\|message\|>",
            re.IGNORECASE,
        ),
        "",
    ),
)

# Turn-boundary markers that terminate the assistant's turn once past leading headers.
_TURN_STOP_RE: re.Pattern[str] = re.compile(
    r"(?:[ \t]*\r?\n)?(?:"
    r"<extra_id_0>"
    r"|<extra_id_1>"
    r"|\n\s*<extra_id_2>"
    r"|<\|im_end\|>"
    r"|<\|im_start\|>\s*(?:user|system|tool)\b"
    r"|<\|endoftext\|>"
    r"|<\|eot_id\|>"
    r"|<\|eom_id\|>"
    r"|<\|end_of_text\|>"
    r"|<\|start_header_id\|>\s*(?:user|system|ipython)\b"
    r"|<end_of_turn>"
    r"|<start_of_turn>\s*user\b"
    r"|<eos>"
    r"|<\|END_OF_TURN_TOKEN\|>"
    r"|<\|USER_TOKEN\|>"
    r"|<\|return\|>"
    r"|<｜User｜>"
    r"|<｜end▁of▁sentence｜>"
    r")",
    re.IGNORECASE,
)

# Inline special/control tokens stripped outside Markdown code spans/fences.
_INLINE_CONTROL_TOKENS_RE: re.Pattern[str] = re.compile(
    r"(?:"
    r"<extra_id_\d+>"
    r"|<SPECIAL_\d+>"
    r"|</?s>"
    r"|<pad>"
    r"|<unk>"
    r"|<\|pad\|>"
    r"|<\|end\|>"
    r"|<\|assistant\|>"
    r"|<\|user\|>"
    r")",
    re.IGNORECASE,
)

# Split prose vs Markdown fenced code blocks / inline backticks so code examples stay intact.
_CODE_SEGMENT_RE: re.Pattern[str] = re.compile(
    r"(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]+`)"
)

_ORPHAN_CLOSE_THINK_RE: re.Pattern[str] = re.compile(r"</think\s*>", re.IGNORECASE)
_OPEN_THINK_CHECK_RE: re.Pattern[str] = re.compile(r"<think\s*>", re.IGNORECASE)

_MAX_HOLDBACK_CHARS: int = 96


def _normalize_prose_segment(segment: str) -> tuple[str, bool]:
    """Normalize reasoning tags, detect turn-end stop markers, and strip control tokens in prose."""
    if not segment:
        return "", False

    text = segment
    for pattern, replacement in _REASONING_TAG_REPLACEMENTS:
        text = pattern.sub(replacement, text)

    stopped = False
    stop_match = _TURN_STOP_RE.search(text)
    if stop_match is not None:
        text = text[: stop_match.start()]
        stopped = True

    text = _INLINE_CONTROL_TOKENS_RE.sub("", text)
    return text, stopped


def _normalize_body_segments(
    body_text: str,
    *,
    wrap_orphan_close_think: bool,
) -> tuple[str, bool]:
    """Normalize `body_text` (already stripped of leading role header) preserving code blocks."""
    if not body_text:
        return "", False

    parts = _CODE_SEGMENT_RE.split(body_text)
    out_parts: list[str] = []
    hit_stop = False

    for idx, part in enumerate(parts):
        if not part:
            continue
        if idx % 2 == 1:
            out_parts.append(part)
            continue
        cleaned_prose, stopped = _normalize_prose_segment(part)
        out_parts.append(cleaned_prose)
        if stopped:
            hit_stop = True
            break

    joined = "".join(out_parts)

    if wrap_orphan_close_think:
        close_match = _ORPHAN_CLOSE_THINK_RE.search(joined)
        if close_match is not None:
            before_close = joined[: close_match.start()]
            if not _OPEN_THINK_CHECK_RE.search(before_close):
                joined = f"<think>{before_close}</think>{joined[close_match.end():]}"

    return joined, hit_stop


def normalize_assistant_text(
    raw_text: str,
    *,
    wrap_orphan_close_think: bool = True,
) -> tuple[str, bool]:
    """Normalize a full or partial assistant text while preserving Markdown code blocks/spans.

    Returns `(normalized_text, hit_turn_stop)`.
    """
    if not raw_text:
        return "", False

    stripped = _LEADING_ROLE_PREFIX_RE.sub("", raw_text, count=1)
    return _normalize_body_segments(
        stripped,
        wrap_orphan_close_think=wrap_orphan_close_think,
    )


def strip_thinking_and_control_for_history(content: str) -> str:
    """Return clean assistant answer text (without `<think>` blocks or control tags) for chat history."""
    normalized, _ = normalize_assistant_text(content, wrap_orphan_close_think=True)
    without_think = re.sub(
        r"<think\s*>[\s\S]*?</think\s*>\s*",
        "",
        normalized,
        flags=re.IGNORECASE,
    )
    return without_think.strip()


def sanitize_chat_messages_for_model(
    messages: list[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    """Strip reasoning blocks and leaked control tags from prior `assistant` messages."""
    if not messages:
        return messages
    sanitized: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        content = msg.get("content")
        if role == "assistant" and isinstance(content, str):
            sanitized.append({**msg, "content": strip_thinking_and_control_for_history(content)})
        else:
            sanitized.append(msg)
    return sanitized


def _compute_safe_emit_cutoff(text: str) -> int:
    """Return char index up to which `text` has no trailing partial tag or Harmony sequence."""
    n = len(text)
    if n == 0:
        return 0

    window_start = max(0, n - _MAX_HOLDBACK_CHARS)
    tail = text[window_start:]

    # Hold back `<|end|>` or `<|start|>` when a Harmony `<|channel|>` transition may follow
    for harmony_prefix in ("<|end|>", "<|start|>"):
        h_idx = tail.rfind(harmony_prefix)
        if h_idx != -1 and (len(tail) - h_idx) < 56:
            return window_start + h_idx

    # Hold back unclosed `<...` at the very end of the stream (up to 64 chars without newline)
    last_lt = tail.rfind("<")
    if last_lt != -1:
        after_lt = tail[last_lt:]
        if ">" not in after_lt and "\n" not in after_lt and len(after_lt) <= 64:
            cut_idx = window_start + last_lt
            while cut_idx > 0 and text[cut_idx - 1] in (" ", "\t"):
                cut_idx -= 1
            if cut_idx > 0 and text[cut_idx - 1] == "\n":
                cut_idx -= 1
                if cut_idx > 0 and text[cut_idx - 1] == "\r":
                    cut_idx -= 1
            return cut_idx

    last_br = tail.rfind("[")
    if last_br != -1:
        after_br = tail[last_br:].upper()
        if any(tok.startswith(after_br) for tok in ("[THINK]", "[/THINK]")):
            return window_start + last_br

    return n


class ChatStreamNormalizer:
    """Stateful monotonic streaming filter stripping control tags and halting on turn boundaries."""

    def __init__(self) -> None:
        self._raw_acc: str = ""
        self._emitted_norm_len: int = 0
        self._leading_resolved: bool = False
        self._leading_cut_idx: int = 0
        self.stopped: bool = False

    def _might_still_be_leading_header(self, raw: str) -> bool:
        if len(raw) >= _MAX_HOLDBACK_CHARS:
            return False
        rem = _LEADING_ROLE_PREFIX_RE.sub("", raw, count=1)
        stripped = rem.lstrip()
        if not stripped:
            return True
        lowered = stripped.lower()
        if lowered.startswith(("<extra_id_2>", "<|im_start|>", "<|start|>")):
            return "\n" not in stripped and "<|message|>" not in lowered
        if lowered.startswith("<extra_id_1>"):
            after = stripped[len("<extra_id_1>") :].lstrip().lower()
            if not after:
                return True
            if "assistant".startswith(after) or after.startswith("assistant"):
                return len(after) < len("assistant\n") and "\n" not in after
            return False
        for prefix in _POSSIBLE_LEADING_PREFIX_STARTS:
            p_low = prefix.lower()
            if p_low.startswith(lowered) or lowered.startswith(p_low):
                return len(stripped) < len(prefix) + 16 and "\n" not in stripped
        return False

    def _resolve_leading_cut(self) -> None:
        if self._leading_resolved:
            return
        m = _LEADING_ROLE_PREFIX_RE.match(self._raw_acc)
        self._leading_cut_idx = m.end() if m is not None else 0
        self._leading_resolved = True

    def feed(self, token_text: str) -> str:
        """Ingest `token_text` and return the newly safe normalized delta (may be `""`)."""
        if self.stopped or not token_text:
            return ""

        self._raw_acc += token_text

        if not self._leading_resolved:
            if self._might_still_be_leading_header(self._raw_acc):
                return ""
            self._resolve_leading_cut()

        body = self._raw_acc[self._leading_cut_idx :]
        safe_cutoff = _compute_safe_emit_cutoff(body)
        if safe_cutoff <= 0:
            return ""

        candidate_body = body[:safe_cutoff]
        normalized, hit_stop = _normalize_body_segments(
            candidate_body,
            wrap_orphan_close_think=False,
        )
        if hit_stop:
            self.stopped = True

        if len(normalized) <= self._emitted_norm_len:
            return ""
        delta = normalized[self._emitted_norm_len :]
        self._emitted_norm_len = len(normalized)
        return delta

    def flush(self) -> str:
        """Flush any held-back trailing text at end-of-stream."""
        if self.stopped or not self._raw_acc:
            return ""
        self._resolve_leading_cut()
        body = self._raw_acc[self._leading_cut_idx :]
        normalized, hit_stop = _normalize_body_segments(
            body,
            wrap_orphan_close_think=False,
        )
        if hit_stop:
            self.stopped = True
        if len(normalized) <= self._emitted_norm_len:
            return ""
        delta = normalized[self._emitted_norm_len :]
        self._emitted_norm_len = len(normalized)
        return delta
