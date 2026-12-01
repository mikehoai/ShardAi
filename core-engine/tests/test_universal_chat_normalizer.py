"""Tests for universal model-agnostic chat output normalization & turn-boundary stopping."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
import os
import threading
from typing import Any

os.environ.setdefault("SHARDAI_OFFLINE_MODE", "true")

from fastapi.testclient import TestClient
import pytest

from main import app, runtime
from models.chat_normalizer import (
    ChatStreamNormalizer,
    normalize_assistant_text,
    sanitize_chat_messages_for_model,
)
from models.shard_runner import resolve_native_llama_n_ctx
from p2p.serializer import MAX_PROXIED_TOKENS
from shard_engine.schemas import (
    DEFAULT_CHAT_MAX_TOKENS,
    MAX_CHAT_MAX_TOKENS,
    NodeState,
    OpenAIChatCompletionRequest,
)
from tests._mock_runner import make_mock_runner

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_global_runtime() -> Any:
    """Reset global runtime before and after each test."""
    runtime.session_token = None
    runtime.is_swarm_ready = False
    runtime.coverage_percent = 0.0
    runtime.peers = []
    runtime.pending_token_queues.clear()
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.memory_manager.release_all()
    runtime.state = NodeState.STOPPED
    runtime.node_id = None
    yield
    runtime.session_token = None
    runtime.is_swarm_ready = False
    runtime.coverage_percent = 0.0
    runtime.peers = []
    runtime.pending_token_queues.clear()
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.memory_manager.release_all()
    runtime.state = NodeState.STOPPED
    runtime.node_id = None


def _configure_running_node() -> dict[str, str]:
    token = "sk-shard-universal-norm-test"
    runtime.state = NodeState.RUNNING
    runtime.node_id = "node-universal-norm"
    runtime.model_id = "nvidia/Mistral-NeMo-Minitron-8B-Instruct"
    runtime.room_id = "norm-room"
    runtime.session_token = token
    runtime.shard_layer_start = 0
    runtime.shard_layer_end = 39
    runtime.total_layers = 40
    runtime.n_layers = 40
    runtime.is_swarm_ready = True
    runtime.coverage_percent = 100.0
    runtime.peers = []
    runtime.model_runner = make_mock_runner(
        model_id="nvidia/Mistral-NeMo-Minitron-8B-Instruct",
        shard_layer_start=0,
        shard_layer_end=39,
        total_layers=40,
    )
    return {"Authorization": f"Bearer {token}"}


def test_nvidia_extra_id_and_steerlm_headers_normalized_and_truncated() -> None:
    """NVIDIA NeMo/Nemotron/Minitron `<extra_id_*>` & `<SPECIAL_*>` tags are stripped and turn-stopped."""
    raw = (
        "<extra_id_1>Assistant\n"
        "<extra_id_2>quality:4,helpfulness:4,humor:0\n"
        "Here is the clean **NVIDIA** answer.<SPECIAL_12><extra_id_3>\n"
        "<extra_id_1>User\n"
        "Hallucinated follow-up question?\n"
        "<extra_id_1>Assistant\n"
        "Hallucinated second answer."
    )
    cleaned, stopped = normalize_assistant_text(raw)
    assert stopped is True
    assert cleaned.strip() == "Here is the clean **NVIDIA** answer."
    assert "<extra_id_" not in cleaned
    assert "<SPECIAL_" not in cleaned
    assert "Hallucinated" not in cleaned


def test_heterogeneous_reasoning_formats_canonicalized_to_think() -> None:
    """Gemma, Cohere, Mistral `[THINK]`, OpenAI Harmony, and orphan `</think>` map to `<think>`."""
    # Gemma `<thought>...</thought><end_of_turn>`
    gemma_norm, gemma_stop = normalize_assistant_text(
        "<start_of_turn>model\n<thought>Gemma step 1</thought>\nGemma final.<end_of_turn>\n<start_of_turn>user\nHi"
    )
    assert gemma_stop is True
    assert gemma_norm.strip() == "<think>Gemma step 1</think>\nGemma final."

    # Cohere `<|START_THINKING|>...<|END_THINKING|>...<|END_OF_TURN_TOKEN|>`
    cohere_norm, cohere_stop = normalize_assistant_text(
        "<|CHATBOT_TOKEN|><|START_THINKING|>Plan A<|END_THINKING|>Cohere reply.<|END_OF_TURN_TOKEN|>"
    )
    assert cohere_stop is True
    assert cohere_norm.strip() == "<think>Plan A</think>Cohere reply."

    # OpenAI Harmony `<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>`
    harmony_norm, harmony_stop = normalize_assistant_text(
        "<|start|>assistant<|channel|>analysis<|message|>Verify math<|end|>"
        "<|start|>assistant<|channel|>final<|message|>42<|return|>"
    )
    assert harmony_stop is True
    assert harmony_norm.strip() == "<think>Verify math</think>\n\n42"

    # Orphan closing `</think>` (when `<think>` was injected in prompt template)
    orphan_norm, orphan_stop = normalize_assistant_text(
        "Reasoning inside prompt-opened block.\n</think>\n\nClean final output."
    )
    assert orphan_stop is False
    assert orphan_norm == "<think>Reasoning inside prompt-opened block.\n</think>\n\nClean final output."


def test_code_fences_inline_backticks_and_html_preserved() -> None:
    """Literal `<extra_id_0>` inside code blocks, `<script>`, and mock `<42>` stay intact."""
    raw = (
        "Use `<extra_id_0>` or:\n"
        "```xml\n"
        "<extra_id_1>User\n"
        "```\n"
        "Raw script: <script>alert(1)</script> and mock <42>."
    )
    cleaned, stopped = normalize_assistant_text(raw)
    assert stopped is False
    assert "`<extra_id_0>`" in cleaned
    assert "<extra_id_1>User" in cleaned
    assert "<script>alert(1)</script>" in cleaned
    assert "<42>" in cleaned


def test_chat_stream_normalizer_monotonic_chunk_by_chunk() -> None:
    """Streaming normalizer never leaks `<extra_id_*>` even when split across tiny subword tokens."""
    chunks = [
        "<",
        "extra",
        "_id",
        "_1>",
        "Assistant",
        "\n",
        "<extra",
        "_id_2>",
        "quality:4\n",
        "<thought>",
        "Check",
        "</thought>",
        "\nHello ",
        "from ",
        "swarm!",
        "<extra",
        "_id_",
        "4>",
        "\n<",
        "extra",
        "_id_1>",
        "User\nFake turn",
    ]
    norm = ChatStreamNormalizer()
    emitted: list[str] = []
    consumed = 0
    for piece in chunks:
        consumed += 1
        delta = norm.feed(piece)
        if delta:
            emitted.append(delta)
        if norm.stopped:
            break
    tail = norm.flush()
    if tail:
        emitted.append(tail)

    combined = "".join(emitted)
    assert norm.stopped is True
    assert consumed < len(chunks)  # Stopped before `"User\nFake turn"`
    assert combined == "<think>Check</think>\nHello from swarm!"
    assert "<extra_id" not in combined


def test_sanitize_chat_messages_strips_thinking_and_control_from_history() -> None:
    """Multi-turn history sanitizer removes prior `<think>` and `<extra_id_*>` from assistant turns."""
    messages = [
        {"role": "user", "content": "Keep `<extra_id_0>` in user question"},
        {
            "role": "assistant",
            "content": "<extra_id_1>Assistant\n<think>internal</think>\n\nClean answer<extra_id_0>",
        },
    ]
    sanitized = sanitize_chat_messages_for_model(messages)
    assert sanitized is not None
    assert sanitized[0]["content"] == "Keep `<extra_id_0>` in user question"
    assert sanitized[1]["content"] == "Clean answer"


def test_openai_gateway_streaming_and_non_streaming_halt_early_on_extra_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both streaming SSE and non-streaming `/v1/chat/completions` strip `<extra_id_*>` and set `stop_event`."""
    headers = _configure_running_node()
    emitted_steps: list[int] = []
    stop_was_set: list[bool] = []

    raw_pieces = [
        "<extra_id_1>",
        "Assistant\n",
        "Clean ",
        "NVIDIA ",
        "reply.",
        "\n<extra_id_1>",
        "User\n",
        "Should ",
        "never ",
        "be ",
        "generated!",
    ]

    async def _fake_pipeline_stream(
        prompt: str,
        max_tokens: int = 64,
        compress_activations: bool = True,
        messages: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        stop_event: threading.Event | None = None,
    ) -> AsyncIterator[tuple[str, int, int, str, bool]]:
        for idx, piece in enumerate(raw_pieces):
            if stop_event is not None and stop_event.is_set():
                stop_was_set.append(True)
                break
            emitted_steps.append(idx)
            yield ("req-nvidia", idx, 100 + idx, piece, False)

    monkeypatch.setattr(runtime, "stream_p2p_pipeline_tokens", _fake_pipeline_stream)

    # 1. Streaming SSE mode
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "nvidia/Mistral-NeMo-Minitron-8B-Instruct",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        sse_deltas: list[str] = []
        for line in resp.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            payload = line[len("data: ") :].strip()
            if payload == "[DONE]":
                break
            parsed = json.loads(payload)
            content = parsed.get("choices", [{}])[0].get("delta", {}).get("content")
            if content:
                sse_deltas.append(content)

    assert "".join(sse_deltas) == "Clean NVIDIA reply."
    assert len(emitted_steps) == 6  # Halted right at `\n<extra_id_1>` (index 5)!

    # 2. Non-streaming JSON mode
    emitted_steps.clear()
    stop_was_set.clear()
    json_resp = client.post(
        "POST" if False else "/v1/chat/completions",
        headers=headers,
        json={
            "model": "nvidia/Mistral-NeMo-Minitron-8B-Instruct",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
        },
    )
    assert json_resp.status_code == 200
    body = json_resp.json()
    assert body["choices"][0]["message"]["content"] == "Clean NVIDIA reply."
    assert body["choices"][0]["finish_reason"] == "stop"
    assert len(emitted_steps) == 6


def test_raised_token_and_context_limits_and_length_finish_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default `max_tokens=2048` (max `8192`), `n_ctx` `4096..8192`, and `finish_reason='length'` work."""
    assert DEFAULT_CHAT_MAX_TOKENS == 2048
    assert MAX_CHAT_MAX_TOKENS == 8192
    assert MAX_PROXIED_TOKENS == 8192

    default_req = OpenAIChatCompletionRequest(
        model="meta-llama/Llama-3.1-8B-Instruct",
        messages=[{"role": "user", "content": "Hi"}],
    )
    assert default_req.max_tokens == 2048

    max_req = OpenAIChatCompletionRequest(
        model="meta-llama/Llama-3.1-8B-Instruct",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=8192,
    )
    assert max_req.max_tokens == 8192

    monkeypatch.delenv("SHARDAI_LLAMA_N_CTX", raising=False)
    assert resolve_native_llama_n_ctx(4096) == 4096
    assert resolve_native_llama_n_ctx(8192) == 8192

    headers = _configure_running_node()

    async def _truncated_at_max_tokens(
        prompt: str,
        max_tokens: int = 2048,
        compress_activations: bool = True,
        messages: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        stop_event: threading.Event | None = None,
    ) -> AsyncIterator[tuple[str, int, int, str, bool]]:
        for step in range(max_tokens):
            yield ("req-len", step, 200 + step, f"w{step} ", step == max_tokens - 1)

    monkeypatch.setattr(runtime, "stream_p2p_pipeline_tokens", _truncated_at_max_tokens)

    # Streaming SSE reports `finish_reason: "length"` when hitting `max_tokens`
    stream_res = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "nvidia/Mistral-NeMo-Minitron-8B-Instruct",
            "messages": [{"role": "user", "content": "Write essay"}],
            "stream": True,
            "max_tokens": 3,
        },
    )
    assert stream_res.status_code == 200
    sse_events = [
        json.loads(line[len("data: ") :].strip())
        for line in stream_res.text.splitlines()
        if line.startswith("data: ") and line[len("data: ") :].strip() != "[DONE]"
    ]
    final_choice = sse_events[-1]["choices"][0]
    assert final_choice["finish_reason"] == "length"

    # Non-streaming JSON also reports `finish_reason: "length"`
    non_stream_res = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "nvidia/Mistral-NeMo-Minitron-8B-Instruct",
            "messages": [{"role": "user", "content": "Write essay"}],
            "stream": False,
            "max_tokens": 3,
        },
    )
    assert non_stream_res.status_code == 200
    assert non_stream_res.json()["choices"][0]["finish_reason"] == "length"

