"""Regression tests for Issue #108: node_id validation, tracker 400 propagation, and non-streaming OpenAI chat contract."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import json
from typing import Any
from unittest.mock import AsyncMock

from fastapi import HTTPException
from fastapi.testclient import TestClient
import httpx
from pydantic import ValidationError
import pytest

from main import OpenAIChatCompletionRequest, app, openai_chat_completions, runtime
from shard_engine.schemas import NodeState, StartNodeRequest
from shard_engine.tracker_client import SignalingTrackerClient
from tests._mock_runner import make_mock_runner

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_runtime_state() -> Any:
    """Reset global runtime state and tracker client before and after each test."""
    original_tracker = runtime.tracker_client
    runtime.session_token = None
    runtime.is_swarm_ready = False
    runtime.coverage_percent = 0.0
    runtime.peers = []
    runtime.pending_token_queues.clear()
    runtime.network_status = None
    runtime.last_tracker_reachable = None
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.memory_manager.release_all()
    runtime.state = NodeState.STOPPED
    runtime.node_id = None
    yield
    runtime.tracker_client = original_tracker
    runtime.session_token = None
    runtime.is_swarm_ready = False
    runtime.coverage_percent = 0.0
    runtime.peers = []
    runtime.pending_token_queues.clear()
    runtime.network_status = None
    runtime.last_tracker_reachable = None
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.memory_manager.release_all()
    runtime.state = NodeState.STOPPED
    runtime.node_id = None


def _make_mock_tracker(handler: Any, max_retries: int = 1) -> SignalingTrackerClient:
    return SignalingTrackerClient(
        base_url="https://mock.tracker.local",
        timeout_seconds=2.0,
        connect_timeout_seconds=1.0,
        max_retries=max_retries,
        base_backoff_seconds=0.01,
        transport=httpx.MockTransport(handler),
    )


def _configure_running_head_node() -> dict[str, str]:
    token = "sk-shard-issue108-test-token"
    runtime.state = NodeState.RUNNING
    runtime.node_id = "node-issue108-head"
    runtime.model_id = "meta-llama/Llama-3.1-8B-Instruct"
    runtime.room_id = "issue108-room"
    runtime.session_token = token
    runtime.shard_layer_start = 0
    runtime.shard_layer_end = 31
    runtime.total_layers = 32
    runtime.n_layers = 32
    runtime.is_swarm_ready = True
    runtime.coverage_percent = 100.0
    runtime.peers = []
    runtime.model_runner = make_mock_runner(
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        shard_layer_start=0,
        shard_layer_end=31,
        total_layers=32,
        n_layers=32,
    )
    return {"Authorization": f"Bearer {token}"}


# ==============================================================================
# 1. StartNodeRequest.node_id validation & /start-node HTTP 422 boundary
# ==============================================================================


def test_start_node_request_trims_and_accepts_valid_node_id() -> None:
    """`StartNodeRequest` trims surrounding whitespace and accepts valid <=64-byte node IDs."""
    req = StartNodeRequest(node_id="  edge-node-01  ")
    assert req.node_id == "edge-node-01"

    exact_utf8 = StartNodeRequest(node_id="é" * 32)
    assert exact_utf8.node_id == "é" * 32


@pytest.mark.parametrize(
    ("bad_node_id", "expected_msg"),
    [
        (123, "node_id must be a string."),
        ("   ", "node_id must be at least 3 non-whitespace characters."),
        ("ab", "node_id must be at least 3 non-whitespace characters."),
        ("  xy  ", "node_id must be at least 3 non-whitespace characters."),
        ("team:node1", "node_id cannot contain ':'."),
        ("node\nid", "node_id cannot contain ASCII control characters."),
        ("\nfoo", "node_id cannot contain ASCII control characters."),
        ("foo\r", "node_id cannot contain ASCII control characters."),
        ("node\x00id", "node_id cannot contain ASCII control characters."),
        ("node\x7fid", "node_id cannot contain ASCII control characters."),
        ("é" * 33, "node_id cannot exceed 64 UTF-8 bytes."),
        ("a" * 65, "node_id cannot exceed 64 UTF-8 bytes."),
    ],
)
def test_start_node_request_rejects_invalid_node_id(
    bad_node_id: Any,
    expected_msg: str,
) -> None:
    """`StartNodeRequest` rejects non-strings, control chars, short IDs, colons, and >64 UTF-8 bytes."""
    with pytest.raises(ValidationError, match=expected_msg):
        StartNodeRequest(node_id=bad_node_id)


@pytest.mark.parametrize(
    "bad_node_id",
    ["   ", "ab", "team:node1", "node\nid", "node\x00id", "é" * 33],
)
def test_start_node_endpoint_fails_fast_with_422_on_invalid_node_id(
    monkeypatch: pytest.MonkeyPatch,
    bad_node_id: str,
) -> None:
    """POST /start-node returns HTTP 422 before contacting the tracker or downloader."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")

    tracker_called = False

    def _fail_if_called(_request: httpx.Request) -> httpx.Response:
        nonlocal tracker_called
        tracker_called = True
        return httpx.Response(status_code=500, json={"error": "unexpected"})

    runtime.tracker_client = _make_mock_tracker(_fail_if_called)
    download_spy = AsyncMock()
    monkeypatch.setattr(runtime.model_downloader, "ensure_model_downloaded", download_spy)

    res = client.post(
        "/start-node",
        json={
            "node_id": bad_node_id,
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "network_mode": "internet",
            "room_id": "public",
            "ram_gb": 4,
            "p2p_listen_port": 49320,
        },
    )
    assert res.status_code == 422
    assert tracker_called is False
    download_spy.assert_not_awaited()


# ==============================================================================
# 2. Tracker HTTP 400 propagation in _start_node_unlocked
# ==============================================================================


@pytest.mark.parametrize(
    ("response_kwargs", "expected_detail"),
    [
        (
            {
                "json": {
                    "success": False,
                    "error": {
                        "code": "BAD_REQUEST",
                        "message": "Invalid node_id payload rejected by tracker.",
                    },
                }
            },
            "Invalid node_id payload rejected by tracker.",
        ),
        (
            {"text": "bad payload"},
            "Tracker rejected node registration payload (HTTP 400).",
        ),
    ],
)
def test_start_node_propagates_tracker_400_without_offline_fallback(
    monkeypatch: pytest.MonkeyPatch,
    response_kwargs: dict[str, Any],
    expected_detail: str,
) -> None:
    """HTTP 400 from the signaling tracker must fail `/start-node` with 400 instead of OFFLINE_SOLO."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/announce"):
            return httpx.Response(status_code=400, **response_kwargs)
        return httpx.Response(status_code=200, json={"peers": []})

    runtime.tracker_client = _make_mock_tracker(_handler)
    download_spy = AsyncMock()
    monkeypatch.setattr(runtime.model_downloader, "ensure_model_downloaded", download_spy)

    res = client.post(
        "/start-node",
        json={
            "node_id": "valid-node-400",
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "network_mode": "internet",
            "room_id": "public",
            "ram_gb": 4,
            "shared_ram_gb": 4,
            "max_ram_mb": 4096,
            "max_vram_mb": 0,
            "p2p_listen_port": 49321,
            "shard_layer_start": 0,
            "shard_layer_end": 15,
        },
    )
    assert res.status_code == 400
    assert res.json()["detail"] == expected_detail
    download_spy.assert_not_awaited()
    assert runtime.state == NodeState.STOPPED
    assert runtime.network_status is None
    assert runtime.session_token is None
    assert runtime.memory_manager.allocated_ram_mb == 0


# ==============================================================================
# 3. Non-streaming POST /v1/chat/completions OpenAI error envelopes & EOS usage
# ==============================================================================


@pytest.mark.parametrize(
    ("status_code", "detail", "expected_type"),
    [
        (503, "Head node has no downstream peer", "service_unavailable_error"),
        (400, "Upstream rejected invalid prompt", "invalid_request_error"),
        (502, "Upstream peer gateway error", "server_error"),
    ],
)
def test_non_streaming_chat_completions_maps_proxied_http_exception_to_openai_error(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    detail: str,
    expected_type: str,
) -> None:
    """Non-streaming chat completions wraps proxied `HTTPException` in OpenAI error JSON."""
    headers = _configure_running_head_node()

    async def _failing_stream(**_kwargs: Any) -> AsyncIterator[tuple[str, int, int, str, bool]]:
        raise HTTPException(status_code=status_code, detail=detail)
        yield ("", 0, 0, "", True)  # pragma: no cover

    monkeypatch.setattr(runtime, "stream_p2p_pipeline_tokens", _failing_stream)

    res = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
            "max_tokens": 8,
        },
    )
    assert res.status_code == status_code
    assert res.json() == {
        "error": {
            "message": detail,
            "type": expected_type,
            "param": None,
            "code": "pipeline_stream_error",
        }
    }


@pytest.mark.parametrize(
    ("raised_exc", "expected_message"),
    [
        (TimeoutError("Downstream peer timed out"), "Downstream peer timed out"),
        (OSError("Connection reset by peer"), "Connection reset by peer"),
        (TimeoutError(), "TimeoutError"),
        (OSError(), "OSError"),
    ],
)
def test_non_streaming_chat_completions_maps_timeout_and_oserror_to_503_openai_error(
    monkeypatch: pytest.MonkeyPatch,
    raised_exc: BaseException,
    expected_message: str,
) -> None:
    """Non-streaming chat completions returns OpenAI 503 error JSON on TimeoutError/OSError."""
    headers = _configure_running_head_node()

    async def _failing_stream(**_kwargs: Any) -> AsyncIterator[tuple[str, int, int, str, bool]]:
        raise raised_exc
        yield ("", 0, 0, "", True)  # pragma: no cover

    monkeypatch.setattr(runtime, "stream_p2p_pipeline_tokens", _failing_stream)

    res = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
            "max_tokens": 8,
        },
    )
    assert res.status_code == 503
    assert res.json() == {
        "error": {
            "message": expected_message,
            "type": "service_unavailable_error",
            "param": None,
            "code": "pipeline_peer_failure",
        }
    }


@pytest.mark.asyncio
async def test_non_streaming_chat_completions_reraises_cancelled_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`asyncio.CancelledError` propagates out of non-streaming `openai_chat_completions`."""
    _configure_running_head_node()

    async def _cancelled_stream(**_kwargs: Any) -> AsyncIterator[tuple[str, int, int, str, bool]]:
        raise asyncio.CancelledError()
        yield ("", 0, 0, "", True)  # pragma: no cover

    monkeypatch.setattr(runtime, "stream_p2p_pipeline_tokens", _cancelled_stream)

    req = OpenAIChatCompletionRequest(
        model="meta-llama/Llama-3.1-8B-Instruct",
        messages=[{"role": "user", "content": "Cancel test"}],
        stream=False,
        max_tokens=4,
    )
    with pytest.raises(asyncio.CancelledError):
        await openai_chat_completions(req, _token="sk-shard-issue108-test-token")


def test_non_streaming_and_streaming_completion_tokens_match_with_empty_eos_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty EOS sentinel chunks must not inflate `usage.completion_tokens` when `stream=False`."""
    headers = _configure_running_head_node()

    async def _stream_with_empty_eos(
        **_kwargs: Any,
    ) -> AsyncIterator[tuple[str, int, int, str, bool]]:
        yield ("req-eos", 0, 10, "Hello", False)
        yield ("req-eos", 1, 11, " world", False)
        yield ("req-eos", 2, 2, "", True)

    monkeypatch.setattr(runtime, "stream_p2p_pipeline_tokens", _stream_with_empty_eos)

    stream_res = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "messages": [{"role": "user", "content": "Count completion tokens"}],
            "stream": True,
            "max_tokens": 8,
        },
    )
    assert stream_res.status_code == 200
    sse_events = [
        json.loads(line[len("data: ") :].strip())
        for line in stream_res.text.splitlines()
        if line.startswith("data: ") and line[len("data: ") :].strip() != "[DONE]"
    ]
    stream_usage = next(ev["usage"] for ev in sse_events if "usage" in ev)

    non_stream_res = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "messages": [{"role": "user", "content": "Count completion tokens"}],
            "stream": False,
            "max_tokens": 8,
        },
    )
    assert non_stream_res.status_code == 200
    non_stream_body = non_stream_res.json()
    assert non_stream_body["choices"][0]["message"]["content"] == "Hello world"
    assert non_stream_body["usage"]["completion_tokens"] == 2
    assert non_stream_body["usage"] == stream_usage
