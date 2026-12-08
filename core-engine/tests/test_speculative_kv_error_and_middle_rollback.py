"""Regression tests for Issue #130:
1. Head KV-cache rollback on speculative fallback/abort (empty candidates, oversized wire bytes,
   send failure, wait timeout, and InferenceErrorFrame).
2. Strict scoping of `pending_tensor_bundle_queues` to active speculative verification waits
   so non-speculative `InferenceErrorFrame` reaches `proxy_queue` and speculative errors
   never raise `AttributeError`.
3. Exact Middle peer tracking and failover for `spec_verify_rollback` on 3+ node pipelines.
"""

from __future__ import annotations

import asyncio
from typing import Any
import uuid

import numpy as np
import pytest

import main
from main import (
    LocalNodeRuntime,
    NetworkStatus,
    NodeState,
    PeerNodeInfo,
    PeerRole,
)
from p2p import (
    InferenceErrorFrame,
    deserialize_activation_tensor,
    deserialize_decoded_token,
    serialize_decoded_token,
)
from p2p.serializer import (
    TensorBundleFrame,
    deserialize_tensor_bundle,
    serialize_tensor_bundle,
)


class _StatefulKVRunner:
    """Deterministic fake real-model runner tracking KV-cache sequence length and calls."""

    def __init__(
        self,
        *,
        shard_layer_start: int,
        shard_layer_end: int,
        total_layers: int,
        hidden_dim: int = 8,
        oversized_spec_bytes: bool = False,
        eos_token_ids: set[int] | None = None,
    ) -> None:
        self.shard_layer_start = shard_layer_start
        self.shard_layer_end = shard_layer_end
        self.total_layers = total_layers
        self.hidden_dim = hidden_dim
        self.oversized_spec_bytes = oversized_spec_bytes
        self._eos_token_ids = eos_token_ids or {2}
        self.is_real_model = True
        self.has_native_llama = False
        self.supports_pipeline_sharding = True
        self.is_media_model = False
        self.supports_sharded_vision = False
        self.requires_unsupported_sharded_vision_layout = False
        self.is_head_node = shard_layer_start == 0
        self.kv_lengths: dict[str, int] = {}
        self.forward_inputs: list[tuple[str, int, Any]] = []
        self.rollback_calls: list[tuple[str, int]] = []
        self.released_requests: list[str] = []
        self.prompt_tokens: list[int] = [10, 20, 30, 40, 10, 20]
        self.next_single_token: int = 30
        self.multi_step_predictions: list[tuple[int, str, bool]] = []

    def tokenize(self, prompt: str) -> list[int]:
        _ = prompt
        return list(self.prompt_tokens)

    def tokenize_chat(self, messages: list[dict[str, Any]]) -> list[int]:
        _ = messages
        return list(self.prompt_tokens)

    def get_request_kv_length(self, request_id: str) -> int:
        return self.kv_lengths.get(request_id, 0)

    def rollback_request_cache(self, request_id: str, new_seq_len: int) -> bool:
        target = max(0, int(new_seq_len))
        self.rollback_calls.append((request_id, target))
        cur = self.kv_lengths.get(request_id, 0)
        if cur <= target:
            return False
        self.kv_lengths[request_id] = target
        return True

    def release_request_cache(self, request_id: str) -> None:
        self.released_requests.append(request_id)

    def forward_pass(
        self,
        input_data: list[int] | bytes,
        *,
        shape: tuple[int, int] | None = None,
        request_id: str = "default",
        step_index: int = 0,
    ) -> tuple[bytes, tuple[int, int]]:
        self.forward_inputs.append((request_id, step_index, input_data))
        if isinstance(input_data, list):
            seq_len = len(input_data)
        else:
            assert shape is not None
            seq_len = int(shape[0])
        self.kv_lengths[request_id] = self.kv_lengths.get(request_id, 0) + seq_len
        if self.oversized_spec_bytes and step_index >= 1 and seq_len > 1:
            # Return a byte payload exceeding MAX_UNCOMPRESSED_TENSOR_BYTES without allocating 64MB.
            class _OversizedBytes(bytes):
                pass

            payload_len = main.MAX_UNCOMPRESSED_TENSOR_BYTES + 1024
            arr = np.zeros((seq_len, self.hidden_dim), dtype=np.float32)
            raw = arr.tobytes()

            class _FakeBigBuf:
                def __init__(self, real: bytes, fake_len: int) -> None:
                    self._real = real
                    self._fake_len = fake_len

                def __len__(self) -> int:
                    return self._fake_len

            return _FakeBigBuf(raw, payload_len), (seq_len, self.hidden_dim)  # type: ignore[return-value]

        arr = np.ones((seq_len, self.hidden_dim), dtype=np.float32)
        return arr.tobytes(), (seq_len, self.hidden_dim)

    def decode_final_layer_to_token(
        self,
        hidden_bytes: bytes,
        *,
        step_index: int,
        max_tokens: int = 16,
        request_id: str = "default",
        temperature: float = 0.0,
    ) -> tuple[int, str, bool]:
        _ = hidden_bytes, request_id, temperature
        tok = self.next_single_token if step_index == 0 else (50 + step_index)
        is_eos = (step_index + 1) >= max_tokens
        return tok, f"t{tok}", is_eos

    def decode_multi_step_tokens(
        self,
        hidden_bytes: bytes,
        shape: tuple[int, int],
        *,
        step_index: int = 0,
        max_tokens: int = 16,
        request_id: str = "default",
    ) -> list[tuple[int, str, bool]]:
        _ = hidden_bytes, step_index, max_tokens, request_id
        if self.multi_step_predictions:
            return list(self.multi_step_predictions)
        n_rows = int(shape[0])
        return [(99 + i, f"t{99 + i}", False) for i in range(n_rows)]

    def commit_verified_tokens(
        self,
        request_id: str,
        verified: list[tuple[int, str, bool]],
        *,
        step_index: int = 0,
    ) -> list[tuple[int, str, bool]]:
        _ = request_id, step_index
        return list(verified)


def _make_runtime(
    *,
    node_id: str,
    shard_start: int,
    shard_end: int,
    total_layers: int,
    runner: Any,
    peers: list[PeerNodeInfo] | None = None,
) -> LocalNodeRuntime:
    rt = LocalNodeRuntime()
    rt.state = NodeState.RUNNING
    rt.node_id = node_id
    rt.shard_layer_start = shard_start
    rt.shard_layer_end = shard_end
    rt.total_layers = total_layers
    rt.p2p_listen_port = 49152
    rt.network_status = NetworkStatus.ONLINE
    rt.model_runner = runner
    rt.peers = list(peers or [])
    return rt


@pytest.mark.asyncio
async def test_speculative_empty_candidates_and_oversized_bytes_preserve_head_kv_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Head rolls back or skips speculative forward when candidates vanish or spec_bytes exceed wire limit."""
    monkeypatch.setenv("SHARDAI_SPECULATIVE_DECODING", "on")

    tail_peer = PeerNodeInfo(
        peer_id="tail-1",
        ip_address="127.0.0.1",
        port=49210,
        shard_layer_start=8,
        shard_layer_end=15,
        role=PeerRole.PRIMARY,
    )
    tail_runner = _StatefulKVRunner(shard_layer_start=8, shard_layer_end=15, total_layers=16)
    tail = _make_runtime(
        node_id="tail-1",
        shard_start=8,
        shard_end=15,
        total_layers=16,
        runner=tail_runner,
    )

    # Case A: Candidates empty at pre-check -> speculative forward_pass must NOT run.
    head_runner_a = _StatefulKVRunner(shard_layer_start=0, shard_layer_end=7, total_layers=16)
    head_a = _make_runtime(
        node_id="head-a",
        shard_start=0,
        shard_end=7,
        total_layers=16,
        runner=head_runner_a,
        peers=[tail_peer],
    )

    orig_find_a = head_a.find_candidate_peers_for_next_layer
    spec_precheck_dropped = {"done": False}

    def _empty_on_step1_spec_check(completed_layer: int) -> list[PeerNodeInfo]:
        # On step 1 before any step-1 forward_pass runs, return empty candidates for spec pre-check.
        if (
            not spec_precheck_dropped["done"]
            and any(step == 1 for step in head_a.active_request_steps.values())
            and not any(s == 1 for _, s, _ in head_runner_a.forward_inputs)
        ):
            spec_precheck_dropped["done"] = True
            return []
        return orig_find_a(completed_layer)

    monkeypatch.setattr(head_a, "find_candidate_peers_for_next_layer", _empty_on_step1_spec_check)

    async def _send_a(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = peer, timeout_seconds, ack_timeout_seconds
        act = deserialize_activation_tensor(frame)
        tail_runner.forward_pass(
            act.raw_tensor_bytes,
            shape=act.shape,
            request_id=act.request_id,
            step_index=act.step_index,
        )
        tok_id, tok_txt, is_eos = tail_runner.decode_final_layer_to_token(
            b"", step_index=act.step_index, max_tokens=4, request_id=act.request_id
        )
        await head_a.handle_incoming_decoded_token(
            deserialize_decoded_token(
                serialize_decoded_token(
                    request_id=act.request_id,
                    step_index=act.step_index,
                    token_id=tok_id,
                    token_text=tok_txt,
                    is_eos=is_eos,
                )
            )
        )

    head_a.send_frame_to_peer = _send_a  # type: ignore[method-assign]
    emitted_a = [item async for item in head_a.stream_p2p_pipeline_tokens(prompt="hi", max_tokens=4, temperature=0.0)]
    assert len(emitted_a) == 4
    req_id_a = emitted_a[0][0]
    # Speculative multi-token forward must never have been invoked on step 1.
    step1_inputs = [inp for _, s, inp in head_runner_a.forward_inputs if s == 1]
    assert step1_inputs == [[30]]
    assert head_runner_a.kv_lengths[req_id_a] == tail_runner.kv_lengths[req_id_a]

    # Case B: Oversized spec_bytes -> Head rolls back to pre_spec_kv_len before normal fallback.
    tail_runner_b = _StatefulKVRunner(shard_layer_start=8, shard_layer_end=15, total_layers=16)
    head_runner_b = _StatefulKVRunner(
        shard_layer_start=0,
        shard_layer_end=7,
        total_layers=16,
        oversized_spec_bytes=True,
    )
    head_b = _make_runtime(
        node_id="head-b",
        shard_start=0,
        shard_end=7,
        total_layers=16,
        runner=head_runner_b,
        peers=[tail_peer],
    )

    async def _send_b(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = peer, timeout_seconds, ack_timeout_seconds
        act = deserialize_activation_tensor(frame)
        tail_runner_b.forward_pass(
            act.raw_tensor_bytes,
            shape=act.shape,
            request_id=act.request_id,
            step_index=act.step_index,
        )
        tok_id, tok_txt, is_eos = tail_runner_b.decode_final_layer_to_token(
            b"", step_index=act.step_index, max_tokens=4, request_id=act.request_id
        )
        await head_b.handle_incoming_decoded_token(
            deserialize_decoded_token(
                serialize_decoded_token(
                    request_id=act.request_id,
                    step_index=act.step_index,
                    token_id=tok_id,
                    token_text=tok_txt,
                    is_eos=is_eos,
                )
            )
        )

    head_b.send_frame_to_peer = _send_b  # type: ignore[method-assign]
    emitted_b = [item async for item in head_b.stream_p2p_pipeline_tokens(prompt="hi", max_tokens=4, temperature=0.0)]
    assert len(emitted_b) == 4
    req_id_b = emitted_b[0][0]
    # Step 1 ran speculative forward (6 -> 10), rolled back to 6, then ran single-token forward (6 -> 7).
    assert (req_id_b, 6) in head_runner_b.rollback_calls
    assert head_runner_b.kv_lengths[req_id_b] == tail_runner_b.kv_lengths[req_id_b]
    assert head_b.pending_tensor_bundle_queues == {}

    # Case C: Candidates present at pre-check, vanish after speculative forward_pass -> rollback before fallback.
    tail_runner_c = _StatefulKVRunner(shard_layer_start=8, shard_layer_end=15, total_layers=16)
    head_runner_c = _StatefulKVRunner(shard_layer_start=0, shard_layer_end=7, total_layers=16)
    head_c = _make_runtime(
        node_id="head-c",
        shard_start=0,
        shard_end=7,
        total_layers=16,
        runner=head_runner_c,
        peers=[tail_peer],
    )
    orig_find_c = head_c.find_candidate_peers_for_next_layer
    spec_postcheck_dropped = {"done": False}

    def _vanish_after_spec_forward(completed_layer: int) -> list[PeerNodeInfo]:
        # Return empty right after step-1 speculative forward_pass (before step-1 normal fallback).
        if (
            not spec_postcheck_dropped["done"]
            and any(s == 1 and isinstance(inp, list) and len(inp) > 1 for _, s, inp in head_runner_c.forward_inputs)
        ):
            spec_postcheck_dropped["done"] = True
            return []
        return orig_find_c(completed_layer)

    monkeypatch.setattr(head_c, "find_candidate_peers_for_next_layer", _vanish_after_spec_forward)

    async def _send_c(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = peer, timeout_seconds, ack_timeout_seconds
        act = deserialize_activation_tensor(frame)
        tail_runner_c.forward_pass(
            act.raw_tensor_bytes,
            shape=act.shape,
            request_id=act.request_id,
            step_index=act.step_index,
        )
        tok_id, tok_txt, is_eos = tail_runner_c.decode_final_layer_to_token(
            b"", step_index=act.step_index, max_tokens=4, request_id=act.request_id
        )
        await head_c.handle_incoming_decoded_token(
            deserialize_decoded_token(
                serialize_decoded_token(
                    request_id=act.request_id,
                    step_index=act.step_index,
                    token_id=tok_id,
                    token_text=tok_txt,
                    is_eos=is_eos,
                )
            )
        )

    head_c.send_frame_to_peer = _send_c  # type: ignore[method-assign]
    emitted_c = [item async for item in head_c.stream_p2p_pipeline_tokens(prompt="hi", max_tokens=4, temperature=0.0)]
    assert len(emitted_c) == 4
    req_id_c = emitted_c[0][0]
    assert (req_id_c, 6) in head_runner_c.rollback_calls
    assert head_runner_c.kv_lengths[req_id_c] == tail_runner_c.kv_lengths[req_id_c]
    _ = tail


@pytest.mark.asyncio
async def test_speculative_send_failure_and_timeout_roll_back_head_kv_and_clean_queues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send failure falls back after Head KV rollback; wait timeout rolls back Head KV before aborting."""
    monkeypatch.setenv("SHARDAI_SPECULATIVE_DECODING", "on")

    tail_peer = PeerNodeInfo(
        peer_id="tail-1",
        ip_address="127.0.0.1",
        port=49211,
        shard_layer_start=8,
        shard_layer_end=15,
        role=PeerRole.PRIMARY,
    )

    # Part A: Speculative send_frame_to_peer fails -> rollback Head KV + fall back to normal step.
    tail_runner_a = _StatefulKVRunner(shard_layer_start=8, shard_layer_end=15, total_layers=16)
    head_runner_a = _StatefulKVRunner(shard_layer_start=0, shard_layer_end=7, total_layers=16)
    head_a = _make_runtime(
        node_id="head-send-fail",
        shard_start=0,
        shard_end=7,
        total_layers=16,
        runner=head_runner_a,
        peers=[tail_peer],
    )

    async def _send_fail_spec_only(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = peer, timeout_seconds, ack_timeout_seconds
        try:
            bundle = deserialize_tensor_bundle(frame)
            if bundle.stage_kind == "spec_verify_in":
                raise OSError("Simulated transient spec_verify_in transport error")
        except ValueError:
            pass
        act = deserialize_activation_tensor(frame)
        tail_runner_a.forward_pass(
            act.raw_tensor_bytes,
            shape=act.shape,
            request_id=act.request_id,
            step_index=act.step_index,
        )
        tok_id, tok_txt, is_eos = tail_runner_a.decode_final_layer_to_token(
            b"", step_index=act.step_index, max_tokens=4, request_id=act.request_id
        )
        await head_a.handle_incoming_decoded_token(
            deserialize_decoded_token(
                serialize_decoded_token(
                    request_id=act.request_id,
                    step_index=act.step_index,
                    token_id=tok_id,
                    token_text=tok_txt,
                    is_eos=is_eos,
                )
            )
        )

    head_a.send_frame_to_peer = _send_fail_spec_only  # type: ignore[method-assign]
    emitted_a = [item async for item in head_a.stream_p2p_pipeline_tokens(prompt="hi", max_tokens=4, temperature=0.0)]
    assert len(emitted_a) == 4
    req_id_a = emitted_a[0][0]
    assert (req_id_a, 6) in head_runner_a.rollback_calls
    assert head_runner_a.kv_lengths[req_id_a] == tail_runner_a.kv_lengths[req_id_a]
    assert head_a.pending_tensor_bundle_queues == {}

    # Part B: Speculative wait times out -> rollback Head KV before aborting, queue cleaned up.
    tail_runner_b = _StatefulKVRunner(shard_layer_start=8, shard_layer_end=15, total_layers=16)
    head_runner_b = _StatefulKVRunner(shard_layer_start=0, shard_layer_end=7, total_layers=16)
    head_b = _make_runtime(
        node_id="head-wait-timeout",
        shard_start=0,
        shard_end=7,
        total_layers=16,
        runner=head_runner_b,
        peers=[tail_peer],
    )
    head_b.single_peer_token_timeout_seconds = 0.05
    head_b.prefill_token_timeout_seconds = 0.05

    async def _send_hang_on_spec(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = peer, timeout_seconds, ack_timeout_seconds
        try:
            bundle = deserialize_tensor_bundle(frame)
            if bundle.stage_kind == "spec_verify_in":
                assert bundle.request_id in head_b.pending_tensor_bundle_queues
                return
        except ValueError:
            pass
        act = deserialize_activation_tensor(frame)
        tail_runner_b.forward_pass(
            act.raw_tensor_bytes,
            shape=act.shape,
            request_id=act.request_id,
            step_index=act.step_index,
        )
        tok_id, tok_txt, is_eos = tail_runner_b.decode_final_layer_to_token(
            b"", step_index=act.step_index, max_tokens=4, request_id=act.request_id
        )
        await head_b.handle_incoming_decoded_token(
            deserialize_decoded_token(
                serialize_decoded_token(
                    request_id=act.request_id,
                    step_index=act.step_index,
                    token_id=tok_id,
                    token_text=tok_txt,
                    is_eos=is_eos,
                )
            )
        )

    head_b.send_frame_to_peer = _send_hang_on_spec  # type: ignore[method-assign]
    with pytest.raises(asyncio.TimeoutError):
        async for _ in head_b.stream_p2p_pipeline_tokens(prompt="hi", max_tokens=4, temperature=0.0):
            pass

    assert len(head_runner_b.rollback_calls) == 1
    req_id_b, rolled_len = head_runner_b.rollback_calls[0]
    assert rolled_len == 6
    assert head_runner_b.kv_lengths[req_id_b] == 6
    assert head_b.pending_tensor_bundle_queues == {}


@pytest.mark.asyncio
async def test_speculative_inference_error_and_strict_bundle_queue_scoping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #130 Part 2:
    - Speculative InferenceErrorFrame rolls back Head KV and raises RuntimeError (not AttributeError).
    - pending_tensor_bundle_queues is NOT registered when spec_mode == 'off' or on non-speculative steps,
      so non-speculative InferenceErrorFrame routes to proxy_queue instead of being diverted.
    """
    tail_peer = PeerNodeInfo(
        peer_id="tail-err",
        ip_address="127.0.0.1",
        port=49212,
        shard_layer_start=8,
        shard_layer_end=15,
        role=PeerRole.PRIMARY,
    )

    # 1) Speculative InferenceErrorFrame -> clean RuntimeError + Head KV rollback + queue cleanup.
    monkeypatch.setenv("SHARDAI_SPECULATIVE_DECODING", "on")
    head_runner = _StatefulKVRunner(shard_layer_start=0, shard_layer_end=7, total_layers=16)
    head = _make_runtime(
        node_id="head-spec-err",
        shard_start=0,
        shard_end=7,
        total_layers=16,
        runner=head_runner,
        peers=[tail_peer],
    )

    async def _send_spec_err(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = peer, timeout_seconds, ack_timeout_seconds
        try:
            bundle = deserialize_tensor_bundle(frame)
            if bundle.stage_kind == "spec_verify_in":
                assert bundle.request_id in head.pending_tensor_bundle_queues
                await head.handle_incoming_inference_error(
                    InferenceErrorFrame(
                        request_id=bundle.request_id,
                        status_code=502,
                        detail="Simulated Tail runtime failure",
                    )
                )
                return
        except ValueError:
            pass
        act = deserialize_activation_tensor(frame)
        # Non-speculative step 0 must NOT register pending_tensor_bundle_queues!
        assert act.request_id not in head.pending_tensor_bundle_queues
        await head.handle_incoming_decoded_token(
            deserialize_decoded_token(
                serialize_decoded_token(
                    request_id=act.request_id,
                    step_index=act.step_index,
                    token_id=30,
                    token_text="t30",
                    is_eos=False,
                )
            )
        )

    head.send_frame_to_peer = _send_spec_err  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Simulated Tail runtime failure"):
        async for _ in head.stream_p2p_pipeline_tokens(prompt="hi", max_tokens=4, temperature=0.0):
            pass

    assert len(head_runner.rollback_calls) == 1
    req_id_err, rolled_len = head_runner.rollback_calls[0]
    assert rolled_len == 6
    assert head_runner.kv_lengths[req_id_err] == 6
    assert head.pending_tensor_bundle_queues == {}

    # 2) When spec_mode == "off", pending_tensor_bundle_queues is NEVER registered;
    # an InferenceErrorFrame for a request reaches pending_proxy_queues cleanly.
    monkeypatch.setenv("SHARDAI_SPECULATIVE_DECODING", "off")
    head_off_runner = _StatefulKVRunner(shard_layer_start=0, shard_layer_end=7, total_layers=16)
    head_off = _make_runtime(
        node_id="head-spec-off",
        shard_start=0,
        shard_end=7,
        total_layers=16,
        runner=head_off_runner,
        peers=[tail_peer],
    )
    proxy_q: asyncio.Queue[Any] = asyncio.Queue(maxsize=8)

    async def _send_off(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = peer, timeout_seconds, ack_timeout_seconds
        act = deserialize_activation_tensor(frame)
        assert head_off.pending_tensor_bundle_queues == {}
        # Verify InferenceErrorFrame reaches proxy_queue when registered for the request_id.
        head_off.pending_proxy_queues[act.request_id] = proxy_q
        await head_off.handle_incoming_inference_error(
            InferenceErrorFrame(
                request_id=act.request_id,
                status_code=500,
                detail="Non-speculative error reaches proxy",
            )
        )
        assert not proxy_q.empty()
        err_item = proxy_q.get_nowait()
        assert isinstance(err_item, InferenceErrorFrame)
        assert err_item.detail == "Non-speculative error reaches proxy"
        head_off.pending_proxy_queues.pop(act.request_id, None)

        await head_off.handle_incoming_decoded_token(
            deserialize_decoded_token(
                serialize_decoded_token(
                    request_id=act.request_id,
                    step_index=act.step_index,
                    token_id=30,
                    token_text="t30",
                    is_eos=(act.step_index + 1 >= 4),
                )
            )
        )

    head_off.send_frame_to_peer = _send_off  # type: ignore[method-assign]
    emitted_off = [
        item async for item in head_off.stream_p2p_pipeline_tokens(prompt="hi", max_tokens=4, temperature=0.0)
    ]
    assert len(emitted_off) == 4
    assert head_off.pending_tensor_bundle_queues == {}


@pytest.mark.asyncio
async def test_4node_backup_middle_rollback_after_spec_verify_in_failover() -> None:
    """Issue #130 Part 3:
    Head [0..7] -> Middle1 [8..15] -> {Middle2-Primary [16..23], Middle2-Backup [16..23]} -> Tail [24..31].
    When Middle2-Primary fails `spec_verify_in` and Middle1 fails over to Middle2-Backup,
    `spec_verify_rollback` must target Middle2-Backup (even if Middle2-Primary is still listed first),
    rolling back Middle2-Backup's KV cache cleanly.
    """
    m2_primary_peer = PeerNodeInfo(
        peer_id="middle2-primary",
        ip_address="127.0.0.1",
        port=49302,
        shard_layer_start=16,
        shard_layer_end=23,
        role=PeerRole.PRIMARY,
    )
    m2_backup_peer = PeerNodeInfo(
        peer_id="middle2-backup",
        ip_address="127.0.0.1",
        port=49303,
        shard_layer_start=16,
        shard_layer_end=23,
        role=PeerRole.BACKUP,
    )
    tail_peer = PeerNodeInfo(
        peer_id="tail-node",
        ip_address="127.0.0.1",
        port=49304,
        shard_layer_start=24,
        shard_layer_end=31,
        role=PeerRole.PRIMARY,
    )

    m1_runner = _StatefulKVRunner(shard_layer_start=8, shard_layer_end=15, total_layers=32)
    m2_primary_runner = _StatefulKVRunner(shard_layer_start=16, shard_layer_end=23, total_layers=32)
    m2_backup_runner = _StatefulKVRunner(shard_layer_start=16, shard_layer_end=23, total_layers=32)
    tail_runner = _StatefulKVRunner(shard_layer_start=24, shard_layer_end=31, total_layers=32)
    # 2 drafts [30, 40]: first matches (30), second mismatches (99 != 40) -> rollback 1.
    tail_runner.multi_step_predictions = [
        (30, "t30", False),
        (99, "t99", False),
        (100, "t100", False),
    ]

    middle1 = _make_runtime(
        node_id="middle-1",
        shard_start=8,
        shard_end=15,
        total_layers=32,
        runner=m1_runner,
        peers=[m2_primary_peer, m2_backup_peer],
    )
    middle2_primary = _make_runtime(
        node_id="middle2-primary",
        shard_start=16,
        shard_end=23,
        total_layers=32,
        runner=m2_primary_runner,
        peers=[tail_peer],
    )
    middle2_backup = _make_runtime(
        node_id="middle2-backup",
        shard_start=16,
        shard_end=23,
        total_layers=32,
        runner=m2_backup_runner,
        peers=[tail_peer],
    )
    tail = _make_runtime(
        node_id="tail-node",
        shard_start=24,
        shard_end=31,
        total_layers=32,
        runner=tail_runner,
        peers=[],
    )

    req_id = str(uuid.uuid4())
    # Pre-seed prefill KV cache length = 5 on all active chain peers (Middle1, Middle2-Backup, Tail).
    m1_runner.kv_lengths[req_id] = 5
    m2_primary_runner.kv_lengths[req_id] = 5
    m2_backup_runner.kv_lengths[req_id] = 5
    tail_runner.kv_lengths[req_id] = 5

    # Simulate tracker refresh re-adding Middle2-Primary even after failover so candidate ordering
    # would still put Middle2-Primary first unless Middle1 tracks the exact peer used for spec_verify_in.
    middle1.find_candidate_peers_for_next_layer = (  # type: ignore[method-assign]
        lambda completed_layer: [m2_primary_peer, m2_backup_peer]
    )

    sent_from_m1: list[tuple[str, str]] = []
    tail_responses: list[TensorBundleFrame] = []

    async def _m1_send(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = timeout_seconds, ack_timeout_seconds
        decoded = deserialize_tensor_bundle(frame)
        sent_from_m1.append((peer.peer_id, decoded.stage_kind))
        if peer.peer_id == "middle2-primary":
            raise OSError("Middle2-Primary unreachable for spec_verify_in")
        if peer.peer_id == "middle2-backup":
            await middle2_backup._run_tensor_bundle_stage(decoded, set())
            return
        raise AssertionError(f"Unexpected peer {peer.peer_id}")

    async def _m2_send(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = timeout_seconds, ack_timeout_seconds
        decoded = deserialize_tensor_bundle(frame)
        if peer.peer_id == "tail-node":
            await tail._run_tensor_bundle_stage(decoded, set())

    async def _tail_send_to_endpoint(
        *,
        ip: str,
        port: int,
        frame: bytes,
        timeout_seconds: float = 15.0,
        ack_timeout_seconds: float | None = None,
        target_peer_id: str | None = None,
    ) -> None:
        _ = ip, port, timeout_seconds, ack_timeout_seconds, target_peer_id
        tail_responses.append(deserialize_tensor_bundle(frame))

    middle1.send_frame_to_peer = _m1_send  # type: ignore[method-assign]
    middle2_primary.send_frame_to_peer = _m2_send  # type: ignore[method-assign]
    middle2_backup.send_frame_to_peer = _m2_send  # type: ignore[method-assign]
    tail._send_to_endpoint = _tail_send_to_endpoint  # type: ignore[method-assign]

    # Step A: Middle1 executes spec_verify_in -> fails over to Middle2-Backup -> Tail verifies & rolls back.
    spec_in = deserialize_tensor_bundle(
        serialize_tensor_bundle(
            request_id=req_id,
            stage_kind="spec_verify_in",
            tensors={"hidden_states": np.ones((3, 8), dtype=np.float32)},
            origin_ip="127.0.0.1",
            origin_port=49300,
            current_layer=7,
            total_layers=32,
            metadata={
                "step_index": 1,
                "max_tokens": 8,
                "total_layers": 32,
                "draft_tokens": [30, 40],
            },
            origin_peer_id="head-node",
            use_bfloat16_wire=False,
            force_compression=False,
        )
    )
    await middle1._run_tensor_bundle_stage(spec_in, set())

    assert len(tail_responses) == 1
    resp = tail_responses[0]
    assert resp.stage_kind == "spec_verify_out"
    assert resp.metadata["rollback_count"] == 1
    verified_kv_len = int(resp.metadata["verified_kv_len"])
    assert verified_kv_len == 7  # 5 + 3 - 1
    assert tail_runner.kv_lengths[req_id] == 7
    assert m1_runner.kv_lengths[req_id] == 8
    assert m2_backup_runner.kv_lengths[req_id] == 8
    assert m2_primary_runner.kv_lengths[req_id] == 5

    # Step B: Head sends spec_verify_rollback to Middle1; Middle1 must target Middle2-Backup!
    sent_from_m1.clear()
    rb_frame = deserialize_tensor_bundle(
        serialize_tensor_bundle(
            request_id=req_id,
            stage_kind="spec_verify_rollback",
            tensors={},
            origin_ip="127.0.0.1",
            origin_port=49300,
            current_layer=7,
            total_layers=32,
            metadata={"target_kv_len": verified_kv_len, "total_layers": 32},
            origin_peer_id="head-node",
            use_bfloat16_wire=False,
            force_compression=False,
        )
    )
    await middle1._run_tensor_bundle_stage(rb_frame, set())

    # Middle1 rolled back itself AND sent spec_verify_rollback directly to Middle2-Backup (not Primary!).
    assert sent_from_m1 == [("middle2-backup", "spec_verify_rollback")]
    assert m1_runner.kv_lengths[req_id] == 7
    assert m2_backup_runner.kv_lengths[req_id] == 7
    assert m2_primary_runner.kv_lengths[req_id] == 5
    assert tail_runner.kv_lengths[req_id] == 7


@pytest.mark.asyncio
async def test_3node_head_speculative_failover_and_middle_rollback_failover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #130 Part 3:
    3-node pipeline Head [0..7] -> {Middle-Primary [8..15], Middle-Backup [8..15]} -> Tail [16..23].
    When Middle-Primary fails `spec_verify_in`, Head fails over to Middle-Backup and rolls back
    Middle-Backup on mismatch; also verifies direct `spec_verify_rollback` failover across middle candidates.
    """
    monkeypatch.setenv("SHARDAI_SPECULATIVE_DECODING", "on")

    m_primary_peer = PeerNodeInfo(
        peer_id="mid-primary",
        ip_address="127.0.0.1",
        port=49401,
        shard_layer_start=8,
        shard_layer_end=15,
        role=PeerRole.PRIMARY,
    )
    m_backup_peer = PeerNodeInfo(
        peer_id="mid-backup",
        ip_address="127.0.0.1",
        port=49402,
        shard_layer_start=8,
        shard_layer_end=15,
        role=PeerRole.BACKUP,
    )
    tail_peer = PeerNodeInfo(
        peer_id="tail-3",
        ip_address="127.0.0.1",
        port=49403,
        shard_layer_start=16,
        shard_layer_end=23,
        role=PeerRole.PRIMARY,
    )

    head_runner = _StatefulKVRunner(shard_layer_start=0, shard_layer_end=7, total_layers=24)
    m_primary_runner = _StatefulKVRunner(shard_layer_start=8, shard_layer_end=15, total_layers=24)
    m_backup_runner = _StatefulKVRunner(shard_layer_start=8, shard_layer_end=15, total_layers=24)
    tail_runner = _StatefulKVRunner(shard_layer_start=16, shard_layer_end=23, total_layers=24)
    # Step 1 proposes 2 drafts [40, 10]: first matches (40), second mismatches (99 != 10) -> rollback 1.
    tail_runner.multi_step_predictions = [
        (40, "t40", False),
        (99, "t99", False),
        (100, "t100", False),
    ]

    head = _make_runtime(
        node_id="head-3",
        shard_start=0,
        shard_end=7,
        total_layers=24,
        runner=head_runner,
        peers=[m_primary_peer, m_backup_peer],
    )
    mid_primary = _make_runtime(
        node_id="mid-primary",
        shard_start=8,
        shard_end=15,
        total_layers=24,
        runner=m_primary_runner,
        peers=[tail_peer],
    )
    mid_backup = _make_runtime(
        node_id="mid-backup",
        shard_start=8,
        shard_end=15,
        total_layers=24,
        runner=m_backup_runner,
        peers=[tail_peer],
    )
    tail = _make_runtime(
        node_id="tail-3",
        shard_start=16,
        shard_end=23,
        total_layers=24,
        runner=tail_runner,
        peers=[],
    )

    # Pre-seed step 0 prefill on mid-backup too (simulating backup synced up to step 0, then primary died on step 1).
    head_spec_sends: list[tuple[str, str]] = []

    async def _head_send(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = timeout_seconds, ack_timeout_seconds
        try:
            bundle = deserialize_tensor_bundle(frame)
            head_spec_sends.append((peer.peer_id, bundle.stage_kind))
            if peer.peer_id == "mid-primary":
                raise OSError("mid-primary offline on speculative step")
            if peer.peer_id == "mid-backup":
                await mid_backup._run_tensor_bundle_stage(bundle, set())
                return
        except ValueError:
            pass
        act = deserialize_activation_tensor(frame)
        # Step 0 prefill: run on both primary and backup so both have step 0 KV state, then Tail.
        m_primary_runner.forward_pass(
            act.raw_tensor_bytes, shape=act.shape, request_id=act.request_id, step_index=act.step_index
        )
        out_b, out_s = m_backup_runner.forward_pass(
            act.raw_tensor_bytes, shape=act.shape, request_id=act.request_id, step_index=act.step_index
        )
        tail_runner.forward_pass(
            out_b, shape=out_s, request_id=act.request_id, step_index=act.step_index
        )
        tok_id, tok_txt, is_eos = tail_runner.decode_final_layer_to_token(
            b"", step_index=act.step_index, max_tokens=4, request_id=act.request_id
        )
        await head.handle_incoming_decoded_token(
            deserialize_decoded_token(
                serialize_decoded_token(
                    request_id=act.request_id,
                    step_index=act.step_index,
                    token_id=tok_id,
                    token_text=tok_txt,
                    is_eos=is_eos,
                )
            )
        )

    async def _mid_send(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = timeout_seconds, ack_timeout_seconds
        if peer.peer_id == "tail-3":
            await tail._run_tensor_bundle_stage(deserialize_tensor_bundle(frame), set())

    async def _tail_send_to_endpoint(
        *,
        ip: str,
        port: int,
        frame: bytes,
        timeout_seconds: float = 15.0,
        ack_timeout_seconds: float | None = None,
        target_peer_id: str | None = None,
    ) -> None:
        _ = ip, port, timeout_seconds, ack_timeout_seconds, target_peer_id
        await head.handle_incoming_tensor_bundle(deserialize_tensor_bundle(frame))

    head.send_frame_to_peer = _head_send  # type: ignore[method-assign]
    mid_primary.send_frame_to_peer = _mid_send  # type: ignore[method-assign]
    mid_backup.send_frame_to_peer = _mid_send  # type: ignore[method-assign]
    tail._send_to_endpoint = _tail_send_to_endpoint  # type: ignore[method-assign]

    emitted = [item async for item in head.stream_p2p_pipeline_tokens(prompt="hi", max_tokens=4, temperature=0.0)]
    req_id = emitted[0][0]
    assert [e[2] for e in emitted][:3] == [30, 40, 99]
    assert head_spec_sends == [
        ("mid-primary", "spec_verify_in"),
        ("mid-backup", "spec_verify_in"),
        ("mid-backup", "spec_verify_rollback"),
    ]
    # Step 0 (6 tokens), Step 1 spec ([30, 40, 10] -> +3, rollback 1 -> 8), Step 2 normal ([99] -> +1 = 9) on all 3 active peers!
    assert head_runner.kv_lengths[req_id] == 9
    assert m_backup_runner.kv_lengths[req_id] == 9
    assert tail_runner.kv_lengths[req_id] == 9
    assert head.pending_tensor_bundle_queues == {}

    # Also verify direct spec_verify_rollback failover when no spec_verify_in was tracked on Middle1.
    m1_direct = _make_runtime(
        node_id="m1-direct",
        shard_start=8,
        shard_end=15,
        total_layers=32,
        runner=_StatefulKVRunner(shard_layer_start=8, shard_layer_end=15, total_layers=32),
        peers=[
            PeerNodeInfo(
                peer_id="m2-dead",
                ip_address="127.0.0.1",
                port=49501,
                shard_layer_start=16,
                shard_layer_end=23,
                role=PeerRole.PRIMARY,
            ),
            PeerNodeInfo(
                peer_id="m2-live",
                ip_address="127.0.0.1",
                port=49502,
                shard_layer_start=16,
                shard_layer_end=23,
                role=PeerRole.BACKUP,
            ),
        ],
    )
    m2_live_runner = _StatefulKVRunner(shard_layer_start=16, shard_layer_end=23, total_layers=32)
    direct_rb_req_id = str(uuid.uuid4())
    m2_live_runner.kv_lengths[direct_rb_req_id] = 10
    m2_live = _make_runtime(
        node_id="m2-live",
        shard_start=16,
        shard_end=23,
        total_layers=32,
        runner=m2_live_runner,
        peers=[],
    )

    rb_attempts: list[str] = []

    async def _m1_rb_send(
        *, peer: PeerNodeInfo, frame: bytes, timeout_seconds: float = 15.0, ack_timeout_seconds: float | None = None
    ) -> None:
        _ = timeout_seconds, ack_timeout_seconds
        rb_attempts.append(peer.peer_id)
        if peer.peer_id == "m2-dead":
            raise OSError("dead middle2")
        await m2_live._run_tensor_bundle_stage(deserialize_tensor_bundle(frame), set())

    m1_direct.send_frame_to_peer = _m1_rb_send  # type: ignore[method-assign]
    direct_rb = deserialize_tensor_bundle(
        serialize_tensor_bundle(
            request_id=direct_rb_req_id,
            stage_kind="spec_verify_rollback",
            tensors={},
            origin_ip="127.0.0.1",
            origin_port=49500,
            current_layer=7,
            total_layers=32,
            metadata={"target_kv_len": 6, "total_layers": 32},
            origin_peer_id="head",
            use_bfloat16_wire=False,
            force_compression=False,
        )
    )
    await m1_direct._run_tensor_bundle_stage(direct_rb, set())
    assert rb_attempts == ["m2-dead", "m2-live"]
    assert m2_live_runner.kv_lengths[direct_rb_req_id] == 6
