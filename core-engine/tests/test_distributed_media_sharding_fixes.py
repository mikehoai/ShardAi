"""Regression tests for Issue #124: Head media sharding, non-blocking TENSOR_BUNDLE ACK, and DiT/GPU cleanup."""

from __future__ import annotations

import asyncio
import base64
import io
import os
from pathlib import Path
import time
from typing import Any
import uuid

os.environ.setdefault("SHARDAI_OFFLINE_MODE", "true")

import httpx
import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

import main as main_module
from main import LocalNodeRuntime, app, runtime
from models.media_generator import GeneratedMediaArtifact, UniversalMediaGenerator
from models.media_graph import (
    MediaExecutionGraph,
    NodeMediaAssignment,
    build_media_execution_graph,
    resolve_node_media_assignment,
)
from models.media_sharding import ShardedDiTModule
from models.shard_runner import ShardModelRunner
from p2p.serializer import PacketType, deserialize_tensor_bundle, serialize_tensor_bundle
from shard_engine.schemas import NetworkMode, NetworkStatus, NodeState, PeerNodeInfo, PeerRole


@pytest.fixture(autouse=True)
def _reset_global_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    media_dir = tmp_path / "media_out"
    media_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SHARDAI_MEDIA_DIR", str(media_dir))
    runtime.session_token = None
    runtime.is_swarm_ready = False
    runtime.coverage_percent = 0.0
    runtime.peers = []
    runtime.modality = "text"
    runtime.mmproj_path = None
    runtime.pending_token_queues.clear()
    runtime.pending_proxy_queues.clear()
    runtime.pending_tensor_bundle_queues.clear()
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
    runtime.modality = "text"
    runtime.mmproj_path = None
    runtime.pending_token_queues.clear()
    runtime.pending_proxy_queues.clear()
    runtime.pending_tensor_bundle_queues.clear()
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.memory_manager.release_all()
    runtime.state = NodeState.STOPPED
    runtime.node_id = None


class _StageAwareHeadWorkerRunner:
    """Minimal stage-aware media runner without `generate_media` in `__dict__`."""

    def __init__(
        self,
        *,
        model_id: str,
        shard_start: int,
        shard_end: int,
        total_layers: int,
        out_dir: Path,
        denoise_delay_seconds: float = 0.0,
        fail_on_denoise: bool = False,
    ) -> None:
        self.model_id = model_id
        self.shard_layer_start = shard_start
        self.shard_layer_end = shard_end
        self.total_layers = total_layers
        self.is_head_node = shard_start == 0
        self.is_media_model = True
        self.media_kind = (
            "video" if ("wan" in model_id.lower() or "video" in model_id.lower()) else "image"
        )
        self.has_native_llama = False
        self.supports_pipeline_sharding = True
        self.supports_sharded_vision = False
        self.mmproj_path = None
        self.is_real_model = True
        self._out_dir = out_dir
        self._denoise_delay_seconds = denoise_delay_seconds
        self._fail_on_denoise = fail_on_denoise
        self.te_calls: list[dict[str, Any]] = []

        graph: MediaExecutionGraph = build_media_execution_graph(
            model_id, total_layers_hint=total_layers
        )
        assignment: NodeMediaAssignment = resolve_node_media_assignment(
            graph, shard_start, shard_end
        )
        self.media_assignment = assignment
        self.media_stages = list(assignment.stages)
        self.media_stage_label = assignment.display_label

    def run_media_text_encode(self, **kwargs: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self.te_calls.append(dict(kwargs))
        return (
            {"prompt_embeds": np.full((1, 4, 8), 0.5, dtype=np.float32)},
            {
                "prompt": kwargs.get("prompt", "test"),
                "negative_prompt": kwargs.get("negative_prompt"),
                "width": kwargs.get("width") or 64,
                "height": kwargs.get("height") or 64,
                "steps": kwargs.get("num_inference_steps") or 4,
                "num_frames": kwargs.get("num_frames") or 9,
                "guidance_scale": kwargs.get("guidance_scale"),
            },
        )

    def run_media_denoise(
        self,
        conditioning_tensors: dict[str, np.ndarray],
        metadata: dict[str, Any],
        *,
        remote_block_hop: Any | None = None,
        stop_event: Any | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        _ = remote_block_hop, stop_event
        if self._denoise_delay_seconds > 0:
            time.sleep(self._denoise_delay_seconds)
        if self._fail_on_denoise:
            raise RuntimeError("Simulated worker denoise failure")
        prompt_embeds = np.asarray(conditioning_tensors["prompt_embeds"], dtype=np.float32)
        latents = np.zeros((1, 4, 8, 8), dtype=np.float32) + float(prompt_embeds.mean())
        return {"latents": latents}, dict(metadata)

    def run_media_vae_decode(
        self,
        latent_tensors: dict[str, np.ndarray],
        metadata: dict[str, Any],
    ) -> GeneratedMediaArtifact:
        _ = latent_tensors
        self._out_dir.mkdir(parents=True, exist_ok=True)
        w = int(metadata.get("width") or 64)
        h = int(metadata.get("height") or 64)
        if self.media_kind == "video":
            out_path = self._out_dir / f"gen_{uuid.uuid4().hex[:12]}.mp4"
            out_path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x11" * 128)
            return GeneratedMediaArtifact(
                media_id=out_path.stem,
                filename=out_path.name,
                media_kind="video",
                mime_type="video/mp4",
                file_path=out_path,
                width=w,
                height=h,
                num_frames=int(metadata.get("num_frames") or 9),
            )
        out_path = self._out_dir / f"gen_{uuid.uuid4().hex[:12]}.png"
        Image.new("RGB", (w, h), color=(32, 160, 240)).save(out_path, format="PNG")
        return GeneratedMediaArtifact(
            media_id=out_path.stem,
            filename=out_path.name,
            media_kind="image",
            mime_type="image/png",
            file_path=out_path,
            width=w,
            height=h,
            num_frames=1,
        )

    def release(self) -> None:
        return None


@pytest.mark.asyncio
async def test_head_image_and_video_endpoints_route_through_distributed_media_generation(
    tmp_path: Path,
) -> None:
    """Head /v1/images/generations and /v1/videos/generations execute via `_execute_distributed_media_generation`."""
    worker = LocalNodeRuntime()
    try:
        # 1. Image generation on Head (0..5) -> Worker (6..31) with n=2
        img_model = "black-forest-labs/FLUX.1-dev"
        head_img_runner = _StageAwareHeadWorkerRunner(
            model_id=img_model,
            shard_start=0,
            shard_end=5,
            total_layers=32,
            out_dir=tmp_path / "head_img",
        )
        worker_img_runner = _StageAwareHeadWorkerRunner(
            model_id=img_model,
            shard_start=6,
            shard_end=31,
            total_layers=32,
            out_dir=tmp_path / "worker_img",
        )

        runtime.state = NodeState.RUNNING
        runtime.node_id = "head-img"
        runtime.model_id = img_model
        runtime.session_token = "sk-shard-head-dist"
        runtime.shard_layer_start = 0
        runtime.shard_layer_end = 5
        runtime.total_layers = 32
        runtime.n_layers = 6
        runtime.network_status = NetworkStatus.LAN_ONLY
        runtime.is_swarm_ready = True
        runtime.coverage_percent = 100.0
        runtime.model_runner = head_img_runner  # type: ignore[assignment]

        worker.state = NodeState.RUNNING
        worker.node_id = "worker-img"
        worker.model_id = img_model
        worker.shard_layer_start = 6
        worker.shard_layer_end = 31
        worker.total_layers = 32
        worker.n_layers = 26
        worker.network_status = NetworkStatus.LAN_ONLY
        worker.model_runner = worker_img_runner  # type: ignore[assignment]

        head_port = await runtime.start_p2p_listener(0, network_mode=NetworkMode.LAN)
        worker_port = await worker.start_p2p_listener(0, network_mode=NetworkMode.LAN)
        runtime.peers = [
            PeerNodeInfo(
                peer_id="worker-img",
                ip_address="127.0.0.1",
                port=worker_port,
                shard_layer_start=6,
                shard_layer_end=31,
                role=PeerRole.PRIMARY,
            )
        ]
        worker.peers = [
            PeerNodeInfo(
                peer_id="head-img",
                ip_address="127.0.0.1",
                port=head_port,
                shard_layer_start=0,
                shard_layer_end=5,
                role=PeerRole.PRIMARY,
            )
        ]

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8000"
        ) as async_client:
            img_res = await async_client.post(
                "/v1/images/generations",
                headers={"Authorization": "Bearer sk-shard-head-dist"},
                json={
                    "prompt": "Distributed sunset over mountains",
                    "negative_prompt": "blurry",
                    "n": 2,
                    "size": "256x192",
                    "steps": 7,
                    "guidance_scale": 5.0,
                    "response_format": "b64_json",
                },
            )
            assert img_res.status_code == 200, img_res.text
            items = img_res.json()["data"]
            assert len(items) == 2
            for item in items:
                raw_png = base64.b64decode(item["b64_json"], validate=True)
                with Image.open(io.BytesIO(raw_png)) as im:
                    assert im.size == (256, 192)

            assert len(head_img_runner.te_calls) == 2
            for te_call in head_img_runner.te_calls:
                assert te_call["prompt"] == "Distributed sunset over mountains"
                assert te_call["negative_prompt"] == "blurry"
                assert te_call["width"] == 256
                assert te_call["height"] == 192
                assert te_call["num_inference_steps"] == 7
                assert te_call["guidance_scale"] == 5.0

            # 2. Video T2V generation on Head (0..5) -> Worker (6..31)
            vid_model = "Wan-AI/Wan2.2-T2V-14B"
            head_vid_runner = _StageAwareHeadWorkerRunner(
                model_id=vid_model,
                shard_start=0,
                shard_end=5,
                total_layers=32,
                out_dir=tmp_path / "head_vid",
            )
            worker_vid_runner = _StageAwareHeadWorkerRunner(
                model_id=vid_model,
                shard_start=6,
                shard_end=31,
                total_layers=32,
                out_dir=tmp_path / "worker_vid",
            )
            runtime.model_id = vid_model
            runtime.model_runner = head_vid_runner  # type: ignore[assignment]
            worker.model_id = vid_model
            worker.model_runner = worker_vid_runner  # type: ignore[assignment]

            vid_res = await async_client.post(
                "/v1/videos/generations",
                headers={"Authorization": "Bearer sk-shard-head-dist"},
                json={
                    "prompt": "Ocean waves in starlight",
                    "negative_prompt": "jitter",
                    "size": "320x240",
                    "num_frames": 13,
                    "steps": 6,
                    "guidance_scale": 4.0,
                },
            )
            assert vid_res.status_code == 200, vid_res.text
            vid_item = vid_res.json()["data"][0]
            assert vid_item["mime_type"] == "video/mp4"
            assert vid_item["width"] == 320
            assert vid_item["height"] == 240
            assert vid_item["num_frames"] == 13
            assert len(head_vid_runner.te_calls) == 1
            te_vid = head_vid_runner.te_calls[0]
            assert te_vid["prompt"] == "Ocean waves in starlight"
            assert te_vid["negative_prompt"] == "jitter"
            assert te_vid["input_image_urls"] is None
            assert te_vid["width"] == 320
            assert te_vid["height"] == 240
            assert te_vid["num_inference_steps"] == 6
            assert te_vid["num_frames"] == 13
            assert te_vid["guidance_scale"] == 4.0
    finally:
        await runtime.stop_p2p_listener()
        await worker.stop_p2p_listener()
        await runtime.cleanup_proxy_state()
        await worker.cleanup_proxy_state()


@pytest.mark.asyncio
async def test_handle_incoming_tensor_bundle_acks_promptly_before_slow_denoise_and_propagates_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker sends ACK promptly without waiting for slow denoise; background errors reach Head."""
    model_id = "black-forest-labs/FLUX.1-dev"
    head = LocalNodeRuntime()
    slow_worker = LocalNodeRuntime()
    failing_worker = LocalNodeRuntime()
    try:
        head.state = NodeState.RUNNING
        head.node_id = "head-ack-test"
        head.model_id = model_id
        head.shard_layer_start = 0
        head.shard_layer_end = 5
        head.total_layers = 32
        head.network_status = NetworkStatus.LAN_ONLY
        head.model_runner = _StageAwareHeadWorkerRunner(  # type: ignore[assignment]
            model_id=model_id,
            shard_start=0,
            shard_end=5,
            total_layers=32,
            out_dir=tmp_path / "head_out",
        )

        # Denoise takes 0.45s, while ACK timeout is only 0.15s: ACK must arrive immediately!
        slow_worker.state = NodeState.RUNNING
        slow_worker.node_id = "slow-worker"
        slow_worker.model_id = model_id
        slow_worker.shard_layer_start = 6
        slow_worker.shard_layer_end = 31
        slow_worker.total_layers = 32
        slow_worker.network_status = NetworkStatus.LAN_ONLY
        slow_worker.model_runner = _StageAwareHeadWorkerRunner(  # type: ignore[assignment]
            model_id=model_id,
            shard_start=6,
            shard_end=31,
            total_layers=32,
            out_dir=tmp_path / "slow_out",
            denoise_delay_seconds=0.45,
        )

        head_port = await head.start_p2p_listener(0, network_mode=NetworkMode.LAN)
        slow_port = await slow_worker.start_p2p_listener(0, network_mode=NetworkMode.LAN)

        head.peers = [
            PeerNodeInfo(
                peer_id="slow-worker",
                ip_address="127.0.0.1",
                port=slow_port,
                shard_layer_start=6,
                shard_layer_end=31,
                role=PeerRole.PRIMARY,
            )
        ]
        slow_worker.peers = [
            PeerNodeInfo(
                peer_id="head-ack-test",
                ip_address="127.0.0.1",
                port=head_port,
                shard_layer_start=0,
                shard_layer_end=5,
                role=PeerRole.PRIMARY,
            )
        ]

        req_id = str(uuid.uuid4())
        resp_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=4)
        head.pending_tensor_bundle_queues[req_id] = resp_queue
        frame_bytes = serialize_tensor_bundle(
            request_id=req_id,
            stage_kind="text_encode_out",
            tensors={"prompt_embeds": np.ones((1, 4, 8), dtype=np.float32)},
            origin_ip="127.0.0.1",
            origin_port=head_port,
            current_layer=5,
            total_layers=32,
            metadata={"width": 64, "height": 64, "steps": 2},
            origin_peer_id="head-ack-test",
            is_response=False,
        )
        t0 = time.monotonic()
        await head.send_with_failover(
            completed_layer=5,
            frame_bytes=frame_bytes,
            timeout_seconds=2.0,
            ack_timeout_seconds=0.15,
        )
        ack_elapsed = time.monotonic() - t0
        assert ack_elapsed < 0.35

        reply = await asyncio.wait_for(resp_queue.get(), timeout=3.0)
        assert getattr(reply, "stage_kind", None) == "media_artifact"
        head.pending_tensor_bundle_queues.pop(req_id, None)

        # Error propagation from background task back to Head
        failing_worker.state = NodeState.RUNNING
        failing_worker.node_id = "fail-worker"
        failing_worker.model_id = model_id
        failing_worker.shard_layer_start = 6
        failing_worker.shard_layer_end = 31
        failing_worker.total_layers = 32
        failing_worker.network_status = NetworkStatus.LAN_ONLY
        failing_worker.model_runner = _StageAwareHeadWorkerRunner(  # type: ignore[assignment]
            model_id=model_id,
            shard_start=6,
            shard_end=31,
            total_layers=32,
            out_dir=tmp_path / "fail_out",
            fail_on_denoise=True,
        )
        fail_port = await failing_worker.start_p2p_listener(0, network_mode=NetworkMode.LAN)
        head.peers = [
            PeerNodeInfo(
                peer_id="fail-worker",
                ip_address="127.0.0.1",
                port=fail_port,
                shard_layer_start=6,
                shard_layer_end=31,
                role=PeerRole.PRIMARY,
            )
        ]
        failing_worker.peers = slow_worker.peers
        with pytest.raises(RuntimeError, match="Simulated worker denoise failure"):
            await head._execute_distributed_media_generation(
                request_id=str(uuid.uuid4()),
                prompt="error propagation check",
                width=64,
                height=64,
                num_inference_steps=2,
            )

        # Verify concurrency cap and cleanup_proxy_state task cancellation
        monkeypatch.setattr(main_module, "_MAX_CONCURRENT_TENSOR_BUNDLE_TASKS", 1)
        never_finish = asyncio.Event()

        async def _blocking_stage(_frame: Any, _stages: set[str]) -> None:
            await never_finish.wait()

        monkeypatch.setattr(slow_worker, "_run_tensor_bundle_stage", _blocking_stage)
        dummy_frame = deserialize_tensor_bundle(frame_bytes)
        token = main_module.current_tcp_peer_ip.set("127.0.0.1")
        try:
            await slow_worker.handle_incoming_tensor_bundle(dummy_frame)
            assert len(slow_worker._tensor_bundle_tasks) == 1
            with pytest.raises(RuntimeError, match="maximum concurrent tensor bundle capacity"):
                await slow_worker.handle_incoming_tensor_bundle(dummy_frame)
        finally:
            main_module.current_tcp_peer_ip.reset(token)

        await slow_worker.cleanup_proxy_state()
        assert len(slow_worker._tensor_bundle_tasks) == 0
    finally:
        await head.stop_p2p_listener()
        await slow_worker.stop_p2p_listener()
        await failing_worker.stop_p2p_listener()
        await head.cleanup_proxy_state()
        await slow_worker.cleanup_proxy_state()
        await failing_worker.cleanup_proxy_state()


@pytest.mark.asyncio
async def test_media_stage_and_hop_timeouts_honor_env_and_default_600s(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`send_with_failover` ack timeouts and DiT hop timeouts align with `SHARDAI_MEDIA_STAGE_TIMEOUT_SECONDS`."""
    monkeypatch.delenv("SHARDAI_MEDIA_STAGE_TIMEOUT_SECONDS", raising=False)
    assert LocalNodeRuntime._resolve_media_stage_timeout_seconds() == 600.0

    monkeypatch.setenv("SHARDAI_MEDIA_STAGE_TIMEOUT_SECONDS", "900.0")
    rt = LocalNodeRuntime()
    rt.state = NodeState.RUNNING
    rt.node_id = "head-timeout-test"
    rt.model_id = "black-forest-labs/FLUX.1-dev"
    rt.shard_layer_start = 0
    rt.shard_layer_end = 5
    rt.total_layers = 32
    rt.p2p_listen_port = 49155
    rt.model_runner = _StageAwareHeadWorkerRunner(  # type: ignore[assignment]
        model_id="black-forest-labs/FLUX.1-dev",
        shard_start=0,
        shard_end=5,
        total_layers=32,
        out_dir=tmp_path / "timeout_out",
    )
    rt.peers = [
        PeerNodeInfo(
            peer_id="worker-timeout",
            ip_address="127.0.0.1",
            port=49156,
            shard_layer_start=6,
            shard_layer_end=31,
            role=PeerRole.PRIMARY,
        )
    ]

    recorded_ack_timeouts: list[float | None] = []

    async def _fake_send_with_failover(
        *,
        completed_layer: int,
        frame_bytes: bytes,
        timeout_seconds: float = 5.0,
        ack_timeout_seconds: float | None = None,
    ) -> PeerNodeInfo:
        _ = completed_layer, timeout_seconds
        recorded_ack_timeouts.append(ack_timeout_seconds)
        decoded = deserialize_tensor_bundle(frame_bytes)
        out_path = tmp_path / "timeout_out" / "done.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), color=(1, 2, 3)).save(out_path, format="PNG")
        resp = deserialize_tensor_bundle(
            serialize_tensor_bundle(
                request_id=decoded.request_id,
                stage_kind="media_artifact",
                tensors={"artifact_bytes": np.frombuffer(out_path.read_bytes(), dtype=np.uint8)},
                origin_ip="127.0.0.1",
                origin_port=49155,
                is_response=True,
                metadata={"media_kind": "image", "mime_type": "image/png", "width": 32, "height": 32, "ext": "png"},
            )
        )
        rt.pending_tensor_bundle_queues[decoded.request_id].put_nowait(resp)
        return rt.peers[0]

    monkeypatch.setattr(rt, "send_with_failover", _fake_send_with_failover)
    art = await rt._execute_distributed_media_generation(
        request_id=str(uuid.uuid4()),
        prompt="timeout alignment",
        width=32,
        height=32,
    )
    assert art.file_path.is_file()
    assert recorded_ack_timeouts == [900.0]


class _FakeBlock(nn.Module):
    def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None = None, temb: torch.Tensor | None = None, image_rotary_emb: Any = None) -> Any:
        _ = temb, image_rotary_emb
        if encoder_hidden_states is not None:
            return encoder_hidden_states, hidden_states + 1.0
        return hidden_states + 1.0


class _FakeDiTConfig:
    in_channels = 4


class _FakeDiTModel(nn.Module):
    def __init__(self, n_blocks: int = 4) -> None:
        super().__init__()
        self.config = _FakeDiTConfig()
        self.x_embedder = nn.Linear(4, 8)
        self.context_embedder = nn.Linear(8, 8)
        self.time_embed = nn.Linear(1, 8)
        self.transformer_blocks = nn.ModuleList([_FakeBlock() for _ in range(n_blocks)])
        self.norm_out = nn.LayerNorm(8)
        self.proj_out = nn.Linear(8, 4)
        self.forward_calls = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        return_dict: bool = False,
    ) -> tuple[torch.Tensor]:
        _ = encoder_hidden_states, timestep, return_dict
        self.forward_calls += 1
        return (hidden_states * 0.5,)


def test_run_denoise_step_shard_and_run_denoise_stage_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `run_denoise_step_shard` never mutates full denoiser and `run_denoise_stage` guards shards."""
    gen = UniversalMediaGenerator(
        model_id="black-forest-labs/FLUX.1-dev",
        model_path=None,
        media_kind="image",
        shard_layer_start=18,
        shard_layer_end=30,
        total_layers=32,
    )
    gen._device = "cpu"
    gen._dtype = torch.float32

    # 1. run_denoise_step_shard raises cleanly without mutating denoiser when sharded_dit is None
    unsharded = _FakeDiTModel(n_blocks=4)
    gen._denoise_components = {
        "family": "flux",
        "scheduler": None,
        "denoiser": unsharded,
        "sharded_dit": None,
    }
    with pytest.raises(RuntimeError, match="not configured as a sharded DiT block slice"):
        gen.run_denoise_step_shard({"hidden_states": np.ones((1, 4, 4), dtype=np.float32)}, {})
    assert not isinstance(unsharded.x_embedder, nn.Module) or type(unsharded.x_embedder).__name__ == "Linear"
    assert all(type(b).__name__ == "_FakeBlock" for b in unsharded.transformer_blocks)

    # 2. run_denoise_stage rejects non-first DiT shard and never calls denoiser.forward
    tail_model = _FakeDiTModel(n_blocks=4)
    tail_shard = ShardedDiTModule.slice_in_place(
        tail_model,
        block_start=2,
        block_end=3,
        is_first=False,
        is_last=True,
    )
    gen._denoise_components = {
        "family": "flux",
        "scheduler": None,
        "denoiser": tail_model,
        "sharded_dit": tail_shard,
    }
    with pytest.raises(RuntimeError, match="Non-first DiT denoiser shard cannot drive the scheduler loop"):
        gen.run_denoise_stage(
            {"prompt_embeds": np.ones((1, 2, 8), dtype=np.float32)},
            {"width": 64, "height": 64, "steps": 2},
        )
    assert tail_model.forward_calls == 0

    # 3. run_denoise_stage with first+non-last shard invokes forward_shard + remote_block_hop
    head_shard_model = _FakeDiTModel(n_blocks=4)
    head_shard = ShardedDiTModule.slice_in_place(
        head_shard_model,
        block_start=0,
        block_end=1,
        is_first=True,
        is_last=False,
    )
    monkeypatch.setattr(
        head_shard,
        "forward_shard",
        lambda tensors, _meta=None: {"hidden_states": tensors["hidden_states"]},
    )
    hop_steps: list[tuple[int, int]] = []

    def _hop_cb(
        tensors: dict[str, np.ndarray],
        _meta: dict[str, Any],
        step_idx: int,
        total_steps: int,
    ) -> dict[str, np.ndarray]:
        hop_steps.append((step_idx, total_steps))
        return {"noise_pred": np.zeros_like(tensors["hidden_states"])}

    gen._denoise_components = {
        "family": "flux",
        "scheduler": None,
        "denoiser": head_shard_model,
        "sharded_dit": head_shard,
    }
    latents_np, meta = gen.run_denoise_stage(
        {"prompt_embeds": np.ones((1, 2, 8), dtype=np.float32)},
        {"width": 64, "height": 64, "steps": 2},
        remote_block_hop=_hop_cb,
    )
    assert "latents" in latents_np
    assert meta["steps"] == 2
    assert hop_steps == [(0, 2), (1, 2)]

    # 4. run_denoise_stage with is_first=True and is_last=True executes full denoiser forward safely
    full_model = _FakeDiTModel(n_blocks=4)
    full_shard = ShardedDiTModule.slice_in_place(
        full_model,
        block_start=0,
        block_end=3,
        is_first=True,
        is_last=True,
    )
    gen._denoise_components = {
        "family": "flux",
        "scheduler": None,
        "denoiser": full_model,
        "sharded_dit": full_shard,
    }
    latents_full, _ = gen.run_denoise_stage(
        {"prompt_embeds": np.ones((1, 2, 8), dtype=np.float32)},
        {"width": 64, "height": 64, "steps": 2},
    )
    assert "latents" in latents_full
    assert full_model.forward_calls == 2


def test_release_pipe_unlocked_flushes_gpu_cache_for_sharded_stage_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_release_pipe_unlocked` clears all stage refs/metadata and empties CUDA/MPS cache when `_pipe` is None."""
    cuda_calls = 0
    mps_calls = 0

    def _fake_cuda_empty() -> None:
        nonlocal cuda_calls
        cuda_calls += 1

    def _fake_mps_empty() -> None:
        nonlocal mps_calls
        mps_calls += 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", _fake_cuda_empty)

    gen = UniversalMediaGenerator(
        model_id="black-forest-labs/FLUX.1-dev",
        model_path=None,
        media_kind="image",
        shard_layer_start=18,
        shard_layer_end=30,
        total_layers=32,
    )
    # Nothing loaded -> no empty_cache
    gen.close()
    assert cuda_calls == 0

    # Only sharded stage component loaded (_pipe is None) -> must flush CUDA cache & clear metadata
    gen._denoise_components = {"denoiser": object()}
    gen._loaded_mode_has_image = False
    gen._loaded_family = "flux"
    gen._loaded_companion_repo = "repo/flux"
    gen.close()
    assert cuda_calls == 1
    assert gen._denoise_components is None
    assert gen._loaded_mode_has_image is None
    assert gen._loaded_family is None
    assert gen._loaded_companion_repo is None

    # MPS fallback path when CUDA is unavailable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch, "mps") and hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        monkeypatch.setattr(torch.mps, "empty_cache", _fake_mps_empty)
        gen._vae_components = {"vae": object()}
        gen.close()
        assert mps_calls == 1
        assert gen._vae_components is None
