"""Regression tests for Issue #90: Public room multi-model isolation across LAN discovery and room listing."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import struct
from typing import Any
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import httpx
import pytest

import main as main_module
from main import _lan_peers_for_room, app, runtime, start_node
from models.downloader import GGUF_MAGIC, ModelDownloader
from p2p.mdns_discovery import lan_mdns_service
from shard_engine.schemas import (
    NetworkMode,
    NetworkStatus,
    NodeState,
    StartNodeRequest,
)
from shard_engine.tracker_client import SignalingTrackerClient
from tests._mock_runner import patch_start_node_runner

client = TestClient(app)


def _write_synthetic_gguf(target_path: Path, total_size: int = 1_100_000) -> Path:
    """Create a minimal valid GGUF v3 header file for start_node tests."""
    key_bytes = b"llama.block_count"
    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", 3, 0, 1))
    header.extend(struct.pack("<Q", len(key_bytes)))
    header.extend(key_bytes)
    header.extend(struct.pack("<II", 4, 32))
    if total_size > len(header):
        header.extend(b"\x00" * (total_size - len(header)))
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(bytes(header))
    return target_path


def _reset_runtime() -> None:
    runtime.session_token = None
    runtime.memory_manager.release_all()
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.state = NodeState.STOPPED
    runtime.node_id = None
    runtime.model_id = None
    runtime.model_path = None
    runtime.mmproj_path = None
    runtime.modality = None
    runtime.room_id = None
    runtime.room_key_hash = None
    runtime.peers = []
    runtime.network_mode = None
    runtime.network_status = None
    runtime.last_tracker_reachable = None
    runtime.shard_layer_start = 0
    runtime.shard_layer_end = 15
    runtime.total_layers = 32
    runtime.coverage_percent = 0.0
    runtime.is_swarm_ready = False
    runtime.room_total_shared_ram_gb = 0.0
    runtime._last_heartbeat_at = 0.0
    runtime._active_start_request = None
    runtime._active_max_layers_can_hold = 0
    runtime.p2p_listen_port = None
    runtime.n_layers = 0


@pytest.fixture(autouse=True)
def reset_runtime_state() -> Iterator[None]:
    """Restore runtime, tracker client, downloader, and mDNS beacon around each test."""
    orig_tracker = runtime.tracker_client
    orig_downloader = runtime.model_downloader
    orig_beacon = lan_mdns_service._active_beacon
    _reset_runtime()
    lan_mdns_service._active_beacon = None
    yield
    runtime.tracker_client = orig_tracker
    runtime.model_downloader = orig_downloader
    lan_mdns_service._active_beacon = orig_beacon
    _reset_runtime()


def _make_mock_tracker(handler: Any) -> SignalingTrackerClient:
    return SignalingTrackerClient(
        base_url="https://mock.tracker.local",
        timeout_seconds=2.0,
        connect_timeout_seconds=1.0,
        max_retries=1,
        base_backoff_seconds=0.01,
        transport=httpx.MockTransport(handler),
    )


def test_lan_peers_for_room_filters_by_normalized_model_id() -> None:
    """_lan_peers_for_room isolates 'public' peers by normalized model_id."""
    beacons: list[dict[str, Any]] = [
        {
            "node_id": "llama-peer-1",
            "room_id": "public",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ip_address": "192.168.1.10",
            "p2p_port": 49152,
            "shard_layer_start": 0,
            "shard_layer_end": 15,
            "ram_gb": 8.0,
        },
        {
            "node_id": "qwen-peer-1",
            "room_id": "public",
            "model": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/",
            "ip_address": "192.168.1.11",
            "p2p_port": 49153,
            "shard_layer_start": 16,
            "shard_layer_end": 31,
            "ram_gb": 6.0,
        },
        {
            "node_id": "qwen-peer-case",
            "room_id": "public",
            "model": "  qwen/qwen2.5-7b-instruct ",
            "ip_address": "192.168.1.12",
            "p2p_port": 49154,
            "shard_layer_start": 0,
            "shard_layer_end": 15,
            "ram_gb": 6.0,
        },
        {
            "node_id": "public-missing-model",
            "room_id": "public",
            "ip_address": "192.168.1.13",
            "p2p_port": 49155,
            "shard_layer_start": 0,
            "shard_layer_end": 31,
            "ram_gb": 4.0,
        },
        {
            "node_id": "self-node",
            "room_id": "public",
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "ip_address": "192.168.1.14",
            "p2p_port": 49156,
            "shard_layer_start": 0,
            "shard_layer_end": 15,
            "ram_gb": 8.0,
        },
    ]

    qwen_peers = _lan_peers_for_room(
        beacons,
        room_id="public",
        self_node_id="self-node",
        total_layers=32,
        model_id="Qwen/Qwen2.5-7B-Instruct",
    )
    assert [p.peer_id for p in qwen_peers] == ["qwen-peer-1", "qwen-peer-case"]

    llama_peers = _lan_peers_for_room(
        beacons,
        room_id="public",
        self_node_id="self-node",
        total_layers=32,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
    )
    assert [p.peer_id for p in llama_peers] == ["llama-peer-1"]


@pytest.mark.asyncio
async def test_refresh_room_coverage_isolates_public_lan_peers_by_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In 'public' LAN fallback, peers running a different model never leak into runtime.peers."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")

    async def _failing_rooms() -> list[Any]:
        raise httpx.ConnectError("tracker unreachable")

    monkeypatch.setattr(runtime.tracker_client, "fetch_available_rooms", _failing_rooms)
    monkeypatch.setattr(
        main_module,
        "_scan_all_lan_beacons",
        AsyncMock(
            return_value=[
                {
                    "node_id": "public-llama-peer",
                    "room_id": "public",
                    "model": "meta-llama/Llama-3.1-8B-Instruct",
                    "ip_address": "192.168.1.20",
                    "p2p_port": 49160,
                    "shard_layer_start": 16,
                    "shard_layer_end": 31,
                    "role": "primary",
                    "ram_gb": 16.0,
                },
                {
                    "node_id": "public-qwen-peer",
                    "room_id": "public",
                    "model": "qwen/qwen2.5-7b-instruct",
                    "ip_address": "192.168.1.21",
                    "p2p_port": 49161,
                    "shard_layer_start": 16,
                    "shard_layer_end": 31,
                    "role": "primary",
                    "ram_gb": 6.0,
                },
            ]
        ),
    )

    runtime.state = NodeState.RUNNING
    runtime.network_mode = NetworkMode.INTERNET
    runtime.network_status = NetworkStatus.ONLINE
    runtime.node_id = "local-qwen-node"
    runtime.model_id = "Qwen/Qwen2.5-7B-Instruct"
    runtime.room_id = "public"
    runtime.shard_layer_start = 0
    runtime.shard_layer_end = 15
    runtime.total_layers = 32
    runtime._active_start_request = StartNodeRequest(
        node_id="local-qwen-node",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        network_mode=NetworkMode.INTERNET,
        room_id="public",
        ram_gb=4,
        shared_ram_gb=4,
        max_ram_mb=4096,
        shard_layer_start=0,
        shard_layer_end=15,
        total_layers=32,
    )

    await runtime.refresh_room_coverage()

    assert runtime.network_status == NetworkStatus.LAN_ONLY
    assert [p.peer_id for p in runtime.peers] == ["public-qwen-peer"]
    assert runtime.room_total_shared_ram_gb == 10.0


@pytest.mark.asyncio
async def test_start_node_public_lan_ignores_different_model_peers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Starting in 'public' offline/LAN mode ignores full-coverage peers running another model."""
    patch_start_node_runner(monkeypatch)
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_ZEROCONF", "false")
    monkeypatch.setenv("SHARDAI_LAN_DISCOVERY_WAIT_SECONDS", "0.0")

    models_dir = tmp_path / "models"
    model_file = _write_synthetic_gguf(models_dir / "qwen2.5-7b.gguf")
    downloader = ModelDownloader(
        cache_dir=tmp_path / "cache",
        models_dir=models_dir,
        catalog_cache_path=tmp_path / "models_cache.json",
    )
    monkeypatch.setattr(downloader, "ensure_model_downloaded", AsyncMock(return_value=model_file))
    monkeypatch.setattr(downloader, "resolve_safe_gguf_path", lambda _m: model_file)
    runtime.model_downloader = downloader

    monkeypatch.setattr(lan_mdns_service, "start_advertising", AsyncMock(return_value=None))
    monkeypatch.setattr(lan_mdns_service, "stop_advertising", AsyncMock(return_value=None))
    monkeypatch.setattr(
        main_module,
        "_scan_all_lan_beacons",
        AsyncMock(
            return_value=[
                {
                    "node_id": "other-model-full-peer",
                    "room_id": "public",
                    "model": "meta-llama/Llama-3.1-8B-Instruct",
                    "ip_address": "192.168.1.30",
                    "p2p_port": 49170,
                    "shard_layer_start": 0,
                    "shard_layer_end": 31,
                    "total_layers": 32,
                    "role": "primary",
                    "ram_gb": 16.0,
                }
            ]
        ),
    )

    try:
        resp = await start_node(
            StartNodeRequest(
                node_id="qwen-starter",
                model_id=str(model_file),
                source_type="local_file",
                network_mode=NetworkMode.LAN,
                room_id="public",
                ram_gb=8,
                shared_ram_gb=8,
                max_ram_mb=8192,
                p2p_listen_port=59210,
                shard_layer_start=0,
                shard_layer_end=31,
                total_layers=32,
            )
        )
        assert resp.network_status == NetworkStatus.OFFLINE_SOLO
        assert runtime.peers == []
    finally:
        if runtime.state != NodeState.STOPPED:
            await main_module.stop_node()


@pytest.mark.asyncio
async def test_start_node_public_online_merges_only_matching_model_lan_peers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Online start in 'public' merges only matching-model LAN peers alongside tracker peers."""
    patch_start_node_runner(monkeypatch)
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")
    monkeypatch.setenv("SHARDAI_ENABLE_ZEROCONF", "false")

    models_dir = tmp_path / "models"
    model_file = _write_synthetic_gguf(models_dir / "Llama-3.1-8B-Instruct.gguf")
    downloader = ModelDownloader(
        cache_dir=tmp_path / "cache",
        models_dir=models_dir,
        catalog_cache_path=tmp_path / "models_cache.json",
    )
    monkeypatch.setattr(downloader, "ensure_model_downloaded", AsyncMock(return_value=model_file))
    runtime.model_downloader = downloader
    monkeypatch.setattr(lan_mdns_service, "start_advertising", AsyncMock(return_value=None))
    monkeypatch.setattr(lan_mdns_service, "stop_advertising", AsyncMock(return_value=None))

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/announce":
            return httpx.Response(
                status_code=200,
                json={
                    "assigned_start_layer": 0,
                    "assigned_end_layer": 15,
                    "role": "primary",
                    "peers": [],
                },
            )
        if request.url.path == "/rooms":
            return httpx.Response(status_code=200, json={"rooms": []})
        if request.url.path.startswith("/peers"):
            return httpx.Response(status_code=200, json={"peers": []})
        if request.url.path == "/nodes/leave":
            return httpx.Response(status_code=200, json={"success": True})
        return httpx.Response(status_code=404)

    runtime.tracker_client = _make_mock_tracker(_handler)
    monkeypatch.setattr(
        main_module,
        "_scan_all_lan_beacons",
        AsyncMock(
            return_value=[
                {
                    "node_id": "lan-llama-match",
                    "room_id": "public",
                    "model": "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct",
                    "ip_address": "192.168.1.40",
                    "p2p_port": 49180,
                    "shard_layer_start": 16,
                    "shard_layer_end": 31,
                    "total_layers": 32,
                    "role": "primary",
                    "ram_gb": 8.0,
                },
                {
                    "node_id": "lan-qwen-foreign",
                    "room_id": "public",
                    "model": "Qwen/Qwen2.5-7B-Instruct",
                    "ip_address": "192.168.1.41",
                    "p2p_port": 49181,
                    "shard_layer_start": 16,
                    "shard_layer_end": 31,
                    "total_layers": 32,
                    "role": "primary",
                    "ram_gb": 12.0,
                },
            ]
        ),
    )

    try:
        resp = await start_node(
            StartNodeRequest(
                node_id="llama-online-node",
                model_id="meta-llama/Llama-3.1-8B-Instruct",
                network_mode=NetworkMode.INTERNET,
                room_id="public",
                ram_gb=4,
                shared_ram_gb=4,
                max_ram_mb=4096,
                p2p_listen_port=59211,
                shard_layer_start=0,
                shard_layer_end=15,
                total_layers=32,
            )
        )
        assert resp.network_status == NetworkStatus.ONLINE
        assert [p.peer_id for p in runtime.peers] == ["lan-llama-match"]
    finally:
        if runtime.state != NodeState.STOPPED:
            await main_module.stop_node()


@pytest.mark.asyncio
async def test_get_available_rooms_keeps_distinct_models_in_public_room_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/available-rooms keys by (room_id, normalized_model) so multiple models in 'public' do not collide."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/rooms":
            return httpx.Response(
                status_code=200,
                json={
                    "rooms": [
                        {
                            "room_id": "public",
                            "model": "meta-llama/Llama-3.1-8B-Instruct",
                            "modality": "text",
                            "nodes_online": 2,
                            "total_shared_ram_gb": 12.0,
                            "is_private": False,
                            "coverage_percent": 100.0,
                            "redundancy_factor": 1,
                        },
                        {
                            "room_id": "public",
                            "model": "Qwen/Qwen2.5-7B-Instruct",
                            "modality": "text",
                            "nodes_online": 1,
                            "total_shared_ram_gb": 6.0,
                            "is_private": False,
                            "coverage_percent": 50.0,
                            "redundancy_factor": 1,
                        },
                    ]
                },
            )
        return httpx.Response(status_code=404)

    runtime.tracker_client = _make_mock_tracker(_handler)

    async def _fake_scan_lan_beacons(
        udp_timeout_seconds: float = 0.25,
        zeroconf_wait_seconds: float = 0.0,
    ) -> list[dict[str, Any]]:
        _ = (udp_timeout_seconds, zeroconf_wait_seconds)
        return [
            {
                "node_id": "lan-only-qwen",
                "room_id": "public",
                "model": "qwen/qwen2.5-7b-instruct",
                "modality": "text",
                "ram_gb": 4.0,
                "is_private": False,
                "p2p_port": 49201,
                "shard_layer_start": 16,
                "shard_layer_end": 31,
                "total_layers": 32,
                "announced_to_cloud": False,
            },
            {
                "node_id": "lan-only-vl-1",
                "room_id": "public",
                "model": "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
                "modality": "vision",
                "ram_gb": 8.0,
                "is_private": False,
                "p2p_port": 49202,
                "shard_layer_start": 0,
                "shard_layer_end": 15,
                "total_layers": 32,
                "announced_to_cloud": False,
            },
            {
                "node_id": "lan-only-vl-2",
                "room_id": "public",
                "model": "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
                "modality": "vision",
                "ram_gb": 8.0,
                "is_private": False,
                "p2p_port": 49203,
                "shard_layer_start": 16,
                "shard_layer_end": 31,
                "total_layers": 32,
                "announced_to_cloud": False,
            },
        ]

    monkeypatch.setattr(main_module, "_scan_all_lan_beacons", _fake_scan_lan_beacons)

    res = client.get("/available-rooms")
    assert res.status_code == 200
    payload = res.json()
    assert len(payload) == 3

    by_model = {item["model"]: item for item in payload}
    assert set(by_model.keys()) == {
        "meta-llama/Llama-3.1-8B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
    }

    llama_room = by_model["meta-llama/Llama-3.1-8B-Instruct"]
    assert llama_room["room_id"] == "public"
    assert llama_room["nodes_online"] == 2
    assert llama_room["total_shared_ram_gb"] == 12.0
    assert llama_room["network_scope"] == "internet"

    qwen_room = by_model["Qwen/Qwen2.5-7B-Instruct"]
    assert qwen_room["room_id"] == "public"
    assert qwen_room["nodes_online"] == 2
    assert qwen_room["total_shared_ram_gb"] == 10.0
    assert qwen_room["network_scope"] == "hybrid"

    vl_room = by_model["Qwen/Qwen2.5-VL-7B-Instruct-GGUF"]
    assert vl_room["room_id"] == "public"
    assert vl_room["nodes_online"] == 2
    assert vl_room["total_shared_ram_gb"] == 16.0
    assert vl_room["network_scope"] == "lan"
    assert vl_room["modality"] == "vision"
    assert vl_room["coverage_percent"] == 100.0
