"""Unit and lifecycle tests for Issue #105: LAN peer IP merge across Cloud/heartbeats and loopback parity."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
import time
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

import main as main_module
from main import LocalNodeRuntime, runtime, start_node, stop_node
from p2p.transport import current_tcp_peer_ip
from shard_engine.schemas import (
    NetworkMode,
    NetworkStatus,
    NodeState,
    PeerNodeInfo,
    PeerRole,
    StartNodeRequest,
)
from shard_engine.tracker_client import SignalingTrackerClient
from tests._mock_runner import patch_start_node_runner


@pytest.fixture(autouse=True)
async def _clean_runtime_around_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[None]:
    """Reset shared `runtime` state cleanly before and after each test."""
    original_tracker = runtime.tracker_client
    monkeypatch.delenv("SHARDAI_P2P_BIND_HOST", raising=False)
    monkeypatch.delenv("SHARDAI_HEARTBEAT_INTERVAL_SECONDS", raising=False)
    monkeypatch.setenv("SHARDAI_LAN_DISCOVERY_WAIT_SECONDS", "0.0")
    await stop_node()
    runtime._last_lan_peers = []
    runtime.public_ip = None
    runtime.last_tracker_reachable = None
    yield
    await stop_node()
    runtime.tracker_client = original_tracker
    runtime._last_lan_peers = []
    runtime.public_ip = None
    runtime.last_tracker_reachable = None


def _make_mock_tracker(handler: Any) -> SignalingTrackerClient:
    return SignalingTrackerClient(
        base_url="https://mock.tracker.local",
        timeout_seconds=2.0,
        connect_timeout_seconds=1.0,
        max_retries=1,
        base_backoff_seconds=0.01,
        transport=httpx.MockTransport(handler),
    )


def _enable_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")


def test_merge_cloud_and_lan_peers_prefers_sibling_lan_ip_and_keeps_cloud_metadata() -> None:
    """Same-NAT Cloud + LAN merge uses sibling's LAN IP/port while preserving Cloud shard/QUIC metadata."""
    node = LocalNodeRuntime()
    node.state = NodeState.RUNNING
    node.public_ip = "203.0.113.50"

    cloud_sibling = PeerNodeInfo(
        peer_id="sibling-1",
        ip_address="203.0.113.50",
        port=49153,
        shard_layer_start=16,
        shard_layer_end=31,
        role=PeerRole.BACKUP,
        available_vram_mb=8192,
        available_ram_gb=16.0,
        room_id="nat-room",
        p2p_endpoint_id="ep-sibling-1",
        p2p_ticket="ticket-sibling-1",
    )
    cloud_wan_peer = PeerNodeInfo(
        peer_id="wan-peer-3",
        ip_address="8.8.8.8",
        port=49400,
        shard_layer_start=8,
        shard_layer_end=15,
        role=PeerRole.PRIMARY,
        room_id="nat-room",
        p2p_endpoint_id="ep-wan-3",
        p2p_ticket="ticket-wan-3",
    )
    lan_sibling = PeerNodeInfo(
        peer_id="sibling-1",
        ip_address="192.168.1.42",
        port=49200,
        shard_layer_start=0,
        shard_layer_end=31,
        role=PeerRole.PRIMARY,
        available_ram_gb=16.0,
        room_id="nat-room",
    )
    lan_only_peer = PeerNodeInfo(
        peer_id="lan-only-2",
        ip_address="192.168.1.99",
        port=49300,
        shard_layer_start=8,
        shard_layer_end=15,
        role=PeerRole.PRIMARY,
        room_id="nat-room",
    )

    merged = node._merge_cloud_and_lan_peers(
        [cloud_sibling, cloud_wan_peer],
        [lan_sibling, lan_only_peer],
    )
    assert [p.peer_id for p in merged] == ["sibling-1", "wan-peer-3", "lan-only-2"]

    merged_sibling = merged[0]
    assert merged_sibling.ip_address == "192.168.1.42"
    assert merged_sibling.port == 49200
    assert merged_sibling.shard_layer_start == 16
    assert merged_sibling.shard_layer_end == 31
    assert merged_sibling.role == PeerRole.BACKUP
    assert merged_sibling.p2p_endpoint_id == "ep-sibling-1"
    assert merged_sibling.p2p_ticket == "ticket-sibling-1"
    assert merged_sibling.available_vram_mb == 8192
    assert merged_sibling.available_ram_gb == 16.0

    assert merged[1].ip_address == "8.8.8.8"
    assert merged[1].port == 49400
    assert merged[2].ip_address == "192.168.1.99"
    assert merged[2].port == 49300

    node.peers = merged
    assert node._is_authorized_tcp_peer_ip("192.168.1.42") is True
    assert node._is_authorized_tcp_peer_ip("192.168.1.99") is True
    assert node._is_authorized_tcp_peer_ip("203.0.113.50") is False


def test_merge_cloud_and_lan_peers_validates_lan_ips_and_wan_fallback() -> None:
    """Invalid/unspecified/multicast/link-local LAN IPs never clobber Cloud endpoints."""
    node = LocalNodeRuntime()
    node.public_ip = "203.0.113.50"

    cloud_peers = [
        PeerNodeInfo(
            peer_id="p-unspec",
            ip_address="203.0.113.50",
            port=49152,
            shard_layer_start=0,
            shard_layer_end=7,
        ),
        PeerNodeInfo(
            peer_id="p-mcast",
            ip_address="203.0.113.50",
            port=49153,
            shard_layer_start=8,
            shard_layer_end=15,
        ),
        PeerNodeInfo(
            peer_id="p-linklocal",
            ip_address="203.0.113.50",
            port=49154,
            shard_layer_start=16,
            shard_layer_end=23,
        ),
        PeerNodeInfo(
            peer_id="p-already-priv",
            ip_address="192.168.1.55",
            port=49155,
            shard_layer_start=24,
            shard_layer_end=27,
        ),
        PeerNodeInfo(
            peer_id="p-v6-local",
            ip_address="203.0.113.50",
            port=49156,
            shard_layer_start=28,
            shard_layer_end=31,
        ),
    ]
    lan_peers = [
        PeerNodeInfo(
            peer_id="p-unspec",
            ip_address="0.0.0.0",
            port=50001,
            shard_layer_start=0,
            shard_layer_end=7,
        ),
        PeerNodeInfo(
            peer_id="p-mcast",
            ip_address="224.0.0.1",
            port=50002,
            shard_layer_start=8,
            shard_layer_end=15,
        ),
        PeerNodeInfo(
            peer_id="p-linklocal",
            ip_address="fe80::1",
            port=50003,
            shard_layer_start=16,
            shard_layer_end=23,
        ),
        PeerNodeInfo(
            peer_id="p-already-priv",
            ip_address="8.8.8.8",
            port=50004,
            shard_layer_start=24,
            shard_layer_end=27,
        ),
        PeerNodeInfo(
            peer_id="p-v6-local",
            ip_address="2402:800::2",
            port=50005,
            shard_layer_start=28,
            shard_layer_end=31,
        ),
    ]

    merged = node._merge_cloud_and_lan_peers(cloud_peers, lan_peers)
    by_id = {p.peer_id: p for p in merged}

    assert by_id["p-unspec"].ip_address == "203.0.113.50"
    assert by_id["p-unspec"].port == 49152
    assert by_id["p-mcast"].ip_address == "203.0.113.50"
    assert by_id["p-mcast"].port == 49153
    assert by_id["p-linklocal"].ip_address == "203.0.113.50"
    assert by_id["p-linklocal"].port == 49154
    assert by_id["p-already-priv"].ip_address == "192.168.1.55"
    assert by_id["p-already-priv"].port == 49155
    # Cloud peer matching self.public_ip adopts distinct valid LAN peer IP
    assert by_id["p-v6-local"].ip_address == "2402:800::2"
    assert by_id["p-v6-local"].port == 50005


@pytest.mark.asyncio
async def test_tracker_heartbeats_and_refresh_preserve_lan_ips_and_hybrid_peers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tracker heartbeats and coverage refreshes keep sibling LAN IPs and hybrid LAN-only peers."""
    _enable_tracker(monkeypatch)
    lan_only_present = True

    async def _fake_scan_lan_beacons(
        udp_timeout_seconds: float = 0.2,
        zeroconf_wait_seconds: float = 0.0,
    ) -> list[dict[str, Any]]:
        _ = (udp_timeout_seconds, zeroconf_wait_seconds)
        beacons: list[dict[str, Any]] = [
            {
                "node_id": "sibling-1",
                "room_id": "nat-hybrid-room",
                "model": "meta-llama/Llama-3.1-8B-Instruct",
                "ip_address": "192.168.1.42",
                "p2p_port": 49200,
                "shard_layer_start": 0,
                "shard_layer_end": 31,
                "role": "primary",
            }
        ]
        if lan_only_present:
            beacons.append(
                {
                    "node_id": "lan-only-2",
                    "room_id": "nat-hybrid-room",
                    "model": "meta-llama/Llama-3.1-8B-Instruct",
                    "ip_address": "192.168.1.99",
                    "p2p_port": 49300,
                    "shard_layer_start": 24,
                    "shard_layer_end": 31,
                    "role": "backup",
                }
            )
        return beacons

    monkeypatch.setattr(main_module, "_scan_all_lan_beacons", _fake_scan_lan_beacons)

    cloud_peer_payload = {
        "node_id": "sibling-1",
        "ip": "203.0.113.50",
        "port": 49153,
        "assigned_start_layer": 16,
        "assigned_end_layer": 31,
        "role": "backup",
        "p2p_endpoint_id": "ep-sibling-1",
        "p2p_ticket": "ticket-sibling-1",
    }

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/announce":
            return httpx.Response(
                status_code=200,
                json={
                    "assigned_start_layer": 0,
                    "assigned_end_layer": 15,
                    "role": "primary",
                    "observed_ip": "203.0.113.50",
                    "peers": [cloud_peer_payload],
                },
            )
        if request.method == "GET" and request.url.path == "/rooms":
            return httpx.Response(
                status_code=200,
                json={
                    "rooms": [
                        {
                            "room_id": "nat-hybrid-room",
                            "model": "meta-llama/Llama-3.1-8B-Instruct",
                            "nodes_online": 2,
                            "total_shared_ram_gb": 16.0,
                            "is_private": False,
                            "coverage_percent": 100.0,
                            "redundancy_factor": 1,
                        }
                    ]
                },
            )
        if request.method == "GET" and request.url.path.startswith("/peers"):
            return httpx.Response(
                status_code=200,
                json={"peers": [cloud_peer_payload]},
            )
        return httpx.Response(status_code=404)

    runtime.tracker_client = _make_mock_tracker(_handler)
    runtime.state = NodeState.RUNNING
    runtime.network_status = NetworkStatus.ONLINE
    runtime.network_mode = NetworkMode.INTERNET
    runtime.node_id = "node-a"
    runtime.model_id = "meta-llama/Llama-3.1-8B-Instruct"
    runtime.room_id = "nat-hybrid-room"
    runtime.p2p_listen_port = 49152
    runtime.shard_layer_start = 0
    runtime.shard_layer_end = 15
    runtime.total_layers = 32
    runtime.n_layers = 16
    runtime._active_start_request = StartNodeRequest(
        node_id="node-a",
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        network_mode=NetworkMode.INTERNET,
        room_id="nat-hybrid-room",
        ram_gb=8,
        shared_ram_gb=8,
        max_ram_mb=8192,
        p2p_listen_port=49152,
        shard_layer_start=0,
        shard_layer_end=15,
        total_layers=32,
    )

    # First refresh populates both Cloud + LAN peers and caches _last_lan_peers
    await runtime.refresh_room_coverage()
    assert [p.peer_id for p in runtime.peers] == ["sibling-1", "lan-only-2"]
    assert runtime.peers[0].ip_address == "192.168.1.42"
    assert runtime.peers[0].port == 49200
    assert runtime.peers[0].role == PeerRole.BACKUP
    assert runtime.peers[0].p2p_endpoint_id == "ep-sibling-1"
    assert runtime.peers[0].p2p_ticket == "ticket-sibling-1"
    assert runtime._is_authorized_tcp_peer_ip("192.168.1.42") is True
    assert runtime._is_authorized_tcp_peer_ip("192.168.1.99") is True

    # Forced heartbeat must NOT overwrite sibling's LAN IP or drop lan-only-2
    assert await runtime.maybe_send_tracker_heartbeat(force=True) is True
    assert [p.peer_id for p in runtime.peers] == ["sibling-1", "lan-only-2"]
    assert runtime.peers[0].ip_address == "192.168.1.42"
    assert runtime.peers[0].port == 49200
    assert runtime.peers[0].p2p_endpoint_id == "ep-sibling-1"

    # When lan-only-2 departs LAN, refresh drops it while preserving sibling's LAN IP
    lan_only_present = False
    runtime._last_heartbeat_at = time.monotonic()
    await runtime.refresh_room_coverage()
    assert [p.peer_id for p in runtime.peers] == ["sibling-1"]
    assert runtime.peers[0].ip_address == "192.168.1.42"
    assert runtime.peers[0].port == 49200
    assert [p.peer_id for p in runtime._last_lan_peers] == ["sibling-1"]


@pytest.mark.asyncio
async def test_start_node_merges_cloud_and_lan_peers_and_stop_resets_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`start_node` merges initial Cloud+LAN peers and `stop_node` clears `_last_lan_peers`."""
    _enable_tracker(monkeypatch)
    fake_model = tmp_path / "mock-model.gguf"
    fake_model.write_bytes(b"GGUF" + b"\x00" * 4096)

    monkeypatch.setattr(
        runtime.model_downloader,
        "ensure_model_downloaded",
        AsyncMock(return_value=fake_model),
    )
    monkeypatch.setattr(
        main_module.lan_mdns_service,
        "start_advertising",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        main_module.lan_mdns_service,
        "stop_advertising",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        main_module.zeroconf_discovery,
        "start_advertising",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        main_module.zeroconf_discovery,
        "stop_advertising",
        AsyncMock(return_value=None),
    )
    patch_start_node_runner(monkeypatch)

    lan_beacons = [
        {
            "node_id": "sibling-1",
            "room_id": "start-merge-room",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ip_address": "192.168.1.42",
            "p2p_port": 49200,
            "shard_layer_start": 0,
            "shard_layer_end": 31,
            "role": "primary",
        },
        {
            "node_id": "lan-only-2",
            "room_id": "start-merge-room",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ip_address": "192.168.1.99",
            "p2p_port": 49300,
            "shard_layer_start": 24,
            "shard_layer_end": 31,
            "role": "backup",
        },
    ]
    monkeypatch.setattr(
        main_module,
        "_scan_all_lan_beacons",
        AsyncMock(return_value=lan_beacons),
    )

    cloud_peer_payload = {
        "node_id": "sibling-1",
        "ip": "203.0.113.50",
        "port": 49153,
        "assigned_start_layer": 16,
        "assigned_end_layer": 31,
        "role": "backup",
        "p2p_endpoint_id": "ep-sibling-1",
        "p2p_ticket": "ticket-sibling-1",
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/announce":
            return httpx.Response(
                status_code=200,
                json={
                    "assigned_start_layer": 0,
                    "assigned_end_layer": 15,
                    "role": "primary",
                    "observed_ip": "203.0.113.50",
                    "peers": [cloud_peer_payload],
                },
            )
        if request.method == "GET" and request.url.path == "/rooms":
            return httpx.Response(status_code=200, json={"rooms": []})
        if request.method == "GET" and request.url.path.startswith("/peers"):
            return httpx.Response(
                status_code=200,
                json={"peers": [cloud_peer_payload]},
            )
        if request.method == "POST" and request.url.path == "/nodes/leave":
            return httpx.Response(status_code=200, json={"ok": True})
        return httpx.Response(status_code=404)

    runtime.tracker_client = _make_mock_tracker(_handler)

    resp = await start_node(
        StartNodeRequest(
            node_id="node-a",
            model_id="meta-llama/Llama-3.1-8B-Instruct",
            network_mode=NetworkMode.INTERNET,
            room_id="start-merge-room",
            ram_gb=8,
            shared_ram_gb=8,
            max_ram_mb=8192,
            p2p_listen_port=49410,
            shard_layer_start=0,
            shard_layer_end=15,
            total_layers=32,
        )
    )
    assert resp.state == NodeState.RUNNING
    assert [p.peer_id for p in runtime.peers] == ["sibling-1", "lan-only-2"]
    assert runtime.peers[0].ip_address == "192.168.1.42"
    assert runtime.peers[0].port == 49200
    assert runtime.peers[0].p2p_endpoint_id == "ep-sibling-1"
    assert [p.peer_id for p in runtime._last_lan_peers] == ["sibling-1", "lan-only-2"]

    await stop_node()
    assert runtime.peers == []
    assert runtime._last_lan_peers == []


@pytest.mark.parametrize(
    ("registered_ip", "incoming_tcp_ip", "frame_ip"),
    [
        ("127.0.0.1", "::1", "::1"),
        ("127.0.0.1", "::1", "127.0.0.1"),
        ("::1", "127.0.0.1", "127.0.0.1"),
        ("::1", "127.0.0.1", "::1"),
        ("127.0.0.1", "::ffff:127.0.0.1", "::1"),
    ],
)
def test_dual_stack_loopback_parity_across_tcp_endpoint_and_origin_auth(
    registered_ip: str,
    incoming_tcp_ip: str,
    frame_ip: str,
) -> None:
    """Dual-stack loopback (`127.0.0.1` <-> `::1`) passes TCP IP, endpoint, and origin checks."""
    node = LocalNodeRuntime()
    node.state = NodeState.RUNNING
    node.shard_layer_start = 16
    node.shard_layer_end = 31
    node.total_layers = 32
    node.peers = [
        PeerNodeInfo(
            peer_id="head-loop",
            ip_address=registered_ip,
            port=49152,
            shard_layer_start=0,
            shard_layer_end=15,
            role=PeerRole.PRIMARY,
        )
    ]

    assert node._is_authorized_tcp_peer_ip(incoming_tcp_ip) is True
    assert node._matches_peer_endpoint(node.peers, frame_ip, 49152) is True
    assert node._matches_peer_endpoint(node.peers, frame_ip, 49999) is False

    tok = current_tcp_peer_ip.set(incoming_tcp_ip)
    try:
        assert node._is_authorized_peer_endpoint(frame_ip, 49152) is True
        assert (
            node._is_authorized_peer_endpoint(
                frame_ip, 49152, requester_peer_id="head-loop"
            )
            is True
        )
        assert (
            node._is_authorized_peer_endpoint(
                frame_ip, 49999, requester_peer_id="head-loop"
            )
            is False
        )
        assert (
            node._is_authorized_peer_endpoint(
                frame_ip, 49152, requester_peer_id="wrong-peer"
            )
            is False
        )

        assert node._is_authorized_activation_origin(frame_ip, 49152) is True
        assert (
            node._is_authorized_activation_origin(
                frame_ip, 49152, origin_peer_id="head-loop"
            )
            is True
        )
        assert node._is_authorized_activation_origin(frame_ip, 49999) is False
    finally:
        current_tcp_peer_ip.reset(tok)

    # Non-loopback unknown TCP sender must still be rejected even with loopback frame_ip
    bad_tok = current_tcp_peer_ip.set("198.51.100.77")
    try:
        assert (
            node._is_authorized_peer_endpoint(
                frame_ip, 49152, requester_peer_id="head-loop"
            )
            is False
        )
        assert (
            node._is_authorized_activation_origin(
                frame_ip, 49152, origin_peer_id="head-loop"
            )
            is False
        )
    finally:
        current_tcp_peer_ip.reset(bad_tok)


def test_loopback_parity_does_not_authorize_non_loopback_peers() -> None:
    """Loopback incoming IP must never match or authorize non-loopback LAN/WAN peers."""
    node = LocalNodeRuntime()
    node.state = NodeState.RUNNING
    node.peers = [
        PeerNodeInfo(
            peer_id="lan-peer",
            ip_address="192.168.1.42",
            port=49152,
            shard_layer_start=0,
            shard_layer_end=15,
            role=PeerRole.PRIMARY,
        )
    ]

    assert node._is_authorized_tcp_peer_ip("::1") is False
    assert node._is_authorized_tcp_peer_ip("127.0.0.1") is False
    assert node._matches_peer_endpoint(node.peers, "::1", 49152) is False

    tok = current_tcp_peer_ip.set("::1")
    try:
        assert node._is_authorized_peer_endpoint("192.168.1.42", 49152) is False
        assert node._is_authorized_activation_origin("192.168.1.42", 49152) is False
    finally:
        current_tcp_peer_ip.reset(tok)
