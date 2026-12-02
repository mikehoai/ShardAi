"""Unit and lifecycle tests for Issue #112: private-room LAN beacon HMAC auth and WAN spoof guard."""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
from pathlib import Path
import socket
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

import main as main_module
from main import LocalNodeRuntime, _lan_peers_for_room, runtime, start_node, stop_node
import p2p.discovery as discovery_module
from p2p.discovery import ZeroconfLanDiscovery, _beacon_to_txt
import p2p.mdns_discovery as mdns_discovery_module
from p2p.mdns_discovery import (
    PROBE_MAGIC,
    LanMdnsService,
    LanRoomBeacon,
    _MdnsResponderProtocol,
    build_lan_beacon_auth_tokens_by_ip,
    compute_lan_beacon_auth_token,
    verify_lan_beacon_auth_token,
)
from shard_engine.schemas import (
    NetworkMode,
    NetworkStatus,
    NodeState,
    PeerNodeInfo,
    PeerRole,
    StartNodeRequest,
)
from shard_engine.tracker_client import SignalingTrackerClient, hash_room_key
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


def test_compute_and_verify_lan_beacon_auth_token_binds_fields_and_rejects_tampering() -> None:
    """HMAC auth tokens verify with matching `room_key_hash` and reject tampering or bad keys."""
    key_hash = hash_room_key("super-secret-room-key")
    other_hash = hash_room_key("wrong-room-key")
    assert key_hash is not None
    assert other_hash is not None

    token = compute_lan_beacon_auth_token(
        key_hash,
        room_id="priv-room",
        node_id="peer-1",
        model="meta-llama/Llama-3.1-8B-Instruct",
        p2p_port=49152,
        shard_layer_start=0,
        shard_layer_end=15,
        ip_address="192.168.1.10",
    )
    assert isinstance(token, str) and len(token) == 64
    assert token != key_hash

    valid_beacon: dict[str, Any] = {
        "node_id": "peer-1",
        "room_id": "priv-room",
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "ip_address": "192.168.1.10",
        "p2p_port": 49152,
        "shard_layer_start": 0,
        "shard_layer_end": 15,
        "is_private": True,
        "room_auth_token": token,
    }
    assert verify_lan_beacon_auth_token(valid_beacon, key_hash) is True
    assert verify_lan_beacon_auth_token({**valid_beacon, "ip_address": "::ffff:192.168.1.10"}, key_hash) is True
    assert verify_lan_beacon_auth_token(valid_beacon, other_hash) is False
    assert verify_lan_beacon_auth_token(valid_beacon, "") is False

    for field, tampered_val in (
        ("room_id", "other-room"),
        ("node_id", "forged-peer"),
        ("model", "other/model"),
        ("ip_address", "192.168.1.99"),
        ("ip_address", ""),
        ("ip_address", "not-an-ip"),
        ("ip_address", None),
        ("p2p_port", 49999),
        ("shard_layer_start", 1),
        ("shard_layer_end", 31),
        ("room_auth_token", "0" * 64),
        ("room_auth_token", None),
        ("p2p_port", True),
    ):
        tampered = dict(valid_beacon)
        tampered[field] = tampered_val
        assert verify_lan_beacon_auth_token(tampered, key_hash) is False

    missing_token = dict(valid_beacon)
    missing_token.pop("room_auth_token")
    assert verify_lan_beacon_auth_token(missing_token, key_hash) is False

    missing_ip = dict(valid_beacon)
    missing_ip.pop("ip_address")
    assert verify_lan_beacon_auth_token(missing_ip, key_hash) is False

    v6_token = compute_lan_beacon_auth_token(
        key_hash,
        room_id="priv-room",
        node_id="peer-1",
        model="meta-llama/Llama-3.1-8B-Instruct",
        p2p_port=49152,
        shard_layer_start=0,
        shard_layer_end=15,
        ip_address="fe80::1%en0",
    )
    assert verify_lan_beacon_auth_token(
        {**valid_beacon, "ip_address": "[fe80::0:1%eth1]", "room_auth_token": v6_token},
        key_hash,
    ) is True

    with pytest.raises(ValueError):
        compute_lan_beacon_auth_token(
            "   ",
            room_id="priv-room",
            node_id="peer-1",
            model="meta-llama/Llama-3.1-8B-Instruct",
            p2p_port=49152,
            shard_layer_start=0,
            shard_layer_end=15,
            ip_address="192.168.1.10",
        )

    with pytest.raises(ValueError):
        compute_lan_beacon_auth_token(
            key_hash,
            room_id="priv-room",
            node_id="peer-1",
            model="meta-llama/Llama-3.1-8B-Instruct",
            p2p_port=49152,
            shard_layer_start=0,
            shard_layer_end=15,
            ip_address="not-an-ip",
        )


@pytest.mark.asyncio
async def test_lan_beacon_udp_and_zeroconf_round_trip_room_auth_token_without_exposing_key_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UDP JSON and Zeroconf TXT round-trip `room_auth_token` without ever leaking `room_key_hash`."""
    key_hash = hash_room_key("lan-secret-123")
    assert key_hash is not None
    tokens_by_ip = build_lan_beacon_auth_tokens_by_ip(
        key_hash,
        room_id="priv-lan",
        node_id="priv-node-1",
        model="meta-llama/Llama-3.1-8B-Instruct",
        p2p_port=49170,
        shard_layer_start=0,
        shard_layer_end=15,
        ip_addresses=["127.0.0.1", "192.168.1.77"],
    )
    token = tokens_by_ip["192.168.1.77"]
    loopback_token = tokens_by_ip["127.0.0.1"]
    private_beacon = LanRoomBeacon(
        node_id="priv-node-1",
        room_id="priv-lan",
        model="meta-llama/Llama-3.1-8B-Instruct",
        ram_gb=8.0,
        is_private=True,
        is_unlisted=False,
        p2p_port=49170,
        shard_layer_start=0,
        shard_layer_end=15,
        total_layers=32,
        role="primary",
        room_auth_token=token,
        room_auth_tokens_by_ip=tokens_by_ip,
    )

    # 1. UDP responder payload
    sent_packets: list[tuple[bytes, tuple[str, int]]] = []

    class _FakeTransport:
        def sendto(self, data: bytes, addr: tuple[str, int]) -> None:
            sent_packets.append((data, addr))

    protocol = _MdnsResponderProtocol(private_beacon)
    protocol.connection_made(_FakeTransport())  # type: ignore[arg-type]
    protocol.datagram_received(PROBE_MAGIC, ("192.168.1.50", 54321))
    assert len(sent_packets) == 1
    raw_udp = sent_packets[0][0].decode("utf-8")
    assert key_hash not in raw_udp
    assert "room_key" not in raw_udp
    assert "room_auth_tokens_by_ip" not in raw_udp
    decoded_udp = json.loads(raw_udp)
    assert decoded_udp["room_auth_token"] == token
    assert verify_lan_beacon_auth_token({**decoded_udp, "ip_address": "192.168.1.77"}, key_hash) is True

    # 2. Local active beacon scan in LanMdnsService
    svc = LanMdnsService()
    svc._active_beacon = private_beacon
    monkeypatch.setattr("p2p.mdns_discovery._list_local_ipv4_addresses", lambda: [])
    scanned = await svc.scan_lan_rooms(timeout_seconds=0.01)
    assert len(scanned) == 1
    assert scanned[0]["ip_address"] == "127.0.0.1"
    assert scanned[0]["room_auth_token"] == loopback_token
    assert "room_key_hash" not in scanned[0]
    assert verify_lan_beacon_auth_token(scanned[0], key_hash) is True

    # 3. Zeroconf TXT serialization and parsing
    txt = _beacon_to_txt(private_beacon)
    assert txt["room_auth_token"] == token
    assert key_hash not in json.dumps(txt)
    assert "room_key_hash" not in txt

    public_beacon = LanRoomBeacon(
        node_id="pub-node-1",
        room_id="public",
        model="meta-llama/Llama-3.1-8B-Instruct",
        ram_gb=8.0,
        is_private=False,
        is_unlisted=False,
        p2p_port=49171,
    )
    assert "room_auth_token" not in _beacon_to_txt(public_beacon)

    class _FakeAsyncServiceInfo:
        def __init__(self, service_type: str, name: str) -> None:
            self.service_type = service_type
            self.name = name
            self.port = 49170
            self.properties = {
                k.encode("utf-8"): v.encode("utf-8") for k, v in txt.items()
            }

        async def async_request(self, _zc: Any, _timeout_ms: int) -> bool:
            return True

        def parsed_addresses(self, _ip_version: Any = None) -> list[str]:
            return ["192.168.1.77"]

    monkeypatch.setattr(discovery_module, "_AsyncServiceInfo", _FakeAsyncServiceInfo)
    zc = ZeroconfLanDiscovery()
    await zc._resolve_service(None, "_shardai._tcp.local.", "priv-node-1._shardai._tcp.local.")  # type: ignore[arg-type]
    resolved = zc._peers["priv-node-1._shardai._tcp.local."]
    assert resolved["room_auth_token"] == token
    assert "room_key_hash" not in resolved
    assert verify_lan_beacon_auth_token(resolved, key_hash) is True


def test_lan_peers_for_room_enforces_private_hmac_auth() -> None:
    """`_lan_peers_for_room` rejects unauthenticated beacons in private rooms and accepts valid HMAC."""
    key_hash = hash_room_key("team-room-secret")
    assert key_hash is not None
    valid_token = compute_lan_beacon_auth_token(
        key_hash,
        room_id="team-priv",
        node_id="auth-peer",
        model="meta-llama/Llama-3.1-8B-Instruct",
        p2p_port=49200,
        shard_layer_start=16,
        shard_layer_end=31,
        ip_address="192.168.1.62",
    )
    beacons: list[dict[str, Any]] = [
        {
            "node_id": "unauth-peer",
            "room_id": "team-priv",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ip_address": "192.168.1.60",
            "p2p_port": 49201,
            "shard_layer_start": 16,
            "shard_layer_end": 31,
            "is_private": False,
        },
        {
            "node_id": "forged-hmac-peer",
            "room_id": "team-priv",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ip_address": "192.168.1.61",
            "p2p_port": 49202,
            "shard_layer_start": 16,
            "shard_layer_end": 31,
            "is_private": True,
            "room_auth_token": "f" * 64,
        },
        {
            "node_id": "auth-peer",
            "room_id": "team-priv",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ip_address": "192.168.1.62",
            "p2p_port": 49200,
            "shard_layer_start": 16,
            "shard_layer_end": 31,
            "is_private": True,
            "room_auth_token": valid_token,
        },
    ]

    # Private room with missing or empty room_key_hash admits zero peers
    assert (
        _lan_peers_for_room(
            beacons,
            room_id="team-priv",
            self_node_id="self-node",
            total_layers=32,
            model_id="meta-llama/Llama-3.1-8B-Instruct",
            is_private=True,
            room_key_hash=None,
        )
        == []
    )
    assert (
        _lan_peers_for_room(
            beacons,
            room_id="team-priv",
            self_node_id="self-node",
            total_layers=32,
            model_id="meta-llama/Llama-3.1-8B-Instruct",
            is_private=True,
            room_key_hash="   ",
        )
        == []
    )

    # Private room with matching room_key_hash admits only the valid HMAC peer
    peers = _lan_peers_for_room(
        beacons,
        room_id="team-priv",
        self_node_id="self-node",
        total_layers=32,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        is_private=True,
        room_key_hash=key_hash,
    )
    assert [p.peer_id for p in peers] == ["auth-peer"]
    assert peers[0].ip_address == "192.168.1.62"

    # Unauthenticated caller (is_private=False, room_key_hash=None) must not admit is_private=True beacons
    public_view = _lan_peers_for_room(
        [beacons[2]],
        room_id="team-priv",
        self_node_id="self-node",
        total_layers=32,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        is_private=False,
        room_key_hash=None,
    )
    assert public_view == []


@pytest.mark.asyncio
async def test_private_room_startup_refresh_and_transient_fallback_reject_unauth_lan_beacons(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Private-room startup, `refresh_room_coverage`, and tracker fallback admit only HMAC-authed LAN peers."""
    _enable_tracker(monkeypatch)
    fake_model = tmp_path / "mock-model.gguf"
    fake_model.write_bytes(b"GGUF" + b"\x00" * 4096)

    monkeypatch.setattr(
        runtime.model_downloader,
        "ensure_model_downloaded",
        AsyncMock(return_value=fake_model),
    )
    advertised_beacons: list[LanRoomBeacon] = []

    async def _capture_advertise(beacon: LanRoomBeacon) -> None:
        advertised_beacons.append(beacon)

    monkeypatch.setattr(main_module.lan_mdns_service, "start_advertising", _capture_advertise)
    monkeypatch.setattr(
        main_module.lan_mdns_service,
        "stop_advertising",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        main_module.zeroconf_discovery,
        "start_advertising",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        main_module.zeroconf_discovery,
        "stop_advertising",
        AsyncMock(return_value=None),
    )
    patch_start_node_runner(monkeypatch)

    secret = "private-cluster-passphrase"
    key_hash = hash_room_key(secret)
    assert key_hash is not None
    valid_token = compute_lan_beacon_auth_token(
        key_hash,
        room_id="vault-room",
        node_id="trusted-lan-sibling",
        model="meta-llama/Llama-3.1-8B-Instruct",
        p2p_port=49250,
        shard_layer_start=16,
        shard_layer_end=31,
        ip_address="192.168.1.42",
    )

    lan_beacons: list[dict[str, Any]] = [
        {
            "node_id": "rogue-unauth-lan",
            "room_id": "vault-room",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ip_address": "192.168.1.99",
            "p2p_port": 49251,
            "shard_layer_start": 16,
            "shard_layer_end": 31,
            "is_private": True,
        },
        {
            "node_id": "rogue-bad-hmac",
            "room_id": "vault-room",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ip_address": "192.168.1.98",
            "p2p_port": 49252,
            "shard_layer_start": 16,
            "shard_layer_end": 31,
            "is_private": True,
            "room_auth_token": "deadbeef" * 8,
        },
        {
            "node_id": "trusted-lan-sibling",
            "room_id": "vault-room",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ip_address": "192.168.1.42",
            "p2p_port": 49250,
            "shard_layer_start": 16,
            "shard_layer_end": 31,
            "is_private": True,
            "room_auth_token": valid_token,
        },
    ]
    monkeypatch.setattr(
        main_module,
        "_scan_all_lan_beacons",
        AsyncMock(side_effect=lambda **_kwargs: list(lan_beacons)),
    )

    # 1. Offline/LAN startup path
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "false")
    offline_resp = await start_node(
        StartNodeRequest(
            node_id="vault-head",
            model_id="meta-llama/Llama-3.1-8B-Instruct",
            network_mode=NetworkMode.LAN,
            room_id="vault-room",
            room_key=secret,
            ram_gb=8,
            shared_ram_gb=8,
            max_ram_mb=8192,
            p2p_listen_port=49410,
            shard_layer_start=0,
            shard_layer_end=15,
            total_layers=32,
        )
    )
    assert offline_resp.state == NodeState.RUNNING
    assert [p.peer_id for p in runtime.peers] == ["trusted-lan-sibling"]
    assert advertised_beacons
    assert advertised_beacons[-1].room_auth_token is not None
    assert advertised_beacons[-1].room_auth_token != key_hash
    assert advertised_beacons[-1].room_auth_tokens_by_ip is not None
    assert "127.0.0.1" in advertised_beacons[-1].room_auth_tokens_by_ip
    await stop_node()

    # 2. Online startup + refresh_room_coverage + transient tracker error + offline fallback
    _enable_tracker(monkeypatch)
    tracker_mode = "online"

    def _handler(request: httpx.Request) -> httpx.Response:
        if tracker_mode == "offline":
            raise httpx.ConnectError("tracker unreachable", request=request)
        if request.method == "POST" and request.url.path == "/announce":
            return httpx.Response(
                status_code=200,
                json={
                    "assigned_start_layer": 0,
                    "assigned_end_layer": 15,
                    "role": "primary",
                    "observed_ip": "203.0.113.50",
                    "peers": [],
                },
            )
        if request.method == "GET" and request.url.path == "/rooms":
            return httpx.Response(status_code=200, json={"rooms": []})
        if request.method == "GET" and request.url.path.startswith("/peers"):
            if tracker_mode == "peers_transient_error":
                return httpx.Response(status_code=503, json={"detail": "transient"})
            return httpx.Response(status_code=200, json={"peers": []})
        if request.method == "POST" and request.url.path == "/nodes/leave":
            return httpx.Response(status_code=200, json={"ok": True})
        return httpx.Response(status_code=404)

    runtime.tracker_client = _make_mock_tracker(_handler)
    online_resp = await start_node(
        StartNodeRequest(
            node_id="vault-head",
            model_id="meta-llama/Llama-3.1-8B-Instruct",
            network_mode=NetworkMode.INTERNET,
            room_id="vault-room",
            room_key=secret,
            ram_gb=8,
            shared_ram_gb=8,
            max_ram_mb=8192,
            p2p_listen_port=49411,
            shard_layer_start=0,
            shard_layer_end=15,
            total_layers=32,
        )
    )
    assert online_resp.state == NodeState.RUNNING
    assert [p.peer_id for p in runtime.peers] == ["trusted-lan-sibling"]

    # Transient GET /peers failure while /rooms succeeds
    tracker_mode = "peers_transient_error"
    await runtime.refresh_room_coverage()
    assert [p.peer_id for p in runtime.peers] == ["trusted-lan-sibling"]

    # Full tracker unreachable fallback to LAN_ONLY
    tracker_mode = "offline"
    await runtime.refresh_room_coverage()
    assert runtime.network_status == NetworkStatus.LAN_ONLY
    assert [p.peer_id for p in runtime.peers] == ["trusted-lan-sibling"]

    # Tracker recovery transitions LAN_ONLY -> ONLINE and refreshes IP-bound beacon tokens
    main_module.lan_mdns_service._active_beacon = LanRoomBeacon(
        node_id="vault-head",
        room_id="vault-room",
        model="meta-llama/Llama-3.1-8B-Instruct",
        ram_gb=8.0,
        is_private=True,
        is_unlisted=False,
        p2p_port=49411,
        shard_layer_start=0,
        shard_layer_end=15,
        total_layers=32,
        role="primary",
        announced_to_cloud=False,
    )
    tracker_mode = "online"
    await runtime.refresh_room_coverage()
    assert runtime.network_status == NetworkStatus.ONLINE
    assert advertised_beacons[-1].announced_to_cloud is True
    assert advertised_beacons[-1].room_auth_token is not None
    assert advertised_beacons[-1].room_auth_tokens_by_ip is not None
    assert "127.0.0.1" in advertised_beacons[-1].room_auth_tokens_by_ip


def test_merge_cloud_and_lan_peers_blocks_wan_peer_spoofing_and_unauthenticated_private_lan_only() -> None:
    """Forged LAN beacons cannot hijack remote WAN peers; same-NAT peers upgrade cleanly."""
    node = LocalNodeRuntime()
    node.state = NodeState.RUNNING
    node.public_ip = "203.0.113.50"

    cloud_wan_peer = PeerNodeInfo(
        peer_id="remote-wan-peer",
        ip_address="8.8.8.8",
        port=49400,
        shard_layer_start=8,
        shard_layer_end=15,
        role=PeerRole.PRIMARY,
        room_id="hybrid-room",
        p2p_endpoint_id="ep-wan",
        p2p_ticket="ticket-wan",
    )
    cloud_same_nat_peer = PeerNodeInfo(
        peer_id="same-nat-sibling",
        ip_address="203.0.113.50",
        port=49153,
        shard_layer_start=16,
        shard_layer_end=31,
        role=PeerRole.BACKUP,
        room_id="hybrid-room",
        p2p_endpoint_id="ep-sibling",
        p2p_ticket="ticket-sibling",
    )

    forged_lan_spoof = PeerNodeInfo(
        peer_id="remote-wan-peer",
        ip_address="192.168.1.99",
        port=49999,
        shard_layer_start=8,
        shard_layer_end=15,
        role=PeerRole.PRIMARY,
        room_id="hybrid-room",
    )
    legitimate_lan_sibling = PeerNodeInfo(
        peer_id="same-nat-sibling",
        ip_address="192.168.1.42",
        port=49200,
        shard_layer_start=16,
        shard_layer_end=31,
        role=PeerRole.BACKUP,
        room_id="hybrid-room",
    )

    merged = node._merge_cloud_and_lan_peers(
        [cloud_wan_peer, cloud_same_nat_peer],
        [forged_lan_spoof, legitimate_lan_sibling],
    )
    by_id = {p.peer_id: p for p in merged}

    # Remote WAN peer must keep its Cloud endpoint and never be hijacked to 192.168.1.99
    assert by_id["remote-wan-peer"].ip_address == "8.8.8.8"
    assert by_id["remote-wan-peer"].port == 49400
    assert node._is_authorized_tcp_peer_ip("192.168.1.99") is False

    # Same-NAT sibling upgrades cleanly to its direct LAN IP/port while keeping Cloud metadata
    assert by_id["same-nat-sibling"].ip_address == "192.168.1.42"
    assert by_id["same-nat-sibling"].port == 49200
    assert by_id["same-nat-sibling"].p2p_endpoint_id == "ep-sibling"
    assert by_id["same-nat-sibling"].p2p_ticket == "ticket-sibling"

    # Private room missing room_key_hash must NOT append LAN-only peers
    node.is_private = True
    node.room_key_hash = None
    lan_only_extra = PeerNodeInfo(
        peer_id="unauth-lan-only",
        ip_address="192.168.1.77",
        port=49300,
        shard_layer_start=24,
        shard_layer_end=31,
    )
    merged_private_no_hash = node._merge_cloud_and_lan_peers(
        [cloud_wan_peer],
        [forged_lan_spoof, lan_only_extra],
    )
    assert [p.peer_id for p in merged_private_no_hash] == ["remote-wan-peer"]
    assert merged_private_no_hash[0].ip_address == "8.8.8.8"


def test_replayed_room_auth_token_from_different_ip_fails_verify_and_merge() -> None:
    """Captured `room_auth_token` for 192.168.1.10 replayed from 192.168.1.99 is rejected."""
    key_hash = hash_room_key("replay-secret-key")
    assert key_hash is not None
    captured_token = compute_lan_beacon_auth_token(
        key_hash,
        room_id="vault-replay",
        node_id="trusted-peer",
        model="meta-llama/Llama-3.1-8B-Instruct",
        p2p_port=49210,
        shard_layer_start=16,
        shard_layer_end=31,
        ip_address="192.168.1.10",
    )
    replayed_beacon: dict[str, Any] = {
        "node_id": "trusted-peer",
        "room_id": "vault-replay",
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "ip_address": "192.168.1.99",
        "p2p_port": 49210,
        "shard_layer_start": 16,
        "shard_layer_end": 31,
        "is_private": True,
        "room_auth_token": captured_token,
    }
    assert verify_lan_beacon_auth_token(replayed_beacon, key_hash) is False

    lan_peers = _lan_peers_for_room(
        [replayed_beacon],
        room_id="vault-replay",
        self_node_id="self-node",
        total_layers=32,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        is_private=True,
        room_key_hash=key_hash,
    )
    assert lan_peers == []

    node = LocalNodeRuntime()
    node.state = NodeState.RUNNING
    node.public_ip = "203.0.113.50"
    node.is_private = True
    node.room_key_hash = key_hash
    cloud_peer = PeerNodeInfo(
        peer_id="trusted-peer",
        ip_address="203.0.113.50",
        port=49210,
        shard_layer_start=16,
        shard_layer_end=31,
        role=PeerRole.PRIMARY,
        room_id="vault-replay",
    )
    merged = node._merge_cloud_and_lan_peers([cloud_peer], lan_peers)
    assert len(merged) == 1
    assert merged[0].ip_address == "203.0.113.50"
    assert node._is_authorized_tcp_peer_ip("192.168.1.99") is False


@pytest.mark.asyncio
async def test_scan_lan_rooms_overwrites_forged_json_ip_address_with_udp_sender(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UDP packet claiming forged JSON `ip_address` is overwritten with `addr[0]` and fails HMAC."""
    key_hash = hash_room_key("udp-spoof-secret")
    assert key_hash is not None
    legit_token = compute_lan_beacon_auth_token(
        key_hash,
        room_id="vault-udp",
        node_id="spoofing-peer",
        model="meta-llama/Llama-3.1-8B-Instruct",
        p2p_port=49220,
        shard_layer_start=16,
        shard_layer_end=31,
        ip_address="192.168.1.10",
    )
    forged_packet = json.dumps(
        {
            "type": "SHARDAI_MDNS_ROOM_V1",
            "node_id": "spoofing-peer",
            "room_id": "vault-udp",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ram_gb": 8.0,
            "is_private": True,
            "p2p_port": 49220,
            "shard_layer_start": 16,
            "shard_layer_end": 31,
            "total_layers": 32,
            "role": "primary",
            "ip_address": "192.168.1.10",
            "room_auth_token": legit_token,
        }
    ).encode("utf-8")

    class _FakeUdpSocket:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self._returned = False

        def settimeout(self, _timeout: float) -> None:
            pass

        def setsockopt(self, *_args: Any) -> None:
            pass

        def bind(self, _addr: tuple[str, int]) -> None:
            pass

        def sendto(self, _data: bytes, _addr: tuple[str, int]) -> int:
            return len(_data)

        def recvfrom(self, _bufsize: int) -> tuple[bytes, tuple[str, int]]:
            if not self._returned:
                self._returned = True
                return forged_packet, ("192.168.1.99", 49535)
            raise TimeoutError()

        def close(self) -> None:
            pass

    monkeypatch.setattr(mdns_discovery_module, "_list_local_ipv4_addresses", lambda: [])
    monkeypatch.setattr(mdns_discovery_module.socket, "socket", _FakeUdpSocket)

    svc = LanMdnsService()
    scanned = await svc.scan_lan_rooms(timeout_seconds=0.05)
    assert len(scanned) == 1
    assert scanned[0]["ip_address"] == "192.168.1.99"
    assert verify_lan_beacon_auth_token(scanned[0], key_hash) is False
    assert (
        _lan_peers_for_room(
            scanned,
            room_id="vault-udp",
            self_node_id="self-node",
            total_layers=32,
            model_id="meta-llama/Llama-3.1-8B-Instruct",
            is_private=True,
            room_key_hash=key_hash,
        )
        == []
    )


@pytest.mark.asyncio
async def test_multi_nic_and_loopback_private_room_beacons_verify_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-NIC UDP, loopback self-scan, and Zeroconf private-room beacons emit matching IP-bound HMACs."""
    key_hash = hash_room_key("multi-nic-secret")
    assert key_hash is not None
    monkeypatch.setattr(
        mdns_discovery_module,
        "_list_local_ipv4_addresses",
        lambda: ["10.0.0.5", "192.168.1.20"],
    )

    tokens_by_ip = build_lan_beacon_auth_tokens_by_ip(
        key_hash,
        room_id="multi-priv",
        node_id="multi-node",
        model="meta-llama/Llama-3.1-8B-Instruct",
        p2p_port=49333,
        shard_layer_start=0,
        shard_layer_end=15,
    )
    assert set(tokens_by_ip.keys()) == {"127.0.0.1", "10.0.0.5", "192.168.1.20"}
    assert len(set(tokens_by_ip.values())) == 3

    beacon = LanRoomBeacon(
        node_id="multi-node",
        room_id="multi-priv",
        model="meta-llama/Llama-3.1-8B-Instruct",
        ram_gb=16.0,
        is_private=True,
        is_unlisted=False,
        p2p_port=49333,
        shard_layer_start=0,
        shard_layer_end=15,
        total_layers=32,
        role="primary",
        room_auth_token=tokens_by_ip["10.0.0.5"],
        room_auth_tokens_by_ip=tokens_by_ip,
    )

    # 1. UDP responder picks the interface token matching the route to addr[0]
    class _RoutingProbeSocket:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self._local_ip = "127.0.0.1"

        def connect(self, addr: tuple[str, int]) -> None:
            peer_ip = addr[0]
            if peer_ip.startswith("192.168.1."):
                self._local_ip = "192.168.1.20"
            elif peer_ip.startswith("10.0.0."):
                self._local_ip = "10.0.0.5"
            else:
                raise OSError("no route")

        def getsockname(self) -> tuple[str, int]:
            return (self._local_ip, 0)

        def close(self) -> None:
            pass

    monkeypatch.setattr(mdns_discovery_module.socket, "socket", _RoutingProbeSocket)
    sent_packets: list[tuple[bytes, tuple[str, int]]] = []

    class _FakeTransport:
        def sendto(self, data: bytes, addr: tuple[str, int]) -> None:
            sent_packets.append((data, addr))

    protocol = _MdnsResponderProtocol(beacon)
    protocol.connection_made(_FakeTransport())  # type: ignore[arg-type]

    for probe_peer, expected_local in (
        (("127.0.0.1", 51000), "127.0.0.1"),
        (("10.0.0.99", 51001), "10.0.0.5"),
        (("192.168.1.99", 51002), "192.168.1.20"),
    ):
        sent_packets.clear()
        protocol.datagram_received(PROBE_MAGIC, probe_peer)
        assert len(sent_packets) == 1
        decoded = json.loads(sent_packets[0][0].decode("utf-8"))
        assert "room_key_hash" not in decoded
        assert "room_auth_tokens_by_ip" not in decoded
        assert decoded["room_auth_token"] == tokens_by_ip[expected_local]
        assert verify_lan_beacon_auth_token({**decoded, "ip_address": expected_local}, key_hash) is True

    # 2. scan_lan_rooms self-beacon binds to 127.0.0.1 token
    class _TimeoutProbeSocket:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def settimeout(self, _timeout: float) -> None:
            pass

        def setsockopt(self, *_args: Any) -> None:
            pass

        def bind(self, _addr: tuple[str, int]) -> None:
            pass

        def sendto(self, _data: bytes, _addr: tuple[str, int]) -> int:
            return len(_data)

        def recvfrom(self, _bufsize: int) -> tuple[bytes, tuple[str, int]]:
            raise TimeoutError()

        def close(self) -> None:
            pass

    monkeypatch.setattr(mdns_discovery_module.socket, "socket", _TimeoutProbeSocket)
    svc = LanMdnsService()
    svc._active_beacon = beacon
    scanned = await svc.scan_lan_rooms(timeout_seconds=0.01)
    assert len(scanned) == 1
    assert scanned[0]["ip_address"] == "127.0.0.1"
    assert scanned[0]["room_auth_token"] == tokens_by_ip["127.0.0.1"]
    assert verify_lan_beacon_auth_token(scanned[0], key_hash) is True

    # 3. Zeroconf start_advertising + _resolve_service deterministically match primary_ip
    registered_infos: list[Any] = []

    class _FakeAzc:
        async def async_register_service(self, info: Any, allow_name_change: bool = True) -> None:
            registered_infos.append(info)

        async def async_unregister_service(self, _info: Any) -> None:
            pass

        async def async_close(self) -> None:
            pass

    class _FakeServiceInfo:
        def __init__(
            self,
            service_type: str,
            name: str,
            *,
            addresses: list[bytes] | None = None,
            port: int = 0,
            properties: dict[str, str] | None = None,
            server: str = "",
        ) -> None:
            self.service_type = service_type
            self.name = name
            self.addresses = addresses or []
            self.port = port
            self.properties = {
                k.encode("utf-8"): v.encode("utf-8") for k, v in (properties or {}).items()
            }
            self.server = server

        async def async_request(self, _zc: Any, _timeout_ms: int) -> bool:
            return True

        def parsed_addresses(self, _ip_version: Any = None) -> list[str]:
            return [socket.inet_ntoa(raw) for raw in self.addresses]

    monkeypatch.setattr(discovery_module, "_AsyncServiceInfo", _FakeServiceInfo)
    zc = ZeroconfLanDiscovery()
    zc._azc = _FakeAzc()  # type: ignore[assignment]
    monkeypatch.setattr(zc, "ensure_started", AsyncMock(return_value=True))
    assert await zc.start_advertising(beacon) is True
    assert len(registered_infos) == 1
    reg = registered_infos[0]
    assert reg.parsed_addresses() == ["10.0.0.5"]

    # Simulate remote peer resolving the registered AsyncServiceInfo
    monkeypatch.setattr(
        discovery_module,
        "_AsyncServiceInfo",
        lambda *_args, **_kwargs: reg,
    )
    remote_zc = ZeroconfLanDiscovery()
    await remote_zc._resolve_service(None, "_shardai._tcp.local.", reg.name)  # type: ignore[arg-type]
    resolved = remote_zc._peers[reg.name]
    assert resolved["ip_address"] == "10.0.0.5"
    assert resolved["room_auth_token"] == tokens_by_ip["10.0.0.5"]
    assert verify_lan_beacon_auth_token(resolved, key_hash) is True
