"""Regression tests for Issue #99: untrusted LAN beacon bounds and resilient mDNS scan."""

from __future__ import annotations

import json
import math
import socket
import time
from typing import Any
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import pytest

import main as main_module
from main import (
    MAX_LAN_BEACON_RAM_GB,
    _beacon_to_peer,
    _lan_peers_for_room,
    _summarize_lan_beacon_group,
    app,
    runtime,
)
from p2p.mdns_discovery import MAX_MDNS_SCAN_PACKETS, LanMdnsService
from shard_engine.schemas import MAX_MODEL_LAYERS, NetworkStatus, NodeState

client = TestClient(app)


@pytest.fixture(autouse=True)
def _reset_runtime_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep runtime clean across tests."""
    runtime.state = NodeState.STOPPED
    runtime.network_status = None
    runtime.node_id = None
    runtime.peers = []
    monkeypatch.setattr(main_module, "_is_tracker_enabled", lambda: False)


def test_summarize_lan_beacon_group_clamps_forged_total_layers_and_ram() -> None:
    """Forged `total_layers=100_000_000` and bad/NaN/Inf fields never OOM or crash."""
    beacons: list[dict[str, Any]] = [
        {
            "node_id": "forged-node-1",
            "room_id": "room-forged",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "total_layers": 100_000_000,
            "ram_gb": "bad",
            "shard_layer_start": 0,
            "shard_layer_end": 99_999_999,
        },
        {
            "node_id": "forged-node-2",
            "room_id": "room-forged",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ram_gb": float("nan"),
            "shard_layer_start": "bad",
            "shard_layer_end": 10,
        },
        {
            "node_id": "forged-node-3",
            "room_id": "room-forged",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ram_gb": float("inf"),
            "shard_layer_start": 20,
            "shard_layer_end": 10,  # reversed range -> skipped cleanly
        },
        {
            "node_id": "forged-node-4",
            "room_id": "room-forged",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ram_gb": 1e100,  # clamped to MAX_LAN_BEACON_RAM_GB
            "shard_layer_start": True,
            "shard_layer_end": float("nan"),
        },
    ]

    t0 = time.monotonic()
    model, total_ram, is_private, coverage_pct, redundancy, _ = _summarize_lan_beacon_group(
        beacons
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0
    assert model == "meta-llama/Llama-3.1-8B-Instruct"
    assert math.isfinite(total_ram)
    assert total_ram == MAX_LAN_BEACON_RAM_GB
    assert is_private is False
    assert coverage_pct == 100.0
    assert redundancy == 1


@pytest.mark.parametrize(
    ("raw_total_layers", "expected_coverage"),
    [
        ("bad", 50.0),
        (float("nan"), 50.0),
        (float("inf"), 50.0),
        (True, 50.0),
        (0, 100.0),  # clamped to 1 layer; layer 0..0 covers 100%
        (-10, 100.0),
    ],
)
def test_summarize_lan_beacon_group_handles_invalid_total_layers(
    raw_total_layers: Any,
    expected_coverage: float,
) -> None:
    """Invalid `total_layers` values fall back or clamp to `1..MAX_MODEL_LAYERS`."""
    beacons: list[dict[str, Any]] = [
        {
            "node_id": "peer-a",
            "room_id": "room-invalid-layers",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "total_layers": raw_total_layers,
            "ram_gb": -5.0,
            "shard_layer_start": 0,
            "shard_layer_end": 15,
        }
    ]
    _, total_ram, _, coverage_pct, redundancy, _ = _summarize_lan_beacon_group(beacons)
    assert total_ram == 0.0
    assert coverage_pct == expected_coverage
    assert redundancy == 1


def test_summarize_lan_beacon_group_skips_invalid_and_reversed_ranges() -> None:
    """Invalid/reversed ranges do not inflate coverage in `_summarize_lan_beacon_group`."""
    beacons: list[dict[str, Any]] = [
        {
            "node_id": "valid-half",
            "room_id": "room-partial",
            "total_layers": 32,
            "ram_gb": 8.0,
            "shard_layer_start": 0,
            "shard_layer_end": 15,
        },
        {
            "node_id": "bad-range",
            "room_id": "room-partial",
            "total_layers": 32,
            "ram_gb": 4.0,
            "shard_layer_start": "bad",
            "shard_layer_end": "bad",
        },
        {
            "node_id": "reversed-range",
            "room_id": "room-partial",
            "total_layers": 32,
            "ram_gb": True,
            "shard_layer_start": 25,
            "shard_layer_end": 16,
        },
    ]
    _, total_ram, _, coverage_pct, redundancy, _ = _summarize_lan_beacon_group(beacons)
    assert total_ram == 12.0
    assert coverage_pct == 50.0
    assert redundancy == 1


def test_get_available_rooms_survives_forged_lan_beacons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`GET /available-rooms` returns 200 even when forged LAN beacons are received."""
    forged_beacons: list[dict[str, Any]] = [
        {
            "node_id": "attacker-1",
            "room_id": "forged-room",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ram_gb": float("nan"),
            "total_layers": 100_000_000,
            "shard_layer_start": "bad",
            "shard_layer_end": float("inf"),
            "is_private": False,
        }
    ]
    monkeypatch.setattr(
        main_module,
        "_scan_all_lan_beacons",
        AsyncMock(return_value=forged_beacons),
    )

    resp = client.get("/available-rooms")
    assert resp.status_code == 200
    rooms = resp.json()
    assert len(rooms) == 1
    assert rooms[0]["room_id"] == "forged-room"
    assert rooms[0]["total_shared_ram_gb"] == 0.0
    assert 0.0 <= rooms[0]["coverage_percent"] <= 100.0


def test_beacon_to_peer_clamps_layers_and_validates_ram() -> None:
    """`_beacon_to_peer` bounds `total_layers`, `shard_layer_start`, `shard_layer_end`, and `ram_gb`."""
    peer = _beacon_to_peer(
        {
            "node_id": "peer-bounded",
            "ip_address": "192.168.1.25",
            "p2p_port": 49152,
            "shard_layer_start": -5,
            "shard_layer_end": 999_999,
            "ram_gb": 1e100,
        },
        room_id="public",
        total_layers=100_000_000,
    )
    assert peer.shard_layer_start == 0
    assert peer.shard_layer_end == MAX_MODEL_LAYERS - 1
    assert peer.available_ram_gb == MAX_LAN_BEACON_RAM_GB

    # Reversed range clamps end to at least start, and explicit 0 end stays 0
    peer_zero = _beacon_to_peer(
        {
            "node_id": "peer-zero-layer",
            "ip_address": "192.168.1.26",
            "p2p_port": 49153,
            "shard_layer_start": 0,
            "shard_layer_end": 0,
            "ram_gb": "bad",
        },
        room_id="public",
        total_layers=32,
    )
    assert peer_zero.shard_layer_start == 0
    assert peer_zero.shard_layer_end == 0
    assert peer_zero.available_ram_gb == 0.0

    peer_reversed = _beacon_to_peer(
        {
            "node_id": "peer-reversed",
            "ip_address": "192.168.1.27",
            "p2p_port": 49154,
            "shard_layer_start": 20,
            "shard_layer_end": 10,
            "ram_gb": float("nan"),
        },
        room_id="public",
        total_layers=32,
    )
    assert peer_reversed.shard_layer_start == 20
    assert peer_reversed.shard_layer_end == 20
    assert peer_reversed.available_ram_gb == 0.0


@pytest.mark.parametrize(
    "bad_port",
    [0, -1, 65536, 100_000, "bad", True, False, None, 49152.5, float("nan"), float("inf")],
)
def test_beacon_to_peer_rejects_invalid_p2p_port(bad_port: Any) -> None:
    """`_beacon_to_peer` rejects out-of-range or non-integer `p2p_port` values."""
    with pytest.raises((ValueError, TypeError)):
        _beacon_to_peer(
            {
                "node_id": "bad-port-node",
                "ip_address": "192.168.1.30",
                "p2p_port": bad_port,
                "shard_layer_start": 0,
                "shard_layer_end": 15,
            },
            room_id="public",
            total_layers=32,
        )


def test_lan_peers_for_room_skips_malformed_beacons_cleanly() -> None:
    """`_lan_peers_for_room` skips malformed beacons without crashing `POST /start-node`."""
    beacons: list[dict[str, Any]] = [
        {
            "node_id": "bad-port-zero",
            "room_id": "room-a",
            "ip_address": "192.168.1.10",
            "p2p_port": 0,
            "shard_layer_start": 0,
            "shard_layer_end": 15,
        },
        {
            "node_id": "bad-port-high",
            "room_id": "room-a",
            "ip_address": "192.168.1.11",
            "p2p_port": 70000,
            "shard_layer_start": 0,
            "shard_layer_end": 15,
        },
        {
            "node_id": "good-peer",
            "room_id": "room-a",
            "ip_address": "192.168.1.12",
            "p2p_port": "bad",  # malformed packet with same node_id must not poison valid one
            "shard_layer_start": 0,
            "shard_layer_end": 15,
        },
        {
            "node_id": "good-peer",
            "room_id": "room-a",
            "ip_address": "192.168.1.13",
            "p2p_port": 49155,
            "shard_layer_start": "bad",
            "shard_layer_end": 99_999,
            "ram_gb": float("nan"),
        },
        {
            "node_id": "",
            "room_id": "room-a",
            "p2p_port": 49156,
        },
    ]

    peers = _lan_peers_for_room(
        beacons,
        room_id="room-a",
        self_node_id="self-node",
        total_layers=100_000_000,
    )
    assert len(peers) == 1
    assert peers[0].peer_id == "good-peer"
    assert peers[0].port == 49155
    assert peers[0].shard_layer_start == 0
    assert peers[0].shard_layer_end == MAX_MODEL_LAYERS - 1
    assert peers[0].available_ram_gb == 0.0


@pytest.mark.asyncio
async def test_scan_lan_rooms_continues_past_binary_and_malformed_packets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binary RFC 6762 mDNS traffic and malformed JSON do not abort `scan_lan_rooms` early."""
    valid_payload = json.dumps(
        {
            "type": "SHARDAI_MDNS_ROOM_V1",
            "node_id": "valid-lan-node",
            "room_id": "lan-room-1",
            "model": "meta-llama/Llama-3.1-8B-Instruct",
            "ram_gb": 8.0,
            "is_private": False,
            "p2p_port": 49152,
            "shard_layer_start": 0,
            "shard_layer_end": 31,
            "total_layers": 32,
        }
    ).encode("utf-8")

    # Binary RFC 6762 header + invalid UTF-8 + broken JSON + unrelated JSON precede valid beacon
    packet_queue: list[tuple[bytes, tuple[str, int]]] = [
        (b"\x00\x00\x84\x00\x00\x00\x00\x01\xff\xfe_shardai\x04_tcp\x05local\x00", ("192.168.1.2", 5353)),
        (b"{malformed-json", ("192.168.1.3", 5353)),
        (b'["not-a-dict"]', ("192.168.1.4", 5353)),
        (b'{"type": "UNRELATED_SERVICE"}', ("192.168.1.5", 5353)),
        (valid_payload, ("192.168.1.50", 49535)),
    ]

    class _FakeUdpSocket:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self._idx = 0

        def settimeout(self, _timeout: float) -> None:
            pass

        def setsockopt(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def bind(self, _addr: tuple[str, int]) -> None:
            pass

        def sendto(self, _data: bytes, _addr: tuple[str, int]) -> int:
            return len(_data)

        def recvfrom(self, _bufsize: int) -> tuple[bytes, tuple[str, int]]:
            if self._idx < len(packet_queue):
                item = packet_queue[self._idx]
                self._idx += 1
                return item
            raise socket.timeout("timed out")

        def close(self) -> None:
            pass

    monkeypatch.setattr("p2p.mdns_discovery._list_local_ipv4_addresses", lambda: [])
    monkeypatch.setattr("p2p.mdns_discovery.socket.socket", _FakeUdpSocket)

    svc = LanMdnsService()
    results = await svc.scan_lan_rooms(timeout_seconds=0.2)

    assert len(results) == 1
    assert results[0]["node_id"] == "valid-lan-node"
    assert results[0]["ip_address"] == "192.168.1.50"


@pytest.mark.asyncio
async def test_scan_lan_rooms_bounds_packet_flood_and_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Packet floods stop at `MAX_MDNS_SCAN_PACKETS`, and slow streams stop at monotonic deadline."""
    recv_calls = 0

    class _FloodUdpSocket:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def settimeout(self, _timeout: float) -> None:
            pass

        def setsockopt(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def bind(self, _addr: tuple[str, int]) -> None:
            pass

        def sendto(self, _data: bytes, _addr: tuple[str, int]) -> int:
            return len(_data)

        def recvfrom(self, _bufsize: int) -> tuple[bytes, tuple[str, int]]:
            nonlocal recv_calls
            recv_calls += 1
            return (b"\xff\xfe\x00\x01binary-garbage", ("192.168.1.99", 5353))

        def close(self) -> None:
            pass

    monkeypatch.setattr("p2p.mdns_discovery._list_local_ipv4_addresses", lambda: [])
    monkeypatch.setattr("p2p.mdns_discovery.socket.socket", _FloodUdpSocket)

    svc = LanMdnsService()
    results = await svc.scan_lan_rooms(timeout_seconds=0.25)
    assert results == []
    assert recv_calls == MAX_MDNS_SCAN_PACKETS

    # Also verify monotonic deadline exits loop even before packet cap is reached
    ticks = iter([100.0, 100.05, 100.15, 100.40])
    monkeypatch.setattr("p2p.mdns_discovery.time.monotonic", lambda: next(ticks, 101.0))
    recv_calls = 0
    results_deadline = await svc.scan_lan_rooms(timeout_seconds=0.1)
    assert results_deadline == []
    assert recv_calls == 2
