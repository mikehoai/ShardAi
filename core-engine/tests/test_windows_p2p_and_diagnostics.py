"""Regression tests for Windows/macOS cross-platform P2P connectivity and runtime diagnostics."""

from __future__ import annotations

import asyncio
import importlib.abc
import importlib.machinery
import json
from logging.handlers import RotatingFileHandler
from pathlib import Path
import socket
import struct
import sys
import types
from typing import Any
from unittest.mock import AsyncMock
import uuid

import pytest

import main as main_module
from main import (
    LocalNodeRuntime,
    _configure_file_logging,
    _format_diagnostic_runtime_error,
    _scan_all_lan_beacons,
)
from models.torch_compat import (
    TARGET_MODULE_NAME,
    _TorchNumpyUfuncsCompatFinder,
    _TorchNumpyUfuncsCompatLoader,
    install_torch_numpy_ufuncs_compat_hook,
    patch_torch_numpy_ufuncs_source,
)
from p2p.discovery import ZeroconfLanDiscovery, _select_best_peer_ipv4
import p2p.mdns_discovery as mdns_discovery_module
from p2p.mdns_discovery import _list_local_ipv4_addresses
from p2p.serializer import serialize_decoded_token, serialize_inference_request
from p2p.transport import PeerUnreachableError
from shard_engine.schemas import (
    NetworkMode,
    NetworkStatus,
    NodeState,
    PeerNodeInfo,
    PeerRole,
)
from tests._mock_runner import make_mock_runner


def test_list_local_ipv4_addresses_prefers_default_route_over_virtual_adapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default-route physical LAN IP beats WSL2/Hyper-V/Docker/VirtualBox/VPN NICs."""
    fake_nics = [
        "172.24.80.1",   # WSL2 / Hyper-V
        "172.17.0.1",    # Docker bridge
        "192.168.56.1",  # VirtualBox host-only
        "10.8.0.2",      # VPN tunnel
        "192.168.1.50",  # Physical LAN with default route
    ]
    monkeypatch.setattr(
        mdns_discovery_module.socket,
        "getaddrinfo",
        lambda *_a, **_kw: [
            (socket.AF_INET, socket.SOCK_DGRAM, 0, "", (ip, 0)) for ip in fake_nics
        ],
    )

    class _ProbeSocket:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._ip = "127.0.0.1"

        def connect(self, addr: tuple[str, int]) -> None:
            target = addr[0]
            if target in ("8.8.8.8", "1.1.1.1"):
                self._ip = "192.168.1.50"
            elif target == "10.255.255.255":
                self._ip = "10.8.0.2"
            elif target == "192.168.255.255":
                self._ip = "192.168.1.50"
            elif target == "172.16.255.255":
                self._ip = "172.24.80.1"
            else:
                raise OSError("unreachable")

        def getsockname(self) -> tuple[str, int]:
            return (self._ip, 0)

        def close(self) -> None:
            pass

    monkeypatch.setattr(mdns_discovery_module.socket, "socket", _ProbeSocket)
    ordered = _list_local_ipv4_addresses()
    assert ordered[0] == "192.168.1.50"
    assert set(ordered) == set(fake_nics)
    # Physical RFC1918 (`10.8.0.2`) ranks ahead of virtual 172.16/12 & 192.168.56/24 switches
    assert ordered.index("10.8.0.2") < ordered.index("172.24.80.1")
    assert ordered.index("10.8.0.2") < ordered.index("192.168.56.1")


@pytest.mark.asyncio
async def test_zeroconf_resolve_service_selects_same_subnet_ipv4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Windows advertises multiple A records, peer picks the matching `/24` LAN IP."""
    monkeypatch.setattr(
        mdns_discovery_module,
        "_list_local_ipv4_addresses",
        lambda: ["192.168.1.88", "172.19.16.1"],
    )
    assert (
        _select_best_peer_ipv4(["172.24.80.1", "192.168.56.1", "192.168.1.50"])
        == "192.168.1.50"
    )

    discovery = ZeroconfLanDiscovery()

    class _FakeAsyncServiceInfo:
        def __init__(self, _stype: str, _name: str) -> None:
            self.port = 49152
            self.properties = {
                b"node_id": b"win-master-1",
                b"room_id": b"public",
                b"model": b"unsloth/FLUX.1-schnell-GGUF",
                b"ram_gb": b"16.0",
                b"shard_layer_start": b"0",
                b"shard_layer_end": b"31",
                b"total_layers": b"32",
            }

        async def async_request(self, _zc: Any, _timeout_ms: int) -> bool:
            return True

        def parsed_addresses(self, _ip_ver: Any) -> list[str]:
            return ["172.24.80.1", "192.168.56.1", "192.168.1.50"]

    monkeypatch.setattr("p2p.discovery._AsyncServiceInfo", _FakeAsyncServiceInfo)
    await discovery._resolve_service(
        zeroconf=object(),  # type: ignore[arg-type]
        service_type="_shardai._tcp.local.",
        name="win-master-1._shardai._tcp.local.",
    )
    peers = discovery.peek_peers()
    assert len(peers) == 1
    assert peers[0]["ip_address"] == "192.168.1.50"


@pytest.mark.asyncio
async def test_scan_all_lan_beacons_prefers_routable_udp_source_over_virtual_zeroconf_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UDP `addr[0]` wins when routable; Zeroconf still overrides loopback (`127.0.0.1`)."""
    udp_items = [
        {
            "node_id": "win-head",
            "room_id": "public",
            "ip_address": "192.168.1.50",
            "p2p_port": 49152,
            "room_auth_token": "tok-bound-to-192-168-1-50",
        },
        {
            "node_id": "local-loopback-peer",
            "room_id": "public",
            "ip_address": "127.0.0.1",
            "p2p_port": 49153,
        },
    ]
    zc_items = [
        {
            "node_id": "win-head",
            "room_id": "public",
            "ip_address": "172.24.80.1",
            "p2p_port": 49152,
            "room_auth_token": "tok-bound-to-virtual-ip",
            "source": "zeroconf",
        },
        {
            "node_id": "local-loopback-peer",
            "room_id": "public",
            "ip_address": "192.168.1.77",
            "p2p_port": 49153,
            "source": "zeroconf",
        },
    ]
    monkeypatch.setattr(
        main_module.lan_mdns_service,
        "scan_lan_rooms",
        AsyncMock(return_value=udp_items),
    )
    monkeypatch.setattr(
        main_module.zeroconf_discovery,
        "discover_peers",
        AsyncMock(return_value=zc_items),
    )

    merged = await _scan_all_lan_beacons(udp_timeout_seconds=0.05)
    by_id = {b["node_id"]: b for b in merged}
    assert by_id["win-head"]["ip_address"] == "192.168.1.50"
    assert by_id["win-head"]["room_auth_token"] == "tok-bound-to-192-168-1-50"
    assert by_id["local-loopback-peer"]["ip_address"] == "192.168.1.77"


@pytest.mark.asyncio
async def test_send_frame_to_peer_falls_back_from_unreachable_tcp_to_quic_and_relay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unreachable direct TCP falls back cleanly to QUIC and Relay, while app NACK propagates."""
    node = LocalNodeRuntime()
    node.state = NodeState.RUNNING
    node.node_id = "mac-worker"
    node.network_mode = NetworkMode.INTERNET
    node.network_status = NetworkStatus.ONLINE

    peer = PeerNodeInfo(
        peer_id="win-master",
        ip_address="192.168.1.50",
        port=49152,
        shard_layer_start=0,
        shard_layer_end=31,
        role=PeerRole.PRIMARY,
        p2p_endpoint_id="ep-win-master",
        p2p_ticket="endpoint-win-ticket",
    )

    monkeypatch.setattr(
        main_module,
        "send_activations",
        AsyncMock(side_effect=PeerUnreachableError("Connection timed out")),
    )

    # 1. TCP unreachable -> falls back to Iroh QUIC when available
    monkeypatch.setattr(
        type(node.quic_transport),
        "is_running",
        property(lambda _self: True),
    )
    quic_send_mock = AsyncMock(return_value=4.5)
    monkeypatch.setattr(node.quic_transport, "send_frame", quic_send_mock)
    rtt = await node.send_frame_to_peer(peer=peer, frame=b"SHRD\x01payload", timeout_seconds=2.0)
    assert rtt == 4.5
    quic_send_mock.assert_awaited_once()

    # 2. TCP unreachable + QUIC unavailable -> falls back to WebSocket Relay
    node._peer_routes.clear()
    monkeypatch.setattr(
        type(node.quic_transport),
        "is_running",
        property(lambda _self: False),
    )
    monkeypatch.setattr(
        type(node.relay_client),
        "is_started",
        property(lambda _self: True),
    )
    monkeypatch.setattr(
        type(node.relay_client),
        "is_connected",
        property(lambda _self: True),
    )
    relay_send_mock = AsyncMock(return_value=9.0)
    monkeypatch.setattr(node.relay_client, "send_frame", relay_send_mock)

    rtt_relay = await node.send_frame_to_peer(peer=peer, frame=b"SHRD\x01payload2", timeout_seconds=2.0)
    assert rtt_relay == 9.0
    relay_send_mock.assert_awaited_once()

    # 3. Direct TCP NACK propagates without triggering Relay retry
    node._peer_routes.clear()
    relay_send_mock.reset_mock()
    monkeypatch.setattr(
        main_module,
        "send_activations",
        AsyncMock(side_effect=RuntimeError("Peer 192.168.1.50:49152 rejected frame with NACK")),
    )
    with pytest.raises(RuntimeError, match="NACK"):
        await node.send_frame_to_peer(peer=peer, frame=b"SHRD\x01payload3", timeout_seconds=2.0)
    relay_send_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_ondemand_peer_refresh_authorizes_new_worker_without_waiting_poll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Head node refreshes tracker peers on-demand for newly joined QUIC/proxy peers."""
    head = LocalNodeRuntime()
    head.state = NodeState.RUNNING
    head.node_id = "win-head"
    head.model_id = "test/model"
    head.room_id = "shared-room"
    head.network_mode = NetworkMode.INTERNET
    head.network_status = NetworkStatus.ONLINE
    head.shard_layer_start = 0
    head.shard_layer_end = 15
    head.total_layers = 32
    head.peers = []
    head.model_runner = make_mock_runner(
        model_id="test/model",
        shard_layer_start=0,
        shard_layer_end=15,
        total_layers=32,
        n_layers=16,
    )

    monkeypatch.setattr(main_module, "_is_tracker_enabled", lambda: True)
    new_worker = PeerNodeInfo(
        peer_id="mac-worker-new",
        ip_address="203.0.113.20",
        port=49152,
        shard_layer_start=16,
        shard_layer_end=31,
        role=PeerRole.PRIMARY,
        room_id="shared-room",
        p2p_endpoint_id="ep-mac-worker-new",
    )
    fetch_mock = AsyncMock(return_value=[new_worker])
    monkeypatch.setattr(head.tracker_client, "fetch_peers", fetch_mock)

    # First QUIC token frame triggers on-demand fetch & authorizes the newly joined worker
    tok_bytes = serialize_decoded_token(
        request_id=str(uuid.uuid4()),
        step_index=0,
        token_id=1,
        token_text="hi",
        is_eos=False,
    )
    with pytest.raises(main_module.UnknownInferenceRequestError):
        await head._handle_quic_frame(tok_bytes, "ep-mac-worker-new")
    assert any(p.peer_id == "mac-worker-new" for p in head.peers)
    assert fetch_mock.await_count == 1

    # Immediate second request from an unknown attacker respects cooldown and rejects
    with pytest.raises(RuntimeError, match="unauthorized endpoint"):
        await head._handle_quic_frame(tok_bytes, "ep-attacker-unknown")
    assert fetch_mock.await_count == 1

    # Test handle_incoming_inference_request with fresh on-demand refresh (after resetting cooldown)
    head.peers = []
    head._last_ondemand_peer_refresh_at = 0.0
    monkeypatch.setattr(head, "_run_proxied_inference_task", AsyncMock())
    monkeypatch.setattr(head, "validate_pipeline_preflight", lambda **_kw: None)
    req_frame = serialize_inference_request(
        request_id=str(uuid.uuid4()),
        requester_ip="203.0.113.20",
        requester_port=49152,
        prompt="hello",
        max_tokens=8,
        requester_peer_id="mac-worker-new",
    )
    from p2p.serializer import deserialize_inference_request

    await head.handle_incoming_inference_request(deserialize_inference_request(req_frame))
    assert any(p.peer_id == "mac-worker-new" for p in head.peers)
    await head.cleanup_proxy_state()
    if head.model_runner is not None:
        head.model_runner.release()


def test_is_authorized_tcp_peer_ip_syncs_from_zeroconf_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TCP IP gate reads in-memory Zeroconf cache immediately on LAN rooms without 5s wait."""
    head = LocalNodeRuntime()
    head.state = NodeState.RUNNING
    head.node_id = "win-head"
    head.model_id = "test/model"
    head.room_id = "lan-room"
    head.network_status = NetworkStatus.LAN_ONLY
    head.total_layers = 32
    head.peers = []

    monkeypatch.setattr(
        type(main_module.zeroconf_discovery),
        "is_running",
        property(lambda _self: True),
    )
    monkeypatch.setattr(
        main_module.zeroconf_discovery,
        "peek_peers",
        lambda: [
            {
                "node_id": "mac-lan-worker",
                "room_id": "lan-room",
                "model": "test/model",
                "ip_address": "192.168.1.91",
                "p2p_port": 49152,
                "shard_layer_start": 16,
                "shard_layer_end": 31,
                "ram_gb": 16.0,
            }
        ],
    )

    assert head._is_authorized_tcp_peer_ip("192.168.1.91") is True
    assert any(p.peer_id == "mac-lan-worker" for p in head.peers)
    assert head._is_authorized_tcp_peer_ip("192.168.1.250") is False


def test_diagnostic_error_formatting_and_file_logging(tmp_path: Path) -> None:
    """Code errors include `(basename.py:line in func)` without leaking full directory paths."""
    def _broken_inner() -> None:
        _ = name  # type: ignore[name-defined]  # noqa: F821

    try:
        _broken_inner()
    except NameError as exc:
        formatted = _format_diagnostic_runtime_error(exc)
        assert "NameError: name 'name' is not defined" in formatted
        assert "test_windows_p2p_and_diagnostics.py:" in formatted
        assert "in _broken_inner)" in formatted
        assert str(tmp_path) not in formatted
        assert "ShardAi-Workspace" not in formatted

    rt_msg = _format_diagnostic_runtime_error(RuntimeError("All Head Node peers failed"))
    assert rt_msg == "All Head Node peers failed"

    log_dir = tmp_path / "logs"
    log_path = _configure_file_logging(log_dir=log_dir)
    assert log_path == log_dir / "core-engine.log"
    assert log_path.exists()
    root_logger = main_module.logging.getLogger()
    matching_handlers = [
        h
        for h in root_logger.handlers
        if isinstance(h, RotatingFileHandler)
        and getattr(h, "baseFilename", None) == str(log_path.resolve())
    ]
    assert len(matching_handlers) == 1
    for h in matching_handlers:
        root_logger.removeHandler(h)
        h.close()


def test_patch_torch_numpy_ufuncs_source_rewrites_standard_and_mismatched_loops() -> None:
    """Both exact `for name in ...: vars()[name]` and mismatched `_name`/`name` loops rewrite safely."""
    sample_source = (
        "for name in _binary:\n"
        "    ufunc = getattr(_binary_ufuncs_impl, name)\n"
        "    vars()[name] = deco_binary_ufunc(ufunc)\n"
        "\n"
        "for _name in _unary:\r\n"
        "    ufunc = getattr(_unary_ufuncs_impl, name)\r\n"
        "    vars()[name] = deco_unary_ufunc(ufunc)\r\n"
    )
    patched = patch_torch_numpy_ufuncs_source(sample_source)
    assert "vars()" not in patched
    assert "for _ufunc_name in _binary:" in patched
    assert "globals()[_ufunc_name] = deco_binary_ufunc(ufunc)" in patched
    assert "for _ufunc_name in _unary:" in patched
    assert "globals()[_ufunc_name] = deco_unary_ufunc(ufunc)" in patched


def test_torch_compat_loader_passthrough_when_orig_succeeds() -> None:
    """When `orig_loader.exec_module` succeeds, the wrapper introduces zero side effects."""

    class _OkLoader(importlib.abc.Loader):
        def __init__(self) -> None:
            self.called = False

        def exec_module(self, module: types.ModuleType) -> None:
            self.called = True
            module.sentinel_ok = True  # type: ignore[attr-defined]

    orig = _OkLoader()
    wrapper = _TorchNumpyUfuncsCompatLoader(orig)
    mod = types.ModuleType(TARGET_MODULE_NAME)
    wrapper.exec_module(mod)
    assert orig.called is True
    assert mod.sentinel_ok is True  # type: ignore[attr-defined]


def test_torch_compat_loader_recovers_via_patched_source_strategy_a() -> None:
    """Strategy A re-executes patched `.py` source when frozen `exec_module` raises NameError."""
    raw_source = """
class _BinaryImpl:
    add = staticmethod(lambda x, y: ("bin", x, y))

class _UnaryImpl:
    sin = staticmethod(lambda x: ("un", x))
_UnaryImpl.sin.__name__ = "sin"

_binary_ufuncs_impl = _BinaryImpl()
_unary_ufuncs_impl = _UnaryImpl()
_binary = ["add"]
_unary = ["sin"]
deco_binary_ufunc = lambda fn: fn
deco_unary_ufunc = lambda fn: fn

for name in _binary:
    ufunc = getattr(_binary_ufuncs_impl, name)
    vars()[name] = deco_binary_ufunc(ufunc)

for name in _unary:
    ufunc = getattr(_unary_ufuncs_impl, name)
    vars()[name] = deco_unary_ufunc(ufunc)

__all__ = _binary + _unary
"""

    class _BrokenSourceLoader(importlib.abc.Loader):
        def get_source(self, _fullname: str) -> str:
            return raw_source

        def exec_module(self, module: types.ModuleType) -> None:
            module._binary = ["add"]  # type: ignore[attr-defined]
            raise NameError("name 'name' is not defined")

    mod = types.ModuleType(TARGET_MODULE_NAME)
    mod.__file__ = "torch/_numpy/_ufuncs.py"
    _TorchNumpyUfuncsCompatLoader(_BrokenSourceLoader()).exec_module(mod)
    assert mod.add(2, 3) == ("bin", 2, 3)  # type: ignore[attr-defined]
    assert mod.sin(9) == ("un", 9)  # type: ignore[attr-defined]
    assert set(mod.__all__) == {"add", "sin"}  # type: ignore[attr-defined]


def test_torch_compat_loader_recovers_in_memory_without_source_strategy_b() -> None:
    """Strategy B completes binary & unary ufuncs + `modf` + `__all__` when `.py` source is absent."""

    class _BrokenBytecodeOnlyLoader(importlib.abc.Loader):
        def get_source(self, _fullname: str) -> None:
            return None

        def exec_module(self, module: types.ModuleType) -> None:
            import torch._numpy._binary_ufuncs_impl as b_impl
            import torch._numpy._normalizations as norm_mod
            import torch._numpy._unary_ufuncs_impl as u_impl
            import torch._numpy._util as util_mod

            module._binary_ufuncs_impl = b_impl  # type: ignore[attr-defined]
            module._unary_ufuncs_impl = u_impl  # type: ignore[attr-defined]
            module._util = util_mod  # type: ignore[attr-defined]
            module.normalizer = norm_mod.normalizer  # type: ignore[attr-defined]
            module._ufunc_postprocess = lambda r, _out, _c: r  # type: ignore[attr-defined]
            module.deco_binary_ufunc = lambda fn: (lambda x, y: fn(x, y))  # type: ignore[attr-defined]
            module.divmod = lambda x, y: (x // y, x % y)  # type: ignore[attr-defined]
            module._binary = ["add"]  # type: ignore[attr-defined]
            raise NameError("name 'name' is not defined")

    mod = types.ModuleType(TARGET_MODULE_NAME)
    _TorchNumpyUfuncsCompatLoader(_BrokenBytecodeOnlyLoader()).exec_module(mod)
    assert callable(getattr(mod, "add", None))
    assert callable(getattr(mod, "sin", None))
    assert mod.modf(7) == (0, 7)  # type: ignore[attr-defined]
    assert "add" in mod.__all__  # type: ignore[attr-defined]
    assert "sin" in mod.__all__  # type: ignore[attr-defined]
    assert "modf" in mod.__all__  # type: ignore[attr-defined]
    # Calling the fallback unary ufunc with a Python scalar exercises `@normalizer`
    import torch

    res = mod.sin(0.0)  # type: ignore[attr-defined]
    assert float(res.tensor if hasattr(res, "tensor") else res) == pytest.approx(0.0, abs=1e-6)


def test_install_torch_numpy_ufuncs_compat_hook_is_idempotent_at_index_zero() -> None:
    """`install_torch_numpy_ufuncs_compat_hook` registers one finder at `sys.meta_path[0]`."""
    original = list(sys.meta_path)
    try:
        sys.meta_path[:] = [
            f for f in sys.meta_path if not isinstance(f, _TorchNumpyUfuncsCompatFinder)
        ]
        assert install_torch_numpy_ufuncs_compat_hook() is True
        assert isinstance(sys.meta_path[0], _TorchNumpyUfuncsCompatFinder)
        assert install_torch_numpy_ufuncs_compat_hook() is False
        assert sum(isinstance(f, _TorchNumpyUfuncsCompatFinder) for f in sys.meta_path) == 1
        assert sys.meta_path[0].find_spec("some.unrelated.module") is None
    finally:
        sys.meta_path[:] = original
