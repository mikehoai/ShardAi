"""Security boundary tests for Issue #19: SSRF, local path confinement, P2P origin, and local IPC auth."""

from __future__ import annotations

from array import array
from pathlib import Path
import struct
from typing import Any
import uuid

from fastapi.testclient import TestClient
import httpx
import pytest

import main as main_module
from main import LocalNodeRuntime, app, runtime
import models.downloader as downloader_module
from models.downloader import GGUF_MAGIC, ModelDownloader
from models.shard_runner import ShardModelRunner
from p2p.serializer import deserialize_activation_tensor, serialize_activation_tensor
from shard_engine.schemas import NodeState, PeerNodeInfo, PeerRole, resolve_local_ipc_token
from tests._mock_runner import make_mock_runner

client = TestClient(app)


def _write_valid_gguf(target: Path, size: int = 1_100_000) -> Path:
    """Create a minimal valid GGUF binary file at `target`."""
    header = bytearray(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", 3, 0, 0))
    if size > len(header):
        header.extend(b"\x00" * (size - len(header)))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bytes(header))
    return target


def _make_downloader(
    tmp_path: Path,
    transport: httpx.AsyncBaseTransport | None = None,
    allowed_local_dirs: list[Path | str] | None = None,
) -> ModelDownloader:
    return ModelDownloader(
        cache_dir=tmp_path / "cache_models",
        models_dir=tmp_path / "models",
        catalog_cache_path=tmp_path / "models_cache.json",
        http_transport=transport,
        allowed_local_dirs=allowed_local_dirs,
    )


@pytest.fixture(autouse=True)
def isolate_runtime(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Reset runtime state and security env vars around each test."""
    orig_downloader = runtime.model_downloader
    orig_tracker = runtime.tracker_client
    monkeypatch.delenv("SHARDAI_LOCAL_IPC_TOKEN", raising=False)
    monkeypatch.delenv("SHARDAI_LOCAL_TOKEN", raising=False)
    monkeypatch.delenv("SHARDAI_ALLOWED_MODEL_DIRS", raising=False)
    runtime.session_token = None
    runtime.state = NodeState.STOPPED
    runtime.node_id = None
    runtime.peers = []
    yield
    monkeypatch.delenv("SHARDAI_LOCAL_IPC_TOKEN", raising=False)
    monkeypatch.delenv("SHARDAI_LOCAL_TOKEN", raising=False)
    if runtime.state != NodeState.STOPPED:
        client.post("/stop-node")
    runtime.model_downloader = orig_downloader
    runtime.tracker_client = orig_tracker
    runtime.session_token = None
    runtime.state = NodeState.STOPPED
    runtime.peers = []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1:8000/secret.gguf",
        "http://[::1]:8000/secret.gguf",
        "http://[::ffff:127.0.0.1]/secret.gguf",
        "http://localhost:9000/model.gguf",
        "http://169.254.169.254/latest/meta-data/model.gguf",
        "http://10.0.0.5/internal.gguf",
        "http://172.16.0.10/internal.gguf",
        "http://192.168.1.20/router.gguf",
        "http://metadata.google.internal/computeMetadata/v1/",
    ],
)
async def test_direct_url_rejects_ssrf_loopback_metadata_and_private_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blocked_url: str,
) -> None:
    """Direct URL downloads must reject loopback, link-local metadata, and private IP targets."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    called = False

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(status_code=200, content=b"GGUF" + b"\x00" * 1_100_000)

    downloader = _make_downloader(tmp_path, transport=httpx.MockTransport(_handler))

    with pytest.raises(PermissionError):
        downloader.resolve_direct_url_path(blocked_url)

    with pytest.raises(PermissionError):
        await downloader.ensure_model_downloaded(blocked_url, source_type="direct_url")

    assert called is False


@pytest.mark.asyncio
async def test_direct_url_rejects_public_hostname_resolving_to_private_ip_and_malicious_redirects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DNS resolution to private/metadata IPs and redirects to restricted IPs must be blocked."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")

    # Case 1: Hostname resolves via DNS to cloud metadata IP 169.254.169.254
    monkeypatch.setattr(
        downloader_module,
        "_resolve_hostname_ips",
        lambda _host, _port: ["169.254.169.254"],
    )
    called_dns = False

    def _dns_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called_dns
        called_dns = True
        return httpx.Response(status_code=200, content=b"GGUF")

    downloader_dns = _make_downloader(tmp_path / "dns", transport=httpx.MockTransport(_dns_handler))
    with pytest.raises(PermissionError, match="restricted IP"):
        await downloader_dns.ensure_model_downloaded(
            "https://models.public.example/evil.gguf",
            source_type="direct_url",
        )
    assert called_dns is False

    # Case 2: Public domain resolves to public IP, then returns 302 redirect to 169.254.169.254 / 127.0.0.1
    monkeypatch.setattr(
        downloader_module,
        "_resolve_hostname_ips",
        lambda host, _port: ["93.184.216.34"] if host == "models.public.example" else ["127.0.0.1"],
    )
    seen_urls: list[str] = []

    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if (
            str(request.url).startswith("https://93.184.216.34/")
            and request.headers.get("host") == "models.public.example"
            and request.extensions.get("sni_hostname") == "models.public.example"
        ):
            return httpx.Response(
                status_code=302,
                headers={"Location": "http://169.254.169.254/latest/meta-data"},
            )
        return httpx.Response(status_code=200, content=b"SECRET")

    downloader_redir = _make_downloader(
        tmp_path / "redir",
        transport=httpx.MockTransport(_redirect_handler),
    )
    with pytest.raises(PermissionError):
        await downloader_redir.ensure_model_downloaded(
            "https://models.public.example/start.gguf",
            source_type="direct_url",
        )
    assert seen_urls == ["https://93.184.216.34/start.gguf"]


@pytest.mark.asyncio
async def test_local_file_enforces_approved_root_confinement_and_gguf_magic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`local_file` must reject traversal/outside files and non-GGUF binaries, while allowing approved roots."""
    downloader = _make_downloader(tmp_path)

    outside_dir = tmp_path / "outside"
    outside_gguf = _write_valid_gguf(outside_dir / "secret-model.gguf", size=128)
    inside_gguf = _write_valid_gguf(downloader.models_dir / "allowed-model.gguf", size=128)
    bad_magic_inside = downloader.models_dir / "not-gguf.gguf"
    bad_magic_inside.write_bytes(b"<!DOCTYPE html>not gguf")

    # Outside file rejected via ensure_model_downloaded
    with pytest.raises(PermissionError, match="outside approved model directories"):
        await downloader.ensure_model_downloaded(str(outside_gguf), source_type="local_file")

    # Relative path traversal escaping models_dir rejected
    traversal_path = str(downloader.models_dir / ".." / "outside" / "secret-model.gguf")
    with pytest.raises(PermissionError, match="outside approved model directories"):
        await downloader.ensure_model_downloaded(traversal_path, source_type="local_file")

    # Non-GGUF inside approved root rejected
    with pytest.raises(ValueError, match="missing 4-byte GGUF magic header"):
        await downloader.ensure_model_downloaded(str(bad_magic_inside), source_type="local_file")

    # Valid GGUF inside models_dir succeeds
    resolved_ok = await downloader.ensure_model_downloaded(str(inside_gguf), source_type="local_file")
    assert resolved_ok == inside_gguf.resolve()

    # Explicitly allowed directory via SHARDAI_ALLOWED_MODEL_DIRS succeeds
    monkeypatch.setenv("SHARDAI_ALLOWED_MODEL_DIRS", str(outside_dir))
    resolved_env = await downloader.ensure_model_downloaded(
        str(outside_gguf), source_type="local_file"
    )
    assert resolved_env == outside_gguf.resolve()

    # HTTP endpoints also reject outside local_file with 403 Forbidden
    monkeypatch.delenv("SHARDAI_ALLOWED_MODEL_DIRS", raising=False)
    runtime.model_downloader = downloader
    stream_res = client.get(
        "/models/download-stream",
        params={"model_id": str(outside_gguf), "source_type": "local_file"},
    )
    assert stream_res.status_code == 403

    start_res = client.post(
        "/start-node",
        json={
            "node_id": "traversal-test-node",
            "model_id": str(outside_gguf),
            "source_type": "local_file",
            "network_mode": "lan",
            "ram_gb": 4,
        },
    )
    assert start_res.status_code == 403


@pytest.mark.asyncio
async def test_p2p_activation_rejects_unauthorized_origin_before_outgoing_tcp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tail/middle node must reject activation frames with unverified origin_ip/port before send_activations."""
    sent_targets: list[tuple[str, int]] = []

    async def _spy_send_activations(
        peer_ip: str,
        byte_stream: bytes,
        peer_port: int = 49152,
        timeout_seconds: float = 10.0,
    ) -> float:
        sent_targets.append((peer_ip, peer_port))
        return 1.0

    monkeypatch.setattr(main_module, "send_activations", _spy_send_activations)

    tail = LocalNodeRuntime()
    tail.state = NodeState.RUNNING
    tail.shard_layer_start = 16
    tail.shard_layer_end = 31
    tail.total_layers = 32
    tail.model_runner = make_mock_runner(
        shard_layer_start=16,
        shard_layer_end=31,
        total_layers=32,
    )

    tensor_bytes = array("f", [0.1] * 16).tobytes()
    req_id = str(uuid.uuid4())

    def _make_frame(origin_ip: str, origin_port: int) -> Any:
        raw = serialize_activation_tensor(
            tensor_data=tensor_bytes,
            shape=(1, 16),
            request_id=req_id,
            origin_ip=origin_ip,
            origin_port=origin_port,
            current_layer=15,
            total_layers=32,
            step_index=0,
            max_tokens=4,
        )
        return deserialize_activation_tensor(raw)

    # 1. Empty peer routing table -> reject even 127.0.0.1
    tail.peers = []
    with pytest.raises(RuntimeError, match="unauthorized origin"):
        await tail.handle_incoming_activation(_make_frame("127.0.0.1", 49152))
    assert sent_targets == []

    # 2. Register legitimate head node (layers 0..15) and another middle node
    tail.peers = [
        PeerNodeInfo(
            peer_id="legit-head",
            ip_address="127.0.0.1",
            port=49501,
            shard_layer_start=0,
            shard_layer_end=15,
            role=PeerRole.PRIMARY,
        ),
        PeerNodeInfo(
            peer_id="other-peer",
            ip_address="203.0.113.50",
            port=49502,
            shard_layer_start=8,
            shard_layer_end=15,
            role=PeerRole.BACKUP,
        ),
    ]

    # Spoofed private/metadata target IP or mismatched port must be rejected without TCP send
    for bad_ip, bad_port in [
        ("169.254.169.254", 80),
        ("10.0.0.99", 6379),
        ("127.0.0.1", 9999),
        ("203.0.113.50", 49502),
    ]:
        with pytest.raises(RuntimeError, match="unauthorized origin"):
            await tail.handle_incoming_activation(_make_frame(bad_ip, bad_port))
    assert sent_targets == []

    # 3. Authorized head node origin succeeds and sends token back to head
    await tail.handle_incoming_activation(_make_frame("127.0.0.1", 49501))
    assert sent_targets == [("127.0.0.1", 49501)]


def test_local_ipc_token_enforcement_on_mutating_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When SHARDAI_LOCAL_IPC_TOKEN is set, mutating local endpoints require X-ShardAi-Local-Token."""
    monkeypatch.setenv("SHARDAI_LOCAL_IPC_TOKEN", "local-secret-token-xyz")
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")

    # Missing or wrong token returns 401
    assert (
        client.get(
            "/models/download-stream",
            params={"model_id": "Qwen/Qwen2.5-7B-Instruct"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/start-node",
            headers={"X-ShardAi-Local-Token": "wrong-token"},
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "network_mode": "lan", "ram_gb": 4},
        ).status_code
        == 401
    )
    assert client.post("/stop-node").status_code == 401
    assert (
        client.post(
            "/peers/register",
            json={
                "peer_id": "p1",
                "ip_address": "127.0.0.1",
                "port": 49152,
                "shard_layer_start": 0,
                "shard_layer_end": 15,
            },
        ).status_code
        == 401
    )

    # Correct X-ShardAi-Local-Token succeeds
    valid_headers = {"X-ShardAi-Local-Token": "local-secret-token-xyz"}
    reg_res = client.post(
        "/peers/register",
        headers=valid_headers,
        json={
            "peer_id": "p1",
            "ip_address": "127.0.0.1",
            "port": 49152,
            "shard_layer_start": 0,
            "shard_layer_end": 15,
        },
    )
    assert reg_res.status_code == 200
    assert len(reg_res.json()) == 1

    stop_res = client.post("/stop-node", headers=valid_headers)
    assert stop_res.status_code == 200


def test_local_ipc_token_alias_and_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SHARDAI_LOCAL_TOKEN acts as an alias, while SHARDAI_LOCAL_IPC_TOKEN takes precedence."""
    assert resolve_local_ipc_token({}) is None
    assert resolve_local_ipc_token({"SHARDAI_LOCAL_IPC_TOKEN": "   "}) is None
    assert resolve_local_ipc_token({"SHARDAI_LOCAL_TOKEN": " alias-tok "}) == "alias-tok"
    assert (
        resolve_local_ipc_token(
            {
                "SHARDAI_LOCAL_IPC_TOKEN": "  ",
                "SHARDAI_LOCAL_TOKEN": "alias-tok",
            }
        )
        == "alias-tok"
    )
    assert (
        resolve_local_ipc_token(
            {
                "SHARDAI_LOCAL_IPC_TOKEN": "primary-tok",
                "SHARDAI_LOCAL_TOKEN": "alias-tok",
            }
        )
        == "primary-tok"
    )

    # Alias SHARDAI_LOCAL_TOKEN enforces auth on mutating endpoints
    monkeypatch.delenv("SHARDAI_LOCAL_IPC_TOKEN", raising=False)
    monkeypatch.setenv("SHARDAI_LOCAL_TOKEN", "alias-secret-456")

    assert client.post("/stop-node").status_code == 401
    assert (
        client.post(
            "/stop-node", headers={"X-ShardAi-Local-Token": "alias-secret-456"}
        ).status_code
        == 200
    )

    # When both are set, SHARDAI_LOCAL_IPC_TOKEN takes precedence over SHARDAI_LOCAL_TOKEN
    monkeypatch.setenv("SHARDAI_LOCAL_IPC_TOKEN", "canonical-secret-789")
    assert (
        client.post(
            "/stop-node", headers={"X-ShardAi-Local-Token": "alias-secret-456"}
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/stop-node", headers={"X-ShardAi-Local-Token": "canonical-secret-789"}
        ).status_code
        == 200
    )


def test_status_redacts_session_token_without_valid_ipc_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /status redacts session_token when IPC auth is enabled and header is missing/invalid."""
    runtime.state = NodeState.RUNNING
    runtime.node_id = "node-status-redaction"
    runtime.model_id = "Qwen/Qwen2.5-7B-Instruct"
    runtime.session_token = "sk-shard-secret-bearer-token"

    # 1. With no local IPC token configured, /status exposes session_token for local desktop/CLI UX
    unprotected = client.get("/status")
    assert unprotected.status_code == 200
    assert unprotected.json()["session_token"] == "sk-shard-secret-bearer-token"

    # 2. With SHARDAI_LOCAL_IPC_TOKEN configured, unauthenticated or wrong-header /status redacts token
    monkeypatch.setenv("SHARDAI_LOCAL_IPC_TOKEN", "ipc-status-secret")

    no_header = client.get("/status")
    assert no_header.status_code == 200
    assert no_header.json()["state"] == "RUNNING"
    assert no_header.json()["session_token"] is None

    wrong_header = client.get(
        "/status", headers={"X-ShardAi-Local-Token": "wrong-ipc-secret"}
    )
    assert wrong_header.status_code == 200
    assert wrong_header.json()["session_token"] is None

    valid_header = client.get(
        "/status", headers={"X-ShardAi-Local-Token": "ipc-status-secret"}
    )
    assert valid_header.status_code == 200
    assert valid_header.json()["session_token"] == "sk-shard-secret-bearer-token"

    # 3. Alias SHARDAI_LOCAL_TOKEN also gates session_token disclosure on /status
    monkeypatch.delenv("SHARDAI_LOCAL_IPC_TOKEN", raising=False)
    monkeypatch.setenv("SHARDAI_LOCAL_TOKEN", "ipc-alias-status-secret")

    assert client.get("/status").json()["session_token"] is None
    assert (
        client.get(
            "/status", headers={"X-ShardAi-Local-Token": "ipc-alias-status-secret"}
        ).json()["session_token"]
        == "sk-shard-secret-bearer-token"
    )


def test_ipc_token_enforcement_on_check_join_and_list_peers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #114: POST /rooms/check-join and GET /peers enforce SHARDAI_LOCAL_IPC_TOKEN when set."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    monkeypatch.setattr(
        runtime,
        "peers",
        [
            PeerNodeInfo(
                peer_id="peer-1",
                ip_address="198.51.100.10",
                port=49152,
                shard_layer_start=16,
                shard_layer_end=31,
                p2p_endpoint_id="peer-endpoint-1",
                p2p_ticket="peer-ticket-1",
            )
        ],
    )
    check_join_payload = {
        "room_id": "public",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "network_mode": "lan",
    }

    # 1. Unset SHARDAI_LOCAL_IPC_TOKEN: both endpoints succeed without X-ShardAi-Local-Token
    unprotected_join = client.post("/rooms/check-join", json=check_join_payload)
    assert unprotected_join.status_code == 200
    assert unprotected_join.json()["allowed"] is True

    unprotected_peers = client.get("/peers")
    assert unprotected_peers.status_code == 200
    assert len(unprotected_peers.json()) == 1
    assert unprotected_peers.json()[0]["p2p_ticket"] == "peer-ticket-1"

    # 2. Set SHARDAI_LOCAL_IPC_TOKEN: unauthenticated or wrong-header calls return 401
    monkeypatch.setenv("SHARDAI_LOCAL_IPC_TOKEN", "ipc-route-secret-114")

    assert client.post("/rooms/check-join", json=check_join_payload).status_code == 401
    assert (
        client.post(
            "/rooms/check-join",
            headers={"X-ShardAi-Local-Token": "wrong-token"},
            json=check_join_payload,
        ).status_code
        == 401
    )
    assert client.get("/peers").status_code == 401
    assert (
        client.get(
            "/peers", headers={"X-ShardAi-Local-Token": "wrong-token"}
        ).status_code
        == 401
    )

    # 3. Valid X-ShardAi-Local-Token succeeds on both endpoints
    valid_headers = {"X-ShardAi-Local-Token": "ipc-route-secret-114"}
    auth_join = client.post(
        "/rooms/check-join", headers=valid_headers, json=check_join_payload
    )
    assert auth_join.status_code == 200
    assert auth_join.json()["allowed"] is True

    auth_peers = client.get("/peers", headers=valid_headers)
    assert auth_peers.status_code == 200
    assert len(auth_peers.json()) == 1
    assert auth_peers.json()[0]["peer_id"] == "peer-1"
    assert auth_peers.json()[0]["p2p_ticket"] == "peer-ticket-1"


def test_status_redacts_sensitive_metadata_when_unauthenticated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #114: GET /status redacts peers, paths, IPs, endpoint IDs, and private/unlisted room_id."""
    monkeypatch.setattr(runtime, "state", NodeState.RUNNING)
    monkeypatch.setattr(runtime, "node_id", "node-114-redaction")
    monkeypatch.setattr(runtime, "model_id", "Qwen/Qwen2.5-7B-Instruct")
    monkeypatch.setattr(runtime, "model_path", "/Users/alice/models/qwen.gguf")
    monkeypatch.setattr(runtime, "mmproj_path", "/Users/alice/models/mmproj.gguf")
    monkeypatch.setattr(runtime, "public_ip", "203.0.113.42")
    monkeypatch.setattr(runtime, "session_token", "sk-shard-secret-114")
    monkeypatch.setattr(runtime, "room_id", "secret-room-114")
    monkeypatch.setattr(runtime, "is_private", True)
    monkeypatch.setattr(runtime, "is_unlisted", False)
    monkeypatch.setattr(
        type(runtime.quic_transport),
        "endpoint_id",
        property(lambda _self: "iroh-local-ep-114"),
    )
    monkeypatch.setattr(
        runtime,
        "peers",
        [
            PeerNodeInfo(
                peer_id="peer-114",
                ip_address="198.51.100.77",
                port=49155,
                shard_layer_start=16,
                shard_layer_end=31,
                p2p_endpoint_id="peer-iroh-ep-114",
                p2p_ticket="peer-secret-ticket-114",
            )
        ],
    )

    # 1. With SHARDAI_LOCAL_IPC_TOKEN unset, full metadata is returned
    unprotected = client.get("/status")
    assert unprotected.status_code == 200
    unprotected_json = unprotected.json()
    assert unprotected_json["session_token"] == "sk-shard-secret-114"
    assert len(unprotected_json["peers"]) == 1
    assert unprotected_json["room_id"] == "secret-room-114"
    assert unprotected_json["model_path"] == "/Users/alice/models/qwen.gguf"
    assert unprotected_json["mmproj_path"] == "/Users/alice/models/mmproj.gguf"
    assert unprotected_json["public_ip"] == "203.0.113.42"
    assert unprotected_json["p2p_endpoint_id"] == "iroh-local-ep-114"

    # 2. With SHARDAI_LOCAL_IPC_TOKEN set, unauthenticated /status redacts sensitive fields
    monkeypatch.setenv("SHARDAI_LOCAL_IPC_TOKEN", "ipc-status-secret-114")

    for headers in ({}, {"X-ShardAi-Local-Token": "wrong-token"}):
        redacted = client.get("/status", headers=headers)
        assert redacted.status_code == 200
        body = redacted.json()
        assert body["state"] == "RUNNING"
        assert body["node_id"] == "node-114-redaction"
        assert body["connected_peers_count"] == 1
        assert body["session_token"] is None
        assert body["peers"] == []
        assert body["room_id"] is None
        assert body["model_path"] is None
        assert body["mmproj_path"] is None
        assert body["public_ip"] is None
        assert body["p2p_endpoint_id"] is None

    # Unlisted room_id is also redacted when unauthenticated
    monkeypatch.setattr(runtime, "is_private", False)
    monkeypatch.setattr(runtime, "is_unlisted", True)
    assert client.get("/status").json()["room_id"] is None

    # Public/listed room_id is preserved when unauthenticated
    monkeypatch.setattr(runtime, "is_unlisted", False)
    monkeypatch.setattr(runtime, "room_id", "public-room-114")
    public_redacted = client.get("/status").json()
    assert public_redacted["room_id"] == "public-room-114"
    assert public_redacted["peers"] == []
    assert public_redacted["session_token"] is None

    # 3. Valid X-ShardAi-Local-Token restores all metadata
    monkeypatch.setattr(runtime, "is_private", True)
    monkeypatch.setattr(runtime, "room_id", "secret-room-114")
    authed = client.get(
        "/status", headers={"X-ShardAi-Local-Token": "ipc-status-secret-114"}
    )
    assert authed.status_code == 200
    authed_json = authed.json()
    assert authed_json["session_token"] == "sk-shard-secret-114"
    assert len(authed_json["peers"]) == 1
    assert authed_json["peers"][0]["p2p_ticket"] == "peer-secret-ticket-114"
    assert authed_json["peers"][0]["p2p_endpoint_id"] == "peer-iroh-ep-114"
    assert authed_json["peers"][0]["ip_address"] == "198.51.100.77"
    assert authed_json["room_id"] == "secret-room-114"
    assert authed_json["model_path"] == "/Users/alice/models/qwen.gguf"
    assert authed_json["mmproj_path"] == "/Users/alice/models/mmproj.gguf"
    assert authed_json["public_ip"] == "203.0.113.42"
    assert authed_json["p2p_endpoint_id"] == "iroh-local-ep-114"
