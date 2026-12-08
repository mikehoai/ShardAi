"""Regression tests for Issue #127: LAN seeder auth, async I/O, JSON safety, and integrity."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import httpx
import pytest

import main
from models.downloader import (
    MIN_ONLINE_GGUF_BYTES,
    ModelDownloader,
    _save_shard_manifest,
    is_partial_gguf_shard,
)
from p2p.lan_seeder import (
    LanModelSeeder,
    LanSeedHttpServer,
    SeedFileEntry,
    SeedManifestResponse,
    _fast_sha256_prefix,
    compute_lan_seed_token,
    try_prefetch_from_lan_peers,
    verify_lan_seed_token,
)
from p2p.mdns_discovery import (
    compute_lan_beacon_auth_token,
    verify_lan_beacon_auth_token,
)
from shard_engine.schemas import NodeState
from shard_engine.tracker_client import hash_room_key
from tests.test_split_gguf_support import _build_minimal_header_gguf


def test_lan_seed_room_hash_uses_room_key_hash_for_private_rooms() -> None:
    """Private rooms derive LAN seed HMAC keys from `room_key_hash`, never plaintext `room_id`."""
    room_id = "secret-office-room"
    secret_key_hash = hash_room_key("correct-horse-battery-staple")
    assert secret_key_hash is not None

    resolved_private = main._resolve_lan_seed_room_hash_for_room(
        room_id,
        room_key_hash=secret_key_hash,
        is_private=True,
    )
    assert resolved_private == secret_key_hash

    forged_from_room_id = compute_lan_seed_token(
        hashlib.sha256(room_id.encode("utf-8")).hexdigest()
    )
    forged_from_hash_room_key = compute_lan_seed_token(hash_room_key(room_id) or "")
    forged_from_public = compute_lan_seed_token(hash_room_key("public") or "")
    valid_token = compute_lan_seed_token(secret_key_hash)

    assert verify_lan_seed_token(valid_token, resolved_private) is True
    assert verify_lan_seed_token(forged_from_room_id, resolved_private) is False
    assert verify_lan_seed_token(forged_from_hash_room_key, resolved_private) is False
    assert verify_lan_seed_token(forged_from_public, resolved_private) is False

    # Private room without a key hash must fail closed (never fall back to room_id).
    missing_private_hash = main._resolve_lan_seed_room_hash_for_room(
        room_id,
        room_key_hash=None,
        is_private=True,
    )
    assert missing_private_hash == ""
    assert verify_lan_seed_token(forged_from_room_id, missing_private_hash) is False

    # Public room still derives deterministically from room_id.
    resolved_public = main._resolve_lan_seed_room_hash_for_room(
        "public-lobby",
        room_key_hash=None,
        is_private=False,
    )
    assert resolved_public == hash_room_key("public-lobby")


def test_lan_beacon_auth_token_binds_seed_port_and_rejects_tampering() -> None:
    """`compute_lan_beacon_auth_token` and `_extract_lan_seed_urls` bind `seed_port` strictly."""
    key_hash = hash_room_key("room-secret-seed-port")
    assert key_hash is not None

    tok = compute_lan_beacon_auth_token(
        key_hash,
        room_id="priv-seed",
        node_id="peer-seed-1",
        model="Qwen/Qwen2.5-7B-Instruct",
        p2p_port=49152,
        shard_layer_start=0,
        shard_layer_end=15,
        ip_address="192.168.1.25",
        seed_port=51234,
    )
    beacon: dict[str, Any] = {
        "node_id": "peer-seed-1",
        "room_id": "priv-seed",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "ip_address": "192.168.1.25",
        "p2p_port": 49152,
        "seed_port": 51234,
        "shard_layer_start": 0,
        "shard_layer_end": 15,
        "is_private": True,
        "room_auth_token": tok,
    }
    assert verify_lan_beacon_auth_token(beacon, key_hash) is True
    assert main._extract_lan_seed_urls(
        [beacon],
        room_id="priv-seed",
        self_node_id="self-node",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        is_private=True,
        room_key_hash=key_hash,
    ) == ["http://192.168.1.25:51234"]

    # Tampering seed_port, removing seed_port, or injecting invalid types must fail verification.
    for mutated in (
        {**beacon, "seed_port": 59999},
        {**beacon, "seed_port": True},
        {**beacon, "seed_port": "bad"},
        {k: v for k, v in beacon.items() if k != "seed_port"},
    ):
        assert verify_lan_beacon_auth_token(mutated, key_hash) is False
        assert (
            main._extract_lan_seed_urls(
                [mutated],
                room_id="priv-seed",
                self_node_id="self-node",
                model_id="Qwen/Qwen2.5-7B-Instruct",
                is_private=True,
                room_key_hash=key_hash,
            )
            == []
        )

    # Beacon signed without seed_port cannot have a seed_port injected afterward.
    no_seed_tok = compute_lan_beacon_auth_token(
        key_hash,
        room_id="priv-seed",
        node_id="peer-seed-2",
        model="Qwen/Qwen2.5-7B-Instruct",
        p2p_port=49152,
        shard_layer_start=0,
        shard_layer_end=15,
        ip_address="192.168.1.26",
    )
    injected = {
        "node_id": "peer-seed-2",
        "room_id": "priv-seed",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "ip_address": "192.168.1.26",
        "p2p_port": 49152,
        "seed_port": 51235,
        "shard_layer_start": 0,
        "shard_layer_end": 15,
        "is_private": True,
        "room_auth_token": no_seed_tok,
    }
    assert verify_lan_beacon_auth_token(injected, key_hash) is False


@pytest.mark.asyncio
async def test_fastapi_seed_endpoints_reject_stopped_node_even_with_public_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/p2p/seed/manifest` and `/p2p/seed/file` must reject requests when node is STOPPED."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "model.gguf").write_bytes(b"GGUF\x03\x00\x00\x00" + b"A" * 64)

    rt = main.LocalNodeRuntime()
    rt.state = NodeState.STOPPED
    monkeypatch.setattr(main, "runtime", rt)
    monkeypatch.setattr(rt.model_downloader, "models_dir", models_dir)

    public_tok = compute_lan_seed_token(main._resolve_lan_seed_room_hash_for_room("public"))
    client = TestClient(main.app)

    man_resp = client.get("/p2p/seed/manifest", headers={"X-ShardAi-Room-Auth": public_tok})
    assert man_resp.status_code == 503

    file_resp = client.get(
        "/p2p/seed/file",
        params={"rel_path": "model.gguf"},
        headers={"X-ShardAi-Room-Auth": public_tok},
    )
    assert file_resp.status_code == 503


@pytest.mark.asyncio
async def test_private_room_start_node_binds_seed_port_and_derives_seed_auth_from_key_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Private `/start-node` configures LAN seed server/downloader with `room_key_hash` and binds `seed_port`."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    monkeypatch.setenv("SHARDAI_TRACKER_ENABLED", "false")

    rt = main.LocalNodeRuntime()
    models_dir = (tmp_path / "dl_models").resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "qwen-priv-lan.gguf").write_bytes(b"GGUF\x03\x00\x00\x00" + b"Z" * 128)
    rt.model_downloader = ModelDownloader(
        cache_dir=tmp_path / "dl_cache",
        models_dir=models_dir,
        catalog_cache_path=tmp_path / "dl_cat.json",
    )
    monkeypatch.setattr(main, "runtime", rt)

    room_key = "top-secret-room-pass"
    room_key_hash = hash_room_key(room_key)
    assert room_key_hash is not None
    peer_token = compute_lan_beacon_auth_token(
        room_key_hash,
        room_id="priv-office",
        node_id="seeder-priv-1",
        model="qwen-priv-lan",
        p2p_port=49280,
        shard_layer_start=0,
        shard_layer_end=15,
        ip_address="127.0.0.1",
        seed_port=51333,
    )

    async def _fake_beacons(**_kwargs: object) -> list[dict[str, object]]:
        return [
            {
                "node_id": "seeder-priv-1",
                "room_id": "priv-office",
                "model": "qwen-priv-lan",
                "ram_gb": 16.0,
                "is_private": True,
                "p2p_port": 49280,
                "seed_port": 51333,
                "shard_layer_start": 0,
                "shard_layer_end": 15,
                "total_layers": 32,
                "role": "primary",
                "ip_address": "127.0.0.1",
                "room_auth_token": peer_token,
            }
        ]

    advertised: list[Any] = []

    async def _capture_advertise(beacon: Any) -> None:
        advertised.append(beacon)

    async def _noop_async(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(main, "_scan_all_lan_beacons", _fake_beacons)
    monkeypatch.setattr(main.lan_mdns_service, "start_advertising", _capture_advertise)
    monkeypatch.setattr(main.zeroconf_discovery, "start_advertising", _noop_async)
    monkeypatch.setattr(rt, "start_coverage_monitor", lambda *_a, **_kw: None)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app),
        base_url="http://testserver",
    ) as asgi_client:
        try:
            res = await asgi_client.post(
                "/start-node",
                json={
                    "node_id": "worker-priv-2",
                    "model_id": "qwen-priv-lan",
                    "source_type": "huggingface",
                    "network_mode": "lan",
                    "room_id": "priv-office",
                    "room_key": room_key,
                    "ram_gb": 8,
                    "p2p_listen_port": 49281,
                },
            )
            assert res.status_code == 200, res.text
            assert rt.lan_seed_port is not None and rt.lan_seed_port > 0
            assert rt.model_downloader._lan_seed_token == compute_lan_seed_token(room_key_hash)
            assert rt.model_downloader._lan_seed_token != compute_lan_seed_token(
                hash_room_key("priv-office") or ""
            )

            # Beacon advertised by this node must verify with its bound seed_port
            assert advertised
            b = advertised[-1]
            assert b.seed_port == rt.lan_seed_port
            assert verify_lan_beacon_auth_token(
                {
                    "node_id": b.node_id,
                    "room_id": b.room_id,
                    "model": b.model,
                    "ip_address": "127.0.0.1",
                    "p2p_port": b.p2p_port,
                    "seed_port": b.seed_port,
                    "shard_layer_start": b.shard_layer_start,
                    "shard_layer_end": b.shard_layer_end,
                    "room_auth_token": b.room_auth_tokens_by_ip["127.0.0.1"],
                },
                room_key_hash,
            )

            # Live LanSeedHttpServer rejects room_id-forged token and accepts room_key_hash token
            forged_tok = compute_lan_seed_token(hashlib.sha256(b"priv-office").hexdigest())
            valid_tok = compute_lan_seed_token(room_key_hash)
            async with httpx.AsyncClient(timeout=5.0) as hc:
                bad = await hc.get(
                    f"http://127.0.0.1:{rt.lan_seed_port}/p2p/seed/manifest",
                    headers={"X-ShardAi-Room-Auth": forged_tok},
                )
                assert bad.status_code == 403
                ok = await hc.get(
                    f"http://127.0.0.1:{rt.lan_seed_port}/p2p/seed/manifest",
                    headers={"X-ShardAi-Room-Auth": valid_tok},
                )
                assert ok.status_code == 200
        finally:
            stop_res = await asgi_client.post("/stop-node")
            assert stop_res.status_code == 200


@pytest.mark.asyncio
async def test_lan_seed_server_offloads_io_to_thread_and_returns_valid_json_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`LanSeedHttpServer` offloads blocking I/O via `to_thread` and escapes JSON error bodies."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    big_file = models_dir / "stream-test.gguf"
    payload = b"GGUF\x03\x00\x00\x00" + b"X" * (1024 * 1024)
    big_file.write_bytes(payload)

    room_hash = hash_room_key("async-room-key")
    assert room_hash is not None
    tok = compute_lan_seed_token(room_hash)

    to_thread_calls: list[str] = []
    orig_to_thread = asyncio.to_thread

    async def _tracked_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        to_thread_calls.append(getattr(func, "__name__", repr(func)))
        return await orig_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _tracked_to_thread)

    srv = LanSeedHttpServer(
        models_dir=models_dir,
        peer_id_fn=lambda: "peer-async",
        room_id_fn=lambda: "async-room",
        room_hash_fn=lambda: room_hash,
    )
    port = await srv.start(bind_host="127.0.0.1", port=0)
    base_url = f"http://127.0.0.1:{port}"
    try:
        async with httpx.AsyncClient(timeout=5.0) as hc:
            man = await hc.get(f"{base_url}/p2p/seed/manifest", headers={"X-ShardAi-Room-Auth": tok})
            assert man.status_code == 200

            # Malicious Range header with quotes/backslashes must yield valid JSON 416.
            bad_range = await hc.get(
                f"{base_url}/p2p/seed/file",
                params={"rel_path": "stream-test.gguf"},
                headers={"X-ShardAi-Room-Auth": tok, "Range": 'bytes="injected\\quote'},
            )
            assert bad_range.status_code == 416
            parsed_416 = json.loads(bad_range.text)
            assert "Unsupported Range header" in parsed_416["detail"]

            # Malicious rel_path with quotes/backslashes must yield valid JSON 403.
            bad_ext = await hc.get(
                f"{base_url}/p2p/seed/file",
                params={"rel_path": 'evil"file\\name.bin'},
                headers={"X-ShardAi-Room-Auth": tok},
            )
            assert bad_ext.status_code == 403
            parsed_403 = json.loads(bad_ext.text)
            assert "not shareable" in parsed_403["detail"]

            # Stream full file while ensuring event-loop heartbeats remain unblocked.
            heartbeat_ticks = 0

            async def _ticker() -> None:
                nonlocal heartbeat_ticks
                for _ in range(5):
                    await asyncio.sleep(0.001)
                    heartbeat_ticks += 1

            tick_task = asyncio.create_task(_ticker())
            dl_resp = await hc.get(
                f"{base_url}/p2p/seed/file",
                params={"rel_path": "stream-test.gguf"},
                headers={"X-ShardAi-Room-Auth": tok},
            )
            await tick_task
            assert dl_resp.status_code == 200
            assert dl_resp.content == payload
            assert heartbeat_ticks == 5

        assert "build_manifest" in to_thread_calls
        assert "resolve_safe_file" in to_thread_calls
        assert "_open_and_seek" in to_thread_calls
        assert "read" in to_thread_calls
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_lan_seeder_repo_scoped_mmproj_prevents_cross_repo_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mmproj-F16.gguf` from repo A must never be matched or prefetched for repo B."""
    peer_models = tmp_path / "peer_models"
    local_models = tmp_path / "local_models"
    peer_models.mkdir(parents=True)
    local_models.mkdir(parents=True)

    repo_a_mmproj = peer_models / "orgA_model-a" / "mmproj-F16.gguf"
    repo_a_mmproj.parent.mkdir(parents=True)
    repo_a_bytes = b"GGUF\x03\x00\x00\x00" + b"A" * 2048
    repo_a_mmproj.write_bytes(repo_a_bytes)

    room_hash = "repo-scope-room-hash"
    tok = compute_lan_seed_token(room_hash)
    srv = LanSeedHttpServer(
        models_dir=peer_models,
        peer_id_fn=lambda: "peer-a",
        room_id_fn=lambda: "vision-lan",
        room_hash_fn=lambda: room_hash,
    )
    port = await srv.start(bind_host="127.0.0.1", port=0)
    base_url = f"http://127.0.0.1:{port}"
    try:
        # Direct prefetch with bare filename or different repo path must NOT match repo A's file.
        bare_dest = local_models / "mmproj-F16.gguf"
        assert (
            await try_prefetch_from_lan_peers(
                peer_urls=[base_url],
                target_filename="mmproj-F16.gguf",
                dest_path=bare_dest,
                room_auth_token=tok,
            )
            is None
        )
        assert not bare_dest.exists()

        repo_b_dest = local_models / "orgB_model-b" / "mmproj-F16.gguf"
        assert (
            await try_prefetch_from_lan_peers(
                peer_urls=[base_url],
                target_filename="orgB_model-b/mmproj-F16.gguf",
                dest_path=repo_b_dest,
                room_auth_token=tok,
            )
            is None
        )
        assert not repo_b_dest.exists()

        # Downloader `_ensure_mmproj_downloaded` for orgB/model-b falls back to HF instead of taking orgA's file.
        dl = ModelDownloader(
            cache_dir=tmp_path / "dl_cache",
            models_dir=local_models,
            catalog_cache_path=tmp_path / "cat.json",
        )
        dl.configure_lan_seed_peers([base_url], tok)
        monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")

        hf_downloads: list[tuple[str, str]] = []
        repo_b_bytes = b"GGUF\x03\x00\x00\x00" + b"B" * (MIN_ONLINE_GGUF_BYTES + 128)

        def _fake_hf_download(*, repo_id: str, filename: str, local_dir: str, **_kw: Any) -> str:
            hf_downloads.append((repo_id, filename))
            out = Path(local_dir) / filename
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(repo_b_bytes)
            return str(out)

        monkeypatch.setattr("models.downloader.hf_hub_download", _fake_hf_download)
        mmproj_b = await dl._ensure_mmproj_downloaded(
            model_id="orgB/model-b",
            repo_id="orgB/model-b",
            mmproj_filename="mmproj-F16.gguf",
            repo_files=["model.gguf", "mmproj-F16.gguf"],
            is_vision_catalog=True,
            _emit=lambda _evt: None,
        )
        assert hf_downloads == [("orgB/model-b", "mmproj-F16.gguf")]
        assert mmproj_b is not None
        assert mmproj_b.read_bytes() == repo_b_bytes

        # Matching repo A succeeds over LAN without calling HF.
        repo_a_large = b"GGUF\x03\x00\x00\x00" + b"A" * (MIN_ONLINE_GGUF_BYTES + 128)
        repo_a_mmproj.write_bytes(repo_a_large)
        hf_downloads.clear()
        mmproj_a = await dl._ensure_mmproj_downloaded(
            model_id="orgA/model-a",
            repo_id="orgA/model-a",
            mmproj_filename="mmproj-F16.gguf",
            repo_files=["model.gguf", "mmproj-F16.gguf"],
            is_vision_catalog=True,
            _emit=lambda _evt: None,
        )
        assert hf_downloads == []
        assert mmproj_a is not None
        assert mmproj_a.read_bytes() == repo_a_large
    finally:
        await srv.stop()


@pytest.mark.asyncio
async def test_partial_shard_excluded_from_lan_seeder_and_wants_hf_range_takes_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial GGUF shards are never seeded, and `wants_hf_range` runs before full-file LAN prefetch."""
    peer_models = tmp_path / "peer_models"
    local_models = tmp_path / "local_models"
    peer_models.mkdir(parents=True)
    local_models.mkdir(parents=True)

    # Peer has a partial shard for model-partial.gguf and a complete file for model-complete.gguf.
    partial_file = peer_models / "model-partial.gguf"
    _build_minimal_header_gguf(partial_file, block_count=8, pad_to_bytes=MIN_ONLINE_GGUF_BYTES + 4096)
    _save_shard_manifest(
        partial_file,
        total_size=partial_file.stat().st_size,
        etag='"etag-1"',
        intervals=[(0, 4096)],
    )
    assert is_partial_gguf_shard(partial_file)

    complete_file = peer_models / "model-complete.gguf"
    _build_minimal_header_gguf(complete_file, block_count=8, pad_to_bytes=MIN_ONLINE_GGUF_BYTES + 4096)

    seeder = LanModelSeeder(peer_models)
    manifest = seeder.build_manifest(peer_id="peer-1", room_id="office")
    assert [f.rel_path for f in manifest.files] == ["model-complete.gguf"]
    with pytest.raises(PermissionError):
        seeder.resolve_safe_file("model-partial.gguf")
    with pytest.raises(PermissionError):
        seeder.resolve_safe_file(".model-partial.gguf.shard.json")

    # Consumer with shard bounds (wants_hf_range=True) must invoke HTTP Range first, not full-file LAN prefetch.
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    dl = ModelDownloader(
        cache_dir=tmp_path / "dl_cache",
        models_dir=local_models,
        catalog_cache_path=tmp_path / "cat.json",
        http_transport=httpx.MockTransport(lambda _req: httpx.Response(500)),
    )
    dl.configure_lan_seed_peers(["http://127.0.0.1:59999"], "dummy-token")

    prefetch_called = False

    async def _fail_if_prefetch_called(**_kwargs: Any) -> Path | None:
        nonlocal prefetch_called
        prefetch_called = True
        return None

    range_calls: list[tuple[int | None, int | None]] = []

    async def _fake_range_dl(
        self: ModelDownloader,
        *,
        part_paths: list[Path],
        shard_layer_start: int | None,
        shard_layer_end: int | None,
        **_kwargs: Any,
    ) -> tuple[str, int, str]:
        range_calls.append((shard_layer_start, shard_layer_end))
        p = part_paths[0]
        p.parent.mkdir(parents=True, exist_ok=True)
        _build_minimal_header_gguf(p, block_count=8, pad_to_bytes=MIN_ONLINE_GGUF_BYTES + 4096)
        _save_shard_manifest(p, total_size=p.stat().st_size, etag='"e"', intervals=[(0, 8192)])
        return ("completed", 8192, " [layers 4..7]")

    monkeypatch.setattr("p2p.lan_seeder.try_prefetch_from_lan_peers", _fail_if_prefetch_called)
    monkeypatch.setattr(ModelDownloader, "_ensure_gguf_shard_via_http_range", _fake_range_dl)
    monkeypatch.setattr("models.downloader.hf_hub_url", lambda repo_id, filename: f"https://example.invalid/{repo_id}/{filename}")
    monkeypatch.setattr("models.downloader.hf_hub_download", lambda **_kw: "")

    artifacts = await dl.ensure_model_artifacts_downloaded(
        model_id="test/model-complete",
        source_type="huggingface",
        filename="model-complete.gguf",
        shard_layer_start=4,
        shard_layer_end=7,
    )
    assert range_calls == [(4, 7)]
    assert prefetch_called is False
    assert is_partial_gguf_shard(artifacts.model_path)


@pytest.mark.asyncio
async def test_try_prefetch_verifies_size_sha256_and_cleans_tmp_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`try_prefetch_from_lan_peers` verifies Content-Length, byte count, sha256_prefix, and removes `.lanseed.tmp`."""
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir(parents=True)
    dest_path = dest_dir / "model.gguf"
    good_bytes = b"GGUF\x03\x00\x00\x00" + b"Q" * 1024
    good_src = tmp_path / "good.gguf"
    good_src.write_bytes(good_bytes)
    good_prefix = _fast_sha256_prefix(good_src)
    good_len = len(good_bytes)

    manifest_obj = SeedManifestResponse(
        peer_id="peer-bad",
        room_id="r1",
        files=[
            SeedFileEntry(
                rel_path="model.gguf",
                size_bytes=good_len,
                sha256_prefix=good_prefix,
            )
        ],
    )

    class _NoClStream(httpx.AsyncByteStream):
        def __init__(self, data: bytes) -> None:
            self._data = data

        async def __aiter__(self) -> Any:
            yield self._data

    class _FailingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            yield b"GGUF\x03\x00\x00\x00"
            raise httpx.ReadError("simulated mid-stream disconnect")

    scenarios: list[tuple[str, httpx.Response]] = [
        (
            "wrong_content_length",
            httpx.Response(
                200,
                headers={"Content-Length": str(good_len - 10)},
                content=good_bytes[:-10],
            ),
        ),
        (
            "missing_content_length",
            httpx.Response(200, headers={}, stream=_NoClStream(good_bytes)),
        ),
        (
            "corrupt_sha256_prefix",
            httpx.Response(
                200,
                headers={"Content-Length": str(good_len)},
                content=b"GGUF\x03\x00\x00\x00" + b"Z" * 1024,
            ),
        ),
        (
            "truncated_body",
            httpx.Response(
                200,
                headers={"Content-Length": str(good_len)},
                content=good_bytes[:100],
            ),
        ),
        (
            "stream_error_mid_transfer",
            httpx.Response(
                200,
                headers={"Content-Length": str(good_len)},
                stream=_FailingStream(),
            ),
        ),
    ]

    orig_async_client = httpx.AsyncClient
    for label, file_resp in scenarios:
        def _make_transport(resp: httpx.Response) -> httpx.MockTransport:
            def _handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/p2p/seed/manifest":
                    return httpx.Response(200, json=manifest_obj.model_dump())
                return resp

            return httpx.MockTransport(_handler)

        transport = _make_transport(file_resp)

        def _patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = transport
            return orig_async_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", _patched_client)
        res = await try_prefetch_from_lan_peers(
            peer_urls=["http://127.0.0.1:50000"],
            target_filename="model.gguf",
            dest_path=dest_path,
            room_auth_token="tok-123",
        )
        assert res is None, f"Scenario {label} unexpectedly succeeded"
        assert not dest_path.exists(), f"Scenario {label} wrote dest_path"
        assert not (dest_dir / "model.gguf.lanseed.tmp").exists(), (
            f"Scenario {label} leaked .lanseed.tmp"
        )


@pytest.mark.asyncio
async def test_fastapi_manifest_offloads_to_thread_and_full_prefetch_skips_partial_shard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastAPI `/p2p/seed/manifest` offloads `build_manifest`, and partial shards are never returned."""
    models_dir = (tmp_path / "models").resolve()
    models_dir.mkdir(parents=True)
    complete_file = models_dir / "full.gguf"
    _build_minimal_header_gguf(complete_file, block_count=8, pad_to_bytes=MIN_ONLINE_GGUF_BYTES + 1024)

    rt = main.LocalNodeRuntime()
    rt.state = NodeState.RUNNING
    rt.node_id = "seed-node-offload"
    rt.room_id = "priv-offload"
    rt.is_private = True
    rt.room_key_hash = hash_room_key("offload-secret")
    monkeypatch.setattr(main, "runtime", rt)
    monkeypatch.setattr(rt.model_downloader, "models_dir", models_dir)

    to_thread_funcs: list[str] = []
    orig_to_thread = asyncio.to_thread

    async def _track_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        to_thread_funcs.append(getattr(func, "__name__", repr(func)))
        return await orig_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _track_to_thread)

    valid_tok = compute_lan_seed_token(rt.room_key_hash or "")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app),
        base_url="http://testserver",
    ) as client:
        resp = await client.get(
            "/p2p/seed/manifest",
            headers={"X-ShardAi-Room-Auth": valid_tok},
        )
    assert resp.status_code == 200
    assert [f["rel_path"] for f in resp.json()["files"]] == ["full.gguf"]
    assert "build_manifest" in to_thread_funcs
