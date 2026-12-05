"""Regression tests for Issue #125: offline/LAN Solo recovery with cached partial GGUF shards and split-GGUF sizing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import httpx
import pytest

import main as main_module
from main import app, runtime
import models.downloader as downloader_module
from models.downloader import (
    ModelDownloader,
    _save_shard_manifest,
    is_partial_gguf_shard,
    shard_manifest_path,
)
from models.shard_runner import ShardModelRunner
from shard_engine.memory_manager import calculate_max_layers
from shard_engine.schemas import NodeState
from tests.test_split_gguf_support import _build_minimal_header_gguf

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolate_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Keep global runtime state and downloader directories isolated per test."""
    orig_downloader = runtime.model_downloader
    orig_tracker = runtime.tracker_client

    isolated_models = (tmp_path / "models").resolve()
    isolated_cache = (tmp_path / "cache_models").resolve()
    isolated_models.mkdir(parents=True, exist_ok=True)
    isolated_cache.mkdir(parents=True, exist_ok=True)
    runtime.model_downloader = ModelDownloader(
        cache_dir=isolated_cache,
        models_dir=isolated_models,
        catalog_cache_path=tmp_path / "models_cache.json",
    )

    runtime.state = NodeState.STOPPED
    runtime.session_token = None
    runtime.peers = []
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.memory_manager.release_all()
    monkeypatch.setattr(main_module, "_scan_all_lan_beacons", _empty_lan_scan)
    yield
    if runtime.state != NodeState.STOPPED:
        client.post("/stop-node")
    if runtime.model_runner is not None:
        runtime.model_runner.release()
        runtime.model_runner = None
    runtime.memory_manager.release_all()
    runtime.model_downloader = orig_downloader
    runtime.tracker_client = orig_tracker
    runtime.state = NodeState.STOPPED
    runtime.session_token = None
    runtime.peers = []


async def _empty_lan_scan(**_kwargs: Any) -> list[dict[str, Any]]:
    return []


def _create_partial_qwen_coder_shard(models_dir: Path) -> tuple[Path, Path, str, str]:
    """Create a realistic partial Qwen2.5-Coder-7B GGUF + `.shard.json` manifest."""
    partial_gguf = models_dir / "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf"
    _build_minimal_header_gguf(partial_gguf, block_count=28, pad_to_bytes=2 * 1024 * 1024)
    _save_shard_manifest(
        partial_gguf,
        total_size=partial_gguf.stat().st_size,
        etag='"partial-qwen-v1"',
        intervals=[(0, 131072)],
    )
    manifest_file = shard_manifest_path(partial_gguf)
    assert is_partial_gguf_shard(partial_gguf) is True
    assert manifest_file.is_file()
    gguf_sha = hashlib.sha256(partial_gguf.read_bytes()).hexdigest()
    manifest_text = manifest_file.read_text(encoding="utf-8")
    return partial_gguf, manifest_file, gguf_sha, manifest_text


@pytest.mark.asyncio
async def test_offline_solo_start_node_succeeds_and_preserves_partial_gguf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`SHARDAI_OFFLINE_MODE=true` Solo `/start-node` falls back to `.offline-stub.gguf` and keeps partial GGUF intact."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    partial_gguf, manifest_file, orig_sha, orig_manifest = _create_partial_qwen_coder_shard(
        runtime.model_downloader.models_dir
    )

    # 1. Start via preset alias ("Qwen/Qwen2.5-7B-Instruct" -> Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf)
    res_alias = client.post(
        "/start-node",
        json={
            "node_id": "offline-partial-solo-1",
            "model_id": "Qwen/Qwen2.5-7B-Instruct",
            "network_mode": "lan",
            "room_id": "offline-solo-room",
            "ram_gb": 6,
            "p2p_listen_port": 49610,
        },
    )
    assert res_alias.status_code == 200, res_alias.text
    body_alias = res_alias.json()
    resolved_path = Path(body_alias["model_path"])
    assert resolved_path.name == "Qwen2.5-Coder-7B-Instruct-Q4_K_M.offline-stub.gguf"
    assert is_partial_gguf_shard(resolved_path) is False
    assert partial_gguf.is_file()
    assert manifest_file.is_file()
    assert hashlib.sha256(partial_gguf.read_bytes()).hexdigest() == orig_sha
    assert manifest_file.read_text(encoding="utf-8") == orig_manifest
    client.post("/stop-node")

    # 2. Start via catalog ID ("qwen-2.5-coder-7b")
    res_cat = client.post(
        "/start-node",
        json={
            "node_id": "offline-partial-solo-2",
            "model_id": "qwen-2.5-coder-7b",
            "network_mode": "lan",
            "room_id": "offline-solo-room-2",
            "ram_gb": 6,
            "p2p_listen_port": 49611,
        },
    )
    assert res_cat.status_code == 200, res_cat.text
    assert hashlib.sha256(partial_gguf.read_bytes()).hexdigest() == orig_sha
    assert manifest_file.read_text(encoding="utf-8") == orig_manifest
    client.post("/stop-node")

    # 3. Direct downloader call with full-weight bounds (None) & ShardModelRunner Solo offline fallback
    dl_path = await runtime.model_downloader.ensure_model_downloaded("qwen-2.5-coder-7b")
    assert dl_path.name.endswith(".offline-stub.gguf")
    assert hashlib.sha256(partial_gguf.read_bytes()).hexdigest() == orig_sha
    assert manifest_file.read_text(encoding="utf-8") == orig_manifest

    solo_offline_runner = ShardModelRunner(
        model_id="qwen-2.5-coder-7b",
        model_path=str(partial_gguf),
        shard_layer_start=0,
        shard_layer_end=27,
        total_layers=28,
        max_ram_mb=6144,
    )
    assert solo_offline_runner.is_real_model is False
    solo_offline_runner.release()


def test_online_lan_solo_unreachable_hf_with_partial_gguf_returns_503_or_422_never_500(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-offline LAN Solo with an unfillable partial GGUF returns 503/422 (never 500) and keeps file intact."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "false")
    monkeypatch.setattr(downloader_module, "MIN_ONLINE_GGUF_BYTES", 4096)

    def _unreachable_hf(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Simulated unreachable Hugging Face CDN", request=request)

    runtime.model_downloader = ModelDownloader(
        cache_dir=tmp_path / "online_cache",
        models_dir=tmp_path / "online_models",
        catalog_cache_path=tmp_path / "online_cat.json",
        http_transport=httpx.MockTransport(_unreachable_hf),
    )
    partial_gguf, manifest_file, orig_sha, orig_manifest = _create_partial_qwen_coder_shard(
        runtime.model_downloader.models_dir
    )

    # Subcase A: HF HTTP Range download fails with ConnectError -> HTTP 503 (never 500)
    res_503 = client.post(
        "/start-node",
        json={
            "node_id": "lan-unreachable-hf-solo",
            "model_id": "qwen-2.5-coder-7b",
            "network_mode": "lan",
            "room_id": "lan-partial-room",
            "ram_gb": 6,
            "p2p_listen_port": 49612,
        },
    )
    assert res_503.status_code == 503, res_503.text
    assert res_503.status_code != 500
    assert hashlib.sha256(partial_gguf.read_bytes()).hexdigest() == orig_sha
    assert manifest_file.read_text(encoding="utf-8") == orig_manifest

    # Subcase B: Partial shard reaches ShardModelRunner in non-offline Solo -> HTTP 422 (never 500)
    monkeypatch.setattr(
        runtime.model_downloader,
        "ensure_model_downloaded",
        AsyncMock(return_value=partial_gguf),
    )
    res_422 = client.post(
        "/start-node",
        json={
            "node_id": "lan-partial-runner-solo",
            "model_id": "qwen-2.5-coder-7b",
            "network_mode": "lan",
            "room_id": "lan-partial-room-2",
            "ram_gb": 6,
            "p2p_listen_port": 49613,
        },
    )
    assert res_422.status_code == 422, res_422.text
    assert "partial" in res_422.json()["detail"].lower()
    assert hashlib.sha256(partial_gguf.read_bytes()).hexdigest() == orig_sha
    assert manifest_file.read_text(encoding="utf-8") == orig_manifest


def test_split_gguf_catalog_sizing_matches_deepseek_v4_flash_127_3_gb(tmp_path: Path) -> None:
    """`calculate_max_layers` uses `DEFAULT_CATALOG_MODELS` 127.3 GB when split parts 2..5 are absent."""
    gib = 1024**3
    part1 = tmp_path / "DeepSeek-V4-Flash-0731-UD-IQ4_XS-00001-of-00004.gguf"
    _build_minimal_header_gguf(part1, block_count=60, pad_to_bytes=2 * gib)

    plan = calculate_max_layers(
        model_id="deepseek-v4-flash-0731",
        ram_gb=64,
        model_path=part1,
    )
    assert plan.total_layers == 60
    assert plan.model_size_gb == pytest.approx(127.3, abs=0.01)
    assert plan.n_layers < 60
