"""Unit and integration tests for Issue #8: model downloader catalog resolution, GGUF validation, and cache fallback."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import hashlib
import json
from pathlib import Path
import struct
import threading
from typing import Any, get_args
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import httpx
import pytest

import main as main_module
from main import app, runtime
import models.downloader as downloader_module
from models.downloader import (
    DEFAULT_CATALOG_MODELS,
    FINGERPRINT_HEAD_BYTES,
    GGUF_MAGIC,
    VALID_CATALOG_TASKS,
    DownloadProgressEvent,
    ModelDownloader,
    compute_model_fingerprint,
    compute_model_fingerprint_async,
    expand_split_gguf_filenames,
    has_gguf_magic,
    is_valid_gguf_file,
    sanitize_catalog_entries,
    sanitize_catalog_entry,
    select_best_gguf_filename,
)
from shard_engine.memory_manager import LayerAllocationPlan, calculate_max_layers
from shard_engine.schemas import CatalogModelItem, CatalogModelTask, NodeState
from shard_engine.tracker_client import SignalingTrackerClient
from tests._mock_runner import patch_start_node_runner

client = TestClient(app)


def _build_synthetic_gguf_bytes(
    *,
    block_count: int = 40,
    total_size: int = 1_100_000,
) -> bytes:
    """Create a valid GGUF v3 binary header with `<arch>.block_count` padded to `total_size`."""
    key_bytes = b"llama.block_count"
    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", 3, 0, 1))  # version=3, tensor_count=0, kv_count=1
    header.extend(struct.pack("<Q", len(key_bytes)))
    header.extend(key_bytes)
    header.extend(struct.pack("<II", 4, block_count))  # GGUF_TYPE_UINT32 = 4
    if total_size > len(header):
        header.extend(b"\x00" * (total_size - len(header)))
    return bytes(header)


def _write_synthetic_gguf(
    target_path: Path,
    *,
    block_count: int = 40,
    total_size: int = 1_100_000,
) -> Path:
    """Write a synthetic valid GGUF v3 file to disk."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(
        _build_synthetic_gguf_bytes(block_count=block_count, total_size=total_size)
    )
    return target_path


def _make_downloader(tmp_path: Path, transport: httpx.AsyncBaseTransport | None = None) -> ModelDownloader:
    """Create a completely isolated `ModelDownloader` inside `tmp_path`."""
    return ModelDownloader(
        cache_dir=tmp_path / "cache_models",
        models_dir=tmp_path / "models",
        catalog_cache_path=tmp_path / "models_cache.json",
        http_transport=transport,
    )


def _make_mock_tracker(handler: Any) -> SignalingTrackerClient:
    return SignalingTrackerClient(
        base_url="https://mock.tracker.local",
        timeout_seconds=2.0,
        connect_timeout_seconds=1.0,
        max_retries=1,
        base_backoff_seconds=0.01,
        transport=httpx.MockTransport(handler),
    )


@pytest.fixture(autouse=True)
def isolate_runtime_state() -> Any:
    """Isolate `runtime.model_downloader`, `runtime.tracker_client`, and node lifecycle per test."""
    original_downloader = runtime.model_downloader
    original_tracker = runtime.tracker_client
    runtime.session_token = None
    runtime.memory_manager.release_all()
    runtime.state = NodeState.STOPPED
    runtime.node_id = None
    runtime.peers = []
    runtime.network_status = None
    runtime.last_tracker_reachable = None
    yield
    if runtime.state != NodeState.STOPPED:
        client.post("/stop-node")
    runtime.model_downloader = original_downloader
    runtime.tracker_client = original_tracker
    runtime.session_token = None
    runtime.memory_manager.release_all()
    runtime.state = NodeState.STOPPED


def test_resolve_gguf_in_models_dir_resolves_catalog_id_and_repo_id_when_filename_omitted(
    tmp_path: Path,
) -> None:
    """Catalog `id`, `repo_id`, and HF URL resolve canonical filenames while blocking path traversal."""
    downloader = _make_downloader(tmp_path)

    expected = (downloader.models_dir / "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf").resolve()
    assert downloader.resolve_gguf_in_models_dir("deepseek-r1-distill-llama-8b", None) == expected
    assert downloader.resolve_gguf_in_models_dir("deepseek-r1-distill-llama-8b", "   ") == expected
    assert (
        downloader.resolve_gguf_in_models_dir("unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF", None)
        == expected
    )
    assert (
        downloader.resolve_gguf_in_models_dir(
            "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF",
            None,
        )
        == expected
    )

    # Custom catalog cache entry with a potentially dangerous relative filename stays inside models_dir
    downloader.save_catalog_cache(
        [
            {
                "id": "custom-cached-model",
                "name": "Custom Cached Model",
                "repo_id": "custom-org/Custom-Model-GGUF",
                "filename": "../../evil_sub/Custom-Model-Q4_K_M.gguf",
                "estimated_ram_gb": 4.2,
                "enabled": True,
            }
        ]
    )
    resolved_custom = downloader.resolve_gguf_in_models_dir("custom-cached-model", None)
    assert resolved_custom.is_relative_to(downloader.models_dir)
    assert resolved_custom.name == "Custom-Model-Q4_K_M.gguf"
    assert (
        downloader.resolve_gguf_in_models_dir("custom-org/Custom-Model-GGUF", None)
        == resolved_custom
    )

    # Explicit filename override still takes precedence and prevents traversal outside models_dir
    explicit = downloader.resolve_gguf_in_models_dir(
        "deepseek-r1-distill-llama-8b",
        "../../override-quant.gguf",
    )
    assert explicit.is_relative_to(downloader.models_dir)
    assert explicit == (downloader.models_dir / "override-quant.gguf").resolve()


def test_start_node_step1_resolves_cached_catalog_gguf_fingerprint_and_header_layers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`POST /start-node` Step 1 locates cached catalog GGUF with `filename=None` for fingerprint and layer count."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")
    patch_start_node_runner(monkeypatch)

    downloader = _make_downloader(tmp_path)
    gguf_path = downloader.models_dir / "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
    _write_synthetic_gguf(gguf_path, block_count=40, total_size=1_100_000)
    expected_fp = compute_model_fingerprint(gguf_path)

    runtime.model_downloader = downloader
    announce_payloads: list[dict[str, Any]] = []

    def _tracker_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/announce"):
            payload = json.loads(request.content.decode("utf-8"))
            announce_payloads.append(payload)
            return httpx.Response(
                status_code=200,
                json={
                    "assigned_start_layer": 0,
                    "assigned_end_layer": 39,
                    "role": "primary",
                    "peers": [],
                },
            )
        if request.method == "GET" and "/rooms" in request.url.path:
            return httpx.Response(status_code=200, json={"rooms": []})
        return httpx.Response(status_code=200, json={"peers": []})

    runtime.tracker_client = _make_mock_tracker(_tracker_handler)

    res = client.post(
        "/start-node",
        json={
            "node_id": "catalog-step1-node",
            "model_id": "deepseek-r1-distill-llama-8b",
            "filename": None,
            "source_type": "catalog",
            "network_mode": "internet",
            "room_id": "catalog-probe-room",
            "ram_gb": 8,
            "p2p_listen_port": 49410,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total_layers"] == 40
    assert len(announce_payloads) >= 1
    initial_announce = announce_payloads[0]
    assert initial_announce["model_fingerprint"] == expected_fp
    assert initial_announce["total_model_layers"] == 40

    client.post("/stop-node")

    # Corrupted non-GGUF file >= 1 MB at the same path must NOT be probed or fingerprinted in Step 1
    gguf_path.write_bytes(b"<html>bad gateway error page</html>" + (b"x" * 1_100_000))
    announce_payloads.clear()

    fallback_valid = _write_synthetic_gguf(
        tmp_path / "repaired.gguf",
        block_count=32,
        total_size=1_100_000,
    )
    monkeypatch.setattr(
        downloader,
        "ensure_model_downloaded",
        AsyncMock(return_value=fallback_valid),
    )

    res_corrupt = client.post(
        "/start-node",
        json={
            "node_id": "catalog-step1-corrupt-node",
            "model_id": "deepseek-r1-distill-llama-8b",
            "filename": None,
            "source_type": "catalog",
            "network_mode": "internet",
            "room_id": "catalog-probe-room-2",
            "ram_gb": 8,
            "p2p_listen_port": 49411,
        },
    )
    assert res_corrupt.status_code == 200
    assert len(announce_payloads) >= 1
    assert announce_payloads[0].get("model_fingerprint") is None


@pytest.mark.asyncio
async def test_direct_url_rejects_truncated_download_and_cleans_up_part(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Truncated direct downloads (`downloaded != Content-Length`) fail and leave no partial artifacts."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    url = "https://cdn.example.test/models/tiny-q4.gguf"
    partial_gguf = _build_synthetic_gguf_bytes(block_count=24, total_size=1_200_000)

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={"Content-Length": "2097152"},
            content=partial_gguf,
        )

    downloader = _make_downloader(tmp_path, transport=httpx.MockTransport(_handler))
    target_path = downloader.resolve_direct_url_path(url)
    part_path = target_path.with_suffix(target_path.suffix + ".part")

    with pytest.raises(RuntimeError, match="Incomplete GGUF download"):
        await downloader.ensure_model_downloaded(url, source_type="direct_url")

    assert not target_path.exists()
    assert not part_path.exists()


@pytest.mark.asyncio
async def test_direct_url_rejects_non_gguf_payload_over_1mb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTML/JSON payloads >= 1 MB without `GGUF` magic are rejected and never cached."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    url = "https://cdn.example.test/models/error-page.gguf"
    html_payload = b"<!DOCTYPE html><html><body>502 Bad Gateway</body></html>" + (b" " * 1_200_000)

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={"Content-Length": str(len(html_payload))},
            content=html_payload,
        )

    downloader = _make_downloader(tmp_path, transport=httpx.MockTransport(_handler))
    target_path = downloader.resolve_direct_url_path(url)
    part_path = target_path.with_suffix(target_path.suffix + ".part")

    with pytest.raises(ValueError, match="not a valid GGUF binary"):
        await downloader.ensure_model_downloaded(url, source_type="direct_url")

    assert not target_path.exists()
    assert not part_path.exists()


@pytest.mark.asyncio
async def test_direct_url_chunked_without_content_length_enforces_gguf_magic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked direct URL responses without `Content-Length` still enforce `GGUF` magic."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")

    class _NoLengthStream(httpx.AsyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield self._payload[:512_000]
            yield self._payload[512_000:]

    valid_url = "https://cdn.example.test/models/chunked-valid.gguf"
    valid_bytes = _build_synthetic_gguf_bytes(block_count=24, total_size=1_100_000)

    def _valid_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, stream=_NoLengthStream(valid_bytes))

    downloader_ok = _make_downloader(tmp_path / "ok", transport=httpx.MockTransport(_valid_handler))
    ok_path = await downloader_ok.ensure_model_downloaded(valid_url, source_type="direct_url")
    assert ok_path.is_file()
    assert has_gguf_magic(ok_path)

    bad_url = "https://cdn.example.test/models/chunked-bad.gguf"
    bad_bytes = b"not-gguf-chunked-stream" + (b"z" * 1_100_000)

    def _bad_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, stream=_NoLengthStream(bad_bytes))

    downloader_bad = _make_downloader(tmp_path / "bad", transport=httpx.MockTransport(_bad_handler))
    bad_target = downloader_bad.resolve_direct_url_path(bad_url)
    with pytest.raises(ValueError, match="not a valid GGUF binary"):
        await downloader_bad.ensure_model_downloaded(bad_url, source_type="direct_url")
    assert not bad_target.exists()


@pytest.mark.asyncio
async def test_direct_url_redownloads_when_cached_file_over_1mb_lacks_gguf_magic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing >= 1 MB non-GGUF cache files trigger re-download instead of cache hit."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    url = "https://cdn.example.test/models/valid-model.gguf"
    valid_bytes = _build_synthetic_gguf_bytes(block_count=32, total_size=1_150_000)
    requests_seen = 0

    def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal requests_seen
        requests_seen += 1
        return httpx.Response(
            status_code=200,
            headers={"Content-Length": str(len(valid_bytes))},
            content=valid_bytes,
        )

    downloader = _make_downloader(tmp_path, transport=httpx.MockTransport(_handler))
    target_path = downloader.resolve_direct_url_path(url)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(b'{"error": "corrupted json"}' + (b"0" * 1_200_000))
    assert not is_valid_gguf_file(target_path)

    events: list[DownloadProgressEvent] = []
    result_path = await downloader.ensure_model_downloaded(
        url,
        source_type="direct_url",
        on_event=events.append,
    )

    assert requests_seen == 1
    assert result_path == target_path
    assert has_gguf_magic(result_path)
    assert result_path.stat().st_size == len(valid_bytes)
    statuses = [evt.status for evt in events]
    assert "cached" not in statuses
    assert statuses[-1] == "completed"


@pytest.mark.asyncio
async def test_hf_catalog_and_is_model_cached_reject_non_gguf_over_1mb_and_redownload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`is_model_cached` and `_ensure_hf_or_catalog_downloaded` reject >= 1 MB non-GGUF files."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    downloader = _make_downloader(tmp_path)

    # 1. `is_model_cached` rejects >= 1 MB corrupted file in cache_dir
    _, legacy_path = downloader.resolve_safe_gguf_path("custom/bad-cache-model")
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_bytes(b"NOT_GGUF_DATA" + (b"\x01" * 1_100_000))
    assert downloader.is_model_cached("custom/bad-cache-model")[0] is False

    # 2. Corrupted >= 1 MB file in models_dir is unlinked and re-downloaded via hf_hub_download
    catalog_target = downloader.resolve_gguf_in_models_dir("deepseek-r1-distill-llama-8b", None)
    catalog_target.parent.mkdir(parents=True, exist_ok=True)
    catalog_target.write_bytes(b"<html>corrupted cache</html>" + (b"x" * 1_100_000))

    hf_calls: list[tuple[str, str, str]] = []
    valid_bytes = _build_synthetic_gguf_bytes(block_count=32, total_size=1_120_000)

    def _fake_hf_hub_download(**kwargs: Any) -> str:
        repo_id = str(kwargs["repo_id"])
        filename = str(kwargs["filename"])
        local_dir = Path(str(kwargs["local_dir"]))
        hf_calls.append((repo_id, filename, str(local_dir)))
        assert not (local_dir / filename).exists(), "Corrupted file must be unlinked before re-download"
        out_path = local_dir / filename
        out_path.write_bytes(valid_bytes)
        return str(out_path)

    monkeypatch.setattr(downloader_module, "hf_hub_download", _fake_hf_hub_download)

    events: list[DownloadProgressEvent] = []
    downloaded_path = await downloader.ensure_model_downloaded(
        "deepseek-r1-distill-llama-8b",
        source_type="catalog",
        on_event=events.append,
    )

    assert len(hf_calls) == 1
    assert hf_calls[0][0] == "unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF"
    assert hf_calls[0][1] == "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
    assert downloaded_path == catalog_target
    assert has_gguf_magic(downloaded_path)
    statuses = [evt.status for evt in events]
    assert "cached" not in statuses
    assert statuses[-1] == "completed"

    # 3. If hf_hub_download returns a non-GGUF payload, reject and unlink it
    catalog_target.unlink(missing_ok=True)

    def _bad_hf_hub_download(**kwargs: Any) -> str:
        out_path = Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        out_path.write_bytes(b"<html>404 from mirror</html>" + (b"y" * 1_100_000))
        return str(out_path)

    monkeypatch.setattr(downloader_module, "hf_hub_download", _bad_hf_hub_download)
    with pytest.raises(ValueError, match="not a valid GGUF binary"):
        await downloader.ensure_model_downloaded(
            "deepseek-r1-distill-llama-8b",
            source_type="catalog",
        )
    assert not catalog_target.exists()


def test_catalog_endpoint_handles_malformed_estimated_ram_gb_without_500(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`GET /models/catalog` safely defaults invalid `estimated_ram_gb` values without HTTP 500."""
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "false")
    downloader = _make_downloader(tmp_path)
    downloader.catalog_cache_path.parent.mkdir(parents=True, exist_ok=True)
    downloader.catalog_cache_path.write_text(
        json.dumps(
            {
                "updated_at": 1700000000,
                "models": [
                    {
                        "id": "bad-str",
                        "name": "Bad String RAM",
                        "repo_id": "org/bad-str-gguf",
                        "estimated_ram_gb": "invalid",
                        "enabled": True,
                    },
                    {
                        "id": "bad-nan",
                        "name": "NaN RAM",
                        "repo_id": "org/bad-nan-gguf",
                        "estimated_ram_gb": "NaN",
                        "enabled": True,
                    },
                    {
                        "id": "bad-inf",
                        "name": "Inf RAM",
                        "repo_id": "org/bad-inf-gguf",
                        "estimated_ram_gb": "inf",
                        "enabled": True,
                    },
                    {
                        "id": "bad-neg",
                        "name": "Negative RAM",
                        "repo_id": "org/bad-neg-gguf",
                        "estimated_ram_gb": -2.5,
                        "enabled": True,
                    },
                    {
                        "id": "bad-bool",
                        "name": "Bool RAM",
                        "repo_id": "org/bad-bool-gguf",
                        "estimated_ram_gb": True,
                        "enabled": True,
                    },
                    {
                        "id": "bad-obj",
                        "name": "Dict RAM",
                        "repo_id": "org/bad-obj-gguf",
                        "estimated_ram_gb": {"bad": 1},
                        "enabled": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    runtime.model_downloader = downloader

    res = client.get("/models/catalog")
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "cache"
    assert body["count"] == 6
    assert all(item["estimated_ram_gb"] == 5.0 for item in body["models"])


def test_catalog_endpoint_falls_back_to_default_when_cache_lacks_valid_repo_id_or_invalid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`GET /models/catalog` falls back to `DEFAULT_CATALOG_MODELS` when cache has no valid `repo_id` or bad JSON."""
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "false")
    downloader = _make_downloader(tmp_path)
    runtime.model_downloader = downloader

    # 1. Cache has entries, but none have a valid non-empty string `repo_id`
    downloader.catalog_cache_path.write_text(
        json.dumps(
            {
                "models": [
                    {"id": "missing-repo", "name": "Missing Repo", "estimated_ram_gb": 4.0},
                    {"id": "blank-repo", "repo_id": "   ", "enabled": True},
                    {"id": "int-repo", "repo_id": 12345, "enabled": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert downloader.load_catalog_cache() == []

    res_missing = client.get("/models/catalog")
    assert res_missing.status_code == 200
    body_missing = res_missing.json()
    assert body_missing["source"] == "default"
    assert body_missing["count"] == len(DEFAULT_CATALOG_MODELS)
    assert len(body_missing["models"]) == len(DEFAULT_CATALOG_MODELS)

    # 2. Corrupted JSON in models_cache.json
    downloader.catalog_cache_path.write_text("{corrupted-json", encoding="utf-8")
    assert downloader.load_catalog_cache() == []

    res_corrupt = client.get("/models/catalog")
    assert res_corrupt.status_code == 200
    body_corrupt = res_corrupt.json()
    assert body_corrupt["source"] == "default"
    assert body_corrupt["count"] == len(DEFAULT_CATALOG_MODELS)

    # 3. Cloud tracker returning only malformed entries must fall back cleanly without clobbering valid cache
    valid_cached_payload = {
        "updated_at": 1700000000,
        "models": [
            {
                "id": "cached-safe-model",
                "name": "Cached Safe Model",
                "repo_id": "safe-org/Safe-Model-GGUF",
                "filename": "safe-model.gguf",
                "estimated_ram_gb": 6.5,
                "enabled": True,
            }
        ],
    }
    downloader.catalog_cache_path.write_text(
        json.dumps(valid_cached_payload),
        encoding="utf-8",
    )
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")

    def _malformed_cloud_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "models": [
                    {"id": "broken-cloud", "name": "No Repo"},
                    {"id": "blank-cloud", "repo_id": ""},
                ]
            },
        )

    runtime.tracker_client = _make_mock_tracker(_malformed_cloud_handler)
    res_cloud = client.get("/models/catalog")
    assert res_cloud.status_code == 200
    body_cloud = res_cloud.json()
    assert body_cloud["source"] == "cache"
    assert body_cloud["count"] == 1
    assert body_cloud["models"][0]["repo_id"] == "safe-org/Safe-Model-GGUF"


@pytest.mark.asyncio
async def test_start_node_fingerprint_computation_does_not_block_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Step 1 and Step 4 fingerprint disk reads run off the event loop without stalling `/health` or `/status`."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")
    patch_start_node_runner(monkeypatch)

    downloader = _make_downloader(tmp_path)
    gguf_path = downloader.models_dir / "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
    _write_synthetic_gguf(gguf_path, block_count=40, total_size=1_100_000)
    expected_fp = compute_model_fingerprint(gguf_path)
    runtime.model_downloader = downloader

    def _tracker_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/announce"):
            return httpx.Response(
                status_code=200,
                json={
                    "assigned_start_layer": 0,
                    "assigned_end_layer": 39,
                    "role": "primary",
                    "peers": [],
                },
            )
        if request.method == "GET" and "/rooms" in request.url.path:
            return httpx.Response(status_code=200, json={"rooms": []})
        return httpx.Response(status_code=200, json={"peers": []})

    runtime.tracker_client = _make_mock_tracker(_tracker_handler)

    loop_thread_id = threading.get_ident()
    worker_thread_ids: list[int] = []
    step1_entered = threading.Event()
    step1_release = threading.Event()
    step4_entered = threading.Event()
    step4_release = threading.Event()
    real_fingerprint = compute_model_fingerprint

    def _blocking_fingerprint_probe(model_path: Path) -> str:
        call_idx = len(worker_thread_ids)
        worker_thread_ids.append(threading.get_ident())
        if call_idx == 0:
            step1_entered.set()
            assert step1_release.wait(timeout=5.0)
        elif call_idx == 1:
            step4_entered.set()
            assert step4_release.wait(timeout=5.0)
        return real_fingerprint(model_path)

    monkeypatch.setattr(main_module, "compute_model_fingerprint", _blocking_fingerprint_probe)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as async_client:
        start_task = asyncio.create_task(
            async_client.post(
                "/start-node",
                json={
                    "node_id": "fp-nonblock-node",
                    "model_id": "deepseek-r1-distill-llama-8b",
                    "filename": None,
                    "source_type": "catalog",
                    "network_mode": "internet",
                    "room_id": "fp-nonblock-room",
                    "ram_gb": 8,
                    "p2p_listen_port": 49431,
                },
            )
        )
        try:
            assert await asyncio.to_thread(step1_entered.wait, 5.0)
            health_res = await asyncio.wait_for(async_client.get("/health"), timeout=1.0)
            status_res = await asyncio.wait_for(async_client.get("/status"), timeout=1.0)
            assert health_res.status_code == 200
            assert status_res.status_code == 200
            assert status_res.json()["state"] == NodeState.STARTING.value
            step1_release.set()

            assert await asyncio.to_thread(step4_entered.wait, 5.0)
            health_res_step4 = await asyncio.wait_for(async_client.get("/health"), timeout=1.0)
            status_res_step4 = await asyncio.wait_for(async_client.get("/status"), timeout=1.0)
            assert health_res_step4.status_code == 200
            assert status_res_step4.status_code == 200
            assert status_res_step4.json()["state"] == NodeState.STARTING.value
            step4_release.set()

            start_res = await asyncio.wait_for(start_task, timeout=5.0)
            assert start_res.status_code == 200
            assert start_res.json()["model_fingerprint"] == expected_fp
            assert len(worker_thread_ids) == 2
            assert all(tid != loop_thread_id for tid in worker_thread_ids)
        finally:
            step1_release.set()
            step4_release.set()
            if not start_task.done():
                start_task.cancel()
                try:
                    await start_task
                except asyncio.CancelledError:
                    pass
            if runtime.state != NodeState.STOPPED:
                await async_client.post("/stop-node")


@pytest.mark.asyncio
async def test_compute_model_fingerprint_chunked_large_file_dir_and_async_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked prefix hashing matches reference SHA-256 for large files, dirs, and async offload."""
    payload = (
        (b"\x11" * (5 * 1024 * 1024))
        + (b"\x22" * (FINGERPRINT_HEAD_BYTES - 5 * 1024 * 1024))
        + (b"\x33" * 4096)
    )
    large_file = tmp_path / "large-model.gguf"
    large_file.write_bytes(payload)

    expected_file_fp = hashlib.sha256(
        f"file:{len(payload)}:".encode("utf-8") + payload[:FINGERPRINT_HEAD_BYTES]
    ).hexdigest()
    assert compute_model_fingerprint(large_file) == expected_file_fp

    # Mutating tail bytes beyond FINGERPRINT_HEAD_BYTES (with same total size) preserves digest
    tail_modified = tmp_path / "large-model-tail-modified.gguf"
    tail_modified.write_bytes(payload[:-128] + (b"\x99" * 128))
    assert compute_model_fingerprint(tail_modified) == expected_file_fp

    # Mutating a byte inside the 10 MB prefix (beyond the first 1 MiB chunk) changes digest
    mid_modified = tmp_path / "large-model-mid-modified.gguf"
    mid_bytes = bytearray(payload)
    mid_bytes[5 * 1024 * 1024] ^= 0xFF
    mid_modified.write_bytes(bytes(mid_bytes))
    assert compute_model_fingerprint(mid_modified) != expected_file_fp

    # Directory artifact: manifest + first 1 MiB of first weight/config file
    model_dir = tmp_path / "hf-dir"
    model_dir.mkdir()
    config_file = model_dir / "config.json"
    config_bytes = b'{"num_hidden_layers": 32}'
    config_file.write_bytes(config_bytes)
    shard_file = model_dir / "model-00001-of-00002.safetensors"
    shard_bytes = b"SAFETENSORS_HEADER" + (b"\x44" * 2_000_000)
    shard_file.write_bytes(shard_bytes)

    manifest = f"{config_file.name}:{len(config_bytes)}|{shard_file.name}:{len(shard_bytes)}"
    expected_dir_fp = hashlib.sha256(
        f"dir:{manifest}:".encode("utf-8") + config_bytes
    ).hexdigest()
    assert compute_model_fingerprint(model_dir) == expected_dir_fp

    with pytest.raises(FileNotFoundError):
        compute_model_fingerprint(tmp_path / "does-not-exist.gguf")

    # Verify async wrapper runs off the event loop thread and returns exact digest
    loop_thread_id = threading.get_ident()
    observed_threads: list[int] = []
    real_sync_fp = downloader_module.compute_model_fingerprint

    def _spy_fp(path: Path) -> str:
        observed_threads.append(threading.get_ident())
        return real_sync_fp(path)

    monkeypatch.setattr(downloader_module, "compute_model_fingerprint", _spy_fp)
    async_fp = await compute_model_fingerprint_async(large_file)
    assert async_fp == expected_file_fp
    assert len(observed_threads) == 1
    assert observed_threads[0] != loop_thread_id


@pytest.mark.asyncio
async def test_start_node_fingerprint_step1_error_fallback_and_step4_error_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Step 1 worker failure falls back to `initial_fingerprint=None`; Step 4 failure releases resources."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")
    patch_start_node_runner(monkeypatch)

    downloader = _make_downloader(tmp_path)
    gguf_path = downloader.models_dir / "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf"
    _write_synthetic_gguf(gguf_path, block_count=40, total_size=1_100_000)
    expected_fp = compute_model_fingerprint(gguf_path)
    runtime.model_downloader = downloader

    announce_payloads: list[dict[str, Any]] = []

    def _tracker_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/announce"):
            announce_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                status_code=200,
                json={
                    "assigned_start_layer": 0,
                    "assigned_end_layer": 39,
                    "role": "primary",
                    "peers": [],
                },
            )
        if request.method == "GET" and "/rooms" in request.url.path:
            return httpx.Response(status_code=200, json={"rooms": []})
        return httpx.Response(status_code=200, json={"peers": []})

    runtime.tracker_client = _make_mock_tracker(_tracker_handler)
    real_fingerprint = compute_model_fingerprint

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as async_client:
        # Case A: Step 1 worker failure falls back cleanly and Step 4 syncs fingerprint
        calls_case_a = 0

        def _fail_step1_only(model_path: Path) -> str:
            nonlocal calls_case_a
            calls_case_a += 1
            if calls_case_a == 1:
                raise OSError("slow disk read error")
            return real_fingerprint(model_path)

        monkeypatch.setattr(main_module, "compute_model_fingerprint", _fail_step1_only)
        res_a = await async_client.post(
            "/start-node",
            json={
                "node_id": "fp-step1-fallback-node",
                "model_id": "deepseek-r1-distill-llama-8b",
                "filename": None,
                "source_type": "catalog",
                "network_mode": "internet",
                "room_id": "fp-fallback-room",
                "ram_gb": 8,
                "p2p_listen_port": 49432,
            },
        )
        assert res_a.status_code == 200
        assert res_a.json()["model_fingerprint"] == expected_fp
        assert len(announce_payloads) == 2
        assert "model_fingerprint" not in announce_payloads[0]
        assert announce_payloads[1]["model_fingerprint"] == expected_fp
        await async_client.post("/stop-node")

        # Case B: Step 4 worker failure aborts with HTTP 500, NodeState.ERROR, and 0 allocated RAM/VRAM
        announce_payloads.clear()
        calls_case_b = 0

        def _fail_step4_only(model_path: Path) -> str:
            nonlocal calls_case_b
            calls_case_b += 1
            if calls_case_b == 2:
                raise OSError("disk disappeared")
            return real_fingerprint(model_path)

        monkeypatch.setattr(main_module, "compute_model_fingerprint", _fail_step4_only)
        try:
            res_b = await async_client.post(
                "/start-node",
                json={
                    "node_id": "fp-step4-error-node",
                    "model_id": "deepseek-r1-distill-llama-8b",
                    "filename": None,
                    "source_type": "catalog",
                    "network_mode": "internet",
                    "room_id": "fp-error-room",
                    "ram_gb": 8,
                    "p2p_listen_port": 49433,
                },
            )
            assert res_b.status_code == 500
            assert "disk disappeared" in res_b.json()["detail"]
            assert runtime.state == NodeState.ERROR
            assert runtime.memory_manager.allocated_ram_mb == 0
            assert runtime.memory_manager.allocated_vram_mb == 0
        finally:
            if runtime.state != NodeState.STOPPED:
                await async_client.post("/stop-node")


def test_sanitize_catalog_entry_preserves_task_and_category_and_handles_invalid_inputs() -> None:
    """`sanitize_catalog_entry()` normalizes valid `task`/`category` and drops corrupt values safely."""
    assert VALID_CATALOG_TASKS == frozenset(get_args(CatalogModelTask))

    for task_input, expected_task in [
        ("text", "text"),
        ("  IMAGE  ", "image"),
        ("Video", "video"),
        ("multimodal", "multimodal"),
    ]:
        cleaned = sanitize_catalog_entry(
            {
                "id": f"model-{expected_task}",
                "name": f"Model {expected_task}",
                "repo_id": f"org/model-{expected_task}",
                "task": task_input,
                "category": "  image-generation  ",
                "enabled": True,
            }
        )
        assert cleaned is not None
        assert cleaned["task"] == expected_task
        assert cleaned["category"] == "image-generation"
        validated = CatalogModelItem.model_validate(cleaned)
        assert validated.task == expected_task
        assert validated.category == "image-generation"

    for bad_task in ("audio", "", "   ", 123, True, ["image"], None):
        for bad_category in ("", "   ", 456, False, {"x": 1}, None):
            cleaned_bad = sanitize_catalog_entry(
                {
                    "id": "safe-fallback-entry",
                    "name": "Safe Fallback Entry",
                    "repo_id": "org/safe-fallback",
                    "task": bad_task,
                    "category": bad_category,
                    "enabled": True,
                }
            )
            assert cleaned_bad is not None
            assert cleaned_bad["task"] is None
            assert cleaned_bad["category"] is None
            validated_bad = CatalogModelItem.model_validate(cleaned_bad)
            assert validated_bad.task is None
            assert validated_bad.category is None


def test_catalog_endpoint_and_cache_preserve_task_and_category_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`GET /models/catalog` and `models_cache.json` persist and return `task` and `category`."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")
    downloader = _make_downloader(tmp_path)
    runtime.model_downloader = downloader

    remote_models = [
        {
            "id": "llama-3.1-8b",
            "name": "Llama 3.1 8B",
            "repo_id": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            "filename": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            "estimated_ram_gb": 5.1,
            "enabled": True,
            "task": "TEXT",
            "category": "reasoning",
        },
        {
            "id": "flux-schnell",
            "name": "FLUX.1 Schnell",
            "repo_id": "black-forest-labs/FLUX.1-schnell",
            "estimated_ram_gb": 12.0,
            "enabled": True,
            "task": "image",
            "category": "  image-generation  ",
        },
        {
            "id": "wan-2.1",
            "name": "Wan 2.1",
            "repo_id": "Wan-AI/Wan2.1-T2V-1.3B",
            "estimated_ram_gb": 8.5,
            "enabled": True,
            "task": "video",
            "category": "video-generation",
        },
        {
            "id": "qwen-vl",
            "name": "Qwen2.5-VL 7B",
            "repo_id": "Qwen/Qwen2.5-VL-7B-Instruct",
            "estimated_ram_gb": 7.2,
            "enabled": True,
            "task": "multimodal",
            "category": "vision-language",
        },
        {
            "id": "unknown-meta",
            "name": "Unknown Meta",
            "repo_id": "org/unknown-meta",
            "estimated_ram_gb": 4.0,
            "enabled": True,
            "task": "audio",
            "category": "   ",
        },
    ]

    def _cloud_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/config/models"):
            return httpx.Response(status_code=200, json={"models": remote_models})
        return httpx.Response(status_code=404)

    runtime.tracker_client = _make_mock_tracker(_cloud_handler)

    # 1. Cloud sync preserves task & category in HTTP response and writes them to models_cache.json
    cloud_res = client.get("/models/catalog")
    assert cloud_res.status_code == 200
    cloud_body = cloud_res.json()
    assert cloud_body["source"] == "cloud"
    assert cloud_body["count"] == 5

    by_id = {item["id"]: item for item in cloud_body["models"]}
    assert by_id["llama-3.1-8b"]["task"] == "text"
    assert by_id["llama-3.1-8b"]["category"] == "reasoning"
    assert by_id["flux-schnell"]["task"] == "image"
    assert by_id["flux-schnell"]["category"] == "image-generation"
    assert by_id["wan-2.1"]["task"] == "video"
    assert by_id["wan-2.1"]["category"] == "video-generation"
    assert by_id["qwen-vl"]["task"] == "multimodal"
    assert by_id["qwen-vl"]["category"] == "vision-language"
    assert by_id["unknown-meta"]["task"] is None
    assert by_id["unknown-meta"]["category"] is None

    persisted_cache = json.loads(downloader.catalog_cache_path.read_text(encoding="utf-8"))
    persisted_by_id = {item["id"]: item for item in persisted_cache["models"]}
    assert persisted_by_id["flux-schnell"]["task"] == "image"
    assert persisted_by_id["flux-schnell"]["category"] == "image-generation"
    assert persisted_by_id["unknown-meta"]["task"] is None
    assert persisted_by_id["unknown-meta"]["category"] is None

    # 2. Cached reload when tracker disabled still preserves task & category
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "false")
    cached_res = client.get("/models/catalog")
    assert cached_res.status_code == 200
    cached_body = cached_res.json()
    assert cached_body["source"] == "cache"
    cached_by_id = {item["id"]: item for item in cached_body["models"]}
    assert cached_by_id["flux-schnell"]["task"] == "image"
    assert cached_by_id["flux-schnell"]["category"] == "image-generation"
    assert cached_by_id["wan-2.1"]["task"] == "video"
    assert cached_by_id["qwen-vl"]["task"] == "multimodal"

    # 3. Default catalog fallback includes all valid task types ("text", "multimodal", "image", "video")
    downloader.catalog_cache_path.unlink()
    default_res = client.get("/models/catalog")
    assert default_res.status_code == 200
    default_body = default_res.json()
    assert default_body["source"] == "default"
    assert default_body["count"] == len(DEFAULT_CATALOG_MODELS)
    assert all(
        item["task"] in ("text", "multimodal", "image", "video")
        for item in default_body["models"]
    )
    assert {item["task"] for item in default_body["models"]} == {
        "text",
        "multimodal",
        "image",
        "video",
    }


@pytest.mark.asyncio
async def test_async_offload_system_memory_and_catalog_do_not_block_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/system/memory` and `/models/catalog` offload sync OS/disk helpers via `asyncio.to_thread`."""
    downloader = _make_downloader(tmp_path)
    runtime.model_downloader = downloader
    loop_thread_id = threading.get_ident()

    # 1. GET /system/memory offloads get_system_memory_info()
    mem_entered = threading.Event()
    mem_release = threading.Event()
    mem_thread_ids: list[int] = []

    def _fake_mem_info() -> tuple[float, float, int]:
        mem_thread_ids.append(threading.get_ident())
        mem_entered.set()
        assert mem_release.wait(timeout=5.0)
        return 16.0, 10.0, 9

    monkeypatch.setattr(main_module, "get_system_memory_info", _fake_mem_info)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as async_client:
        mem_task = asyncio.create_task(async_client.get("/system/memory"))
        try:
            assert await asyncio.to_thread(mem_entered.wait, 5.0)
            health_res = await asyncio.wait_for(async_client.get("/health"), timeout=1.0)
            assert health_res.status_code == 200
            mem_release.set()
            mem_res = await asyncio.wait_for(mem_task, timeout=5.0)
            assert mem_res.status_code == 200
            assert mem_res.json() == {
                "total_ram_gb": 16.0,
                "available_ram_gb": 10.0,
                "max_shareable_ram_gb": 9,
            }
            assert mem_thread_ids and mem_thread_ids[0] != loop_thread_id
        finally:
            mem_release.set()
            if not mem_task.done():
                mem_task.cancel()

        # 2. GET /models/catalog offloads save_catalog_cache() and load_catalog_cache()
        monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
        monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")
        sample_model = {
            "id": "offload-test-model",
            "name": "Offload Test Model",
            "repo_id": "org/offload-test-gguf",
            "filename": "offload.gguf",
            "estimated_ram_gb": 4.0,
            "enabled": True,
        }

        def _cloud_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(status_code=200, json={"models": [sample_model]})

        runtime.tracker_client = _make_mock_tracker(_cloud_handler)

        save_entered = threading.Event()
        save_release = threading.Event()
        save_thread_ids: list[int] = []
        orig_save = downloader.save_catalog_cache

        def _spy_save(models: list[dict[str, Any]]) -> None:
            save_thread_ids.append(threading.get_ident())
            save_entered.set()
            assert save_release.wait(timeout=5.0)
            orig_save(models)

        monkeypatch.setattr(downloader, "save_catalog_cache", _spy_save)

        cat_cloud_task = asyncio.create_task(async_client.get("/models/catalog"))
        try:
            assert await asyncio.to_thread(save_entered.wait, 5.0)
            health_res = await asyncio.wait_for(async_client.get("/health"), timeout=1.0)
            assert health_res.status_code == 200
            save_release.set()
            cat_cloud_res = await asyncio.wait_for(cat_cloud_task, timeout=5.0)
            assert cat_cloud_res.status_code == 200
            assert cat_cloud_res.json()["source"] == "cloud"
            assert save_thread_ids and save_thread_ids[0] != loop_thread_id
        finally:
            save_release.set()
            if not cat_cloud_task.done():
                cat_cloud_task.cancel()

        monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "false")
        load_entered = threading.Event()
        load_release = threading.Event()
        load_thread_ids: list[int] = []
        orig_load = downloader.load_catalog_cache

        def _spy_load() -> list[dict[str, Any]]:
            load_thread_ids.append(threading.get_ident())
            load_entered.set()
            assert load_release.wait(timeout=5.0)
            return orig_load()

        monkeypatch.setattr(downloader, "load_catalog_cache", _spy_load)

        cat_cache_task = asyncio.create_task(async_client.get("/models/catalog"))
        try:
            assert await asyncio.to_thread(load_entered.wait, 5.0)
            health_res = await asyncio.wait_for(async_client.get("/health"), timeout=1.0)
            assert health_res.status_code == 200
            load_release.set()
            cat_cache_res = await asyncio.wait_for(cat_cache_task, timeout=5.0)
            assert cat_cache_res.status_code == 200
            assert cat_cache_res.json()["source"] == "cache"
            assert load_thread_ids and load_thread_ids[0] != loop_thread_id
        finally:
            load_release.set()
            if not cat_cache_task.done():
                cat_cache_task.cancel()


@pytest.mark.asyncio
async def test_async_offload_download_stream_and_start_node_layer_helpers_do_not_block_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/models/download-stream` and `/start-node` offload `calculate_max_layers` and `read_hf_config_summary`."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "false")
    monkeypatch.setenv("SHARDAI_LAN_DISCOVERY_WAIT_SECONDS", "0")
    monkeypatch.setenv("SHARDAI_ENABLE_ZEROCONF", "false")
    patch_start_node_runner(monkeypatch)

    downloader = _make_downloader(tmp_path)
    runtime.model_downloader = downloader
    loop_thread_id = threading.get_ident()

    # 1. `/models/download-stream` offloads calculate_max_layers()
    dl_plan_entered = threading.Event()
    dl_plan_release = threading.Event()
    dl_plan_thread_ids: list[int] = []
    recorded_dl_kwargs: list[dict[str, Any]] = []

    def _blocking_dl_calc(**kwargs: Any) -> LayerAllocationPlan:
        dl_plan_thread_ids.append(threading.get_ident())
        dl_plan_entered.set()
        assert dl_plan_release.wait(timeout=5.0)
        return LayerAllocationPlan(
            model_id=str(kwargs["model_id"]),
            total_layers=32,
            n_layers=12,
            shard_layer_start=0,
            shard_layer_end=11,
            model_size_gb=5.0,
            per_layer_mb=160.0,
            estimated_ram_mb=2560,
        )

    async def _fake_ensure_downloaded(*args: Any, **kwargs: Any) -> Path:
        recorded_dl_kwargs.append(kwargs)
        on_event = kwargs.get("on_event")
        if on_event is not None:
            on_event(
                DownloadProgressEvent(
                    model_id=str(args[0]),
                    status="completed",
                    progress_percent=100.0,
                    downloaded_bytes=1024,
                    total_bytes=1024,
                    local_path=str(tmp_path / "dummy.gguf"),
                    message="done",
                )
            )
        return tmp_path / "dummy.gguf"

    monkeypatch.setattr(main_module, "calculate_max_layers", _blocking_dl_calc)
    monkeypatch.setattr(downloader, "ensure_model_downloaded", _fake_ensure_downloaded)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as async_client:
        dl_task = asyncio.create_task(
            async_client.get(
                "/models/download-stream",
                params={
                    "model_id": "deepseek-r1-distill-llama-8b",
                    "ram_gb": 4,
                    "source_type": "catalog",
                },
            )
        )
        try:
            assert await asyncio.to_thread(dl_plan_entered.wait, 5.0)
            health_res = await asyncio.wait_for(async_client.get("/health"), timeout=1.0)
            assert health_res.status_code == 200
            dl_plan_release.set()
            dl_res = await asyncio.wait_for(dl_task, timeout=5.0)
            assert dl_res.status_code == 200
            assert dl_plan_thread_ids and dl_plan_thread_ids[0] != loop_thread_id
            assert recorded_dl_kwargs[0]["shard_layer_start"] == 0
            assert recorded_dl_kwargs[0]["shard_layer_end"] == 11
        finally:
            dl_plan_release.set()
            if not dl_task.done():
                dl_task.cancel()

        # 2. `/start-node` offloads calculate_max_layers() (x2) and read_hf_config_summary()
        downloader_hf = _make_downloader(tmp_path / "hf_case")
        runtime.model_downloader = downloader_hf
        hf_dir = downloader_hf.models_dir / "local-hf-offload"
        hf_dir.mkdir(parents=True, exist_ok=True)
        (hf_dir / "config.json").write_text(
            json.dumps({"num_hidden_layers": 28, "tie_word_embeddings": False}),
            encoding="utf-8",
        )
        (hf_dir / "model.safetensors").write_bytes(b"SAFETENSORS_TEST_DATA")

        calc_thread_ids: list[int] = []
        hf_thread_ids: list[int] = []
        calc_entered = threading.Event()
        calc_release = threading.Event()
        hf_entered = threading.Event()
        hf_release = threading.Event()

        def _blocking_start_calc(**kwargs: Any) -> LayerAllocationPlan:
            call_num = len(calc_thread_ids)
            calc_thread_ids.append(threading.get_ident())
            if call_num == 0:
                calc_entered.set()
                assert calc_release.wait(timeout=5.0)
            return calculate_max_layers(**kwargs)

        def _blocking_hf_summary(model_dir: Path) -> tuple[int, bool]:
            assert model_dir == hf_dir.resolve()
            hf_thread_ids.append(threading.get_ident())
            hf_entered.set()
            assert hf_release.wait(timeout=5.0)
            return 28, False

        monkeypatch.setattr(main_module, "calculate_max_layers", _blocking_start_calc)
        monkeypatch.setattr(main_module, "read_hf_config_summary", _blocking_hf_summary)

        start_task = asyncio.create_task(
            async_client.post(
                "/start-node",
                json={
                    "node_id": "offload-hf-node",
                    "model_id": str(hf_dir),
                    "source_type": "local_file",
                    "network_mode": "lan",
                    "room_id": "offload-room",
                    "ram_gb": 8,
                    "p2p_listen_port": 49461,
                },
            )
        )
        try:
            assert await asyncio.to_thread(calc_entered.wait, 5.0)
            health_res = await asyncio.wait_for(async_client.get("/health"), timeout=1.0)
            assert health_res.status_code == 200
            calc_release.set()

            assert await asyncio.to_thread(hf_entered.wait, 5.0)
            health_res_2 = await asyncio.wait_for(async_client.get("/health"), timeout=1.0)
            assert health_res_2.status_code == 200
            hf_release.set()

            start_res = await asyncio.wait_for(start_task, timeout=5.0)
            assert start_res.status_code == 200
            assert start_res.json()["total_layers"] == 28
            assert len(calc_thread_ids) == 2
            assert all(tid != loop_thread_id for tid in calc_thread_ids)
            assert len(hf_thread_ids) == 1
            assert hf_thread_ids[0] != loop_thread_id
        finally:
            calc_release.set()
            hf_release.set()
            if not start_task.done():
                start_task.cancel()
            if runtime.state != NodeState.STOPPED:
                await async_client.post("/stop-node")


@pytest.mark.asyncio
async def test_direct_url_aborts_immediately_on_non_gguf_magic_and_closes_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-GGUF `direct_url` streams abort on chunk 1, close the response, and delete `.part`."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    url = "https://cdn.example.test/models/early-abort-html.gguf"

    class _TrackingStream(httpx.AsyncByteStream):
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks
            self.chunks_yielded = 0
            self.closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            for item in self._chunks:
                self.chunks_yielded += 1
                yield item

        async def aclose(self) -> None:
            self.closed = True

    stream = _TrackingStream(
        [
            b"<!DOCTYPE html><html>502 Bad Gateway</html>",
            b"chunk-2-must-not-be-read" * 1024,
            b"chunk-3-must-not-be-read" * 1024,
        ]
    )

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={"Content-Length": str(50 * 1024 * 1024)},
            stream=stream,
        )

    downloader = _make_downloader(tmp_path, transport=httpx.MockTransport(_handler))
    target_path = downloader.resolve_direct_url_path(url)
    part_path = target_path.with_suffix(target_path.suffix + ".part")
    events: list[DownloadProgressEvent] = []

    with pytest.raises(ValueError, match="not a valid GGUF binary"):
        await downloader.ensure_model_downloaded(
            url,
            source_type="direct_url",
            on_event=events.append,
        )

    assert stream.chunks_yielded == 1
    assert stream.closed is True
    assert not part_path.exists()
    assert not target_path.exists()
    assert all(evt.status not in ("downloading", "completed") for evt in events)


@pytest.mark.asyncio
async def test_direct_url_split_magic_across_tiny_chunks_aborts_early_or_accepts_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1-2 byte chunks verify progressive GGUF magic prefixes without waiting for EOF."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")

    class _TrackingChunkStream(httpx.AsyncByteStream):
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks
            self.chunks_yielded = 0
            self.closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            for item in self._chunks:
                self.chunks_yielded += 1
                yield item

        async def aclose(self) -> None:
            self.closed = True

    # 1. Partial prefix b"G" followed by b"X" aborts on chunk 2 before chunk 3
    bad_stream = _TrackingChunkStream([b"G", b"X", b"UF" + (b"\x00" * 1024)])
    bad_url = "https://cdn.example.test/models/split-bad.gguf"
    dl_bad = _make_downloader(
        tmp_path / "split_bad",
        transport=httpx.MockTransport(lambda _r: httpx.Response(status_code=200, stream=bad_stream)),
    )
    bad_part = dl_bad.resolve_direct_url_path(bad_url).with_suffix(".gguf.part")
    with pytest.raises(ValueError, match="not a valid GGUF binary"):
        await dl_bad.ensure_model_downloaded(bad_url, source_type="direct_url")
    assert bad_stream.chunks_yielded == 2
    assert bad_stream.closed is True
    assert not bad_part.exists()

    # 2. Truncated stream (< 4 bytes) still fails and cleans up .part
    short_stream = _TrackingChunkStream([b"G", b"G"])
    short_url = "https://cdn.example.test/models/split-short.gguf"
    dl_short = _make_downloader(
        tmp_path / "split_short",
        transport=httpx.MockTransport(lambda _r: httpx.Response(status_code=200, stream=short_stream)),
    )
    short_part = dl_short.resolve_direct_url_path(short_url).with_suffix(".gguf.part")
    with pytest.raises(ValueError, match="not a valid GGUF binary"):
        await dl_short.ensure_model_downloaded(short_url, source_type="direct_url")
    assert short_stream.closed is True
    assert not short_part.exists()

    # 3. Valid split magic [b"GG", b"UF", rest] succeeds cleanly
    valid_bytes = _build_synthetic_gguf_bytes(block_count=24, total_size=1_100_000)
    ok_stream = _TrackingChunkStream([valid_bytes[:2], valid_bytes[2:4], valid_bytes[4:]])
    ok_url = "https://cdn.example.test/models/split-ok.gguf"
    dl_ok = _make_downloader(
        tmp_path / "split_ok",
        transport=httpx.MockTransport(lambda _r: httpx.Response(status_code=200, stream=ok_stream)),
    )
    ok_path = await dl_ok.ensure_model_downloaded(ok_url, source_type="direct_url")
    assert ok_stream.chunks_yielded == 3
    assert ok_path.is_file()
    assert has_gguf_magic(ok_path)


@pytest.mark.asyncio
async def test_direct_url_cancellation_cleans_up_part_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a direct-URL download mid-stream propagates CancelledError and unlinks `.gguf.part`."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    url = "https://cdn.example.test/models/cancelled-mid-stream.gguf"
    ready_to_cancel = asyncio.Event()
    never_finishes = asyncio.Event()

    class _CancellableStream(httpx.AsyncByteStream):
        def __init__(self) -> None:
            self.closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield GGUF_MAGIC + b"\x03\x00\x00\x00" + (b"\x01" * 4096)
            # Resuming after yield means chunk 1 was already written into `.gguf.part`.
            ready_to_cancel.set()
            await never_finishes.wait()

        async def aclose(self) -> None:
            self.closed = True

    stream = _CancellableStream()
    downloader = _make_downloader(
        tmp_path,
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                status_code=200,
                headers={"Content-Length": str(50 * 1024 * 1024)},
                stream=stream,
            )
        ),
    )
    target_path = downloader.resolve_direct_url_path(url)
    part_path = target_path.with_suffix(target_path.suffix + ".part")

    download_task = asyncio.create_task(
        downloader.ensure_model_downloaded(url, source_type="direct_url")
    )
    await asyncio.wait_for(ready_to_cancel.wait(), timeout=5.0)
    assert part_path.exists()
    assert not target_path.exists()

    download_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await download_task

    assert stream.closed is True
    assert not part_path.exists()
    assert not target_path.exists()


def test_featured_unsloth_models_in_default_catalog_and_endpoint_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 25 Unsloth GGUF models sanitize cleanly, report accurate Q4 sizes, and upgrade legacy cache entries."""
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "false")
    downloader = _make_downloader(tmp_path)
    runtime.model_downloader = downloader

    # Every default catalog model must point to an official ungated unsloth/*-GGUF repo
    assert len(DEFAULT_CATALOG_MODELS) == 25
    assert all(str(m["repo_id"]).startswith("unsloth/") for m in DEFAULT_CATALOG_MODELS)
    assert DEFAULT_CATALOG_MODELS[0]["id"] == "deepseek-r1-distill-llama-8b"
    assert DEFAULT_CATALOG_MODELS[0]["estimated_ram_gb"] == 4.6
    assert [str(m["id"]) for m in DEFAULT_CATALOG_MODELS] == [
        "deepseek-r1-distill-llama-8b",
        "llama-3.1-8b",
        "nemotron-nano-8b",
        "deepseek-r1-14b",
        "nemotron-3.5-lightning-30b-a3b",
        "deepseek-v4-flash-0731",
        "deepseek-v4-pro-0813",
        "qwen-3.8-2.4t-a95b",
        "qwen-2.5-coder-0.5b",
        "qwen-2.5-coder-7b",
        "qwen-2.5-coder-32b",
        "gemma-3-4b-vision",
        "qwen2.5-vl-7b",
        "qwen3-vl-8b",
        "qwen-3.5-9b",
        "glm-4.6v-flash",
        "gemma-3-12b-vision",
        "muse-glimmer-30b",
        "qwen-3.8-27b",
        "minimax-h3",
        "deepseek-v4.1-flash",
        "flux-2-klein-4b",
        "flux-1-schnell",
        "wan-2.2-ti2v-5b",
        "ltx-2.3-22b",
    ]
    assert all(str(m["id"]) != "qwen-image-2.1" for m in DEFAULT_CATALOG_MODELS)

    expected_samples = [
        (
            "deepseek-r1-distill-llama-8b",
            "unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF",
            "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
            None,
            None,
            4.6,
            "text",
            "llm",
        ),
        (
            "qwen2.5-vl-7b",
            "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
            "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            "mmproj-F16.gguf",
            "vision",
            4.4,
            "multimodal",
            "vision",
        ),
        (
            "flux-1-schnell",
            "unsloth/FLUX.1-schnell-GGUF",
            "flux1-schnell-Q4_K_M.gguf",
            None,
            None,
            6.9,
            "image",
            "image-generation",
        ),
        (
            "wan-2.2-ti2v-5b",
            "unsloth/Wan2.2-TI2V-5B-GGUF",
            "Wan2.2-TI2V-5B-Q4_K_M.gguf",
            None,
            None,
            3.2,
            "video",
            "video-generation",
        ),
        (
            "qwen-3.8-27b",
            "unsloth/Qwen3.8-27B-GGUF",
            "Qwen3.8-27B-UD-Q4_K_M.gguf",
            "mmproj-F16.gguf",
            "vision",
            15.4,
            "multimodal",
            "llm",
        ),
        (
            "deepseek-v4.1-flash",
            "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
            "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf",
            "mmproj-F16.gguf",
            "vision",
            466.3,
            "multimodal",
            "llm",
        ),
    ]

    sanitized = sanitize_catalog_entries(DEFAULT_CATALOG_MODELS)
    assert len(sanitized) == len(DEFAULT_CATALOG_MODELS) == 25
    for entry in sanitized:
        CatalogModelItem.model_validate(entry)

    res = client.get("/models/catalog")
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "default"
    assert body["count"] == 25
    by_id = {m["id"]: m for m in body["models"]}

    for (
        model_id,
        repo_id,
        filename,
        mmproj_filename,
        modality,
        ram_gb,
        task,
        category,
    ) in expected_samples:
        item = by_id[model_id]
        assert item["repo_id"] == repo_id
        assert item["filename"] == filename
        assert item["mmproj_filename"] == mmproj_filename
        assert item["modality"] == modality
        assert item["estimated_ram_gb"] == ram_gb
        assert item["task"] == task
        assert item["category"] == category

    # Legacy broken/inflated cache entries upgrade automatically while custom entries stay intact
    legacy_entries = [
        {
            "id": "minimax-01",
            "name": "MiniMax-01 (Swarm Edition)",
            "repo_id": "bartowski/MiniMax-Text-01-GGUF",
            "filename": "MiniMax-Text-01-Q4_K_M.gguf",
            "estimated_ram_gb": 24.0,
            "enabled": True,
            "task": "text",
            "category": "llm",
        },
        {
            "id": "qwen-image-2.1",
            "name": "Qwen Image 2.1",
            "repo_id": "unsloth/Qwen-Image-2.1-GGUF",
            "filename": "qwen-image-2.1-Q4_K_M.gguf",
            "estimated_ram_gb": 4.2,
            "enabled": True,
            "task": "multimodal",
            "category": "vision",
        },
        {
            "id": "flux-1-schnell",
            "name": "FLUX.1 Schnell",
            "repo_id": "city96/FLUX.1-schnell-gguf",
            "filename": "flux1-schnell-Q4_K_M.gguf",
            "estimated_ram_gb": 12.0,
            "enabled": True,
            "task": "image",
            "category": "image-generation",
        },
        {
            "id": "qwen2.5-vl-7b",
            "name": "Qwen2.5-VL 7B Instruct (Vision/Video)",
            "repo_id": "bartowski/Qwen2.5-VL-7B-Instruct-GGUF",
            "filename": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            "mmproj_filename": "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf",
            "modality": "vision",
            "estimated_ram_gb": 6.2,
            "enabled": True,
            "task": "multimodal",
            "category": "vision",
        },
        {
            "id": "qwen-3.8-27b",
            "name": "Qwen3.8-27B",
            "repo_id": "unsloth/Qwen3.8-27B-GGUF",
            "filename": "Qwen3.8-27B-UD-Q4_K_XL.gguf",
            "mmproj_filename": "mmproj-F16.gguf",
            "modality": "vision",
            "estimated_ram_gb": 18.0,
            "enabled": True,
            "task": "multimodal",
            "category": "llm",
        },
        {
            "id": "custom-team-model",
            "name": "Custom Team Model",
            "repo_id": "acme/Custom-GGUF",
            "filename": "custom-Q4_K_M.gguf",
            "estimated_ram_gb": 3.8,
            "enabled": True,
            "task": "text",
            "category": "llm",
        },
    ]
    upgraded = sanitize_catalog_entries(legacy_entries)
    upgraded_by_id = {m["id"]: m for m in upgraded}
    assert "minimax-01" not in upgraded_by_id
    assert "qwen-image-2.1" not in upgraded_by_id
    assert upgraded_by_id["flux-1-schnell"]["repo_id"] == "unsloth/FLUX.1-schnell-GGUF"
    assert upgraded_by_id["flux-1-schnell"]["estimated_ram_gb"] == 6.9
    assert upgraded_by_id["qwen2.5-vl-7b"]["repo_id"] == "unsloth/Qwen2.5-VL-7B-Instruct-GGUF"
    assert upgraded_by_id["qwen2.5-vl-7b"]["estimated_ram_gb"] == 4.4
    assert upgraded_by_id["qwen-3.8-27b"]["filename"] == "Qwen3.8-27B-UD-Q4_K_M.gguf"
    assert upgraded_by_id["qwen-3.8-27b"]["estimated_ram_gb"] == 15.4
    assert upgraded_by_id["custom-team-model"]["repo_id"] == "acme/Custom-GGUF"

    # Subdirectory GGUF path resolution stays anchored inside models_dir
    resolved_sub = downloader.resolve_gguf_in_models_dir("deepseek-v4.1-flash", None)
    assert resolved_sub == (
        downloader.models_dir
        / "UD-Q4_K_XL"
        / "DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf"
    ).resolve()


def test_expand_split_gguf_filenames_and_select_best_gguf_filename() -> None:
    """`expand_split_gguf_filenames` and `select_best_gguf_filename` handle Unsloth split sets and helper files."""
    assert expand_split_gguf_filenames("Qwen3.8-27B-UD-Q4_K_XL.gguf") == [
        "Qwen3.8-27B-UD-Q4_K_XL.gguf"
    ]
    assert expand_split_gguf_filenames("Single-00001-of-00001.gguf") == [
        "Single-00001-of-00001.gguf"
    ]
    assert expand_split_gguf_filenames(
        "UD-Q4_K_XL/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00003.GGUF"
    ) == [
        "UD-Q4_K_XL/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00003.GGUF",
        "UD-Q4_K_XL/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00002-of-00003.GGUF",
        "UD-Q4_K_XL/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00003-of-00003.GGUF",
    ]

    # Filters out mmproj, imatrix, mtp-*, dspark-*, dflash-* and picks part 00001 even when listed after 00002
    repo_files = [
        "imatrix_unsloth.gguf",
        "mmproj-F16.gguf",
        "mtp-UD-Q4_K_XL.gguf",
        "dspark-Q4_K_M.gguf",
        "dflash-Q4_K_M.gguf",
        "UD-Q4_K_XL/Model-UD-Q4_K_XL-00002-of-00003.gguf",
        "UD-Q4_K_XL/Model-UD-Q4_K_XL-00003-of-00003.gguf",
        "UD-Q4_K_XL/Model-UD-Q4_K_XL-00001-of-00003.gguf",
        "Q8_0/Model-Q8_0-00001-of-00005.gguf",
    ]
    assert (
        select_best_gguf_filename(repo_files)
        == "UD-Q4_K_XL/Model-UD-Q4_K_XL-00001-of-00003.gguf"
    )

    # Recognizes UD-Q4_K_M and UD-IQ4_XS over lower-priority quants
    assert (
        select_best_gguf_filename(["Model-Q8_0.gguf", "Model-UD-IQ4_XS.gguf"])
        == "Model-UD-IQ4_XS.gguf"
    )
    assert (
        select_best_gguf_filename(["Model-UD-IQ4_XS.gguf", "Model-UD-Q4_K_M.gguf"])
        == "Model-UD-Q4_K_M.gguf"
    )


@pytest.mark.asyncio
async def test_multipart_split_gguf_download_online_and_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-part split GGUF downloads and validates all parts in both online and offline modes."""
    split_part_1 = "UD-Q4_K_XL/TestSplit-UD-Q4_K_XL-00001-of-00003.gguf"
    expected_parts = expand_split_gguf_filenames(split_part_1)
    assert len(expected_parts) == 3

    # 1. Online mode: downloads all 3 split parts + mmproj, caches when all valid, repairs missing/corrupt parts
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    online_dl = _make_downloader(tmp_path / "online")
    valid_bytes = _build_synthetic_gguf_bytes(block_count=32, total_size=1_120_000)
    hf_calls: list[tuple[str, str]] = []

    def _fake_hf_hub_download(**kwargs: Any) -> str:
        repo_id = str(kwargs["repo_id"])
        filename = str(kwargs["filename"])
        local_dir = Path(str(kwargs["local_dir"]))
        tqdm_cls = kwargs.get("tqdm_class")
        hf_calls.append((repo_id, filename))
        out_path = local_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(valid_bytes)
        if tqdm_cls is not None:
            with tqdm_cls(total=len(valid_bytes)) as bar:
                bar.update(len(valid_bytes))
        return str(out_path)

    monkeypatch.setattr(downloader_module, "hf_hub_download", _fake_hf_hub_download)

    online_events: list[DownloadProgressEvent] = []
    artifacts = await online_dl.ensure_model_artifacts_downloaded(
        model_id="unsloth/TestSplit-GGUF",
        source_type="huggingface",
        filename=split_part_1,
        mmproj_filename="mmproj-F16.gguf",
        on_event=online_events.append,
    )

    resolved_parts = [
        online_dl.resolve_gguf_in_models_dir("unsloth/TestSplit-GGUF", fn)
        for fn in expected_parts
    ]
    assert artifacts.model_path == resolved_parts[0]
    assert all(is_valid_gguf_file(p) for p in resolved_parts)
    assert artifacts.mmproj_path == online_dl.resolve_mmproj_in_models_dir(
        "unsloth/TestSplit-GGUF", "mmproj-F16.gguf"
    )
    assert [fn for _repo, fn in hf_calls] == [*expected_parts, "mmproj-F16.gguf"]
    assert online_events[-1].status == "completed"
    assert online_events[-1].local_path == str(resolved_parts[0])

    # Second call with all 3 parts valid hits cache without calling hf_hub_download
    hf_calls.clear()
    cached_events: list[DownloadProgressEvent] = []
    cached_artifacts = await online_dl.ensure_model_artifacts_downloaded(
        model_id="unsloth/TestSplit-GGUF",
        source_type="huggingface",
        filename=split_part_1,
        mmproj_filename="mmproj-F16.gguf",
        on_event=cached_events.append,
    )
    assert hf_calls == []
    assert cached_artifacts.model_path == resolved_parts[0]
    assert cached_events[-1].status == "cached"

    # Corrupt part 2 and delete part 3 -> only part 2 and part 3 are re-downloaded; part 1 stays cached
    resolved_parts[1].write_bytes(b"<html>corrupt shard</html>" + (b"x" * 1_120_000))
    resolved_parts[2].unlink()
    repair_events: list[DownloadProgressEvent] = []
    repaired = await online_dl.ensure_model_artifacts_downloaded(
        model_id="unsloth/TestSplit-GGUF",
        source_type="huggingface",
        filename=split_part_1,
        mmproj_filename="mmproj-F16.gguf",
        on_event=repair_events.append,
    )
    assert [fn for _repo, fn in hf_calls] == [expected_parts[1], expected_parts[2]]
    assert repaired.model_path == resolved_parts[0]
    assert all(is_valid_gguf_file(p) for p in resolved_parts)
    assert "cached" not in [e.status for e in repair_events]
    assert repair_events[-1].status == "completed"

    # 2. Offline mode: generates deterministic GGUF stubs for all 3 split parts and caches when all exist
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    offline_dl = _make_downloader(tmp_path / "offline")
    offline_parts = [
        offline_dl.resolve_gguf_in_models_dir("unsloth/TestSplit-GGUF", fn)
        for fn in expected_parts
    ]
    offline_events: list[DownloadProgressEvent] = []
    offline_artifacts = await offline_dl.ensure_model_artifacts_downloaded(
        model_id="unsloth/TestSplit-GGUF",
        source_type="huggingface",
        filename=split_part_1,
        on_event=offline_events.append,
    )
    assert offline_artifacts.model_path == offline_parts[0]
    assert all(is_valid_gguf_file(p, min_bytes=len(GGUF_MAGIC)) for p in offline_parts)
    assert offline_events[-1].status == "completed"
    assert offline_events[-1].local_path == str(offline_parts[0])

    # Subsequent offline call reports "cached" only when all 3 parts exist
    offline_cached_events: list[DownloadProgressEvent] = []
    await offline_dl.ensure_model_artifacts_downloaded(
        model_id="unsloth/TestSplit-GGUF",
        source_type="huggingface",
        filename=split_part_1,
        on_event=offline_cached_events.append,
    )
    assert offline_cached_events[-1].status == "cached"

    # Deleting part 3 invalidates offline cache and regenerates missing part 3
    offline_parts[2].unlink()
    offline_regen_events: list[DownloadProgressEvent] = []
    await offline_dl.ensure_model_artifacts_downloaded(
        model_id="unsloth/TestSplit-GGUF",
        source_type="huggingface",
        filename=split_part_1,
        on_event=offline_regen_events.append,
    )
    assert "cached" not in [e.status for e in offline_regen_events]
    assert offline_regen_events[-1].status == "completed"
    assert all(is_valid_gguf_file(p, min_bytes=len(GGUF_MAGIC)) for p in offline_parts)


@pytest.mark.asyncio
async def test_direct_url_test_tld_bypasses_os_dns_only_with_mock_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`.test` URLs skip `_resolve_hostname_ips` upfront with `_http_transport`, never in production."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    valid_bytes = _build_synthetic_gguf_bytes(block_count=24, total_size=1_100_000)

    def _forbid_os_dns(host: str, port: int) -> list[str]:
        raise AssertionError(f"Unexpected OS DNS resolution for {host}:{port}")

    monkeypatch.setattr(downloader_module, "_resolve_hostname_ips", _forbid_os_dns)

    seen_requests: list[tuple[str, str | None]] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((str(request.url), request.extensions.get("sni_hostname")))
        if str(request.url) == "https://cdn.example.test/models/start.gguf":
            return httpx.Response(
                status_code=302,
                headers={"Location": "/models/final.gguf"},
            )
        return httpx.Response(
            status_code=200,
            headers={"Content-Length": str(len(valid_bytes))},
            content=valid_bytes,
        )

    mock_downloader = _make_downloader(
        tmp_path / "mock",
        transport=httpx.MockTransport(_mock_handler),
    )
    out_path = await mock_downloader.ensure_model_downloaded(
        "https://cdn.example.test/models/start.gguf",
        source_type="direct_url",
    )
    assert out_path.is_file()
    assert has_gguf_magic(out_path)
    assert seen_requests == [
        ("https://cdn.example.test/models/start.gguf", None),
        ("https://cdn.example.test/models/final.gguf", None),
    ]

    # Without a mock transport, `.test` must still go through `_resolve_hostname_ips`
    dns_calls: list[tuple[str, int]] = []

    def _rejecting_dns(host: str, port: int) -> list[str]:
        dns_calls.append((host, port))
        return ["127.0.0.1"]

    monkeypatch.setattr(downloader_module, "_resolve_hostname_ips", _rejecting_dns)
    prod_downloader = _make_downloader(tmp_path / "prod", transport=None)
    with pytest.raises(PermissionError, match="restricted IP"):
        await prod_downloader.ensure_model_downloaded(
            "https://cdn.example.test/models/prod.gguf",
            source_type="direct_url",
        )
    assert dns_calls == [("cdn.example.test", 443)]


@pytest.mark.asyncio
async def test_direct_url_pins_validated_ip_against_toctou_dns_rebinding_and_ipv6(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`direct_url` resolves DNS once, pins IPv4/IPv6 with `Host` + `sni_hostname`, and resists rebinding."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    valid_bytes = _build_synthetic_gguf_bytes(block_count=24, total_size=1_100_000)

    # Verify helper unit behavior for None passthrough, HTTP vs HTTPS, userinfo stripping, and IPv6 [2001:db8::1]
    assert downloader_module._build_pinned_request_target(
        "https://cdn.example.test/model.gguf", None
    ) == ("https://cdn.example.test/model.gguf", {}, {})

    ipv6_url, ipv6_headers, ipv6_ext = downloader_module._build_pinned_request_target(
        "https://user:secret@models.public.example:8443/models/m.gguf?v=1",
        "2001:db8::1",
    )
    assert ipv6_url == "https://[2001:db8::1]:8443/models/m.gguf?v=1"
    assert ipv6_headers == {"Host": "models.public.example:8443"}
    assert ipv6_ext == {"sni_hostname": "models.public.example"}

    http_url, http_headers, http_ext = downloader_module._build_pinned_request_target(
        "http://models.public.example/models/m.gguf",
        "93.184.216.34",
    )
    assert http_url == "http://93.184.216.34/models/m.gguf"
    assert http_headers == {"Host": "models.public.example"}
    assert http_ext == {}

    # DNS rebinding simulation: call 1 returns public IP, call 2 would rebind to loopback 127.0.0.1
    dns_responses: list[list[str]] = [["93.184.216.34"], ["127.0.0.1"]]
    dns_calls: list[tuple[str, int]] = []

    def _rebinding_dns(host: str, port: int) -> list[str]:
        dns_calls.append((host, port))
        return dns_responses[min(len(dns_calls) - 1, len(dns_responses) - 1)]

    monkeypatch.setattr(downloader_module, "_resolve_hostname_ips", _rebinding_dns)

    captured_requests: list[tuple[str, str | None, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            (
                str(request.url),
                request.headers.get("host"),
                request.extensions.get("sni_hostname"),
            )
        )
        return httpx.Response(
            status_code=200,
            headers={"Content-Length": str(len(valid_bytes))},
            content=valid_bytes,
        )

    downloader = _make_downloader(tmp_path / "ipv4", transport=httpx.MockTransport(_handler))
    out_path = await downloader.ensure_model_downloaded(
        "https://models.public.example:8443/models/rebind-safe.gguf?token=abc",
        source_type="direct_url",
    )
    assert out_path.is_file()
    assert has_gguf_magic(out_path)
    assert dns_calls == [("models.public.example", 8443)]
    assert captured_requests == [
        (
            "https://93.184.216.34:8443/models/rebind-safe.gguf?token=abc",
            "models.public.example:8443",
            "models.public.example",
        )
    ]

    # End-to-end global IPv6 pinning
    v6_dns_calls: list[tuple[str, int]] = []

    def _ipv6_dns(host: str, port: int) -> list[str]:
        v6_dns_calls.append((host, port))
        return ["2606:4700:4700::1111"]

    monkeypatch.setattr(downloader_module, "_resolve_hostname_ips", _ipv6_dns)
    v6_requests: list[tuple[str, str | None, Any]] = []

    def _v6_handler(request: httpx.Request) -> httpx.Response:
        v6_requests.append(
            (
                str(request.url),
                request.headers.get("host"),
                request.extensions.get("sni_hostname"),
            )
        )
        return httpx.Response(
            status_code=200,
            headers={"Content-Length": str(len(valid_bytes))},
            content=valid_bytes,
        )

    v6_downloader = _make_downloader(tmp_path / "ipv6", transport=httpx.MockTransport(_v6_handler))
    v6_path = await v6_downloader.ensure_model_downloaded(
        "https://models.v6.example/models/v6-model.gguf",
        source_type="direct_url",
    )
    assert v6_path.is_file()
    assert v6_dns_calls == [("models.v6.example", 443)]
    assert v6_requests == [
        (
            "https://[2606:4700:4700::1111]/models/v6-model.gguf",
            "models.v6.example",
            "models.v6.example",
        )
    ]


@pytest.mark.asyncio
async def test_direct_url_redirects_resolve_relative_location_against_logical_url_and_pin_hops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirect hops resolve relative `Location` via logical URL, pin each hop once, and block private targets."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    valid_bytes = _build_synthetic_gguf_bytes(block_count=24, total_size=1_100_000)

    # 1. Relative redirect resolves against logical current_url and re-pins next hop once
    hop_ips = [["93.184.216.34"], ["93.184.216.35"]]
    dns_calls: list[tuple[str, int]] = []

    def _hop_dns(host: str, port: int) -> list[str]:
        dns_calls.append((host, port))
        return hop_ips[len(dns_calls) - 1]

    monkeypatch.setattr(downloader_module, "_resolve_hostname_ips", _hop_dns)
    seen_hops: list[tuple[str, str | None, Any]] = []

    def _rel_redirect_handler(request: httpx.Request) -> httpx.Response:
        seen_hops.append(
            (
                str(request.url),
                request.headers.get("host"),
                request.extensions.get("sni_hostname"),
            )
        )
        if request.url.path == "/v1/start.gguf":
            return httpx.Response(
                status_code=302,
                headers={"Location": "../v2/final.gguf?part=1"},
            )
        return httpx.Response(
            status_code=200,
            headers={"Content-Length": str(len(valid_bytes))},
            content=valid_bytes,
        )

    downloader = _make_downloader(
        tmp_path / "rel_ok",
        transport=httpx.MockTransport(_rel_redirect_handler),
    )
    out_path = await downloader.ensure_model_downloaded(
        "https://models.public.example/v1/start.gguf",
        source_type="direct_url",
    )
    assert out_path.is_file()
    assert has_gguf_magic(out_path)
    assert dns_calls == [
        ("models.public.example", 443),
        ("models.public.example", 443),
    ]
    assert seen_hops == [
        (
            "https://93.184.216.34/v1/start.gguf",
            "models.public.example",
            "models.public.example",
        ),
        (
            "https://93.184.216.35/v2/final.gguf?part=1",
            "models.public.example",
            "models.public.example",
        ),
    ]

    # 2. Relative redirect where DNS rebinds to 127.0.0.1 on hop 1 must be rejected before connecting
    rebind_ips = [["93.184.216.34"], ["127.0.0.1"]]
    rebind_calls: list[tuple[str, int]] = []

    def _rebind_hop_dns(host: str, port: int) -> list[str]:
        rebind_calls.append((host, port))
        return rebind_ips[len(rebind_calls) - 1]

    monkeypatch.setattr(downloader_module, "_resolve_hostname_ips", _rebind_hop_dns)
    rebind_seen_urls: list[str] = []

    def _rebind_redirect_handler(request: httpx.Request) -> httpx.Response:
        rebind_seen_urls.append(str(request.url))
        return httpx.Response(status_code=302, headers={"Location": "/internal.gguf"})

    dl_rebind = _make_downloader(
        tmp_path / "rel_rebind_block",
        transport=httpx.MockTransport(_rebind_redirect_handler),
    )
    with pytest.raises(PermissionError, match="restricted IP"):
        await dl_rebind.ensure_model_downloaded(
            "https://models.public.example/start.gguf",
            source_type="direct_url",
        )
    assert rebind_seen_urls == ["https://93.184.216.34/start.gguf"]
    assert len(rebind_calls) == 2

    # 3. Redirect to literal loopback IP is also rejected before connecting
    monkeypatch.setattr(
        downloader_module,
        "_resolve_hostname_ips",
        lambda _host, _port: ["93.184.216.34"],
    )
    literal_seen_urls: list[str] = []

    def _literal_redirect_handler(request: httpx.Request) -> httpx.Response:
        literal_seen_urls.append(str(request.url))
        return httpx.Response(
            status_code=302,
            headers={"Location": "http://127.0.0.1:8080/secret.gguf"},
        )

    dl_literal = _make_downloader(
        tmp_path / "literal_block",
        transport=httpx.MockTransport(_literal_redirect_handler),
    )
    with pytest.raises(PermissionError, match="non-public"):
        await dl_literal.ensure_model_downloaded(
            "https://models.public.example/start.gguf",
            source_type="direct_url",
        )
    assert literal_seen_urls == ["https://93.184.216.34/start.gguf"]
