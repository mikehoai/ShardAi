"""Regression tests for Issue #126: mmproj URL delegation, pre-flight validation, and HTTP error mapping."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from main import app, runtime
import models.downloader as downloader_module
from models.downloader import GGUF_MAGIC, ModelDownloader
from shard_engine.schemas import NodeState


def _write_stub_gguf(target_path: Path, payload: bytes = b"stub", total_size: int = 1_100_000) -> Path:
    """Write a valid GGUF v3 header padded to `total_size` bytes."""
    key_bytes = b"llama.block_count"
    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", 3, 0, 1))
    header.extend(struct.pack("<Q", len(key_bytes)))
    header.extend(key_bytes)
    header.extend(struct.pack("<II", 4, 32))
    header.extend(payload)
    if total_size > len(header):
        header.extend(b"\x00" * (total_size - len(header)))
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(bytes(header))
    return target_path


def _make_downloader(
    tmp_path: Path,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ModelDownloader:
    return ModelDownloader(
        cache_dir=tmp_path / "cache",
        models_dir=tmp_path / "models",
        catalog_cache_path=tmp_path / "models_cache.json",
        http_transport=transport,
    )


@pytest.fixture
def isolated_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> ModelDownloader:
    """Install an isolated `ModelDownloader` on `runtime` and restore state after test."""
    orig_downloader = runtime.model_downloader
    orig_state = runtime.state
    orig_node_id = runtime.node_id
    orig_peers = list(runtime.peers)
    orig_session_token = runtime.session_token
    orig_mmproj_path = runtime.mmproj_path

    monkeypatch.delenv("SHARDAI_LOCAL_IPC_TOKEN", raising=False)
    monkeypatch.delenv("SHARDAI_LOCAL_TOKEN", raising=False)

    downloader = _make_downloader(tmp_path)
    runtime.model_downloader = downloader
    runtime.state = NodeState.STOPPED
    runtime.node_id = None
    runtime.peers = []
    runtime.session_token = None
    runtime.mmproj_path = None
    try:
        yield downloader
    finally:
        runtime.model_downloader = orig_downloader
        runtime.state = orig_state
        runtime.node_id = orig_node_id
        runtime.peers = orig_peers
        runtime.session_token = orig_session_token
        runtime.mmproj_path = orig_mmproj_path


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_type", "model_id", "explicit_filename"),
    [
        ("huggingface", "org/vision-model-gguf", "vision-model-q4_k_m.gguf"),
        ("catalog", "deepseek-v4.1-flash", "DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL.gguf"),
    ],
)
async def test_hf_and_catalog_mmproj_url_delegates_to_direct_url_not_hf_hub(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source_type: str,
    model_id: str,
    explicit_filename: str,
) -> None:
    """`huggingface`/`catalog` with an HTTP(S) `mmproj_filename` URL uses direct URL download, never `hf_hub_download`."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")

    mmproj_blob_url = "https://huggingface.co/other-org/shared-mmproj/blob/main/mmproj-F16.gguf"
    expected_resolve_url = (
        "https://huggingface.co/other-org/shared-mmproj/resolve/main/mmproj-F16.gguf"
    )
    mmproj_bytes = bytearray(GGUF_MAGIC + b"\x03\x00\x00\x00mmproj-from-url")
    mmproj_bytes.extend(b"\x00" * (1_100_000 - len(mmproj_bytes)))

    seen_http_requests: list[tuple[str, str]] = []
    monkeypatch.setattr(
        downloader_module,
        "_resolve_hostname_ips",
        lambda _host, _port: ["93.184.216.34"],
    )

    def _http_handler(request: httpx.Request) -> httpx.Response:
        seen_http_requests.append((str(request.url), request.headers.get("host", "")))
        assert request.url.path == "/other-org/shared-mmproj/resolve/main/mmproj-F16.gguf"
        assert request.headers.get("host") == "huggingface.co"
        return httpx.Response(
            status_code=200,
            headers={"Content-Length": str(len(mmproj_bytes))},
            content=bytes(mmproj_bytes),
        )

    hf_calls: list[tuple[str, str]] = []

    def _fake_hf_hub_download(
        *,
        repo_id: str,
        filename: str,
        local_dir: str,
        **_kwargs: Any,
    ) -> str:
        hf_calls.append((repo_id, filename))
        assert not filename.lower().startswith(("http://", "https://")), (
            f"hf_hub_download must never receive a URL as filename: {filename}"
        )
        out = Path(local_dir) / filename
        _write_stub_gguf(out, payload=f"{repo_id}:{filename}".encode("utf-8"))
        return str(out)

    monkeypatch.setattr(downloader_module, "hf_hub_download", _fake_hf_hub_download)

    dl = _make_downloader(tmp_path / "online", transport=httpx.MockTransport(_http_handler))
    direct_spy_calls: list[str] = []
    orig_ensure_direct = dl._ensure_direct_url_downloaded

    async def _spy_ensure_direct_url_downloaded(
        url: str,
        filename: str | None,
        _emit: Any,
        **kwargs: Any,
    ) -> Path:
        direct_spy_calls.append(url)
        return await orig_ensure_direct(url=url, filename=filename, _emit=_emit, **kwargs)

    monkeypatch.setattr(dl, "_ensure_direct_url_downloaded", _spy_ensure_direct_url_downloaded)

    artifacts = await dl.ensure_model_artifacts_downloaded(
        model_id=model_id,
        source_type=source_type,
        filename=explicit_filename,
        mmproj_filename=mmproj_blob_url,
    )

    assert artifacts.model_path.is_file()
    assert artifacts.mmproj_path is not None
    assert artifacts.mmproj_path.is_file()
    assert artifacts.mmproj_path == dl.resolve_direct_url_path(expected_resolve_url)
    assert direct_spy_calls == [expected_resolve_url]
    assert seen_http_requests == [
        ("https://93.184.216.34/other-org/shared-mmproj/resolve/main/mmproj-F16.gguf", "huggingface.co")
    ]
    assert all(not fn.lower().startswith(("http://", "https://")) for _, fn in hf_calls)

    # Offline mode also delegates cleanly via _ensure_direct_url_downloaded
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    offline_dl = _make_downloader(tmp_path / "offline")
    offline_artifacts = await offline_dl.ensure_model_artifacts_downloaded(
        model_id=model_id,
        source_type=source_type,
        filename=explicit_filename,
        mmproj_filename=mmproj_blob_url,
    )
    assert offline_artifacts.mmproj_path is not None
    assert offline_artifacts.mmproj_path.is_file()
    assert offline_artifacts.mmproj_path == offline_dl.resolve_direct_url_path(expected_resolve_url)


def test_validate_mmproj_preflight_rules(tmp_path: Path) -> None:
    """`validate_mmproj_preflight()` validates URLs, local paths, and repo filenames consistently."""
    dl = _make_downloader(tmp_path)
    local_dir = dl.models_dir / "local-vision"
    local_model = _write_stub_gguf(local_dir / "vision-model.gguf", total_size=512)
    local_mmproj = _write_stub_gguf(local_dir / "mmproj-F16.gguf", total_size=512)
    bad_ext = local_dir / "mmproj.bin"
    bad_ext.write_bytes(b"not-gguf")

    # Blank / None is a no-op
    dl.validate_mmproj_preflight(
        model_id="org/repo",
        source_type="huggingface",
        mmproj_filename="   ",
    )

    # Valid URL, relative local sibling, and HF repo-relative filenames succeed
    dl.validate_mmproj_preflight(
        model_id="org/repo",
        source_type="huggingface",
        mmproj_filename="https://huggingface.co/org/repo/blob/main/mmproj-F16.gguf",
    )
    dl.validate_mmproj_preflight(
        model_id="org/repo",
        source_type="huggingface",
        mmproj_filename="vision/mmproj-F16.gguf",
    )
    dl.validate_mmproj_preflight(
        model_id=str(local_model),
        source_type="local_file",
        mmproj_filename="mmproj-F16.gguf",
    )
    dl.validate_mmproj_preflight(
        model_id=str(local_model),
        source_type="local_file",
        mmproj_filename=str(local_mmproj),
    )

    # Private / loopback URLs -> PermissionError
    with pytest.raises(PermissionError):
        dl.validate_mmproj_preflight(
            model_id="org/repo",
            source_type="huggingface",
            mmproj_filename="http://127.0.0.1:8080/mmproj-F16.gguf",
        )
    with pytest.raises(PermissionError):
        dl.validate_mmproj_preflight(
            model_id="org/repo",
            source_type="catalog",
            mmproj_filename="http://169.254.169.254/mmproj-F16.gguf",
        )

    # Non-.gguf / malformed URLs -> ValueError
    with pytest.raises(ValueError):
        dl.validate_mmproj_preflight(
            model_id="org/repo",
            source_type="huggingface",
            mmproj_filename="https://cdn.example.com/mmproj.bin",
        )
    with pytest.raises(ValueError):
        dl.validate_mmproj_preflight(
            model_id="org/repo",
            source_type="huggingface",
            mmproj_filename="https://",
        )

    # Disallowed local path -> PermissionError; missing local file -> FileNotFoundError; bad ext -> ValueError
    with pytest.raises(PermissionError):
        dl.validate_mmproj_preflight(
            model_id=str(local_model),
            source_type="local_file",
            mmproj_filename="/etc/passwd",
        )
    with pytest.raises(FileNotFoundError):
        dl.validate_mmproj_preflight(
            model_id=str(local_model),
            source_type="local_file",
            mmproj_filename="missing-mmproj.gguf",
        )
    with pytest.raises(ValueError):
        dl.validate_mmproj_preflight(
            model_id=str(local_model),
            source_type="local_file",
            mmproj_filename=str(bad_ext),
        )
    with pytest.raises(ValueError):
        dl.validate_mmproj_preflight(
            model_id="org/repo",
            source_type="huggingface",
            mmproj_filename="mmproj-F16.bin",
        )


def test_download_stream_mmproj_preflight_rejects_before_sse(
    isolated_runtime: ModelDownloader,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`GET /models/download-stream` rejects invalid `mmproj_filename` in pre-flight before opening SSE 200."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "true")
    dl = isolated_runtime
    local_dir = dl.models_dir / "vision-local"
    local_model = _write_stub_gguf(local_dir / "model.gguf", total_size=512)
    bad_ext = local_dir / "not-gguf.bin"
    bad_ext.write_bytes(b"bad")

    async def _fail_if_download_started(*_args: Any, **_kwargs: Any) -> Path:
        raise AssertionError("ensure_model_downloaded must not run when pre-flight fails")

    monkeypatch.setattr(dl, "ensure_model_downloaded", _fail_if_download_started)

    client = TestClient(app)

    # 1. Disallowed local path in mmproj_filename -> 403
    for source_type, model_id in (
        ("local_file", str(local_model)),
        ("huggingface", "org/vision-gguf"),
        ("catalog", "deepseek-v4.1-flash"),
    ):
        res_403 = client.get(
            "/models/download-stream",
            params={
                "model_id": model_id,
                "source_type": source_type,
                "mmproj_filename": "/etc/passwd",
            },
        )
        assert res_403.status_code == 403, f"{source_type}: {res_403.text}"

    # 2. Missing local file in approved dir -> 404
    res_local_404 = client.get(
        "/models/download-stream",
        params={
            "model_id": str(local_model),
            "source_type": "local_file",
            "mmproj_filename": "missing-mmproj.gguf",
        },
    )
    assert res_local_404.status_code == 404

    missing_approved = dl.models_dir / "missing-mmproj.gguf"
    res_hf_404 = client.get(
        "/models/download-stream",
        params={
            "model_id": "org/vision-gguf",
            "source_type": "huggingface",
            "mmproj_filename": str(missing_approved),
        },
    )
    assert res_hf_404.status_code == 404

    # 3. Private / loopback URL -> 403
    for private_url in (
        "http://127.0.0.1:9000/mmproj-F16.gguf",
        "http://localhost/mmproj-F16.gguf",
        "http://169.254.169.254/latest/mmproj-F16.gguf",
    ):
        res_ssrf = client.get(
            "/models/download-stream",
            params={
                "model_id": "org/vision-gguf",
                "source_type": "huggingface",
                "mmproj_filename": private_url,
            },
        )
        assert res_ssrf.status_code == 403, f"{private_url}: {res_ssrf.text}"

    # 4. Invalid / non-.gguf URL or extension -> 422
    for invalid_mmproj in (
        "https://cdn.example.com/mmproj.bin",
        "https://",
        "mmproj-F16.bin",
    ):
        res_422 = client.get(
            "/models/download-stream",
            params={
                "model_id": "org/vision-gguf",
                "source_type": "huggingface",
                "mmproj_filename": invalid_mmproj,
            },
        )
        assert res_422.status_code == 422, f"{invalid_mmproj}: {res_422.text}"

    res_local_422 = client.get(
        "/models/download-stream",
        params={
            "model_id": str(local_model),
            "source_type": "local_file",
            "mmproj_filename": str(bad_ext),
        },
    )
    assert res_local_422.status_code == 422


@pytest.mark.parametrize(
    ("source_type", "model_id"),
    [
        ("direct_url", "https://cdn.example.test/models/vision-q4.gguf"),
        ("huggingface", "org/vision-model-gguf"),
        ("catalog", "deepseek-v4.1-flash"),
    ],
)
def test_start_node_translates_mmproj_not_found_and_value_errors_for_all_sources(
    isolated_runtime: ModelDownloader,
    monkeypatch: pytest.MonkeyPatch,
    source_type: str,
    model_id: str,
) -> None:
    """`POST /start-node` translates `FileNotFoundError` (404) and `ValueError` (422) for all sources."""
    dl = isolated_runtime
    client = TestClient(app)

    # Case A: Pre-flight catches missing approved local mmproj (404) and invalid extension (422)
    missing_approved = dl.models_dir / "missing-mmproj.gguf"
    res_preflight_404 = client.post(
        "/start-node",
        json={
            "node_id": f"node-404-preflight-{source_type}",
            "model_id": model_id,
            "source_type": source_type,
            "mmproj_filename": str(missing_approved),
            "network_mode": "lan",
            "ram_gb": 4,
            "p2p_listen_port": 49611,
        },
    )
    assert res_preflight_404.status_code == 404, res_preflight_404.text

    invalid_mmproj = (
        "https://cdn.example.test/mmproj.bin"
        if source_type == "direct_url"
        else "mmproj-invalid.bin"
    )
    res_preflight_422 = client.post(
        "/start-node",
        json={
            "node_id": f"node-422-preflight-{source_type}",
            "model_id": model_id,
            "source_type": source_type,
            "mmproj_filename": invalid_mmproj,
            "network_mode": "lan",
            "ram_gb": 4,
            "p2p_listen_port": 49612,
        },
    )
    assert res_preflight_422.status_code == 422, res_preflight_422.text

    # Case B: Runtime errors from ensure_model_downloaded() also map 404/422 instead of 500
    async def _raise_not_found(*_args: Any, **_kwargs: Any) -> Path:
        raise FileNotFoundError("mmproj artifact missing")

    monkeypatch.setattr(dl, "ensure_model_downloaded", _raise_not_found)
    res_dl_404 = client.post(
        "/start-node",
        json={
            "node_id": f"node-404-dl-{source_type}",
            "model_id": model_id,
            "source_type": source_type,
            "mmproj_filename": "https://cdn.example.test/mmproj-F16.gguf",
            "network_mode": "lan",
            "ram_gb": 4,
            "p2p_listen_port": 49613,
        },
    )
    assert res_dl_404.status_code == 404, res_dl_404.text
    assert "mmproj artifact missing" in res_dl_404.json()["detail"]

    async def _raise_value_error(*_args: Any, **_kwargs: Any) -> Path:
        raise ValueError("Downloaded mmproj file is not a valid GGUF binary")

    monkeypatch.setattr(dl, "ensure_model_downloaded", _raise_value_error)
    res_dl_422 = client.post(
        "/start-node",
        json={
            "node_id": f"node-422-dl-{source_type}",
            "model_id": model_id,
            "source_type": source_type,
            "mmproj_filename": "https://cdn.example.test/mmproj-F16.gguf",
            "network_mode": "lan",
            "ram_gb": 4,
            "p2p_listen_port": 49614,
        },
    )
    assert res_dl_422.status_code == 422, res_dl_422.text
    assert "not a valid GGUF binary" in res_dl_422.json()["detail"]
