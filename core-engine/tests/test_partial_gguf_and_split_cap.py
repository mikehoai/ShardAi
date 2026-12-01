"""Tests for dynamic RAM-proportional swarm layer allocation (N=1..100+ peers) and HTTP Range partial GGUF shards."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest
import torch  # type: ignore[import-not-found]

from main import _allocate_swarm_layer_range, app, runtime
import models.downloader as downloader_module
from models.downloader import (
    DownloadProgressEvent,
    ModelDownloader,
    compute_model_fingerprint,
    is_complete_gguf_file,
    is_partial_gguf_shard,
    missing_byte_intervals,
    shard_manifest_path,
)
from models.gguf_shard_loader import (
    GgufSimpleKVCache,
    load_gguf_pytorch_shard,
)
from models.shard_runner import ShardModelRunner
from shard_engine.schemas import NodeState, PeerNodeInfo, PeerRole
from shard_engine.tracker_client import SignalingTrackerClient
from tests.test_split_gguf_support import (
    _build_tiny_qwen2_single_and_split,
    _run_shard_forward,
)

client = TestClient(app)

_RANGE_HEADER_RE = re.compile(r"^bytes=(\d+)-(\d+)$")


@pytest.fixture(autouse=True)
def _isolate_runtime() -> Any:
    orig_downloader = runtime.model_downloader
    orig_tracker = runtime.tracker_client
    runtime.state = NodeState.STOPPED
    runtime.session_token = None
    runtime.peers = []
    yield
    if runtime.state != NodeState.STOPPED:
        client.post("/stop-node")
    runtime.model_downloader = orig_downloader
    runtime.tracker_client = orig_tracker
    runtime.state = NodeState.STOPPED
    runtime.session_token = None
    runtime.peers = []


def _make_range_server(
    files_by_url_suffix: dict[str, bytes],
    *,
    etag: str = '"gguf-v1"',
    support_range: bool = True,
) -> tuple[httpx.MockTransport, list[tuple[str, int, int, int]]]:
    """Return `(MockTransport, recorded_transfers)` serving HTTP 206 Range or 200 full responses."""
    transfers: list[tuple[str, int, int, int]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path_str = request.url.path
        matched_payload: bytes | None = None
        matched_key = path_str
        for suffix, blob in files_by_url_suffix.items():
            if path_str.endswith(suffix):
                matched_payload = blob
                matched_key = suffix
                break
        if matched_payload is None:
            return httpx.Response(status_code=404, content=b"not found")

        total = len(matched_payload)
        range_hdr = request.headers.get("range")
        if support_range and range_hdr:
            m = _RANGE_HEADER_RE.match(range_hdr.strip())
            assert m is not None, f"Unexpected Range header: {range_hdr}"
            start = int(m.group(1))
            end = min(int(m.group(2)), total - 1)
            if start >= total:
                return httpx.Response(
                    status_code=416,
                    headers={"Content-Range": f"bytes */{total}"},
                )
            chunk = matched_payload[start : end + 1]
            transfers.append((matched_key, start, end + 1, len(chunk)))
            return httpx.Response(
                status_code=206,
                headers={
                    "Content-Range": f"bytes {start}-{end}/{total}",
                    "Content-Length": str(len(chunk)),
                    "ETag": etag,
                },
                content=chunk,
            )

        transfers.append((matched_key, 0, total, total))
        return httpx.Response(
            status_code=200,
            headers={"Content-Length": str(total), "ETag": etag},
            content=matched_payload,
        )

    return httpx.MockTransport(_handler), transfers


# ---------------------------------------------------------------------------
# 1. Dynamic RAM-Driven Swarm Allocation Across 100+ Heterogeneous Public Peers
# ---------------------------------------------------------------------------


def test_swarm_dynamic_ram_layer_allocation_scales_to_100_public_peers() -> None:
    """100 heterogeneous peers (holding 2..12 layers by RAM) cover 0..63 and balance replicas evenly."""
    total_layers = 64
    peer_capacities = [3, 5, 2, 8, 4, 6, 3, 7, 4, 10, 5, 3, 4] + ([6, 4, 8, 3, 5] * 18)
    assert len(peer_capacities) >= 100

    active_peers: list[PeerNodeInfo] = []
    coverage_reached_at_peer: int | None = None

    for idx, cap in enumerate(peer_capacities[:100]):
        start, end, role = _allocate_swarm_layer_range(total_layers, cap, active_peers)
        assert 0 <= start <= end < total_layers
        assert (end - start + 1) <= cap

        if coverage_reached_at_peer is None:
            assert role == PeerRole.PRIMARY
        else:
            assert role == PeerRole.BACKUP
            assert (end - start + 1) == cap

        active_peers.append(
            PeerNodeInfo(
                peer_id=f"public-peer-{idx:03d}",
                ip_address="203.0.113.10",
                port=49152 + idx,
                shard_layer_start=start,
                shard_layer_end=end,
                role=role,
                room_id="public",
            )
        )

        covered = {
            layer
            for p in active_peers
            for layer in range(p.shard_layer_start, p.shard_layer_end + 1)
        }
        if coverage_reached_at_peer is None and len(covered) == total_layers:
            coverage_reached_at_peer = idx

    assert coverage_reached_at_peer is not None
    assert coverage_reached_at_peer < 15

    # Across 100 public peers, every layer is replicated multiple times without hot-spotting layer 0
    layer_counts = [0] * total_layers
    for p in active_peers:
        for layer in range(p.shard_layer_start, p.shard_layer_end + 1):
            layer_counts[layer] += 1
    assert min(layer_counts) >= 6
    assert (max(layer_counts) - min(layer_counts)) <= 3


# ---------------------------------------------------------------------------
# 2. HTTP Range Partial GGUF Shards, Gap-Fill & Multi-Part Swarm Support
# ---------------------------------------------------------------------------


def test_missing_byte_intervals_algebra() -> None:
    """`missing_byte_intervals` subtracts covered intervals cleanly."""
    req = [(0, 100), (200, 500)]
    have = [(0, 120), (250, 350), (450, 600)]
    assert missing_byte_intervals(req, have) == [(200, 250), (350, 450)]


@pytest.mark.asyncio
async def test_single_gguf_http_range_partial_download_pipeline_parity_and_gap_fill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial HTTP Range GGUF downloads <72% bytes, matches full fingerprint & logits, and gap-fills."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setattr(downloader_module, "MIN_ONLINE_GGUF_BYTES", 4096)
    monkeypatch.setattr(downloader_module, "FINGERPRINT_HEAD_BYTES", 8192)
    monkeypatch.setattr(downloader_module, "_INITIAL_GGUF_HEADER_PROBE_BYTES", 8192)

    import models.gguf_shard_loader as loader_mod

    orig_compute_ranges = loader_mod.compute_gguf_shard_byte_ranges

    def _tight_gap_compute_ranges(*args: Any, **kwargs: Any) -> Any:
        kwargs["merge_gap_bytes"] = 512
        return orig_compute_ranges(*args, **kwargs)

    monkeypatch.setattr(loader_mod, "compute_gguf_shard_byte_ranges", _tight_gap_compute_ranges)

    src_dir = tmp_path / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    ref_single_path, _parts, _cfg = _build_tiny_qwen2_single_and_split(src_dir)
    full_bytes = ref_single_path.read_bytes()
    expected_fp = compute_model_fingerprint(ref_single_path)

    url = "https://cdn.example.test/models/tiny-qwen2.gguf"
    transport, transfers = _make_range_server({"/models/tiny-qwen2.gguf": full_bytes})

    # Node 1 downloads ONLY Head shard (layers 0..1 of 4)
    dl_head = ModelDownloader(
        cache_dir=tmp_path / "head_cache",
        models_dir=tmp_path / "head_models",
        catalog_cache_path=tmp_path / "head_cat.json",
        http_transport=transport,
    )
    head_events: list[DownloadProgressEvent] = []
    head_path = await dl_head.ensure_model_downloaded(
        url,
        source_type="direct_url",
        shard_layer_start=0,
        shard_layer_end=1,
        on_event=head_events.append,
    )

    head_transferred = sum(n for _k, _s, _e, n in transfers)
    assert 0 < head_transferred < int(len(full_bytes) * 0.72)
    assert is_partial_gguf_shard(head_path) is True
    assert is_complete_gguf_file(head_path, min_bytes=4096) is False
    assert head_path.stat().st_size == len(full_bytes)
    assert compute_model_fingerprint(head_path) == expected_fp
    assert head_events[-1].status == "completed"
    assert "[layers 0..1]" in head_events[-1].message

    # Guard: full-model llama_cpp refuses partial GGUF shards
    monkeypatch.setattr(
        ShardModelRunner,
        "_init_llama_cpp",
        lambda self, p, n: setattr(self, "_native_handle", object()),
    )
    if head_path.stat().st_size > 1_048_576:
        with pytest.raises(RuntimeError, match="partial layer shard"):
            ShardModelRunner(
                model_path=str(head_path),
                shard_layer_start=0,
                shard_layer_end=3,
                total_layers=4,
            )

    # Repeat request for 0..1 is an instant cache hit with zero HTTP traffic
    transfers.clear()
    cached_events: list[DownloadProgressEvent] = []
    await dl_head.ensure_model_downloaded(
        url,
        source_type="direct_url",
        shard_layer_start=0,
        shard_layer_end=1,
        on_event=cached_events.append,
    )
    assert transfers == []
    assert cached_events[-1].status == "cached"

    # Node 2 downloads ONLY Tail shard (layers 2..3 of 4)
    dl_tail = ModelDownloader(
        cache_dir=tmp_path / "tail_cache",
        models_dir=tmp_path / "tail_models",
        catalog_cache_path=tmp_path / "tail_cat.json",
        http_transport=transport,
    )
    tail_path = await dl_tail.ensure_model_downloaded(
        url,
        source_type="direct_url",
        shard_layer_start=2,
        shard_layer_end=3,
    )
    tail_transferred = sum(n for _k, _s, _e, n in transfers)
    assert 0 < tail_transferred < int(len(full_bytes) * 0.72)
    assert compute_model_fingerprint(tail_path) == expected_fp

    # Real numerical forward-pass verification: Partial Head (0..1) -> Partial Tail (2..3) == Full GGUF
    prompt_ids = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
    ref_full_shard = load_gguf_pytorch_shard(
        ref_single_path, shard_layer_start=0, shard_layer_end=3, device="cpu"
    )
    head_shard = load_gguf_pytorch_shard(
        head_path, shard_layer_start=0, shard_layer_end=1, device="cpu"
    )
    tail_shard = load_gguf_pytorch_shard(
        tail_path, shard_layer_start=2, shard_layer_end=3, device="cpu"
    )
    try:
        ref_logits = _run_shard_forward(ref_full_shard, input_ids=prompt_ids)
        hidden = _run_shard_forward(head_shard, input_ids=prompt_ids, cache=GgufSimpleKVCache())
        sharded_logits = _run_shard_forward(
            tail_shard, hidden_states=hidden, cache=GgufSimpleKVCache()
        )
        torch.testing.assert_close(sharded_logits, ref_logits, atol=1e-5, rtol=1e-5)
    finally:
        ref_full_shard.close()
        head_shard.close()
        tail_shard.close()

    # Incremental gap-fill on Node 1: requesting full model fetches ONLY missing bytes and drops manifest
    transfers.clear()
    await dl_head.ensure_model_downloaded(url, source_type="direct_url")
    gap_fill_bytes = sum(n for _k, _s, _e, n in transfers)
    assert 0 < gap_fill_bytes <= (len(full_bytes) - head_transferred + 1024)
    assert not shard_manifest_path(head_path).exists()
    assert is_partial_gguf_shard(head_path) is False
    assert is_complete_gguf_file(head_path, min_bytes=4096) is True
    assert head_path.read_bytes() == full_bytes


@pytest.mark.asyncio
async def test_multipart_gguf_http_range_and_room_aware_download_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-part split GGUF + `/models/download-stream` fetches uncovered or lowest-redundancy slices."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")
    monkeypatch.setattr(downloader_module, "MIN_ONLINE_GGUF_BYTES", 4096)
    monkeypatch.setattr(downloader_module, "FINGERPRINT_HEAD_BYTES", 4096)
    monkeypatch.setattr(downloader_module, "_INITIAL_GGUF_HEADER_PROBE_BYTES", 4096)
    monkeypatch.setattr(downloader_module, "_INITIAL_SPLIT_HEADER_PROBE_BYTES", 2048)
    monkeypatch.setattr(
        downloader_module,
        "_resolve_hostname_ips",
        lambda _host, _port: ["93.184.216.34"],
    )

    import models.gguf_shard_loader as loader_mod

    orig_compute = loader_mod.compute_gguf_shard_byte_ranges
    monkeypatch.setattr(
        loader_mod,
        "compute_gguf_shard_byte_ranges",
        lambda *a, **kw: orig_compute(*a, **{**kw, "merge_gap_bytes": 256}),
    )

    src_dir = tmp_path / "split_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    _single, split_parts, _cfg = _build_tiny_qwen2_single_and_split(src_dir)
    expected_split_fp = compute_model_fingerprint(split_parts[0])
    total_split_bytes = sum(p.stat().st_size for p in split_parts)

    url_map = {p.name: p.read_bytes() for p in split_parts}
    transport, transfers = _make_range_server(url_map)

    dl = ModelDownloader(
        cache_dir=tmp_path / "split_cache",
        models_dir=tmp_path / "split_models",
        catalog_cache_path=tmp_path / "split_cat.json",
        http_transport=transport,
    )
    runtime.model_downloader = dl

    # Mock Tracker reporting Peer 1 already covering layers 0..1 in 'team-split-room'
    def _tracker_handler(request: httpx.Request) -> httpx.Response:
        if "/peers/" in request.url.path:
            return httpx.Response(
                status_code=200,
                json={
                    "peers": [
                        {
                            "peer_id": "peer-head-01",
                            "ip_address": "203.0.113.10",
                            "port": 49152,
                            "shard_layer_start": 0,
                            "shard_layer_end": 1,
                            "role": "primary",
                            "room_id": "team-split-room",
                        }
                    ]
                },
            )
        return httpx.Response(status_code=200, json={"peers": []})

    runtime.tracker_client = SignalingTrackerClient(
        base_url="https://mock.tracker.local",
        max_retries=1,
        transport=httpx.MockTransport(_tracker_handler),
    )

    # Joining 'team-split-room' sees 0..1 covered -> downloads only 2..3!
    res = client.get(
        "/models/download-stream",
        params={
            "model_id": "custom-org/Tiny-Qwen2-Split-GGUF",
            "source_type": "huggingface",
            "filename": split_parts[0].name,
            "ram_gb": 16,
            "room_id": "team-split-room",
            "network_mode": "internet",
        },
    )
    assert res.status_code == 200
    sse_events = [
        json.loads(line[5:].strip())
        for line in res.text.splitlines()
        if line.startswith("data:") and line[5:].strip() != "[DONE]"
    ]
    assert sse_events[-1]["status"] == "completed"
    assert "[layers 2..3]" in sse_events[-1]["message"]

    transferred_total = sum(n for _k, _s, _e, n in transfers)
    assert 0 < transferred_total < int(total_split_bytes * 0.75)

    local_part1 = dl.resolve_gguf_in_models_dir(
        "custom-org/Tiny-Qwen2-Split-GGUF", split_parts[0].name
    )
    assert compute_model_fingerprint(local_part1) == expected_split_fp

    tail_loaded = load_gguf_pytorch_shard(
        local_part1, shard_layer_start=2, shard_layer_end=3, device="cpu"
    )
    try:
        assert len(tail_loaded.layers) == 2
        assert tail_loaded.lm_head is not None
    finally:
        tail_loaded.close()


@pytest.mark.asyncio
async def test_http_range_falls_back_cleanly_when_server_returns_200_full_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Servers ignoring `Range` (HTTP 200) seamlessly fall back to standard full download."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setattr(downloader_module, "MIN_ONLINE_GGUF_BYTES", 4096)

    src_dir = tmp_path / "fallback_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    ref_single, _, _ = _build_tiny_qwen2_single_and_split(src_dir)
    full_bytes = ref_single.read_bytes()

    transport, _transfers = _make_range_server(
        {"/models/no-range.gguf": full_bytes},
        support_range=False,
    )
    dl = ModelDownloader(
        cache_dir=tmp_path / "fb_cache",
        models_dir=tmp_path / "fb_models",
        catalog_cache_path=tmp_path / "fb_cat.json",
        http_transport=transport,
    )
    out = await dl.ensure_model_downloaded(
        "https://cdn.example.test/models/no-range.gguf",
        source_type="direct_url",
        shard_layer_start=0,
        shard_layer_end=1,
    )
    assert is_complete_gguf_file(out, min_bytes=4096) is True
    assert out.read_bytes() == full_bytes
