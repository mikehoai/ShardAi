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

import main as main_module
from main import _allocate_swarm_layer_range, app, runtime
import models.downloader as downloader_module
from models.downloader import (
    DownloadProgressEvent,
    ModelDownloader,
    _save_shard_manifest,
    compute_model_fingerprint,
    is_complete_gguf_file,
    is_partial_gguf_shard,
    missing_byte_intervals,
    shard_manifest_path,
)
from models.gguf_shard_loader import (
    GgufSimpleKVCache,
    _read_tensor_raw_u8,
    load_gguf_pytorch_shard,
    read_gguf_header_and_tensors,
)
from models.shard_runner import ShardModelRunner
from shard_engine.memory_manager import LayerAllocationPlan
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


@pytest.mark.asyncio
async def test_partial_gguf_loader_and_raw_reader_reject_missing_or_corrupt_manifests_and_allow_valid_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loader & `_read_tensor_raw_u8` reject missing intervals/corrupt manifests while allowing valid Tail shards."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setattr(downloader_module, "MIN_ONLINE_GGUF_BYTES", 4096)
    monkeypatch.setattr(downloader_module, "FINGERPRINT_HEAD_BYTES", 8192)
    monkeypatch.setattr(downloader_module, "_INITIAL_GGUF_HEADER_PROBE_BYTES", 8192)
    monkeypatch.setattr(downloader_module, "_INITIAL_SPLIT_HEADER_PROBE_BYTES", 8192)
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

    src_dir = tmp_path / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    ref_single, split_parts, _cfg = _build_tiny_qwen2_single_and_split(src_dir)

    # 1. Single-file partial shard covering ONLY layers 0..1
    single_url = "https://cdn.example.test/models/single-guard.gguf"
    single_transport, _ = _make_range_server({"/models/single-guard.gguf": ref_single.read_bytes()})
    dl_single = ModelDownloader(
        cache_dir=tmp_path / "s_cache",
        models_dir=tmp_path / "s_models",
        catalog_cache_path=tmp_path / "s_cat.json",
        http_transport=single_transport,
    )
    single_partial = await dl_single.ensure_model_downloaded(
        single_url,
        source_type="direct_url",
        shard_layer_start=0,
        shard_layer_end=1,
    )
    assert is_partial_gguf_shard(single_partial) is True

    with pytest.raises(RuntimeError, match="missing required byte intervals"):
        load_gguf_pytorch_shard(single_partial, shard_layer_start=2, shard_layer_end=3, device="cpu")

    single_index = read_gguf_header_and_tensors(single_partial)
    with single_partial.open("rb") as fh:
        with pytest.raises(RuntimeError, match="missing required byte intervals"):
            _read_tensor_raw_u8(fh, single_index, single_index.tensors["blk.2.attn_q.weight"])

    # Corrupted manifest JSON & size-mismatched manifest both fail fast
    manifest_file = shard_manifest_path(single_partial)
    orig_manifest_text = manifest_file.read_text(encoding="utf-8")
    manifest_file.write_text("{corrupt-json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing or corrupted shard manifest"):
        load_gguf_pytorch_shard(single_partial, shard_layer_start=0, shard_layer_end=1, device="cpu")
    with single_partial.open("rb") as fh:
        with pytest.raises(RuntimeError, match="missing or corrupted shard manifest"):
            _read_tensor_raw_u8(fh, single_index, single_index.tensors["blk.0.attn_q.weight"])

    parsed_manifest = json.loads(orig_manifest_text)
    parsed_manifest["total_size"] = parsed_manifest["total_size"] + 123
    manifest_file.write_text(json.dumps(parsed_manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not match shard manifest total_size"):
        load_gguf_pytorch_shard(single_partial, shard_layer_start=0, shard_layer_end=1, device="cpu")

    # 2. Split multi-part partial shard covering Tail layers 2..3 (part 1 holds token_embd.weight)
    split_transport, _ = _make_range_server({p.name: p.read_bytes() for p in split_parts})
    dl_split = ModelDownloader(
        cache_dir=tmp_path / "m_cache",
        models_dir=tmp_path / "m_models",
        catalog_cache_path=tmp_path / "m_cat.json",
        http_transport=split_transport,
    )
    split_part1 = await dl_split.ensure_model_downloaded(
        "custom-org/Tiny-Split-Guard",
        source_type="huggingface",
        filename=split_parts[0].name,
        shard_layer_start=2,
        shard_layer_end=3,
    )
    resolved_split_parts, is_split = downloader_module.resolve_split_gguf_part_paths(split_part1)
    assert is_split is True
    assert "token_embd.weight" in read_gguf_header_and_tensors(resolved_split_parts[0]).tensors
    assert "output.weight" in read_gguf_header_and_tensors(resolved_split_parts[-1]).tensors

    # Valid Tail shard succeeds WITHOUT requiring part 1's token_embd.weight
    tail_shard = load_gguf_pytorch_shard(
        split_part1, shard_layer_start=2, shard_layer_end=3, device="cpu"
    )
    try:
        assert len(tail_shard.layers) == 2
        assert tail_shard.lm_head is not None
    finally:
        tail_shard.close()

    # Un-downloaded Head layers & direct _read_tensor_raw_u8 on un-downloaded split tensor fail
    with pytest.raises(RuntimeError, match="missing required byte intervals"):
        load_gguf_pytorch_shard(split_part1, shard_layer_start=0, shard_layer_end=1, device="cpu")

    split_index = read_gguf_header_and_tensors(split_part1)
    blk0_info = split_index.tensors["blk.0.attn_q.weight"]
    blk0_part = blk0_info.file_path or split_index.path
    with blk0_part.open("rb") as fh:
        with pytest.raises(RuntimeError, match="missing required byte intervals"):
            _read_tensor_raw_u8(fh, split_index, blk0_info)

    # Size-mismatched manifest on split part 2 (holds blk.2.*) fails Tail validation
    part2_manifest = shard_manifest_path(resolved_split_parts[1])
    part2_data = json.loads(part2_manifest.read_text(encoding="utf-8"))
    part2_data["total_size"] = part2_data["total_size"] + 64
    part2_manifest.write_text(json.dumps(part2_data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not match shard manifest total_size"):
        load_gguf_pytorch_shard(split_part1, shard_layer_start=2, shard_layer_end=3, device="cpu")


@pytest.mark.asyncio
async def test_shard_runner_rejects_partial_ggufs_including_small_and_split_parts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ShardModelRunner` rejects partial GGUFs across PyTorch multi-node and Solo/llama_cpp (even <= 1 MiB)."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setattr(downloader_module, "MIN_ONLINE_GGUF_BYTES", 4096)
    monkeypatch.setattr(downloader_module, "FINGERPRINT_HEAD_BYTES", 8192)
    monkeypatch.setattr(downloader_module, "_INITIAL_GGUF_HEADER_PROBE_BYTES", 8192)
    monkeypatch.setattr(
        ShardModelRunner,
        "_init_llama_cpp",
        lambda self, p, n: setattr(self, "_native_handle", object()),
    )

    import models.gguf_shard_loader as loader_mod

    orig_compute = loader_mod.compute_gguf_shard_byte_ranges
    monkeypatch.setattr(
        loader_mod,
        "compute_gguf_shard_byte_ranges",
        lambda *a, **kw: orig_compute(*a, **{**kw, "merge_gap_bytes": 256}),
    )

    src_dir = tmp_path / "runner_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    ref_single, split_parts, _cfg = _build_tiny_qwen2_single_and_split(src_dir)
    assert ref_single.stat().st_size <= 1_048_576

    transport, _ = _make_range_server({"/models/small-partial.gguf": ref_single.read_bytes()})
    dl = ModelDownloader(
        cache_dir=tmp_path / "r_cache",
        models_dir=tmp_path / "r_models",
        catalog_cache_path=tmp_path / "r_cat.json",
        http_transport=transport,
    )
    partial_single = await dl.ensure_model_downloaded(
        "https://cdn.example.test/models/small-partial.gguf",
        source_type="direct_url",
        shard_layer_start=0,
        shard_layer_end=1,
    )
    assert partial_single.stat().st_size <= 1_048_576

    # Multi-node PyTorch refuses un-downloaded layers
    with pytest.raises(RuntimeError, match="missing required byte intervals"):
        ShardModelRunner(
            model_path=str(partial_single),
            shard_layer_start=2,
            shard_layer_end=3,
            total_layers=4,
        )

    # Solo full-model refuses <= 1 MiB partial shard
    with pytest.raises(RuntimeError, match="partial layer shard"):
        ShardModelRunner(
            model_path=str(partial_single),
            shard_layer_start=0,
            shard_layer_end=3,
            total_layers=4,
        )

    # Split multi-part where part 1 is complete, ONLY part 2 is partial -> Solo runner rejects
    part2_path = split_parts[1]
    _save_shard_manifest(
        part2_path,
        total_size=part2_path.stat().st_size,
        etag='"p2"',
        intervals=[(0, 64)],
    )
    assert is_partial_gguf_shard(split_parts[0]) is False
    assert is_partial_gguf_shard(part2_path) is True
    with pytest.raises(RuntimeError, match="partial layer shard"):
        ShardModelRunner(
            model_path=str(split_parts[0]),
            shard_layer_start=0,
            shard_layer_end=3,
            total_layers=4,
        )


@pytest.mark.asyncio
async def test_local_file_downloader_validates_partial_gguf_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ensure_model_artifacts_downloaded(..., source_type='local_file')` validates partial GGUF manifests."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setattr(downloader_module, "MIN_ONLINE_GGUF_BYTES", 4096)
    monkeypatch.setattr(downloader_module, "FINGERPRINT_HEAD_BYTES", 8192)
    monkeypatch.setattr(downloader_module, "_INITIAL_GGUF_HEADER_PROBE_BYTES", 8192)

    import models.gguf_shard_loader as loader_mod

    orig_compute = loader_mod.compute_gguf_shard_byte_ranges
    monkeypatch.setattr(
        loader_mod,
        "compute_gguf_shard_byte_ranges",
        lambda *a, **kw: orig_compute(*a, **{**kw, "merge_gap_bytes": 256}),
    )

    src_dir = tmp_path / "local_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    ref_single, _, _ = _build_tiny_qwen2_single_and_split(src_dir)

    dl = ModelDownloader(
        cache_dir=tmp_path / "l_cache",
        models_dir=tmp_path / "l_models",
        catalog_cache_path=tmp_path / "l_cat.json",
        http_transport=_make_range_server({"/models/local.gguf": ref_single.read_bytes()})[0],
        allowed_local_dirs=[tmp_path],
    )
    partial_local = await dl.ensure_model_downloaded(
        "https://cdn.example.test/models/local.gguf",
        source_type="direct_url",
        shard_layer_start=0,
        shard_layer_end=1,
    )

    # Full-model or None bounds rejected
    with pytest.raises(ValueError, match="partial layer shard"):
        await dl.ensure_model_artifacts_downloaded(str(partial_local), source_type="local_file")
    with pytest.raises(ValueError, match="partial layer shard"):
        await dl.ensure_model_artifacts_downloaded(
            str(partial_local),
            source_type="local_file",
            shard_layer_start=0,
            shard_layer_end=3,
        )

    # Un-downloaded layer range rejected
    with pytest.raises(ValueError, match="missing required byte intervals"):
        await dl.ensure_model_artifacts_downloaded(
            str(partial_local),
            source_type="local_file",
            shard_layer_start=2,
            shard_layer_end=3,
        )

    # Matching multi-node layers succeed with accurate verified byte counts
    events: list[DownloadProgressEvent] = []
    artifacts = await dl.ensure_model_artifacts_downloaded(
        str(partial_local),
        source_type="local_file",
        shard_layer_start=0,
        shard_layer_end=1,
        on_event=events.append,
    )
    assert artifacts.model_path == partial_local
    assert "Local partial GGUF shard ready" in events[-1].message
    assert "[layers 0..1]" in events[-1].message
    assert 0 < events[-1].downloaded_bytes < partial_local.stat().st_size

    # Missing part-1 prefix rejected even if tensor payload range is listed
    local_idx = read_gguf_header_and_tensors(partial_local)
    _save_shard_manifest(
        partial_local,
        total_size=partial_local.stat().st_size,
        etag='"no-prefix"',
        intervals=[(local_idx.data_offset, partial_local.stat().st_size)],
    )
    with pytest.raises(ValueError, match="missing required header/fingerprint prefix"):
        await dl.ensure_model_artifacts_downloaded(
            str(partial_local),
            source_type="local_file",
            shard_layer_start=0,
            shard_layer_end=1,
        )


@pytest.mark.asyncio
async def test_start_node_gap_fills_partial_gguf_on_post_assignment_shift_and_ssd_offload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/start-node` gap-fills partial GGUF shards after Step 5 layer shift and Solo/SSD expansion."""
    monkeypatch.setenv("SHARDAI_OFFLINE_MODE", "false")
    monkeypatch.setenv("SHARDAI_ENABLE_TRACKER", "true")
    monkeypatch.setattr(downloader_module, "MIN_ONLINE_GGUF_BYTES", 4096)
    monkeypatch.setattr(downloader_module, "FINGERPRINT_HEAD_BYTES", 8192)
    monkeypatch.setattr(downloader_module, "_INITIAL_GGUF_HEADER_PROBE_BYTES", 8192)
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

    src_dir = tmp_path / "start_node_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    ref_single, _, _ = _build_tiny_qwen2_single_and_split(src_dir)
    full_bytes = ref_single.read_bytes()

    # Case A: Step 5 Cloud post_assignment shifts (0..1) -> (2..3) on a partial GGUF shard
    transport_a, transfers_a = _make_range_server({"/models/shift-qwen2.gguf": full_bytes})
    dl_a = ModelDownloader(
        cache_dir=tmp_path / "a_cache",
        models_dir=tmp_path / "a_models",
        catalog_cache_path=tmp_path / "a_cat.json",
        http_transport=transport_a,
    )
    runtime.model_downloader = dl_a

    announce_calls_a = 0

    def _tracker_shift_handler(request: httpx.Request) -> httpx.Response:
        nonlocal announce_calls_a
        if request.url.path.endswith("/announce"):
            announce_calls_a += 1
            if announce_calls_a == 1:
                return httpx.Response(
                    status_code=200,
                    json={
                        "assigned_start_layer": 0,
                        "assigned_end_layer": 1,
                        "role": "primary",
                        "peers": [],
                    },
                )
            return httpx.Response(
                status_code=200,
                json={
                    "assigned_start_layer": 2,
                    "assigned_end_layer": 3,
                    "role": "backup",
                    "peers": [
                        {
                            "peer_id": "peer-head-01",
                            "ip_address": "203.0.113.10",
                            "port": 49152,
                            "shard_layer_start": 0,
                            "shard_layer_end": 1,
                            "role": "primary",
                            "room_id": "shift-room",
                        }
                    ],
                },
            )
        return httpx.Response(status_code=200, json={"peers": []})

    runtime.tracker_client = SignalingTrackerClient(
        base_url="https://mock.tracker.local",
        max_retries=1,
        transport=httpx.MockTransport(_tracker_shift_handler),
    )

    res_a = client.post(
        "/start-node",
        json={
            "node_id": "shift-node-1",
            "model_id": "https://cdn.example.test/models/shift-qwen2.gguf",
            "source_type": "direct_url",
            "network_mode": "internet",
            "room_id": "shift-room",
            "backend": "pytorch",
            "ram_gb": 16,
            "p2p_listen_port": 49315,
            "shard_layer_start": 0,
            "shard_layer_end": 3,
            "total_layers": 32,
        },
    )
    assert res_a.status_code == 200, res_a.text
    body_a = res_a.json()
    assert body_a["shard_layer_start"] == 2
    assert body_a["shard_layer_end"] == 3
    assert announce_calls_a >= 2
    assert len(transfers_a) >= 2
    assert runtime.model_runner is not None
    assert runtime.model_runner._is_real_pytorch is True
    assert len(runtime.model_runner._layers) == 2
    client.post("/stop-node")

    # Case B: Step 5 activates ssd_offload_active / Solo full-model expansion on a partial GGUF (> 1 MiB)
    ssd_full_bytes = full_bytes + (b"\x00" * max(0, 1_100_000 - len(full_bytes)))
    transport_b, transfers_b = _make_range_server({"/models/ssd-qwen2.gguf": ssd_full_bytes})
    dl_b = ModelDownloader(
        cache_dir=tmp_path / "b_cache",
        models_dir=tmp_path / "b_models",
        catalog_cache_path=tmp_path / "b_cat.json",
        http_transport=transport_b,
    )
    runtime.model_downloader = dl_b

    # Simulate initial pre_plan believing model has 2 layers (0..1) while actual GGUF has 4 layers
    # and RAM holds at most 2 layers, so Step 5 activates ssd_offload_active + full expansion 0..3.
    orig_calc_layers = main_module.calculate_max_layers
    calc_calls = 0

    def _mock_calc_layers(*args: Any, **kwargs: Any) -> LayerAllocationPlan:
        nonlocal calc_calls
        calc_calls += 1
        model_id_arg = str(kwargs.get("model_id") or (args[0] if args else "ssd-model"))
        if calc_calls == 1:
            return LayerAllocationPlan(
                model_id=model_id_arg,
                total_layers=4,
                n_layers=2,
                shard_layer_start=0,
                shard_layer_end=1,
                model_size_gb=1.0,
                per_layer_mb=512.0,
                estimated_ram_mb=1600,
            )
        plan = orig_calc_layers(*args, **kwargs)
        return LayerAllocationPlan(
            model_id=plan.model_id,
            total_layers=plan.total_layers,
            n_layers=plan.total_layers,
            shard_layer_start=0,
            shard_layer_end=plan.total_layers - 1,
            model_size_gb=plan.model_size_gb,
            per_layer_mb=plan.per_layer_mb,
            estimated_ram_mb=plan.estimated_ram_mb,
        )

    monkeypatch.setattr(main_module, "calculate_max_layers", _mock_calc_layers)
    monkeypatch.setattr(
        ShardModelRunner,
        "_init_llama_cpp",
        lambda self, p, n: setattr(self, "_native_handle", object()),
    )
    # First cloud announce succeeds with 0..1; Step 5 triggers Solo/SSD full-model via post_assignment 0..3
    announce_calls_b = 0

    def _tracker_ssd_handler(request: httpx.Request) -> httpx.Response:
        nonlocal announce_calls_b
        if request.url.path.endswith("/announce"):
            announce_calls_b += 1
            if announce_calls_b == 1:
                return httpx.Response(
                    status_code=200,
                    json={
                        "assigned_start_layer": 0,
                        "assigned_end_layer": 1,
                        "role": "primary",
                        "peers": [],
                    },
                )
            return httpx.Response(
                status_code=200,
                json={
                    "assigned_start_layer": 0,
                    "assigned_end_layer": 3,
                    "role": "primary",
                    "peers": [],
                },
            )
        return httpx.Response(status_code=200, json={"peers": []})

    runtime.tracker_client = SignalingTrackerClient(
        base_url="https://mock.tracker.local",
        max_retries=1,
        transport=httpx.MockTransport(_tracker_ssd_handler),
    )

    # Also test OFFLINE_SOLO ssd_offload_active expansion directly by returning 2 total layers on pre_plan
    calc_calls_solo = 0

    def _mock_solo_ssd_calc(*args: Any, **kwargs: Any) -> LayerAllocationPlan:
        nonlocal calc_calls_solo
        calc_calls_solo += 1
        model_id_arg = str(kwargs.get("model_id") or (args[0] if args else "ssd-model"))
        if calc_calls_solo == 1:
            return LayerAllocationPlan(
                model_id=model_id_arg,
                total_layers=2,
                n_layers=1,
                shard_layer_start=0,
                shard_layer_end=0,
                model_size_gb=1.0,
                per_layer_mb=512.0,
                estimated_ram_mb=1200,
            )
        return LayerAllocationPlan(
            model_id=model_id_arg,
            total_layers=4,
            n_layers=2,
            shard_layer_start=0,
            shard_layer_end=1,
            model_size_gb=1.0,
            per_layer_mb=512.0,
            estimated_ram_mb=1600,
        )

    # First verify Cloud post_assignment expansion to Solo full-model (0..3) gap-fills completely
    res_b = client.post(
        "/start-node",
        json={
            "node_id": "ssd-node-cloud",
            "model_id": "https://cdn.example.test/models/ssd-qwen2.gguf",
            "source_type": "direct_url",
            "network_mode": "internet",
            "room_id": "ssd-room-1",
            "backend": "llama_cpp",
            "ram_gb": 4,
            "allow_ssd_offload": True,
            "p2p_listen_port": 49316,
            "shard_layer_start": 0,
            "shard_layer_end": 1,
            "total_layers": 4,
        },
    )
    assert res_b.status_code == 200, res_b.text
    ssd_model_path = Path(res_b.json()["model_path"])
    assert is_partial_gguf_shard(ssd_model_path) is False
    assert is_complete_gguf_file(ssd_model_path, min_bytes=4096) is True
    assert ssd_model_path.read_bytes() == ssd_full_bytes
    assert len(transfers_b) >= 2
    client.post("/stop-node")

    # Next verify OFFLINE_SOLO where Step 5 flips ssd_offload_active=True & expands to 0..3
    ssd_model_path.unlink(missing_ok=True)
    shard_manifest_path(ssd_model_path).unlink(missing_ok=True)
    transfers_b.clear()
    monkeypatch.setattr(main_module, "calculate_max_layers", _mock_solo_ssd_calc)
    monkeypatch.setattr(main_module, "_scan_all_lan_beacons", lambda **_kw: _async_return([]))

    res_solo = client.post(
        "/start-node",
        json={
            "node_id": "ssd-node-solo",
            "model_id": "https://cdn.example.test/models/ssd-qwen2.gguf",
            "source_type": "direct_url",
            "network_mode": "lan",
            "room_id": "ssd-room-2",
            "backend": "llama_cpp",
            "ram_gb": 4,
            "allow_ssd_offload": True,
            "p2p_listen_port": 49316,
            "shard_layer_start": 0,
            "shard_layer_end": 0,
            "total_layers": 2,
        },
    )
    assert res_solo.status_code == 200, res_solo.text
    assert res_solo.json()["shard_layer_start"] == 0
    assert res_solo.json()["shard_layer_end"] == 3
    assert is_partial_gguf_shard(ssd_model_path) is False
    assert ssd_model_path.read_bytes() == ssd_full_bytes
    client.post("/stop-node")


async def _async_return(value: Any) -> Any:
    return value
