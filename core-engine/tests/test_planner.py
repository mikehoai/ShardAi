"""Unit and regression tests for deterministic masterless cluster planning (Issue #131)."""

from __future__ import annotations

from itertools import permutations
from typing import Any

import pytest

import main
from shard_engine.planner import (
    NodeCapability,
    allocate_layers_by_stage_time,
    elect_deterministic_coordinator,
    plan_cluster_execution,
)
from shard_engine.schemas import PeerNodeInfo, PeerRole


def test_homogeneous_peers_coordinator_agrees_with_stage_zero() -> None:
    """Homogeneous peers must break node_id ties identically for Coordinator and Stage 0."""
    base_caps = [
        NodeCapability(
            node_id="node-z",
            available_ram_gb=16.0,
            available_vram_mb=8192,
            compute_tier="cuda",
            rtt_ms=0.0,
            is_primary=True,
        ),
        NodeCapability(
            node_id="node-m",
            available_ram_gb=16.0,
            available_vram_mb=8192,
            compute_tier="cuda",
            rtt_ms=12.0,
            is_primary=True,
        ),
        NodeCapability(
            node_id="node-a",
            available_ram_gb=16.0,
            available_vram_mb=8192,
            compute_tier="cuda",
            rtt_ms=45.0,
            is_primary=True,
        ),
    ]

    for perm in permutations(base_caps):
        coordinator = elect_deterministic_coordinator(perm)
        assert coordinator == "node-a"

        plan = plan_cluster_execution(
            model_id="llama-8b",
            capabilities=perm,
            total_layers=32,
            per_layer_ram_gb=0.25,
        )
        assert plan.coordinator_node_id == "node-a"
        stage_zero = next(a for a in plan.assignments if a.layer_count > 0 and a.layer_start == 0)
        assert stage_zero.node_id == plan.coordinator_node_id == "node-a"
        assert plan.assignments[0].node_id == "node-a"


def test_asymmetric_observer_relative_rtt_produces_identical_cluster_plans() -> None:
    """Observer-relative RTTs and list order must not alter coordinator or stage allocation."""
    # Peer A's local view: node-a at 0.0ms, node-b at 80.0ms, node-c at 25.0ms
    view_from_a = [
        NodeCapability(
            node_id="node-a",
            available_ram_gb=16.0,
            available_vram_mb=8192,
            compute_tier="cuda",
            rtt_ms=0.0,
            is_primary=True,
        ),
        NodeCapability(
            node_id="node-b",
            available_ram_gb=16.0,
            available_vram_mb=8192,
            compute_tier="cuda",
            rtt_ms=80.0,
            is_primary=True,
        ),
        NodeCapability(
            node_id="node-c",
            available_ram_gb=8.0,
            compute_tier="cpu",
            rtt_ms=25.0,
            is_primary=True,
        ),
    ]
    # Peer B's local view: node-b at 0.0ms, node-a at 80.0ms, node-c at None, reversed order
    view_from_b = [
        NodeCapability(
            node_id="node-c",
            available_ram_gb=8.0,
            compute_tier="cpu",
            rtt_ms=None,
            is_primary=True,
        ),
        NodeCapability(
            node_id="node-b",
            available_ram_gb=16.0,
            available_vram_mb=8192,
            compute_tier="cuda",
            rtt_ms=0.0,
            is_primary=True,
        ),
        NodeCapability(
            node_id="node-a",
            available_ram_gb=16.0,
            available_vram_mb=8192,
            compute_tier="cuda",
            rtt_ms=80.0,
            is_primary=True,
        ),
    ]

    assert elect_deterministic_coordinator(view_from_a) == "node-a"
    assert elect_deterministic_coordinator(view_from_b) == "node-a"

    alloc_a = allocate_layers_by_stage_time(view_from_a, total_layers=32, per_layer_ram_gb=0.25)
    alloc_b = allocate_layers_by_stage_time(view_from_b, total_layers=32, per_layer_ram_gb=0.25)
    assert [(c.node_id, s, e, ram) for c, s, e, ram in alloc_a] == [
        (c.node_id, s, e, ram) for c, s, e, ram in alloc_b
    ]

    plan_a = plan_cluster_execution("qwen-7b", view_from_a, total_layers=32)
    plan_b = plan_cluster_execution("qwen-7b", view_from_b, total_layers=32)

    assert plan_a.coordinator_node_id == plan_b.coordinator_node_id == "node-a"
    assert plan_a.entry_node_id == plan_b.entry_node_id == "node-a"
    assert plan_a.estimated_stage_latency_score == plan_b.estimated_stage_latency_score
    assert [
        (a.node_id, a.layer_start, a.layer_end, a.layer_count, a.role, a.estimated_ram_gb)
        for a in plan_a.assignments
    ] == [
        (a.node_id, a.layer_start, a.layer_end, a.layer_count, a.role, a.estimated_ram_gb)
        for a in plan_b.assignments
    ]


def test_runtime_build_cluster_plan_is_split_brain_free_across_identical_peers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two identical runtimes with observer-relative RTTs must agree on Coordinator and Stage 0."""
    rt_a = main.LocalNodeRuntime()
    rt_a.node_id = "peer-alpha"
    rt_a.model_id = "llama-8b"
    rt_a.total_layers = 32
    rt_a.allocated_ram_gb = 16.0
    rt_a.vram_mb = 8192
    rt_a.role = PeerRole.PRIMARY
    monkeypatch.setattr(rt_a, "detect_local_compute_tier", lambda: "cuda")
    rt_a.record_peer_rtt("peer-zeta", 42.5)
    rt_a.peers = [
        PeerNodeInfo(
            peer_id="peer-zeta",
            ip_address="192.168.1.20",
            port=49152,
            shard_layer_start=16,
            shard_layer_end=31,
            role=PeerRole.PRIMARY,
            available_ram_gb=16.0,
            available_vram_mb=8192,
            compute_tier="cuda",
            rtt_ms=42.5,
        )
    ]

    rt_b = main.LocalNodeRuntime()
    rt_b.node_id = "peer-zeta"
    rt_b.model_id = "llama-8b"
    rt_b.total_layers = 32
    rt_b.allocated_ram_gb = 16.0
    rt_b.vram_mb = 8192
    rt_b.role = PeerRole.PRIMARY
    monkeypatch.setattr(rt_b, "detect_local_compute_tier", lambda: "cuda")
    rt_b.record_peer_rtt("peer-alpha", 42.5)
    rt_b.peers = [
        PeerNodeInfo(
            peer_id="peer-alpha",
            ip_address="192.168.1.10",
            port=49152,
            shard_layer_start=0,
            shard_layer_end=15,
            role=PeerRole.PRIMARY,
            available_ram_gb=16.0,
            available_vram_mb=8192,
            compute_tier="cuda",
            rtt_ms=42.5,
        )
    ]

    plan_a = rt_a.build_cluster_plan(total_layers=32)
    plan_b = rt_b.build_cluster_plan(total_layers=32)

    assert plan_a.coordinator_node_id == "peer-alpha"
    assert plan_b.coordinator_node_id == "peer-alpha"
    assert [
        (a.node_id, a.layer_start, a.layer_end, a.layer_count, a.estimated_ram_gb)
        for a in plan_a.assignments
    ] == [
        (a.node_id, a.layer_start, a.layer_end, a.layer_count, a.estimated_ram_gb)
        for a in plan_b.assignments
    ]
    stage_zero_a = next(a for a in plan_a.assignments if a.layer_start == 0)
    stage_zero_b = next(a for a in plan_b.assignments if a.layer_start == 0)
    assert stage_zero_a.node_id == stage_zero_b.node_id == "peer-alpha"


def test_plan_cluster_execution_unsorted_entry_nodes_is_deterministic() -> None:
    """Multiple is_entry=True nodes must resolve entry_node_id deterministically by sorted node_id."""
    caps = [
        NodeCapability(
            node_id="entry-z",
            available_ram_gb=4.0,
            compute_tier="cpu",
            is_primary=False,
            is_entry=True,
        ),
        NodeCapability(
            node_id="worker-gpu",
            available_ram_gb=24.0,
            compute_tier="cuda",
            is_primary=True,
            is_entry=False,
        ),
        NodeCapability(
            node_id="entry-a",
            available_ram_gb=2.0,
            compute_tier="cpu",
            is_primary=False,
            is_entry=True,
        ),
        NodeCapability(
            node_id="entry-m",
            available_ram_gb=8.0,
            compute_tier="mps",
            is_primary=False,
            is_entry=True,
        ),
    ]

    for perm in permutations(caps):
        plan = plan_cluster_execution("qwen-14b", perm, total_layers=24)
        assert plan.entry_node_id == "entry-a"
        assert plan.coordinator_node_id == "worker-gpu"

    explicit_plan = plan_cluster_execution(
        "qwen-14b", caps, total_layers=24, entry_node_id="entry-z"
    )
    assert explicit_plan.entry_node_id == "entry-z"


def test_finalize_peer_send_populates_peer_rtt_ms_and_local_routing_uses_it() -> None:
    """_finalize_peer_send must record valid RTTs into _peer_rtt_ms for local hop routing."""
    rt = main.LocalNodeRuntime()
    rt.peers = [
        PeerNodeInfo(
            peer_id="peer-slow",
            ip_address="192.168.1.10",
            port=49152,
            shard_layer_start=16,
            shard_layer_end=31,
            role=PeerRole.PRIMARY,
            available_vram_mb=8192,
        ),
        PeerNodeInfo(
            peer_id="peer-fast",
            ip_address="192.168.1.11",
            port=49153,
            shard_layer_start=16,
            shard_layer_end=31,
            role=PeerRole.PRIMARY,
            available_vram_mb=8192,
        ),
    ]

    # Invalid / negative / non-finite RTTs must not pollute _peer_rtt_ms.
    for bad_rtt in (None, True, False, "bad", float("nan"), float("inf"), -2.0):
        rt._finalize_peer_send("peer-slow", "direct", 512, bad_rtt)
    assert rt._peer_rtt_ms == {}

    ret_slow = rt._finalize_peer_send("peer-slow", "direct", 1024, 40.0)
    assert ret_slow == 40.0
    assert rt._peer_rtt_ms["peer-slow"] == 40.0

    ret_fast = rt._finalize_peer_send("peer-fast", "direct", 1024, 5.0)
    assert ret_fast == 5.0
    assert rt._peer_rtt_ms["peer-fast"] == 5.0

    # EWMA smoothing on subsequent sample: 0.7 * 5.0 + 0.3 * 15.0 = 8.0
    rt._finalize_peer_send("peer-fast", "direct", 1024, 15.0)
    assert rt._peer_rtt_ms["peer-fast"] == 8.0

    # Local routing prefers lower measured RTT in _peer_rtt_ms.
    ordered = rt.find_candidate_peers_for_next_layer(15)
    assert [p.peer_id for p in ordered] == ["peer-fast", "peer-slow"]
