"""Masterless decentralized P2P execution planner for ShardAi.

Computes deterministic pipeline assignments (layer allocation and execution
roles) across heterogeneous peers without relying on a fixed master node.
Any node can act as an Entry/API node while heavy transformer stages run on
the most capable available peers, bounded strictly by each node's free RAM
budget so weak consumer devices never OOM or enter disk swap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from pydantic import BaseModel, Field

ComputeTier = Literal["cuda", "mps", "cpu"]

_TIER_WEIGHTS: dict[str, float] = {
    "cuda": 4.0,
    "mps": 2.4,
    "cpu": 1.0,
}


def compute_tier_weight(tier: str | None) -> float:
    """Return relative throughput weight for a compute backend tier."""
    normalized = (tier or "cpu").strip().lower()
    return _TIER_WEIGHTS.get(normalized, 1.0)


@dataclass(frozen=True)
class NodeCapability:
    """Normalized hardware and network capability snapshot for one peer."""

    node_id: str
    available_ram_gb: float
    available_vram_mb: int = 0
    compute_tier: ComputeTier = "cpu"
    rtt_ms: float | None = None
    is_primary: bool = True
    is_entry: bool = False
    is_local: bool = False


class StageAssignment(BaseModel):
    """Deterministic assignment for one node in a cluster execution plan."""

    node_id: str
    layer_start: int = Field(..., ge=0)
    layer_end: int = Field(..., ge=0)
    layer_count: int = Field(..., ge=0)
    role: Literal["entry_only", "stage_worker", "entry_and_stage"]
    compute_tier: ComputeTier = "cpu"
    rtt_ms: float | None = None
    estimated_ram_gb: float = Field(default=0.0, ge=0.0)


class ClusterExecutionPlan(BaseModel):
    """Symmetric cluster plan reproducible identically on every room peer."""

    model_id: str
    total_layers: int = Field(..., ge=0)
    coordinator_node_id: str
    entry_node_id: str
    estimated_stage_latency_score: float = Field(default=0.0, ge=0.0)
    assignments: list[StageAssignment] = Field(default_factory=list)


def elect_deterministic_coordinator(capabilities: Sequence[NodeCapability]) -> str:
    """Elect a deterministic stateless coordinator across room peers.

    Ranks by (primary_flag, compute_tier_weight, available_ram_gb, lowest rtt_ms,
    lexicographical node_id) so every peer computes the exact same coordinator
    without leader-election network round-trips.
    """
    if not capabilities:
        return ""
    best = max(
        capabilities,
        key=lambda c: (
            1 if c.is_primary else 0,
            compute_tier_weight(c.compute_tier),
            round(max(0.0, float(c.available_ram_gb)), 3),
            -(float(c.rtt_ms) if c.rtt_ms is not None else 9999.0),
            c.node_id,
        ),
    )
    return best.node_id


def allocate_layers_by_stage_time(
    capabilities: Sequence[NodeCapability],
    total_layers: int,
    per_layer_ram_gb: float = 0.25,
    head_overhead_gb: float = 0.0,
) -> list[tuple[NodeCapability, int, int, float]]:
    """Allocate contiguous layers `[start, end)` minimizing slowest-stage latency.

    Respects each node's free RAM cap (`available_ram_gb`) after accounting for
    stage-0 embedding/mmproj overhead (`head_overhead_gb`). If an Entry node
    has zero spare RAM for layers, it acts as `entry_only` (`layer_count == 0`).
    """
    if total_layers <= 0 or not capabilities:
        return []

    layer_ram = max(0.01, float(per_layer_ram_gb))
    head_overhead = max(0.0, float(head_overhead_gb))

    # Order stage workers stably: deterministic coordinator/tier first, then node_id
    # so stage 0 gets a capable node while entry-only weak laptops stay light.
    ordered = sorted(
        capabilities,
        key=lambda c: (
            -(1 if c.is_primary else 0),
            -compute_tier_weight(c.compute_tier),
            -round(max(0.0, float(c.available_ram_gb)), 3),
            float(c.rtt_ms) if c.rtt_ms is not None else 9999.0,
            c.node_id,
        ),
    )

    max_layers_cap: dict[str, int] = {}
    weights: dict[str, float] = {}
    for idx, cap in enumerate(ordered):
        overhead = head_overhead if idx == 0 else 0.0
        usable_ram = max(0.0, float(cap.available_ram_gb) - overhead)
        cap_layers = int(usable_ram / layer_ram)
        max_layers_cap[cap.node_id] = max(0, min(total_layers, cap_layers))
        tier_w = compute_tier_weight(cap.compute_tier)
        # Weight balances compute speed and RAM capacity while guarding div-by-zero.
        weights[cap.node_id] = max(0.1, tier_w * max(0.5, usable_ram))

    # If aggregate strict RAM caps fall short of total_layers, allow proportional
    # overflow on the highest-RAM nodes rather than silently dropping tail layers.
    total_cap = sum(max_layers_cap.values())
    if total_cap == 0:
        # Degenerate all-zero RAM budget: give all layers to the first node.
        first = ordered[0]
        return [(first, 0, total_layers, total_layers * layer_ram + head_overhead)]

    counts: dict[str, int] = {cap.node_id: 0 for cap in ordered}
    eligible = [cap for cap in ordered if max_layers_cap[cap.node_id] > 0]

    # Greedy minimax step assignment: give each layer to the eligible worker whose
    # post-assignment stage score `(count + 1) / weight` is smallest.
    remaining = total_layers
    while remaining > 0:
        under_cap = [c for c in eligible if counts[c.node_id] < max_layers_cap[c.node_id]]
        pool = under_cap if under_cap else eligible
        chosen = min(
            pool,
            key=lambda c: (
                (counts[c.node_id] + 1) / weights[c.node_id],
                c.rtt_ms if c.rtt_ms is not None else 9999.0,
                c.node_id,
            ),
        )
        counts[chosen.node_id] += 1
        remaining -= 1

    allocations: list[tuple[NodeCapability, int, int, float]] = []
    cursor = 0
    for cap in ordered:
        cnt = counts[cap.node_id]
        start = cursor
        end = cursor + cnt
        cursor = end
        overhead = head_overhead if (cnt > 0 and start == 0) else 0.0
        est_ram = round(cnt * layer_ram + overhead, 3)
        allocations.append((cap, start, end, est_ram))
    return allocations


def plan_cluster_execution(
    model_id: str,
    capabilities: Sequence[NodeCapability],
    total_layers: int,
    per_layer_ram_gb: float = 0.25,
    head_overhead_gb: float = 0.0,
    entry_node_id: str | None = None,
) -> ClusterExecutionPlan:
    """Build a complete symmetric ClusterExecutionPlan for a room/swarm."""
    coordinator_id = elect_deterministic_coordinator(capabilities)
    resolved_entry = entry_node_id
    if not resolved_entry:
        entry_nodes = [c.node_id for c in capabilities if c.is_entry]
        resolved_entry = entry_nodes[0] if entry_nodes else coordinator_id

    allocations = allocate_layers_by_stage_time(
        capabilities=capabilities,
        total_layers=total_layers,
        per_layer_ram_gb=per_layer_ram_gb,
        head_overhead_gb=head_overhead_gb,
    )
    assignments: list[StageAssignment] = []
    worst_score = 0.0
    for cap, start, end, est_ram in allocations:
        cnt = max(0, end - start)
        if cnt > 0:
            score = cnt / max(0.1, compute_tier_weight(cap.compute_tier))
            worst_score = max(worst_score, score)
        is_entry = cap.node_id == resolved_entry or cap.is_entry
        if is_entry and cnt == 0:
            role: Literal["entry_only", "stage_worker", "entry_and_stage"] = "entry_only"
        elif is_entry and cnt > 0:
            role = "entry_and_stage"
        else:
            role = "stage_worker"
        assignments.append(
            StageAssignment(
                node_id=cap.node_id,
                layer_start=start,
                layer_end=end,
                layer_count=cnt,
                role=role,
                compute_tier=cap.compute_tier,
                rtt_ms=cap.rtt_ms,
                estimated_ram_gb=est_ram,
            )
        )

    return ClusterExecutionPlan(
        model_id=model_id,
        total_layers=total_layers,
        coordinator_node_id=coordinator_id,
        entry_node_id=resolved_entry,
        estimated_stage_latency_score=round(worst_score, 3),
        assignments=assignments,
    )
