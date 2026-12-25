# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Aggregate one representative per PP stage and contiguous CP slab."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .attention import Batch, indexer_work
from .communication import Traffic, traffic
from .decoder import layer, vector_work
from .memory import access_bytes, memory
from .parallel import Mesh, Stage, tensor_partition

if TYPE_CHECKING:
    from torchtitan_simulator.config import SimulationConfig

    from .structure import ModelStructure


@dataclass
class Profile:
    rank: int
    stage: Stage
    flops: list[int]
    execution: list[int]
    vectors: list[int]
    peaks: list[int]
    access: list[int]
    communication: list[Traffic]

    @property
    def send(self) -> list[int]:
        return [c.send.total() for c in self.communication]

    @property
    def receive(self) -> list[int]:
        return [c.receive.total() for c in self.communication]

    def summary(self) -> dict[str, object]:
        stage = self.stage
        return {
            "representative_rank": self.rank,
            "rank_count": stage.mesh.tp * stage.mesh.dp,
            "pp_rank": stage.index,
            "cp_rank": stage.batch.offset // stage.batch.seq,
            "layer_range": [stage.indices.start, stage.indices.stop],
            "step_flops_range": self.flops,
            "step_execution_matrix_flops_range": self.execution,
            "step_vector_ops_range": self.vectors,
            "peak_bytes_range": self.peaks,
            "step_access_bytes_range": self.access,
            "step_send_bytes_range": self.send,
            "step_receive_bytes_range": self.receive,
        }


def _profile(
    s: SimulationConfig, stage: Stage, rank: int, selected: dict[str, object] | None, unique_fraction: float
) -> Profile:
    mesh, g, b, indices = stage.mesh, stage.model, stage.batch, stage.indices
    layers = [layer(g, b, i) for i in indices]
    parts: Counter[str] = Counter()
    for block in layers:
        parts.update(block.forward)
    blocks = parts.total()
    if stage.head:
        parts["lm_head_and_hc_head" if g.hc_head else "lm_head"] = 2 * b.tokens * (g.lm_head + g.hc_head // mesh.tp)
    fwd = parts.total()
    backward = 2 * fwd + sum(block.attention.backward_adjustment for block in layers)
    low = s.activation_checkpoint_mode == "full"
    high = s.activation_checkpoint_mode != "none"
    reduce_bytes = 2 if s.mixed_precision_reduce == "bfloat16" else 4
    budgets = {ac: memory(layers, stage, checkpointed=ac, reduce_bytes=reduce_bytes) for ac in {low, high}}
    costs = {ac: traffic(stage, reduce_bytes, ac, unique_fraction) for ac in budgets}
    replay = [blocks * int(ac) for ac in (low, high)]
    flops = [(fwd + backward + value) * mesh.ga for value in replay]
    local = replace(g, layers=g.layers[indices.start : indices.stop])
    indexer = indexer_work(local, b, [block.attention for block in layers])
    rotations = indexer["hadamard_forward_flops"]
    qk_rebuild = 0
    vector_fwd: Counter[str] = Counter()
    vector_bwd: Counter[str] = Counter()
    for i, block in zip(indices, layers, strict=True):
        a = g.layers[i].attention
        qk_rebuild += 2 * block.attention.pairs * a.heads * a.qk
        for key, (forward_ops, backward_ops) in vector_work(g, b, i, block).items():
            vector_fwd[key] += forward_ops
            vector_bwd[key] += backward_ops
    # The checkpoint replay includes fixed rotations but no extra backward.
    execution = [
        value + (qk_rebuild + (2 + int(ac)) * rotations) * mesh.ga for value, ac in zip(flops, (low, high), strict=True)
    ]
    vectors = [(vector_bwd.total() + (1 + int(ac)) * vector_fwd.total()) * mesh.ga for ac in (low, high)]
    peaks = sorted(budgets[ac]["peak_bytes_per_rank"] for ac in (low, high))
    access = sorted(access_bytes(stage, budgets[ac], replay=ac) for ac in (low, high))
    if selected is not None:
        spec = local.layers[0].attention
        selected.update(
            {
                "q_shape_bshd_per_rank": [b.size, b.seq, spec.heads, spec.qk],
                "shared_kv_shape_bshd_per_rank": [b.size, b.seq, 1, spec.qk],
                "attention_pairs_per_rank_before_heads": sum(block.attention.pairs for block in layers),
                "indexer_pairs_per_rank_before_heads": sum(block.attention.index_pairs for block in layers),
                "indexer_per_rank_microbatch": indexer,
                "vector_operations": {
                    "forward_per_rank_microbatch": dict(vector_fwd),
                    "backward_per_rank_microbatch": dict(vector_bwd),
                },
                "compute": {
                    "unit": "FLOPs",
                    "backward_qk_rebuild_per_rank_microbatch": qk_rebuild,
                    "forward_components_per_rank_microbatch": dict(parts),
                    "forward_per_rank_microbatch": fwd,
                    "backward_per_rank_microbatch_estimate": backward,
                    "recompute_per_rank_microbatch_range": replay,
                },
                "memory": {
                    **max(budgets.values(), key=lambda m: m["peak_bytes_per_rank"]),
                    "peak_bytes_per_rank_range": peaks,
                },
            }
        )
    return Profile(rank, stage, flops, execution, vectors, peaks, access, [costs[low], costs[high]])


def _totals(profiles: list[Profile], selected: Profile, name: str, prefix: str) -> dict[str, object]:
    count = selected.stage.mesh.dp * selected.stage.mesh.tp
    spans: list[list[int]] = [getattr(p, name) for p in profiles]
    total = [sum(values) * count for values in zip(*spans, strict=True)]
    world = count * len(profiles)
    return {
        f"{prefix}_per_rank_range": getattr(selected, name),
        f"{prefix}_global_range": total,
        f"{prefix}_mean_rank_range": [value / world for value in total],
        f"{prefix}_max_rank_range": [max(values) for values in zip(*spans, strict=True)],
        f"{prefix}_max_rank": max(profiles, key=lambda p: getattr(p, name)[1]).rank,
    }


def _operations(profiles: list[Profile], selected: Profile) -> dict[str, object]:
    count = selected.stage.mesh.dp * selected.stage.mesh.tp
    totals: list[Counter[str]] = [Counter(), Counter()]
    for profile in profiles:
        for total, comm in zip(totals, profile.communication, strict=True):
            total.update(comm.send)
    return {
        key: {
            "send_bytes_per_rank_range": [c.send[key] for c in selected.communication],
            "receive_bytes_per_rank_range": [c.receive[key] for c in selected.communication],
            "send_bytes_global_range": [t[key] * count for t in totals],
        }
        for key in sorted(totals[1])
        if totals[1][key]
    }


def distributed(s: SimulationConfig, g: ModelStructure, unique_fraction: float) -> dict[str, object]:
    mesh = Mesh.resolve(s, g)
    model = tensor_partition(g, mesh)
    profiles: list[Profile] = []
    result: dict[str, object] = {}
    stage_size = s.world_size // mesh.pp
    pp_rank, inner = divmod(s.logical_rank, stage_size)
    cp_rank = (inner // mesh.tp) % mesh.cp
    seq = s.seq_len // mesh.cp
    size = 4 if s.mixed_precision_param == "float32" else 2
    for i, indices in enumerate(mesh.stages(len(g.layers))):
        for j in range(mesh.cp):
            b = Batch(mesh.batch, seq, size, mesh.tp, mesh.cp, mesh.ep, j * seq)
            stage = Stage(model, mesh, b, i, indices)
            rank = i * stage_size + j * mesh.tp
            profiles.append(_profile(s, stage, rank, result if (i, j) == (pp_rank, cp_rank) else None, unique_fraction))
    selected = profiles[pp_rank * mesh.cp + cp_rank]
    params = g.embedding_params + g.head_params + sum(block.params for block in g.layers)
    host = sum(block.host_params for block in g.layers)
    memory_report = result["memory"]
    compute = result["compute"]
    assert isinstance(memory_report, dict) and isinstance(compute, dict)
    memory_report["parameters_global"] = params + host
    if host:
        memory_report.update(device_parameters_global=params, host_parameters_global=host)
    memory_report["max_peak_bytes_range"] = [max(p.peaks[i] for p in profiles) for i in (0, 1)]
    memory_report["mean_peak_bytes_range"] = [sum(p.peaks[i] for p in profiles) / len(profiles) for i in (0, 1)]
    memory_report["max_peak_rank"] = max(profiles, key=lambda p: p.peaks[1]).rank
    compute.update(_totals(profiles, selected, "flops", "step"))
    compute.update(_totals(profiles, selected, "execution", "execution_matrix_step"))
    vector_report = result["vector_operations"]
    assert isinstance(vector_report, dict)
    vector_report.update(_totals(profiles, selected, "vectors", "step"))
    return {
        **result,
        "global_batch_size": mesh.batch * mesh.ga * mesh.dp,
        "gradient_accumulation": mesh.ga,
        "parallelism": {
            "world_size": s.world_size,
            "logical_rank": s.logical_rank,
            "dp": mesh.dp,
            "dp_replicate": mesh.replicas,
            "dp_shard": mesh.shard,
            "fsdp": mesh.fsdp,
            "expert_fsdp": mesh.expert_fsdp,
            "tp": mesh.tp,
            "cp": mesh.cp,
            "ep": mesh.ep,
            "pp": mesh.pp,
            "fsdp_reshard_after_forward": g.fsdp_reshard_after_forward,
            "pipeline_estimate_only": mesh.pp > 1,
            "pp_rank": pp_rank,
            "cp_rank": cp_rank,
            "ep_rank": inner % mesh.ep,
            "tp_rank": inner % mesh.tp,
            "dp_rank": inner // (mesh.tp * mesh.cp),
            "rank_groups": [p.summary() for p in profiles],
        },
        "communication": {
            **_totals(profiles, selected, "send", "step_send_bytes"),
            **_totals(profiles, selected, "receive", "step_receive_bytes"),
            "by_operation": _operations(profiles, selected),
            **(
                {
                    "engram_unique_fraction": unique_fraction,
                    "engram_send_bytes_per_rank_bounds": [
                        selected.communication[0].engram_bounds[0],
                        selected.communication[1].engram_bounds[1],
                    ],
                }
                if host
                else {}
            ),
            "fsdp_groups": {
                name: {
                    "degree": groups[0].degree,
                    "logical_elements": sum(group.elements for group in groups),
                    "padded_elements": sum(group.padded for group in groups),
                    "fp32_extra_bytes_per_gather": sum(group.fp32_extra_bytes for group in groups),
                }
                for name, groups in (
                    ("dense", [unit.dense for unit in selected.stage.weights.units]),
                    ("experts", [unit.experts for unit in selected.stage.weights.units]),
                )
                if any(group.elements for group in groups)
            },
        },
        "memory_access": _totals(profiles, selected, "access", "step_bytes"),
    }
