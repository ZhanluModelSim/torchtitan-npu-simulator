# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-rank parameter, saved activation and live stage budgets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any

    from .decoder import Layer
    from .parallel import Stage
    from .weights import Unit


@dataclass
class Peaks:
    """Snapshots of simultaneous allocations at feature boundaries, in bytes."""

    phase: dict[str, int] = field(default_factory=dict)
    operation: str = ""
    layer: int | None = None
    breakdown: dict[str, int] = field(default_factory=dict)
    by_feature: dict[str, int] = field(default_factory=dict)

    def visit(self, phase: str, op: str, index: int | None = None, **live: int) -> None:
        size = sum(live.values())
        if size > max(self.phase.values(), default=0):
            self.operation, self.layer, self.breakdown = op, index, live
        key = f"{phase}.{op}"
        self.by_feature[key] = max(self.by_feature.get(key, 0), size)
        self.phase[phase] = max(self.phase.get(phase, 0), size)


def memory(layers: list[Layer], stage: Stage, *, checkpointed: bool, reduce_bytes: int) -> dict[str, Any]:
    g, mesh, b = stage.model, stage.mesh, stage.batch
    layout = stage.weights
    units = layout.units

    def logical_shard(unit: Unit) -> int:
        return sum((p.elements + p.degree - 1) // p.degree for p in (unit.dense, unit.experts))

    # Padding is needed by the FSDP backing storage. AdamW sees the logical views.
    local_params = (stage.dense + stage.experts // mesh.tp + mesh.fsdp - 1) // mesh.fsdp
    padding = (sum(unit.local for unit in units) - local_params) * 4
    weights = local_params * 4
    adam_moments = local_params * 8
    buffers = sum(layer.hash_table_bytes for layer in layers)
    base = weights + adam_moments + buffers + padding
    gradients = local_params * 4
    prior_grad = gradients if mesh.ga > 1 else 0
    if mesh.pp > 1 and mesh.ga > 1:
        prior_grad = sum(unit.full for unit in units) * 4

    def retained(layer: Layer) -> int:
        return layer.boundary_bytes + (0 if checkpointed else layer.intermediate_bytes)

    peaks = Peaks()
    live = stage.live
    incoming, _ = stage.shared(stage.indices.start)
    per_batch = incoming + sum(retained(layer) for layer in layers)
    saved = (live - 1) * per_batch + incoming
    held = layout.embedding.gathered if stage.keep_weights else 0
    peaks.visit(
        "forward",
        "embedding",
        resident=base,
        gradients=prior_grad,
        saved=saved,
        weights=layout.embedding.gathered,
        prefetch=layout.layers[0].gathered if stage.embedding else 0,
    )
    for pos, (unit, layer) in enumerate(zip(layout.layers, layers, strict=True)):
        # One-unit lookahead. The all-gather output becomes the next working weight.
        workspace = layer.workspace_bytes if checkpointed else layer.intermediate_bytes
        peaks.visit(
            "forward",
            "decoder",
            stage.indices[pos],
            resident=base,
            gradients=prior_grad,
            saved=saved + layer.boundary_bytes,
            weights=held + unit.gathered,
            prefetch=units[pos + 2].gathered,
            workspace=workspace,
        )
        saved += retained(layer)
        if stage.keep_weights:
            held += unit.gathered

    chunks = g.loss_chunks or 1
    logits = ((b.tokens + chunks - 1) // chunks) * (g.vocab_size // mesh.tp) * 4 if stage.head else 0
    head_gather = layout.head.gathered
    kept_head = head_gather if g.fsdp_reshard_after_forward != "always" else 0
    # ChunkedLossWrapper explicitly releases the head before the norm backward.
    if g.loss_chunks and kept_head:
        kept_head = layout.separate_head_bytes
    after_forward = held + kept_head
    peaks.visit(
        "forward", "output", resident=base, gradients=prior_grad, saved=saved, weights=held + head_gather, logits=logits
    )
    done = logical_shard(layout.head) * 4
    peaks.visit(
        "backward",
        "output",
        resident=base,
        gradients=max(done, prior_grad),
        saved=saved,
        weights=held + head_gather,
        logits=logits,
        communication=layout.head.reduction_elements * reduce_bytes,
    )
    for pos in reversed(range(len(layers))):
        layer, unit, i = layers[pos], layout.layers[pos], stage.indices[pos]
        block = g.layers[i]
        a = block.attention
        working = after_forward + (0 if stage.keep_weights else unit.gathered)
        prefetch = 0 if stage.keep_weights else units[pos].gathered
        # Replayed intermediates live until their own backward. For AC=none
        # these tensors are already part of saved. Release the FFN before attention.
        current = saved - retained(layer) + layer.boundary_bytes
        common = dict(resident=base, gradients=max(prior_grad, done), saved=current, weights=working, prefetch=prefetch)
        rows = b.tokens * block.top_k // (mesh.tp if mesh.ep > 1 else 1)
        dispatch = rows * g.dim * b.element_bytes if mesh.ep > 1 else 0
        # A whole decoder unit reduces after its backward. FFN weight gradients
        # survive the gate backward and remain live through attention backward.
        gate = block.top_k * block.width + block.shared_width if block.experts else block.width
        gate_grad = b.tokens * gate // mesh.tp * b.element_bytes
        peaks.visit(
            "backward",
            layer.ffn.kind,
            i,
            **common,
            workspace=layer.intermediate_bytes,
            gate_gradient=gate_grad,
            ffn_weight_gradients=unit.ffn_gradients,
            communication=dispatch,
        )
        # dQ, shared dKV, and an FP32 query accumulator. Fixed-width selector
        # score gradients coexist with the forward slots, even for short prefixes.
        q = b.tokens * a.heads * a.qk
        kv = b.tokens * a.qk * (b.cp if a.nope else 1)
        attention_grad = (q + kv) * b.element_bytes + layer.attention.shared_kv_bytes
        score_grad = layer.attention.selection_bytes if not a.nope else 0
        peaks.visit(
            "backward",
            a.kind,
            i,
            **common,
            workspace=layer.intermediate_bytes - layer.ffn.saved_bytes,
            ffn_weight_gradients=unit.ffn_gradients,
            attention_gradient=attention_grad + score_grad,
            accumulator=q * 4,
            communication=kv * b.element_bytes if b.cp > 1 and a.nope else 0,
        )
        # Packed reduction input replaces the operator workspaces. The local
        # reduced gradient is cast to FP32 before accumulation in AdamW.
        done = min(gradients, done + logical_shard(unit) * 4)
        saved -= retained(layer)
        peaks.visit(
            "backward",
            "reduce_scatter",
            i,
            resident=base,
            gradients=max(prior_grad, done),
            saved=saved,
            weights=working,
            prefetch=prefetch,
            communication=unit.reduction_elements * reduce_bytes,
            cast=unit.local * reduce_bytes if reduce_bytes < 4 and unit.reduction_elements else 0,
        )
    peaks.visit(
        "backward",
        "embedding",
        resident=base,
        gradients=max(gradients, prior_grad),
        saved=saved,
        weights=after_forward if stage.keep_weights else layout.embedding.gathered,
        communication=layout.embedding.reduction_elements * reduce_bytes,
    )
    peaks.visit("optimizer", "adamw", resident=base, gradients=gradients)
    forward, backward, optimizer = (peaks.phase[k] for k in ("forward", "backward", "optimizer"))
    ep = mesh.ep
    host_local = sum(
        ((block.host_params // block.host_columns + ep - 1) // ep) * block.host_columns
        for block in g.layers[stage.indices.start : stage.indices.stop]
        if block.host_params
    )
    host_storage = {}
    if any(block.host_params for block in g.layers):
        host_storage = {
            "host_parameter_bytes_per_rank": 4 * host_local,
            "host_sparse_adam_moments_bytes_per_rank": 8 * host_local,
        }
    return {
        **host_storage,
        "fsdp_parameter_padding_bytes": padding,
        "peak_operation": peaks.operation,
        "peak_layer": peaks.layer,
        "peak_components_bytes": peaks.breakdown,
        "peak_bytes_by_feature": peaks.by_feature,
        "resident_parameter_bytes": weights,
        "adam_moments_bytes": adam_moments,
        "gradient_bytes_when_full": gradients,
        "router_table_bytes": buffers,
        "live_microbatches": live,
        "gathered_bytes_held_after_forward": after_forward,
        "retained_bytes_per_microbatch": per_batch,
        "forward_peak_bytes": forward,
        "backward_peak_bytes": backward,
        "optimizer_peak_bytes": optimizer,
        "peak_bytes_per_rank": max(forward, backward, optimizer),
    }


def access_bytes(stage: Stage, budget: dict[str, Any], *, replay: bool) -> int:
    """Logical tensor volume, independent of inter-rank communication or device cache behavior."""
    mesh = stage.mesh
    weights = sum(g.logical_bytes for u in stage.weights.units for g in (u.dense, u.experts))
    elements = stage.dense + mesh.local_experts(stage.experts)
    # One pass over the working weights per forward/backward, one block replay
    # when checkpointed, saved activation writes/reads, FP32 gradient writes.
    reads = 2 * weights + (
        weights - stage.weights.embedding.dense.logical_bytes - stage.weights.head.dense.logical_bytes if replay else 0
    )
    activation_io = 2 * budget["retained_bytes_per_microbatch"]
    training = reads + activation_io + 4 * elements
    # AdamW reads gradients and reads/writes FP32 parameters and both moments.
    optimizer = 7 * budget["resident_parameter_bytes"]
    return mesh.ga * training + optimizer
