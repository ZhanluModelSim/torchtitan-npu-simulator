# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-rank parameter, saved activation and live stage budgets."""

from __future__ import annotations

from math import gcd
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .decoder import Layer
    from .parallel import Stage


def memory(layers: list[Layer], stage: Stage, *, checkpointed: bool) -> dict[str, int]:
    g, mesh, b = stage.model, stage.mesh, stage.batch
    local_params = mesh.persistent(stage.dense, stage.experts)
    weights = local_params * 4
    adam_moments = local_params * 8
    buffers = sum(layer.hash_table_bytes for layer in layers)
    base = weights + adam_moments + buffers
    gradients = local_params * 4
    prior_grad = gradients if mesh.ga > 1 else 0
    if mesh.pp > 1 and mesh.ga > 1:
        # Unsynchronized gradients stay unsharded until the schedule ends.
        prior_grad = (stage.dense + mesh.local_experts(stage.experts)) * 4

    def dense_gather(params: int) -> int:
        return params * b.element_bytes if mesh.fsdp > 1 else 0

    def gathered(layer: Layer) -> int:
        routed = layer.ffn.expert_params
        expert = mesh.local_experts(routed) if mesh.expert_fsdp > 1 else 0
        return dense_gather(layer.params - routed) + expert * b.element_bytes

    def retained(layer: Layer) -> int:
        return layer.boundary_bytes + (0 if checkpointed else layer.intermediate_bytes)

    # Non-interleaved 1F1B: earlier stages can have more outstanding microbatches.
    live = stage.live
    incoming, _ = stage.shared(stage.indices.start)
    per_batch = incoming + sum(retained(layer) for layer in layers)
    saved = (live - 1) * per_batch + incoming
    held = dense_gather(stage.embedding) if stage.keep_weights else 0
    forward = base + prior_grad + saved + dense_gather(stage.embedding)
    for layer in layers:
        forward = max(
            forward, base + prior_grad + saved + held + layer.boundary_bytes + gathered(layer) + layer.workspace_bytes
        )
        saved += retained(layer)
        if stage.keep_weights:
            held += gathered(layer)
    chunks = gcd(8, b.seq) if g.dsa else 8
    logits = ((b.tokens + chunks - 1) // chunks) * (g.vocab_size // mesh.tp) * 4 if stage.head else 0
    head_gather = dense_gather(stage.head)
    kept_head = head_gather if g.fsdp_reshard_after_forward != "always" else 0
    after_forward = held + kept_head
    forward = max(forward, base + prior_grad + saved + held + head_gather + logits)
    dense_grad, expert_grad = stage.head, 0
    backward = base + saved + max(prior_grad, mesh.persistent(stage.head, 0) * 4) + held + head_gather + logits
    for layer in reversed(layers):
        dense_grad += layer.params - layer.ffn.expert_params
        expert_grad += layer.ffn.expert_params
        live_grads = max(prior_grad, mesh.persistent(dense_grad, expert_grad) * 4)
        workspace = (
            layer.workspace_bytes
            if checkpointed
            else max(layer.attention.saved_bytes - layer.attention.selection_bytes, layer.ffn.saved_bytes)
        )
        working = after_forward if stage.keep_weights else gathered(layer)
        backward = max(backward, base + live_grads + saved + working + workspace)
        saved -= retained(layer)
    if stage.embedding and mesh.fsdp > 1:
        backward = max(backward, base + gradients + saved + dense_gather(stage.embedding))
    optimizer = base + gradients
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


def access_bytes(stage: Stage, budget: dict[str, int], *, replay: bool) -> int:
    """Logical tensor volume, independent of inter-rank communication or device cache behavior."""
    mesh = stage.mesh
    elements = stage.dense + mesh.local_experts(stage.experts)
    # One pass over the working weights per forward/backward, one block replay
    # when checkpointed, saved activation writes/reads, FP32 gradient writes.
    reads = 2 * elements + (elements - stage.embedding - stage.head if replay else 0)
    activation_io = 2 * budget["retained_bytes_per_microbatch"]
    training = reads * stage.batch.element_bytes + activation_io + 4 * elements
    # AdamW reads gradients and reads/writes FP32 parameters and both moments.
    optimizer = 7 * budget["resident_parameter_bytes"]
    return mesh.ga * training + optimizer
