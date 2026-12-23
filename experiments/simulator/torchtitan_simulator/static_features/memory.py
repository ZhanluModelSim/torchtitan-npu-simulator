# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-rank parameter, saved activation and live stage budgets."""

from __future__ import annotations

from math import gcd
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .attention import Batch
    from .decoder import Layer
    from .structure import ModelStructure


def memory(
    layers: list[Layer],
    g: ModelStructure,
    b: Batch,
    *,
    ep: int,
    ga: int,
    shard: int,
    checkpointed: bool,
) -> dict[str, int]:
    tokens, activation_bytes = b.tokens, b.element_bytes
    # DP-shard x EP is an overlaid mesh. Expert weights are split over EP first,
    # then over the remaining FSDP dimension. DP replicas do not shard storage.
    head = g.lm_head
    head_params = g.head_params
    params = g.embedding_params + head_params + sum(layer.params for layer in layers)
    local_params = (params + shard - 1) // shard
    weights = local_params * 4
    adam_moments = local_params * 8
    # Native hash router has an int64 [vocab, top_k] lookup buffer.
    buffers = sum(layer.hash_table_bytes for layer in layers)
    base = weights + adam_moments + buffers
    gradients = local_params * 4
    prior_grad = gradients if ga > 1 else 0

    def gathered(layer: Layer) -> int:
        dense = layer.params - layer.ffn.expert_params if shard > 1 else 0
        expert = layer.ffn.expert_params // ep if shard > ep else 0
        return (dense + expert) * activation_bytes

    saved = 0
    forward = base + prior_grad + (head * activation_bytes if shard > 1 else 0)
    for layer in layers:
        forward = max(
            forward, base + prior_grad + saved + layer.boundary_bytes + gathered(layer) + layer.workspace_bytes
        )
        saved += layer.boundary_bytes + (0 if checkpointed else layer.intermediate_bytes)
    # Native ChunkedLossWrapper defaults to 8 token chunks. Each chunk's
    # float logits can be released before the next chunk.
    chunks = gcd(8, b.seq) if g.dsa else 8
    logits = ((tokens + chunks - 1) // chunks) * g.vocab_size * 4
    head_gather = head * activation_bytes if shard > 1 else 0
    forward = max(forward, base + prior_grad + saved + head_gather + logits)
    grad_params = head_params
    backward = base + saved + max(prior_grad, (grad_params + shard - 1) // shard * 4) + head_gather + logits
    for layer in reversed(layers):
        grad_params += layer.params
        live_grads = max(prior_grad, (grad_params + shard - 1) // shard * 4)
        # Saved int32 indices have no gradient allocation. Replaying a checkpoint
        # instead needs one working set, excluding retained cross-layer indices.
        workspace = (
            layer.workspace_bytes
            if checkpointed
            else max(layer.attention.saved_bytes - layer.attention.selection_bytes, layer.ffn.saved_bytes)
        )
        backward = max(backward, base + live_grads + saved + gathered(layer) + workspace)
        saved -= layer.boundary_bytes + (0 if checkpointed else layer.intermediate_bytes)
    optimizer = base + gradients
    # HostEngramTable.parallelize rounds each EP shard up to a whole row.
    host = sum(block.host_params for block in g.layers)
    host_local = sum(
        ((block.host_params // block.host_columns + ep - 1) // ep) * block.host_columns
        for block in g.layers
        if block.host_params
    )
    host_storage = {}
    if host:
        host_storage = {
            "device_parameters_global": params,
            "host_parameters_global": host,
            "host_parameter_bytes_per_rank": 4 * host_local,
            "host_sparse_adam_moments_bytes_per_rank": 8 * host_local,
        }
    return {
        "parameters_global": params + host,
        **host_storage,
        "resident_parameter_bytes": weights,
        "adam_moments_bytes": adam_moments,
        "gradient_bytes_when_full": gradients,
        "router_table_bytes": buffers,
        "forward_peak_bytes": forward,
        "backward_peak_bytes": backward,
        "optimizer_peak_bytes": optimizer,
        "peak_bytes_per_rank": max(forward, backward, optimizer),
    }
