# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Dispatch to physical slots while keeping optimizer ownership in logical expert order."""

import hashlib
import json
from dataclasses import dataclass
from functools import cache, wraps
from inspect import signature
from typing import cast

import torch
import torch.distributed as dist
from torchtitan.config import derive
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

from .packed_replicas import ADAPTER_NAMES, PackedReplicaBank
from .replica_layout import ReplicaLayout


def _project(x, weights, name, projection, offsets):
    def multiply(rows, matrix):
        return torch._grouped_mm(rows, matrix.flatten(1, -2).bfloat16().transpose(-2, -1), offs=offsets)

    base = weights[name]
    delta = multiply(multiply(x, weights[name + ".lora_a.weight"]), weights[name + ".lora_b.weight"])
    output = multiply(x, base) + projection._lora_scaling * delta
    return output.reshape(x.shape[0], *base.shape[1:-1])


@cache
def replicated_class(parent):
    forward_signature = signature(parent.forward)

    class Replicated(parent):
        @dataclass(kw_only=True, slots=True)
        class Config(parent.Config):
            placements: tuple
            min_transfer: int
            max_active: int

        def __init__(self, config):
            super().__init__(config)
            self.layout = ReplicaLayout(config.placements, config.w13.group_size // len(config.placements))
            self.min_transfer = config.min_transfer
            self.max_active = config.max_active
            self.bank = None
            cast("RoutedExperts", self).token_dispatcher.num_experts = self.layout.world * self.layout.width

        @wraps(parent.forward)
        def forward(self, *args, **kwargs):
            # Sharding looks up input layouts by the upstream forward parameter names.
            _, tokens, routing_scores, expert_ids, expert_counts = forward_signature.bind(self, *args, **kwargs).args
            routed_experts = cast("RoutedExperts", self)
            dispatcher = routed_experts.token_dispatcher
            mesh = dispatcher.ep_mesh
            if mesh is None:
                raise ValueError("Replicated experts require an expert-parallel group")
            group = mesh.get_group()
            if self.bank is None or self.bank.group is not group:
                self.bank = PackedReplicaBank(self.layout, group)
            counts = self.bank.prepare(self, expert_counts)
            ids = self.layout.physical_ids(expert_ids, counts, self.min_transfer, self.max_active)
            # The native dispatcher includes padding tokens in its all-to-all
            # split sizes. The router masks padding only in balancing statistics.
            physical_counts = expert_counts.new_zeros(dispatcher.num_experts)
            flat = ids.flatten().long()
            physical_counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=physical_counts.dtype))
            routed, rows, metadata = dispatcher.dispatch(tokens, routing_scores, ids, physical_counts)
            with maybe_set_sparse_mesh():
                active = rows.nonzero().flatten()
                weights = self.bank.weights(self, active.to(tokens.device))
                scores = getattr(metadata, "routed_scores_R", None)
                if active.numel() == 0:
                    output = routed
                    if scores is not None:
                        # Empty EP ranks must also run the router-score all-to-all in backward.
                        output = output + scores.sum().to(output.dtype) * 0
                else:
                    offsets = rows.index_select(0, active).cumsum(0, dtype=torch.int32)
                    gate_up = _project(routed.bfloat16(), weights, "w13", routed_experts.w13, offsets)
                    hidden = routed_experts.activation_fn(gate_up, offsets=offsets)
                    if scores is not None:
                        hidden = (hidden.float() * scores.float().reshape(-1, 1)).to(hidden.dtype)
                    output = _project(hidden, weights, "w2", routed_experts.w2, offsets).to(routed.dtype)
                    if routed_experts.output_postprocess is not None:
                        output = routed_experts.output_postprocess(output)
                output = output + weights[ADAPTER_NAMES[0]].reshape(-1)[:1].sum().to(output.dtype) * 0
            return dispatcher.combine(output, metadata, tokens)

    return Replicated


def configure_replica_placement(config, placements, *, min_transfer=512, max_active=None):
    if not isinstance(config.activation_remat, FullActivationRematConfig):
        raise ValueError("A3 packed replica routing requires full activation rematerialization")
    ep = config.parallelism.expert_parallel_degree
    if ep < 2 or min_transfer < 1:
        raise ValueError("Expected EP > 1 and a positive transfer threshold")
    if len(placements) != len(config.model.layers):
        raise ValueError("Expected one placement per model layer")
    replacements = []
    for layer, rows in zip(config.model.layers, placements, strict=True):
        if not rows:
            continue
        routed = layer.feed_forward.routed_experts
        if not isinstance(routed, RoutedExperts.Config) or not all(
            hasattr(proj._owner, "frozen_packed_parameters") and getattr(proj, "rank", 0) > 0
            for proj in (routed.w13, routed.w2)
        ):
            raise ValueError("Replica placement requires packed routed LoRA projections")
        if not isinstance(routed.token_dispatcher, AllToAllTokenDispatcher.Config):
            raise ValueError("A3 replica placement requires an all-to-all dispatcher")
        if len(rows) != ep or routed.w13.group_size % ep:
            raise ValueError("Expected one placement per EP rank and equally sized owner shards")
        layout = ReplicaLayout(rows, routed.w13.group_size // ep)
        limit = layout.width if max_active is None else max_active
        if not layout.local_experts <= limit <= layout.width:
            raise ValueError("Active expert limit must fit the owner and replica slots")
        replica = derive(
            routed,
            replicated_class(routed._owner).Config,
            placements=layout.placements,
            min_transfer=min_transfer,
            max_active=limit,
        )
        replacements.append((layer.feed_forward, replica))

    payload = json.dumps((placements, min_transfer, max_active), separators=(",", ":")).encode()
    config.training.replica_placement_digest = hashlib.sha256(payload).hexdigest()
    for feed_forward, replica in replacements:
        feed_forward.routed_experts = replica


def verify_replica_placement(digest, group, device):
    local = torch.tensor(list(bytes.fromhex(digest)), dtype=torch.uint8, device=device)
    peers = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
    dist.all_gather(peers, local, group=group)
    if any(not torch.equal(peer, local) for peer in peers):
        raise ValueError("Replica placement and routing settings differ across EP ranks")
