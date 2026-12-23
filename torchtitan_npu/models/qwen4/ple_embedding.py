# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed import _functional_collectives as funcol
from torch.distributed.tensor import DeviceMesh, DTensor, Replicate, Shard
from torch.nn import functional as F


class RowShardedPLEEmbedding(nn.Embedding):
    """Keep PLE rows on their owning ranks and route unique lookup requests."""

    def __init__(self, original: nn.Embedding, mesh: DeviceMesh, output_dtype: torch.dtype):
        coordinate = mesh.get_coordinate()
        if mesh.ndim not in (1, 2) or coordinate is None:
            raise ValueError("PLE embedding requires a shard mesh or a replica-by-shard mesh containing this rank")
        if (
            original.padding_idx is not None
            or original.max_norm is not None
            or original.sparse
            or original.scale_grad_by_freq
        ):
            raise ValueError("PLE routing expects the default dense HF n-gram embedding")
        world_size = mesh.size(-1)
        rows_per_rank = (original.num_embeddings + world_size - 1) // world_size
        start = min(coordinate[-1] * rows_per_rank, original.num_embeddings)
        size = min(rows_per_rank, original.num_embeddings - start)
        weight = original.weight
        # TorchTitan constructs the global module on meta. With a materialized
        # module, clone only our rows so a view cannot retain the global table.
        local = weight.detach().narrow(0, start, size).clone()
        placements = [Shard(0)] if mesh.ndim == 1 else [Replicate(), Shard(0)]
        sharded = DTensor.from_local(local, mesh, placements, shape=weight.shape, stride=weight.stride())
        super().__init__(
            original.num_embeddings, original.embedding_dim, _weight=sharded, _freeze=not weight.requires_grad
        )
        self.rows_per_rank = rows_per_rank
        self.output_dtype = output_dtype

    # Keep the input keyword accepted by nn.Embedding.forward.
    def forward(self, input: torch.Tensor) -> torch.Tensor:  # pylint: disable=redefined-builtin
        weight = cast("DTensor", self.weight)
        mesh = weight.device_mesh
        group = mesh.get_group(mesh.ndim - 1)
        # Sorted unique IDs already group requests by owner. Repeated tokens
        # share one request; index_select's backward sums their gradients.
        ids, inverse = torch.unique(input.reshape(-1), sorted=True, return_inverse=True)
        owners = torch.div(ids, self.rows_per_rank, rounding_mode="floor")
        sends = torch.bincount(owners, minlength=mesh.size(-1))
        receives = torch.empty_like(sends)
        dist.all_to_all_single(receives, sends, group=group)
        send_sizes, recv_sizes = sends.tolist(), receives.tolist()
        local_ids = torch.empty(sum(recv_sizes), dtype=ids.dtype, device=ids.device)
        dist.all_to_all_single(local_ids, ids.remainder(self.rows_per_rank), recv_sizes, send_sizes, group=group)
        local_weight = weight.to_local()
        if mesh.ndim == 2 and local_weight.requires_grad and torch.is_grad_enabled():
            # The owner receives contributions within its shard group. Sum
            # corresponding rows across replicas just as HSDP does for dense parameters.
            replica_group = mesh.get_group(0)
            local_weight.register_hook(
                lambda grad: funcol.wait_tensor(funcol.all_reduce(grad.contiguous(), "sum", replica_group))
            )
        rows = F.embedding(local_ids, local_weight).to(self.output_dtype)
        # The reverse all-to-all in backward sends every rank's contributions
        # to the same owning row. FSDP must not reduce these gradients again.
        returned = funcol.all_to_all_single_autograd(rows, send_sizes, recv_sizes, group)
        return returned.index_select(0, inverse).reshape(*input.shape, self.embedding_dim)
