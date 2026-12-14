# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Omni's flat hash ids with the shared host table and sparse optimizer protocol."""

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from torchtitan_npu.models.system3.model import System3HostHashTable


class OmniHostTable(System3HostHashTable):
    """Own disjoint rows over EP and expert FSDP, without DP replicas."""

    routing_meshes: tuple[DeviceMesh, ...] = ()

    def forward(self, flat_ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # MemoryLayer already applied the per-order and per-head offsets.
        if flat_ids.is_meta:
            # The balanced capture charges all requests before masking or deduplication.
            return self._lookup_rows(flat_ids)
        # Masked positions must not enter SparseAdam's support: even a zero
        # gradient would decay the moments of an earlier hit on the same row.
        hits = self._lookup_rows(flat_ids[valid])
        rows = hits.new_zeros((*flat_ids.shape, self.per_head_dim))
        rows[valid] = hits
        return rows

    def shard_meta_rows(self, dims) -> None:
        if not self.weight.is_meta:
            raise ValueError("Omni distributed host tables require Meta capture")
        self._ep_mesh = dims.get_mesh("fsdp")
        self.routing_meshes = tuple(mesh for mesh in (dims.get_mesh("ep"), dims.get_mesh("efsdp")) if mesh.size() > 1)
        # ParallelDims orders the sparse mesh [efsdp, ep]. Owner = id % world,
        # local row = id // world. The first remainder ranks own one extra row.
        self._ep_size = self._ep_mesh.size()
        self._ep_rank = self._ep_mesh.get_local_rank()
        rows, width = self.weight.shape
        quotient, remainder = divmod(rows, self._ep_size)
        local_rows = quotient + int(self._ep_rank < remainder)
        self.weight = nn.Parameter(self.weight.new_empty((local_rows, width)), requires_grad=self.weight.requires_grad)
        self._mark_host_weight()
