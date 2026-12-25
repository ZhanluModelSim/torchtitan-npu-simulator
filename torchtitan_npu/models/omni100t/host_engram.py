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
    """Own disjoint host rows even when HBM shards are replicated."""

    routing_meshes: tuple[DeviceMesh, ...] = ()
    lookup_fqn: str

    def forward(
        self,
        hash_indices: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        *,
        flat_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (hash_indices is None) == (flat_ids is None):
            raise TypeError("forward requires exactly one of hash_indices or flat_ids")
        if hash_indices is None:
            hash_indices = flat_ids
        assert hash_indices is not None
        # MemoryLayer already applied the per-order and per-head offsets.
        if valid is None or hash_indices.is_meta:
            # The balanced capture charges all requests before masking or deduplication.
            return self._lookup_rows(hash_indices)
        # Masked positions must not enter SparseAdam's support: even a zero
        # gradient would decay the moments of an earlier hit on the same row.
        hits = self._lookup_rows(hash_indices[valid])
        rows = hits.new_zeros((*hash_indices.shape, self.per_head_dim))
        rows[valid] = hits
        return rows

    def use_device_rows(self) -> None:
        """Keep the sparse training protocol but place the captured shard on device."""
        if not self.weight.is_meta:
            raise ValueError("Device-resident sharded Omni lookup requires Meta capture")
        # Parameter markers follow System3HostHashTable._mark_host_weight.
        self.weight._engram_host_offload = False  # type: ignore[attr-defined]
        self.weight._engram_device_sparse = True  # type: ignore[attr-defined]

    def shard_meta_rows(self, dims) -> None:
        if not self.weight.is_meta:
            raise ValueError("Omni distributed host tables require Meta capture")
        # A8 sequence parallelism also routes across TP, unlike dense-only FSDP.
        self._ep_mesh = (
            dims.world_mesh if dims.tp_enabled else dims.get_mesh("loss" if dims.dp_replicate_enabled else "fsdp")
        )
        axes = ["ep", "efsdp"]
        if dims.dp_replicate_enabled:
            axes.append("dp_replicate")
        self.routing_meshes = tuple(mesh for name in axes if (mesh := dims.get_mesh(name)).size() > 1)
        # Sparse mesh order is [dp_replicate, efsdp, ep]. Owner = id % world,
        # local row = id // world. The first remainder ranks own one extra row.
        self._ep_size = self._ep_mesh.size()
        self._ep_rank = self._ep_mesh.get_local_rank()
        on_device = getattr(self.weight, "_engram_device_sparse", False)
        rows, width = self.weight.shape
        quotient, remainder = divmod(rows, self._ep_size)
        local_rows = quotient + int(self._ep_rank < remainder)
        self.weight = nn.Parameter(self.weight.new_empty((local_rows, width)), requires_grad=self.weight.requires_grad)
        self._mark_host_weight()
        if on_device:
            self.use_device_rows()
