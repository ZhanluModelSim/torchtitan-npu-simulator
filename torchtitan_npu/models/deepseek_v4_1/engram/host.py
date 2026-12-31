# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Host-authoritative Engram storage, sparse training and Torch lookup."""

from __future__ import annotations

import copy
import logging
import math
from collections import OrderedDict
from collections.abc import ItemsView, ValuesView
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import DeviceMesh

from .checkpoint import checkpoint_shard
from .core import EngramTable
from .lookup import HostEngramLookup, _lookup_grad_rows, _lookup_rows

try:  # torch builds differ in the opaque-object custom-class API surface
    from torch._library.opaque_object import (  # pyrefly: ignore [missing-module-attribute]
        CustomClassBase,  # pyrefly: ignore [missing-module-attribute]
        register_opaque_type,  # pyrefly: ignore [missing-module-attribute]
    )

    _HAS_OPAQUE_OBJECT_API = True
except ImportError:  # torch build without the opaque-object custom-class API
    _HAS_OPAQUE_OBJECT_API = False

logger = logging.getLogger(__name__)


_JOINT_TABLE_MESHES: dict[tuple[dist.ProcessGroup, ...], DeviceMesh] = {}


def _joint_table_mesh(parallelism_context, *, include_dp_replicate: bool = False) -> DeviceMesh:
    candidate_axes = ("dp_replicate", "edp_shard", "ep") if include_dp_replicate else ("edp_shard", "ep")
    axes = [axis for axis in candidate_axes if parallelism_context.get_optional_mesh(axis) is not None]
    mesh = parallelism_context.get_mesh(axes)
    key = tuple(mesh.get_group(axis) for axis in axes)
    if key not in _JOINT_TABLE_MESHES:
        ranks = mesh.mesh.flatten().tolist()
        group = dist.new_group(ranks=ranks, use_local_synchronization=True)
        assert isinstance(group, dist.ProcessGroup)
        _JOINT_TABLE_MESHES[key] = DeviceMesh.from_group(
            group, mesh.device_type, mesh=ranks, mesh_dim_names=("engram_shard",)
        )
    return _JOINT_TABLE_MESHES[key]


class _HostEngramBufferDict(OrderedDict[str, torch.Tensor | None]):
    """OrderedDict backing ``HostEngramTable._buffers`` with a lazy COO view.

    Keeping ``_pending_sparse_grad`` registered as a non-persistent buffer lets
    ``SDCReplayer`` capture, digest, and restore pending gradients without
    materializing a full coalesced COO tensor during normal training steps.
    """

    def __init__(self, owner: HostEngramTable) -> None:
        super().__init__()
        self._owner = owner

    def _raw_get(self, key: str, default: torch.Tensor | None = None) -> torch.Tensor | None:
        return super().get(key, default)

    def _raw_set(self, key: str, value: torch.Tensor | None) -> None:
        super().__setitem__(key, value)

    def _raw_pop(self, key: str, default: torch.Tensor | None = None) -> torch.Tensor | None:
        return super().pop(key, default)

    def __getitem__(self, key: str) -> torch.Tensor | None:
        if key == "_pending_sparse_grad" and key in self:
            return self._owner._materialize_pending_sparse_grad_buffer()
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key == "_pending_sparse_grad" and key in self:
            return self._owner._materialize_pending_sparse_grad_buffer()
        return super().get(key, default)

    def items(self):  # type: ignore[override]
        return ItemsView(self)

    def values(self):  # type: ignore[override]
        return ValuesView(self)

    def __setitem__(self, key: str, value: torch.Tensor | None) -> None:
        if key == "_pending_sparse_grad" and key in self:
            self._owner._set_pending_sparse_grad_buffer(value)
            return
        super().__setitem__(key, value)

    def __deepcopy__(self, memo: dict[int, Any]) -> _HostEngramBufferDict:
        owner = copy.deepcopy(self._owner, memo)
        copied = _HostEngramBufferDict(owner)
        memo[id(self)] = copied
        for key in self:
            raw_val = super().get(key)
            super(_HostEngramBufferDict, copied).__setitem__(key, copy.deepcopy(raw_val, memo))
        return copied


class HostEngramTable(EngramTable):
    """CPU table sharded over EP or EFSDP x EP, with Torch lookup and SparseAdam."""

    uses_host_offload = True
    _offload_excluded_buffers = frozenset({"_pending_sparse_grad"})

    @dataclass(kw_only=True, slots=True)
    class Config(EngramTable.Config):
        pin_memory: bool = False
        shard_over_efsdp: bool = False

    def __init__(self, config: Config):
        super().__init__(config)
        self.pin_memory = config.pin_memory
        self.shard_over_efsdp = config.shard_over_efsdp
        self._shard_over_dp_replicate = False
        self._table_mesh: DeviceMesh | None = None
        self._efsdp_size = 1
        self._ep_rank = 0
        self._ep_size = 1
        self._pending_grad_blocks: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._has_pending_sparse_grad: bool = False
        existing_buffers = self._buffers
        buffer_dict = _HostEngramBufferDict(self)
        for name, buf in existing_buffers.items():
            buffer_dict._raw_set(name, buf)
        self._buffers = buffer_dict
        self._pending_sparse_grad: torch.Tensor | None
        self.register_buffer("_pending_sparse_grad", None, persistent=False)
        self._grad_keepalive = torch.zeros((), requires_grad=True)
        self._replica_group: dist.ProcessGroup | None = None
        self._replica_size = 1
        self.graph_training = False
        # Opaque custom-op handles may not be created inside a compiled
        # region, so materialize one per table up front and reuse it. On torch
        # builds without the opaque-object API the legacy lookup runs instead.
        self._host_lookup_handle = HostEngramTableHandle(self) if _HAS_OPAQUE_OBJECT_API else None
        self._mark_host_weight()

    def forward(
        self,
        input_ids_T: torch.Tensor,
        positions_T: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        # EngramTable flattens the token/head axes with ``view``. Nested FSDP
        # warns that returning a view can lose its pre-backward hook if a
        # caller later performs an in-place op, so end the view chain at this
        # module boundary.
        with torch.set_grad_enabled(torch.is_grad_enabled() and (self.weight.requires_grad or self.graph_training)):
            return super().forward(input_ids_T, positions_T, **kwargs).clone()

    def _mark_host_weight(self) -> None:
        # Optimizer construction follows parallelize/to_empty, so preserve the
        # Host marker and global row geometry survive parameter replacement.
        self.weight._engram_host_offload = True  # type: ignore[attr-defined]
        shard_rank = self._table_mesh.get_local_rank() if self._table_mesh is not None else self._ep_rank
        shape = tuple(self.weight.shape)
        self.weight._engram_checkpoint_metadata = {  # type: ignore[attr-defined]
            "global_shape": (self.num_embeddings, self.embedding_dim),
            "global_offsets": ((shard_rank * shape[0], 0),),
            "local_offsets": ((0, 0),),
            "local_sizes": (shape,),
        }

    def _checkpoint_view(self, tensor):
        if not hasattr(dcp, "CheckpointableTensor") and tuple(tensor.shape) == (
            self.num_embeddings,
            self.embedding_dim,
        ):
            return tensor
        shard_rank = self._table_mesh.get_local_rank() if self._table_mesh is not None else self._ep_rank
        return checkpoint_shard(tensor, offset=shard_rank * self.weight.shape[0], logical_rows=self.num_embeddings)

    @property
    def lookup_mesh(self):
        return self._table_mesh if self._table_mesh is not None else self.ep_mesh

    def _checkpoint_suffix(self) -> str:
        if self._table_mesh is not None:
            return f".efsdp_ep_shard_{self._table_mesh.get_local_rank():05d}_of_{self._table_mesh.size():05d}"
        if self._ep_size <= 1:
            return ""
        return f".ep_shard_{self._ep_rank:05d}_of_{self._ep_size:05d}"

    def _parallelize(self, parallelism_context) -> None:
        ep_mesh = parallelism_context.get_optional_mesh("ep")
        ep_size = ep_mesh.size() if ep_mesh is not None else 1
        self._table_mesh = None
        self._efsdp_size = 1
        if self.shard_over_efsdp:
            if ep_size <= 1:
                raise ValueError("Engram EFSDP sharding requires EP > 1.")
            efsdp_axes = ("dp_replicate", "edp_shard") if self._shard_over_dp_replicate else ("edp_shard",)
            self._efsdp_size = math.prod(
                m.size() for axis in efsdp_axes if (m := parallelism_context.get_optional_mesh(axis)) is not None
            )
            if self._efsdp_size > 1:
                self._table_mesh = (
                    _joint_table_mesh(parallelism_context, include_dp_replicate=True)
                    if self._shard_over_dp_replicate
                    else _joint_table_mesh(parallelism_context)
                )
        shard_size = ep_size * self._efsdp_size
        if self.num_embeddings % shard_size != 0:
            raise ValueError(
                f"Engram table has {self.num_embeddings} physical rows, not divisible by its shard degree {shard_size}."
            )

        # Keep weight out of generic SpmdLayout distribution. Hash metadata is
        # still parallelized by the inherited sharding config.
        global_weight = self._parameters.pop("weight")
        assert isinstance(global_weight, torch.nn.Parameter)
        try:
            super()._parallelize(parallelism_context)
        finally:
            local_rows = self.num_embeddings // shard_size
            local_weight = torch.nn.Parameter(
                torch.empty(
                    local_rows,
                    self.embedding_dim,
                    dtype=global_weight.dtype,
                    device=global_weight.device,
                ),
                requires_grad=global_weight.requires_grad,
            )
            self.register_parameter("weight", local_weight)

        self._ep_rank = ep_mesh.get_local_rank() if ep_mesh is not None else 0
        self._ep_size = ep_size
        self._mark_host_weight()
        logger.info(
            "Engram layer %d: %s, CPU shard %s, EP%d x EFSDP%d storage shards, SparseAdam",
            self.layer_id,
            type(self).__name__,
            tuple(self.weight.shape),
            ep_size,
            self._efsdp_size,
        )

    def wire_sparse_grad_replicas(self, *, edp_mesh, edp_mesh_dims=None) -> None:
        """Record the ranks that hold a copy of this EP shard.

        By default EFSDP and DP-replicate carry replicas of each EP shard.
        With joint table sharding, only DP-replicate carries replicas. FSDP performs
        the equivalent reduction for the parameters it manages; this table is
        deliberately unmanaged, so it has to do it itself.

        Under the SPMD backends ``edp_mesh`` is the whole sparse storage mesh,
        EP axis included, and ``edp_mesh_dims`` is what names its data-parallel
        axes. Reducing over the EP axis as well would sum shards that own
        disjoint row ranges, so the axes are selected rather than flattened
        wholesale.
        """
        self._replica_group = None
        self._replica_size = 1
        if edp_mesh is None:
            return
        if edp_mesh_dims is not None:
            replica_axes = (edp_mesh_dims.replicate,)
            if self._efsdp_size == 1:
                replica_axes += (edp_mesh_dims.shard,)
            # Dense FSDP may fold (dp_shard, cp) into a tuple of shard axes.
            axes = tuple(name for axis in replica_axes if axis for name in ((axis,) if isinstance(axis, str) else axis))
            if not axes:
                return
            replica_mesh = edp_mesh[axes]
        elif self._efsdp_size > 1:
            if not edp_mesh.mesh_dim_names or "dp_replicate" not in edp_mesh.mesh_dim_names:
                return
            replica_mesh = edp_mesh["dp_replicate"]
        else:
            replica_mesh = edp_mesh
        if replica_mesh.size() <= 1:
            return
        # Replica groups for different EP shards are disjoint. Only members
        # participate in creating their group; no private mesh flattening API.
        self._replica_group = cast(
            "dist.ProcessGroup",
            (
                replica_mesh.get_group()
                if replica_mesh.ndim == 1
                else dist.new_group(ranks=replica_mesh.mesh.flatten().tolist(), use_local_synchronization=True)
            ),
        )
        self._replica_size = replica_mesh.size()
        logger.info(
            "Engram layer %d reduces its sparse gradient across %d replicas of its EP shard",
            self.layer_id,
            self._replica_size,
        )

    @torch.no_grad()
    def reduce_sparse_gradient_across_replicas(self) -> None:
        """Sum this step's sparse gradient over the replicas of this shard.

        Called from the gradient clipper, which TorchTitan runs unconditionally
        before every optimizer step, so the norm is taken on the reduced
        gradient. Each rank pads its owner-local rows to the group maximum,
        all-gathers them, and coalesces: every replica ends up with the same
        summed gradient, which keeps their weights and SparseAdam state in step
        without ever materializing a dense shard gradient.
        """
        group = self._replica_group
        if group is None:
            return

        device = self.token_id_map.device
        local_count = sum(b_ids.numel() for b_ids, _ in self._pending_grad_blocks)

        # Row counts differ per replica, so the gather has to be padded to the
        # largest one; collecting the counts first also says where to cut.
        counts = torch.zeros(self._replica_size, dtype=torch.int64, device=device)
        counts[dist.get_rank(group)] = local_count
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=group)
        max_rows = int(counts.max())
        if max_rows == 0:
            return

        padded_ids = torch.zeros(max_rows, dtype=torch.int64, device=device)
        padded_values = torch.zeros(max_rows, self.embedding_dim, dtype=torch.float32, device=device)
        offset = 0
        for b_ids, b_vals in self._pending_grad_blocks:
            n = b_ids.numel()
            if n:
                end = offset + n
                padded_ids[offset:end] = b_ids.to(device=device)
                padded_values[offset:end] = b_vals.to(device=device)
                offset = end

        gathered_ids = [torch.empty_like(padded_ids) for _ in range(self._replica_size)]
        gathered_values = [torch.empty_like(padded_values) for _ in range(self._replica_size)]
        dist.all_gather(gathered_ids, padded_ids, group=group)
        dist.all_gather(gathered_values, padded_values, group=group)
        del padded_ids, padded_values

        self._pending_grad_blocks.clear()
        self._has_pending_sparse_grad = True
        self._host_buffers()._raw_set("_pending_sparse_grad", None)
        for replica in range(self._replica_size):
            rows = int(counts[replica])
            if rows:
                rep_ids = gathered_ids.pop(0)[:rows].to(device="cpu", copy=True)
                rep_vals = gathered_values.pop(0)[:rows].to(device="cpu", copy=True)
                self._accumulate_cpu_rows(rep_ids, rep_vals)
            else:
                gathered_ids.pop(0)
                gathered_values.pop(0)

    def _host_buffers(self) -> _HostEngramBufferDict:
        assert isinstance(self._buffers, _HostEngramBufferDict)
        return self._buffers

    def _apply(self, fn, recurse=True):
        """Apply device transforms to metadata while keeping weight and pending sparse grad on CPU."""
        weight = self._parameters.pop("weight")
        pending_sparse_grad = self._host_buffers()._raw_pop("_pending_sparse_grad", None)
        assert isinstance(weight, torch.nn.Parameter)
        try:
            result = super()._apply(fn, recurse=recurse)
        finally:
            if weight.is_meta:
                materialized = torch.empty(
                    weight.shape,
                    dtype=weight.dtype,
                    device="cpu",
                    pin_memory=self.pin_memory,
                )
                weight = torch.nn.Parameter(materialized, requires_grad=weight.requires_grad)
            self.register_parameter("weight", weight)
            self._host_buffers()._raw_set("_pending_sparse_grad", pending_sparse_grad)
            self._non_persistent_buffers_set.add("_pending_sparse_grad")
            self._mark_host_weight()
        return result

    def storage_dtype(self, *, param_dtype: torch.dtype) -> torch.dtype:
        # The CPU shard is passed to FSDP as an ignored parameter, so the
        # mixed-precision policy never casts it.
        return self.weight.dtype

    def _init_self_parameters(self) -> None:
        if self.weight.device.type != "cpu":
            raise RuntimeError(
                f"Host-offload Engram weight must be on CPU during initialization, got {self.weight.device}."
            )
        # Rank-dependent streams avoid repeating the same local shard on every
        # EP owner. Exact cross-EP-degree initialization parity is not promised;
        # checkpoints preserve the initialized values thereafter.
        shard_rank = self._table_mesh.get_local_rank() if self._table_mesh is not None else self._ep_rank
        seed = (torch.initial_seed() + 1000003 * self.layer_id + 9176 * shard_rank) % (2**63 - 1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self._init_param("weight", self.weight)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        # The table is CPU-resident, while hash metadata follows input_ids on
        # the accelerator. After to_empty(), token_id_map records that device.
        device = buffer_device if buffer_device is not None else self.token_id_map.device
        EngramTable._init_self_buffers(self, buffer_device=device)
        # The keepalive gradient arrives from the accelerator, so the anchor has
        # to live there too.
        self._grad_keepalive = torch.zeros((), device=device, requires_grad=True)

    @contextmanager
    def _without_pending_grad_buffer(self):
        # PyTorch enumerates buffer values before filtering out non-persistent entries.
        buffers = self._host_buffers()
        cached = buffers._raw_pop("_pending_sparse_grad")
        try:
            yield
        finally:
            buffers._raw_set("_pending_sparse_grad", cached)

    def _load_from_state_dict(self, *args, **kwargs):
        with self._without_pending_grad_buffer():
            super()._load_from_state_dict(*args, **kwargs)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        with self._without_pending_grad_buffer():
            super()._save_to_state_dict(destination, prefix, keep_vars)
        key = prefix + "weight"
        destination[key] = self._checkpoint_view(destination[key])

    @torch.no_grad()
    def _accumulate_cpu_rows(
        self,
        ids: torch.Tensor,
        values: torch.Tensor,
        *,
        owns_values: bool = True,
    ) -> None:
        """Merge owner-local CPU rows into mutually-disjoint sorted blocks without copying prior blocks."""
        if ids.numel() == 0:
            return
        u_ids, inverse = torch.unique(ids, sorted=True, return_inverse=True)
        if u_ids.numel() == ids.numel() and torch.equal(inverse, torch.arange(ids.numel(), dtype=torch.int64)):
            u_vals = values if owns_values else values.clone()
        else:
            u_vals = torch.zeros((u_ids.numel(), self.embedding_dim), dtype=torch.float32, device="cpu")
            u_vals.index_add_(0, inverse, values)
        del ids, values, inverse

        rem_ids = u_ids
        rem_idx: torch.Tensor | None = None
        for b_ids, b_vals in self._pending_grad_blocks:
            if rem_ids.numel() == 0:
                break
            pos = torch.searchsorted(b_ids, rem_ids)
            clamped = pos.clamp(max=b_ids.numel() - 1)
            hit = (pos < b_ids.numel()) & (b_ids[clamped] == rem_ids)
            if hit.any():
                hit_u_idx = torch.nonzero(hit, as_tuple=True)[0] if rem_idx is None else rem_idx[hit]
                b_vals.index_add_(0, pos[hit], u_vals.index_select(0, hit_u_idx))
                miss = ~hit
                rem_ids = rem_ids[miss]
                rem_idx = torch.nonzero(miss, as_tuple=True)[0] if rem_idx is None else rem_idx[miss]
        if rem_ids.numel() > 0:
            if rem_idx is None:
                self._pending_grad_blocks.append((u_ids, u_vals))
            else:
                self._pending_grad_blocks.append((rem_ids, u_vals.index_select(0, rem_idx)))

    def _set_pending_sparse_grad_buffer(self, value: torch.Tensor | None) -> None:
        if value is None:
            self._pending_grad_blocks.clear()
            self._has_pending_sparse_grad = False
            self._host_buffers()._raw_set("_pending_sparse_grad", None)
            return
        if not value.is_sparse or value.sparse_dim() != 1 or value.shape != self.weight.shape:
            raise ValueError(f"Expected a row-sparse COO gradient with shape {tuple(self.weight.shape)}.")
        coalesced = value.detach().to(device="cpu", dtype=torch.float32).coalesce()
        ids = coalesced.indices()[0]
        vals = coalesced.values()
        if ids.numel() > 0:
            self._pending_grad_blocks = [(ids.clone(), vals.clone())]
        else:
            self._pending_grad_blocks = []
        self._has_pending_sparse_grad = True
        self._host_buffers()._raw_set("_pending_sparse_grad", coalesced)

    def _materialize_pending_sparse_grad_buffer(self) -> torch.Tensor | None:
        if not self._has_pending_sparse_grad:
            return None
        cached = self._host_buffers()._raw_get("_pending_sparse_grad")
        if cached is not None:
            return cached
        blocks = self._pending_grad_blocks
        if not blocks:
            ids = torch.empty(0, dtype=torch.int64, device="cpu")
            vals = torch.empty((0, self.embedding_dim), dtype=torch.float32, device="cpu")
        elif len(blocks) == 1:
            block_ids, block_vals = blocks[0]
            ids, vals = block_ids.clone(), block_vals.clone()
        else:
            # Disjoint blocks give each row a unique destination in the sorted COO.
            # Only concatenate IDs: a second full values buffer can dominate Host memory during SDC replay.
            ids = torch.sort(torch.cat([block_ids for block_ids, _ in blocks])).values
            vals = blocks[0][1].new_empty((ids.numel(), self.embedding_dim))
            for block_ids, block_vals in blocks:
                vals.index_copy_(0, torch.searchsorted(ids, block_ids), block_vals)
        coo = torch.sparse_coo_tensor(
            ids.unsqueeze(0),
            vals,
            size=self.weight.shape,
            is_coalesced=True,
            check_invariants=True,
        )
        self._host_buffers()._raw_set("_pending_sparse_grad", coo)
        return coo

    def accumulate_sparse_gradient(
        self,
        local_row_ids: torch.Tensor,
        grad_rows: torch.Tensor,
    ) -> None:
        """Accumulate one microbatch's owner-local rows in FP32 on CPU."""
        local_row_ids = local_row_ids.reshape(-1)
        grad_rows = grad_rows.reshape(local_row_ids.numel(), self.embedding_dim)
        ids = local_row_ids.detach().to(device="cpu", dtype=torch.int64)
        values = grad_rows.detach().to(device="cpu", dtype=torch.float32)
        owns_values = values.data_ptr() != grad_rows.data_ptr()
        if ids.numel():
            min_id = int(ids.min())
            max_id = int(ids.max())
            if min_id < 0 or max_id >= self.weight.shape[0]:
                raise IndexError(
                    "Engram lookup returned local row outside "
                    f"[0, {self.weight.shape[0]}): got range [{min_id}, {max_id}] "
                    f"across {ids.numel()} sparse entries."
                )
        self._has_pending_sparse_grad = True
        self._host_buffers()._raw_set("_pending_sparse_grad", None)
        self._accumulate_cpu_rows(ids, values, owns_values=owns_values)

    def has_pending_sparse_grad(self) -> bool:
        """Whether any microbatch has accumulated gradients for this step."""
        return self._has_pending_sparse_grad

    def pending_sparse_grad_squared_norm(self, chunk_rows: int = 32768) -> torch.Tensor:
        """Chunked FP32 squared norm across disjoint blocks without full-gradient temporaries."""
        if chunk_rows <= 0:
            raise ValueError("chunk_rows must be positive.")
        total = torch.zeros((), dtype=torch.float32)
        for _, b_vals in self._pending_grad_blocks:
            n = b_vals.shape[0]
            for start in range(0, n, chunk_rows):
                end = min(start + chunk_rows, n)
                total = total + b_vals[start:end].detach().float().pow(2).sum()
        return total

    def consume_pending_grad_blocks(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Transfer ownership of accumulated disjoint gradient blocks to a chunked optimizer."""
        blocks = self._pending_grad_blocks
        self._pending_grad_blocks = []
        self._has_pending_sparse_grad = False
        self._host_buffers()._raw_set("_pending_sparse_grad", None)
        self.weight.grad = None
        return blocks

    def prepare_sparse_optimizer_step(self) -> None:
        pending = self.pending_sparse_grad()
        if pending is None:
            self.weight.grad = None
            return
        self.weight.grad = pending.to(dtype=self.weight.dtype)

    def clear_sparse_gradient(self) -> None:
        self._pending_grad_blocks.clear()
        self._has_pending_sparse_grad = False
        self._host_buffers()._raw_set("_pending_sparse_grad", None)
        self.weight.grad = None

    def mark_sparse_step_complete(self) -> None:
        self._pending_grad_blocks.clear()
        self._has_pending_sparse_grad = False
        self._host_buffers()._raw_set("_pending_sparse_grad", None)
        self.weight.grad = None

    def refresh_lookup_storage(self, row_ids: torch.Tensor) -> None:
        """Refresh derived lookup rows after an optimizer update, if any.

        FP32 lookup uses the master weight directly and needs no refresh.
        """

    def pending_sparse_grad(self) -> torch.Tensor | None:
        """The accumulated CPU sparse gradient as a coalesced COO tensor."""
        return self._materialize_pending_sparse_grad_buffer()

    @torch.no_grad()
    def scale_pending_sparse_grad(self, scale: float) -> None:
        """Apply the global gradient-clipping coefficient in place across blocks."""
        if not self._has_pending_sparse_grad:
            return
        self._host_buffers()._raw_set("_pending_sparse_grad", None)
        for _, b_vals in self._pending_grad_blocks:
            b_vals.mul_(scale)

    def validate_graph_training(self) -> None:
        if not _HAS_OPAQUE_OBJECT_API:
            raise RuntimeError("GraphTrainer Host Engram requires the torch opaque-object custom-op API.")

    def enable_graph_training(self) -> None:
        """Use an explicit gate anchor after the sparse optimizer owns the table.

        The CPU weight is updated by SparseAdam using pending sparse gradients;
        it must not be a dense gradient target of the joint graph.
        """
        if self.graph_training:
            return
        self.validate_graph_training()
        self.graph_training = self.weight.requires_grad
        self.weight.requires_grad_(False)

    @contextmanager
    def graph_trainer_calibration_context(self):
        """Discard candidate-run sparse gradients without altering training state."""
        saved_blocks = self._pending_grad_blocks
        saved_has_pending = self._has_pending_sparse_grad
        saved_cached = self._host_buffers()._raw_get("_pending_sparse_grad")
        self._pending_grad_blocks = []
        self._has_pending_sparse_grad = False
        self._host_buffers()._raw_set("_pending_sparse_grad", None)
        try:
            yield
        finally:
            self._pending_grad_blocks = saved_blocks
            self._has_pending_sparse_grad = saved_has_pending
            self._host_buffers()._raw_set("_pending_sparse_grad", saved_cached)

    def _resolve_lookup_anchor(self, gradient_anchor: torch.Tensor | None) -> torch.Tensor:
        if not self.graph_training:
            return self._grad_keepalive
        if gradient_anchor is None:
            raise ValueError("GraphTrainer Host Engram requires a differentiable gate anchor.")
        if torch.is_grad_enabled() and not gradient_anchor.requires_grad:
            raise ValueError("GraphTrainer Host Engram requires a trainable gate scale or hidden-state input.")
        return gradient_anchor

    def _distributed_lookup(
        self, row_ids: torch.Tensor, *, gradient_anchor: torch.Tensor | None = None
    ) -> torch.Tensor:
        anchor = self._resolve_lookup_anchor(gradient_anchor)
        if not _HAS_OPAQUE_OBJECT_API:
            # Torch builds without the opaque-object API keep the legacy
            # autograd lookup: eager training only.
            if torch.compiler.is_compiling():
                raise RuntimeError("Torch Host Engram lookup currently supports eager training only.")
            return HostEngramLookup.apply(self.weight, row_ids, self, anchor)
        # The host lookup runs behind a custom-op boundary so torch.compile
        # fullgraph treats it as an opaque node instead of tracing the
        # data-dependent all_to_all / CPU row access. The same op serves the
        # eager path, so numerics are identical in both modes.
        return _host_engram_lookup(
            self.weight,
            row_ids,
            anchor,
            self._ep_size > 1,
            self._host_lookup_handle,
        )[0]


class _OpCtx:
    """Adapter that lets the module-level lookup helpers save state on a
    plain namespace when they run inside the custom-op implementations."""

    def __init__(self) -> None:
        self.saved_tensors: tuple = ()
        self.send_splits: list | None = None
        self.recv_splits: list | None = None
        self.group = None

    def save_for_backward(self, *tensors) -> None:
        self.saved_tensors = tensors


# The opaque-handle custom-op machinery below is only definable on torch
# builds that expose torch._library.opaque_object's custom-class API;
# otherwise HostEngramTable falls back to the legacy eager lookup above.
if _HAS_OPAQUE_OBJECT_API:

    class HostEngramTableHandle(CustomClassBase):
        """Opaque reference to a ``HostEngramTable`` across custom-op boundaries."""

        def __init__(self, value: HostEngramTable):
            self.value: HostEngramTable = value

        def __eq__(self, other):
            return isinstance(other, HostEngramTableHandle) and self.value is other.value

        def __hash__(self):
            return id(self.value)

    register_opaque_type(HostEngramTableHandle, typ="reference")  # pyrefly: ignore [unbound-name]

    @torch.library.custom_op("torchtitan_npu::host_engram_lookup", mutates_args=())
    def _host_engram_lookup(
        weight: torch.Tensor,
        row_ids: torch.Tensor,
        keepalive: torch.Tensor,
        distributed: bool,
        table: HostEngramTableHandle,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Opaque host-table lookup so fullgraph torch.compile never traces the
        data-dependent all_to_all / CPU row access. Returns ``rows`` plus the
        tensors the backward op needs at runtime."""
        if distributed:
            ctx = _OpCtx()
            group = table.value.lookup_mesh.get_group()  # pyrefly: ignore [missing-attribute]
            rows = _lookup_rows(ctx, weight, row_ids, group)
            inverse, received_ids = ctx.saved_tensors
            return (
                rows,
                inverse,
                received_ids,
                torch.tensor(ctx.send_splits, dtype=torch.int64),
                torch.tensor(ctx.recv_splits, dtype=torch.int64),
            )
        local_ids = row_ids.reshape(-1).to(device="cpu", copy=True)
        rows = weight.index_select(0, local_ids).to(device=row_ids.device).view(*row_ids.shape, weight.shape[1])
        # Custom-op outputs may not alias each other, so hand out distinct
        # placeholder tensors for the unused backward slots.
        e1 = row_ids.new_empty((0,), dtype=torch.int64)
        e2 = row_ids.new_empty((0,), dtype=torch.int64)
        e3 = row_ids.new_empty((0,), dtype=torch.int64)
        return rows, e1, local_ids, e2, e3

    @_host_engram_lookup.register_fake
    def _host_engram_lookup_fake(weight, row_ids, keepalive, distributed, table):
        # The auxiliary outputs are consumed only by the equally opaque backward
        # op, so placeholder shapes suffice; ``rows`` mirrors the real lookup.
        e1 = row_ids.new_empty((0,), dtype=torch.int64)
        e2 = row_ids.new_empty((0,), dtype=torch.int64)
        e3 = row_ids.new_empty((0,), dtype=torch.int64)
        e4 = row_ids.new_empty((0,), dtype=torch.int64)
        rows = row_ids.new_empty((*row_ids.shape, weight.shape[1]), dtype=weight.dtype)
        return rows, e1, e2, e3, e4

    def _engram_lookup_setup_context(ctx, inputs, output) -> None:
        _weight, row_ids, _keepalive, distributed, table = inputs
        _rows, inverse, received_ids, send_counts, recv_counts = output
        ctx.table = table
        ctx.distributed = distributed
        ctx.anchor_device = inputs[2].device
        ctx.anchor_dtype = inputs[2].dtype
        if distributed:
            ctx.save_for_backward(inverse, received_ids, send_counts, recv_counts)
        else:
            ctx.save_for_backward(row_ids)

    def _engram_lookup_backward(ctx, grad_rows, _g_inverse, _g_received, _g_send, _g_recv):
        if ctx.distributed:
            inverse, received_ids, send_counts, recv_counts = ctx.saved_tensors
            g_keepalive = _host_engram_lookup_backward(
                grad_rows, inverse, received_ids, send_counts, recv_counts, grad_rows, True, ctx.table
            )
        else:
            (row_ids,) = ctx.saved_tensors
            g_keepalive = _host_engram_lookup_backward(
                grad_rows, grad_rows, grad_rows, grad_rows, grad_rows, row_ids, False, ctx.table
            )
        # Sparse grads reach the host table via ``accumulate_sparse_gradient``
        # inside the backward op. The op's scalar output becomes the keepalive
        # gradient, which forces the compiled backward graph to keep (and run)
        # the op; a constant zeros grad would let it be DCEd away.
        return None, None, g_keepalive, None, None

    torch.library.register_autograd(
        "torchtitan_npu::host_engram_lookup",
        _engram_lookup_backward,
        setup_context=_engram_lookup_setup_context,
    )

    @torch.library.custom_op("torchtitan_npu::host_engram_lookup_backward", mutates_args=())
    def _host_engram_lookup_backward(
        grad_rows: torch.Tensor,
        inverse: torch.Tensor,
        received_ids: torch.Tensor,
        send_counts: torch.Tensor,
        recv_counts: torch.Tensor,
        row_ids: torch.Tensor,
        distributed: bool,
        table: HostEngramTableHandle,
    ) -> torch.Tensor:
        """Runtime side effect: reduce grad rows and accumulate host sparse grads."""
        if distributed:
            ctx = _OpCtx()
            ctx.saved_tensors = (inverse, received_ids)
            ctx.send_splits = send_counts.tolist()
            ctx.recv_splits = recv_counts.tolist()
            ctx.group = table.value.lookup_mesh.get_group()  # pyrefly: ignore [missing-attribute]
            grad_local_rows, local_ids = _lookup_grad_rows(ctx, grad_rows)
        else:
            local_ids = row_ids.reshape(-1).to(device="cpu", copy=True)
            grad_local_rows = grad_rows.reshape(-1, grad_rows.shape[-1])
        table.value.accumulate_sparse_gradient(local_ids, grad_local_rows)
        # Returned as the keepalive gradient so the compiled backward graph
        # must execute this op (and its accumulate side effect) instead of DCEing
        # it as an unused node.
        return grad_rows.new_zeros((), dtype=torch.float32)

    @_host_engram_lookup_backward.register_fake
    def _host_engram_lookup_backward_fake(
        grad_rows, inverse, received_ids, send_counts, recv_counts, row_ids, distributed, table
    ):
        # Returned as the keepalive gradient so the compiled backward graph
        # must execute this op (and its accumulate side effect) instead of DCEing
        # it as an unused node.
        return grad_rows.new_zeros((), dtype=torch.float32)


__all__ = ["HostEngramTable"]
