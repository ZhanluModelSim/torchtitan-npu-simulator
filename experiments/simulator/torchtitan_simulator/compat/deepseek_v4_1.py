# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Meta-capture support for DeepSeek-V4.1's host-offload Engram table.

The production Engram table is CPU-resident (``uses_host_offload``) and its
initialization asserts a CPU weight while loading tokenizer compression maps
from disk into non-persistent metadata buffers. Meta capture builds the model
on the meta device, where the CPU assertion does not apply and moving NumPy
buffers to meta discards their values anyway: initialization performs no
allocation, materializes the five metadata buffers directly on meta without
external tokenizer assets, and keeps the table's real-device residency as CPU
(a memory-budget fact rather than a graph fact).

The host sparse-gradient side effects are bridged explicitly for Meta (PR #19
review): the pending sparse gradient accumulates on meta tensors instead of
being dropped by the fake backward, and the host sparse gradient clipping keeps
its op structure without the value-dependent host scalars, so the captured
F/B/O includes the sparse work the dense gradient contract exempts.
"""

import torch
from torch.distributed._functional_collectives import all_reduce
from torch.profiler import record_function

from torchtitan_simulator.capture.dispatch_capture import (
    annotate_active_capture_events,
    host_only_work,
    record_host_boundary,
)
from torchtitan_simulator.compat.system3_engram import (
    _balanced_ep_lookup_grad_rows,
    _balanced_ep_lookup_rows,
)
from torchtitan_simulator.compat.virt_engram_transfer import engram_h2d
from torchtitan_simulator.compat.virt_sparse_adam import sparse_adam_update


@torch.no_grad()
def _meta_sparse_adam_step(optimizer, closure=None):
    """Record each native Host Engram row chunk through the sparse update boundary."""
    from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import _SPARSE_ADAM_CHUNK_ROWS

    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()
    chunk_rows = getattr(optimizer, "_chunk_rows", _SPARSE_ADAM_CHUNK_ROWS)
    for group in optimizer.param_groups:
        beta1, beta2 = group["betas"]
        for parameter in group["params"]:
            table = optimizer._bound_host_tables[parameter]
            if not table.has_pending_sparse_grad():
                continue
            blocks = table.consume_pending_grad_blocks()
            sources = table._simulator_grad_sources
            applied_scale = table._simulator_clip_scale
            table._simulator_grad_sources = []
            table._simulator_clip_scale = None
            with host_only_work():
                state = optimizer.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
                state["step"] += 1
            for (row_ids, rows), (ids_source, grad_source) in zip(blocks, sources, strict=True):
                for start in range(0, row_ids.numel(), chunk_rows):
                    end = start + chunk_rows
                    with host_only_work():
                        grad_indices = row_ids[start:end].unsqueeze(0)
                        grad_values = rows[start:end].to(parameter.dtype)
                    record_host_boundary((ids_source,), grad_indices)
                    record_host_boundary((grad_source, applied_scale), grad_values)
                    sparse_adam_update(
                        parameter,
                        grad_indices,
                        grad_values,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        state["step"],
                        group["lr"],
                        beta1,
                        beta2,
                        group["eps"],
                    )
                    with record_function("engram::refresh_lookup_storage"), host_only_work():
                        table.refresh_lookup_storage(grad_indices[0])
    return loss


def _meta_accumulate_sparse_gradient(self, local_row_ids: torch.Tensor, grad_rows: torch.Tensor) -> None:
    """Retain owner-local gradient blocks with the capture's request-count approximation."""
    if not self.has_pending_sparse_grad():
        self._simulator_grad_sources = []
        self._simulator_clip_scale = None
    self._has_pending_sparse_grad = True
    if local_row_ids.numel():
        # Actual duplicates are unknowable on Meta. Use one independent host
        # block per microbatch and leave its incoming device gradient untouched.
        with host_only_work():
            ids = local_row_ids.detach().reshape(-1).to(dtype=torch.int64)
            values = grad_rows.detach().reshape(ids.numel(), self.embedding_dim).to(dtype=torch.float32, copy=True)
        self._pending_grad_blocks.append((ids, values))
        self._simulator_grad_sources.append((local_row_ids, grad_rows))


def _meta_reduce_sparse_gradient_across_replicas(self) -> None:
    """Meta twin of the replica reduction (single-process capture view).

    Production pads the owner-local rows to the group maximum and
    all-gathers them across the dp replicas of this shard; meta cannot read
    row counts by value, and the single-process capture carries one logical
    rank, so the peer replicas' rows do not exist in-process and the
    reduction collapses to the local pending gradient. The missing host
    collective is a documented single-process gap, not a claim that
    production skips it.
    """
    group = self._replica_group
    if group is None:
        return


def _meta_clip_grad_norm_with_host_sparse_tables(
    parameters,
    max_norm,
    norm_type=2.0,
    *args,
    tables,
    clipper,
    scale_dense_gradients=None,
    **kwargs,
):
    """Meta twin of ``clip_grad_norm_with_host_sparse_tables``.

    The production wrapper reads the norms by value (``float``/``isfinite``
    guards) to decide whether to rescale; on meta the norms are symbolic, so
    this twin keeps the exact op structure and applies the clamped coefficients
    unconditionally -- the same convention the native dense clipper already
    follows on meta (``_foreach_mul_`` with a clamped coefficient tensor).
    """
    parameters = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    dense_norm = clipper(parameters, max_norm, norm_type, *args, **kwargs)
    # WeakSet order depends on local object addresses. Replica collectives
    # must visit the same layer on every rank, and norm summation must be stable.
    registered_tables = sorted(tables, key=lambda table: table.layer_id)
    for table in registered_tables:
        table.reduce_sparse_gradient_across_replicas()
    pending_tables = [table for table in registered_tables if table.has_pending_sparse_grad()]
    if not pending_tables:
        return dense_norm
    if norm_type != 2.0:
        raise NotImplementedError(f"Host Engram gradient clipping supports the 2-norm only, got norm_type={norm_type}.")
    group_squares: dict = {}
    for table in pending_tables:
        lookup_mesh = table.lookup_mesh
        # Rows are owner-local at EP degree 1: the production all_reduce over
        # the trivial row-ownership group is the identity. At EP degree > 1
        # the mesh-based functional collective models the production group
        # reduction shape-visibly (single-process capture owns one logical
        # rank; the swap is declared, not executed) -- the same convention the
        # system3 host-Engram capture face uses.
        group = lookup_mesh.get_group() if lookup_mesh is not None else None
        if group not in group_squares:
            group_squares[group] = torch.zeros((), dtype=torch.float32, device=dense_norm.device)
        with host_only_work(), torch.device(table.weight.device):
            squares = table.pending_sparse_grad_squared_norm()
        record_host_boundary((grads for _, grads in table._simulator_grad_sources), squares)
        group_squares[group] = group_squares[group] + squares
    sparse_sq = torch.zeros((), dtype=torch.float32, device=dense_norm.device)
    for group, local_sq in group_squares.items():
        # Production all-reduces the row squares over the row-ownership group
        # and then moves the host scalar next to the dense norm. The capture
        # face models the group reduction with the same mesh-based functional
        # collective the routed path uses, and the trivial group skips it.
        if group is not None and local_sq.device.type == "meta":
            local_sq = all_reduce(local_sq, "sum", group=group)
        sparse_sq = sparse_sq + local_sq.to(dense_norm.device)
    dense_norm_f32 = dense_norm.detach().float()
    total_norm = torch.sqrt(dense_norm_f32.pow(2) + sparse_sq)
    dense_coef = torch.clamp(max_norm / (dense_norm_f32 + 1e-6), max=1.0)
    total_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    correction = total_coef / dense_coef
    # Production reads the correction scalar and rescales only when it is
    # not 1.0; meta cannot read values, so the rescale records
    # unconditionally under a distinct scope, keeping the dense gradients
    # at the combined coefficient like production's taken branch.
    with annotate_active_capture_events("gradient_clip_sparse_correction"):
        if scale_dense_gradients is not None:
            scale_dense_gradients(parameters, correction)
        else:
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.mul_(correction)
    for table in pending_tables:
        table._simulator_clip_scale = total_coef
        with host_only_work():
            table.scale_pending_sparse_grad(total_coef)
    return total_norm.to(dense_norm.dtype)


def install_deepseek_v4_1_meta_support(scope):
    """Allow the host-offload Engram table to initialize and train on meta."""
    from torchtitan_npu.extensions.torchtitan.components.optimizer import optimizer as optimizer_module
    from torchtitan_npu.models.deepseek_v4_1.engram.core import EngramTable
    from torchtitan_npu.models.deepseek_v4_1.engram.host import HostEngramTable
    from torchtitan_npu.models.deepseek_v4_1.engram.lookup import HostEngramLookup

    def _meta_init_self_parameters(self):
        # Mirror the production seed derivation exactly; only the device
        # assertion is relaxed for meta, where init allocates nothing.
        if self.weight.device.type not in {"cpu", "meta"}:
            raise RuntimeError(f"Host-offload Engram weight must initialize on CPU or meta, got {self.weight.device}.")
        shard_rank = self._table_mesh.get_local_rank() if self._table_mesh is not None else self._ep_rank
        seed = (torch.initial_seed() + 1000003 * self.layer_id + 9176 * shard_rank) % (2**63 - 1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self._init_param("weight", self.weight)

    _production_init_self_buffers = EngramTable._init_self_buffers

    def _meta_init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        device = buffer_device if buffer_device is not None else self.weight.device
        resolved_device = torch.device(device)
        if resolved_device.type != "meta":
            return _production_init_self_buffers(self, buffer_device=buffer_device)
        if self.vocab_size <= 0:
            raise ValueError("Engram token compression map is empty.")
        expected = self.expected_compressed_vocab_size
        if expected is not None and expected <= 0:
            raise ValueError(f"Engram expected compressed_vocab_size must be positive, got {expected}.")
        # Meta buffers carry shape and dtype only: production's
        # ``torch.from_numpy(...).to(device="meta")`` discards every concrete
        # value after reading the tokenizer/map file from disk. Materialize the
        # five non-persistent metadata buffers directly on meta so graph
        # structure, sharding, and memory accounting stay identical without
        # requiring external tokenizer or .npy assets.
        self.token_id_map = torch.empty((self.vocab_size,), dtype=torch.int64, device=resolved_device)
        self.head_vocab_sizes = torch.empty((len(self._head_vocab_sizes),), dtype=torch.int64, device=resolved_device)
        self.offsets = torch.empty((len(self._head_vocab_sizes),), dtype=torch.int64, device=resolved_device)
        self.hash_multipliers = torch.empty((max(self.ngram_orders),), dtype=torch.int64, device=resolved_device)
        self.compressed_pad_id = torch.empty((), dtype=torch.int64, device=resolved_device)

    def _meta_container_clip_grad_norm(self, parameters, max_norm, **kwargs):
        from torchtitan.distributed.utils import clip_grad_norm_

        return _meta_clip_grad_norm_with_host_sparse_tables(
            parameters,
            max_norm,
            tables=list(self._iter_host_tables()),
            clipper=clip_grad_norm_,
            scale_dense_gradients=self._scale_dense_gradients,
            **kwargs,
        )

    scope.replace(HostEngramTable, "_init_self_parameters", _meta_init_self_parameters)
    scope.replace(EngramTable, "_init_self_buffers", _meta_init_self_buffers)
    # Keep the native container step and its auxiliary-loss and MoE hooks.
    scope.replace(optimizer_module, "_chunked_sparse_adam_step", _meta_sparse_adam_step)
    # The production replica reduction pads and all-gathers on CPU with
    # value-read row counts; SparseMeta cannot run it and the single-process
    # capture has no peer rows to gather (see the twin docstring).
    scope.replace(
        HostEngramTable, "reduce_sparse_gradient_across_replicas", _meta_reduce_sparse_gradient_across_replicas
    )
    # Production wraps HostEngramLookup behind an opaque custom op for
    # torch.compile fullgraph; on Meta its fake kernel hides both the H2D row
    # transfer and the EP>1 all-to-all exchanges. Route Meta lookups through
    # the formal HostEngramLookup autograd boundary instead so EP=1 exposes
    # the host-scratch H2D copy, EP>1 exposes the 3 forward + 1 backward
    # balanced functional all-to-alls with full collective_facts, and backward
    # accumulates owner-local sparse gradients in warmup and capture alike.
    _production_lookup = HostEngramTable._distributed_lookup
    _production_lookup_forward = HostEngramLookup.forward
    _production_lookup_backward = HostEngramLookup.backward

    def _meta_distributed_lookup(self, row_ids_N: torch.Tensor) -> torch.Tensor:
        if row_ids_N.device.type != "meta":
            return _production_lookup(self, row_ids_N)
        return HostEngramLookup.apply(self.weight, row_ids_N, self, self._grad_keepalive)

    def _meta_lookup_forward(ctx, weight, row_ids, table, keepalive):
        if row_ids.device.type != "meta":
            return _production_lookup_forward(ctx, weight, row_ids, table, keepalive)
        ctx.table = table
        ctx.meta_lookup = True
        mesh = table.lookup_mesh
        ctx.distributed = mesh is not None and mesh.size() > 1
        if ctx.distributed:
            return _balanced_ep_lookup_rows(ctx, weight, row_ids, mesh, layer=f"layers.{table.layer_id}")
        row_dim = weight.shape[1]
        rows_host = torch.empty((row_ids.numel(), row_dim), dtype=weight.dtype, device="cpu")
        rows = engram_h2d(rows_host, str(row_ids.device), layer=f"layers.{table.layer_id}").view(
            *row_ids.shape, row_dim
        )
        ctx.save_for_backward(row_ids)
        return rows

    def _meta_lookup_backward(ctx, grad_output):
        if not getattr(ctx, "meta_lookup", False):
            return _production_lookup_backward(ctx, grad_output)
        if ctx.distributed:
            grad_rows, local_ids = _balanced_ep_lookup_grad_rows(ctx, grad_output)
        else:
            (row_ids,) = ctx.saved_tensors
            local_ids = row_ids.reshape(-1)
            grad_rows = grad_output.reshape(-1, grad_output.shape[-1])
        _meta_accumulate_sparse_gradient(ctx.table, local_ids, grad_rows)
        return None, None, None, None

    scope.replace(HostEngramTable, "_distributed_lookup", _meta_distributed_lookup)
    scope.replace(HostEngramLookup, "forward", _meta_lookup_forward)
    scope.replace(HostEngramLookup, "backward", _meta_lookup_backward)
    # The production wrapper reads norms by value; the meta twin keeps the
    # op structure with symbolic scalars instead.
    scope.replace(optimizer_module.HostSparseOptimizersContainer, "clip_grad_norm", _meta_container_clip_grad_norm)


__all__ = ["install_deepseek_v4_1_meta_support"]
