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


def _meta_sparse_adam_step(self, closure=None):
    """Meta twin of the native SparseAdam step (PR #19 review).

    Mirrors the native parameter selection, dense-gradient rejection and
    lazy state materialization exactly; the per-table update runs through
    the declared virtual boundary because the native functional needs
    SparseMeta kernels that do not exist.
    """
    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()
    with torch.no_grad():
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                grad = parameter.grad
                if not grad.is_sparse:
                    raise RuntimeError("SparseAdam does not support dense gradients, please consider Adam instead")
                with host_only_work():
                    # State materialization and the sparse row extraction are
                    # CPU work in production; only the declared update boundary
                    # below belongs to the captured graph.
                    state = self.state[parameter]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(parameter, memory_format=torch.preserve_format)
                    state["step"] += 1
                    grad_indices = grad._indices()
                    grad_values = grad._values()
                # The extracted rows carry the backward gradient and the
                # applied clip coefficient across the host boundary; record
                # both so the update node stays connected to the graph.
                sources = list(getattr(parameter, "_pending_grad_sources", ()) or ())
                applied_scale = getattr(parameter, "_last_sparse_scale", None)
                if applied_scale is not None:
                    sources.append(applied_scale)
                record_host_boundary(sources, grad_indices)
                record_host_boundary(sources, grad_values)
                parameter._pending_grad_sources = []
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
    return loss


def _meta_accumulate_sparse_gradient(self, local_row_ids: torch.Tensor, grad_rows: torch.Tensor) -> None:
    """Meta twin of the CPU accumulation: no device moves, no value reads.

    Production moves rows to CPU, range-checks ids by value and coalesces the
    sparse gradient; SparseMeta has no coalesce kernel and meta has no data
    to move, read or deduplicate, so this twin keeps the FP32 sparse
    accumulation as index/value concatenation and marks the result coalesced
    by declaration -- every downstream sparse consumer (the clipping rescale,
    ``prepare_sparse_optimizer_step`` and the SparseAdam update) requires the
    coalesced flag, and on meta the entries carry shapes only. The coalesce
    itself is host-only work in production and stays outside the device graph.
    """
    with host_only_work():
        local_row_ids = local_row_ids.reshape(-1).to(dtype=torch.int64)
        grad_rows = grad_rows.reshape(local_row_ids.numel(), self.embedding_dim).to(dtype=torch.float32)
        if self._pending_sparse_grad is None:
            self._pending_sparse_grad = torch.sparse_coo_tensor(
                local_row_ids.unsqueeze(0),
                grad_rows,
                size=self.weight.shape,
                dtype=torch.float32,
                check_invariants=False,
            )
        else:
            pending = self._pending_sparse_grad
            self._pending_sparse_grad = torch.sparse_coo_tensor(
                torch.cat((pending.indices(), local_row_ids.unsqueeze(0)), dim=1),
                torch.cat((pending.values(), grad_rows), dim=0),
                size=self.weight.shape,
                dtype=torch.float32,
                check_invariants=False,
            )
        self._pending_sparse_grad._coalesced_(True)
    # Remember the device-side gradient rows this pending gradient was
    # accumulated from (stashed on the weight, which is the identity the
    # SparseAdam step sees); the sparse update and the clip squares register
    # their cross-boundary dependency on them (see record_host_boundary).
    sources = getattr(self.weight, "_pending_grad_sources", None)
    if sources is None:
        sources = []
        self.weight._pending_grad_sources = sources
    sources.append(grad_rows)


def _meta_scale_pending_sparse_grad(self, scale) -> None:
    """Meta twin of the clipping rescale, keeping the coalesced declaration."""
    if self._pending_sparse_grad is None:
        return
    # The scale tensor feeds the cross-boundary dependency of the sparse
    # update (the extracted rows carry the applied coefficient).
    self.weight._last_sparse_scale = scale
    with host_only_work():
        self._pending_sparse_grad = torch.sparse_coo_tensor(
            self._pending_sparse_grad.indices(),
            self._pending_sparse_grad.values() * scale,
            self._pending_sparse_grad.shape,
            check_invariants=False,
        )
        self._pending_sparse_grad._coalesced_(True)


def _meta_prepare_sparse_optimizer_step(self) -> None:
    """Meta twin of the pending-to-weight.grad attach.

    Production converts the pending gradient to the weight dtype; on meta
    the conversion is FP32 identity but dispatches ``_to_copy`` with a
    sparse operand, which is host work and must not enter the graph.
    """
    if self._pending_sparse_grad is None:
        self.weight.grad = None
        return
    with host_only_work():
        self.weight.grad = self._pending_sparse_grad.to(dtype=self.weight.dtype)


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
    pending_tables = [table for table in registered_tables if table.pending_sparse_grad() is not None]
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
        pending = table.pending_sparse_grad()
        assert pending is not None
        # The sparse square is host-computed in production; only its scalar
        # joins the device coefficient math below. The boundary dependency
        # keeps it connected to the backward gradient it was derived from.
        with host_only_work():
            squares = pending.values().detach().float().pow(2).sum()
        record_host_boundary(getattr(table.weight, "_pending_grad_sources", ()), squares)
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
        table.scale_pending_sparse_grad(total_coef)
    return total_norm.to(dense_norm.dtype)


def _meta_host_sparse_container_step(self, closure=None):
    """Meta twin of ``HostSparseOptimizersContainer.step`` (PR #19 review).

    The native SparseAdam functional needs SparseMeta kernels that do not
    exist; the container twin keeps the production body -- prepare,
    per-optimizer steps, refresh, mark -- and routes the sparse table
    optimizers through the meta step, which records the per-table update
    through the declared virtual boundary.

    TorchTitan's ``OptimizersContainer._post_init`` runs
    ``Optimizer.__init__`` on the container instance, whose
    ``_patch_step_function`` rebinds the class ``step`` with
    ``profile_hook_step`` (its own escape hatch is the ``hooked`` marker on
    an already-wrapped step). The marker below keeps this binding intact
    through the first container construction; the profile wrapper only adds
    a ``record_function`` envelope that the twin already carries, and the
    step-boundary tracker still saves and restores the twin exactly.
    """
    assert closure is None, "OptimizersContainer does not support closures"
    with record_function("engram::sparse_grad_attach"):
        for table in self._iter_host_tables():
            table.prepare_sparse_optimizer_step()
    for optimizer in self.optimizers:
        if isinstance(optimizer, torch.optim.SparseAdam):
            _meta_sparse_adam_step(optimizer)
        else:
            optimizer.step()
    for table in self._iter_host_tables():
        pending = table.pending_sparse_grad()
        if pending is not None:
            with record_function("engram::refresh_lookup_storage"):
                with host_only_work():
                    refresh_row_ids = pending.indices()[0]
                table.refresh_lookup_storage(refresh_row_ids)
        table.mark_sparse_step_complete()
    return None


# Torch's Optimizer._patch_step_function skips its profile wrapper for steps
# already carrying the 'hooked' marker; without it the first container build
# would wrap this binding over and the patch ownership check would fire.
_meta_host_sparse_container_step.hooked = True  # pyrefly: ignore [missing-attribute]


def install_deepseek_v4_1_meta_support(scope):
    """Allow the host-offload Engram table to initialize and train on meta."""
    from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import (
        HostSparseOptimizersContainer,
    )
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
    # The production accumulator moves rows to CPU and reads ids by value,
    # neither of which exists on meta; the meta twin keeps the FP32 sparse
    # accumulation structure (PR #19 review).
    scope.replace(HostEngramTable, "accumulate_sparse_gradient", _meta_accumulate_sparse_gradient)
    # The production clipping rescale coalesces; SparseMeta cannot.
    scope.replace(HostEngramTable, "scale_pending_sparse_grad", _meta_scale_pending_sparse_grad)
    # The production attach converts the pending gradient to the weight
    # dtype, which dispatches a sparse _to_copy; the meta twin keeps it as
    # host-only work (FP32 identity on the capture path).
    scope.replace(HostEngramTable, "prepare_sparse_optimizer_step", _meta_prepare_sparse_optimizer_step)
    # The native SparseAdam functional needs SparseMeta kernels that do not
    # exist; the container twin routes the sparse table optimizers through
    # the meta step, which records the per-table update through the declared
    # virtual boundary (see _meta_host_sparse_container_step).
    scope.replace(HostSparseOptimizersContainer, "step", _meta_host_sparse_container_step)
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
        ctx.table.accumulate_sparse_gradient(local_ids, grad_rows)
        return None, None, None, None

    scope.replace(HostEngramTable, "_distributed_lookup", _meta_distributed_lookup)
    scope.replace(HostEngramLookup, "forward", _meta_lookup_forward)
    scope.replace(HostEngramLookup, "backward", _meta_lookup_backward)
    # The production wrapper reads norms by value; the meta twin keeps the
    # op structure with symbolic scalars instead.
    scope.replace(HostSparseOptimizersContainer, "clip_grad_norm", _meta_container_clip_grad_norm)


def _build_attention_masks(self, tokens, labels, extra_inputs, *, cp_mesh=None, load_balancer_type=None):
    """The runner's transitional seam for the V4.1 attention-metadata map.

    V4.1 has no model-level ``build_attention_masks``; the pinned decoder
    patch constructs the ``AttentionMetadataMap`` itself through
    ``_get_attention_metadata``. The adapter reuses exactly that builder so
    the capture path matches the production prepare-input branch, and keeps
    CP out of scope as for the other families.
    """
    if cp_mesh is not None:
        if load_balancer_type is not None:
            raise NotImplementedError("DeepSeek-V4.1 simulator capture does not use a CP load balancer")
        raise NotImplementedError("DeepSeek-V4.1 simulator capture does not support context parallel")
    from torchtitan_npu.patches.torchtitan.models.common.decoder import _get_attention_metadata

    metadata = _get_attention_metadata(self, extra_inputs.get("positions"))
    extra = dict(extra_inputs)
    if metadata:
        extra["attention_metadata"] = metadata
    return tokens, labels, extra


def install_deepseek_v4_1_input_adapter(scope):
    """Bind the runner's transitional input contract to the metadata map."""
    from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model

    scope.replace(DeepSeekV41Model, "build_attention_masks", _build_attention_masks)


def configure_deepseek_v4_1_indexer_denominator(model) -> tuple[int, torch.Tensor | None]:
    """Attach the step query denominator required by fused V4.1 selectors.

    Production ``DeepSeekV41Trainer.forward_backward_step`` sets
    ``selector.num_global_queries`` to a float32 device scalar equal to the
    global step query count before running forward/backward. Meta capture
    computes no values, so attaching one shared float32 Meta scalar per fused
    ``Selector`` subclass mirrors that contract without introducing a host
    reduction. Returns ``(selector_count, denominator)`` so the caller can
    register the pre-step scalar with the capture's initial memory inputs.
    """
    from torchtitan_npu.models.deepseek_v4_1.indexer import Selector

    selectors = [module for module in model.modules() if isinstance(module, Selector) and type(module) is not Selector]
    if not selectors:
        return 0, None
    denominator = torch.empty((), device="meta", dtype=torch.float32)
    for selector in selectors:
        selector.num_global_queries = denominator
    return len(selectors), denominator


__all__ = [
    "configure_deepseek_v4_1_indexer_denominator",
    "install_deepseek_v4_1_input_adapter",
    "install_deepseek_v4_1_meta_support",
]
