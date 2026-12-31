# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Host sparse-gradient support for the native mixed-optimizer container."""

from __future__ import annotations

__all__ = ["HostSparseOptim", "HostSparseOptimizersContainer", "clip_grad_norm_with_host_sparse_tables"]

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, overload

import torch
import torch.distributed as dist
from torch.profiler import record_function
from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.components.optim import Optim
from torchtitan.components.optim.optimizer import BaseOptimizer, OptimizersContainer
from torchtitan.distributed import utils as dist_utils

from torchtitan_npu.config import OptimConfig, OptimizerConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


_MAX_CHUNK_ROWS = 32768
# Five FP32 row buffers (two moments, two deltas and the parameter rows).
# Budget these temporaries separately from incoming gradients and allocator overhead.
_SPARSE_ADAM_TEMP_BYTES = 160 * 1024 * 1024


def _sparse_adam_chunk_rows(param: torch.Tensor) -> int:
    row_bytes = param.shape[1] * max(param.element_size(), 4)
    return max(1, min(_MAX_CHUNK_ROWS, _SPARSE_ADAM_TEMP_BYTES // (5 * row_bytes)))


def _table_has_pending_grad(table: Any) -> bool:
    has_pending = getattr(table, "has_pending_sparse_grad", None)
    if has_pending is not None:
        return bool(has_pending())
    return table.pending_sparse_grad() is not None


def _sparse_grad_squared_norm(table: Any) -> torch.Tensor:
    """Owner-local sum of squares of one table's pending sparse gradient.

    Rows are partitioned across the EP group, so summing this over that group
    counts every table row exactly once. The caller only passes tables that
    have a pending gradient.
    """
    chunked_norm = getattr(table, "pending_sparse_grad_squared_norm", None)
    if chunked_norm is not None:
        return chunked_norm()
    pending = table.pending_sparse_grad()
    assert pending is not None
    values = pending.values().detach()
    total = torch.zeros((), dtype=torch.float32)
    for start in range(0, values.shape[0], _MAX_CHUNK_ROWS):
        end = min(start + _MAX_CHUNK_ROWS, values.shape[0])
        total = total + values[start:end].float().pow(2).sum()
    return total


def _update_sparse_adam_row_chunk(
    param: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    c_ids: torch.Tensor,
    c_grad: torch.Tensor,
    *,
    beta1: float,
    beta2: float,
    eps: float,
    step_size: float,
    maximize: bool,
) -> None:
    if c_ids.numel() == 0:
        return
    if c_grad.dtype != param.dtype:
        c_grad = c_grad.to(dtype=param.dtype)
    if maximize:
        c_grad = -c_grad

    old_m = exp_avg.index_select(0, c_ids)
    m_delta = c_grad.sub(old_m).mul_(1.0 - beta1)
    new_m = old_m.add_(m_delta)
    exp_avg.index_copy_(0, c_ids, new_m)

    old_v = exp_avg_sq.index_select(0, c_ids)
    v_delta = c_grad.pow(2).sub_(old_v).mul_(1.0 - beta2)
    new_v = old_v.add_(v_delta)
    exp_avg_sq.index_copy_(0, c_ids, new_v)

    denom = new_v.sqrt_().add_(eps)
    delta = new_m.div_(denom).mul_(-step_size)
    p_rows = param.index_select(0, c_ids).add_(delta)
    param.index_copy_(0, c_ids, p_rows)


def _init_sparse_adam_state(state: dict[str, Any], param: torch.Tensor) -> None:
    state["step"] = 0
    state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
    state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)


def _update_host_table(param: torch.Tensor, table: Any, state: dict[str, Any], group: dict[str, Any]) -> None:
    """Consume each disjoint row once, advancing the optimizer clock once per table."""
    chunk_rows = _sparse_adam_chunk_rows(param)
    if not state:
        _init_sparse_adam_state(state, param)
    state["step"] += 1
    step = int(state["step"])
    beta1, beta2 = group["betas"]
    step_size = float(group["lr"]) * math.sqrt(1.0 - beta2**step) / (1.0 - beta1**step)
    blocks = table.consume_pending_grad_blocks()
    blocks.reverse()
    while blocks:
        ids, values = blocks.pop()
        for start in range(0, ids.numel(), chunk_rows):
            rows = slice(start, start + chunk_rows)
            _update_sparse_adam_row_chunk(
                param,
                state["exp_avg"],
                state["exp_avg_sq"],
                ids[rows],
                values[rows],
                beta1=beta1,
                beta2=beta2,
                eps=float(group["eps"]),
                step_size=step_size,
                maximize=group.get("maximize", False),
            )
            with record_function("engram::refresh_lookup_storage"):
                table.refresh_lookup_storage(ids[rows])
        # No slice view survives the call to hold the previous block's storage.
        del ids, values


@torch.no_grad()
def clip_grad_norm_with_host_sparse_tables(
    parameters, max_norm, norm_type=2.0, *args, tables, clipper, scale_dense_gradients=None, **kwargs
):
    """Clip dense and Host Engram sparse gradients against one global norm.

    TorchTitan's clipper only sees parameters whose ``.grad`` is set, and the
    Host Engram table deliberately keeps its gradient out of autograd until the
    optimizer step. Without this wrapper the sparse gradient is neither counted
    in the norm nor scaled by it.

    The upstream clipper both computes the dense norm and rescales the dense
    gradients, so this runs it first and then corrects: the dense gradients get
    the ratio between the true coefficient and the dense-only one, and the
    sparse gradients get the true coefficient.
    """
    # The upstream clipper consumes its argument, so a generator would be empty
    # by the time the correction below iterates it and the dense gradients would
    # silently keep the dense-only coefficient.
    parameters = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    dense_norm = clipper(parameters, max_norm, norm_type, *args, **kwargs)
    # A nonfinite norm would make the correction below 0/0 or NaN and
    # contaminate otherwise finite gradients before the optimizer update.
    if not torch.isfinite(dense_norm):
        raise RuntimeError("Host Engram gradient clipping: nonfinite dense gradient norm; optimizer update aborted.")

    # Every replica of a shard has to take part, including one whose tokens
    # happened to touch no row it owns, so this runs before the tables with a
    # pending gradient are selected.
    # WeakSet order depends on local object addresses. Replica collectives
    # must visit the same layer on every rank, and norm summation must be stable.
    registered_tables = sorted(tables, key=lambda table: table.layer_id)
    for table in registered_tables:
        table.reduce_sparse_gradient_across_replicas()

    tables = [table for table in registered_tables if _table_has_pending_grad(table)]
    if not tables:
        return dense_norm
    if norm_type != 2.0:
        raise NotImplementedError(f"Host Engram gradient clipping supports the 2-norm only, got norm_type={norm_type}.")

    group_squares = {}
    for table in tables:
        lookup_mesh = table.lookup_mesh
        group = lookup_mesh.get_group() if lookup_mesh is not None else None
        if group not in group_squares:
            group_squares[group] = torch.zeros((), dtype=torch.float32)
        group_squares[group] = group_squares[group] + _sparse_grad_squared_norm(table)
    # Preserve the existing accumulation order for tables sharing one layout;
    # separately reduce tables that opt into a different row-ownership group.
    sparse_sq = torch.zeros((), dtype=torch.float32, device=dense_norm.device)
    for group, local_sq in group_squares.items():
        local_sq = local_sq.to(dense_norm.device)
        if group is not None:
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM, group=group)
        sparse_sq = sparse_sq + local_sq

    dense_norm_f32 = dense_norm.detach().float()
    total_norm = torch.sqrt(dense_norm_f32.pow(2) + sparse_sq)
    if not torch.isfinite(total_norm):
        raise RuntimeError("Host Engram gradient clipping: nonfinite combined gradient norm; optimizer update aborted.")
    dense_coef = torch.clamp(max_norm / (dense_norm_f32 + 1e-6), max=1.0)
    total_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)

    # When dense_coef is 0, the upstream clipper already zeroed dense grads; use 0.0 to avoid 0/0 NaN.
    correction = 0.0 if float(dense_coef) == 0.0 else float(total_coef / dense_coef)
    if correction != 1.0:
        if scale_dense_gradients is not None:
            scale_dense_gradients(parameters, correction)
        else:
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.mul_(correction)
    scale = float(total_coef)
    if scale != 1.0:
        for table in tables:
            table.scale_pending_sparse_grad(scale)
    return total_norm.to(dense_norm.dtype)


def _materialize_missing_adam_state(optimizer: torch.optim.Optimizer) -> None:
    """Create zero Adam state for parameters that have not received a gradient.

    TorchTitan initializes optimizer state lazily. Once any parameter has state,
    its current helper no longer initializes parameters that were unused in the
    step. DCP then saves a partial optimizer state dict that cannot be loaded into
    a freshly initialized optimizer. Engram training can encounter this through
    DeepSeek-V4.1 components that are inactive in a selected attention tier.

    This helper runs only while serializing. Existing state is left untouched,
    and unused parameters receive the same zero-valued state that Adam/AdamW
    would create on their first update, with a step counter of zero.
    """
    if not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW, torch.optim.SparseAdam)):
        raise TypeError(
            f"HostSparseOptimizersContainer only supports Adam, AdamW, or SparseAdam, got {type(optimizer).__name__}."
        )

    for group in optimizer.param_groups:
        if not group["params"]:
            continue
        state_device = None
        if group.get("capturable") or group.get("fused"):
            state_device = group["params"][0].device

        for param in group["params"]:
            state = optimizer.state[param]
            if state:
                continue
            if isinstance(optimizer, torch.optim.SparseAdam):
                _init_sparse_adam_state(state, param)
                continue
            step_device = param.device if state_device is not None else torch.device("cpu")
            state["step"] = torch.zeros((), dtype=torch.float32, device=step_device)
            state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
            if group.get("amsgrad"):
                state["max_exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)


class SparseAdam(torch.optim.SparseAdam, BaseOptimizer):
    """Typed SparseAdam used by Host Engram table recipes."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        lr: float = 5e-5
        betas: tuple[float, float] = (0.9, 0.95)
        eps: float = 1e-6

    def __init__(self, config: Config, *, params) -> None:
        super().__init__(params, lr=config.lr, betas=config.betas, eps=config.eps)

        self._bound_host_tables: dict[torch.nn.Parameter, Any] = {}

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        # PyTorch can wrap both classes if a plain SparseAdam was instantiated first.
        # Only the outer step should dispatch optimizer hooks.
        native_step: Any = torch.optim.SparseAdam.step
        if getattr(native_step, "hooked", False):
            native_step = getattr(native_step, "__wrapped__", native_step)
        if not self._bound_host_tables:
            return native_step(self, closure)

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        has_other_grads = False
        for group in self.param_groups:
            for param in group["params"]:
                table = self._bound_host_tables.get(param)
                if table is None:
                    has_other_grads |= param.grad is not None
                elif _table_has_pending_grad(table):
                    _update_host_table(param, table, self.state[param], group)
        if has_other_grads:
            # Consumed tables have grad=None, so stock SparseAdam only sees the other parameters.
            native_step(self)
        return loss


class HostSparseOptimizersContainer(OptimizersContainer):
    """Select SparseAdam for Host tables and complete lazy state for DCP."""

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizerConfig):
        pass

    @staticmethod
    def _build_param_group(model, optimizer_config, claimed):
        group = OptimizersContainer._build_param_group(model, optimizer_config, claimed)
        if isinstance(optimizer_config, SparseAdam.Config):
            group["param_names"] = [
                canonical_fqn(name) + getattr(param, "_engram_checkpoint_suffix", "")
                for name, param in zip(group["param_names"], group["params"], strict=True)
            ]
        return group

    def _iter_host_tables(self) -> Iterator[Any]:
        for model in self.model_parts:
            for module in model.modules():
                if getattr(module, "uses_host_offload", False):
                    yield module

    def clip_grad_norm(self, parameters, max_norm, *, clipper=None, **kwargs):
        if clipper is None:
            from torchtitan.distributed.utils import clip_grad_norm_

            clipper = clip_grad_norm_
        return clip_grad_norm_with_host_sparse_tables(
            parameters,
            max_norm,
            tables=list(self._iter_host_tables()),
            clipper=clipper,
            scale_dense_gradients=self._scale_dense_gradients,
            **kwargs,
        )

    def _scale_dense_gradients(self, parameters, correction: float) -> None:
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.mul_(correction)

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        for table in self._iter_host_tables():
            table.clear_sparse_gradient()

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        tables = list(self._iter_host_tables())
        table_by_param = {t.weight: t for t in tables if callable(getattr(t, "consume_pending_grad_blocks", None))}
        # A custom subclass may implement its own step and require ordinary sparse gradients.
        sparse_optimizers = [opt for opt in self.optimizers if type(opt) is SparseAdam]
        chunked_params = set()
        try:
            with record_function("engram::sparse_grad_attach"):
                for opt in sparse_optimizers:
                    opt._bound_host_tables = {
                        p: table_by_param[p]
                        for group in opt.param_groups
                        for p in group["params"]
                        if p in table_by_param
                    }
                    chunked_params.update(opt._bound_host_tables)
                for table in tables:
                    if table.weight not in chunked_params:
                        table.prepare_sparse_optimizer_step()
            result = super().step(closure=closure)
        finally:
            # A failed step may have updated only some rows. Release bindings, but
            # never mark unprocessed tables complete or retry a partial update.
            for opt in sparse_optimizers:
                opt._bound_host_tables.clear()

        for table in tables:
            if table.weight not in chunked_params:
                pending = table.pending_sparse_grad()
                if pending is not None:
                    with record_function("engram::refresh_lookup_storage"):
                        table.refresh_lookup_storage(pending.indices()[0])
            table.mark_sparse_step_complete()
        return result

    def state_dict(self) -> dict[str, Any]:
        for optimizer in self.optimizers:
            if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW, torch.optim.SparseAdam)):
                _materialize_missing_adam_state(optimizer)
        result = super().state_dict()
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                for name, param in zip(group["param_names"], group["params"], strict=True):
                    metadata = getattr(param, "_engram_checkpoint_metadata", None)
                    if metadata is None:
                        continue
                    # Moments own the same global rows as their Host table.
                    for state_name, value in optimizer.state[param].items():
                        if isinstance(value, torch.Tensor) and value.shape == param.shape:
                            key = f"state.{name}.{state_name}"
                            view = result[key].detach()
                            view.__dict__.update(metadata)
                            result[key] = view
        return result

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for optimizer in self.optimizers:
            if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW, torch.optim.SparseAdam)):
                _materialize_missing_adam_state(optimizer)
        super().load_state_dict(state_dict)


class HostSparseOptim(Optim):
    """Keep host sparse gradients in the engine's joint clipping boundary."""

    @dataclass(kw_only=True, slots=True)
    class Config(OptimConfig):
        optimizer: OptimizersContainer.Config = field(default_factory=HostSparseOptimizersContainer.Config)

    def _update(self, loss: torch.Tensor) -> torch.Tensor:
        # Optim owns clipping on the pinned upstream; the container owns the
        # host tables and any CPU-offload correction of dense gradients.
        optimizers = self.optimizers
        clipper = (
            optimizers.clip_grad_norm
            if isinstance(optimizers, HostSparseOptimizersContainer)
            else dist_utils.clip_grad_norm_
        )
        grad_norm = clipper(
            self.parameters,
            self.config.max_norm,
            foreach=True,
            pp_mesh=self.parallelism_context.get_optional_mesh("pp"),
        )
        # Match upstream Optim's finite-loss checks before the optimizer update.
        loss_is_finite = torch.isfinite(loss).all().to(torch.int32)
        if not self.parallelism_context.pp_enabled or self.pp_has_last_stage:
            loss_mesh = self.parallelism_context.get_optional_mesh("loss")
            if loss_mesh is not None:
                dist.all_reduce(loss_is_finite, op=dist.ReduceOp.MIN, group=loss_mesh.get_group())
        pp_mesh = self.parallelism_context.get_optional_mesh("pp")
        if pp_mesh is not None:
            dist.all_reduce(loss_is_finite, op=dist.ReduceOp.MIN, group=pp_mesh.get_group())
        torch._assert_async(
            loss_is_finite.logical_and(torch.isfinite(grad_norm).all()),
            "Loss or gradient norm is not finite. Stopping before the update.",
        )
        optimizers.step()
        return grad_norm
