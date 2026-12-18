# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""AscendC MoonEP transport primitives on top of the CANN ``moonep.Buffer``.

``cann_ops_transformer.ops.mc2.moonep.Buffer`` owns the MoonEP communication
context, the window workspace and the ElasticBuffer.  Its ``dispatch`` and
``combine`` are the MoonEP transport itself (the old integration reused
DeepEP's dispatch/combine); ``prefetch_weight`` / ``reduce_grad`` carry expert
replica weights and gradients.

This module only exposes that host object through TorchTitan's custom-op
boundary so autograd, ``torch.compile`` and selective activation checkpointing
can reason about it.  Expert computation stays in PyTorch.
"""

from typing import Any, cast

import torch
import torch_npu  # noqa: F401 - registers the Ascend device type
from cann_ops_transformer import EPHandle
from cann_ops_transformer.ops.mc2.moonep import Buffer, MoonepPlan
from torch._library.opaque_object import (
    CustomClassBase,  # pyrefly: ignore [missing-module-attribute]
    register_opaque_type,
)


class MoonEPBufferHandle(CustomClassBase):
    """Opaque reference to a process-wide ``moonep.Buffer``."""

    def __init__(self, value: Buffer):
        self.value: Buffer = value

    def __eq__(self, other):
        return isinstance(other, MoonEPBufferHandle) and self.value is other.value

    def __hash__(self):
        return id(self.value)


class MoonEPDispatchHandle(CustomClassBase):
    """Opaque wrapper carrying one dispatch's ElasticBuffer ``EPHandle``."""

    def __init__(self, value: EPHandle | None = None):
        self.value: Any = value

    def __eq__(self, other):
        return isinstance(other, MoonEPDispatchHandle) and self.value is other.value

    def __hash__(self):
        return 0 if self.value is None else id(self.value)

    def __fx_repr__(self):
        return "MoonEPDispatchHandle()", {"MoonEPDispatchHandle": MoonEPDispatchHandle}


class MoonEPPlanHandle(CustomClassBase):
    """Opaque reference to one ``MoonepPlan`` produced by ``moonep_plan``.

    CANN's ``reduce_grad`` binds the exact ``experts_to_copy`` view identity to
    its plan workspace registry. Carrying the original plan through this handle
    keeps the view intact across the custom-op/autograd/compile boundary; the
    tensors returned alongside it are owned clones used for shapes and routing.
    """

    def __init__(self, value: MoonepPlan | None = None):
        self.value: MoonepPlan | None = value

    def __eq__(self, other):
        return isinstance(other, MoonEPPlanHandle) and self.value is other.value

    def __hash__(self):
        return 0 if self.value is None else id(self.value)

    def __fx_repr__(self):
        return "MoonEPPlanHandle()", {"MoonEPPlanHandle": MoonEPPlanHandle}


register_opaque_type(MoonEPBufferHandle, typ="reference")
register_opaque_type(MoonEPDispatchHandle, typ="reference")
register_opaque_type(MoonEPPlanHandle, typ="reference")


def make_plan(
    cu_seqlens: torch.Tensor,
    experts_to_copy: torch.Tensor,
    vtopk: torch.Tensor,
) -> MoonepPlan:
    """Rebuild the ``MoonepPlan`` value from its owned tensors.

    CANN documents ``dst_n`` / ``src_n`` as ``[S*K]`` zero placeholders; the
    Buffer path treats them as read-only and never reads them (verified against
    CANN 9.3.0). Reuse ``vtopk``'s storage as a shape-compatible 1-D placeholder
    so reconstruction stays allocation-free; carry the original fields if CANN
    starts reading or writing them.
    """
    placeholder = vtopk.reshape(-1)
    return MoonepPlan(
        dst_n=placeholder,
        cu_seqlens=cu_seqlens,
        experts_to_copy=experts_to_copy,
        src_n=placeholder,
        vtopk=vtopk,
    )


def counts_from_cu_seqlens(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Per-virtual-expert token counts from MoonEP's cumulative offsets."""
    if cu_seqlens.numel() == 0:
        return cu_seqlens.clone()
    return torch.cat((cu_seqlens[:1], cu_seqlens[1:] - cu_seqlens[:-1]))


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------


@torch.library.custom_op("torchtitan_npu::moonep_plan", mutates_args=(), device_types="npu")
def plan(
    counts: torch.Tensor,
    ids: torch.Tensor,
    num_ranks: int,
    buffer: MoonEPBufferHandle,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, MoonEPPlanHandle]:
    """Return owned routing tensors plus the original plan handle.

    The three tensors are owned clones used for routing, shapes and fake/meta.
    ``reduce_grad`` needs CANN's original ``experts_to_copy`` view (identity
    bound to the plan workspace), so the untouched ``MoonepPlan`` travels in an
    opaque handle and never crosses autograd as a tensor.
    """
    moonep_plan = buffer.value._plan(
        counts.to(torch.int32).contiguous(),
        ids.to(torch.int32).contiguous(),
    )
    return (
        moonep_plan.vtopk.reshape_as(ids).clone(),
        moonep_plan.cu_seqlens.clone(),
        moonep_plan.experts_to_copy.clone(),
        MoonEPPlanHandle(moonep_plan),
    )


@plan.register_fake
def _plan_fake(counts, ids, num_ranks, buffer):
    num_local_experts = counts.numel() // num_ranks
    return (
        ids.new_empty(ids.shape, dtype=torch.int32),
        counts.new_empty((2 * num_local_experts,), dtype=torch.int32),
        counts.new_empty((num_ranks, num_local_experts), dtype=torch.int32),
        MoonEPPlanHandle(),
    )


# --------------------------------------------------------------------------
# dispatch / combine (MoonEP's own transport)
# --------------------------------------------------------------------------


@torch.library.custom_op("torchtitan_npu::moonep_dispatch", mutates_args=(), device_types="npu")
def dispatch(
    x: torch.Tensor,
    route_weights: torch.Tensor,
    cu_seqlens: torch.Tensor,
    experts_to_copy: torch.Tensor,
    vtopk: torch.Tensor,
    buffer: MoonEPBufferHandle,
) -> tuple[torch.Tensor, torch.Tensor, MoonEPDispatchHandle]:
    """Scatter tokens with the MoonEP plan and return the dispatch handle."""
    moonep_plan = make_plan(cu_seqlens, experts_to_copy, vtopk)
    recv_x, recv_scores, _cu, _plan = buffer.value.dispatch(
        x.contiguous(),
        route_weights.float().contiguous(),
        plan=moonep_plan,
        do_cpu_sync=True,
    )
    handle = buffer.value._handle_fwd
    return cast("torch.Tensor", recv_x), cast("torch.Tensor", recv_scores), MoonEPDispatchHandle(handle)


@dispatch.register_fake
def _dispatch_fake(x, route_weights, cu_seqlens, experts_to_copy, vtopk, buffer):
    # The received row count is data dependent; keep it dynamic so torch.compile
    # can merge the dispatch graph without a static upper bound.
    num_recv = torch.library.get_ctx().new_dynamic_size()
    return (
        x.new_empty((num_recv, x.shape[1])),
        x.new_empty((num_recv,), dtype=torch.float32),
        MoonEPDispatchHandle(),
    )


@torch.library.custom_op("torchtitan_npu::moonep_dispatch_quantized", mutates_args=(), device_types="npu")
def dispatch_quantized(
    payload: list[torch.Tensor],
    route_weights: torch.Tensor,
    cu_seqlens: torch.Tensor,
    experts_to_copy: torch.Tensor,
    vtopk: torch.Tensor,
    buffer: MoonEPBufferHandle,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, MoonEPDispatchHandle]:
    """Dispatch an MXFP8 payload with MoonEP's virtual route and score ordering."""
    qdata, scale = payload
    plan = make_plan(cu_seqlens, experts_to_copy, vtopk)
    (recv_qdata, recv_scale), recv_weights, _, _ = buffer.value.dispatch(
        (qdata.contiguous(), scale.contiguous()),
        route_weights.float().contiguous(),
        plan=plan,
        do_cpu_sync=True,
    )
    return recv_qdata, recv_scale, recv_weights, MoonEPDispatchHandle(buffer.value._handle_fwd)


@dispatch_quantized.register_fake
def _dispatch_quantized_fake(payload, route_weights, cu_seqlens, experts_to_copy, vtopk, buffer):
    qdata, scale = payload
    num_recv = torch.library.get_ctx().new_dynamic_size()
    return (
        qdata.new_empty((num_recv, qdata.shape[1])),
        scale.new_empty((num_recv, scale.shape[1])),
        route_weights.new_empty((num_recv,), dtype=torch.float32),
        MoonEPDispatchHandle(),
    )


@torch.library.custom_op("torchtitan_npu::moonep_combine_backward_quantized", mutates_args=(), device_types="npu")
def combine_backward_quantized(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    cu_seqlens: torch.Tensor,
    experts_to_copy: torch.Tensor,
    vtopk: torch.Tensor,
    buffer: MoonEPBufferHandle,
    num_recv: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Redistribute an MXFP8 combine gradient using the saved MoonEP plan."""
    moonep_plan = make_plan(cu_seqlens, experts_to_copy, vtopk)
    received, _, _, _ = buffer.value.dispatch(
        (qdata.contiguous(), scale.contiguous()),
        plan=moonep_plan,
        # The plan fixes the valid receive-row count.  Avoid a host sync and
        # trim the capacity-backed result below.
        do_cpu_sync=False,
    )
    recv_qdata, recv_scale = received
    return recv_qdata[:num_recv].contiguous(), recv_scale[:num_recv].contiguous()


@combine_backward_quantized.register_fake
def _combine_backward_quantized_fake(qdata, scale, cu_seqlens, experts_to_copy, vtopk, buffer, num_recv):
    return qdata.new_empty((num_recv, qdata.shape[1])), scale.new_empty((num_recv, scale.shape[1]))


@torch.library.custom_op("torchtitan_npu::moonep_dispatch_backward", mutates_args=(), device_types="npu")
def dispatch_backward(
    grad_hidden: torch.Tensor,
    grad_weights: torch.Tensor,
    cu_seqlens: torch.Tensor,
    experts_to_copy: torch.Tensor,
    vtopk: torch.Tensor,
    handle: MoonEPDispatchHandle,
    buffer: MoonEPBufferHandle,
    has_grad_weights: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward of ``moonep_dispatch`` through the cached MoonEP combine.

    Kept as a separate custom op so the autograd formula stays traceable under
    ``torch.compile``: the non-traceable Buffer call runs only in this op.
    """
    moonep_plan = make_plan(cu_seqlens, experts_to_copy, vtopk)
    grad_x, grad_weights_out, _ = buffer.value._combine_cached(
        plan=moonep_plan,
        hidden_nvsh=grad_hidden.contiguous(),
        route_weights_nvs=(grad_weights.reshape(-1).float().contiguous() if has_grad_weights else None),
        handle=handle.value,
    )
    if not has_grad_weights:
        grad_weights_out = grad_hidden.new_empty(tuple(vtopk.shape), dtype=torch.float32)
    return grad_x, grad_weights_out


@dispatch_backward.register_fake
def _dispatch_backward_fake(
    grad_hidden, grad_weights, cu_seqlens, experts_to_copy, vtopk, handle, buffer, has_grad_weights
):
    return (
        grad_hidden.new_empty((vtopk.shape[0], grad_hidden.shape[1])),
        grad_hidden.new_empty(tuple(vtopk.shape), dtype=torch.float32),
    )


def _dispatch_setup_context(ctx, inputs, output) -> None:
    x, _route_weights, cu_seqlens, experts_to_copy, vtopk, buffer = inputs
    _recv_x, _recv_scores, handle = output
    ctx.save_for_backward(cu_seqlens, experts_to_copy, vtopk)
    ctx.handle = handle
    ctx.buffer = buffer
    ctx.input_dtype = x.dtype
    ctx.hidden = x.shape[1]


def _dispatch_backward(ctx, grad_recv_x, grad_recv_scores, _grad_handle):
    """Route data and routing-score gradients through the cached MoonEP combine."""
    if grad_recv_x is None and grad_recv_scores is None:
        return None, None, None, None, None, None

    has_grad_x = grad_recv_x is not None
    has_grad_weights = grad_recv_scores is not None
    if grad_recv_x is None:
        grad_recv_x = torch.zeros(
            (grad_recv_scores.numel(), ctx.hidden),
            dtype=ctx.input_dtype,
            device=grad_recv_scores.device,
        )
    if grad_recv_scores is None:
        # The custom op schema requires the tensor slot; it is unused when the
        # flag is false.
        grad_recv_scores = grad_recv_x.new_empty((0,), dtype=torch.float32)
    cu_seqlens, experts_to_copy, vtopk = ctx.saved_tensors
    grad_x, grad_weights = torch.ops.torchtitan_npu.moonep_dispatch_backward(
        grad_recv_x,
        grad_recv_scores,
        cu_seqlens,
        experts_to_copy,
        vtopk,
        ctx.handle,
        ctx.buffer,
        has_grad_weights,
    )
    return (
        grad_x.to(ctx.input_dtype) if has_grad_x else None,
        grad_weights if has_grad_weights else None,
        None,
        None,
        None,
        None,
    )


@torch.library.custom_op("torchtitan_npu::moonep_combine", mutates_args=(), device_types="npu")
def combine(
    hidden_nvsh: torch.Tensor,
    cu_seqlens: torch.Tensor,
    experts_to_copy: torch.Tensor,
    vtopk: torch.Tensor,
    handle: MoonEPDispatchHandle,
    buffer: MoonEPBufferHandle,
    num_tokens: int,
    num_permuted_tokens_src: torch.Tensor,
) -> torch.Tensor:
    """Gather expert outputs along the MoonEP route (scores applied outside).

    Save the dispatch score tensor as the backward row-count source, avoiding
    an unbacked size from a recomputed expert intermediate. Its values are unused.
    """
    moonep_plan = make_plan(cu_seqlens, experts_to_copy, vtopk)
    combined, _weights, _ = buffer.value._combine_cached(
        plan=moonep_plan,
        hidden_nvsh=hidden_nvsh.contiguous(),
        route_weights_nvs=None,
        handle=handle.value,
    )
    return combined


@combine.register_fake
def _combine_fake(hidden_nvsh, cu_seqlens, experts_to_copy, vtopk, handle, buffer, num_tokens, num_permuted_tokens_src):
    return hidden_nvsh.new_empty((num_tokens, hidden_nvsh.shape[1]))


@torch.library.custom_op("torchtitan_npu::moonep_combine_backward", mutates_args=(), device_types="npu")
def combine_backward(
    grad_combined: torch.Tensor,
    cu_seqlens: torch.Tensor,
    experts_to_copy: torch.Tensor,
    vtopk: torch.Tensor,
    handle: MoonEPDispatchHandle,
    buffer: MoonEPBufferHandle,
    num_recv: int,
) -> torch.Tensor:
    """Backward of ``moonep_combine`` through the cached MoonEP dispatch."""
    moonep_plan = make_plan(cu_seqlens, experts_to_copy, vtopk)
    grad_hidden, _grad_weights, _cu, _plan = buffer.value._dispatch_cached(
        grad_combined.contiguous(),
        plan=moonep_plan,
        handle=handle.value,
        do_cpu_sync=False,
    )
    return grad_hidden


@combine_backward.register_fake
def _combine_backward_fake(grad_combined, cu_seqlens, experts_to_copy, vtopk, handle, buffer, num_recv):
    return grad_combined.new_empty((num_recv, grad_combined.shape[1]))


def _combine_setup_context(ctx, inputs, output) -> None:
    _, cu_seqlens, experts_to_copy, vtopk, handle, buffer, _num_tokens, num_permuted_tokens_src = inputs
    ctx.save_for_backward(cu_seqlens, experts_to_copy, vtopk, num_permuted_tokens_src)
    ctx.handle = handle
    ctx.buffer = buffer


def _combine_backward(ctx, grad_combined):
    """Scatter combined gradients through the cached MoonEP dispatch."""
    cu_seqlens, experts_to_copy, vtopk, num_permuted_tokens_src = ctx.saved_tensors
    grad_hidden = torch.ops.torchtitan_npu.moonep_combine_backward(
        grad_combined,
        cu_seqlens,
        experts_to_copy,
        vtopk,
        ctx.handle,
        ctx.buffer,
        num_permuted_tokens_src.shape[0],
    )
    return grad_hidden, None, None, None, None, None, None, None


# --------------------------------------------------------------------------
# weight prefetch / gradient reduction
# --------------------------------------------------------------------------


@torch.library.custom_op("torchtitan_npu::moonep_prefetch_weight", mutates_args=(), device_types="npu")
def prefetch_weight(
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    plan_handle: MoonEPPlanHandle,
    buffer: MoonEPBufferHandle,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Push home expert weights to the replica slots and return owned snapshots.

    The CANN window has one reusable slot, so the returned views are cloned:
    later layers overwrite the slot while autograd and SAC still retain this
    layer's weights. The plan comes from ``plan_handle`` so CANN sees its
    original ``experts_to_copy`` view.
    """
    moonep_plan = plan_handle.value
    if moonep_plan is None:
        raise RuntimeError("moonep_prefetch_weight requires a live plan handle")
    views, _scales = buffer.value.prefetch_weight(
        plan=moonep_plan,
        local_gate_weight=gate.contiguous(),
        local_up_weight=up.contiguous(),
        local_down_weight=down.contiguous(),
    )
    num_local_experts = gate.shape[0]
    snapshots = tuple(
        view.reshape(2 * num_local_experts, *weight.shape[1:]).clone()
        for view, weight in zip(views, (gate, up, down), strict=True)
    )
    return snapshots[0], snapshots[1], snapshots[2]


@prefetch_weight.register_fake
def _prefetch_fake(gate, up, down, plan_handle, buffer):
    return tuple(weight.new_empty((2 * weight.shape[0], *weight.shape[1:])) for weight in (gate, up, down))


def scale_row_bytes(scale_bytes: int) -> int:
    """Return a 32B-aligned upper bound for one MX scale row."""
    if scale_bytes <= 0:
        raise ValueError(f"scale row width must be positive, got {scale_bytes}")
    return (scale_bytes + 31) // 32 * 32


@torch.library.custom_op("torchtitan_npu::moonep_prefetch_weight_quantized", mutates_args=(), device_types="npu")
def prefetch_weight_quantized(
    gate_qdata: torch.Tensor,
    gate_scale: torch.Tensor,
    up_qdata: torch.Tensor,
    up_scale: torch.Tensor,
    down_qdata: torch.Tensor,
    down_scale: torch.Tensor,
    plan_handle: MoonEPPlanHandle,
    buffer: MoonEPBufferHandle,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Push one E4M3 tensor and one packed E8M0 scale row per projection."""
    moonep_plan = plan_handle.value
    if moonep_plan is None:
        raise RuntimeError("moonep_prefetch_weight_quantized requires a live plan handle")
    scales = (gate_scale, up_scale, down_scale)
    aligned = []
    for scale in scales:
        width = scale_row_bytes(scale.shape[1])
        if scale.shape[1] < width:
            scale = torch.nn.functional.pad(scale, (0, width - scale.shape[1]))
        aligned.append(scale.contiguous().view(torch.float8_e8m0fnu))
    weight_views, scale_views = buffer.value.prefetch_weight(
        plan=moonep_plan,
        local_gate_weight=gate_qdata.contiguous(),
        local_up_weight=up_qdata.contiguous(),
        local_down_weight=down_qdata.contiguous(),
        local_gate_scales=aligned[0],
        local_up_scales=aligned[1],
        local_down_scales=aligned[2],
    )
    snapshots: list[torch.Tensor] = []
    for weight, scale, weight_view, scale_view in zip(
        (gate_qdata, up_qdata, down_qdata),
        (gate_scale, up_scale, down_scale),
        weight_views,
        scale_views,
        strict=True,
    ):
        rows = 2 * weight.shape[0]
        snapshots.append(weight_view.reshape(rows, *weight.shape[1:]).clone())
        scale_rows = scale_view.view(torch.uint8).reshape(rows, -1)
        snapshots.append(scale_rows[:, : scale.shape[1]].clone(memory_format=torch.contiguous_format))
    return (
        snapshots[0],
        snapshots[1],
        snapshots[2],
        snapshots[3],
        snapshots[4],
        snapshots[5],
    )


@prefetch_weight_quantized.register_fake
def _prefetch_quantized_fake(gate_qdata, gate_scale, up_qdata, up_scale, down_qdata, down_scale, plan_handle, buffer):
    return tuple(
        tensor.new_empty((2 * tensor.shape[0], *tensor.shape[1:]))
        for tensor in (gate_qdata, gate_scale, up_qdata, up_scale, down_qdata, down_scale)
    )


def _prefetch_setup_context(ctx, inputs, output) -> None:
    gate, up, down, plan_handle, buffer = inputs
    del output
    ctx.plan_handle = plan_handle
    ctx.buffer = buffer
    ctx.shapes = tuple(weight.shape for weight in (gate, up, down))
    ctx.device = gate.device
    ctx.dtype = gate.dtype
    ctx.set_materialize_grads(False)


def _prefetch_backward(ctx, gate_grad, up_grad, down_grad):
    # All ranks enter the same three-group reduction, including groups with no
    # local contribution or an unused forward output.
    grads = tuple(
        torch.zeros((2 * shape[0], *shape[1:]), device=ctx.device, dtype=ctx.dtype)
        if grad is None
        else grad.contiguous()
        for grad, shape in zip((gate_grad, up_grad, down_grad), ctx.shapes, strict=True)
    )
    home_grads = torch.ops.torchtitan_npu.moonep_reduce_grad(
        *grads,
        ctx.plan_handle,
        ctx.buffer,
    )
    return (*home_grads, None, None)


@torch.library.custom_op("torchtitan_npu::moonep_reduce_grad", mutates_args=(), device_types="npu")
def reduce_grad(
    gate_grad: torch.Tensor,
    up_grad: torch.Tensor,
    down_grad: torch.Tensor,
    plan_handle: MoonEPPlanHandle,
    buffer: MoonEPBufferHandle,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce replica-row gradients back to the home expert rows."""
    moonep_plan = plan_handle.value
    if moonep_plan is None:
        raise RuntimeError("moonep_reduce_grad requires a live plan handle")
    # CANN reduces in place into the home rows; clone into contiguous storage
    # in one allocation so autograd-owned gradients are never mutated.
    grads = tuple(grad.clone(memory_format=torch.contiguous_format) for grad in (gate_grad, up_grad, down_grad))
    home_views = buffer.value.reduce_grad(
        plan=moonep_plan,
        local_gate_grad=grads[0],
        local_up_grad=grads[1],
        local_down_grad=grads[2],
    )
    num_local_experts = gate_grad.shape[0] // 2
    home_grads = tuple(
        view.reshape(num_local_experts, *grad.shape[1:]) for view, grad in zip(home_views, grads, strict=True)
    )
    return home_grads[0], home_grads[1], home_grads[2]


@reduce_grad.register_fake
def _reduce_fake(gate_grad, up_grad, down_grad, plan_handle, buffer):
    return tuple(grad.new_empty((grad.shape[0] // 2, *grad.shape[1:])) for grad in (gate_grad, up_grad, down_grad))


torch.library.register_autograd(
    "torchtitan_npu::moonep_dispatch",
    _dispatch_backward,
    setup_context=_dispatch_setup_context,
)
torch.library.register_autograd(
    "torchtitan_npu::moonep_combine",
    _combine_backward,
    setup_context=_combine_setup_context,
)
torch.library.register_autograd(
    "torchtitan_npu::moonep_prefetch_weight",
    _prefetch_backward,
    setup_context=_prefetch_setup_context,
)
