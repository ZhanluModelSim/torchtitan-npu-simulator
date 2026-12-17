# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Meta-capture bridge for ``cann_ops_nn.swiglu_group``.

Meta capture needs the fused vendor op names and shapes in the graph, but
the capture container may not carry the vendor library at all and the
vendor autograd (when present) may have the wrong gradient arity. The
bridge registers shape-only stand-ins when the vendor library is missing
and wraps the activation in autograd Functions whose backward emits the
``swiglu_group_backward`` node — matching the device profile's fused
kernel pair and CANN's Meta validation contract. Real-device forwards
keep calling the vendor activation.

Separate unweighted and weighted autograd Functions keep every ``apply``
argument a real tensor (no ``None`` inputs and no placeholder weight
tensors): ``spmd_types`` invokes backward with a bare ``ctx`` exposing
only ``saved_tensors``, and CANN's Meta checker requires
``clamp_limit >= 0.0`` as well as ``(weight is None) == (y_origin is None)``
with ``weight.numel() == prod(grad.shape[:-1])``.
"""

import importlib
import importlib.util

import torch

_VENDOR_OP = "cann_ops_nn.swiglu_group.default"
_VENDOR_BACKWARD_OP = "cann_ops_nn.swiglu_group_backward.default"

_FAKE_OPS_LIB = None


def _fake_swiglu_group_backward_meta(
    grad_output,
    x,
    *,
    weight=None,
    y_origin=None,
    group_index=None,
    clamp_limit=0.0,
):
    del group_index
    torch._check(clamp_limit >= 0.0, lambda: f"clamp_limit must be >= 0.0, but got {clamp_limit}")
    if (weight is None) != (y_origin is None):
        raise RuntimeError("weight and y_origin must be provided together")
    if weight is not None:
        total_rows = 1
        for dim_size in grad_output.shape[:-1]:
            total_rows *= dim_size
        torch._check(
            weight.numel() == total_rows,
            lambda: f"weight element num must equal total rows ({total_rows}), but got {weight.numel()}",
        )
        torch._check(weight.dtype == torch.float32, lambda: "weight dtype must be FLOAT")
        torch._check(y_origin.shape == grad_output.shape, lambda: "y_origin shape must equal grad_output shape")
        torch._check(y_origin.dtype == grad_output.dtype, lambda: "y_origin dtype must equal grad_output dtype")
        grad_weight = weight.new_empty(weight.shape, dtype=torch.float32)
    else:
        grad_weight = None
    return grad_output.new_empty(x.shape), grad_weight


def _load_cann_ops() -> bool:
    """Load the vendor ``cann_ops_nn`` ops; register shape-only stand-ins when
    the capture container has no vendor library (meta capture only needs the
    op names and shapes to line up with the device profile)."""
    global _FAKE_OPS_LIB
    if importlib.util.find_spec("cann_ops_nn") is not None:
        importlib.import_module("cann_ops_nn.ops")
        return True
    if _FAKE_OPS_LIB is not None:
        return False
    lib = torch.library.Library("cann_ops_nn", "FRAGMENT")
    lib.define(
        "swiglu_group(Tensor x, Tensor? weight=None, Tensor? group_index=None, *, float clamp_limit=-1.0) -> Tensor"
    )
    lib.impl(
        "swiglu_group",
        lambda x, weight=None, group_index=None, *, clamp_limit=-1.0: torch.empty(
            (*x.shape[:-1], x.shape[-1] // 2), dtype=x.dtype, device=x.device
        ),
        "Meta",
    )
    lib.define(
        "swiglu_group_backward(Tensor grad_output, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None,"
        " Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)"
    )
    lib.impl("swiglu_group_backward", _fake_swiglu_group_backward_meta, "Meta")
    _FAKE_OPS_LIB = lib
    return False


class _SwigluMetaAutograd(torch.autograd.Function):
    """Unweighted fused swiglu forward + ``swiglu_group_backward`` node pair."""

    @staticmethod
    def forward(ctx, x, clamp_limit):
        # clamp_limit rides in save_for_backward as a 0-dim tensor: the spmd
        # type checker invokes backward with a bare ctx that only exposes
        # standard attributes (saved_tensors).
        ctx.save_for_backward(x, clamp_limit)
        return torch.ops.cann_ops_nn.swiglu_group.default(x, None, None, clamp_limit=clamp_limit.item())

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad):
        x, clamp_limit = ctx.saved_tensors
        raw_limit = clamp_limit.item()
        bwd_limit = 0.0 if raw_limit == -1.0 else raw_limit
        dx, _ = torch.ops.cann_ops_nn.swiglu_group_backward.default(
            grad,
            x,
            weight=None,
            y_origin=None,
            group_index=None,
            clamp_limit=bwd_limit,
        )
        return dx, None


class _SwigluWeightedMetaAutograd(torch.autograd.Function):
    """Weighted fused swiglu forward + ``swiglu_group_backward`` node pair."""

    @staticmethod
    def forward(ctx, x, weight, clamp_limit):
        ctx.save_for_backward(x, weight, clamp_limit)
        return torch.ops.cann_ops_nn.swiglu_group.default(x, weight, None, clamp_limit=clamp_limit.item())

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad):
        x, weight, clamp_limit = ctx.saved_tensors
        raw_limit = clamp_limit.item()
        bwd_limit = 0.0 if raw_limit == -1.0 else raw_limit
        y_origin = torch.ops.cann_ops_nn.swiglu_group.default(x, None, None, clamp_limit=raw_limit)
        dx, dw = torch.ops.cann_ops_nn.swiglu_group_backward.default(
            grad,
            x,
            weight=weight,
            y_origin=y_origin,
            group_index=None,
            clamp_limit=bwd_limit,
        )
        return dx, dw, None


class _NpuSwigluMetaAutograd(torch.autograd.Function):
    """Meta autograd pair for ``npu_swiglu`` (the vendor forward has a Meta
    kernel but no gradient registration, which silently cuts the backward
    chain). The backward emits the ``npu_swiglu_backward`` node."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.ops.npu.npu_swiglu.default(x, dim=-1)

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return (torch.ops.npu.npu_swiglu_backward.default(grad, x, dim=-1),)


def install_npu_swiglu_autograd(scope):
    import spmd_types
    import torch_npu

    original = torch_npu.npu_swiglu
    with torch.enable_grad():
        x = torch.empty(2, 8, device="meta", requires_grad=True)
        try:
            torch.autograd.grad(original(x).sum(), x)
        except RuntimeError as error:
            if "not have been used in the graph" not in str(error):
                raise
        else:
            return "native"
    spmd_types.register_local_autograd_function(_NpuSwigluMetaAutograd)

    def swiglu(input, dim=-1):
        if input.device.type != "meta" or dim != -1:
            return original(input, dim)
        return _NpuSwigluMetaAutograd.apply(input.contiguous())

    scope.replace(torch_npu, "npu_swiglu", swiglu)
    return "bridge_fake_vendor_meta"


def install_meta_swiglu_autograd(scope):
    import spmd_types

    from torchtitan_npu.override.common.swiglu_group import ascendc

    loaded = _load_cann_ops()
    op = torch.ops.cann_ops_nn.swiglu_group.default
    schema = op._schema
    if [(argument.name, argument.kwarg_only) for argument in schema.arguments] != [
        ("x", False),
        ("weight", False),
        ("group_index", False),
        ("clamp_limit", True),
    ]:
        raise RuntimeError(f"SwiGLU autograd contract requires review: {schema}")
    if loaded:
        with torch.enable_grad():
            x = torch.empty(2, 64, device="meta", requires_grad=True)
            try:
                torch.autograd.grad(op(x).sum(), x)
            except RuntimeError as error:
                if "incorrect number of gradients" not in str(error):
                    raise
            else:
                return "native"
    spmd_types.register_local_autograd_function(_SwigluMetaAutograd)
    spmd_types.register_local_autograd_function(_SwigluWeightedMetaAutograd)
    original = ascendc.swiglu_group_activation

    def activation(h, swiglu_limit=None, routed_scores=None):
        if h.device.type != "meta":
            return original(h, swiglu_limit, routed_scores)
        limit = torch.tensor(-1.0 if swiglu_limit is None else float(swiglu_limit))
        if routed_scores is None:
            return _SwigluMetaAutograd.apply(h.contiguous(), limit)
        weight = routed_scores.to(dtype=torch.float32).contiguous()
        return _SwigluWeightedMetaAutograd.apply(h.contiguous(), weight, limit)

    scope.replace(ascendc, "swiglu_group_activation", activation)
    return "bridge_fake_vendor_ops" if not loaded else "bridge_vendor_gradient_arity"
