# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bridge missing mHC Sinkhorn Meta autograd and backward kernel registrations."""

from functools import wraps

import torch


def _mhc_sinkhorn_backward_meta(grad_y: torch.Tensor, norm: torch.Tensor, sum_out: torch.Tensor) -> torch.Tensor:
    del norm, sum_out
    return torch.empty_like(grad_y)


class _MhcSinkhornMetaAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps, num_iters, out_flag, forward):
        y, norm, sum_out = forward(x, eps=eps, num_iters=num_iters, out_flag=out_flag)
        if out_flag != 1 or norm is None or sum_out is None:
            raise RuntimeError("Meta mHC Sinkhorn autograd bridge requires out_flag=1 with saved norm/sum")
        ctx.save_for_backward(norm, sum_out)
        ctx.mark_non_differentiable(norm, sum_out)
        return y, norm, sum_out

    @staticmethod
    # Fixed gradient arity follows Function outputs; the base stub uses variadic args.
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad_y, grad_norm, grad_sum):
        del grad_norm, grad_sum
        norm, sum_out = ctx.saved_tensors
        dx = torch.ops.npu.npu_mhc_sinkhorn_backward.default(grad_y, norm, sum_out)
        return dx, None, None, None, None


def install_meta_sinkhorn_autograd(scope) -> str:
    """Bridge ``npu_mhc_sinkhorn`` Meta autograd and its backward Meta kernel."""
    import spmd_types
    import torch_npu

    original = torch_npu.npu_mhc_sinkhorn
    with torch.enable_grad():
        x = torch.empty((1, 2, 4, 4), dtype=torch.float32, device="meta", requires_grad=True)
        y, _, _ = original(x, eps=1e-6, num_iters=4, out_flag=1)
        gradient = torch.autograd.grad(y.sum(), x, allow_unused=True)[0] if y.requires_grad else None
    if gradient is not None:
        return "native"

    schema = torch.ops.npu.npu_mhc_sinkhorn_backward.default._schema
    if [argument.name for argument in schema.arguments] != ["grad_y", "norm", "sum"]:
        raise RuntimeError(f"mHC Sinkhorn backward contract requires review: {schema}")

    if not torch._C._dispatch_has_kernel_for_dispatch_key("npu::npu_mhc_sinkhorn_backward", "Meta"):
        library = torch.library.Library("npu", "IMPL", "Meta")
        scope.defer(library._destroy)
        library.impl("npu_mhc_sinkhorn_backward", _mhc_sinkhorn_backward_meta)

    spmd_types.register_local_autograd_function(_MhcSinkhornMetaAutograd)

    @wraps(original)
    def sinkhorn(x, *, eps=1e-6, num_iters=20, out_flag=0):
        if x.device.type != "meta" or out_flag != 1 or not torch.is_grad_enabled() or not x.requires_grad:
            return original(x, eps=eps, num_iters=num_iters, out_flag=out_flag)
        return _MhcSinkhornMetaAutograd.apply(x, eps, num_iters, out_flag, original)

    scope.replace(torch_npu, "npu_mhc_sinkhorn", sinkhorn)
    return "bridge"


__all__ = ["install_meta_sinkhorn_autograd"]
