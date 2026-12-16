# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bridge missing mHC Sinkhorn and Pre Meta autograd and backward kernel registrations."""

from functools import wraps

import torch

_MHC_PRE_BWD_REQUIRED_ARGS = [
    "x",
    "phi",
    "alpha",
    "grad_h_in",
    "grad_h_post",
    "grad_h_res",
    "inv_rms",
    "h_mix",
    "h_pre",
    "h_post",
    "gamma",
    "hc_eps",
    "grad_x_post",
    "inner_precise",
]


def _mhc_sinkhorn_backward_meta(grad_y: torch.Tensor, norm: torch.Tensor, sum_out: torch.Tensor) -> torch.Tensor:
    del norm, sum_out
    return torch.empty_like(grad_y)


def _mhc_pre_backward_meta(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    grad_h_in: torch.Tensor,
    grad_h_post: torch.Tensor,
    grad_h_res: torch.Tensor,
    inv_rms: torch.Tensor,
    h_mix: torch.Tensor,
    h_pre: torch.Tensor,
    h_post: torch.Tensor,
    gamma: torch.Tensor | None = None,
    hc_eps: float = 1e-6,
    grad_x_post: torch.Tensor | None = None,
    *_,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del grad_h_in, grad_h_post, grad_h_res, inv_rms, h_mix, h_pre, h_post, hc_eps, grad_x_post
    return (
        torch.empty_like(x),
        torch.empty_like(phi),
        torch.empty_like(alpha),
        torch.empty_like(phi[:, 0]),
        torch.empty_like(gamma) if gamma is not None else torch.empty(0, device=phi.device, dtype=phi.dtype),
    )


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


class _MhcPreMetaAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, phi, alpha, bias, gamma, norm_eps, hc_eps, out_flag, inner_precise, forward):
        h_in, h_post, h_res, inv_rms, h_mix, h_pre = forward(
            x,
            phi,
            alpha,
            bias,
            gamma=gamma,
            norm_eps=norm_eps,
            hc_eps=hc_eps,
            out_flag=out_flag,
            inner_precise=inner_precise,
        )
        if out_flag != 1 or inv_rms is None or h_mix is None or h_pre is None:
            raise RuntimeError("Meta mHC Pre autograd bridge requires out_flag=1 with saved inv_rms/h_mix/h_pre")
        ctx.save_for_backward(x, phi, alpha, inv_rms, h_mix, h_pre, h_post, gamma)
        ctx.hc_eps = hc_eps
        ctx.inner_precise = inner_precise
        ctx.mark_non_differentiable(inv_rms, h_mix, h_pre)
        return h_in, h_post, h_res, inv_rms, h_mix, h_pre

    @staticmethod
    # Fixed gradient arity follows Function outputs; the base stub uses variadic args.
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad_h_in, grad_h_post, grad_h_res, grad_inv_rms, grad_h_mix, grad_h_pre):
        del grad_inv_rms, grad_h_mix, grad_h_pre
        x, phi, alpha, inv_rms, h_mix, h_pre, h_post, gamma = ctx.saved_tensors
        grad_x, grad_phi, grad_alpha, grad_bias, grad_gamma = torch.ops.npu.npu_mhc_pre_backward.default(
            x,
            phi,
            alpha,
            grad_h_in,
            grad_h_post,
            grad_h_res,
            inv_rms,
            h_mix,
            h_pre,
            h_post,
            gamma,
            getattr(ctx, "hc_eps", 1e-6),
            None,
            getattr(ctx, "inner_precise", 0),
        )
        return (
            grad_x,
            grad_phi,
            grad_alpha,
            grad_bias,
            grad_gamma if gamma is not None else None,
            None,
            None,
            None,
            None,
            None,
        )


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


def install_meta_mhc_pre_autograd(scope) -> str:
    """Bridge ``npu_mhc_pre`` Meta autograd and its backward Meta kernel."""
    import spmd_types
    import torch_npu

    original = torch_npu.npu_mhc_pre
    with torch.enable_grad():
        x = torch.empty((1, 2, 4, 16), dtype=torch.bfloat16, device="meta", requires_grad=True)
        phi = torch.empty((24, 64), dtype=torch.float32, device="meta", requires_grad=True)
        alpha = torch.empty((3,), dtype=torch.float32, device="meta", requires_grad=True)
        bias = torch.empty((24,), dtype=torch.float32, device="meta", requires_grad=True)
        h_in, h_post, h_res, _, _, _ = original(
            x, phi, alpha, bias, norm_eps=1e-6, hc_eps=1e-6, out_flag=1, inner_precise=1
        )
        gradient = (
            torch.autograd.grad(h_in.float().sum() + h_post.sum() + h_res.sum(), x, allow_unused=True)[0]
            if h_in.requires_grad
            else None
        )
    if gradient is not None:
        return "native"

    schema = torch.ops.npu.npu_mhc_pre_backward.default._schema
    if [argument.name for argument in schema.arguments] != _MHC_PRE_BWD_REQUIRED_ARGS or any(
        argument.kwarg_only for argument in schema.arguments
    ):
        raise RuntimeError(f"mHC Pre backward contract requires review: {schema}")

    if not torch._C._dispatch_has_kernel_for_dispatch_key("npu::npu_mhc_pre_backward", "Meta"):
        library = torch.library.Library("npu", "IMPL", "Meta")
        scope.defer(library._destroy)
        library.impl("npu_mhc_pre_backward", _mhc_pre_backward_meta)

    spmd_types.register_local_autograd_function(_MhcPreMetaAutograd)

    @wraps(original)
    def mhc_pre(x, phi, alpha, bias, *, gamma=None, norm_eps=1e-6, hc_eps=1e-6, out_flag=0, inner_precise=0):
        if (
            x.device.type != "meta"
            or out_flag != 1
            or not torch.is_grad_enabled()
            or not any(tensor is not None and tensor.requires_grad for tensor in (x, phi, alpha, bias, gamma))
        ):
            return original(
                x,
                phi,
                alpha,
                bias,
                gamma=gamma,
                norm_eps=norm_eps,
                hc_eps=hc_eps,
                out_flag=out_flag,
                inner_precise=inner_precise,
            )
        return _MhcPreMetaAutograd.apply(
            x, phi, alpha, bias, gamma, norm_eps, hc_eps, out_flag, inner_precise, original
        )

    scope.replace(torch_npu, "npu_mhc_pre", mhc_pre)
    return "bridge"


__all__ = ["install_meta_mhc_pre_autograd", "install_meta_sinkhorn_autograd"]
