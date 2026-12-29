# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compile-safe custom-op boundary for the TileKernels mHC pre path (V4.1).

DeepSeek-V4.1 keeps a cross-layer pre-mix graph: ``HcPre.forward(x, pre_mix)``
collapses the branches with the *incoming* ``pre_mix`` (the previous
sub-layer's freshly computed ``pre``) and returns its own new ``pre`` for the
next sub-layer.  The V4.0 op collapses with the freshly computed ``pre``
instead, so this module adds a V4.1 variant with a backward that additionally
propagates gradients to ``pre_mix``.

PyTorch computes the mixing logits and row square sums. The V4.1 adapters
call the TileKernels reduce/RMSNorm, split, Sinkhorn and apply kernels
directly, independently of the V4.0 adapters in ``mhc_pre.py``.
"""

import importlib
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F

# The mHC4 split kernel walks the token dimension in fixed 64-token blocks.
_SPLIT_TOKEN_BLOCK = 64


def _load_tile_kernels_symbol(module_name: str, symbol_name: str):
    """Import one raw kernel symbol, distinguishing missing installs from old versions."""
    try:
        module = importlib.import_module(module_name)
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "TileLang V4.1 HcPre requires the installed tile_kernels package and a loaded CANN "
            f"environment (failed to import {module_name}: {error})"
        ) from error
    try:
        return getattr(module, symbol_name)
    except AttributeError as error:
        raise RuntimeError(
            f"TileLang V4.1 HcPre requires a tile_kernels version that exports "
            f"{module_name}.{symbol_name}; the installed package does not provide it"
        ) from error


@lru_cache(maxsize=1)
def _load_reduce_rmsnorm_v41():
    module = "tile_kernels.mhc.norm_fn_kernel"
    return (
        _load_tile_kernels_symbol(module, "mhc_reduce_partials_and_rmsnorm_fwd"),
        _load_tile_kernels_symbol(module, "mhc_reduce_partials_and_rmsnorm_bwd"),
    )


def _reduce_rmsnorm_v41(
    x: torch.Tensor, hc_fn: torch.Tensor, norm_eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq, branches, hidden = x.shape
    tokens = batch * seq
    rms_group_size = branches * hidden
    total_mix = hc_fn.shape[0]
    if branches != 4 or total_mix != 24:
        raise ValueError("TileLang V4.1 reduce/RMSNorm requires four branches and 24 mix logits")

    x_float = x.reshape(tokens, rms_group_size).float()
    logits = F.linear(x_float, hc_fn.float()).float().contiguous()
    sqr_sum = x_float.square().sum(-1)
    # PyTorch already computed the row totals: one split and one RMS group
    # spanning all four residual branches, not one group per branch.
    reduced_logits = logits.new_empty((tokens, 1, total_mix))
    reduced_sqr_sum = sqr_sum.new_empty((tokens, 1))
    mixes = logits.new_empty((tokens, total_mix))
    forward, _ = _load_reduce_rmsnorm_v41()
    forward(
        out_mul_splitted=logits.view(1, tokens, 1, total_mix),
        sqrsum_splitted=sqr_sum.view(1, tokens, 1),
        out_mul=reduced_logits,
        sqrsum=reduced_sqr_sum,
        out=mixes,
        rms_group_size=rms_group_size,
        rms_eps=norm_eps,
        n_splits=1,
    )
    return mixes.view(batch, seq, total_mix), reduced_logits, reduced_sqr_sum


def _reduce_rmsnorm_bwd_v41(
    grad_mixes: torch.Tensor,
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    reduced_logits: torch.Tensor,
    reduced_sqr_sum: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, _, total_mix = reduced_logits.shape
    rms_group_size = x.shape[-2] * x.shape[-1]
    grad_logits = torch.empty_like(reduced_logits)
    grad_sqr_sum = torch.empty_like(reduced_sqr_sum)
    _, backward = _load_reduce_rmsnorm_v41()
    backward(
        out_grad=grad_mixes.reshape(tokens, total_mix).contiguous(),
        out_mul=reduced_logits,
        sqrsum=reduced_sqr_sum,
        out_mul_grad=grad_logits,
        sqrsum_grad=grad_sqr_sum,
        rms_group_size=rms_group_size,
        rms_eps=norm_eps,
    )
    # Backpropagate through both row totals: x @ hc_fn.T and sum(x ** 2).
    grad_logits = grad_logits.view(tokens, total_mix)
    x_float = x.reshape(tokens, rms_group_size).float()
    grad_hc_fn = grad_logits.t() @ x_float
    grad_x = grad_logits @ hc_fn.float() + x_float * (2 * grad_sqr_sum)
    return grad_x.view_as(x), grad_hc_fn


@lru_cache(maxsize=1)
def _load_split_v41():
    """V4.1-only adapter over the TileKernels split-mixes kernel.

    The kernel consumes 2-D ``[tokens, (2 + hc_mult) * hc_mult]`` logits and writes
    ``pre`` / ``post`` / ``comb`` into caller-owned buffers, so this closure
    allocates them and restores the ``[B, S, ...]`` model shape.  Only the mHC4
    Ascend path ships upstream, so other ``hc_mult`` values are rejected.
    """

    mhc_pre_split_mixes_fwd = _load_tile_kernels_symbol(
        "tile_kernels.mhc.pre_split_mixes_kernel", "mhc_pre_split_mixes_fwd"
    )

    def split(
        input_mixes: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        mhc_mult: int,
        mhc_post_mult_value: float,
        mhc_pre_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mhc_mult != 4:
            raise RuntimeError(f"tile_kernels only ships the mhc_mult=4 split kernel, got mhc_mult={mhc_mult}")
        batch_shape = tuple(input_mixes.shape[:-1])
        total_mix = 2 * mhc_mult + mhc_mult * mhc_mult
        tokens = input_mixes.numel() // total_mix
        if tokens % _SPLIT_TOKEN_BLOCK:
            raise RuntimeError(
                f"tile_kernels mHC4 split kernel expects the token count to be a multiple of "
                f"{_SPLIT_TOKEN_BLOCK}, got tokens={tokens}"
            )
        device = input_mixes.device
        flat = input_mixes.reshape(tokens, total_mix).float().contiguous()
        # Keyword arguments throughout: an upstream reorder/rename then fails loudly
        # instead of silently swapping the two float scalars (post_mult vs eps).
        pre = torch.zeros((tokens, mhc_mult), dtype=torch.float32, device=device)
        post = torch.zeros((tokens, mhc_mult), dtype=torch.float32, device=device)
        comb = torch.zeros((tokens, mhc_mult * mhc_mult), dtype=torch.float32, device=device)
        mhc_pre_split_mixes_fwd(
            input_mixes=flat,
            mhc_scale=mhc_scale.reshape(-1).float().contiguous(),
            mhc_base=mhc_base.reshape(-1).float().contiguous(),
            pre_layer_mix=pre,
            post_layer_mix=post,
            comb_res_mix=comb,
            mhc_post_mult_value=float(mhc_post_mult_value),
            mhc_pre_eps=float(mhc_pre_eps),
        )
        return (
            pre.reshape(*batch_shape, mhc_mult, 1),
            post.reshape(*batch_shape, mhc_mult, 1),
            comb.reshape(*batch_shape, mhc_mult, mhc_mult),
        )

    return split


@lru_cache(maxsize=1)
def _load_apply_v41():
    """V4.1-only adapter over the TileKernels pre-apply-mix kernel.

    ``mhc_pre_apply_mix_fwd(x[T, hc, D], mix[T, hc], out[T, D])`` collapses the
    residual branches; this closure allocates ``out`` in bf16 (the model stream
    dtype) and restores the leading batch/sequence dims.
    """

    mhc_pre_apply_mix_fwd = _load_tile_kernels_symbol("tile_kernels.mhc.pre_apply_mix_kernel", "mhc_pre_apply_mix_fwd")

    def apply(x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        if x.dtype is not torch.bfloat16:
            raise RuntimeError(f"TileLang V4.1 HcPre apply requires bf16 activations, got {x.dtype}")
        batch_shape = tuple(x.shape[:-2])
        heads, hidden = x.shape[-2], x.shape[-1]
        tokens = x.numel() // (heads * hidden)
        x3 = x.reshape(tokens, heads, hidden).to(torch.bfloat16).contiguous()
        mix2 = mix.reshape(tokens, heads).float().contiguous()
        # The kernel writes every element per token and does not block the token dim,
        # so an uninitialized ``out`` is fully covered.
        out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=x.device)
        mhc_pre_apply_mix_fwd(x=x3, mix=mix2, o=out)
        return out.reshape(*batch_shape, hidden).to(x.dtype)

    return apply


@lru_cache(maxsize=1)
def _load_split_bwd_v41():
    """V4.1-only adapter over the TileKernels split-mixes backward kernel.

    The kernel takes the forward ``post`` output plus the three upstream
    gradients and writes ``input_mixes_grad`` / ``mhc_scale_grad`` /
    ``mhc_base_grad`` into caller-owned buffers.  The wrapper reduces the
    per-core partial sums itself, so the buffers hold final values.
    """

    mhc_pre_split_mixes_bwd = _load_tile_kernels_symbol(
        "tile_kernels.mhc.pre_split_mixes_kernel", "mhc_pre_split_mixes_bwd"
    )

    def split_bwd(
        pre_grad: torch.Tensor,
        post_grad: torch.Tensor,
        comb_grad: torch.Tensor,
        input_mixes: torch.Tensor,
        post_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        mhc_post_mult_value: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc_mult = comb_grad.shape[-1]
        if hc_mult != 4:
            raise RuntimeError(f"tile_kernels only ships the mhc_mult=4 split kernel, got mhc_mult={hc_mult}")
        batch_shape = tuple(input_mixes.shape[:-1])
        total_mix = 2 * hc_mult + hc_mult * hc_mult
        tokens = input_mixes.numel() // total_mix
        if tokens % _SPLIT_TOKEN_BLOCK:
            raise RuntimeError(
                f"tile_kernels mHC4 split kernel expects the token count to be a multiple of "
                f"{_SPLIT_TOKEN_BLOCK}, got tokens={tokens}"
            )
        device = input_mixes.device
        input_grad = torch.zeros((tokens, total_mix), dtype=torch.float32, device=device)
        scale_grad = torch.zeros((3,), dtype=torch.float32, device=device)
        base_grad = torch.zeros((total_mix,), dtype=torch.float32, device=device)
        mhc_pre_split_mixes_bwd(
            pre_layer_mix_grad=pre_grad.reshape(tokens, hc_mult).float().contiguous(),
            post_layer_mix_grad=post_grad.reshape(tokens, hc_mult).float().contiguous(),
            comb_res_mix_grad=comb_grad.reshape(tokens, hc_mult * hc_mult).float().contiguous(),
            input_mixes=input_mixes.reshape(tokens, total_mix).float().contiguous(),
            post_layer_mix=post_mix.reshape(tokens, hc_mult).float().contiguous(),
            mhc_scale=mhc_scale.reshape(-1).float().contiguous(),
            mhc_base=mhc_base.reshape(-1).float().contiguous(),
            input_mixes_grad=input_grad,
            mhc_scale_grad=scale_grad,
            mhc_base_grad=base_grad,
            mhc_post_mult_value=float(mhc_post_mult_value),
        )
        return input_grad.reshape(*batch_shape, total_mix), scale_grad, base_grad

    return split_bwd


@lru_cache(maxsize=1)
def _load_apply_bwd_v41():
    """V4.1-only adapter over the TileKernels pre-apply-mix backward kernel.

    ``mhc_pre_apply_mix_bwd(o_grad, x, mix, x_grad)`` accumulates ``x_grad``
    in place (bf16) and returns the fp32 ``mix_grad``; this closure allocates a
    zero-initialised ``x_grad`` and restores the model shape.

    ``x_grad`` stays bf16 to match upstream's kernel contract, so the caller's
    addition of the fp32 RMSNorm gradient rounds ``grad_x_direct`` to bf16 first.
    That extra rounding matches the upstream TileKernels backward and is intentional.
    """

    mhc_pre_apply_mix_bwd = _load_tile_kernels_symbol("tile_kernels.mhc.pre_apply_mix_kernel", "mhc_pre_apply_mix_bwd")

    def apply_bwd(o_grad: torch.Tensor, x: torch.Tensor, mix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_shape = tuple(x.shape[:-2])
        heads, hidden = x.shape[-2], x.shape[-1]
        tokens = x.numel() // (heads * hidden)
        x3 = x.reshape(tokens, heads, hidden).to(torch.bfloat16).contiguous()
        mix2 = mix.reshape(tokens, heads).float().contiguous()
        o_grad2 = o_grad.reshape(tokens, hidden).to(torch.bfloat16).contiguous()
        x_grad = torch.zeros((tokens, heads, hidden), dtype=torch.bfloat16, device=x.device)
        mix_grad = mhc_pre_apply_mix_bwd(o_grad=o_grad2, x=x3, mix=mix2, x_grad=x_grad)
        return x_grad.reshape(*batch_shape, heads, hidden), mix_grad.reshape(*batch_shape, heads)

    return apply_bwd


@lru_cache(maxsize=1)
def _load_sinkhorn_v41():
    """V4.1-only adapter over the TileKernels Sinkhorn forward kernel.

    ``mhc_sinkhorn_fwd(comb_res_mix[T, hc, hc], comb_res_mix_out, repeat, eps)``
    normalises every ``hc x hc`` transport matrix; the kernel takes 3-D fp32
    tensors and an out-param, so this closure flattens the batch/sequence dims,
    allocates the output and restores the model shape.
    """

    mhc_sinkhorn_fwd = _load_tile_kernels_symbol("tile_kernels.mhc.sinkhorn_kernel", "mhc_sinkhorn_fwd")

    def sinkhorn(comb: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
        if comb.ndim < 2 or comb.shape[-2:] != (4, 4):
            raise RuntimeError(
                "tile_kernels only ships the mhc_mult=4 sinkhorn kernel with trailing shape (4, 4), "
                f"got shape={tuple(comb.shape)}"
            )
        if repeat <= 0:
            raise ValueError(f"sinkhorn_iters must be positive, got {repeat}")
        batch_shape = tuple(comb.shape[:-2])
        tokens = comb.numel() // (4 * 4)
        # Clone so the kernel input never aliases the pre-Sinkhorn logits saved
        # for backward, even if an upstream kernel later writes its input in place.
        source = comb.reshape(tokens, 4, 4).float().contiguous().clone()
        # The kernel writes every token in full, matching upstream's empty_like allocation.
        out = torch.empty((tokens, 4, 4), dtype=torch.float32, device=comb.device)
        # Keyword arguments throughout: an upstream reorder/rename then fails loudly
        # instead of silently swapping the adjacent repeat/eps scalars.
        mhc_sinkhorn_fwd(comb_res_mix=source, comb_res_mix_out=out, repeat=int(repeat), eps=float(eps))
        return out.reshape(*batch_shape, 4, 4)

    return sinkhorn


@lru_cache(maxsize=1)
def _load_sinkhorn_bwd_v41():
    """V4.1-only adapter over the TileKernels Sinkhorn backward kernel.

    ``mhc_sinkhorn_bwd(grad_output, x, grad_input, repeat, eps)`` takes the
    *pre*-Sinkhorn logits as ``x`` (it re-runs the normalisation itself, exactly
    like the upstream test that feeds the same tensor to both directions) and
    writes the gradient w.r.t. those logits into the ``grad_input`` out-param.
    """

    mhc_sinkhorn_bwd = _load_tile_kernels_symbol("tile_kernels.mhc.sinkhorn_kernel", "mhc_sinkhorn_bwd")

    def sinkhorn_bwd(grad_out: torch.Tensor, x: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
        if x.ndim < 2 or x.shape[-2:] != (4, 4):
            raise RuntimeError(
                "tile_kernels only ships the mhc_mult=4 sinkhorn kernel with trailing shape (4, 4), "
                f"got shape={tuple(x.shape)}"
            )
        if grad_out.shape != x.shape:
            raise ValueError(
                f"mhc_sinkhorn_bwd expects grad_output and x to have the same shape, "
                f"got {tuple(grad_out.shape)} and {tuple(x.shape)}"
            )
        if repeat <= 0:
            raise ValueError(f"sinkhorn_iters must be positive, got {repeat}")
        batch_shape = tuple(x.shape[:-2])
        tokens = x.numel() // (4 * 4)
        grad2d = grad_out.reshape(tokens, 4, 4).float().contiguous()
        x2d = x.reshape(tokens, 4, 4).float().contiguous()
        # The kernel writes every token in full, matching upstream's empty_like allocation.
        grad_input = torch.empty((tokens, 4, 4), dtype=torch.float32, device=x.device)
        # Keyword arguments throughout: an upstream reorder/rename then fails loudly
        # instead of silently swapping the adjacent repeat/eps scalars.
        mhc_sinkhorn_bwd(grad_output=grad2d, x=x2d, grad_input=grad_input, repeat=int(repeat), eps=float(eps))
        return grad_input.reshape(*batch_shape, 4, 4)

    return sinkhorn_bwd


@torch.library.custom_op(
    "torchtitan_npu::tilelang_mhc_pre_v41_fwd",
    mutates_args=(),
    device_types="npu",
)
def tilelang_mhc_pre_v41_fwd_op(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
    norm_eps: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Run TileKernels reduce/RMSNorm, split, Sinkhorn and apply for V4.1.

    ``pre_mix`` collapses the branches (TileKernels apply); the freshly
    computed ``pre`` is returned so the next sub-layer can consume it.
    """

    if x.ndim != 4:
        raise ValueError(f"TileLang V4.1 HcPre expects [B,S,N,D], got {tuple(x.shape)}")
    mixes, reduced_logits, reduced_sqr_sum = _reduce_rmsnorm_v41(x, hc_fn, norm_eps)

    split = _load_split_v41()
    pre, post, comb = split(mixes, hc_scale.float(), hc_base.float(), hc_mult, 2.0, eps)
    # ``mhc_sinkhorn_bwd`` re-runs the normalisation from the *pre*-Sinkhorn
    # logits, so keep them for the backward and only publish the normalised
    # comb to the model.
    sinkhorn_in = comb
    comb = _load_sinkhorn_v41()(sinkhorn_in, sinkhorn_iters, eps)
    layer_input = _load_apply_v41()(x, pre_mix.unsqueeze(-1))
    return (
        layer_input,
        pre.squeeze(-1),
        # Only post is also returned for backward, so its two outputs must not alias.
        post.squeeze(-1).clone(),
        comb,
        sinkhorn_in,
        reduced_logits,
        reduced_sqr_sum,
        mixes,
        post,
    )


@tilelang_mhc_pre_v41_fwd_op.register_fake
def _tilelang_mhc_pre_v41_fwd_fake(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, ...]:
    B, S, N, D = x.shape
    total_mix = 2 * hc_mult + hc_mult * hc_mult
    return (
        torch.empty((B, S, D), dtype=x.dtype, device=x.device),
        torch.empty((B, S, N), dtype=torch.float32, device=x.device),
        torch.empty((B, S, N), dtype=torch.float32, device=x.device),
        torch.empty((B, S, N, N), dtype=torch.float32, device=x.device),
        torch.empty((B, S, N, N), dtype=torch.float32, device=x.device),
        torch.empty((B * S, 1, total_mix), dtype=torch.float32, device=x.device),
        torch.empty((B * S, 1), dtype=torch.float32, device=x.device),
        torch.empty((B, S, total_mix), dtype=torch.float32, device=x.device),
        torch.empty((B, S, N, 1), dtype=torch.float32, device=x.device),
    )


@torch.library.custom_op(
    "torchtitan_npu::tilelang_mhc_pre_v41_bwd",
    mutates_args=(),
    device_types="npu",
)
def tilelang_mhc_pre_v41_bwd_op(
    grad_y: torch.Tensor,
    grad_pre: torch.Tensor,
    grad_post: torch.Tensor,
    grad_comb: torch.Tensor,
    x: torch.Tensor,
    reduced_logits: torch.Tensor,
    reduced_sqr_sum: torch.Tensor,
    mixes: torch.Tensor,
    post: torch.Tensor,
    sinkhorn_in: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix: torch.Tensor,
    eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compile-safe backward for the V4.1 TileKernels HcPre composition.

    ``grad_pre`` flows back from the next sub-layer through the freshly
    computed ``pre`` output; ``grad_y`` additionally yields a gradient for the
    incoming ``pre_mix`` (consumed by the previous sub-layer's ``pre`` output).
    """

    grad_x_direct, grad_pre_mix = _load_apply_bwd_v41()(grad_y, x, pre_mix)
    grad_comb_before_sinkhorn = _load_sinkhorn_bwd_v41()(grad_comb, sinkhorn_in, sinkhorn_iters, eps)
    grad_mixes, grad_scale, grad_base = _load_split_bwd_v41()(
        grad_pre,
        grad_post,
        grad_comb_before_sinkhorn,
        mixes,
        post,
        hc_scale,
        hc_base,
        2.0,
    )

    grad_x_rms, grad_hc_fn = _reduce_rmsnorm_bwd_v41(grad_mixes, x, hc_fn, reduced_logits, reduced_sqr_sum, norm_eps)
    grad_x = (grad_x_direct + grad_x_rms).to(x.dtype)
    return grad_x, grad_pre_mix, grad_hc_fn, grad_scale, grad_base


@tilelang_mhc_pre_v41_bwd_op.register_fake
def _tilelang_mhc_pre_v41_bwd_fake(
    grad_y: torch.Tensor,
    grad_pre: torch.Tensor,
    grad_post: torch.Tensor,
    grad_comb: torch.Tensor,
    x: torch.Tensor,
    reduced_logits: torch.Tensor,
    reduced_sqr_sum: torch.Tensor,
    mixes: torch.Tensor,
    post: torch.Tensor,
    sinkhorn_in: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix: torch.Tensor,
    eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(pre_mix, dtype=torch.float32),
        torch.empty_like(hc_fn, dtype=torch.float32),
        torch.empty_like(hc_scale, dtype=torch.float32),
        torch.empty_like(hc_base, dtype=torch.float32),
    )


def _tilelang_mhc_pre_v41_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    x, pre_mix, hc_fn, hc_scale, hc_base, _hc_mult, sinkhorn_iters, eps, norm_eps = inputs
    saved_outputs = output[4:]
    sinkhorn_in, reduced_logits, reduced_sqr_sum, mixes, post = saved_outputs
    ctx.save_for_backward(
        x, reduced_logits, reduced_sqr_sum, mixes, post, sinkhorn_in, hc_fn, hc_scale, hc_base, pre_mix
    )
    # Avoid allocating zero gradients for the backward-only outputs.
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(*saved_outputs)
    ctx.eps = eps
    ctx.norm_eps = norm_eps
    ctx.sinkhorn_iters = sinkhorn_iters


def _tilelang_mhc_pre_v41_backward(
    ctx: Any,
    grad_y: torch.Tensor | None,
    grad_pre: torch.Tensor | None,
    grad_post: torch.Tensor | None,
    grad_comb: torch.Tensor | None,
    *_saved_output_grads: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    (
        x,
        reduced_logits,
        reduced_sqr_sum,
        mixes,
        post,
        sinkhorn_in,
        hc_fn,
        hc_scale,
        hc_base,
        pre_mix,
    ) = ctx.saved_tensors
    if grad_y is None:
        grad_y = x.new_zeros((*x.shape[:2], x.shape[-1]))
    if grad_pre is None:
        grad_pre = torch.zeros_like(pre_mix)
    if grad_post is None:
        grad_post = torch.zeros_like(pre_mix)
    if grad_comb is None:
        grad_comb = torch.zeros_like(sinkhorn_in)
    grad_x, grad_pre_mix, grad_hc_fn, grad_scale, grad_base = tilelang_mhc_pre_v41_bwd_op(
        grad_y,
        grad_pre,
        grad_post,
        grad_comb,
        x,
        reduced_logits,
        reduced_sqr_sum,
        mixes,
        post,
        sinkhorn_in,
        hc_fn,
        hc_scale,
        hc_base,
        pre_mix,
        ctx.eps,
        ctx.norm_eps,
        ctx.sinkhorn_iters,
    )
    return (
        grad_x,
        grad_pre_mix,
        grad_hc_fn,
        grad_scale,
        grad_base,
        None,
        None,
        None,
        None,
    )


tilelang_mhc_pre_v41_fwd_op.register_autograd(
    _tilelang_mhc_pre_v41_backward,
    setup_context=_tilelang_mhc_pre_v41_setup_context,
)


def tilelang_mhc_pre_v41(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public V4.1 HcPre wrapper returning the model-visible outputs.

    Returns ``(y, pre, post, comb)``: ``y`` collapses the branches with the
    incoming ``pre_mix``; ``pre`` is the freshly computed input mix the next
    sub-layer consumes.
    """

    outputs = tilelang_mhc_pre_v41_fwd_op(
        x,
        pre_mix,
        hc_fn,
        hc_scale,
        hc_base,
        hc_mult,
        sinkhorn_iters,
        eps,
        norm_eps,
    )
    return outputs[0], outputs[1], outputs[2], outputs[3]
