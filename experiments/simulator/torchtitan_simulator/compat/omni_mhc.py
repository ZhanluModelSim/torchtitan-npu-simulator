# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this tree.

"""Omni mHC pre boundary for Meta capture, with a small CPU reference.

Omni has a learned RMS gain, three independent biases and unclamped
row/column Sinkhorn in [destination, source] order. Retain the input
streams, small gates, matrix logits and inverse RMS. Rebuild normalized
rows inside backward instead of saving a second full-width activation.
"""

import torch
from torch.nn import functional as F

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)


def fused_pre(self, stream):
    # FSDP can pack the narrow projection into a flat parameter.
    weight = self.proj.weight.view(self.proj.out_features, self.proj.in_features)
    if self.proj.mm_dtype is not None:
        weight = weight.to(self.proj.mm_dtype)
    return omni_mhc_pre(
        stream,
        self.norm.weight,
        weight,
        self.pre_b.float(),
        self.post_b.float(),
        self.res_b.float(),
        self.norm.eps,
        self.cfg.sinkhorn_iters,
    )[:3]


def _normalize(logits, iterations):
    matrix = logits.exp()
    steps = []
    for _ in range(iterations):
        for axis in (-1, -2):
            total = matrix.sum(axis, keepdim=True)
            matrix = matrix / total
            steps.append((matrix, total, axis))
    return matrix, steps


@torch.library.custom_op("virt::omni_mhc_pre", mutates_args=(), device_types="cpu")
def omni_mhc_pre(
    stream: torch.Tensor,
    gain: torch.Tensor,
    weight: torch.Tensor,
    pre_bias: torch.Tensor,
    post_bias: torch.Tensor,
    res_bias: torch.Tensor,
    eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = stream.size(-2)
    x = stream.flatten(2).float()
    inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    normalized = (x * inv * gain.float()).to(stream.dtype)
    dyn = F.linear(normalized.to(weight.dtype), weight).float()
    pre = torch.sigmoid(pre_bias + dyn[..., :n])
    post = 2 * torch.sigmoid(post_bias + dyn[..., n : 2 * n])
    logits = res_bias + dyn[..., 2 * n :].unflatten(-1, (n, n))
    matrix, _ = _normalize(logits, iterations)
    collapsed = torch.einsum("btn,btnd->btd", pre.to(stream.dtype), stream)
    return collapsed, post, matrix, pre, logits, inv


@omni_mhc_pre.register_fake
def _pre_meta(stream, gain, weight, pre_bias, post_bias, res_bias, eps, iterations):
    b, t, n, d = stream.shape
    if min(b, t, n, d) <= 0 or eps <= 0 or iterations <= 0:
        raise ValueError("Omni mHC requires positive geometry, epsilon and Sinkhorn iterations")
    if gain.shape != (n * d,) or weight.shape != (n * (n + 2), n * d):
        raise ValueError("Omni mHC gain and projection must cover the flattened stream width")
    if pre_bias.shape != (n,) or post_bias.shape != (n,) or res_bias.shape != (n, n):
        raise ValueError("Omni mHC bias shapes must match the stream count")
    return (
        stream.new_empty((b, t, d)),
        post_bias.new_empty((b, t, n)),
        res_bias.new_empty((b, t, n, n)),
        pre_bias.new_empty((b, t, n)),
        res_bias.new_empty((b, t, n, n)),
        pre_bias.new_empty((b, t, 1)),
    )


@torch.library.custom_op("virt::omni_mhc_pre_backward", mutates_args=(), device_types="cpu")
def omni_mhc_pre_backward(
    stream: torch.Tensor,
    gain: torch.Tensor,
    weight: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    logits: torch.Tensor,
    inv: torch.Tensor,
    dy: torch.Tensor,
    dpost: torch.Tensor,
    dmatrix: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, steps = _normalize(logits, iterations)
    grad = dmatrix
    for matrix, total, axis in reversed(steps):
        grad = grad / total - (grad * matrix).sum(axis, keepdim=True) / total
    dlogits = grad * logits.exp()
    da = torch.einsum("btd,btnd->btn", dy, stream).float() * pre * (1 - pre)
    db = dpost * post * (1 - post * 0.5)
    dz = torch.cat((da, db, dlogits.flatten(2)), -1).to(weight.dtype)
    xhat = stream.flatten(2).float() * inv
    normed = (xhat * gain.float()).to(stream.dtype).to(weight.dtype)
    dw = dz.flatten(0, 1).T @ normed.flatten(0, 1)
    dnorm = (dz @ weight).to(stream.dtype).float()
    dgain = (dnorm * xhat).sum((0, 1)).to(gain.dtype)
    dxhat = dnorm * gain.float()
    dx = (dxhat - xhat * (dxhat * xhat).mean(-1, keepdim=True)) * inv
    direct = pre.to(stream.dtype).unsqueeze(-1) * dy.unsqueeze(-2)
    return (
        direct + dx.view_as(stream).to(stream.dtype),
        dgain,
        dw,
        da.sum((0, 1)),
        db.sum((0, 1)),
        dlogits.sum((0, 1)),
    )


@omni_mhc_pre_backward.register_fake
def _grad_meta(stream, gain, weight, pre, post, logits, inv, dy, dpost, dmatrix, iterations):
    if dy.shape != (*stream.shape[:2], stream.size(-1)) or dpost.shape != post.shape or dmatrix.shape != logits.shape:
        raise ValueError("Omni mHC upstream gradients must match collapsed rows and routing gates")
    return (
        torch.empty_like(stream),
        torch.empty_like(gain),
        torch.empty_like(weight),
        pre.new_empty(pre.shape[2:]),
        post.new_empty(post.shape[2:]),
        logits.new_empty(logits.shape[2:]),
    )


def _setup(ctx, inputs, output):
    _, post, _, pre, logits, inv = output
    ctx.mark_non_differentiable(pre, logits, inv)
    ctx.save_for_backward(*inputs[:3], pre, post, logits, inv)
    ctx.iterations = inputs[-1]


def _backward(ctx, dy, dpost, dmatrix, *_):
    grads = omni_mhc_pre_backward(*ctx.saved_tensors, dy, dpost, dmatrix, ctx.iterations)
    return *grads, None, None


omni_mhc_pre.register_autograd(_backward, setup_context=_setup)

_TOKEN = ("batch", "sequence")
_SOURCE = ("source_stream",)
_TARGET = ("target_stream",)
_MATRIX = (*_TARGET, *_SOURCE)
_INPUTS = (
    ("stream", TensorMeaning("stream", (*_TOKEN, *_SOURCE, "feature"))),
    ("gain", TensorMeaning("norm_gain", ("channel",))),
    ("weight", TensorMeaning("projection", ("mix_output", "channel"))),
    ("pre_bias", TensorMeaning("pre_bias", _SOURCE)),
    ("post_bias", TensorMeaning("post_bias", _TARGET)),
    ("res_bias", TensorMeaning("res_bias", _MATRIX)),
)
_OUTPUTS = (
    TensorMeaning("collapsed", (*_TOKEN, "feature")),
    TensorMeaning("post_gate", (*_TOKEN, *_TARGET)),
    TensorMeaning("mix_matrix", (*_TOKEN, *_MATRIX)),
    TensorMeaning("pre_gate", (*_TOKEN, *_SOURCE)),
    TensorMeaning("matrix_logits", (*_TOKEN, *_MATRIX)),
    TensorMeaning("inverse_rms", (*_TOKEN, None)),
)
register_tensor_semantics(str(omni_mhc_pre._opoverload), OperatorTensorSemantics(_INPUTS, _OUTPUTS))
register_tensor_semantics(
    str(omni_mhc_pre_backward._opoverload),
    OperatorTensorSemantics(
        (
            *_INPUTS[:3],
            ("pre", _OUTPUTS[3]),
            ("post", _OUTPUTS[1]),
            ("logits", _OUTPUTS[4]),
            ("inv", _OUTPUTS[5]),
            ("dy", TensorMeaning("collapsed_gradient", _OUTPUTS[0].axes)),
            ("dpost", TensorMeaning("post_gate_gradient", _OUTPUTS[1].axes)),
            ("dmatrix", TensorMeaning("mix_matrix_gradient", _OUTPUTS[2].axes)),
        ),
        tuple(TensorMeaning(f"{item.role}_gradient", item.axes) for _, item in _INPUTS),
    ),
)
