# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from functools import cache
from pathlib import Path
from types import ModuleType
from typing import cast

import torch

from torchao_npu.quantization.quant_primitives.hif4 import quantize_hifloat4


@cache
def _native() -> ModuleType:
    from cann_ops_nn.op_builder import OpBuilder  # pyrefly: ignore [missing-import]

    class HiF4Builder(OpBuilder):
        def sources(self) -> list[str]:  # pyrefly: ignore [bad-override]
            return [str(Path(__file__).resolve().with_name("hif4_matmul.cpp"))]

        def schema(self) -> list[str]:  # pyrefly: ignore [bad-override]
            return []

        def register_meta(self):
            pass

    return cast("ModuleType", HiF4Builder("torchao_npu_hif4_matmul").load(verbose=False))


def _product(x, w, ax, aw, offsets=None):
    """Compute X @ W.T, with W stored as [..., N, K]."""
    if x.size(-1) != w.size(-1):
        raise ValueError("HiF4 contraction dimensions differ")
    shape = (*x.shape[:-1], w.size(-2))
    if not x.numel() or not w.numel():
        return x.new_zeros(shape)
    a, sa = quantize_hifloat4(x, ax)
    b, sb = quantize_hifloat4(w, aw)
    out = x.new_empty(shape, dtype=torch.float16 if x.dtype == torch.float16 else torch.bfloat16)
    if offsets is None:
        _native().mm(a, b, sa, sb, out)
    else:
        _native().gmm(a, b.mT, sa, sb.transpose(-3, -2), offsets.long(), 0, out)
    return out.to(x.dtype)


def _expert_weight_grad(dy, x, offsets, ax, aw):
    # Split-K packs along features and groups scales by token within each expert.
    if not x.numel() or not dy.numel():
        return x.new_zeros((offsets.numel(), dy.size(-1), x.size(-1)))
    a, sa = quantize_hifloat4(dy, ax, offsets=offsets)
    b, sb = quantize_hifloat4(x, aw, offsets=offsets)
    out = x.new_empty(
        (offsets.numel(), a.size(-1) * 2, b.size(-1) * 2),
        dtype=torch.float16 if x.dtype == torch.float16 else torch.bfloat16,
    )
    _native().gmm(a.mT, b, sa.transpose(-3, -2), sb, offsets.long(), 2, out)
    return out[:, : dy.size(-1), : x.size(-1)]


class _HiF4Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, offsets, ax, aw):  # pyrefly: ignore [bad-override]
        # dX and dW reduce over different axes, so backward needs the unpacked inputs.
        ctx.save_for_backward(x, w, offsets)
        ctx.ax, ctx.aw = ax, aw
        return _product(x, w, ax, aw, offsets)

    @staticmethod
    def backward(ctx, dy):  # pyrefly: ignore [bad-override]
        x, w, offsets = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = _product(dy, w.mT, ctx.ax, ctx.aw, offsets).to(x.dtype)
        if ctx.needs_input_grad[1]:
            if offsets is None:
                dw = _product(dy.mT, x.mT, ctx.ax, ctx.aw)
            else:
                dw = _expert_weight_grad(dy, x, offsets, ctx.ax, ctx.aw)
            dw = dw.to(w.dtype)
        return dx, dw, None, None, None


def _hif4_matmul_impl(x, w, activation_config, weight_config, *, offsets=None):
    """Convert the right operand from [..., K, N] to the kernel's [..., N, K] layout."""
    matrix = x.reshape(x.shape[:-1].numel(), x.size(-1)) if w.ndim == 2 else x
    result = _HiF4Matmul.apply(matrix, w.mT, offsets, activation_config.scale_alg, weight_config.scale_alg)
    return result.reshape(*x.shape[:-1], w.size(-1)) if w.ndim == 2 else result


def to_hif4_then_mm(x, w, activation_config, weight_config):
    if w.ndim != 2:
        raise ValueError("HiF4 mm requires a 2D right operand")
    return _hif4_matmul_impl(x, w, activation_config, weight_config)


def to_hif4_then_bmm(x, w, activation_config, weight_config):
    if x.ndim != 3 or w.ndim != 3 or x.size(0) != w.size(0):
        raise ValueError("HiF4 bmm requires equally batched 3D operands")
    return _hif4_matmul_impl(x, w, activation_config, weight_config)


def to_hif4_then_grouped_mm(x, w, group_list, activation_config, weight_config):
    """Compute grouped x @ w with cumulative row offsets for the experts."""
    if x.ndim != 2 or w.ndim != 3 or group_list.ndim != 1 or group_list.numel() != w.size(0):
        raise ValueError("HiF4 grouped MM expects [M,K], [E,K,N] and E cumulative offsets")
    if group_list.dtype not in (torch.int32, torch.int64) or group_list.device != x.device:
        raise ValueError("HiF4 requires integer offsets on the input device")
    offsets = group_list.int().contiguous()
    return _hif4_matmul_impl(x, w, activation_config, weight_config, offsets=offsets)


def to_hif4_then_matmul(x, w, activation_config, weight_config):
    """Compute x @ w with matmul broadcasting and w in [..., K, N] layout."""
    if x.ndim < 1 or w.ndim < 2:
        raise ValueError("HiF4 matmul requires a vector or higher-rank input and a matrix or batched weight")
    if w.ndim == 2:
        return _hif4_matmul_impl(x, w, activation_config, weight_config)
    vector = x.ndim == 1
    if vector:
        x = x.unsqueeze(0)
    batch = torch.broadcast_shapes(x.shape[:-2], w.shape[:-2])
    x = x.expand(*batch, *x.shape[-2:]).flatten(0, -3)
    w = w.expand(*batch, *w.shape[-2:]).flatten(0, -3)
    result = _hif4_matmul_impl(x, w, activation_config, weight_config)
    result = result.reshape(*batch, x.size(-2), w.size(-1))
    return result.squeeze(-2) if vector else result
