# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Meta boundaries for exp followed by alternating row/column normalization."""

import torch

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)


@torch.library.custom_op("virt::mhc_sinkhorn_unclamped", mutates_args=())
def mhc_sinkhorn_unclamped(w: torch.Tensor, n_iters: int) -> torch.Tensor:
    raise RuntimeError("Unclamped Sinkhorn is a Meta capture boundary")


@mhc_sinkhorn_unclamped.register_fake
def _forward(w, n_iters):
    if w.ndim < 2 or w.shape[-1] != w.shape[-2] or w.shape[-1] <= 0 or n_iters <= 0:
        raise ValueError("Expected square mix matrices and positive Sinkhorn iteration count")
    if w.dtype != torch.float32:
        raise ValueError("Unclamped Sinkhorn requires FP32 logits")
    return torch.empty_like(w)


@torch.library.custom_op("virt::mhc_sinkhorn_unclamped_backward", mutates_args=())
def mhc_sinkhorn_unclamped_backward(w: torch.Tensor, dy: torch.Tensor, n_iters: int) -> torch.Tensor:
    raise RuntimeError("Unclamped Sinkhorn backward is a Meta capture boundary")


@mhc_sinkhorn_unclamped_backward.register_fake
def _gradient(w, dy, n_iters):
    if w.shape != dy.shape or w.dtype != dy.dtype:
        raise ValueError("Sinkhorn upstream gradient must match logits")
    return _forward(w, n_iters)


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])
    ctx.n_iters = inputs[1]


def _backward(ctx, dy):
    (w,) = ctx.saved_tensors
    return mhc_sinkhorn_unclamped_backward(w, dy, ctx.n_iters), None


mhc_sinkhorn_unclamped.register_autograd(_backward, setup_context=_setup)
_AXES = ("branch_row", "branch_col")
_MATRIX = TensorMeaning("mix_matrix", _AXES, unknown_leading_axes=True)
_OUTPUT = TensorMeaning("normalized_mix", _AXES, unknown_leading_axes=True)
_DY = TensorMeaning("output_gradient", _AXES, unknown_leading_axes=True)
_DW = TensorMeaning("mix_matrix_gradient", _AXES, unknown_leading_axes=True)
register_tensor_semantics(
    str(mhc_sinkhorn_unclamped._opoverload), OperatorTensorSemantics((("w", _MATRIX),), (_OUTPUT,))
)
register_tensor_semantics(
    str(mhc_sinkhorn_unclamped_backward._opoverload), OperatorTensorSemantics((("w", _MATRIX), ("dy", _DY)), (_DW,))
)
