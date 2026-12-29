# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""W8A8 integer matrix multiplication for TorchAO-NPU training wrappers."""

from __future__ import annotations

__all__ = ["to_int8_then_mm"]

from typing import TYPE_CHECKING

import torch
import torch_npu

from torchao_npu.quantization.quant_primitives.int8 import (
    dequantize_int8,
    quantize_int8,
)

if TYPE_CHECKING:
    from torchao_npu.quantization.quant_configs import Int8QuantizeConfig


class _Int8QuantMM(torch.autograd.Function):
    """W8A8 forward with an STE backward over fake-quantized operands."""

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        activation: torch.Tensor,
        weight_t: torch.Tensor,
        activation_config: Int8QuantizeConfig,
        weight_config: Int8QuantizeConfig,
    ) -> torch.Tensor:
        if activation.ndim < 1 or weight_t.ndim != 2:
            raise ValueError("W8A8 expects an input with at least one dimension and a two-dimensional weight")
        if activation.shape[-1] != weight_t.shape[0]:
            raise ValueError(
                f"W8A8 matmul contracting dimensions do not match: {activation.shape[-1]} and {weight_t.shape[0]}"
            )

        activation_q, activation_scale, compute_dtype = quantize_int8(activation, activation_config)
        weight_q, weight_scale, _ = quantize_int8(weight_t, weight_config, compute_dtype=compute_dtype)

        output = torch_npu.npu_quant_matmul(
            activation_q,
            weight_q.transpose(-1, -2),
            weight_scale,
            pertoken_scale=activation_scale,
            output_dtype=compute_dtype,
        )

        # The STE uses quantize/dequantize operands in the GEMM compute dtype.
        # Keep the integer codes and per-row scales between forward and backward.
        ctx.save_for_backward(activation_q, activation_scale, weight_q, weight_scale)
        ctx.compute_dtype = compute_dtype
        ctx.activation_shape = activation.shape
        ctx.activation_dtype = activation.dtype
        ctx.weight_dtype = weight_t.dtype
        return output.reshape(*activation.shape[:-1], weight_t.shape[-1]).to(activation.dtype)

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad_output: torch.Tensor):
        activation_q, activation_scale, weight_q, weight_scale = ctx.saved_tensors
        grad_output = grad_output.reshape(-1, grad_output.shape[-1]).to(ctx.compute_dtype)
        weight = dequantize_int8(weight_q, weight_scale, ctx.compute_dtype)
        grad_activation = grad_output.matmul(weight).reshape(ctx.activation_shape)
        activation = dequantize_int8(activation_q, activation_scale, ctx.compute_dtype)
        grad_weight_t = activation.t().matmul(grad_output)
        return (
            grad_activation.to(ctx.activation_dtype),
            grad_weight_t.to(ctx.weight_dtype),
            None,
            None,
        )


def to_int8_then_mm(
    activation: torch.Tensor,
    weight_t: torch.Tensor,
    activation_config: Int8QuantizeConfig,
    weight_config: Int8QuantizeConfig,
) -> torch.Tensor:
    """Compute W8A8 matmul with BF16/FP16 operands. FP32 input uses BF16 compute and returns FP32."""

    return _Int8QuantMM.apply(activation, weight_t, activation_config, weight_config)
