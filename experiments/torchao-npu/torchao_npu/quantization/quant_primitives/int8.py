# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""INT8 activation and weight quantization primitives for W8A8 training."""

from __future__ import annotations

__all__ = ["dequantize_int8", "quantize_int8"]

from typing import TYPE_CHECKING

import torch
import torch_npu

if TYPE_CHECKING:
    from torchao_npu.quantization.quant_configs import Int8QuantizeConfig


def quantize_int8(
    tensor: torch.Tensor,
    config: Int8QuantizeConfig,
    *,
    compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.dtype]:
    """Dynamically quantize each activation row or weight output channel.

    Activations use ``quant_mode='pertoken'`` and are flattened to token rows.
    Weight configs use ``quant_mode='perchannel'``.  The weight is transposed
    from ``[K, N]`` to ``[N, K]`` and quantized as per-token rows, which gives
    one scale per output channel while using the same NPU primitive.
    """
    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"W8A8 expects BF16, FP16 or FP32 operands, got {tensor.dtype}")

    if compute_dtype is None:
        compute_dtype = torch.bfloat16 if tensor.dtype == torch.float32 else tensor.dtype
    if compute_dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"INT8 quantization expects BF16 or FP16 compute, got {compute_dtype}")

    if config.quant_mode == "pertoken":
        if tensor.ndim < 1:
            raise ValueError("INT8 activation quantization expects at least one dimension")
        rows = tensor.to(compute_dtype).reshape(-1, tensor.shape[-1])
    elif config.quant_mode == "perchannel":
        if tensor.ndim != 2:
            raise ValueError("INT8 weight quantization expects a two-dimensional weight")
        rows = tensor.to(compute_dtype).t().contiguous()
    else:
        raise ValueError(f"Unsupported INT8 quantization mode {config.quant_mode!r}")

    codes, scale = torch_npu.npu_dynamic_quant(rows, dst_type=torch.int8, quant_mode="pertoken")
    return codes, scale.float(), compute_dtype


def dequantize_int8(
    codes: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize row-major INT8 codes using one scale per row."""

    if codes.ndim != 2 or scale.ndim != 1 or codes.shape[0] != scale.shape[0]:
        raise ValueError("INT8 dequantization expects row-major codes and one scale per row")
    if dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"INT8 dequantization expects BF16 or FP16 output, got {dtype}")

    # AntiQuant keeps low-precision rounding explicit under Inductor and scales the last axis.
    scale_dtype = torch.bfloat16 if dtype is torch.bfloat16 else torch.float32
    transposed = torch_npu.npu_anti_quant(
        codes.transpose(-1, -2).contiguous(),
        scale.to(scale_dtype),
        dst_dtype=dtype,
    )
    return transposed.transpose(-1, -2).contiguous()
