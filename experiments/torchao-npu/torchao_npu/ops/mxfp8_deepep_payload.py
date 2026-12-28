# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Encode and decode MXFP8 payloads for the CANN DeepEP wire layout."""

from __future__ import annotations

__all__ = ["DequantizeGradient", "dequantize_if_mxfp8", "quantize_payload", "wire_tensor"]

from typing import TYPE_CHECKING

import torch

from torchao_npu.ops.mxfp8_wire import _mxfp8_dequantize_or_empty, _mxfp8_quantize_or_empty
from torchao_npu.quantized_tensors.mx_tensor import MXTensor

if TYPE_CHECKING:
    from torchao_npu.quantization.quant_configs import MXQuantizeConfig


def quantize_payload(activation: torch.Tensor, config: MXQuantizeConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Use Standard's quantizer, then adapt its scale layout to CANN's ABI."""
    if activation.ndim != 2 or activation.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("MXFP8 DeepEP expects a 2D BF16/FP16/FP32 activation")
    # CANN infers the number of MX scales from hidden / 32; there is no block-size argument.
    if config.block_size != 32 or config.elem_dtype is not torch.float8_e4m3fn:
        raise ValueError("MXFP8 DeepEP requires E4M3 and block_size=32 for ElasticBuffer's MX scale layout")
    scale_alg = config.scale_alg
    if scale_alg is None:  # MXQuantizeConfig.__post_init__ always resolves it.
        raise ValueError("MXFP8 DeepEP requires a resolved MX scale algorithm")
    qdata, scale = _mxfp8_quantize_or_empty(
        activation, config.block_size, config.round_mode, scale_alg, config.dst_type_max
    )
    # A byte view preserves E8M0 bits. CANN's C++ adapter tags uint8 scales as ACL_FLOAT8_E8M0.
    # Explicit dimensions also work for zero rows; reshape(0, -1) would be ambiguous.
    return qdata, scale.view(torch.uint8).reshape(scale.shape[0], scale.shape[1] * 2)


def wire_tensor(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    config: MXQuantizeConfig,
    requires_grad: bool,
) -> MXTensor:
    # ElasticBuffer returns expert-major rows for BOTH payloads, so no local reroute is needed.
    if qdata.ndim != 2 or scale.ndim != 2:
        raise ValueError("DeepEP MXFP8 payloads must be rank-2 qdata and scale tensors")
    if qdata.shape[0] != scale.shape[0]:
        raise ValueError(
            f"DeepEP MXFP8 payload row mismatch: qdata has {qdata.shape[0]} rows, scale has {scale.shape[0]} rows"
        )
    if scale.shape[1] % 2 != 0:
        raise ValueError(f"DeepEP MXFP8 packed scale width must be even, got {scale.shape[1]}")
    scale = scale.reshape(scale.shape[0], scale.shape[1] // 2, 2)
    return MXTensor(qdata, scale, dtype, -1, config, requires_grad=requires_grad)


def dequantize_if_mxfp8(tensor: torch.Tensor, block_size: int | None = None) -> torch.Tensor:
    # AOTAutograd functionalizes wrapper-subclass gradients.  The outer object
    # is then a FunctionalTensor and does not expose MXTensor's qdata/scale
    # attributes; unwrap it before inspecting the wire payload.
    from torch._subclasses.functional_tensor import FunctionalTensor, mb_unwrap_functional_tensor

    if isinstance(tensor, FunctionalTensor):
        tensor = mb_unwrap_functional_tensor(tensor)
    if not isinstance(tensor, MXTensor):
        return tensor
    if block_size is None:
        block_size = tensor.quant_config.block_size
    # Use the same qdata/scale ABI for fake and real tensors.
    return _mxfp8_dequantize_or_empty(tensor.qdata, tensor.scale, block_size, tensor.dtype)


# Let AOTAutograd inspect the actual gradient. Dynamo can otherwise specialize
# the backward to the forward MXTensor and read qdata on a dense expert gradient.
torch.compiler.allow_in_graph(dequantize_if_mxfp8)


class DequantizeGradient(torch.autograd.Function):
    """Let ordinary autograd consume a gradient returned as an MXTensor."""

    @staticmethod
    def forward(ctx, tensor):  # pyrefly: ignore [bad-override]
        return tensor

    @staticmethod
    def backward(ctx, grad_output):  # pyrefly: ignore [bad-override]
        # This boundary changes representation only; MulBackward owns both
        # the expert-output gradient and the routing-score gradient.
        return dequantize_if_mxfp8(grad_output)
