# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""KV cache fake quantization with BF16 group scales."""

import cann_ops_transformer  # noqa: F401  # register torch.ops.cann_ops_transformer
import torch

from torchao_npu.quantization.quant_primitives.mx_bf16 import dequantize_mx_bf16, kv_cache_layout

# kv_compress_epilog encodes whole spans of this many elements in modes 3/4; the decoder alone
# reads any width the group size divides.
_MXFP_TAIL_DIM_ALIGN = 128


class _MXBF16FakeQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv, quant_group_size, quant_mode):  # pyrefly: ignore [bad-override]
        if kv.dtype != torch.bfloat16 or kv.ndim < 2:
            raise ValueError("KV cache quantization requires BF16 input with shape [..., head_dim]")
        head_dim = kv.shape[-1]
        if head_dim % _MXFP_TAIL_DIM_ALIGN:
            raise ValueError(
                f"{quant_mode} requires the KV head_dim to be a multiple of {_MXFP_TAIL_DIM_ALIGN}, got {head_dim}"
            )
        _, _, _, cache_width = kv_cache_layout(head_dim, quant_mode, quant_group_size)
        rows = kv.reshape(-1, head_dim).contiguous()
        cache_dtype = torch.float8_e4m3fn if quant_mode == "nope_rope_fp8_bf16" else torch.uint8
        cache = torch.zeros((rows.shape[0], cache_width), dtype=cache_dtype, device=kv.device)
        slots = torch.arange(rows.shape[0], dtype=torch.int32, device=kv.device)
        torch.ops.cann_ops_transformer.kv_compress_epilog.default(
            cache,
            rows,
            slots,
            quant_group_size=quant_group_size,
            quant_mode=quant_mode,
            round_scale=True,
        )
        return dequantize_mx_bf16(
            cache,
            d=head_dim,
            quant_mode=quant_mode,
            group_size=quant_group_size,
            output_dtype=kv.dtype,
        ).reshape_as(kv)

    @staticmethod
    def backward(ctx, grad_output):  # pyrefly: ignore [bad-override]
        return grad_output, None, None


def fake_quantize_mx_bf16(
    kv: torch.Tensor,
    *,
    quant_group_size: int = 16,
    quant_mode: str = "nope_rope_fp4_bf16",
) -> torch.Tensor:
    """Quantize/dequantize KV, preserving its shape/dtype with an identity STE.

    ``quant_mode`` is forwarded to ``cann_ops_transformer.kv_compress_epilog``:
    ``nope_rope_fp8_bf16`` (MXFP8, ``quant_group_size=32``) or ``nope_rope_fp4_bf16``
    (packed MXFP4, ``quant_group_size`` 16 or 32).  Both encode whole 128-element spans, so the
    last dimension of ``kv`` must be a multiple of 128; ``dequantize_mx_bf16`` alone decodes
    narrower caches.
    """
    if quant_mode not in ("nope_rope_fp4_bf16", "nope_rope_fp8_bf16"):
        raise ValueError(f"unsupported KV quantization mode: {quant_mode}")
    return _MXBF16FakeQuantize.apply(kv, quant_group_size, quant_mode)
