# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bounded PyTorch decoding of frozen MXFP4 bytes and E8M0 scales."""

import os

import torch
import torch.nn.functional as F


def _decode_with_torchao(rows, scales, output, chunk_rows):
    from torchao_npu.quantization.quant_primitives.mx import mxfp4_dequantize

    decoded = output.reshape(rows.shape[0], output.shape[-1])
    for start in range(0, rows.shape[0], chunk_rows):
        end = start + chunk_rows
        raw = rows[start:end]
        scale = scales[start:end]
        if scale.size(-1) % 2:
            scale = F.pad(scale, (0, 1), value=127)
        target = decoded[start:end]
        target.copy_(mxfp4_dequantize(raw, scale.unflatten(-1, (-1, 2)), -1, 32, target.shape, target.dtype))
    return output


@torch.no_grad()
def dequantize_packed_expert(packed, scale, *, chunk_rows=1024, validate_scales=True):
    """Decode original packed bytes into a fresh BF16 layer, including signed zero."""
    # Scale bytes 2..252 preserve the BF16 normal range. Skip this check only after loading.
    if chunk_rows <= 0 or packed.ndim < 2 or packed.shape[-1] % 16:
        raise ValueError("Packed expert rows must be block aligned with positive chunk_rows")
    if packed.dtype not in (torch.int8, torch.uint8) or scale.dtype != torch.uint8:
        raise ValueError("Packed experts require original int8/uint8 bytes and uint8 E8M0 scales")
    if scale.shape != (*packed.shape[:-1], packed.shape[-1] // 16) or scale.device != packed.device:
        raise ValueError("Packed weights and scales must have matching block shapes and device")
    if not packed.is_contiguous() or not scale.is_contiguous():
        raise ValueError("Packed weights and scales must be contiguous")
    if validate_scales and bool(((scale < 2) | (scale > 252)).any()):
        raise ValueError("E8M0 scale bytes must lie in the verified range 2..252")
    decoder = os.getenv("TORCHTITAN_NPU_PACKED_EXPERT_DECODER", "eager")
    if decoder == "triton" and packed.device.type == "npu":
        from torchao_npu.ops.packed_mxfp4 import unpack_validated_expert_rows

        return unpack_validated_expert_rows(packed, scale)
    rows = packed.view(torch.uint8).reshape(-1, packed.shape[-1])
    scales = scale.reshape(-1, scale.shape[-1])
    output = torch.empty((*packed.shape[:-1], packed.shape[-1] * 2), device=packed.device, dtype=torch.bfloat16)
    if decoder == "torchao":
        return _decode_with_torchao(rows, scales, output, chunk_rows)
    if decoder not in ("eager", "triton"):
        raise ValueError(f"Unsupported packed expert decoder {decoder!r}")
    target = output.view(torch.int16).reshape(-1, output.shape[-1])
    for start in range(0, rows.shape[0], chunk_rows):
        end = start + chunk_rows
        data = rows[start:end].to(torch.int32)
        codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
        shift = (scales[start:end].to(torch.int32) - 127).repeat_interleave(32, dim=-1) << 7
        code = codes & 7
        # E2M1 positive codes 2..7 map to evenly spaced BF16 bit patterns.
        magnitude = torch.where(code == 1, 0x3F00, 0x3F00 + (code << 6))
        magnitude = torch.where(code == 0, 0, magnitude + shift)
        bits = magnitude | ((codes >> 3) << 15)
        target[start:end].copy_(bits.to(torch.int16))
    return output
