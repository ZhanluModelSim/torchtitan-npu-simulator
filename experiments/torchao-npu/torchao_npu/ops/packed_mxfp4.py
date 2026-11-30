# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Restore validated frozen MXFP4 expert rows as contiguous BF16 pairs."""

from typing import cast

import torch
import triton
import triton.language as tl

# Keep vector address arithmetic within signed 32-bit indices.
_MAX_PACKED_BYTES_PER_LAUNCH = 1 << 28


@triton.jit
def _bf16_bits(code, scale_shift):
    magnitude = code & 7
    base_bits = tl.where(magnitude == 1, 0x3F00, 0x3F00 + (magnitude << 6))
    absolute_bits = tl.where(magnitude == 0, 0, base_bits + scale_shift)
    return absolute_bits | ((code & 8) << 12)


@triton.jit
def _unpack_pairs(packed, scales, output_words, num_bytes, groups: tl.constexpr):
    tile_count = tl.cdiv(num_bytes, groups * 16)
    for tile in tl.range(tl.program_id(0), tile_count, tl.num_programs(0)):
        scale_index = tile * groups + tl.arange(0, groups)
        byte_index = tl.expand_dims(scale_index, 1) * 16 + tl.expand_dims(tl.arange(0, 16), 0)
        byte = tl.load(packed + byte_index, mask=byte_index < num_bytes, other=0).to(tl.int32)
        exponent = tl.load(scales + scale_index, mask=scale_index * 16 < num_bytes, other=127).to(tl.int32)
        shift = ((exponent - 127) << 7)[:, None]
        low = _bf16_bits(byte & 15, shift)
        high = _bf16_bits(byte >> 4, shift)
        tl.store(output_words + byte_index, low | (high << 16), mask=byte_index < num_bytes)


def unpack_validated_expert_rows(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode contiguous E2M1 bytes and per-32 E8M0 exponents validated in [2, 252]."""
    shape = (*packed.shape[:-1], packed.size(-1) * 2)
    output = torch.empty(shape, device=packed.device, dtype=torch.bfloat16)
    count = packed.numel()
    if count:
        groups = 256
        cores = triton.runtime.driver.active.utils.get_aivector_core_num()
        raw = packed.view(torch.uint8).view(-1)
        scale_bytes = scales.view(-1)
        words = output.view(torch.int32).view(-1)
        for start in range(0, count, _MAX_PACKED_BYTES_PER_LAUNCH):
            length = min(_MAX_PACKED_BYTES_PER_LAUNCH, count - start)
            grid = (min(cores, triton.cdiv(length, groups * 16)),)
            scale_start = start // 16
            # Triton specializes the Python integer to a constexpr at launch.
            _unpack_pairs[grid](
                raw[start:], scale_bytes[scale_start:], words[start:], length, cast("tl.constexpr", groups)
            )
    return output
