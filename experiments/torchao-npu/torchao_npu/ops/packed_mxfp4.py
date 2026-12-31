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
def _unpack_tile(packed, scales, output_words, num_bytes, scale_index):
    byte_index = tl.expand_dims(scale_index, 1) * 16 + tl.expand_dims(tl.arange(0, 16), 0)
    byte = tl.load(packed + byte_index, mask=byte_index < num_bytes, other=0).to(tl.int32)
    exponent = tl.load(scales + scale_index, mask=scale_index * 16 < num_bytes, other=127).to(tl.int32)
    shift = ((exponent - 127) << 7)[:, None]
    low = _bf16_bits(byte & 15, shift)
    high = _bf16_bits(byte >> 4, shift)
    tl.store(output_words + byte_index, low | (high << 16), mask=byte_index < num_bytes)


@triton.jit
def _unpack_pairs(packed, scales, output_words, num_bytes, groups: tl.constexpr):
    tile_count = tl.cdiv(num_bytes, groups * 16)
    for tile in tl.range(tl.program_id(0), tile_count, tl.num_programs(0)):
        scale_index = tile * groups + tl.arange(0, groups)
        _unpack_tile(packed, scales, output_words, num_bytes, scale_index)


@triton.jit
def _unpack_active_expert_pairs(
    packed,
    scales,
    output_words,
    offsets,
    expert_offset,
    num_experts,
    bytes_per_expert,
    scales_per_expert,
    groups: tl.constexpr,
):
    tiles_per_expert = tl.cdiv(bytes_per_expert, groups * 16)
    for task in tl.range(tl.program_id(0), num_experts * tiles_per_expert, tl.num_programs(0)):
        local_expert = task // tiles_per_expert
        global_expert = expert_offset + local_expert
        tile = task % tiles_per_expert
        end = tl.load(offsets + global_expert)
        # A masked scalar load on Ascend can still read before the offsets buffer.
        start = tl.zeros((), dtype=end.dtype)
        if global_expert > 0:
            start = tl.load(offsets + (global_expert - 1))
        if end > start:
            # A single expert can exceed the launch budget.
            tile_groups = tile.to(tl.int64) * groups
            byte_base = local_expert.to(tl.int64) * bytes_per_expert + tile_groups * 16
            scale_base = local_expert.to(tl.int64) * scales_per_expert + tile_groups
            valid_bytes = tl.minimum(bytes_per_expert - tile_groups * 16, groups * 16).to(tl.int32)
            _unpack_tile(
                packed + byte_base,
                scales + scale_base,
                output_words + byte_base,
                valid_bytes,
                tl.arange(0, groups),
            )


def unpack_validated_expert_rows(
    packed: torch.Tensor, scales: torch.Tensor, *, offsets: torch.Tensor | None = None
) -> torch.Tensor:
    """Decode validated E2M1 pairs. Experts with equal cumulative row ends remain uninitialized."""
    if offsets is not None:
        if packed.ndim < 2 or offsets.ndim != 1 or offsets.shape[0] != packed.shape[0]:
            raise ValueError("Expected one cumulative row offset per packed expert")
        if offsets.device != packed.device:
            raise ValueError("Expert offsets and packed weights must be on the same device")
    shape = (*packed.shape[:-1], packed.size(-1) * 2)
    output = torch.empty(shape, device=packed.device, dtype=torch.bfloat16)
    count = packed.numel()
    if count:
        groups = 256
        cores = triton.runtime.driver.active.utils.get_aivector_core_num()
        raw = packed.view(torch.uint8).view(-1)
        scale_bytes = scales.view(-1)
        words = output.view(torch.int32).view(-1)
        if offsets is not None:
            num_experts = packed.shape[0]
            bytes_per_expert = packed[0].numel()
            scales_per_expert = scales[0].numel()
            experts_per_chunk = max(1, _MAX_PACKED_BYTES_PER_LAUNCH // bytes_per_expert)
            tiles = triton.cdiv(bytes_per_expert, groups * 16)
            offsets = offsets.contiguous()
            for expert_offset in range(0, num_experts, experts_per_chunk):
                chunk_size = min(experts_per_chunk, num_experts - expert_offset)
                byte_start = expert_offset * bytes_per_expert
                scale_start = expert_offset * scales_per_expert
                grid = (min(cores, chunk_size * tiles),)
                _unpack_active_expert_pairs[grid](
                    raw[byte_start:],
                    scale_bytes[scale_start:],
                    words[byte_start:],
                    offsets,
                    expert_offset,
                    chunk_size,
                    bytes_per_expert,
                    scales_per_expert,
                    cast("tl.constexpr", groups),
                )
            return output
        for start in range(0, count, _MAX_PACKED_BYTES_PER_LAUNCH):
            length = min(_MAX_PACKED_BYTES_PER_LAUNCH, count - start)
            grid = (min(cores, triton.cdiv(length, groups * 16)),)
            scale_start = start // 16
            # Triton specializes the Python integer to a constexpr at launch.
            _unpack_pairs[grid](
                raw[start:], scale_bytes[scale_start:], words[start:], length, cast("tl.constexpr", groups)
            )
    return output
