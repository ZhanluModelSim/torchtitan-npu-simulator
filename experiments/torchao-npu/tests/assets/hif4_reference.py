# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from typing import NamedTuple

import torch


class HiF4Reference(NamedTuple):
    packed: torch.Tensor
    scales: torch.Tensor
    decoded: torch.Tensor


def _ea(peak):
    # 73/512 is the kernel constant 0x3e12. Round to BF16 before E6M2 conversion.
    target = (peak * (73 / 512)).bfloat16().float()
    if ((peak != 0) & (target < 2**-48)).any() or (target > 49152).any():
        raise ValueError("outside supported E6M2 scale range")
    # Zero blocks use byte 0. A rounded significand of 8 carries into the exponent.
    fraction, exponent = torch.frexp(target.clamp_min(2**-48))
    code = ((exponent - 1 + 48) * 4 + (fraction * 8).round() - 4).byte()
    value = torch.ldexp(1 + (code % 4) / 4, (code.int() >> 2) - 48)
    return code, value


def _bits(flags):
    return (flags.int() << torch.arange(8)).sum(-1).byte()


def hif4_reference(x: torch.Tensor, scale_alg: int) -> HiF4Reference:
    """Quantize each row and trim the decoded values to the original width."""
    if x.device.type != "cpu" or x.ndim != 2 or not x.numel() or x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("expected a nonempty CPU FP16/BF16 matrix")
    if scale_alg not in (0, 1) or not x.isfinite().all():
        raise ValueError("expected finite values and scale_alg 0 or 1")
    rows, cols = x.shape
    padded = torch.nn.functional.pad(x.detach(), (0, -cols % 64))
    blocks = padded.bfloat16().float().reshape(rows, -1, 8, 2, 4)
    code, ea = _ea(blocks.abs().amax((-3, -2, -1)))
    inv = ea.reciprocal().bfloat16().float()
    # Power-of-two shifts preserve rounding at normal BF16 thresholds.
    norm = (blocks.abs() * inv[..., None, None, None]).bfloat16().float()
    threshold_b, threshold_c = ((4, 2), (3.75, 1.875))[scale_alg]
    peak4 = norm.amax(-1)
    eb = peak4.amax(-1) >= threshold_b
    ec = peak4 >= threshold_c * (1 + eb.int().unsqueeze(-1))
    flags = ec.flatten(-2)
    scales = torch.stack((code, _bits(eb), _bits(flags[..., :8]), _bits(flags[..., 8:])), -1)

    factor = (1 << (eb.int().unsqueeze(-1) + ec.int())).unsqueeze(-1)
    magnitude = (norm * 4 / factor).round().clamp_max(7).byte()
    negative = blocks.signbit()
    lanes = (magnitude | (negative.byte() << 3)).reshape(rows, -1)
    packed = lanes[:, ::2] | (lanes[:, 1::2] << 4)
    signed = torch.where(negative, -magnitude.float(), magnitude.float())
    decoded = signed * factor * ea[..., None, None, None] / 4
    return HiF4Reference(packed, scales, decoded.reshape(rows, -1)[:, :cols])
