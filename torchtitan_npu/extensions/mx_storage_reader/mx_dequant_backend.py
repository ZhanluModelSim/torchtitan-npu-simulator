# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os

import torch


def dequantize_mx(qdata, scale, *, crop_start, requested_length, target):
    """Decode one aligned HF shard and retain staging buffers through the reader's event."""
    decoder = (
        dequantize_mx_on_cpu
        if target.device.type == "cpu" or os.getenv("TORCHTITAN_NPU_MX_CPU_DEQUANT") == "1"
        else dequantize_mx_on_npu
    )
    return decoder(qdata, scale, crop_start=crop_start, requested_length=requested_length, target=target)


@torch.no_grad()
def dequantize_mx_on_cpu(qdata, scale, *, crop_start, requested_length, target):
    """Decode host E2M1 or E4M3 rows before copying the requested columns to the target."""
    if qdata.dtype not in (torch.float8_e4m3fn, torch.uint8) or not target.is_floating_point():
        raise ValueError("MX host loading requires packed E2M1 or E4M3 weights and a floating-point target")
    if target.numel() == 0:
        return ()
    rows = qdata.reshape(-1, qdata.size(-1))
    scales = scale.contiguous().view(torch.uint8).reshape(rows.size(0), -1)
    staging = torch.empty(target.shape, device="cpu", dtype=target.dtype, pin_memory=target.device.type != "cpu")
    decoded = staging.view(rows.size(0), requested_length)
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device="cpu",
    )
    for start in range(0, rows.size(0), 1024):
        block = slice(start, start + 1024)
        values = rows[block]
        if qdata.dtype == torch.uint8:
            codes = values.long()
            values = levels[torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)]
        factors = scales[block].view(torch.float8_e8m0fnu).float().repeat_interleave(32, dim=-1)
        values = values.float() * factors[..., : values.size(-1)]
        decoded[block].copy_(values.narrow(-1, crop_start, requested_length))
    target.copy_(staging, non_blocking=target.device.type != "cpu")
    return (staging,)


def dequantize_mx_on_npu(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    *,
    crop_start: int,
    requested_length: int,
    target: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Dequantize packed E2M1 or E4M3 weights with E8M0 block scales."""
    import torch_npu

    if qdata.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError(f"Unsupported MX weight dtype: {qdata.dtype}")
    if not target.is_floating_point():
        raise ValueError("MX loading requires a floating-point target")
    # TODO: Select the quantization format from checkpoint config when available.
    src_type = torch_npu.float4_e2m1fn_x2 if qdata.dtype == torch.uint8 else torch.float8_e4m3fn
    scale_bytes = scale.contiguous().view(torch.uint8)
    if scale_bytes.shape[-1] % 2:
        scale_bytes = torch.cat((scale_bytes, torch.full_like(scale_bytes[..., :1], 127)), dim=-1)
    qdata_host = qdata.contiguous().pin_memory()
    scale_host = scale_bytes.pin_memory()
    paired_scale = scale_host.reshape(*scale_host.shape[:-1], -1, 2)
    qdata_npu = qdata_host.to(target.device, non_blocking=True)
    scale_npu = paired_scale.to(target.device, non_blocking=True)
    aligned_fp32 = torch_npu.npu_anti_mx_quant(
        qdata_npu,
        scale_npu,
        axis=-1,
        dst_type=torch.float32,
        src_type=src_type,
    )
    target.copy_(aligned_fp32.narrow(-1, crop_start, requested_length))
    return qdata_host, scale_host, paired_scale, qdata_npu, scale_npu, aligned_fp32
