# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FSDP2 custom MXFP8 AllGather and FP8 ReduceScatter communication hooks.

Quantizes each rank's local shard with ``torch_npu.npu_dynamic_mx_quant``
(producing ``float8_e4m3fn`` data + E8M0 ``scale``) BEFORE collective
communication. No post-communication dequantize op is emitted because
downstream quantized training consumes FP8 weights directly.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather, ReduceScatter

_HP_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FP8_DTYPE = torch.float8_e4m3fn
_SCALE_DTYPE = torch.float8_e8m0fnu


def _mx_quantize_1d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 1D local shard with real ``npu_dynamic_mx_quant``."""
    import torch_npu
    from torchao_npu.quantization.quant_configs import MXQuantizeConfig

    cfg = MXQuantizeConfig()
    n = x.numel()
    pad = (-n) % 64
    x_padded = F.pad(x, (0, pad)) if pad else x
    qdata_2d, scale = torch_npu.npu_dynamic_mx_quant(
        x_padded.view(1, -1),
        axis=-1,
        dst_type=cfg.npu_elem_dtype,
        block_size=cfg.block_size,
        round_mode=cfg.round_mode,
        scale_alg=cfg.scale_alg,
        dst_type_max=cfg.dst_type_max,
    )
    qdata = qdata_2d.view(_FP8_DTYPE).reshape(-1)
    if pad:
        qdata = qdata.narrow(0, 0, n).contiguous()
    scale_flat = scale.view(_SCALE_DTYPE).reshape(-1).contiguous()
    return qdata, scale_flat


class _MultiWork:
    """Wraps one or more async collective Work handles without post-comm dequant."""

    def __init__(self, works: tuple[dist.Work, ...]) -> None:
        self._works = works

    def wait(self, timeout=None):
        res = None
        for w in self._works:
            res = w.wait() if timeout is None else w.wait(timeout)
        return res

    def __getattr__(self, name: str):
        return getattr(self._works[0], name)


class FP8AllGather(AllGather):
    """Per-rank MXFP8 quantize (npu_dynamic_mx_quant) -> AllGather qdata + scale (no dequant)."""

    def allocate(self, size, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return torch.empty(size, dtype=dtype, device=device)

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        async_op: bool = False,
    ) -> dist.Work | None:
        if input_tensor.dtype not in _HP_DTYPES or input_tensor.numel() == 0:
            return dist.all_gather_into_tensor(output_tensor, input_tensor, group=group, async_op=async_op)
        fp8_in, scale_in = _mx_quantize_1d(input_tensor)
        fp8_out = torch.empty(output_tensor.shape, dtype=_FP8_DTYPE, device=output_tensor.device)
        scale_out = torch.empty(
            (scale_in.numel() * group.size(),), dtype=_SCALE_DTYPE, device=output_tensor.device
        )
        work_q = dist.all_gather_into_tensor(fp8_out, fp8_in, group=group, async_op=async_op)
        work_s = dist.all_gather_into_tensor(scale_out, scale_in, group=group, async_op=async_op)
        works = tuple(w for w in (work_q, work_s) if w is not None)
        return _MultiWork(works) if works else None  # type: ignore[return-value]


class FP8ReduceScatter(ReduceScatter):
    """Per-rank MXFP8 quantize (npu_dynamic_mx_quant) -> ReduceScatter FP8 (no dequant)."""

    def allocate(self, size, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return torch.empty(size, dtype=dtype, device=device)

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op,
        async_op: bool = False,
    ) -> dist.Work | None:
        if input_tensor.dtype not in _HP_DTYPES or input_tensor.numel() == 0:
            return dist.reduce_scatter_tensor(output_tensor, input_tensor, op=op, group=group, async_op=async_op)
        fp8_in, _scale_in = _mx_quantize_1d(input_tensor)
        fp8_out = torch.empty(output_tensor.shape, dtype=_FP8_DTYPE, device=output_tensor.device)
        work = dist.reduce_scatter_tensor(fp8_out, fp8_in, op=op, group=group, async_op=async_op)
        return _MultiWork((work,)) if work is not None else None  # type: ignore[return-value]


def install_fsdp_fp8_comm(model: nn.Module) -> int:
    """Attach FP8AllGather and FP8ReduceScatter to every FSDP param group in model."""
    ag = FP8AllGather()
    rs = FP8ReduceScatter()
    count = 0
    for module in model.modules():
        if isinstance(module, FSDPModule):
            state = module._get_fsdp_state()
            for fsdp_param_group in state._fsdp_param_groups:
                fsdp_param_group._all_gather_comm = ag
                fsdp_param_group._reduce_scatter_comm = rs
                count += 1
    return count
