# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Override: run RMSNorm with TileKernels or the fused AscendC operator."""

import logging
from dataclasses import dataclass

import torch
import torch_npu
from torch.distributed.tensor import DTensor
from torchtitan.config import derive, override
from torchtitan.models.common.nn_modules import RMSNorm

from torchtitan_npu.ops.tilelang.rms_norm import tilelang_rms_norm, tilelang_rms_norm_unavailable_reason

_logger = logging.getLogger(__name__)
_warned_fallback_reasons: set[str] = set()


# Report the dispatch decision during tracing, even when forward is inlined.
@torch.compiler.assume_constant_result
def _warn_fallback_once(reason: str) -> None:
    if reason in _warned_fallback_reasons:
        return
    _warned_fallback_reasons.add(reason)
    _logger.warning("rms_norm.tilelang: %s; falling back to AscendC RMSNorm.", reason)


class AscRMSNorm(RMSNorm):
    """RMSNorm backed by ``torch_npu.npu_rms_norm``."""

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        if not config.elementwise_affine:
            del self.weight
            self.register_buffer("weight", torch.ones(config.normalized_shape), persistent=False)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        # The unit scale is a non-persistent buffer, so FSDP never manages
        # it: under CPU offload it would stay on the host while the fused
        # operator always consumes it with device-resident activations.
        del buffer_device
        if not self.elementwise_affine:
            # ``current_device()`` is a bare index: wrap it so the guard can
            # compare against it and ``to`` does not rely on PyTorch's
            # implicit integer-device mapping.
            device = torch.device("npu", torch_npu.npu.current_device())
            if self.weight.device != device:
                self._buffers["weight"] = self.weight.to(device)
            self.weight.fill_(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch_npu.npu_rms_norm(x, self.weight, self.eps)[0]


class TilelangRMSNorm(AscRMSNorm):
    """RMSNorm backed by TileKernels ``norm_forward``/``norm_backward``, with AscendC fallback."""

    @dataclass(kw_only=True, slots=True)
    class Config(AscRMSNorm.Config):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reason = tilelang_rms_norm_unavailable_reason(x)
        if reason is not None:
            _warn_fallback_once(reason)
            return super().forward(x)

        assert self.eps is not None
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        return tilelang_rms_norm(x, weight, self.eps)


@override(
    target=RMSNorm.Config,
    description="AscendC fused RMSNorm via torch_npu.npu_rms_norm",
)
def asc(cfg: RMSNorm.Config) -> AscRMSNorm.Config:
    return derive(cfg, AscRMSNorm.Config)


@override(
    target=RMSNorm.Config,
    description="TileKernels fused RMSNorm (norm_forward/norm_backward), with AscendC fallback",
)
def tilelang(cfg: RMSNorm.Config) -> TilelangRMSNorm.Config:
    return derive(cfg, TilelangRMSNorm.Config)
