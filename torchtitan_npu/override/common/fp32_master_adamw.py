# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Adapted from the typed AdamW builder in torchtitan/components/optim/optimizer.py.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in FP32 master weights for device-resident AdamW parameters."""

from dataclasses import dataclass, replace

from torchtitan.components.optim import AdamW
from torchtitan.config import derive, override

from torchtitan_npu.config.configs import OptimizerConfig
from torchtitan_npu.override.common.optimizer import OptimizerStateSwapContainer


class FP32MasterOptimizers(OptimizerStateSwapContainer):
    fp32_master = True

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizerConfig, OptimizerStateSwapContainer.Config):
        pass


@override(target=OptimizerConfig, exact=True, description="Use NovaSwap AdamW with FP32 master weights")
def novaswap(cfg: OptimizerConfig) -> FP32MasterOptimizers.Config:
    if getattr(cfg, "_cpu_offload", False) or not cfg.optimizers:
        raise ValueError("FP32 master NovaSwap AdamW requires device-resident parameters")
    groups = []
    for group in cfg.optimizers:
        if type(group) is not AdamW.Config or group.moment_dtype != "parameter":
            raise ValueError("FP32 master NovaSwap requires standard AdamW groups")
        groups.append(replace(group, fused=False, foreach=False))
    return derive(cfg, FP32MasterOptimizers.Config, optimizers=groups)
