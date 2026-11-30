# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""Independent shared-expert gate and up adapters on a fused v0.4 projection."""

import math
from dataclasses import dataclass
from functools import cache
from typing import cast

import spmd_types as spmd
import torch
from torch import nn
from torchtitan.config import derive
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.decoder_sharding import dense_param_placement
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.lora import get_lora_linear


class _AdapterProjection(Linear):
    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        pass

    def project_in_parent_region(self, inputs):
        # The fused projection owns the remat region and collective boundaries.
        return self._linear(inputs, self.weight, None)


@cache
def independent_gate_up_class(base_class):
    class IndependentGateUpLoRA(base_class):
        weight: nn.Parameter

        @dataclass(kw_only=True, slots=True)
        class Config(base_class.Config):
            rank: int
            alpha: float

        def __init__(self, config):
            super().__init__(config)
            if config.num_linears != 2 or config.bias:
                raise ValueError("Expected a fused bias-free gate/up projection")
            self.weight.requires_grad_(False)
            self.scaling = config.alpha / config.rank
            replicated = (
                ShardingConfig(state_shardings={"weight": dense_param_placement(tp=spmd.R)})
                if config.sharding_config is not None
                else None
            )
            a = _AdapterProjection.Config(
                in_features=config.in_features,
                out_features=config.rank,
                sharding_config=replicated,
                inplace_wgrad_accum=config.inplace_wgrad_accum,
                param_init={"weight": lambda w: nn.init.kaiming_uniform_(w, a=math.sqrt(5))},
            )
            b = _AdapterProjection.Config(
                in_features=config.rank,
                out_features=config.out_features,
                sharding_config=config.sharding_config,
                inplace_wgrad_accum=config.inplace_wgrad_accum,
                param_init={"weight": nn.init.zeros_},
            )
            self.lora_a = nn.ModuleList([a.build(), a.build()])
            self.lora_b = nn.ModuleList([b.build(), b.build()])

        def _parallelize(self, parallelism_context):
            tp_mesh = parallelism_context.get_optional_mesh("tp")
            if tp_mesh is not None and tp_mesh.size() > 1:
                raise ValueError("Legacy shared-expert continuation requires tensor parallel degree one")
            super()._parallelize(parallelism_context)

        def _linear(self, inputs, weight, bias):
            base = super()._linear(inputs, weight, bias)
            deltas = []
            for a, b in zip(self.lora_a, self.lora_b, strict=True):
                down = cast("_AdapterProjection", a).project_in_parent_region(inputs)
                deltas.append(cast("_AdapterProjection", b).project_in_parent_region(down))
            return base + self.scaling * torch.cat(deltas, dim=-1)

    return IndependentGateUpLoRA


def configure_independent_gate_up(config):
    for name, projection, parent, attr in config.model.traverse(Linear.Config, recurse=True):
        if name.endswith(".feed_forward.shared_experts.w13"):
            owner = projection._owner
            for base in owner.__bases__:
                if issubclass(base, Linear) and get_lora_linear(base) is owner:
                    setattr(parent, attr, derive(projection, independent_gate_up_class(base).Config))
                    break
            else:
                raise ValueError(f"Expected a native LoRA-wrapped shared projection at {name}")
