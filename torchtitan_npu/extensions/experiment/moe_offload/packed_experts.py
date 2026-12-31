# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Packed frozen base weights for v0.4 routed LoRA grouped linears."""

import os
from dataclasses import dataclass, replace
from functools import cache
from importlib import import_module

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from torchtitan.config import derive
from torchtitan.models.common.linear import GroupedLinear

from .packed_dequant import dequantize_packed_expert


@cache
def _validate_decoder(decoder):
    if decoder == "triton":
        import_module("torchao_npu.ops.packed_mxfp4")
    elif decoder == "torchao":
        import_module("torchao_npu.quantization.quant_primitives.mx")
    elif decoder != "eager":
        raise ValueError(f"Unsupported packed expert decoder {decoder!r}")


@cache
def packed_projection_class(parent):
    """Keep the existing LoRA grouped matmul and replace only its frozen operand."""

    class PackedProjection(parent):
        group_size: int

        @dataclass(kw_only=True, slots=True)
        class Config(parent.Config):
            pass

        def __init__(self, config):
            super().__init__(config)
            if self.weight.device.type != "meta" or config.in_features % 32:
                raise ValueError("Packed projections require meta initialization and block-aligned inputs")
            _validate_decoder(os.getenv("TORCHTITAN_NPU_PACKED_EXPERT_DECODER", "eager"))
            self.expert_mesh = None
            shape = self.weight.shape
            self.weight = nn.Parameter(
                torch.empty((*shape[:-1], shape[-1] // 2), device="meta", dtype=torch.int8), requires_grad=False
            )
            self.weight_scale = nn.Parameter(
                torch.empty((*shape[:-1], shape[-1] // 32), device="meta", dtype=torch.uint8), requires_grad=False
            )

        def _load_from_state_dict(self, state_dict, prefix, *args):
            scale = state_dict.get(prefix + "weight_scale")
            if scale is not None:
                local = scale.to_local() if isinstance(scale, DTensor) else scale
                if local.dtype != torch.uint8 or bool(((local < 2) | (local > 252)).any()):
                    raise ValueError(f"Invalid E8M0 scale bytes in {prefix}weight_scale")
            super()._load_from_state_dict(state_dict, prefix, *args)

        def _parallelize(self, parallelism_context):
            if self._sharding_config is not None:
                sharding = self._sharding_config
                placements = dict(sharding.state_shardings)
                placements["weight_scale"] = placements["weight"]
                self._sharding_config = replace(sharding, state_shardings=placements)
            super()._parallelize(parallelism_context)
            if self.weight.shape[0] != self.group_size:
                self.expert_mesh = parallelism_context.get_optional_mesh("ep")

        def _init_param(self, name, param):
            if name not in {"weight", "weight_scale"}:
                super()._init_param(name, param)

        @staticmethod
        def decode_frozen_weight(packed, scales, *, offsets=None):
            return dequantize_packed_expert(packed, scales, validate_scales=False, offsets=offsets)

        def _grouped_mm(self, *, input_RI, weight_EOI, offsets_E):
            scales = self.weight_scale.flatten(1, -2)
            offsets = offsets_E.to_local() if isinstance(offsets_E, DTensor) else offsets_E
            if isinstance(weight_EOI, DTensor):
                if not isinstance(scales, DTensor):
                    raise ValueError("Packed weights and scales must share distributed placement")
                base_local = self.decode_frozen_weight(weight_EOI.to_local(), scales.to_local(), offsets=offsets)
                base = DTensor.from_local(base_local, weight_EOI.device_mesh, weight_EOI.placements)
            else:
                base = self.decode_frozen_weight(weight_EOI, scales, offsets=offsets)
            return super()._grouped_mm(input_RI=input_RI, weight_EOI=base, offsets_E=offsets_E)

        def frozen_packed_parameters(self):
            return self.weight, self.weight_scale

    return PackedProjection


def configure_packed_projections(config):
    for name, projection, parent, attr in config.model.traverse(GroupedLinear.Config, recurse=True):
        if not name.endswith((".routed_experts.w13", ".routed_experts.w2")):
            continue
        if not hasattr(projection, "rank"):
            raise ValueError(f"Expected a trainable LoRA projection at {name}")
        setattr(parent, attr, derive(projection, packed_projection_class(projection._owner).Config))
