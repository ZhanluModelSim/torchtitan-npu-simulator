# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A8 training MXFP8 compute after TP partitioning, before FSDP flattening."""

from types import MethodType

from torchtitan_npu.models.omni100t.layers import Linear

from .moe import A8MoE


def enable_mxfp8(model) -> list[str]:
    from torchao_npu.ops.mx_ops import to_mx_then_grouped_mm, to_mx_then_mm
    from torchao_npu.quantization.quant_configs import MXQuantizeConfig

    config = MXQuantizeConfig()

    def linear(module, input):
        # FSDP may pack uneven output rows into one flat parameter. Quantize
        # the unsharded local TP matrix, never a partial row or optimizer state.
        weight = module.weight.view(module.out_features, module.in_features)
        result = to_mx_then_mm(input.bfloat16(), weight.bfloat16().T, config, config)
        if module.bias is not None:
            result = result + module.bias.to(result.dtype)
        return result.to(input.dtype)

    def grouped(x, matrices, offsets):
        return to_mx_then_grouped_mm(x, matrices, offsets, config, config)

    selected = []
    for name, module in model.named_modules():
        if isinstance(module, A8MoE):
            module.grouped_projection = grouped
            selected.extend(f"{name}.{param}" for param in ("w_gate", "w_up", "w_down"))
        elif (
            isinstance(module, Linear)
            and name.startswith("layers.")
            and not name.endswith(".router")
            and module.in_features % config.block_size == 0
            and module.out_features % config.block_size == 0
        ):
            module.forward = MethodType(linear, module)
            selected.append(f"{name}.weight")
    if not selected:
        raise ValueError("No A8 MXFP8 projections selected")
    return selected
