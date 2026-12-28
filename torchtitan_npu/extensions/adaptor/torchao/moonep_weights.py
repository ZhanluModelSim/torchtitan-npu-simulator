# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stage TorchAO expert weights in the selected MoonEP communication format."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torchao_npu.ops.block_mx_ops import prepare_block_mx_weight
from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig
from torchao_npu.quantized_tensors.base_quantized_tensor import BaseQuantizedTensor
from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor
from torchao_npu.quantized_tensors.mx_tensor import MXTensor
from torchao_npu.wrapper_tensors.base_wrapper_tensor import BaseTrainingWeightWrapperTensor

if TYPE_CHECKING:
    from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor
    from torchao_npu.wrapper_tensors.mx_wrapper_tensor import MXTrainingWeightWrapperTensor

    MXWeight = BlockMXTrainingWeightWrapperTensor | MXTrainingWeightWrapperTensor


def _weight_payload(name: str, weight: MXWeight) -> tuple[torch.Tensor, torch.Tensor]:
    config = weight.weight_config
    data = weight.to_tensor()
    if (name == "w13" and (data.ndim != 4 or data.shape[1] != 2)) or (name == "w2" and data.ndim != 3):
        raise ValueError(f"MoonEP {name} expects fused W13 [E, 2, F, D] and W2 [E, D, F], got {data.shape}")
    block_mx = isinstance(config, BlockMXQuantizeConfig)
    if isinstance(data, BaseQuantizedTensor):
        if not isinstance(data, (BlockMXTensor, MXTensor)):
            raise ValueError(f"MoonEP {name} has incompatible prequantized weight {type(data).__name__}")
        if data.act_quant_config not in (None, weight.activation_config):
            raise ValueError(f"MoonEP {name} has incompatible activation metadata on the prequantized weight")
        if isinstance(data, MXTensor):
            expected = config.mxfp4_fake_quantize_config if isinstance(config, BlockMXQuantizeConfig) else config
            actual = data.quant_config
            if (
                expected is None
                or actual != expected
                or actual.scale_alg != expected.scale_alg
                or actual.round_mode != expected.round_mode
                or data.quant_axis != data.ndim - 1
                or (block_mx and data.pack_axis != data.quant_axis)
            ):
                fmt = "packed MXFP4" if block_mx else "MXFP8"
                raise ValueError(f"MoonEP {name} expects {fmt} on the input axis, got {data.qdata.dtype}")
        elif data.quant_config is not config:
            raise ValueError(f"MoonEP {name} has incompatible prequantized weight {type(data).__name__}")
    else:
        data = data.bfloat16()

    if isinstance(config, BlockMXQuantizeConfig):
        block = prepare_block_mx_weight(data, weight.activation_config, config, axis=-1)
        expected_shape = (*weight.shape[:-1], (weight.shape[-1] + 63) // 64, 2)
        if block.scale1.shape != expected_shape or block.scale1.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError(
                f"MoonEP {name} expects BlockMX scale1 as E8M0 bytes shaped {expected_shape}, "
                f"got {block.scale1.dtype} {tuple(block.scale1.shape)}"
            )
        scale1 = block.scale1.view(torch.uint8).flatten(1)
        return block.qdata, scale1

    if not isinstance(data, MXTensor):
        data = MXTensor.from_hp(data, config, axis=-1, act_quant_config=weight.activation_config)
    return data.qdata, data.scale.view(torch.uint8).flatten(1)


def _staged_weight(master: MXWeight, qdata: torch.Tensor, scales: torch.Tensor):
    config, activation = master.weight_config, master.activation_config
    scale = scales.reshape(*qdata.shape[:-1], (qdata.shape[-1] + 63) // 64, 2)
    if isinstance(config, BlockMXQuantizeConfig):
        scale2 = BlockMXTensor.recover_scale2(scale, qdata.shape[-1], config.block_size)
        data = BlockMXTensor(qdata, scale, scale2, master.dtype, config, activation, requires_grad=master.requires_grad)
    else:
        data = MXTensor(qdata, scale, master.dtype, -1, config, activation, requires_grad=master.requires_grad)
    return type(master)(data, weight_config=config, activation_config=activation)


def _bf16_payload(weight: torch.Tensor) -> torch.Tensor:
    if isinstance(weight, BaseTrainingWeightWrapperTensor):
        weight = weight.to_tensor()
    if isinstance(weight, (BlockMXTensor, MXTensor)):
        return weight.dequantize(torch.bfloat16)
    return weight.bfloat16()


def _wrap_snapshot(master: BaseTrainingWeightWrapperTensor, data: torch.Tensor):
    return type(master)(data, weight_config=master.weight_config, activation_config=master.activation_config)


# Dynamo keeps wrapper construction in the graph; AOTAutograd traces the
# underlying tensor operations. These helpers only use their tensor inputs.
torch.compiler.allow_in_graph([_weight_payload, _staged_weight, _bf16_payload, _wrap_snapshot])


class PrefetchExpertWeights(torch.autograd.Function):
    """Stage fused TorchAO weights and reduce both replica gradients in BF16."""

    @staticmethod
    def forward(ctx, w13, w2, plan_handle, buffer, quantized_transport):  # pyrefly: ignore [bad-override]
        if quantized_transport:
            gate_up, gate_up_scale, down, down_scale = torch.ops.torchtitan_npu.moonep_prefetch_weight_quantized(
                *_weight_payload("w13", w13), *_weight_payload("w2", w2), plan_handle, buffer
            )
            staged = _staged_weight(w13, gate_up, gate_up_scale), _staged_weight(w2, down, down_scale)
        else:
            gate_up, down = torch.ops.torchtitan_npu.moonep_prefetch_weight(
                _bf16_payload(w13), _bf16_payload(w2), plan_handle, buffer
            )
            staged = _wrap_snapshot(w13, gate_up), _wrap_snapshot(w2, down)
        ctx.plan_handle, ctx.buffer = plan_handle, buffer
        ctx.shapes = gate_up.shape, down.shape
        ctx.device = w13.device
        ctx.set_materialize_grads(False)
        return staged

    @staticmethod
    def backward(ctx, w13_grad, w2_grad):  # pyrefly: ignore [bad-override]
        # All ranks must participate even if a local projection was unused.
        grads = tuple(
            torch.zeros(shape, device=ctx.device, dtype=torch.bfloat16) if grad is None else _bf16_payload(grad)
            for grad, shape in zip((w13_grad, w2_grad), ctx.shapes, strict=True)
        )
        home = torch.ops.torchtitan_npu.moonep_reduce_grad(*grads, ctx.plan_handle, ctx.buffer)
        return *home, None, None, None
