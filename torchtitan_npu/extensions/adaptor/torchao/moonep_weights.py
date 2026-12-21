# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Stage TorchAO expert weights in the selected MoonEP communication format."""

from typing import TYPE_CHECKING, Any, cast

import torch
from torchao_npu.ops.block_mx_ops import prepare_block_mx_weight
from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig
from torchao_npu.quantized_tensors.base_quantized_tensor import BaseQuantizedTensor
from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor
from torchao_npu.quantized_tensors.mx_tensor import MXTensor
from torchao_npu.wrapper_tensors.base_wrapper_tensor import BaseTrainingWeightWrapperTensor

if TYPE_CHECKING:
    from collections.abc import Callable


@torch._dynamo.allow_in_graph
def _weight_payload(name: str, weight: BaseTrainingWeightWrapperTensor) -> tuple[torch.Tensor, torch.Tensor]:
    config = weight.weight_config
    data = weight.to_tensor()
    if data.ndim != 3:
        raise ValueError(f"MoonEP {name} expects [experts, output, input], got {data.shape}")
    block_mx = isinstance(config, BlockMXQuantizeConfig)
    if isinstance(data, BaseQuantizedTensor):
        if data.act_quant_config not in (None, weight.activation_config):
            raise ValueError(f"MoonEP {name} has incompatible activation metadata on the prequantized weight")
        if isinstance(data, MXTensor):
            expected = config.mxfp4_fake_quantize_config if block_mx else config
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
        elif not isinstance(data, BlockMXTensor) or data.quant_config is not config:
            raise ValueError(f"MoonEP {name} has incompatible prequantized weight {type(data).__name__}")
    else:
        data = data.bfloat16()

    if block_mx:
        block = prepare_block_mx_weight(data, weight.activation_config, config, axis=-1)
        experts, rows, cols = weight.shape
        expected_shape = (experts, rows, (cols + 63) // 64, 2)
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


_weight_payload_typed = cast(
    "Callable[[str, BaseTrainingWeightWrapperTensor], tuple[torch.Tensor, torch.Tensor]]", _weight_payload
)


@torch._dynamo.allow_in_graph
def _recover_block_scale2(scale1: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    experts = scale1.shape[0]
    col_blocks = (cols + 31) // 32
    row_blocks = (rows + 31) // 32
    packed_col_blocks = (col_blocks + 1) // 2
    block_scales = scale1.reshape(experts, rows, packed_col_blocks * 2)[..., :col_blocks][:, ::32]
    columns = torch.arange(cols, device=scale1.device) // 32
    block_scales = block_scales.index_select(-1, columns)
    scale2 = scale1.new_zeros((experts, (row_blocks + 1) // 2, cols, 2))
    scale2[..., 0] = block_scales[:, 0::2]
    scale2[:, : row_blocks // 2, :, 1] = block_scales[:, 1::2]
    return scale2


@torch._dynamo.allow_in_graph
def _staged_weight(
    master: BaseTrainingWeightWrapperTensor,
    qdata: torch.Tensor,
    scales: torch.Tensor,
) -> BaseTrainingWeightWrapperTensor:
    experts, rows = qdata.shape[:2]
    cols = master.shape[-1]
    config, activation = master.weight_config, master.activation_config
    # MoonEP's quantized transport reconstructs the expert window for BF16
    # grouped-MX compute.  The master parameter may remain FP32 for training,
    # but the staged quantized wrapper must expose the compute dtype.
    staged_dtype = torch.bfloat16
    packed_col_blocks = (cols + 63) // 64
    row_shape = (experts, rows, packed_col_blocks, 2)
    if isinstance(config, BlockMXQuantizeConfig):
        scale1 = scales.reshape(row_shape).contiguous()
        scale2 = _recover_block_scale2(scale1, rows, cols)  # pyrefly: ignore [not-callable]
        value = BlockMXTensor(
            qdata,
            scale1,
            scale2,
            staged_dtype,
            config,
            activation,
            pack_axis=-1 if qdata.dtype is torch.float4_e2m1fn_x2 else None,
            requires_grad=master.requires_grad,
        )
    else:
        value = MXTensor(
            qdata,
            scales.reshape(row_shape),
            staged_dtype,
            -1,
            config,
            activation,
            requires_grad=master.requires_grad,
        )
    return type(master)(value, weight_config=config, activation_config=activation)


class PrefetchExpertWeights(torch.autograd.Function):
    """Stage expert weights and return BF16 replica gradients to their owners."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,
        gate: BaseTrainingWeightWrapperTensor,
        up: BaseTrainingWeightWrapperTensor,
        down: BaseTrainingWeightWrapperTensor,
        plan_handle: Any,
        buffer: Any,
    ) -> tuple[BaseTrainingWeightWrapperTensor, BaseTrainingWeightWrapperTensor, BaseTrainingWeightWrapperTensor]:
        weights: tuple[BaseTrainingWeightWrapperTensor, ...] = (gate, up, down)
        payload: list[torch.Tensor] = []
        for name, weight in zip(("gate", "up", "down"), weights, strict=True):
            payload.extend(_weight_payload_typed(name, weight))
        received = torch.ops.torchtitan_npu.moonep_prefetch_weight_quantized(*payload, plan_handle, buffer)
        staged: tuple[
            BaseTrainingWeightWrapperTensor, BaseTrainingWeightWrapperTensor, BaseTrainingWeightWrapperTensor
        ] = (
            _staged_weight(weights[0], received[0], received[1]),  # pyrefly: ignore [not-callable]
            _staged_weight(weights[1], received[2], received[3]),  # pyrefly: ignore [not-callable]
            _staged_weight(weights[2], received[4], received[5]),  # pyrefly: ignore [not-callable]
        )
        ctx.plan_handle = plan_handle
        ctx.buffer = buffer
        ctx.shapes = tuple(weight.shape for weight in staged)
        ctx.device = gate.device
        ctx.dtype = gate.dtype
        ctx.set_materialize_grads(False)
        return staged

    @staticmethod
    def backward(ctx, *weight_grads):
        grads = []
        for grad, shape in zip(weight_grads, ctx.shapes, strict=True):
            if grad is None:
                grad = torch.zeros(shape, device=ctx.device, dtype=ctx.dtype)
            elif isinstance(grad, (BaseTrainingWeightWrapperTensor, BaseQuantizedTensor)):
                grad = torch.ops.torchao_npu.mxfp8_dequantize_tensor(grad)
            grads.append(grad.bfloat16().contiguous())
        home_grads = torch.ops.torchtitan_npu.moonep_reduce_grad(*grads, ctx.plan_handle, ctx.buffer)
        return (*home_grads, None, None)


@torch._dynamo.allow_in_graph
def _bf16_weight(weight: BaseTrainingWeightWrapperTensor) -> torch.Tensor:
    """Materialize a TorchAO weight as the BF16 payload used by MoonEP."""
    data = weight.to_tensor()
    if isinstance(data, BaseQuantizedTensor):
        return data.dequantize(torch.bfloat16)
    return data.bfloat16()


@torch._dynamo.allow_in_graph
def _wrap_bf16_weight(master: BaseTrainingWeightWrapperTensor, data: torch.Tensor) -> BaseTrainingWeightWrapperTensor:
    """Rebuild the original training wrapper around a received BF16 snapshot."""
    names, metadata = master.__tensor_flatten__()
    tensors = {name: getattr(master, name) for name in names if name != "_data"}
    tensors["_data"] = data
    return type(master).__tensor_unflatten__(tensors, metadata, data.size(), data.stride())


class PrefetchBF16WrappedWeights(torch.autograd.Function):
    """Transport BF16 snapshots while preserving TorchAO's compute wrapper."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx: Any,
        gate: BaseTrainingWeightWrapperTensor,
        up: BaseTrainingWeightWrapperTensor,
        down: BaseTrainingWeightWrapperTensor,
        plan_handle: Any,
        buffer: Any,
    ) -> tuple[BaseTrainingWeightWrapperTensor, BaseTrainingWeightWrapperTensor, BaseTrainingWeightWrapperTensor]:
        weights: tuple[BaseTrainingWeightWrapperTensor, ...] = (gate, up, down)
        payloads = tuple(_bf16_weight(weight) for weight in weights)  # pyrefly: ignore [not-callable]
        snapshots = torch.ops.torchtitan_npu.moonep_prefetch_weight(*payloads, plan_handle, buffer)
        ctx.plan_handle = plan_handle
        ctx.buffer = buffer
        # The prefetch op returns one home row and one replica row per local
        # expert. Keep the returned shapes so unused outputs still supply the
        # full ``2E`` zero-gradient window to MoonEP's reducer.
        ctx.shapes = tuple(snapshot.shape for snapshot in snapshots)
        ctx.device = gate.device
        ctx.dtype = gate.dtype
        ctx.set_materialize_grads(False)
        return (
            _wrap_bf16_weight(weights[0], snapshots[0]),  # pyrefly: ignore [not-callable]
            _wrap_bf16_weight(weights[1], snapshots[1]),  # pyrefly: ignore [not-callable]
            _wrap_bf16_weight(weights[2], snapshots[2]),  # pyrefly: ignore [not-callable]
        )

    @staticmethod
    def backward(ctx, *weight_grads):
        grads = []
        for grad, shape in zip(weight_grads, ctx.shapes, strict=True):
            if grad is None:
                grad = torch.zeros(shape, device=ctx.device, dtype=ctx.dtype)
            elif isinstance(grad, (BaseTrainingWeightWrapperTensor, BaseQuantizedTensor)):
                grad = torch.ops.torchao_npu.mxfp8_dequantize_tensor(grad)
            grads.append(grad.bfloat16().contiguous())
        home_grads = torch.ops.torchtitan_npu.moonep_reduce_grad(*grads, ctx.plan_handle, ctx.buffer)
        return (*home_grads, None, None)
