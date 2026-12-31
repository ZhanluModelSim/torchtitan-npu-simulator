# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchAO expert-weight prefetch and MXFP8 token communication for MoonEP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torchao_npu.ops.mxfp8_deepep_payload import (
    DequantizeGradient,
    dequantize_if_mxfp8,
    quantize_payload,
    wire_tensor,
)
from torchao_npu.quantization.quant_configs import MXQuantizeConfig

from .moonep_weights import PrefetchExpertWeights
from .token_dispatcher import _resolve_mxfp8_dispatcher_factory

if TYPE_CHECKING:
    from torchao_npu.quantized_tensors.mx_tensor import MXTensor
    from torchtitan.models.common.moe.token_dispatcher import DeepEPTokenDispatcher


MXFP8QuantParams = tuple[int, str, int, float]


def _mxfp8_quant_params(config: MXQuantizeConfig) -> MXFP8QuantParams:
    scale_alg = config.scale_alg
    if scale_alg is None:
        raise ValueError("MXFP8 MoonEP requires a resolved activation scale algorithm")
    return config.block_size, config.round_mode, scale_alg, config.dst_type_max


def _mxfp8_wire_tensor(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    quant_params: MXFP8QuantParams,
    requires_grad: bool,
) -> MXTensor:
    block_size, round_mode, scale_alg, dst_type_max = quant_params
    config = MXQuantizeConfig(
        block_size=block_size,
        elem_dtype=torch.float8_e4m3fn,
        round_mode=round_mode,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max,
    )
    return wire_tensor(qdata, scale, dtype, config, requires_grad)


torch.compiler.allow_in_graph(_mxfp8_wire_tensor)


class _MXFP8MoonEPDispatch(torch.autograd.Function):
    """Connect the received wire tensors to the source activation and router scores."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx, x, scores, qdata, scale, recv_scores, cu, copies, vtopk, handle, buffer, quant_params
    ):
        ctx.save_for_backward(cu, copies, vtopk)
        ctx.handle, ctx.buffer = handle, buffer
        ctx.dtype, ctx.hidden, ctx.quant_params = x.dtype, x.shape[1], quant_params
        ctx.set_materialize_grads(False)
        return _mxfp8_wire_tensor(qdata, scale, x.dtype, quant_params, x.requires_grad), recv_scores

    @staticmethod
    def backward(ctx, grad_x, grad_scores):  # pyrefly: ignore [bad-override]
        if grad_x is None and grad_scores is None:
            return (None,) * 11
        has_grad_x, has_grad_scores = grad_x is not None, grad_scores is not None
        if grad_x is None:
            grad_x = grad_scores.new_zeros((grad_scores.numel(), ctx.hidden), dtype=ctx.dtype)
        else:
            grad_x = dequantize_if_mxfp8(grad_x, ctx.quant_params[0])
        if grad_scores is None:
            grad_scores = grad_x.new_empty((0,), dtype=torch.float32)
        hidden, scores = torch.ops.torchtitan_npu.moonep_dispatch_backward(
            grad_x, grad_scores, *ctx.saved_tensors, ctx.handle, ctx.buffer, has_grad_scores
        )
        return (hidden.to(ctx.dtype) if has_grad_x else None, scores if has_grad_scores else None) + (None,) * 9


class _MXFP8MoonEPCombine(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx, x, recv_scores, cu, copies, vtopk, handle, buffer, num_tokens, quant_params
    ):
        ctx.save_for_backward(cu, copies, vtopk, recv_scores)
        ctx.buffer, ctx.quant_params = buffer, quant_params
        x = dequantize_if_mxfp8(x, quant_params[0])
        return torch.ops.torchtitan_npu.moonep_combine(x, cu, copies, vtopk, handle, buffer, num_tokens, recv_scores)

    @staticmethod
    def backward(ctx, grad_output):  # pyrefly: ignore [bad-override]
        cu, copies, vtopk, recv_scores = ctx.saved_tensors
        block_size, round_mode, scale_alg, dst_type_max = ctx.quant_params
        quant_config = MXQuantizeConfig(
            block_size=block_size,
            elem_dtype=torch.float8_e4m3fn,
            round_mode=round_mode,
            scale_alg=scale_alg,
            dst_type_max=dst_type_max,
        )
        qdata, scale = quantize_payload(grad_output, quant_config)
        qdata, scale = torch.ops.torchtitan_npu.moonep_combine_backward_quantized(
            qdata, scale, cu, copies, vtopk, ctx.buffer, recv_scores.shape[0]
        )
        grad_input = _mxfp8_wire_tensor(qdata, scale, grad_output.dtype, ctx.quant_params, grad_output.requires_grad)
        return (grad_input,) + (None,) * 8


def resolve_moonep_dispatcher_factory(routed_config):
    from torchtitan.models.common.moe.token_dispatcher import DeepEPTokenDispatcher

    return _resolve_mxfp8_dispatcher_factory(
        routed_config, DeepEPTokenDispatcher, "asc_moonep", get_mxfp8_moonep_dispatcher_cls
    )


_mxfp8_moonep_dispatchers: dict[type[DeepEPTokenDispatcher], type[DeepEPTokenDispatcher]] = {}


def get_mxfp8_moonep_dispatcher_cls(parent_cls: type[DeepEPTokenDispatcher]) -> type[DeepEPTokenDispatcher]:
    """Keep MoonEP planning and score placement in the selected NPU dispatcher."""
    if parent_cls in _mxfp8_moonep_dispatchers:
        return _mxfp8_moonep_dispatchers[parent_cls]
    parent_config_cls = parent_cls.Config

    class MXFP8MoonEPTokenDispatcher(parent_cls):  # type: ignore[valid-type, misc]
        @dataclass(kw_only=True, slots=True)
        class Config(parent_config_cls):  # type: ignore[valid-type, misc]
            _activation_quant_config: MXQuantizeConfig

        def __init__(self, config: Config) -> None:
            super().__init__(config)
            self.activation_quant_config = config._activation_quant_config
            self.activation_quant_params = _mxfp8_quant_params(self.activation_quant_config)
            self.weight_dtype = torch.float8_e4m3fn

        def prefetch_local_weights(self, w13, w2, plan_handle, buffer):
            return PrefetchExpertWeights.apply(w13, w2, plan_handle, buffer, True)

        def dispatch_activation_exchange(self, x_td, scores, cu_seqlens, experts_to_copy, vtopk, buffer):
            plan = (cu_seqlens, experts_to_copy, vtopk)
            # The raw transport is detached. The logical activation and router
            # scores receive their gradients together through the cached combine.
            with torch.no_grad():
                qdata, scale = quantize_payload(x_td, self.activation_quant_config)
                recv_qdata, recv_scale, recv_scores, handle = torch.ops.torchtitan_npu.moonep_dispatch_quantized(
                    qdata, scale, scores, *plan, buffer
                )
            routed, recv_scores = _MXFP8MoonEPDispatch.apply(
                x_td, scores, recv_qdata, recv_scale, recv_scores, *plan, handle, buffer, self.activation_quant_params
            )
            return routed, recv_scores, handle

        def combine_activation_exchange(
            self, routed_output_rd, recv_scores, cu_seqlens, experts_to_copy, vtopk, handle, num_tokens, buffer
        ):
            if not self.absorb_router_scores:  # pyrefly: ignore [missing-attribute]
                routed_output_rd = DequantizeGradient.apply(routed_output_rd)
            return _MXFP8MoonEPCombine.apply(
                routed_output_rd,
                recv_scores,
                cu_seqlens,
                experts_to_copy,
                vtopk,
                handle,
                buffer,
                num_tokens,
                self.activation_quant_params,
            )

    MXFP8MoonEPTokenDispatcher.__name__ = f"MXFP8{parent_cls.__name__}"
    MXFP8MoonEPTokenDispatcher.__qualname__ = f"MXFP8{parent_cls.__qualname__}"
    _mxfp8_moonep_dispatchers[parent_cls] = MXFP8MoonEPTokenDispatcher
    _mxfp8_moonep_dispatchers[MXFP8MoonEPTokenDispatcher] = MXFP8MoonEPTokenDispatcher
    return MXFP8MoonEPTokenDispatcher
