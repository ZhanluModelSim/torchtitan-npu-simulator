# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchAO expert-weight prefetch and MXFP8 token communication for MoonEP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.distributed.tensor import DTensor
from torchao_npu.ops.mxfp8_deepep_payload import _DequantizeGradient, _quantize_payload, _wire_tensor
from torchao_npu.quantized_tensors.mx_tensor import MXTensor, _mxfp8_dequantize_tensor

from .moonep_weights import PrefetchExpertWeights

if TYPE_CHECKING:
    from torchao_npu.ops.mxfp8_all_to_all import MXFP8QuantParams


class _MXFP8MoonEPDispatch(torch.autograd.Function):
    """Connect the received wire tensors to the source activation and router scores."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx, x, scores, qdata, scale, recv_scores, cu, copies, vtopk, handle, buffer, params
    ):
        ctx.save_for_backward(cu, copies, vtopk)
        ctx.handle, ctx.buffer = handle, buffer
        ctx.dtype, ctx.hidden = x.dtype, x.shape[1]
        ctx.set_materialize_grads(False)
        return _wire_tensor(qdata, scale, x.dtype, params, x.requires_grad), recv_scores

    @staticmethod
    def backward(ctx, grad_x, grad_scores):  # pyrefly: ignore [bad-override]
        if grad_x is None and grad_scores is None:
            return (None,) * 11
        has_grad_x, has_grad_scores = grad_x is not None, grad_scores is not None
        if isinstance(grad_x, MXTensor):
            grad_x = _mxfp8_dequantize_tensor(grad_x)
        elif grad_x is None:
            grad_x = grad_scores.new_zeros((grad_scores.numel(), ctx.hidden), dtype=ctx.dtype)
        if grad_scores is None:
            grad_scores = grad_x.new_empty((0,), dtype=torch.float32)
        hidden, scores = torch.ops.torchtitan_npu.moonep_dispatch_backward(
            grad_x, grad_scores, *ctx.saved_tensors, ctx.handle, ctx.buffer, has_grad_scores
        )
        return (hidden if has_grad_x else None, scores if has_grad_scores else None) + (None,) * 9


class _MXFP8MoonEPCombine(torch.autograd.Function):
    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx, x, recv_scores, cu, copies, vtopk, handle, buffer, num_tokens, params
    ):
        if isinstance(x, MXTensor):
            x = _mxfp8_dequantize_tensor(x)
        ctx.save_for_backward(cu, copies, vtopk, recv_scores)
        ctx.buffer, ctx.params = buffer, params
        return torch.ops.torchtitan_npu.moonep_combine(x, cu, copies, vtopk, handle, buffer, num_tokens, recv_scores)

    @staticmethod
    def backward(ctx, grad_output):  # pyrefly: ignore [bad-override]
        cu, copies, vtopk, recv_scores = ctx.saved_tensors
        qdata, scale = _quantize_payload(grad_output, ctx.params)
        qdata, scale = torch.ops.torchtitan_npu.moonep_combine_backward_quantized(
            qdata, scale, cu, copies, vtopk, ctx.buffer, recv_scores.shape[0]
        )
        grad = _wire_tensor(qdata, scale, grad_output.dtype, ctx.params, grad_output.requires_grad)
        return (grad,) + (None,) * 8


_dispatcher_cache: dict[type, type] = {}


def validate_moonep_weight_config(weight_config) -> None:
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig

    if (
        type(weight_config) not in (MXQuantizeConfig, BlockMXQuantizeConfig)
        or weight_config.elem_dtype != torch.float8_e4m3fn
        or weight_config.block_size != 32
    ):
        raise ValueError(f"MoonEP requires E4M3 MX or BlockMX weights with block_size=32, got {weight_config}")


def is_moonep_dispatcher(dispatcher: object | None) -> bool:
    from torchtitan_npu.override.common.token_dispatcher import AscMoonEPTokenDispatcher

    dispatcher_cls = dispatcher if isinstance(dispatcher, type) else type(dispatcher)
    return issubclass(dispatcher_cls, AscMoonEPTokenDispatcher)


def get_mxfp8_moonep_dispatcher_cls(parent_cls: type) -> type:
    """Keep the selected MoonEP plan and buffer while exchanging MXFP8 tokens and weights."""

    from torchtitan_npu.override.common.token_dispatcher import AscMoonEPTokenDispatcher
    from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import DeepEPTokenDispatcher

    if parent_cls in _dispatcher_cache.values():
        return parent_cls
    if not issubclass(parent_cls, DeepEPTokenDispatcher):
        raise TypeError(f"Expected a DeepEP or MoonEP dispatcher, got {parent_cls.__qualname__}")
    if not is_moonep_dispatcher(parent_cls):
        parent_cls = AscMoonEPTokenDispatcher
    if parent_cls in _dispatcher_cache:
        return _dispatcher_cache[parent_cls]

    parent_config_cls = parent_cls.Config  # pyrefly: ignore [missing-attribute]

    class MXFP8MoonEPTokenDispatcher(parent_cls):  # type: ignore[valid-type, misc]
        @dataclass(kw_only=True, slots=True)
        class Config(parent_config_cls):  # type: ignore[valid-type, misc]
            mxfp8_quant_params: MXFP8QuantParams

        _weight_dtype = torch.float8_e4m3fn
        _moonep_buffer: object | None
        absorb_router_scores: bool

        def __init__(self, config: Config) -> None:
            super().__init__(config)
            if config.mxfp8_quant_params[0] != 32:
                raise ValueError("MXFP8 MoonEP requires block_size=32")
            self.mxfp8_quant_params = config.mxfp8_quant_params

        def prefetch_expert_weights(self, weights, plan_handle):
            local = tuple(weight.to_local() if isinstance(weight, DTensor) else weight for weight in weights)
            return PrefetchExpertWeights.apply(*local, plan_handle, self._moonep_buffer)

        def _dispatch_planned_tokens(self, x, scores, cu_seqlens, experts_to_copy, vtopk):
            plan = (cu_seqlens, experts_to_copy, vtopk)
            with torch.no_grad():
                qdata, scale = _quantize_payload(x, self.mxfp8_quant_params)
                recv_qdata, recv_scale, recv_scores, handle = torch.ops.torchtitan_npu.moonep_dispatch_quantized(
                    [qdata, scale], scores, *plan, self._moonep_buffer
                )
            routed, recv_scores = _MXFP8MoonEPDispatch.apply(
                x,
                scores,
                recv_qdata,
                recv_scale,
                recv_scores,
                *plan,
                handle,
                self._moonep_buffer,
                self.mxfp8_quant_params,
            )
            return routed, recv_scores, handle

        def _combine_activation_exchange(self, routed_output_rd, metadata, num_tokens):
            if not self.absorb_router_scores:
                routed_output_rd = _DequantizeGradient.apply(routed_output_rd)
            return _MXFP8MoonEPCombine.apply(
                routed_output_rd,
                metadata.recv_scores,
                metadata.cu_seqlens,
                metadata.experts_to_copy,
                metadata.vtopk,
                metadata.handle,
                self._moonep_buffer,
                num_tokens,
                self.mxfp8_quant_params,
            )

    MXFP8MoonEPTokenDispatcher.__name__ = MXFP8MoonEPTokenDispatcher.__qualname__ = f"MXFP8{parent_cls.__name__}"
    MXFP8MoonEPTokenDispatcher.Config.__qualname__ = f"{MXFP8MoonEPTokenDispatcher.__name__}.Config"
    _dispatcher_cache[parent_cls] = MXFP8MoonEPTokenDispatcher
    return MXFP8MoonEPTokenDispatcher
