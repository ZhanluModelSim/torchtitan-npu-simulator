# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adapt TorchAO-NPU communication quantization to EP token dispatchers."""

from __future__ import annotations

__all__ = ["get_mxfp8_deepep_dispatcher_cls", "resolve_mxfp8_deepep_dispatcher_factory"]

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torchao_npu.ops.mxfp8_deepep_payload import (
    DequantizeGradient,
    dequantize_if_mxfp8,
    quantize_payload,
    wire_tensor,
)
from torchtitan.config import OverrideConfig, apply_overrides, derive

if TYPE_CHECKING:
    from torchao_npu.quantization.quant_configs import MXQuantizeConfig
    from torchtitan.models.common.moe.token_dispatcher import DeepEPTokenDispatcher


def _resolve_mxfp8_dispatcher_factory(routed_config, dispatcher_cls, override_name, specialize):
    """Resolve the backend via its public override without mutating the model tree."""
    probe = copy(routed_config)
    if type(probe.token_dispatcher) is not dispatcher_cls.Config:
        probe.token_dispatcher = derive(probe.token_dispatcher, dispatcher_cls.Config)
    apply_overrides(
        OverrideConfig(imports=[f"torchtitan_npu.override.common.token_dispatcher.{override_name}"]),
        probe,
    )
    asc_cls = type(probe.token_dispatcher)._owner
    if asc_cls is None or asc_cls is dispatcher_cls:
        raise ValueError(f"Could not resolve the NPU {dispatcher_cls.__name__} override for MXFP8 communication")

    def factory(parent_cls):
        if parent_cls is dispatcher_cls:
            parent_cls = asc_cls
        if parent_cls is None or not issubclass(parent_cls, asc_cls):
            raise ValueError(f"MXFP8 communication requires {asc_cls.__name__}, got {parent_cls}")
        return specialize(parent_cls)

    return factory


def resolve_mxfp8_deepep_dispatcher_factory(routed_config):
    from torchtitan.models.common.moe.token_dispatcher import DeepEPTokenDispatcher

    return _resolve_mxfp8_dispatcher_factory(
        routed_config, DeepEPTokenDispatcher, "asc_deepep", get_mxfp8_deepep_dispatcher_cls
    )


class _MXFP8DeepEPDispatch(torch.autograd.Function):
    """Communicate FP8 activations forward and high-precision input gradients backward."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx,
        activation,
        recv_qdata,
        recv_scale,
        recv_scores,
        counts,
        topk_idx,
        topk_scores,
        handle,
        buffer,
        quant_config,
    ):
        ctx.save_for_backward(topk_idx)
        ctx.handle, ctx.buffer = handle, buffer
        ctx.input_dtype, ctx.hidden = activation.dtype, activation.shape[1]
        ctx.block_size = quant_config.block_size
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(counts)
        routed = wire_tensor(
            recv_qdata,
            recv_scale,
            activation.dtype,
            quant_config,
            activation.requires_grad,
        )
        return routed, recv_scores, counts

    @staticmethod
    def backward(ctx, grad_routed, grad_scores, grad_counts):  # pyrefly: ignore [bad-override]
        if grad_routed is None and grad_scores is None:
            return (None,) * 10

        has_grad_routed = grad_routed is not None
        has_grad_scores = grad_scores is not None
        if grad_routed is None:
            grad_routed = grad_scores.new_zeros((grad_scores.numel(), ctx.hidden), dtype=ctx.input_dtype)
        else:
            grad_routed = dequantize_if_mxfp8(grad_routed, ctx.block_size)
        if grad_scores is None:
            grad_scores = grad_routed.new_empty((0,), dtype=torch.float32)
        (topk_idx,) = ctx.saved_tensors
        grad_x, grad_topk_weights = torch.ops.deepep.dispatch_backward(
            grad_routed, grad_scores, has_grad_scores, topk_idx, ctx.handle, ctx.buffer
        )
        # qdata/scale/received-score/counts are communication outputs; their VJP is
        # consumed here, while the input router score receives the routed gradient.
        return (
            grad_x.to(ctx.input_dtype) if has_grad_routed else None,
            None,
            None,
            None,
            None,
            None,
            grad_topk_weights if has_grad_scores else None,
            None,
            None,
            None,
        )


class _MXFP8DeepEPCombine(torch.autograd.Function):
    """Keep forward reduction in BF16/FP16; use a cached FP8 dispatch for its VJP."""

    @staticmethod
    def forward(  # pyrefly: ignore [bad-override]
        ctx, activation, num_permuted_tokens_src, handle, num_tokens, buffer, quant_config
    ):
        activation = dequantize_if_mxfp8(activation, quant_config.block_size)
        ctx.handle, ctx.buffer, ctx.quant_config = handle, buffer, quant_config
        # Only the dispatch-produced row count is needed in compiled backward.
        # Score multiplication and its saved tensors belong to the caller's graph.
        ctx.save_for_backward(num_permuted_tokens_src)
        return torch.ops.deepep.combine(activation, handle, num_tokens, num_permuted_tokens_src, buffer)

    @staticmethod
    def backward(ctx, grad_output):  # pyrefly: ignore [bad-override]
        (num_permuted_tokens_src,) = ctx.saved_tensors
        qdata, scale = quantize_payload(grad_output, ctx.quant_config)
        recv_qdata, recv_scale = torch.ops.deepep.dispatch_quantized_cached(
            qdata, scale, ctx.handle, num_permuted_tokens_src.shape[0], ctx.buffer
        )
        grad_input = wire_tensor(recv_qdata, recv_scale, grad_output.dtype, ctx.quant_config, grad_output.requires_grad)
        # The row-count source is metadata, not a differentiable combine operand.
        return grad_input, None, None, None, None, None


_mxfp8_deepep_dispatchers: dict[type[DeepEPTokenDispatcher], type[DeepEPTokenDispatcher]] = {}


def get_mxfp8_deepep_dispatcher_cls(parent_cls: type[DeepEPTokenDispatcher]) -> type[DeepEPTokenDispatcher]:
    """Specialize the CANN dispatcher selected by the high-precision override."""
    if parent_cls in _mxfp8_deepep_dispatchers:
        return _mxfp8_deepep_dispatchers[parent_cls]
    parent_config_cls = parent_cls.Config

    class MXFP8DeepEPTokenDispatcher(parent_cls):  # type: ignore[valid-type, misc]
        @dataclass(kw_only=True, slots=True)
        class Config(parent_config_cls):  # type: ignore[valid-type, misc]
            _activation_quant_config: MXQuantizeConfig

        def __init__(self, config: Config) -> None:
            super().__init__(config)
            self.activation_quant_config = config._activation_quant_config

        def dispatch_activation_exchange(
            self, x_td, topk_expert_ids_tk, topk_scores_tk, num_experts: int, num_local_experts: int, buffer
        ):
            # Transport produces detached payloads; the Function below owns the
            # logical activation/score VJP. Keep the original x and scores for apply.
            # This also avoids requiring autograd formulas on raw FP8/uint8 ops.
            with torch.no_grad():
                qdata, scale = quantize_payload(x_td, self.activation_quant_config)
                recv_qdata, recv_scale, recv_scores, counts, handle = torch.ops.deepep.dispatch_quantized(
                    qdata,
                    scale,
                    topk_expert_ids_tk,
                    topk_scores_tk,
                    num_experts,
                    num_local_experts,
                    buffer,
                )
            routed, recv_scores, counts = _MXFP8DeepEPDispatch.apply(
                x_td,
                recv_qdata,
                recv_scale,
                recv_scores,
                counts,
                topk_expert_ids_tk,
                topk_scores_tk,
                handle,
                buffer,
                self.activation_quant_config,
            )
            return routed, recv_scores, counts, handle

        def combine_activation_exchange(self, routed_output_rd, metadata, num_tokens, buffer):
            # The parent combine already applied scores using ordinary autograd.
            # MulBackward needs a plain tensor; experts with pre-W2 absorption
            # can consume the MXTensor gradient directly and reuse its FP8 data.
            if not self.absorb_router_scores:  # pyrefly: ignore [missing-attribute]
                routed_output_rd = DequantizeGradient.apply(routed_output_rd)
            return _MXFP8DeepEPCombine.apply(
                routed_output_rd,
                metadata.recv_scores,
                metadata.handle,
                num_tokens,
                buffer,
                self.activation_quant_config,
            )

    MXFP8DeepEPTokenDispatcher.__name__ = f"MXFP8{parent_cls.__name__}"
    MXFP8DeepEPTokenDispatcher.__qualname__ = f"MXFP8{parent_cls.__qualname__}"
    _mxfp8_deepep_dispatchers[parent_cls] = MXFP8DeepEPTokenDispatcher
    _mxfp8_deepep_dispatchers[MXFP8DeepEPTokenDispatcher] = MXFP8DeepEPTokenDispatcher
    return MXFP8DeepEPTokenDispatcher
