# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchAO-NPU QuantLightningIndexer module behavior."""

__all__ = [
    "QuantizedLightningIndexerInputs",
    "quantized_lightning_indexer_forward",
]

from dataclasses import dataclass

import torch

from torchao_npu.ops.li_ops import quant_lightning_indexer

# Importing the shared selector module registers the A5 compiled-backward op
# (see ``register_sparse_indexer_kl_grad`` in that module) before torch.compile
# traces the backward; the lookup below only reads that registered op.
try:  # pragma: no cover - torchtitan_npu is optional for standalone torchao_npu use
    from torchtitan_npu.override.deepseek_v4.lightning_indexer.ascendc import (
        registered_sparse_indexer_kl_grad as _registered_sparse_indexer_kl_grad,
    )
except ImportError:  # pragma: no cover
    _registered_sparse_indexer_kl_grad = None


@dataclass(frozen=True, slots=True)
class QuantizedLightningIndexerInputs:
    """Host-normalized inputs consumed by the quantized LI kernel."""

    query: torch.Tensor
    key: torch.Tensor
    weights: torch.Tensor
    topk: int
    metadata: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    cmp_residual_k: torch.Tensor
    backward_metadata: torch.Tensor | None = None
    seqused_q: torch.Tensor | None = None
    seqused_k: torch.Tensor | None = None


class _QuantLightningIndexerTND(torch.autograd.Function):
    """Keep quantized selection attached to the BF16 SLIKG teacher edge."""

    @staticmethod
    def forward(ctx, query, key, weights, inputs, config):  # pyrefly: ignore [bad-override]
        ctx.set_materialize_grads(False)
        indices, scores = quant_lightning_indexer(
            query,
            key,
            weights,
            config.query_config,
            config.key_config,
            topk=inputs.topk,
            quant_mode=config.quant_mode,
            layout_q=config.layout_q,
            layout_k=config.layout_k,
            mask_mode=config.mask_mode,
            cmp_ratio=config.cmp_ratio,
            cu_seqlens_q=inputs.cu_seqlens_q,
            cu_seqlens_k=inputs.cu_seqlens_k,
            seqused_q=inputs.seqused_q,
            seqused_k=inputs.seqused_k,
            cmp_residual_k=inputs.cmp_residual_k,
            metadata=inputs.metadata,
        )
        indices, order = indices.sort(dim=-1, descending=True)
        scores = scores.gather(-1, order).float().masked_fill(indices < 0, -torch.inf)
        ctx.save_for_backward(query, key, weights, indices)
        ctx.inputs = inputs
        ctx.config = config
        ctx.mark_non_differentiable(indices)
        return indices, scores

    @staticmethod
    def backward(ctx, grad_indices, teacher):  # pyrefly: ignore [bad-override]
        del grad_indices
        if teacher is None:
            raise RuntimeError("Quantized LI backward is missing the teacher gradient from sparse attention")
        query, key, weights, indices = ctx.saved_tensors
        inputs, config = ctx.inputs, ctx.config
        if inputs.backward_metadata is None:
            raise RuntimeError("Quantized LI training requires the SLIKG backward record")
        compiled_grad = None
        if torch.compiler.is_compiling() and _registered_sparse_indexer_kl_grad is not None:
            # Only look up the A5 external-call op registered at module load; no
            # torch.library define here, since this runs while torch.compile traces.
            compiled_grad = _registered_sparse_indexer_kl_grad()
        grad_op = (
            compiled_grad
            if isinstance(compiled_grad, torch._ops.OpOverloadPacket)
            else torch.ops.cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad
        )
        dq, dk, dw, _ = grad_op(
            q=query,
            k=key,
            w=weights,
            sparse_indices=indices,
            attn_softmax_l1_norm=teacher,
            metadata=inputs.backward_metadata,
            cu_seqlens_q=inputs.cu_seqlens_q,
            cu_seqlens_k=inputs.cu_seqlens_k,
            seqused_q=inputs.seqused_q,
            seqused_k=inputs.seqused_k,
            cmp_residual_k=inputs.cmp_residual_k,
            layout_q=config.layout_q,
            layout_k=config.layout_k,
            mask_mode=config.mask_mode,
            cmp_ratio=config.cmp_ratio,
        )
        return dq.to(query.dtype), dk.to(key.dtype), dw.to(weights.dtype), None, None


def quantized_lightning_indexer_forward(self, idx_q, idx_k, idx_w, *, attention_metadata):
    """Run quantized LI with the fused attention's teacher gradient carrier."""

    config = self._torchao_npu_module_swap_config
    if config.input_adapter is None:
        raise RuntimeError("Quantized LI requires a host input adapter")
    inputs = config.input_adapter(self, idx_q, idx_k, idx_w, attention_metadata)
    indices, scores = _QuantLightningIndexerTND.apply(inputs.query, inputs.key, inputs.weights, inputs, config)
    return indices.squeeze(1), scores.squeeze(1)
