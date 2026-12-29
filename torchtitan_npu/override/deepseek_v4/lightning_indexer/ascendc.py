# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 BF16 indexer using the packed LI/SLIKG kernel pair."""

from contextlib import suppress
from dataclasses import dataclass

with suppress(ImportError):
    import cann_ops_transformer  # noqa: F401  (registers the fused operators)

import torch

from torchtitan_npu.models.deepseek_v4.compressor import InnerIndexer
from torchtitan_npu.override import _IS_A5
from torchtitan_npu.override.a3_workaround import A3KeyWorkaround
from torchtitan_npu.override.deepseek_v4.metadata import (
    AscV4Metadata,
    lightning_indexer_options,
)


def _uses_fp32_sort(indices: torch.Tensor) -> bool:
    return indices.device.type == "npu" and indices.dtype == torch.int32


def sort_indices_and_scores(
    indices: torch.Tensor,
    scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort top-k indices descending and align scores, keeping NPU sort on AI Core.

    CANN dispatches ``int32.sort`` to AI_CPU while ``float32.sort`` runs on AI Core.
    Compressed document-local indices (including ``-1`` padding) are exact in FP32
    up to ``2**24`` (~16.7M compressed keys).
    """
    if _uses_fp32_sort(indices):
        sorted_fp32, order = indices.float().sort(dim=-1, descending=True, stable=True)
        indices = sorted_fp32.to(indices.dtype)
    else:
        indices, order = indices.sort(dim=-1, descending=True)
    return indices, scores.gather(-1, order)


# Keep the vendor backward as an external call in A5 Inductor graphs. Its
# multi-output ABI must not be folded into a generated elementwise kernel.
_sparse_indexer_kl_grad_op: torch._ops.OpOverloadPacket | None = None
_indexer_ops: torch.library.Library | None = None
_indexer_ops_attempted = False


def register_sparse_indexer_kl_grad() -> torch._ops.OpOverloadPacket | None:
    """Register and return ``torchtitan_npu::sparse_indexer_kl_grad`` on A5.

    The op re-exports the vendor ``sparse_lightning_indexer_kl_loss_grad``
    under a ``torchtitan_npu`` namespace so A5 Inductor graphs keep the
    backward as an external call.  The registration is lazy and idempotent:
    it happens outside graph capture, because a ``torch.library`` define
    inside ``torch.compile`` tracing is not allowed.  Callers that compile a
    graph over the quantized Lightning Indexer resolve their backward op
    through this entry before forward.
    """
    global _sparse_indexer_kl_grad_op
    global _indexer_ops
    global _indexer_ops_attempted
    if _sparse_indexer_kl_grad_op is not None:
        return _sparse_indexer_kl_grad_op
    if _indexer_ops_attempted or not _IS_A5:
        return None
    _indexer_ops_attempted = True
    vendor_packet = getattr(torch.ops.cann_ops_transformer, "sparse_lightning_indexer_kl_loss_grad", None)
    if not isinstance(vendor_packet, torch._ops.OpOverloadPacket):
        return None
    existing = getattr(torch.ops.torchtitan_npu, "sparse_indexer_kl_grad", None)
    if isinstance(existing, torch._ops.OpOverloadPacket):
        _sparse_indexer_kl_grad_op = existing
        return _sparse_indexer_kl_grad_op
    vendor_grad_schema = str(vendor_packet.default._schema)

    def _vendor_sparse_lightning_indexer_kl_loss_grad(*args, **kwargs):
        # Forward to the vendor op through the ``torch.ops`` namespace so the
        # call keeps the vendor op's dispatch (device kernels and Meta) and the
        # external-call boundary in Inductor graphs.
        return torch.ops.cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad(*args, **kwargs)

    _indexer_ops = torch.library.Library("torchtitan_npu", "FRAGMENT")
    _indexer_ops.define("sparse_indexer_kl_grad(" + vendor_grad_schema.split("(", 1)[1])
    _indexer_ops.impl(
        "sparse_indexer_kl_grad", _vendor_sparse_lightning_indexer_kl_loss_grad, "CompositeExplicitAutograd"
    )
    _indexer_ops.impl("sparse_indexer_kl_grad", _vendor_sparse_lightning_indexer_kl_loss_grad, "Meta")
    _sparse_indexer_kl_grad_op = torch.ops.torchtitan_npu.sparse_indexer_kl_grad
    return _sparse_indexer_kl_grad_op


def registered_sparse_indexer_kl_grad() -> torch._ops.OpOverloadPacket | None:
    """Return the already-registered A5 compiled-backward op, if any.

    Never registers: this is the lookup used while ``torch.compile`` traces
    the backward, where a ``torch.library`` define is not allowed.
    """
    return _sparse_indexer_kl_grad_op


# Register the A5 external-call backward once at import, before any graph
# capture: every consumer of the shared selector (fused BF16 and quantized LI)
# reaches this module by import, and both backward paths then read the cache.
register_sparse_indexer_kl_grad()


class _LightningIndexerTND(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, w, topk, attention_metadata, options):  # pyrefly: ignore [bad-override]
        indices, scores = torch.ops.cann_ops_transformer.lightning_indexer(
            q, k, w, topk, metadata=attention_metadata.aicpu_metadata.lightning_indexer.fwd, return_value=1, **options
        )
        # Keep SMLA's accumulation order. Sort before saving the indices so SLIKG
        # sees exactly the slots used to compute SMLAG's teacher.
        indices, scores = sort_indices_and_scores(indices, scores)
        ctx.save_for_backward(q, k, w, indices)
        ctx.attention_metadata = attention_metadata
        ctx.options = options
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(indices)
        return indices, scores

    @staticmethod
    def backward(ctx, grad_indices, teacher):  # pyrefly: ignore [bad-override]
        if teacher is None:
            return (None,) * 6
        q, k, w, indices = ctx.saved_tensors
        metadata = ctx.attention_metadata.aicpu_metadata.lightning_indexer.bwd
        if metadata is None:
            raise ValueError("the fused selector needs the entry's backward metadata")
        grad_op = registered_sparse_indexer_kl_grad() if torch.compiler.is_compiling() else None
        if grad_op is None:
            grad_op = torch.ops.cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad
        dq, dk, dw, _ = grad_op(
            q=q,
            k=k,
            w=w,
            sparse_indices=indices,
            attn_softmax_l1_norm=teacher,
            metadata=metadata,
            **ctx.options,
        )
        return dq.to(q.dtype), dk.to(k.dtype), dw.to(w.dtype), None, None, None


class AscIndexerMixin:
    """Run the shared BF16 LightningIndexer and SLIKG on prepared TND operands."""

    index_topk: int

    def forward(self, idx_q, idx_k, idx_w, *, attention_metadata, options):
        indices, scores = _LightningIndexerTND.apply(
            idx_q, idx_k.unsqueeze(1), idx_w.float(), self.index_topk, attention_metadata, options
        )
        return indices.squeeze(1), scores.squeeze(1)


class AscInnerIndexer(AscIndexerMixin, InnerIndexer):
    """BF16 selection for V4 compressed sparse attention."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerIndexer.Config):
        pass

    def forward(self, idx_q, idx_k, idx_w, *, attention_metadata):  # pyrefly: ignore [bad-override]
        if not isinstance(attention_metadata, AscV4Metadata):
            raise TypeError("AscInnerIndexer requires the entry the fused attention built.")
        if attention_metadata.aicpu_metadata.lightning_indexer.fwd is None:
            raise ValueError("the fused selector needs the entry's forward metadata")
        assert attention_metadata.cmp_k is not None, "the selector needs the entry's pool"
        options = lightning_indexer_options(
            ratio=attention_metadata.ratio, q=attention_metadata.q, cmp_k=attention_metadata.cmp_k
        )
        return super().forward(
            idx_q,
            A3KeyWorkaround.indexer_keys(idx_k, attention_metadata, a5=_IS_A5).contiguous(),
            idx_w,
            attention_metadata=attention_metadata,
            options=options,
        )
