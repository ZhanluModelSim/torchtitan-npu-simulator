# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Upstream compressor references and the NPU selector/reference helpers."""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch_remat as remat
from attn_gym.sparse import lightning_indexer
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing
from torchtitan.models.base.module import Module
from torchtitan.models.deepseek_v4 import compressor as v4_compressor
from torchtitan.models.deepseek_v4.attention import _packed_cu_seqlens
from torchtitan.models.deepseek_v4.compressor import (
    _hadamard,
)

from torchtitan_npu.models.common.document_intervals import document_intervals


class Compressor(v4_compressor.Compressor):
    """Accept the same packed-document metadata as the other attention components."""

    @dataclass(kw_only=True, slots=True)
    class Config(v4_compressor.Compressor.Config):
        pass

    def forward(self, x, positions, cu_seqlens=None, *, attention_metadata=None):
        if cu_seqlens is None:
            cu_seqlens = _packed_cu_seqlens(attention_metadata)
        return self._compress(x, positions, cu_seqlens)

    def _compress(self, x, positions, cu_seqlens):
        return super().forward(x, positions, cu_seqlens)


class Indexer(v4_compressor.Indexer):
    """Project indexer inputs and select the slots consumed by sparse attention."""

    @dataclass(kw_only=True, slots=True)
    class Config(v4_compressor.Indexer.Config):
        inner_indexer: "InnerIndexer.Config"

    def __init__(self, config: Config):
        super().__init__(config)
        self.inner_indexer = config.inner_indexer.build()

    @staticmethod
    def _rotate_activation(x):
        # A cached FakeTensor belongs to one make_fx trace. Materialize the shared
        # constant outside tracing before the upstream rotation reads its cache;
        # Dynamo skips unset_fake_temporarily and traces _hadamard directly.
        if not torch.compiler.is_compiling():
            with unset_fake_temporarily(), disable_proxy_modes_tracing():
                _hadamard(x.size(-1), dtype=x.dtype, device=x.device)
        return v4_compressor.Indexer._rotate_activation(x)

    def forward(self, x, qr, *, positions, cu_seqlens=None, attention_metadata=None):
        q = self.wq_b(qr).view(x.size(0), self.num_index_heads, self.head_dim)
        remat.recompute_needs_tensor(q)
        idx_q = self._rotate_activation(self.rope(q, positions=positions))
        idx_k = self._rotate_activation(
            self.compressor(x, positions=positions, cu_seqlens=cu_seqlens, attention_metadata=attention_metadata)
        )
        weights = self.weights_proj(x)
        remat.recompute_needs_tensor(weights)
        idx_w = weights * (self.softmax_scale * self.num_index_heads**-0.5)
        return self.inner_indexer(idx_q, idx_k, idx_w, attention_metadata=attention_metadata)


def select_compressed_slots(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    idx_w: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """The reference selection: Attention Gym's packed ``lightning_indexer``.

    The operator applies each query's own document's causal limit itself and numbers the picks
    inside that document -- the numbering ``gather_attn`` reads -- so nothing rebases them here.
    Every row it cannot fill comes back as ``-1``, and the packed gather only reads entries
    inside the query's own document pool, so an empty pool can never name its neighbour's row.
    Keep the pinned TorchTitan reference's input dtype and scale so score rounding
    and slot order match. The slot width is bounded by the longest document's pool.
    """
    max_document_slots = int(torch.diff(cu_seqlens_k).max()) if cu_seqlens_k.numel() > 1 else 0
    if max_document_slots == 0:
        return idx_q.new_empty((idx_q.shape[0], 0), dtype=torch.int32)
    return lightning_indexer(
        idx_q.unsqueeze(0),
        idx_k.unsqueeze(0),
        idx_w.unsqueeze(0),
        min(topk, max_document_slots),
        causal=True,
        compress_ratio=4,
        cu_seqlens=cu_seqlens.contiguous(),
        cu_seqlens_k=cu_seqlens_k.contiguous(),
        impl="reference",
    ).squeeze(0)


def student_logits_at_picks(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    idx_w: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
) -> torch.Tensor:
    """The per-head scores at a document-local selection: the pass that carries gradient.

    The selection itself is discrete, so only the picks can be scored differentiably -- and a
    selection that returns indices alone leaves nothing to gather them from, which is why this
    is a pass of its own rather than a by-product of the selection.  ``topk_indices`` is
    renumbered onto the row-wide entries the pooled keys are stored in; a ``-1`` slot is
    gathered harmlessly and marked ``-inf``, the value a softmax drops. The reference path
    requires ``B == 1``, so the key axis is squeezed. Returns ``[1, L, K]``, head-summed and in
    the model's own score scale for the distillation loss.

    This is the pass ``InnerIndexer`` returns beside the selection, and the fused
    selector's backward consumes the same quantity: at the picks, the student logits are the
    only differentiable edge of the selection.
    """
    if topk_indices.shape[-1] == 0:
        return (idx_q.sum(-1) * idx_w).sum(-1, keepdim=True)[:, :0] + idx_k.sum() * 0
    pool_start_T1, _, _ = document_intervals(cu_seqlens, cu_seqlens_k, num_tokens=idx_q.size(0))
    picked_TKDi = idx_k[(topk_indices + pool_start_T1).clamp_min(0)]
    scores_THK = torch.einsum("thd,tkd->thk", idx_q, picked_TKDi)
    weighted_THK = scores_THK.relu() * idx_w.unsqueeze(-1)
    return weighted_THK.sum(dim=1).masked_fill(topk_indices < 0, -torch.inf)


class InnerIndexer(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        index_topk: int

    def __init__(self, config: Config):
        super().__init__()
        self.index_topk = config.index_topk
        self.return_scores = True

    def forward(self, idx_q, idx_k, idx_w, *, attention_metadata):
        """Select the compressed slots and score them differentiably.

        Returns document-local indices and the corresponding student logits. Native CSA can
        skip the logits when its auxiliary objective is disabled.
        """
        # Native TorchTitan metadata includes the longest document for the CSA top-k bound.
        documents = getattr(attention_metadata, "documents", attention_metadata)
        if documents is not None or attention_metadata is None:
            with spmd.no_typecheck():
                return v4_compressor.Indexer.select(
                    idx_q,
                    idx_k,
                    idx_w,
                    max_seqlen=idx_q.size(0) if documents is None else documents.max_k,
                    ratio=4,
                    topk=self.index_topk,
                    cu_seqlens=None if documents is None else documents.cu_seq_q,
                    return_scores=self.training and self.return_scores,
                )
        if attention_metadata.ratio <= 1:
            raise ValueError("InnerIndexer requires a compressed geometry (ratio > 1).")
        cu_seqlens = attention_metadata.q.cu_seqlens
        cmp_frame = attention_metadata.cmp_k
        if cmp_frame is None:
            raise ValueError("a compressed geometry needs the entry's compressed frame")
        cu_seqlens_k = cmp_frame.cu_seqlens
        # Selection is discrete: it carries no gradient.  The operator's order is kept as-is
        # for the reference path; the fused selector emits the canonical descending order
        # (see the module docstring), so the two paths agree on the *set* and on ``-1``.
        with torch.no_grad():
            topk_indices = select_compressed_slots(
                idx_q,
                idx_k,
                idx_w,
                cu_seqlens,
                cu_seqlens_k,
                self.index_topk,
            )
        topk_scores = student_logits_at_picks(
            idx_q,
            idx_k,
            idx_w,
            topk_indices,
            cu_seqlens,
            cu_seqlens_k,
        )
        return topk_indices, topk_scores
