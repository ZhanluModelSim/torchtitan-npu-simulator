# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Causal attention, sparse selection and projections for one decoder layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .structure import Block, ModelStructure


@dataclass(frozen=True)
class Batch:
    size: int
    seq: int
    element_bytes: int
    tp: int = 1
    cp: int = 1
    ep: int = 1
    offset: int = 0

    @property
    def tokens(self) -> int:
        return self.size * self.seq

    def pairs(self, group: int = 1, cap: int | None = None) -> int:
        """Subtract causal prefixes for this contiguous CP query interval."""

        def prefix(end: int) -> int:
            length = end if cap is None else min(end, cap * group)
            blocks, tail = divmod(length, group)
            return group * blocks * (blocks - 1) // 2 + blocks * (tail + 1) + (end - length) * (cap or 0)

        return self.size * (prefix(self.offset + self.seq) - prefix(self.offset))


@dataclass(frozen=True)
class Attention:
    kind: str
    forward: dict[str, int]
    saved_bytes: int
    pairs: int
    index_pairs: int
    selected_index_pairs: int = 0
    # DSA selection is detached. Only the selected slots feed the auxiliary gradient.
    backward_adjustment: int = 0
    selection_bytes: int = 0
    shared_kv_bytes: int = 0


def _scores(pairs: int, heads: int, width: int) -> int:
    return 2 * pairs * heads * width


def compressed(block: Block, b: Batch, index: int) -> Attention:
    """Window plus optional main KV. Matrix rows and pair counts have different domains."""
    a, m = block.attention, block.matrices
    t, width = b.tokens, a.qk
    indexed = a.index_source is not None
    # AscInnerIndexer ignores the recipe candidate mask even on Reindex layers.
    pooled = b.pairs(a.ratio, a.topk if indexed else None) if a.kv_source is not None else 0
    pairs = b.pairs(cap=a.window) + pooled
    candidates = b.pairs(a.ratio) if a.owns_index else 0
    rows = b.size * (b.seq // a.ratio) if a.kv_source == index else 0
    carry = b.size * 4 if b.offset and a.ratio == 4 and not a.hierarchical else 0
    index_proj = 2 * (t * m.indexer + rows * m.pooled_key)
    forward = {
        "attention_projections": 2 * t * m.attention,
        "attention_qk_pv": _scores(pairs, a.heads, width + a.value),
        "compressor_and_index_projections": 2 * (t + carry) * m.compressor + index_proj,
        "indexer_scores": _scores(candidates, a.index_heads, a.index_dim),
    }
    # Fused attention retains low-rank Q, Q, shared KV, O and FP32 row LSE.
    saved = t * (a.q_rank + 2 * a.heads * width + width) * b.element_bytes + t * a.heads * 4
    kv_bytes = rows * b.cp * width * b.element_bytes
    saved += b.size * min(b.offset, a.window - 1) * width * b.element_bytes
    adjustment = selection = 0
    if a.owns_index:
        # Both fused selectors retain fixed-width int32 indices, FP32 scores
        # and head weights, plus the gathered index keys (once at their source).
        selection = t * a.topk * 4
        saved += t * a.index_heads * (a.index_dim * b.element_bytes + 4) + 2 * selection
        kv_bytes += rows * b.cp * a.index_dim * b.element_bytes
        if a.hierarchical:
            # The native hierarchical indexer detaches x, qr and pooled latent.
            # Only selected logits require Q/K gradients. All consumers share the scores.
            adjustment = 2 * (_scores(pooled, a.index_heads, a.index_dim) - forward["indexer_scores"]) - index_proj
    return Attention(
        a.kind,
        forward,
        saved + kv_bytes,
        pairs,
        candidates,
        pooled if a.owns_index else 0,
        adjustment,
        selection,
        kv_bytes,
    )


def sparse_mla(block: Block, b: Batch) -> Attention:
    """Absorbed MLA. Shared layers still project Q/KV and execute sparse QK and PV."""
    a, m = block.attention, block.matrices
    t, h = b.tokens, a.heads
    pairs = b.pairs(cap=a.topk)
    forward = {
        "attention_projections": 2 * t * m.attention,
        "mla_absorption": 2 * t * m.absorption,
        "attention_qk_pv": _scores(pairs, h, a.qk + a.value),
    }
    # Latent Q, shared KV and O, inputs to both batched linears, row max and sum.
    saved = t * b.element_bytes * (a.q_rank + h * (a.nope + a.qk + a.value + a.output) + b.cp * a.qk) + 8 * t * h
    if not a.owns_index:
        return Attention(a.kind, forward, saved, pairs, 0)

    ih, width = a.index_heads, a.index_dim
    candidates = b.pairs()
    forward["indexer_projections"] = 2 * t * m.indexer
    forward["indexer_scores"] = _scores(candidates, ih, width)
    # Indexer inputs are detached, so projections only compute dW. The fused KL
    # backward reconstructs selected teacher/student logits and computes dQ and dK.
    auxiliary = _scores(pairs, h, a.qk) + 3 * _scores(pairs, ih, width)
    adjustment = auxiliary - forward["indexer_projections"] - 2 * forward["indexer_scores"]
    # The fused indexer allocates top-k slots even for a short causal prefix.
    selection = 4 * t * a.topk
    saved += t * b.element_bytes * (ih * width + b.cp * width + ih) + selection
    return Attention(a.kind, forward, saved, pairs, candidates, pairs, adjustment, selection)


def indexer_work(g: ModelStructure, b: Batch, layers: list[Attention]) -> dict[str, int]:
    """Report fixed transforms separately from the trainable projections and score products."""
    selected = gradient = rotations = 0
    recipe_pairs = recipe_scores = 0
    for block, result in zip(g.layers, layers, strict=True):
        a = block.attention
        if not a.owns_index:
            continue
        selected += result.selected_index_pairs
        gradient += 2 * _scores(result.selected_index_pairs, a.index_heads, a.index_dim)
        if a.hierarchical:
            pairs = b.pairs(a.ratio, a.recipe_candidate_limit)
            recipe_pairs += pairs
            recipe_scores += _scores(pairs, a.index_heads, a.index_dim)
        else:
            keys = b.size * (b.seq // a.ratio) if a.ratio else b.tokens
            rotations += 2 * (b.tokens * a.index_heads + keys) * a.index_dim**2
    work = {
        "selected_pairs_before_heads": selected,
        "selected_qk_gradient_flops": gradient,
        "hadamard_forward_flops": rotations,
        "hadamard_backward_flops": rotations,
    }
    if g.hierarchical:
        work["recipe_candidate_pairs_before_heads"] = recipe_pairs
        work["recipe_indexer_score_flops"] = recipe_scores
    return work
