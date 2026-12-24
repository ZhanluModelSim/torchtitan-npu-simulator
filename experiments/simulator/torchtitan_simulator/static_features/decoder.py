# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compose each decoder layer from its attention, FFN and residual structure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .attention import Attention, Batch, compressed, sparse_mla

if TYPE_CHECKING:
    from .structure import Block, ModelStructure


@dataclass(frozen=True)
class FeedForward:
    kind: str
    expert_params: int
    flops: int
    saved_bytes: int


def _ffn(block: Block, b: Batch, dim: int) -> FeedForward:
    m = block.matrices
    if not block.experts:
        return FeedForward("dense_ffn", 0, 2 * b.tokens * m.ffn, 2 * b.tokens * block.width * b.element_bytes // b.tp)
    # Only top_k experts are active on a row. All routed weights remain resident.
    active = m.ffn + m.experts // block.experts * block.top_k // b.tp
    dispatched = b.tokens // b.tp if b.ep > 1 else b.tokens
    intermediate = 2 * b.tokens * (block.top_k * block.width + block.shared_width) // b.tp
    saved = b.element_bytes * (dispatched * block.top_k * dim + intermediate)
    return FeedForward("moe", m.experts, 2 * b.tokens * active, saved)


@dataclass(frozen=True)
class Layer:
    attention: Attention
    ffn: FeedForward
    params: int
    forward: dict[str, int]
    boundary_bytes: int
    intermediate_bytes: int
    workspace_bytes: int
    hash_table_bytes: int


def layer(g: ModelStructure, b: Batch, index: int) -> Layer:
    block = g.layers[index]
    m = block.matrices
    ffn = _ffn(block, b, g.dim)
    attn = sparse_mla(block, b) if block.attention.nope else compressed(block, b, index)
    forward = {ffn.kind: ffn.flops, **attn.forward}
    local_tokens = b.tokens // b.tp
    boundary = local_tokens * g.dim * g.streams * b.element_bytes
    if m.mhc:
        forward["mhc_projections"] = 2 * local_tokens * m.mhc
    # Each unfused mHC projection retains an FP32 input for its weight gradient.
    # An FP32 first input aliases the layer boundary unless Engram has transformed it.
    mhc_inputs = block.fp32_mhc_inputs
    if mhc_inputs and b.element_bytes == 4 and not m.engram_gate:
        mhc_inputs -= 1
    mhc_saved = mhc_inputs * local_tokens * g.dim * g.streams * 4
    gate = 0
    if m.engram_gate:
        forward["engram_gate"] = 2 * b.tokens * m.engram_gate
        gate = b.tokens * (block.engram_width + (g.streams + 1) * g.dim) * b.element_bytes

    # Shared values cross checkpoint boundaries once at their producer. A rescore
    # replaces the index table but can keep using the preceding shared KV.
    retained = 0
    if index + 1 < len(g.layers):
        following = g.layers[index + 1].attention
        if following.index_source == index:
            retained += attn.selection_bytes * (2 if following.hierarchical else 1)
        if following.kv_source == index:
            retained += attn.shared_kv_bytes
    workspace = max(attn.saved_bytes - retained, ffn.saved_bytes, gate) + mhc_saved
    saved = attn.saved_bytes + ffn.saved_bytes + gate + mhc_saved - retained
    return Layer(attn, ffn, block.params, forward, boundary + retained, saved, workspace, block.hash_table_bytes)


def vector_work(g: ModelStructure, b: Batch, index: int, layer: Layer) -> dict[str, tuple[int, int]]:
    """Leading scalar operations (forward, backward), excluding reductions of order one per row."""
    block = g.layers[index]
    a = block.attention
    # Count the two residual RMSNorms on local tokens and the latent norms on gathered tokens.
    norm = 2 * (b.tokens // b.tp) * g.dim + b.tokens * (a.q_rank + a.value)
    if not a.nope and not a.hierarchical:
        norm += b.tokens * a.heads * a.qk
    positions = layer.attention.pairs * a.heads
    # Main query, shared key and, for compressed attention, inverse rotation on O.
    rope = b.tokens * a.rope * (1 + (1 if a.nope else 2) * a.heads)
    width = block.top_k * block.width + block.shared_width if block.experts else block.width
    gated = b.tokens * width // b.tp
    return {
        "rms_norm": (4 * norm, 8 * norm),
        "softmax": (5 * positions, 4 * positions),
        "rope": (3 * rope, 3 * rope),
        "swiglu": (5 * gated, 8 * gated),
    }
