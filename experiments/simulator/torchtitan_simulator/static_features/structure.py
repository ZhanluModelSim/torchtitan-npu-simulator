# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resolved, tensor-free decoder structure consumed by all static feature rules."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class Parameter:
    """One unsharded device tensor. Names are relative to the decoder block or root."""

    name: str
    shape: tuple[int, ...]
    role: str = ""
    tp_axis: int | None = None
    fp32: bool = False

    @property
    def elements(self) -> int:
        return prod(self.shape)


@dataclass(frozen=True, kw_only=True)
class Projections:
    """Matrix elements, before multiplying by the number of rows that consume each weight."""

    attention: int
    ffn: int  # Dense FFN or router and shared experts.
    experts: int = 0  # All resident routed experts.
    absorption: int = 0
    compressor: int = 0
    index_compressor: int = 0
    indexer: int = 0
    pooled_key: int = 0
    mhc: int = 0
    engram_gate: int = 0

    @classmethod
    def count(cls, parameters: tuple[Parameter, ...]) -> Projections:
        counts: Counter[str] = Counter()
        for p in parameters:
            if p.role:
                counts[p.role] += p.elements
        return cls(**counts)


@dataclass(frozen=True, kw_only=True)
class AttentionSpec:
    heads: int
    q_rank: int
    qk: int
    value: int
    rope: int
    groups: int = 1
    window: int = 0
    ratio: int = 0
    # DSA contracts Q_nope before attention and expands latent O afterwards.
    nope: int = 0
    output: int = 0
    index_heads: int = 0
    index_dim: int = 0
    topk: int = 0
    mode: str = "none"  # none, full, reindex or reuse
    kv_source: int | None = None
    index_source: int | None = None
    # The logical candidate pool in the recipe. AscInnerIndexer scores the entire prefix.
    recipe_candidate_limit: int | None = None
    hierarchical: bool = False

    @property
    def kind(self) -> str:
        if self.nope:
            return "DSA"
        if self.index_source is not None:
            return "CSA"
        return "HCA" if self.kv_source is not None else "SWA"

    @property
    def owns_index(self) -> bool:
        return self.mode in ("full", "reindex")


@dataclass(frozen=True, kw_only=True)
class Block:
    attention: AttentionSpec
    parameters: tuple[Parameter, ...]
    matrices: Projections
    params: int  # Device parameters, excluding any host-only embedding table.
    width: int  # Dense or single routed expert intermediate width.
    experts: int = 0
    dispatch_scores: bool = False
    shared_width: int = 0
    top_k: int = 0
    fp32_mhc_inputs: int = 0
    hash_table_bytes: int = 0
    host_params: int = 0
    host_columns: int = 0
    engram_width: int = 0


@dataclass(frozen=True, kw_only=True)
class ModelStructure:
    dim: int
    vocab_size: int
    streams: int
    embedding_params: int
    head_params: int  # Includes final norm and, when present, the learned mHC head.
    lm_head: int
    hc_head: int
    layers: tuple[Block, ...]
    root: tuple[Parameter, ...]
    loss_chunks: int = 8
    fsdp_reshard_after_forward: str = "default"

    @property
    def dsa(self) -> bool:
        return bool(self.layers[0].attention.nope)

    @property
    def hierarchical(self) -> bool:
        return self.layers[0].attention.hierarchical
