# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Portions derived from TorchTitan Qwen3.8 Flash-Next.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from .layers import Qwen4RMSNorm, apply_rotary
from .sequence import gather_sequence


@dataclass(frozen=True, slots=True)
class AttentionSpan:
    queries: slice
    keys: slice
    prefix: int


def attention_spans(sequence, dense_limit):
    """Find the document prefixes reached by the local contiguous CP shard."""
    length = sequence.positions.size(-1)
    start, end = sequence.start, sequence.start + sequence.local_length
    rows = []
    indexed = False
    for boundaries in sequence.document_starts or ((),) * sequence.positions.size(0):
        spans = []
        for left, right in pairwise((0, *boundaries, length)):
            indexed |= right - left > dense_limit
            first, last = max(start, left), min(end, right)
            if first < last:
                spans.append(AttentionSpan(slice(first - start, last - start), slice(left, last), first - left))
        rows.append(spans)
    return rows, indexed


class Qwen4Indexer(nn.Module):
    """Score pooled document-local blocks with bounded, batched GEMMs."""

    query_chunk_size = 1024
    # FP32 score workspace per chunk, even for a single long document.
    max_score_elements = 16 * 1024 * 1024

    def __init__(self, config):
        super().__init__()
        self.num_heads = config.indexer_n_heads
        self.head_dim = config.indexer_head_dim
        self.group_size = config.indexer_compress_ratio
        self.block_budget = config.indexer_budget // self.group_size
        self.dense_limit = config.indexer_budget + self.group_size - 1
        self.index_qk_proj = nn.Linear(config.hidden_size, (self.num_heads + 1) * self.head_dim, bias=False)
        self.q_layernorm = Qwen4RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.head_dim, config.rms_norm_eps)
        # The published token loss does not train the discrete block selector.
        self.requires_grad_(False)

    @torch.no_grad()
    def project(self, hidden, rotary, mesh):
        cos, sin = rotary
        query, key = self.index_qk_proj(hidden).split((self.num_heads * self.head_dim, self.head_dim), dim=-1)
        query = self.q_layernorm(query.unflatten(-1, (self.num_heads, self.head_dim)))
        query = apply_rotary(query, cos, sin)
        keys_and_rope = torch.cat((key, cos, sin), dim=-1)
        if mesh is not None:
            keys_and_rope = gather_sequence(keys_and_rope, mesh)
        return query, keys_and_rope

    @torch.no_grad()
    def mask(self, query, key_states):
        """Select keys inside one document prefix ending at the last local query."""
        length = key_states.size(0)
        num_queries = query.size(0)
        prefix = length - num_queries
        dense_rows = min(num_queries, max(0, self.dense_limit - prefix))
        token_ids = torch.arange(length, device=query.device, dtype=torch.int32)
        visible = token_ids[prefix:, None] + 1
        if dense_rows == num_queries:
            return token_ids < visible

        block_size = self.group_size
        blocks = length // block_size
        rope_dim = (key_states.size(-1) - self.head_dim) // 2
        # Pool each complete block once, then rotate it at the block start.
        grouped = key_states[: blocks * block_size].unflatten(0, (blocks, block_size))
        keys, cos, sin = grouped.split((self.head_dim, rope_dim, rope_dim), dim=-1)
        pooled = self.k_layernorm(keys.float().mean(dim=1).to(keys.dtype))
        keys = apply_rotary(pooled.unsqueeze(1), cos[:, 0], sin[:, 0]).squeeze(1).float()
        block_ids = torch.arange(blocks, device=query.device, dtype=torch.int32)
        budget = self.block_budget
        chunk = min(self.query_chunk_size, max(1, self.max_score_elements // (self.num_heads * blocks)))
        selected = torch.empty((num_queries, length), dtype=torch.bool, device=query.device)
        selected[:dense_rows] = token_ids < visible[:dense_rows]
        for start in range(dense_rows, num_queries, chunk):
            stop = min(start + chunk, num_queries)
            candidates = (prefix + stop) // block_size
            end = visible[start:stop]
            complete = end // block_size
            valid = block_ids[:candidates] < complete
            queries = query[start:stop].flatten(0, 1).float()
            dots = torch.mm(queries, keys[:candidates].T)
            scores = dots.relu_().unflatten(0, (-1, self.num_heads)).sum(dim=1)
            scores.masked_fill_(~valid, -torch.inf)
            cutoff = scores.topk(budget, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
            above = scores > cutoff
            ties = (scores == cutoff) & valid
            # Order cutoff ties by their position so CP shards select the same
            # blocks as an unsharded query with a longer physical K/V tensor.
            slots = budget - above.sum(-1, keepdim=True, dtype=torch.int32)
            blocks_kept = above | (ties & (ties.cumsum(-1, dtype=torch.int32) <= slots))
            # Expand whole blocks as one tensor operation on Ascend.
            keeps = blocks_kept.unsqueeze(-1).expand(-1, -1, block_size).flatten(1)
            keeps = F.pad(keeps, (0, length - candidates * block_size))
            tail = (token_ids >= complete * block_size) & (token_ids < end)
            selected[start:stop] = keeps | tail
        return selected


class Qwen4Attention(nn.Module):
    """Qwen4 gated GQA using PyTorch SDPA on each active document prefix."""

    def __init__(self, config, *, indexed):
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.dropout = config.attention_dropout
        width = config.hidden_size
        bias = config.attention_bias
        self.q_proj = nn.Linear(width, 2 * self.heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.heads * self.head_dim, width, bias=bias)
        self.q_norm = Qwen4RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, config.rms_norm_eps)
        if indexed:
            self.indexer = Qwen4Indexer(config)

    def forward(self, hidden, rotary, sequence, spans, needs_index):
        cos, sin = rotary
        query, gate = self.q_proj(hidden).unflatten(-1, (self.heads, 2 * self.head_dim)).chunk(2, dim=-1)
        key = self.k_proj(hidden).unflatten(-1, (self.kv_heads, self.head_dim))
        value = self.v_proj(hidden).unflatten(-1, (self.kv_heads, self.head_dim))
        query = apply_rotary(self.q_norm(query), cos, sin)
        key = apply_rotary(self.k_norm(key), cos, sin)
        if sequence.mesh is not None:
            key, value = gather_sequence(torch.cat((key, value), dim=-1), sequence.mesh).chunk(2, dim=-1)
        index = None
        if needs_index and hasattr(self, "indexer"):
            index = self.indexer.project(hidden, rotary, sequence.mesh)
        rows = []
        for row, documents in enumerate(spans):
            outputs = []
            for span in documents:
                q = query[row, span.queries]
                k, v = key[row, span.keys], value[row, span.keys]
                mask = None
                if index is not None and k.size(0) > self.indexer.dense_limit:
                    mask = self.indexer.mask(index[0][row, span.queries], index[1][row, span.keys])
                elif span.prefix:
                    qpos = torch.arange(q.size(0), device=q.device) + span.prefix
                    mask = torch.arange(k.size(0), device=q.device) <= qpos[:, None]
                out = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    attn_mask=mask,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=mask is None,
                    enable_gqa=self.heads != self.kv_heads,
                )
                outputs.append(out.squeeze(0).transpose(0, 1))
            rows.append(torch.cat(outputs, dim=0))
        return self.o_proj((torch.stack(rows) * gate.sigmoid()).flatten(-2))
