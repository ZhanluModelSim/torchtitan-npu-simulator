"""Block-indexed sparse attention with a normalized positive linear kernel.

This reference retains all clean K/V, indexes their completed blocks, and gathers
selected token rows. The hard selection is discrete; selected block scores also
weight the kernel, giving the learned index projections a gradient.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class RetrievalCache:
    key: torch.Tensor  # [B, KV heads, clean length, head dim], after RoPE
    value: torch.Tensor
    block_index: torch.Tensor  # [B, completed blocks, index dim]
    partial_index_sum: torch.Tensor | None  # [B,index dim], fp32

    @property
    def length(self) -> int:
        return self.key.shape[2]


def run_gated_retrieval_tiles(
    qf: torch.Tensor,
    clean_kf: torch.Tensor,
    clean_v: torch.Tensor,
    noisy_kf: torch.Tensor,
    noisy_v: torch.Tensor,
    iq: torch.Tensor,
    block_index: torch.Tensor,
    block_size: int,
    window: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fusion boundary for the no-pruning training retrieval tiles.

    Default path: the reference's own tiled eager operations below (per-tile
    score/gate/normalize linear-attention einsums). The simulator's opt-in
    fusion replaces exactly this function with a single fused boundary op;
    the math is unchanged either way (Katharopoulos et al. 2020 positive
    features with per-block sigmoid gates, GLA-style chunked evaluation).
    """
    b, hkv, groups, total_q, _ = qf.shape
    hq = hkv * groups
    offset = total_q // 2
    device = qf.device
    tile = max(1, 256 // block_size) * block_size
    out = []
    for noisy in (True, False):
        base = 0 if noisy else offset
        for lo in range(0, offset, tile):
            hi = min(lo + tile, offset)
            query_pos = torch.arange(lo, hi, device=device)
            limits = query_pos // block_size * block_size if noisy else query_pos + 1
            end = (hi - 1) // block_size * block_size if noisy else hi
            remote = max(0, end - window) // block_size
            key_pos = torch.arange(end, device=device)
            mask = key_pos[None, :] < limits[:, None]
            qrows = qf[:, :, :, base + lo : base + hi]
            weights = torch.einsum("bhgqf,bhkf->bhgqk", qrows, clean_kf[:, :, :end])
            if remote:
                summary = block_index[:, :remote].to(iq.dtype).float()
                scores = torch.einsum("bqi,bri->bqr", iq[:, base + lo : base + hi].float(), summary)
                scores = (scores / math.sqrt(iq.shape[-1])).sigmoid()
                remote_rows = remote * block_size
                remote_limit = (limits - window).clamp_min(0) // block_size
                older = torch.arange(remote, device=device)[None, :] < remote_limit[:, None]
                gates = torch.where(older[None], scores, 1).repeat_interleave(block_size, dim=-1)
                weights = torch.cat(
                    (weights[..., :remote_rows] * gates[:, None, None], weights[..., remote_rows:]), dim=-1
                )
            weights = weights.masked_fill(~mask[None, None, None], 0)
            den = weights.sum(dim=-1, keepdim=True)
            if noisy:
                ks = noisy_kf[:, :, lo:hi]
                vs = noisy_v[:, :, lo:hi]
                w = torch.einsum("bhgqf,bhkf->bhgqk", qrows, ks)
                same_block = query_pos[:, None] // block_size == query_pos[None, :] // block_size
                w = w.masked_fill(~same_block[None, None, None], 0)
                den = den + w.sum(dim=-1, keepdim=True)
            den = den.clamp_min(1e-12)
            y = torch.einsum("bhgqk,bhkd->bhgqd", weights / den, clean_v[:, :, :end])
            if noisy:
                y = y + torch.einsum("bhgqk,bhkd->bhgqd", w / den, vs)
            out.append(y)
    return (
        torch.cat(out, dim=3).reshape(b, hq, 2 * offset, -1).transpose(1, 2).reshape(b, 2 * offset, -1).to(out_dtype)
    )


class RetrievalAttention(nn.Module):
    def __init__(self, args):
        super().__init__()
        from .reference import Attention, apply_rope

        self.attn = Attention(args)
        self.apply_rope = apply_rope
        dtype = getattr(torch, args.dtype)
        self.kv_dtype = getattr(torch, args.kv_dtype or args.dtype)
        self.block_size = args.block_size
        self.window = args.sliding_window
        self.topk = args.retrieval_top_k
        self.batch_training_retrieval = args.batch_training_retrieval
        self.index_q = nn.Linear(args.hidden_size, args.retrieval_index_dim, bias=False, dtype=dtype)
        self.index_k = nn.Linear(args.hidden_size, args.retrieval_index_dim, bias=False, dtype=dtype)
        self.q_feature = self._feature_projection(args, dtype)
        self.k_feature = self._feature_projection(args, dtype)

    @staticmethod
    def _feature_projection(args, dtype):
        if args.head_dim == args.linear_feature_dim:
            return nn.Identity()
        return nn.Linear(args.head_dim, args.linear_feature_dim, bias=False, dtype=dtype)

    @staticmethod
    def extra_parameters(args) -> int:
        n = 2 * args.hidden_size * args.retrieval_index_dim
        if args.head_dim != args.linear_feature_dim:
            n += 2 * args.head_dim * args.linear_feature_dim
        return n

    @staticmethod
    def cache_bytes(args, prefix_length: int) -> int:
        """Tensor payload for one sequence; excludes allocator slack and append workspace."""
        size = torch.empty((), dtype=getattr(torch, args.kv_dtype or args.dtype)).element_size()
        blocks, tail = divmod(prefix_length, args.block_size)
        kv = 2 * prefix_length * args.num_key_value_heads * args.head_dim
        return size * (kv + blocks * args.retrieval_index_dim) + (4 * args.retrieval_index_dim if tail else 0)

    def _append(self, k, v, index, cache):
        k, v, index = k.to(self.kv_dtype), v.to(self.kv_dtype), index.float()
        b, length, dim = index.shape
        block = self.block_size
        summaries = []
        pending = None
        if cache is not None:
            k, v = torch.cat((cache.key, k), 2), torch.cat((cache.value, v), 2)
            summaries.append(cache.block_index)
            partial = cache.length % block
            if partial:
                take = min(block - partial, length)
                total = cache.partial_index_sum + index[:, :take].sum(1)
                index = index[:, take:]
                if partial + take == block:
                    summaries.append((total / block).to(self.kv_dtype)[:, None])
                else:
                    pending = total
        whole, remain = divmod(index.shape[1], block)
        if whole:
            summaries.append(index[:, : whole * block].reshape(b, whole, block, dim).mean(2).to(self.kv_dtype))
        if remain:
            pending = index[:, whole * block :].sum(1)
        mean_keys = torch.cat(summaries, 1) if summaries else k.new_empty((b, 0, dim))
        return RetrievalCache(k, v, mean_keys, pending)

    def _read(self, q, index_q, history, limit, local_k, local_v):
        """One query; only clean rows [0,limit) plus its allowed current rows are candidates."""
        b, hq, _ = q.shape
        block = self.block_size
        # Round down so the boundary block is fully local and never partly retrieved.
        remote = max(0, limit - self.window) // block
        parts_k, parts_v = [], []
        retrieved_gate = None
        if remote:
            summary = history.block_index[:, :remote].to(index_q.dtype)
            scores = (index_q[:, None, :].float() * summary.float()).sum(-1) / math.sqrt(index_q.shape[-1])
            score, ids = scores.topk(min(remote, self.topk), dim=1)
            rows = (ids[:, :, None] * block + torch.arange(block, device=q.device)).flatten(1)
            gather_at = rows[:, None, :, None].expand(-1, history.key.size(1), -1, history.key.size(3))
            parts_k.append(history.key.gather(2, gather_at))
            parts_v.append(history.value.gather(2, gather_at))
            retrieved_gate = score.sigmoid().repeat_interleave(block, dim=1)
        if limit > remote * block:
            parts_k.append(history.key[:, :, remote * block : limit])
            parts_v.append(history.value[:, :, remote * block : limit])
        parts_k.append(local_k)
        parts_v.append(local_v)
        k = torch.cat(parts_k, 2).to(q.dtype)
        v = torch.cat(parts_v, 2).float()
        b, hkv, _, _ = k.shape
        q_features = (F.elu(self.q_feature(q).float()) + 1).reshape(b, hkv, hq // hkv, -1)
        k_features = F.elu(self.k_feature(k).float()) + 1
        weights = torch.einsum("bhgf,bhlf->bhgl", q_features, k_features)
        if retrieved_gate is not None:
            gate = F.pad(retrieved_gate, (0, k.size(2) - retrieved_gate.size(1)), value=1)
            weights = weights * gate[:, None, None, :]
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        return torch.einsum("bhgl,bhld->bhgd", weights, v).reshape(b, -1).to(q.dtype)

    def _training_tiles(self, q, k, v, iq, clean, offset):
        """Batch native eager operations for no-pruning training geometry.

        At this geometry every eligible remote block is in top-k, so only its
        score gate matters, not its order. Fallback to the source loop when
        any query would actually discard remote blocks.
        """
        b, hq, _, _ = q.shape
        hkv = k.shape[1]
        qf = (F.elu(self.q_feature(q).float()) + 1).reshape(b, hkv, hq // hkv, 2 * offset, -1)
        clean_kf = F.elu(self.k_feature(clean.key.to(q.dtype)).float()) + 1
        clean_v = clean.value.float()
        noisy_kf = F.elu(self.k_feature(k[:, :, :offset]).float()) + 1
        noisy_v = v[:, :, :offset].float()
        return run_gated_retrieval_tiles(
            qf,
            clean_kf,
            clean_v,
            noisy_kf,
            noisy_v,
            iq,
            clean.block_index,
            self.block_size,
            self.window,
            q.dtype,
        )

    def forward(self, x, rope, cache, phase):
        a = self.attn
        b, length, _ = x.shape
        q = a.q_proj(x).reshape(b, length, a.n_heads, a.head_dim).transpose(1, 2)
        k = a.k_proj(x).reshape(b, length, a.n_kv_heads, a.head_dim).transpose(1, 2)
        v = a.v_proj(x).reshape(b, length, a.n_kv_heads, a.head_dim).transpose(1, 2)
        q = self.apply_rope(a.q_norm(q), *rope)
        k = self.apply_rope(a.k_norm(k), *rope)
        iq = self.index_q(x)
        rows = []
        updated = None
        if phase in ("denoise", "causal_window"):
            limit = cache.length if cache is not None else 0
            for i in range(length):
                stop = i + 1 if phase == "causal_window" else length
                rows.append(
                    self._read(
                        q[:, :, i],
                        iq[:, i],
                        cache,
                        limit,
                        k[:, :, :stop],
                        v[:, :, :stop],
                    )
                )
        elif phase in ("training", "causal"):
            if phase == "training" and (cache is not None or length % 2):
                raise ValueError("training requires [xt | x0] of equal lengths and no prefix")
            offset = length // 2 if phase == "training" else 0
            prefix = cache.length if cache is not None else 0
            clean = self._append(k[:, :, offset:], v[:, :, offset:], self.index_k(x[:, offset:]), cache)
            if (
                phase == "training"
                and self.batch_training_retrieval
                and max(0, offset - self.window) // self.block_size <= self.topk
            ):
                return a.o_proj(self._training_tiles(q, k, v, iq, clean, offset)), None
            if phase == "training":
                for i in range(offset):
                    start = (i // self.block_size) * self.block_size
                    stop = min(start + self.block_size, offset)
                    rows.append(
                        self._read(
                            q[:, :, i],
                            iq[:, i],
                            clean,
                            start,
                            k[:, :, start:stop],
                            v[:, :, start:stop],
                        )
                    )
            for i in range(offset, length):
                # The causal query attends through itself; the remote index slice
                # contains only fully observed blocks strictly before the local window.
                rows.append(
                    self._read(
                        q[:, :, i],
                        iq[:, i],
                        clean,
                        prefix + i - offset + 1,
                        k[:, :, :0],
                        v[:, :, :0],
                    )
                )
            if phase == "causal":
                updated = clean
        else:
            raise ValueError("expected causal, denoise or training")
        return a.o_proj(torch.stack(rows, dim=1)), updated
