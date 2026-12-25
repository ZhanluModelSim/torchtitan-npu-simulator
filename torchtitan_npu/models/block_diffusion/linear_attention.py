"""Normalized positive-feature GQA with fixed-size committed prefix summaries."""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch import nn

from .reference import Attention, apply_rope


@dataclass(frozen=True)
class LinearCache:
    length: int
    key_value: torch.Tensor  # [batch, kv_heads, feature_dim, value_dim], fp32
    key_sum: torch.Tensor  # [batch, kv_heads, feature_dim], fp32


def run_linear_attention_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    normalizer: torch.Tensor,
    block_size: int,
    clean_start: int,
    include_noisy: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fusion boundary for the chunked positive-feature scan (training/causal).

    Default path: the reference's own chunked eager operations below (per-chunk
    einsums with a sequential KV state accumulation). The simulator's opt-in
    fusion replaces exactly this function with a single fused boundary op; the
    math is unchanged either way (Katharopoulos et al. 2020 normalized linear
    attention; GLA-style chunked scan, Yang et al. 2023).
    """
    n = q.shape[3]

    def attend(start, stop, causal):
        query = q[:, :, :, start:stop]
        key, value = k[:, :, start:stop], v[:, :, start:stop]
        scores = torch.einsum("bhgqf,bhkf->bhgqk", query, key)
        if causal:
            scores = scores.tril()
        numer = torch.einsum("bhgqf,bhfd->bhgqd", query, state)
        numer = numer + torch.einsum("bhgqk,bhkd->bhgqd", scores, value)
        denom = torch.einsum("bhgqf,bhf->bhgq", query, normalizer) + scores.sum(-1)
        return numer / denom.clamp_min(1e-12).unsqueeze(-1)

    out_clean, out_noisy = [], []
    for start in range(0, n - clean_start, block_size):
        stop = min(start + block_size, n - clean_start)
        if include_noisy:
            out_noisy.append(attend(start, stop, False))
        lo, hi = clean_start + start, clean_start + stop
        out_clean.append(attend(lo, hi, True))
        kc = k[:, :, lo:hi]
        state = state + kc.transpose(-1, -2) @ v[:, :, lo:hi]
        normalizer = normalizer + kc.sum(2)
    attended = torch.cat(out_noisy + out_clean, dim=3)
    return attended, state, normalizer


class LinearAttention(Attention):
    def __init__(self, args):
        super().__init__(args)
        self.block_size = args.block_size
        self.feature_dim = args.linear_feature_dim
        self.q_feature = self._feature_projection(args)
        self.k_feature = self._feature_projection(args)

    def _feature_projection(self, args):
        if self.feature_dim == self.head_dim:
            return nn.Identity()
        return nn.Linear(
            self.head_dim,
            self.feature_dim,
            bias=False,
            dtype=getattr(torch, args.dtype),
        )

    @staticmethod
    def _positive(x):
        x = x.float()
        # Equivalent to elu(x)+1; preserve small positive values for negative x.
        return torch.where(x > 0, x + 1, x.clamp(max=0).exp())

    def forward(self, x, rope, cache, phase):  # pyrefly: ignore [bad-override-param-name]
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.n_kv_heads, self.head_dim).transpose(1, 2).float()
        q = self._positive(self.q_feature(apply_rope(self.q_norm(q), *rope)))
        k = self._positive(self.k_feature(apply_rope(self.k_norm(k), *rope)))
        q = q.reshape(b, self.n_kv_heads, self.n_heads // self.n_kv_heads, n, self.feature_dim)
        # Only summary tensors persist across committed chunks. Autocast would
        # otherwise reduce these matmuls back to model dtype despite fp32 inputs.
        with torch.autocast(x.device.type, enabled=False) if x.device.type != "meta" else nullcontext():
            if cache is None:
                state = v.new_zeros(b, self.n_kv_heads, self.feature_dim, self.head_dim)
                normalizer = v.new_zeros(b, self.n_kv_heads, self.feature_dim)
            else:
                state, normalizer = cache.key_value, cache.key_sum

            if phase == "denoise":
                query = q
                scores = torch.einsum("bhgqf,bhkf->bhgqk", query, k)
                numer = torch.einsum("bhgqf,bhfd->bhgqd", query, state)
                numer = numer + torch.einsum("bhgqk,bhkd->bhgqd", scores, v)
                denom = torch.einsum("bhgqf,bhf->bhgq", query, normalizer) + scores.sum(-1)
                attended = numer / denom.clamp_min(1e-12).unsqueeze(-1)
            else:
                attended, state, normalizer = run_linear_attention_scan(
                    q,
                    k,
                    v,
                    state,
                    normalizer,
                    self.block_size,
                    n // 2 if phase == "training" else 0,
                    phase == "training",
                )
        output = self.o_proj(
            attended.reshape(b, self.n_heads, n, self.head_dim).transpose(1, 2).reshape(b, n, -1).to(x.dtype)
        )
        updated = LinearCache((cache.length if cache else 0) + n, state, normalizer) if phase == "causal" else None
        return output, updated
