# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Portions derived from TorchTitan Qwen3.8 Flash-Next.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
from torch import nn
from torch.nn import functional as F


class Qwen4RMSNorm(nn.Module):
    def __init__(self, dim, eps, *, group_size=None):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps
        self.group_size = group_size or dim

    def forward(self, x):
        grouped = x.float().unflatten(-1, (-1, self.group_size))
        normed = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps)
        return (normed.flatten(-2) * (1.0 + self.weight.float())).to(x.dtype)


class Qwen4GatedNorm(nn.Module):
    def __init__(self, dim, eps, activation):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.activation = torch.sigmoid if activation == "sigmoid" else F.silu

    def forward(self, x, gate):
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * value.to(x.dtype) * self.activation(gate.float())).to(x.dtype)


class Qwen4RotaryEmbedding(nn.Module):
    """Text position IDs share all three MRoPE coordinates."""

    def __init__(self, config):
        super().__init__()
        self.dim = int(config.head_dim * config.rope_parameters["partial_rotary_factor"])
        self.theta = config.rope_parameters["rope_theta"]
        self.register_buffer("inv_freq", self._frequencies(), persistent=False)

    def _frequencies(self, device=None):
        power = torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim
        return 1.0 / self.theta**power

    def reset_buffer(self, device):
        self.inv_freq = self._frequencies(device)

    def forward(self, positions, dtype):
        phase = positions[..., None].float() * self.inv_freq.float()
        cos, sin = phase.cos(), phase.sin()
        return torch.cat((cos, cos), dim=-1).to(dtype), torch.cat((sin, sin), dim=-1).to(dtype)


def apply_rotary(x, cos, sin):
    rotary, remainder = x.split((cos.size(-1), x.size(-1) - cos.size(-1)), dim=-1)
    left, right = rotary.chunk(2, dim=-1)
    rotated = rotary * cos.unsqueeze(-2) + torch.cat((-right, left), dim=-1) * sin.unsqueeze(-2)
    return torch.cat((rotated, remainder), dim=-1)


class Qwen4GatedResidual(nn.Module):
    """Use Flash-Next's normalized read and per-stream write gates."""

    def __init__(self, config, *, use_combine=True):
        super().__init__()
        self.streams = config.hc_count
        features = config.hidden_size * self.streams
        self.hc_norm = Qwen4RMSNorm(features, config.rms_norm_eps, group_size=config.hidden_size)
        self.input_mix_weight_down = nn.Linear(features, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, features, bias=False)
        self.block_inject_weight = nn.Linear(features, self.streams, bias=False) if use_combine else None

    def forward(self, x):
        normed = self.hc_norm(x)
        low_rank = F.silu(self.input_mix_weight_down(normed) / self.streams)
        read = self.input_mix_weight_up(low_rank).sigmoid()
        mixed = (read * normed).unflatten(-1, (self.streams, -1)).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        write = 2 * (self.block_inject_weight(normed) / self.streams).sigmoid()
        return mixed, x, write


def _ngram_vocab_sizes(base, count):
    """Successive distinct primes, one table range per hash head."""
    sizes = []
    candidate = max(2, base)
    while len(sizes) < count:
        if all(candidate % divisor for divisor in range(2, math.isqrt(candidate) + 1)):
            sizes.append(candidate)
        candidate += 1
    return sizes


def _ngram_multipliers(vocab_size, ngram_size, seed):
    mask = (1 << 64) - 1
    half_bound = max(1, ((1 << 63) - 1) // vocab_size // 2)
    result = []
    for position in range(ngram_size):
        value = (seed + 0x9E3779B97F4A7C15 * (position + 2)) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        result.append(2 * ((value ^ (value >> 31)) % half_bound) + 1)
    return result


class Qwen4NGramEmbedding(nn.Module):
    """Keep the published hash heads and learned row layout."""

    layer_multipliers: torch.Tensor
    ngram_heads_vocab_sizes: torch.Tensor
    ngram_heads_offsets: torch.Tensor

    def __init__(self, config, layer_index):
        super().__init__()
        self.context_len = config.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.eos_token_id = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
        heads = self.context_len * self.heads_per_ngram
        all_sizes = _ngram_vocab_sizes(config.ngram_vocab_size_base, heads * (layer_index + 1))
        self.sizes = all_sizes[-heads:]
        self.multipliers = _ngram_multipliers(config.vocab_size, config.ngram_size, config.seed + 10007 * layer_index)
        divisor = config.make_ngram_vocab_size_divisible_by
        table_rows = (sum(self.sizes) + divisor - 1) // divisor * divisor
        self.ngram_embedding = nn.Embedding(table_rows, config.ple_embed_dim // heads)
        self.register_buffer("layer_multipliers", None)
        self.register_buffer("ngram_heads_vocab_sizes", None)
        self.register_buffer("ngram_heads_offsets", None)
        self.reset_buffers(self.ngram_embedding.weight.device)

    def reset_buffers(self, device):
        self.layer_multipliers = torch.tensor(self.multipliers, dtype=torch.long, device=device)
        sizes = torch.tensor(self.sizes, dtype=torch.long, device=device)
        self.ngram_heads_vocab_sizes = sizes
        self.ngram_heads_offsets = sizes.cumsum(0) - sizes

    def forward(self, tokens: torch.Tensor):
        tokens = tokens.long()
        positions = torch.arange(tokens.size(1), device=tokens.device)
        eos = torch.where(tokens == self.eos_token_id, positions + 1, 0).cummax(dim=1).values
        starts = F.pad(eos[:, :-1], (1, 0))
        hashes = []
        mixed: torch.Tensor = tokens * self.layer_multipliers[0]
        for shift in range(1, self.context_len + 1):
            sources = positions - shift
            shifted = torch.where(sources >= starts, tokens[:, sources.clamp_min(0)], self.eos_token_id)
            mixed = torch.bitwise_xor(mixed, shifted * self.layer_multipliers[shift])
            indices = slice((shift - 1) * self.heads_per_ngram, shift * self.heads_per_ngram)
            ids = mixed.unsqueeze(-1).remainder(self.ngram_heads_vocab_sizes[indices])
            hashes.append(ids + self.ngram_heads_offsets[indices])
        return self.ngram_embedding(torch.cat(hashes, dim=-1)).flatten(-2)


class Qwen4PLE(nn.Module):
    def __init__(self, config, table_index):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.streams = config.hc_count
        dim = self.hidden_size * self.streams
        self.ple_embedding = Qwen4NGramEmbedding(config, table_index)
        self.key_proj = nn.Linear(config.ple_embed_dim, dim, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(dim, config.rms_norm_eps, group_size=self.hidden_size)
        self.norm_query = Qwen4RMSNorm(dim, config.rms_norm_eps, group_size=self.hidden_size)
        self.norm_conv = Qwen4RMSNorm(dim, config.rms_norm_eps, group_size=self.hidden_size)
        self.short_conv_state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
        self.conv1d = nn.Conv1d(
            dim, dim, config.ple_conv_kernel_size, dilation=config.ngram_size, groups=dim, bias=False
        )

    def forward(self, hidden, tokens, *, conv_mask=None):
        embedding = self.ple_embedding(tokens).to(hidden.dtype)
        key = self.norm_key(self.key_proj(embedding)).unflatten(-1, (self.streams, self.hidden_size))
        query = self.norm_query(hidden).unflatten(-1, (self.streams, self.hidden_size))
        score = (key * query).sum(-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = (score.abs().clamp_min(1e-6).sqrt() * score.sign()).sigmoid()
        value = (gate * self.value_proj(embedding).unsqueeze(-2)).flatten(-2)
        normed = self.norm_conv(value)
        if conv_mask is not None:
            value = value * conv_mask.unsqueeze(-1)
            normed = normed * conv_mask.unsqueeze(-1)
        conv = self.conv1d(F.pad(normed.transpose(1, 2), (self.short_conv_state_len, 0))).transpose(1, 2)
        return value + F.silu(conv)
