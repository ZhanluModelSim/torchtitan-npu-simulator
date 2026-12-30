# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A8 Model A. The supplied 100T_ModelA.py defines both geometries."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributed import DeviceMesh
from torch.nn import functional as F
from torchtitan.models.common.nn_modules import Conv1d
from torchtitan.models.common.nn_modules import RMSNorm as KdaRMSNorm
from torchtitan.protocols.module import Module, ModuleList, Sequential

from torchtitan_npu.models.kimi_k3_1.dsa import selected_key_attention
from torchtitan_npu.models.omni100t.layers import Linear, RMSNorm, rope

from .common import lookup_table, make_table
from .moe import A8MoE
from .parallel import copy_to_group, gather, reduce_scatter, reduce_sum, shard_linear, shard_parameter
from .ulysses import heads_to_sequence, local_heads, sequence_to_heads


@dataclass(frozen=True, slots=True)
class ModelAGeometry:
    dim: int = 10_240
    vocab_size: int = 160_000
    n_layers: int = 140
    max_seq_len: int = 65_536
    num_experts: int = 4_096
    top_k: int = 22
    num_shared_experts: int = 2
    moe_ffn_dim: int = 5120
    num_query_heads: int = 128
    head_dim: int = 512
    dsa_q_lora_rank: int = 1280
    dsa_o_lora_rank: int = 1024
    dsa_o_groups: int = 8
    dsa_top_k: int = 2048
    dsa_window: int = 128
    dsa_indexer_heads: int = 8
    dsa_indexer_dim: int = 256
    kda_num_heads: int = 104
    kda_head_dim: int = 192
    kda_gate_rank: int = 10_240
    kda_conv_kernel: int = 4
    engram_slots_per_table: int = 1_600_000_000
    engram_embedding_dim: int = 256
    engram_hash_heads: int = 8
    engram_layers: tuple[int, ...] = (2, 36, 70, 105)  # One-based, including DSA layer 36.
    host_engram: bool = True
    norm_eps: float = 1e-6
    dsa_indexer_weight: float = 0.01
    moe_aux_weight: float = 0.01
    router_z_weight: float = 0.001

    @classmethod
    def tiny(cls) -> "ModelAGeometry":
        return cls(
            dim=64,
            vocab_size=512,
            n_layers=4,
            max_seq_len=128,
            num_experts=8,
            top_k=2,
            moe_ffn_dim=24,
            num_query_heads=8,
            head_dim=16,
            dsa_q_lora_rank=16,
            dsa_o_lora_rank=16,
            dsa_top_k=8,
            dsa_window=4,
            dsa_indexer_heads=4,
            dsa_indexer_dim=16,
            kda_num_heads=8,
            kda_head_dim=16,
            kda_gate_rank=64,
            engram_slots_per_table=64,
            engram_embedding_dim=16,
            engram_hash_heads=2,
            engram_layers=(1, 4),
        )

    def __post_init__(self) -> None:
        if min(self.dsa_top_k, self.dsa_window, self.dsa_o_groups, self.kda_gate_rank) <= 0:
            raise ValueError("Model A requires positive attention widths and group count")
        if self.head_dim % 2 or (self.num_query_heads * self.head_dim) % self.dsa_o_groups:
            raise ValueError("Model A DSA requires even head_dim and evenly grouped query channels")
        if self.dsa_o_lora_rank % self.dsa_o_groups:
            raise ValueError("Model A DSA output rank must be divisible by dsa_o_groups")


class _BiasedLinear(Linear):
    """Keep Omni's flattened FSDP weight and optional BF16 matrix arithmetic."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features)
        self.bias = nn.Parameter(torch.empty(out_features))
        bound = in_features**-0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        dtype = self.mm_dtype or input.dtype
        weight = self.weight.view(self.out_features, self.in_features)
        return F.linear(input.to(dtype), weight.to(dtype), self.bias.to(dtype)).to(input.dtype)


class KDA(Module):
    tp_mesh: DeviceMesh | None = None
    cp_mesh: DeviceMesh | None = None

    def __init__(self, cfg: ModelAGeometry) -> None:
        super().__init__()
        self.heads, self.width = cfg.kda_num_heads, cfg.kda_head_dim
        inner, rank = self.heads * self.width, cfg.kda_gate_rank
        self.q_proj = Linear(cfg.dim, inner)
        self.k_proj = Linear(cfg.dim, inner)
        self.v_proj = Linear(cfg.dim, inner)
        self.f_proj = Sequential(Linear(cfg.dim, rank), Linear(rank, inner))
        self.beta_proj = Linear(cfg.dim, self.heads)
        self.g_proj = Sequential(Linear(cfg.dim, rank), _BiasedLinear(rank, inner))
        self.o_proj = Linear(inner, cfg.dim)
        conv = Conv1d.Config(
            in_channels=inner,
            out_channels=inner,
            kernel_size=cfg.kda_conv_kernel,
            groups=inner,
            padding=cfg.kda_conv_kernel - 1,
            bias=False,
        )
        self.q_conv, self.k_conv, self.v_conv = conv.build(), conv.build(), conv.build()
        self.A_log = nn.Parameter(torch.empty(self.heads).uniform_(1, 16).log())
        dt = torch.empty(inner).uniform_(math.log(0.001), math.log(0.1)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.o_norm = KdaRMSNorm.Config(normalized_shape=self.width, eps=cfg.norm_eps).build()

    def _convolve(self, conv: Conv1d, x: torch.Tensor) -> torch.Tensor:
        if self.cp_mesh is not None:
            # Exchange before the causal convolution. A recurrence or convolution
            # restarted at each CP boundary would discard the previous tokens.
            x = sequence_to_heads(x.unflatten(-1, (self.heads, self.width)), self.cp_mesh).flatten(2)
        # Kimi K3 ShortConvolution pads inside conv1d and keeps the causal prefix.
        weight = conv.weight
        if self.cp_mesh is not None:
            weight = local_heads(weight.unflatten(0, (self.heads, self.width)), self.cp_mesh).flatten(0, 1)
        out = F.conv1d(x.transpose(1, 2).to(weight.dtype), weight, padding=conv.padding, groups=x.size(-1))[
            ..., : x.size(1)
        ]
        return F.silu(out.transpose(1, 2)).to(x.dtype).unflatten(-1, (-1, self.width))

    def _decay_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cp_mesh is None:
            return self.A_log, self.dt_bias
        bias = local_heads(self.dt_bias.view(self.heads, self.width), self.cp_mesh)
        return local_heads(self.A_log, self.cp_mesh), bias.flatten()

    def _gate(self, projection: Sequential, x: torch.Tensor) -> torch.Tensor:
        if self.tp_mesh is None:
            return projection(x)
        # The first linear is split on the intermediate rank, the second on heads.
        return projection[1](gather(projection[0](x), self.tp_mesh, dim=2))

    def _chunk_kda(self, q, k, v, g, beta):
        """Differentiable reference for the simulator's B/S/H/D chunk boundary."""
        heads = q.size(2)
        a_log, dt_bias = self._decay_parameters()
        q = F.normalize(q.transpose(1, 2).float(), dim=-1).to(v.dtype)
        k = F.normalize(k.transpose(1, 2).float(), dim=-1).to(v.dtype)
        decay_input = g.transpose(1, 2).float() + dt_bias.float().view(1, heads, 1, self.width)
        log_decay = -a_log.float().exp().view(1, heads, 1, 1) * F.softplus(decay_input)
        decay = log_decay.exp().to(v.dtype)
        state = v.new_zeros(v.size(0), heads, self.width, self.width)
        outputs = []
        for t in range(v.size(1)):
            key = k[:, :, t]
            state = state * decay[:, :, t, :, None]
            correction = v[:, t] - torch.einsum("bhdv,bhd->bhv", state, key)
            update = (beta[:, t, :, None] * correction).to(v.dtype)
            state = state + key.unsqueeze(-1) * update.unsqueeze(-2)
            outputs.append(torch.einsum("bhdv,bhd->bhv", state, q[:, :, t]))
        return torch.stack(outputs, dim=2).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep KDA in the projection dtype, as in Kimi K3. The residual stays in A8's dtype.
        residual = x
        x = gather(x, self.tp_mesh).to(self.q_proj.mm_dtype or x.dtype)
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = self._convolve(self.q_conv, q)
        k = self._convolve(self.k_conv, k)
        v = self._convolve(self.v_conv, v)
        g = self._gate(self.f_proj, x)
        beta = self.beta_proj(x).float().sigmoid()
        if self.cp_mesh is not None:
            g = sequence_to_heads(g.unflatten(-1, (self.heads, self.width)), self.cp_mesh)
            beta = sequence_to_heads(beta.unsqueeze(-1), self.cp_mesh).squeeze(-1)
        y = self._chunk_kda(q, k, v, g.view_as(q), beta)
        y = heads_to_sequence(y, self.cp_mesh, self.heads)
        gate = self._gate(self.g_proj, x).view_as(y)
        y = self.o_norm(y) * torch.sigmoid(gate.float()).to(y.dtype)
        output = self.o_proj(y.flatten(2)).to(residual.dtype)
        return reduce_scatter(output, self.tp_mesh), residual.new_zeros(())


def _with_local_window(
    selected: torch.Tensor, pos: torch.Tensor, window: int, key_pos: torch.Tensor | None = None
) -> torch.Tensor:
    """Return one causal set per token. Pad duplicates and future positions with -1."""
    batch, _, count = selected.shape
    key_pos = pos if key_pos is None else key_pos
    length = key_pos.numel()
    if max(count, window) >= length:
        return key_pos.masked_fill(key_pos > pos[:, None], -1).expand(batch, -1, -1)
    global_only = selected.masked_fill(selected > pos[:, None] - window, -1)
    local = (pos[:, None] + torch.arange(1 - window, 1, device=pos.device)).clamp_min(-1)
    union = torch.cat((global_only, local.expand(batch, -1, -1)), dim=-1)
    if union.shape[-1] > length:
        # At most T distinct nonnegative positions survive the union.
        union = union.topk(length, dim=-1).values
    return union


class DSA(Module):
    tp_mesh: DeviceMesh | None = None
    cp_mesh: DeviceMesh | None = None

    def __init__(self, cfg: ModelAGeometry) -> None:
        super().__init__()
        self.cfg = cfg
        self.heads, self.index_heads = cfg.num_query_heads, cfg.dsa_indexer_heads
        inner = cfg.num_query_heads * cfg.head_dim
        index_dim = cfg.dsa_indexer_heads * cfg.dsa_indexer_dim
        self.q_down = Linear(cfg.dim, cfg.dsa_q_lora_rank)
        self.q_up = Linear(cfg.dsa_q_lora_rank, inner)
        # Model A has independent K and V for every query head.
        self.k_proj, self.v_proj = Linear(cfg.dim, inner), Linear(cfg.dim, inner)
        self.groups = cfg.dsa_o_groups
        self.group_shape = (self.groups, inner // self.groups, cfg.dsa_o_lora_rank // self.groups)
        self.o_down = nn.Parameter(torch.empty(self.group_shape))
        nn.init.normal_(self.o_down, std=0.02)
        self.o_up = Linear(cfg.dsa_o_lora_rank, cfg.dim)
        self.index_q = Linear(cfg.dim, index_dim)
        self.index_k = Linear(cfg.dim, index_dim)
        self.index_weight = Linear(cfg.dim, cfg.dsa_indexer_heads)

    def pack_fsdp(self) -> None:
        # Avoid padding a full [8192,128] slice per rank when world_size exceeds eight.
        self.o_down = nn.Parameter(self.o_down.detach().flatten(), requires_grad=self.o_down.requires_grad)

    def _select(self, x, q, k, pos):
        c = self.cfg
        shape = (self.index_heads, c.dsa_indexer_dim)
        iq = self.index_q(x).unflatten(-1, shape).transpose(1, 2)
        ik = gather(self.index_k(x), self.cp_mesh).unflatten(-1, shape).transpose(1, 2)
        weights = self.index_weight(x).transpose(1, 2)
        scores = (iq @ ik.transpose(-1, -2)).relu()
        scores = (scores * weights.unsqueeze(-1)).sum(dim=1)
        scores = reduce_sum(scores, self.tp_mesh)
        key_pos = pos if self.cp_mesh is None else torch.arange(ik.size(2), device=x.device)
        future = key_pos > pos[:, None]
        scores = scores.masked_fill(future, -torch.inf)
        # Force self only for selection. The KL uses unmodified indexer scores
        # on the global selection, before the attention window is merged.
        with torch.no_grad():
            candidates = scores.masked_fill(key_pos == pos[:, None], torch.inf)
            selected = candidates.topk(min(c.dsa_top_k, key_pos.numel()), dim=-1).indices
            # Keep CP-local query rows and average across all TP heads before softmax.
            full_key = gather(k, self.cp_mesh, dim=2)
            target = q.transpose(1, 2).flatten(2) @ full_key.transpose(1, 2).flatten(2).transpose(-1, -2)
            target = reduce_sum(target, self.tp_mesh) / (c.num_query_heads * math.sqrt(c.head_dim))
            target = target.masked_fill(future, -torch.inf).softmax(-1).gather(2, selected)
            target = target / target.sum(-1, keepdim=True).clamp_min(1e-12)
        log_index = scores.gather(2, selected).log_softmax(-1).masked_fill(selected > pos[:, None], 0)
        loss = (target * (target.clamp_min(1e-12).log() - log_index)).sum(-1).mean()
        # The same KL mean is weighted by disjoint local token counts at the
        # loss boundary. Sum those adjoints before backpropagating into score shards.
        loss = copy_to_group(loss, self.tp_mesh)
        return _with_local_window(selected, pos, c.dsa_window, key_pos), c.dsa_indexer_weight * loss

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        x = gather(x, self.tp_mesh)
        shape = (self.heads, c.head_dim)
        pos = torch.arange(x.size(1), device=x.device)
        if self.cp_mesh is not None:
            pos = pos + self.cp_mesh.get_local_rank() * x.size(1)
        q = self.q_up(gather(self.q_down(x), self.tp_mesh, dim=2)).unflatten(-1, shape).transpose(1, 2)
        k = self.k_proj(x).unflatten(-1, shape).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, shape).transpose(1, 2)
        q, k = rope(q, pos, 1e4), rope(k, pos, 1e4)
        indices, aux = self._select(x.detach(), q, k, pos)
        if self.cp_mesh is not None:
            # Attention uses a full sequence and independent heads, while top-k
            # and the teacher above avoid materializing full-sequence score rows.
            q, k, v = (sequence_to_heads(t.transpose(1, 2), self.cp_mesh).transpose(1, 2) for t in (q, k, v))
            indices = gather(indices, self.cp_mesh)
        y = selected_key_attention(q, k, v, indices, c.head_dim**-0.5)
        y = heads_to_sequence(y.transpose(1, 2), self.cp_mesh, self.heads).reshape(*x.shape[:2], self.groups, -1)
        dtype = self.o_up.mm_dtype or y.dtype
        latent = torch.einsum("btgi,gio->btgo", y.to(dtype), self.o_down.view(self.group_shape).to(dtype))
        return reduce_scatter(self.o_up(latent.flatten(2).to(x.dtype)), self.tp_mesh), aux


def configure_attention(attn: KDA | DSA, dims) -> None:
    """Partition attention by TP heads before FSDP, and enable CP head exchange."""
    attn.cp_mesh = dims.get_optional_mesh("cp")
    tp = attn.tp_mesh = dims.get_optional_mesh("tp")
    if tp is None:
        return
    attn.heads //= tp.size()
    if isinstance(attn, KDA):
        for linear in (attn.q_proj, attn.k_proj, attn.v_proj, *attn.f_proj, *attn.g_proj, attn.beta_proj):
            assert isinstance(linear, nn.Linear)
            shard_linear(linear, tp)
        shard_linear(attn.o_proj, tp, dim=1)
        for conv in (attn.q_conv, attn.k_conv, attn.v_conv):
            conv.weight = shard_parameter(conv.weight, tp)
            conv.in_channels = conv.out_channels = conv.groups = attn.heads * attn.width
        attn.A_log = shard_parameter(attn.A_log, tp)
        attn.dt_bias = shard_parameter(attn.dt_bias, tp)
    else:
        attn.index_heads //= tp.size()
        for linear in (attn.q_down, attn.q_up, attn.k_proj, attn.v_proj, attn.index_q, attn.index_k, attn.index_weight):
            shard_linear(linear, tp)
        attn.groups //= tp.size()
        attn.o_down = shard_parameter(attn.o_down, tp)
        attn.group_shape = (attn.groups, attn.o_down.size(1), attn.o_down.size(2))
        shard_linear(attn.o_up, tp, dim=1)


class EngramInjection(Module):
    def __init__(self, cfg: ModelAGeometry) -> None:
        super().__init__()
        self.output = Linear(cfg.engram_embedding_dim, cfg.dim)
        self.gate = _BiasedLinear(cfg.dim + cfg.engram_embedding_dim, cfg.dim)

    def forward(self, x, memory):
        memory = memory.to(x.dtype)
        gate = self.gate(torch.cat((x, memory), dim=-1)).sigmoid()
        return x + gate * self.output(memory)


class ModelABlock(Module):
    def __init__(self, cfg: ModelAGeometry, layer_number: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg, cfg.dim)
        self.ffn_norm = RMSNorm(cfg, cfg.dim)
        self.attn = DSA(cfg) if layer_number % 4 == 0 else KDA(cfg)
        self.ffn = A8MoE(
            dim=cfg.dim,
            num_experts=cfg.num_experts,
            top_k=cfg.top_k,
            intermediate=cfg.moe_ffn_dim,
            shared=cfg.num_shared_experts,
            aux_weight=cfg.moe_aux_weight,
            z_weight=cfg.router_z_weight,
        )
        self.engram = EngramInjection(cfg) if layer_number in cfg.engram_layers else None

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.engram is not None:
            assert memory is not None
            x = self.engram(x, memory)
        attn, index_loss = self.attn(self.attn_norm(x))
        x = x + attn
        ffn, router_loss = self.ffn(self.ffn_norm(x))
        return x + ffn, router_loss + index_loss


def build_layers(cfg: ModelAGeometry) -> ModuleList:
    return ModuleList(ModelABlock(cfg, layer) for layer in range(1, cfg.n_layers + 1))


def register_modules(model, cfg: ModelAGeometry) -> None:
    rows = 3 * cfg.engram_hash_heads * cfg.engram_slots_per_table
    model.engram_table = make_table(rows, cfg.engram_embedding_dim, cfg.host_engram)
    model.final_norm = RMSNorm(cfg, cfg.dim)


def _engram_ids(cfg: ModelAGeometry, tokens: torch.Tensor) -> torch.Tensor:
    # Hash oldest to newest, with independent row ranges per (order, head).
    padded = F.pad(tokens.long(), (3, 0))
    head = torch.arange(cfg.engram_hash_heads, device=tokens.device)
    indices = []
    for order in (2, 3, 4):
        base = padded.narrow(1, 4 - order, tokens.size(1))
        for i in range(1, order):
            base = base + (i + 1) * padded.narrow(1, 4 - order + i, tokens.size(1))
        ids = base.unsqueeze(0) * (65_537 * 1_000_003) + head[:, None, None] * 2_654_435_761 + order * 97_531
        offset = ((order - 2) * cfg.engram_hash_heads + head) * cfg.engram_slots_per_table
        indices.append(ids % cfg.engram_slots_per_table + offset[:, None, None])
    return torch.cat(indices, dim=0)


def forward_layers(model, tokens: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # The same averaged lookup is shared by all four injections.
    ids = _engram_ids(model.config.geometry, tokens)
    # The left n-gram halo contributes to hashing but has no output on this rank.
    if tokens.size(1) != x.size(1):
        ids = ids[..., -x.size(1) :].contiguous()
    memory = lookup_table(model.engram_table, ids).mean(dim=0)
    auxiliary = []
    for layer in model.layers:
        # Unrelated checkpoints must not save the shared lookup as their own input.
        x, loss = layer(x, memory if layer.engram is not None else None)
        auxiliary.append(loss)
    return model.final_norm(x), torch.stack(auxiliary).mean()
