# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Text training layers adapted from Omni100T v3.

Source: ZhanluModelSim/workload-collection at 31d293db1e4a5d1406dbed1bb56eadc932844e4e,
omni100t/model-omni-100T-v3.py. DSA follows the supplied 2030 model_100t_dsa.py
reference pinned in the CPU parity test. Inference state and accounting are omitted.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from torch import nn
from torch.distributed import _functional_collectives as funcol
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.nn import functional as F
from torchtitan.protocols.module import Module, ModuleList

from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher

if TYPE_CHECKING:
    from .host_engram import OmniHostTable


@dataclass(frozen=True, slots=True)
class TinyGeometry:
    """Omni100T v3's text-only Tiny geometry from the workload reference."""

    vocab_size: int = 1000
    d_model: int = 64
    n_layers: int = 16
    rope_theta: float = 1e4
    norm_eps: float = 1e-6
    n_heads: int = 4
    head_dim: int = 16
    global_every: int = 4
    swa_window: int = 8
    swa_kv_heads: int = 2
    swa_kv_share: int = 2
    q_latent_dim: int = 64
    kv_latent_dim: int = 32
    rope_dim: int = 8
    global_kv_share: int = 2
    compress_block: int = 4
    dense_ctx_limit: int = 24
    select_blocks: int = 2
    first_dense_layers: int = 2
    skip_ffn_on_mem: bool = True
    core_ffn_loops: int = 3
    later_k: int = 1
    dense_ff: int = 128
    n_experts: int = 8
    expert_ff: int = 32
    expert_groups: int = 4
    expert_width_avg: float = 0.75
    n_shared_experts: int = 1
    shared_ff: int = 32
    k_min: int = 1
    k_max: int = 3
    k_avg: float = 2.0
    route_threshold: float = 0.5
    route_tau_lr: float = 0.01
    route_bias_lr: float = 0.001
    mem_every: int = 4
    ngram_orders: tuple[int, ...] = (2, 3)
    mem_heads: int = 2
    mem_dim: int = 16
    mem_rows: int = 997
    fw_dim: int = 16
    fw_chunk: int = 4
    n_streams: int = 4
    sinkhorn_iters: int = 3
    core_start: int = 4
    core_end: int = 12
    halt_threshold: float = 0.5
    ple_dim: int = 8
    mtp_loss_weight: float = 0.3
    init_std: float = 0.02

    def run_core_ffn(self, index: int, loop: int) -> bool:
        return loop < self.core_ffn_loops

    def is_global(self, i: int) -> bool:
        return (i + 1) % self.global_every == 0

    def is_mem(self, i: int) -> bool:
        return (i + 1) % self.mem_every == 0

    def has_ffn(self, i: int) -> bool:
        return i < self.first_dense_layers or not (self.skip_ffn_on_mem and self.is_mem(i))

    def is_moe(self, i: int) -> bool:
        return i >= self.first_dense_layers and self.has_ffn(i)

    def region(self, i: int) -> int:
        return 0 if i < self.core_start else (1 if i < self.core_end else 2)

    def kv_writer(self, i: int) -> int:
        """Index of the layer whose KV cache layer i reads (itself if it writes)."""
        g = self.is_global(i)
        same = [j for j in range(self.n_layers) if self.is_global(j) == g and self.region(j) == self.region(i)]
        share = self.global_kv_share if g else self.swa_kv_share
        p = same.index(i)
        return same[(p // share) * share]

    @property
    def max_order(self) -> int:
        return max(self.ngram_orders)


@dataclass(frozen=True, slots=True)
class Omni20TTinyGeometry(TinyGeometry):
    """Omni20T v2 Tiny geometry and core MoE schedule from the workload reference."""

    global_every: int = 8
    skip_ffn_on_mem: bool = False
    repeat_core_moe_ratio: float = 0.25

    def run_core_ffn(self, index: int, loop: int) -> bool:
        if loop == 0 or not self.is_moe(index):
            return True
        offset = index - self.core_start
        ratio = self.repeat_core_moe_ratio
        return int((offset + 1) * ratio) > int(offset * ratio)


@dataclass(frozen=True, slots=True)
class Omni100TDsaGeometry(TinyGeometry):
    """Static-depth text geometry for the 2030 DSA/SWA reference."""

    max_ctx: int = 64
    global_kv_heads: int = 2
    dsa_top_k: int = 6
    dsa_index_heads: int = 2
    dsa_index_dim: int = 8
    dsa_tie_eps: float = 1e-4
    host_engram: bool = False
    absorb_router_scores: bool = False

    @classmethod
    def reference(cls) -> "Omni100TDsaGeometry":
        return cls(
            vocab_size=524288,
            d_model=16384,
            n_layers=192,
            max_ctx=1 << 20,
            rope_theta=1e7,
            n_heads=128,
            head_dim=128,
            global_every=8,
            swa_window=49152,
            swa_kv_heads=8,
            swa_kv_share=4,
            global_kv_heads=8,
            global_kv_share=4,
            dsa_top_k=8192,
            dsa_index_heads=8,
            dsa_index_dim=128,
            later_k=8,
            dense_ff=57344,
            n_experts=2048,
            expert_ff=5120,
            expert_groups=8,
            expert_width_avg=0.45,
            shared_ff=5120,
            k_min=15,
            k_max=23,
            k_avg=19.0,
            mem_every=8,
            mem_heads=8,
            mem_dim=1024,
            mem_rows=35_900_000,
            fw_dim=2048,
            fw_chunk=64,
            core_start=40,
            core_end=152,
            ple_dim=256,
        )


class LayerReplay:
    """Each checkpoint invocation keeps its own pre-update router state."""

    def __init__(self, cp_mesh: DeviceMesh | None) -> None:
        self.cp_mesh = cp_mesh
        self.routing: tuple[torch.Tensor, torch.Tensor] | None = None


class SequenceState:
    # Keep one cache per batch across all layers and loop passes. FSDP's
    # backward hook rebuilds input dataclasses and containers, so this mutable
    # state must remain an object shared by reference.
    def __init__(self) -> None:
        self.kv: dict[int, dict[str, torch.Tensor]] = {}
        self.fw: dict[int, dict[str, torch.Tensor]] = {}
        self.dsa_selection: dict[int, torch.Tensor | None] = {}
        self.rotary_tables: dict[tuple[int, float], tuple[torch.Tensor, torch.Tensor]] = {}


def _gather_sequence(tensor, axis: int, mesh: DeviceMesh | None):
    if mesh is None:
        return tensor
    # Gather in sequence order. Autograd sums contributions to each local
    # shard via reduce-scatter, including gradients from later query ranks.
    local = tensor.movedim(axis, 0).contiguous()
    return funcol.all_gather_single(local, 0, mesh).movedim(0, axis)


@dataclass
class StepCtx:
    pos: torch.Tensor
    cache: SequenceState
    ids_ctx: torch.Tensor
    ple: torch.Tensor
    cp_mesh: DeviceMesh | None = None

    def rotate(self, x: torch.Tensor, theta: float) -> torch.Tensor:
        return rope(x, self.pos, theta)


def _projection(x, weight, dtype):
    # Keep the surrounding residuals, router and fast-weight recurrence in
    # their input precision. Autograd uses the same matrix dtype for dX/dW.
    if dtype is None:
        return F.linear(x, weight)
    return F.linear(x.to(dtype), weight.to(dtype)).to(x.dtype)


class Linear(nn.Linear, Module):
    mm_dtype: torch.dtype | None = None

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if weight.ndim == 1:
            weight = weight.view(self.out_features, self.in_features)
        return _projection(input, weight, self.mm_dtype)


class RowShardedEmbedding(nn.Embedding, Module):
    routing_meshes: tuple = ()
    vocab_reduce_dtype: torch.dtype = torch.float32

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not self.routing_meshes:
            return super().forward(input)
        from .vocabulary import local_weight, lookup_rows

        return lookup_rows(
            local_weight(self.weight, self.vocab_reduce_dtype), input, self.num_embeddings, self.routing_meshes
        )


class Embed(RowShardedEmbedding):
    def __init__(self, cfg: TinyGeometry, n: int, d: int):
        super().__init__(n, d)
        nn.init.normal_(self.weight, std=cfg.init_std)


class _NormConfig(Protocol):
    @property
    def norm_eps(self) -> float: ...


class RMSNorm(Module):
    def __init__(self, cfg: _NormConfig, d: int):
        super().__init__()
        self.eps = cfg.norm_eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rotary_tables(pos: torch.Tensor, half: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, half, device=pos.device, dtype=torch.float32) / half))
    ang = pos.to(torch.float32)[:, None] * freqs[None]
    return ang.cos(), ang.sin()


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """x [..., T, D], pos [T]."""
    half = x.shape[-1] // 2
    cos, sin = rotary_tables(pos, half, theta)
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).to(x.dtype)


def gated_activation(up: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


class SwiGLU(Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.w1, self.w3, self.w2 = Linear(d, ff), Linear(d, ff), Linear(ff, d)

    def forward(self, x):
        gate = self.w1(x)
        return self.w2(gated_activation(self.w3(x), gate))


class GlobalAttention(Module):
    """Dense global attention with MLA-style latent KV (absorbed form), block compression for
    >dense_ctx_limit contexts, and layer-shared KV (only the writer layer projects KV)."""

    def __init__(self, cfg: TinyGeometry, idx: int):
        super().__init__()
        self.cfg, self.idx, self.writer = cfg, idx, cfg.kv_writer(idx)
        H, hd, dl, dr = cfg.n_heads, cfg.head_dim, cfg.kv_latent_dim, cfg.rope_dim
        self.wq_a = Linear(cfg.d_model, cfg.q_latent_dim)
        self.q_norm = RMSNorm(cfg, cfg.q_latent_dim)
        self.wq_b = Linear(cfg.q_latent_dim, H * (hd + dr))
        self.w_uk = nn.Parameter(torch.empty(H, hd, dl))
        self.w_uv = nn.Parameter(torch.empty(H, dl, hd))
        nn.init.normal_(self.w_uk, std=cfg.init_std)
        nn.init.normal_(self.w_uv, std=cfg.init_std)
        self.wo = Linear(H * hd, cfg.d_model)
        if self.writer == idx:
            self.wkv_a = Linear(cfg.d_model, dl + dr)
            self.kv_norm = RMSNorm(cfg, dl)
            self.pool_w = nn.Parameter(torch.zeros(cfg.compress_block))

    def _update_blocks(self, st, B):
        c = self.cfg
        blk = c.compress_block
        K = torch.cat([st["c"], st["kr"]], -1)
        n_done, n_full = st["cb"].shape[1], K.shape[1] // blk
        if n_full > n_done:
            Kb = K[:, n_done * blk : n_full * blk].reshape(B, n_full - n_done, blk, K.shape[-1])
            new = torch.einsum("bnkd,k->bnd", Kb, torch.softmax(self.pool_w.float(), 0).to(K.dtype))
            st["cb"] = torch.cat([st["cb"], new], 1)

    def forward(self, x, ctx: StepCtx, write: bool):
        c = self.cfg
        B, T, _ = x.shape
        H, hd, dl, dr = c.n_heads, c.head_dim, c.kv_latent_dim, c.rope_dim
        pos, cache = ctx.pos, ctx.cache

        q = self.wq_b(self.q_norm(self.wq_a(x))).view(B, T, H, hd + dr).transpose(1, 2)
        q_nope, q_pe = q.split([hd, dr], -1)
        q_pe = rope(q_pe, pos, c.rope_theta)
        q_lat = torch.einsum("bhtd,hdl->bhtl", q_nope, self.w_uk)
        qq = torch.cat([q_lat, q_pe], -1)  # [B,H,T,dl+dr]

        st = cache.kv.setdefault(self.writer, {})
        if write:
            kv = self.wkv_a(x)
            cn, kr = kv.split([dl, dr], -1)
            cn = self.kv_norm(cn)
            kr = rope(kr, pos, c.rope_theta)
            if "c" not in st:
                st["c"], st["kr"] = cn[:, :0], kr[:, :0]
                st["cb"] = x.new_zeros(B, 0, dl + dr)
            st["c"] = torch.cat([st["c"], cn], 1)
            st["kr"] = torch.cat([st["kr"], kr], 1)
            self._update_blocks(st, B)

        Cl, Kr, Cb = st["c"], st["kr"], st["cb"]
        L = Cl.shape[1]
        Dk = dl + dr
        long_ctx = c.dense_ctx_limit < L
        scale = 1.0 / math.sqrt(hd + dr)
        K = torch.cat([Cl, Kr], -1)  # [B,L,Dk]
        jpos = torch.arange(L, device=x.device)
        causal = jpos[None, :] <= pos[:, None]  # [T,L]
        if not long_ctx:
            Kx = K[:, None].expand(B, H, L, Dk)
            Vx = Cl[:, None].expand(B, H, L, dl)
            o_lat = F.scaled_dot_product_attention(qq, Kx, Vx, attn_mask=causal, scale=scale)
        else:
            blk = c.compress_block
            Nb = Cb.shape[1]
            blk_end = (torch.arange(Nb, device=x.device) + 1) * blk - 1
            # queries whose own prefix still fits the dense limit stay dense (keeps the
            # result independent of how the sequence is chunked into forward calls)
            dense_q = (pos + 1) <= c.dense_ctx_limit  # [T]
            cmask = (blk_end[None, :] <= pos[:, None]) & ~dense_q[:, None]  # [T,Nb]
            sc = torch.einsum("bhtd,bnd->btn", qq, Cb) / H
            sc = sc.masked_fill(~cmask[None], float("-inf"))
            k_sel = min(c.select_blocks, Nb)
            sel = torch.zeros(B, T, Nb, dtype=torch.bool, device=x.device)
            if k_sel > 0:
                sel.scatter_(-1, sc.topk(k_sel, -1).indices, True)
            sel = sel & cmask[None]
            jblk = (jpos // blk).clamp(max=max(Nb - 1, 0))
            raw_sel = sel.gather(-1, jblk[None, None].expand(B, T, L)) & (jpos < Nb * blk)[None, None]
            local = (pos[:, None] - jpos[None, :]) < c.swa_window
            rmask = causal[None] & (raw_sel | local[None] | dense_q[None, :, None])  # [B,T,L]
            mask = torch.cat([cmask[None].expand(B, T, Nb), rmask], -1)[:, None]
            Kall = torch.cat([Cb, K], 1)[:, None].expand(B, H, Nb + L, Dk)
            Vall = torch.cat([Cb[..., :dl], Cl], 1)[:, None].expand(B, H, Nb + L, dl)
            o_lat = F.scaled_dot_product_attention(qq, Kall, Vall, attn_mask=mask, scale=scale)

        o = torch.einsum("bhtl,hld->bhtd", o_lat, self.w_uv)
        return self.wo(o.transpose(1, 2).reshape(B, T, H * hd))


def causal_gqa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Causal self-attention over one whole document with shared KV heads."""
    repeat = query.shape[1] // key.shape[1]
    if repeat != 1:
        key, value = key.repeat_interleave(repeat, 1), value.repeat_interleave(repeat, 1)
    return F.scaled_dot_product_attention(query, key, value, is_causal=True)


def masked_gqa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    """Use the writer's exact visibility mask, including the query token itself."""
    repeat = query.shape[1] // key.shape[1]
    return F.scaled_dot_product_attention(
        query, key.repeat_interleave(repeat, 1), value.repeat_interleave(repeat, 1), attn_mask=visible
    )


class DSAGlobalAttention(Module):
    """Raw GQA K/V and hard token selection shared by a KV-writer group."""

    def __init__(self, cfg: Omni100TDsaGeometry, idx: int):
        super().__init__()
        self.cfg, self.idx, self.writer = cfg, idx, cfg.kv_writer(idx)
        self.wq = Linear(cfg.d_model, cfg.n_heads * cfg.head_dim)
        self.wo = Linear(cfg.n_heads * cfg.head_dim, cfg.d_model)
        if self.writer == idx:
            self.wk = Linear(cfg.d_model, cfg.global_kv_heads * cfg.head_dim)
            self.wv = Linear(cfg.d_model, cfg.global_kv_heads * cfg.head_dim)
            # The reference uses only hard indices and has no indexer loss.
            self.wq_idx = Linear(cfg.d_model, cfg.dsa_index_heads * cfg.dsa_index_dim).requires_grad_(False)
            self.wk_idx = Linear(cfg.d_model, cfg.dsa_index_dim).requires_grad_(False)
            self.w_ih = Linear(cfg.d_model, cfg.dsa_index_heads).requires_grad_(False)

    @torch.no_grad()
    def _select(self, x: torch.Tensor, key: torch.Tensor, pos: torch.Tensor):
        c = self.cfg
        b, t, _ = x.shape
        q = self.wq_idx(x).view(b, t, c.dsa_index_heads, c.dsa_index_dim).float()
        gates = self.w_ih(x).float().softmax(-1)
        score = torch.einsum("bthd,bld->bthl", q, key.float()).relu()
        score = torch.einsum("bthl,bth->btl", score, gates)
        key_pos = torch.arange(key.shape[1], device=x.device)
        distance = pos[:, None] - key_pos[None, :]
        score = score + c.dsa_tie_eps / (1 + distance.clamp_min(0).float())
        indices = score.masked_fill(distance < 0, float("-inf")).topk(min(c.dsa_top_k, key.shape[1]), -1).indices
        if x.is_meta and key.shape[1] == t and t <= c.dsa_top_k:
            # Capture supplies positions 0..T-1. Every causal key fits.
            return None
        # One [B,T,L] selection shared by the writer and its readers.
        # Preserve self even when it falls outside the selected top-k.
        selection = torch.zeros_like(score, dtype=torch.bool)
        selection.scatter_(-1, indices, True)
        return (selection & (distance >= 0)) | (distance == 0)

    def forward(self, x: torch.Tensor, ctx: StepCtx, write: bool) -> torch.Tensor:
        c = self.cfg
        b, t, _ = x.shape
        h, kv_heads, hd = c.n_heads, c.global_kv_heads, c.head_dim
        q = ctx.rotate(self.wq(x).view(b, t, h, hd).transpose(1, 2), c.rope_theta)
        st = ctx.cache.kv.setdefault(self.writer, {})
        if write:
            st["gk"] = ctx.rotate(self.wk(x).view(b, t, kv_heads, hd).transpose(1, 2), c.rope_theta)
            st["gv"] = self.wv(x).view(b, t, kv_heads, hd).transpose(1, 2)
            st["gk"] = _gather_sequence(st["gk"], 2, ctx.cp_mesh)
            st["gv"] = _gather_sequence(st["gv"], 2, ctx.cp_mesh)
            st["ik"] = _gather_sequence(self.wk_idx(x), 1, ctx.cp_mesh)
        if self.writer == self.idx:
            ctx.cache.dsa_selection[self.writer] = self._select(x, st["ik"], ctx.pos)
        k, v = st["gk"], st["gv"]
        selection = ctx.cache.dsa_selection[self.writer]
        result = causal_gqa(q, k, v) if selection is None else masked_gqa(q, k, v, selection[:, None])
        return self.wo(result.transpose(1, 2).reshape(b, t, h * hd))


class SWAttention(Module):
    def __init__(self, cfg: TinyGeometry, idx: int):
        super().__init__()
        self.cfg, self.idx, self.writer = cfg, idx, cfg.kv_writer(idx)
        H, Hk, hd = cfg.n_heads, cfg.swa_kv_heads, cfg.head_dim
        self.wq = Linear(cfg.d_model, H * hd)
        self.wo = Linear(H * hd, cfg.d_model)
        if self.writer == idx:
            self.wk = Linear(cfg.d_model, Hk * hd)
            self.wv = Linear(cfg.d_model, Hk * hd)

    def forward(self, x, ctx: StepCtx, write: bool):
        c = self.cfg
        B, T, _ = x.shape
        H, Hk, hd, W = c.n_heads, c.swa_kv_heads, c.head_dim, c.swa_window
        pos, cache = ctx.pos, ctx.cache
        q = ctx.rotate(self.wq(x).view(B, T, H, hd).transpose(1, 2), c.rope_theta)
        st = cache.kv.setdefault(self.writer, {})
        if write:
            k = ctx.rotate(self.wk(x).view(B, T, Hk, hd).transpose(1, 2), c.rope_theta)
            v = self.wv(x).view(B, T, Hk, hd).transpose(1, 2)
            k = _gather_sequence(k, 2, ctx.cp_mesh)
            v = _gather_sequence(v, 2, ctx.cp_mesh)
            if "k" not in st:
                st["k"], st["v"] = k[:, :, :0], v[:, :, :0]
            st["k"] = torch.cat([st["k"], k], 2)
            st["v"] = torch.cat([st["v"], v], 2)
        K, V = st["k"], st["v"]
        Lk = K.shape[2]
        if isinstance(c, Omni100TDsaGeometry) and x.is_meta and Lk == T and T <= W:
            o = causal_gqa(q, K, V)
        else:
            kpos = torch.arange(Lk, device=x.device)
            mask = (kpos[None, :] <= pos[:, None]) & ((pos[:, None] - kpos[None, :]) < W)
            rep = H // Hk
            o = F.scaled_dot_product_attention(
                q, K.repeat_interleave(rep, 1), V.repeat_interleave(rep, 1), attn_mask=mask
            )
        return self.wo(o.transpose(1, 2).reshape(B, T, H * hd))


class VariableWidthDispatcher(AllToAllTokenDispatcher):
    """The expert output can be narrower than the dispatched payload."""

    def _unpermute(self, routed_output_RD, input_shape, permuted_indices):
        return super()._unpermute(routed_output_RD, (input_shape[0], routed_output_RD.size(1)), permuted_indices)


class ChannelDispatcher(VariableWidthDispatcher):
    """Dispatch one channel count with each expert assignment."""

    def _local_reorder(self, x_TD, topk_scores_TK, topk_expert_ids_TK):
        tokens, widths = x_TD.split([x_TD.size(1) - self.top_k, self.top_k], dim=1)
        order = topk_expert_ids_TK.reshape(-1).argsort(stable=True)
        rows = order // self.top_k
        payload = torch.cat((tokens[rows], widths.reshape(-1, 1)[order]), dim=1)
        return payload, rows, topk_scores_TK.reshape(-1)[order]


def shard_expert_weights(module: Module, mesh: DeviceMesh) -> None:
    """Let E-FSDP split rows even with fewer local experts than data-parallel ranks."""
    for name in ("w_gate", "w_up", "w_down"):
        flat = getattr(module, name).detach().flatten(0, 1)
        setattr(module, name, nn.Parameter(distribute_tensor(flat, mesh, [Shard(0)])))


class MoE(Module):
    """Coarse experts with nested channel groups. Loop 1: dynamic top-k (threshold, k_min..k_max).
    Later core loops: fixed top-`later_k`. Each token's channel budget k * G * width_avg groups is
    split across its experts by routing weight; expert e for that token uses the first g groups."""

    route_bias: torch.Tensor
    route_tau: torch.Tensor

    def __init__(self, cfg: TinyGeometry):
        super().__init__()
        self.cfg = cfg
        E, d, ff = cfg.n_experts, cfg.d_model, cfg.expert_ff
        self.router = Linear(d, E)
        # Training-time controllers, not gradient-trained: bias balances expert load (selection
        # only), tau steers the mean k toward k_avg. Both are frozen in eval mode.
        self.mm_dtype: torch.dtype | None = None
        self.register_buffer("route_bias", torch.zeros(E))
        self.register_buffer("route_tau", torch.full((), float(cfg.route_threshold)))
        self.w_gate = nn.Parameter(torch.empty(E, ff, d))
        self.w_up = nn.Parameter(torch.empty(E, ff, d))
        self.w_down = nn.Parameter(torch.empty(E, d, ff))
        for w in (self.w_gate, self.w_up, self.w_down):
            nn.init.normal_(w, std=cfg.init_std)
        self.shared = ModuleList([SwiGLU(d, cfg.shared_ff) for _ in range(cfg.n_shared_experts)])

    def shard_experts(self, mesh):
        """Shard contiguous expert blocks before FSDP partitions their rows."""
        if self.cfg.n_experts % mesh.size():
            raise ValueError("Omni expert count must be divisible by EP")
        self._debug_force_load_balance = True
        self.token_dispatcher = ChannelDispatcher(
            ChannelDispatcher.Config(
                num_experts=self.cfg.n_experts,
                top_k=round(self.cfg.k_avg),
                absorb_router_scores=isinstance(self.cfg, Omni100TDsaGeometry) and self.cfg.absorb_router_scores,
            )
        )
        self.token_dispatcher.wire_meshes(ep_mesh=mesh)
        shard_expert_weights(self, mesh)

    def _grouped_experts(self, payload, counts, *, routed_scores: torch.Tensor | None = None):
        c = self.cfg
        # A zero/one-row narrow can be contiguous with a D+1 row stride.
        # The grouped matmul ABI requires an aligned row even on empty owners.
        tokens = payload[:, : c.d_model].to(dtype=torch.bfloat16, memory_format=torch.contiguous_format, copy=True)
        # Meta knows the reference mean active width, not the maximum
        # channel prefix per expert. Storage and FSDP retain all channels.
        active = c.expert_ff
        if tokens.is_meta:
            # Model the expectation across routes, not a single rounded
            # number of channel groups for every token (3.6 groups at 45%).
            active = max(1, round(c.expert_ff * c.expert_width_avg))
        widths = payload[:, c.d_model :] * (c.expert_ff // c.expert_groups)
        offsets = counts.cumsum(0, dtype=torch.int32)

        def project(x, weight, rows, cols):
            local = weight.to_local() if isinstance(weight, DTensor) else weight
            matrices = local.view(counts.numel(), rows, cols)
            if active < c.expert_ff:
                matrices = matrices.narrow(2 if weight is self.w_down else 1, 0, active)
            return torch._grouped_mm(x, matrices.bfloat16().transpose(1, 2), offs=offsets)

        gate = project(tokens, self.w_gate, c.expert_ff, c.d_model)
        up = project(tokens, self.w_up, c.expert_ff, c.d_model)
        mask = torch.arange(active, device=tokens.device) < widths
        hidden = gated_activation(up, gate) * mask
        if routed_scores is not None:
            # Apply each route once, after masking and before the bias-free down projection.
            # A non-scalar FP32 score promotes the multiply without saving an FP32 copy of hidden.
            hidden = (hidden * routed_scores.float().reshape(-1, 1)).to(hidden.dtype)
        return project(hidden, self.w_down, c.d_model, c.expert_ff).to(payload.dtype)

    def _dispatch_balanced(self, x, keep, weights):
        # Same round-robin geometry as the simulator's balanced EP split proof.
        k = self.token_dispatcher.top_k
        ids = torch.arange(x.size(0) * k, device=x.device).view(-1, k) % self.cfg.n_experts
        # Only owner placement and fanout are synthetic. Preserve the native
        # threshold, normalization, width budget and router gradient path.
        groups = self._channels(keep, weights)[:, :k]
        weights = weights[:, :k]
        counts = torch.zeros(self.cfg.n_experts, device=x.device, dtype=torch.int64)
        counts.scatter_add_(0, ids.flatten(), torch.ones_like(ids).flatten())
        packed = torch.cat((x, groups.to(x.dtype)), dim=1)
        return self._ep_experts(x, packed, weights, ids, counts)

    def _ep_experts(self, x, packed, weights, ids, counts):
        payload, local_counts, metadata = self.token_dispatcher.dispatch(packed, weights, ids, counts)
        output = self._grouped_experts(payload, local_counts, routed_scores=metadata.routed_scores_R)
        return self.token_dispatcher.combine(output, metadata, x), None

    def _route(self, scores, later: bool = False, *, routing=None):
        c = self.cfg
        bias, tau = (self.route_bias, self.route_tau) if routing is None else routing
        k = c.later_k if later else c.k_max
        _, idx = (scores + bias).topk(k, -1)
        vals = scores.gather(-1, idx)
        if later:
            keep = torch.ones_like(vals, dtype=torch.bool)
        else:
            keep = vals >= tau
            keep[:, : c.k_min] = True
        w = vals * keep
        return idx, keep, w / w.sum(-1, keepdim=True)

    def _channels(self, keep, w):
        """Groups per (token, slot): budget n_kept * G * width_avg split by routing weight."""
        c = self.cfg
        G = c.expert_groups
        budget = keep.sum(-1, keepdim=True).float() * G * c.expert_width_avg
        g = torch.round(budget * w.float()).clamp(1, G).long()
        return torch.where(keep, g, torch.zeros_like(g))

    @torch.no_grad()
    def _update_routing(self, idx, keep, cp_mesh=None):
        c = self.cfg
        if idx.is_meta:
            load = torch.zeros_like(self.route_bias)
            load.scatter_add_(0, idx.flatten(), keep.flatten().to(load.dtype))
        else:
            load = torch.bincount(idx[keep], minlength=c.n_experts).to(self.route_bias.dtype)
        if cp_mesh is not None:
            load = funcol.all_reduce(load, "sum", cp_mesh)
            fanout = load.sum() / (keep.size(0) * cp_mesh.size())
        else:
            fanout = keep.sum(-1).float().mean()
        self.route_bias -= c.route_bias_lr * torch.sign(load - load.mean())
        err = (fanout - c.k_avg) / c.k_avg
        self.route_tau.add_(c.route_tau_lr * err).clamp_(0.01, 0.99)

    def forward(
        self, x: torch.Tensor, later: bool = False, *, replay: LayerReplay | None = None, cp_mesh=None
    ) -> torch.Tensor:
        x2 = x.reshape(-1, self.cfg.d_model)
        scores = torch.sigmoid(self.router(x2).float())
        update = self.training and not later
        if replay is not None and update:
            # Both checkpoint passes must use the original threshold and bias.
            # Only the first pass advances the controller for the next batch.
            update = replay.routing is None
            if update:
                replay.routing = (self.route_bias.clone(), self.route_tau.clone())
        idx, keep, weights = self._route(scores, later, routing=replay.routing if replay else None)
        shared_output = None
        if hasattr(self, "token_dispatcher"):
            if not x.is_meta:
                raise ValueError("Balanced Omni100T EP is only available for Meta capture")
            # The threshold controller still observes its native top-k. Only
            # the expert workload follows the synthetic mean fanout.
            out, shared_output = self._dispatch_balanced(x2, keep, weights)
        else:
            out = self._local_experts(x2, idx, keep, weights, later)

        if update:
            self._update_routing(idx, keep, cp_mesh)
        if shared_output is None:
            for shared in self.shared:
                out = out + shared(x2)
        else:
            out = out + shared_output
        return out.view_as(x)

    def _local_experts(self, x2, idx, keep, weights, later):
        c = self.cfg
        groups = self._channels(keep, weights)
        weights = weights.to(x2.dtype)
        if x2.is_meta:
            layout = self._meta_layout(x2.shape[0], later, x2.device)
        else:
            layout = self._expert_layout(idx, keep, groups)

        group_width = c.expert_ff // c.expert_groups
        out = torch.zeros_like(x2)
        for expert, rows, slots, max_groups in layout:
            width = max_groups * group_width
            xe = x2[rows]
            gate = _projection(xe, self.w_gate[expert, :width], self.mm_dtype)
            up = _projection(xe, self.w_up[expert, :width], self.mm_dtype)
            used_width = groups[rows, slots, None] * group_width
            mask = torch.arange(width, device=x2.device) < used_width
            ye = _projection(
                gated_activation(up, gate) * mask.to(x2.dtype), self.w_down[expert, :, :width], self.mm_dtype
            )
            out.index_add_(0, rows, ye * weights[rows, slots, None])

        return out

    @staticmethod
    def _expert_layout(
        idx: torch.Tensor, keep: torch.Tensor, groups: torch.Tensor
    ) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, int]]:
        for expert in idx[keep].unique().tolist():
            rows, slots = ((idx == expert) & keep).nonzero(as_tuple=True)
            yield expert, rows, slots, int(groups[rows, slots].max())

    def _meta_layout(
        self, tokens: int, later: bool, device: torch.device
    ) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, int]]:
        # Materialize a deterministic balanced shape sample. Meta has no
        # values for unique, nonzero or the largest channel prefix.
        c = self.cfg
        k = c.later_k if later else round(c.k_avg)
        width = round(c.expert_groups * c.expert_width_avg)
        for expert in range(min(c.n_experts, tokens * k)):
            pair = torch.arange(expert, tokens * k, c.n_experts, device=device)
            yield expert, pair // k, pair % k, width


class ChannelGroupMoE(Module):
    """Omni20T v2 routed experts, batched by the token count of each selected channel group."""

    def __init__(self, cfg: Omni20TTinyGeometry):
        super().__init__()
        self.cfg = cfg
        experts, dim, width = cfg.n_experts, cfg.d_model, cfg.expert_ff
        self.router = Linear(dim, experts)
        # Only hard indices use these weights, so the reference yields no gradient.
        self.channel_router = Linear(dim, cfg.expert_groups).requires_grad_(False)
        self.route_bias = nn.Parameter(torch.zeros(experts), requires_grad=False)
        self.w_gate = nn.Parameter(torch.empty(experts, width, dim))
        self.w_up = nn.Parameter(torch.empty(experts, width, dim))
        self.w_down = nn.Parameter(torch.empty(experts, dim, width))
        for weight in (self.w_gate, self.w_up, self.w_down):
            nn.init.normal_(weight, std=cfg.init_std)
        self.shared = ModuleList(SwiGLU(dim, cfg.shared_ff) for _ in range(cfg.n_shared_experts))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        tokens = x.reshape(-1, cfg.d_model)
        scores = torch.sigmoid(self.router(tokens).float())
        group_scores = self.channel_router(tokens).float()
        selected = (scores + self.route_bias).topk(cfg.k_max, -1).indices
        values = scores.gather(-1, selected)
        keep = values >= cfg.route_threshold
        keep[:, : cfg.k_min] = True
        weights = values * keep
        weights = (weights / weights.sum(-1, keepdim=True)).to(tokens.dtype)
        active_groups = max(1, min(cfg.expert_groups, round(cfg.expert_groups * cfg.expert_width_avg)))
        group_ids = group_scores.topk(active_groups, -1).indices
        if x.is_meta:
            batches = self._meta_batches(tokens.shape[0], active_groups, x.device)
        else:
            batches = self._routed_batches(selected, keep, group_ids)

        # Each batch contains (expert, channel group) pairs with exactly the
        # same M. Batched GEMM is grouped GEMM within this bucket, without
        # padding or casting the FP32 workload to the native _grouped_mm dtype.
        split_gate = self.w_gate.unflatten(1, (cfg.expert_groups, -1))
        split_up = self.w_up.unflatten(1, (cfg.expert_groups, -1))
        split_down = self.w_down.unflatten(2, (cfg.expert_groups, -1)).transpose(1, 2)
        out = torch.zeros_like(tokens)
        for experts, groups, rows, slots in batches:
            packed = tokens[rows]
            gate = torch.bmm(packed, split_gate[experts, groups].transpose(-2, -1))
            up = torch.bmm(packed, split_up[experts, groups].transpose(-2, -1))
            result = torch.bmm(F.silu(gate) * up, split_down[experts, groups].transpose(-2, -1))
            out.index_add_(0, rows.flatten(), (result * weights[rows, slots, None]).flatten(0, 1))
        for shared in self.shared:
            out = out + shared(tokens)
        return out.view_as(x)

    def _routed_batches(
        self, selected: torch.Tensor, keep: torch.Tensor, group_ids: torch.Tensor
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        # Sort only the actual assignments. Offsets point into the packed
        # rows/slots for each (expert, group); absent pairs consume no work.
        rows, slots = keep.nonzero(as_tuple=True)
        group_count = self.cfg.expert_groups
        pair_ids = selected[rows, slots, None] * group_count + group_ids[rows]
        sorted_pairs, order = pair_ids.flatten().sort(stable=True)
        pairs, counts = sorted_pairs.unique_consecutive(return_counts=True)
        offsets = counts.cumsum(0) - counts
        for count in sorted(set(counts.tolist())):
            bucket = (counts == count).nonzero(as_tuple=True)[0]
            pairs_in_bucket = pairs[bucket]
            positions = offsets[bucket, None] + torch.arange(count, device=selected.device)
            routes = order[positions] // group_ids.shape[1]
            yield pairs_in_bucket // group_count, pairs_in_bucket % group_count, rows[routes], slots[routes]

    def _meta_route_plan(self, tokens: int, active_groups: int) -> dict[tuple[int, int], list[tuple[int, int]]]:
        # Same balanced experts and rotated groups as the unbatched Meta path.
        # Compute integer metadata on the host, without dispatching a Tensor
        # construction for every expert or channel group.
        cfg = self.cfg
        k = round(cfg.k_avg)
        plan: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for row in range(tokens):
            first_route = row * k
            phase = row + first_route // cfg.n_experts
            for slot in range(k):
                expert = (first_route + slot) % cfg.n_experts
                for offset in range(active_groups):
                    group = (phase + offset) % cfg.expert_groups
                    plan[expert, group].append((row, slot))
        return plan

    def _meta_batches(
        self, tokens: int, active_groups: int, device: torch.device
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        buckets: dict[int, list[tuple[int, int, list[tuple[int, int]]]]] = defaultdict(list)
        for (expert, group), routes in self._meta_route_plan(tokens, active_groups).items():
            buckets[len(routes)].append((expert, group, routes))
        for bucket in buckets.values():
            experts = torch.tensor([expert for expert, _, _ in bucket], dtype=torch.long, device=device)
            groups = torch.tensor([group for _, group, _ in bucket], dtype=torch.long, device=device)
            rows = torch.tensor(
                [[row for row, _ in routes] for _, _, routes in bucket], dtype=torch.long, device=device
            )
            slots = torch.tensor(
                [[slot for _, slot in routes] for _, _, routes in bucket], dtype=torch.long, device=device
            )
            yield experts, groups, rows, slots


class MemoryLayer(Module):
    table: "nn.Parameter | OmniHostTable"
    mult: torch.Tensor
    add: torch.Tensor

    def __init__(self, cfg: TinyGeometry, idx: int):
        super().__init__()
        self.cfg, self.idx = cfg, idx
        self.lookup_stream = None
        O, Hm, Dm, R = len(cfg.ngram_orders), cfg.mem_heads, cfg.mem_dim, cfg.mem_rows
        if isinstance(cfg, Omni100TDsaGeometry) and cfg.host_engram:
            from .host_engram import OmniHostTable

            self.table = OmniHostTable(OmniHostTable.Config(capacity=R, num_heads=O * Hm, head_dim=Dm, layer_idx=idx))
            nn.init.normal_(self.table.weight, std=cfg.init_std)
        else:
            self.table = nn.Parameter(torch.empty(O * Hm * R, Dm))
            nn.init.normal_(self.table, std=cfg.init_std)
        self.register_buffer("mult", torch.empty(O, Hm, dtype=torch.long), persistent=False)
        self.register_buffer("add", torch.empty(O, Hm, dtype=torch.long), persistent=False)
        self.reset_hash()
        din = O * Hm * Dm
        self.wk = Linear(din, cfg.d_model)
        self.wv = Linear(din, cfg.d_model)
        self.gate_nx = RMSNorm(cfg, cfg.d_model)
        self.gate_nk = RMSNorm(cfg, cfg.d_model)
        f = cfg.fw_dim
        self.fw_q, self.fw_k, self.fw_v = (
            Linear(cfg.d_model, f),
            Linear(cfg.d_model, f),
            Linear(cfg.d_model, f),
        )
        self.fw_b = Linear(cfg.d_model, 1)
        self.fw_o = Linear(f, cfg.d_model)

    def reset_hash(self) -> None:
        if self.mult.is_meta:
            return
        generator = torch.Generator(device="cpu").manual_seed(1234 + self.idx)
        self.mult.copy_(torch.randint(1, 2**30, self.mult.shape, generator=generator, device="cpu") * 2 + 1)
        self.add.copy_(torch.randint(0, 2**30, self.add.shape, generator=generator, device="cpu"))

    def _lookup(self, ids_ctx, T):
        c = self.cfg
        m1 = c.max_order - 1
        R, Hm = c.mem_rows, c.mem_heads
        MOD = 2**31 - 1
        idx_all, valid_all = [], []
        for oi, o in enumerate(c.ngram_orders):
            hv = torch.zeros_like(ids_ctx[:, m1 : m1 + T])
            valid = torch.ones_like(hv, dtype=torch.bool)
            for j in range(o):
                g = ids_ctx[:, m1 - j : m1 - j + T]
                valid = valid & (g >= 0)
                hv = (hv * 1000003 + g.clamp(min=0) + 1) % MOD
            for h in range(Hm):
                idx_all.append((hv * self.mult[oi, h] + self.add[oi, h]) % R + (oi * Hm + h) * R)
                valid_all.append(valid)
        idx = torch.stack(idx_all, -1)  # [B,T,O*Hm]
        valid = torch.stack(valid_all, -1)
        emb = F.embedding(idx, self.table) if isinstance(self.table, nn.Parameter) else self.table(idx, valid)
        return (emb * valid[..., None].to(emb.dtype)).flatten(-2)

    # ---- per-session fast weights: exact delta rule, chunkwise-parallel (WY/UT) form ----------
    #   S_t = S_{t-1} + u_t k_t^T,   u_t = b_t (v_t - S_{t-1} k_t),   o_t = S_t q_t
    # Within a chunk starting from committed state S_c (rows are tokens):
    #   (I + tril_strict(diag(b) K K^T)) U = diag(b) (V - K S_c^T)
    #   O = Q S_c^T + tril(Q K^T) U,           S_next = S_c + U^T K
    # S is committed only at chunk boundaries; the P tokens of an unfinished chunk are kept as
    # (k, u) rows. u depends only on S_c and earlier tokens, so pending rows stay valid and the
    # result is independent of how the sequence is split into forward calls.

    def _fast_weights(self, x, st, write: bool):
        q = self.fw_q(x).float()
        k = F.normalize(self.fw_k(x).float(), dim=-1)
        v = self.fw_v(x).float()
        b = torch.sigmoid(self.fw_b(x).float())
        return self._fast_weight_recurrence(q, k, v, b, st, write).to(x.dtype)

    def _fast_weight_recurrence(self, q, k, v, b, st, write: bool):
        B, T, f = q.shape
        C = self.cfg.fw_chunk
        if "S" not in st:
            st.update(S=q.new_zeros(B, f, f, dtype=torch.float32), pk=k[:, :0], pu=v[:, :0])
        P = st["pk"].shape[1]
        n_tot = P + T
        S = st["S"]
        pk, pu = st["pk"], st["pu"]
        K = torch.cat([pk, k], 1)
        outs, Us = [], [pu]
        for ci in range(math.ceil(n_tot / C)):
            lo, hi = ci * C, min((ci + 1) * C, n_tot)
            a = max(lo, P)  # first new token in this chunk
            Kp, Up = K[:, lo:a], pu[:, lo:a]  # pending rows (first chunk only)
            Kn = K[:, a:hi]
            Vn, bn, Qn = (
                v[:, a - P : hi - P],
                b[:, a - P : hi - P],
                q[:, a - P : hi - P],
            )
            St = S.transpose(1, 2)
            rhs = bn * (Vn - Kn @ St - (Kn @ Kp.transpose(1, 2)) @ Up)
            A = torch.tril(bn * (Kn @ Kn.transpose(1, 2)), -1)
            eye = torch.eye(hi - a, dtype=A.dtype, device=A.device).expand_as(A)
            Un = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)
            outs.append(Qn @ St + (Qn @ Kp.transpose(1, 2)) @ Up + torch.tril(Qn @ Kn.transpose(1, 2)) @ Un)
            Us.append(Un)
            if write and hi - lo == C:
                S = S + torch.cat([Up, Un], 1).transpose(1, 2) @ K[:, lo:hi]
        o = torch.cat(outs, 1)
        if write:
            U = torch.cat(Us, 1)
            n_full = (n_tot // C) * C
            st.update(S=S, pk=K[:, n_full:], pu=U[:, n_full:])
        return o

    def prefetch(self, ctx: StepCtx, length: int) -> torch.Tensor | None:
        if self.lookup_stream is None:
            return None
        device = torch.get_device_module(ctx.ids_ctx.device)
        self.lookup_stream.wait_stream(device.current_stream())
        with device.stream(self.lookup_stream):
            return self._lookup(ctx.ids_ctx, length)

    def forward(self, x, ctx: StepCtx, write: bool = True, prefetched: torch.Tensor | None = None):
        c = self.cfg
        T = x.shape[1]
        if prefetched is None:
            m = self._lookup(ctx.ids_ctx, T)
        else:
            # Only the table projections need the rows. The residual and attention
            # paths can run while requests and replies are in flight.
            main = torch.get_device_module(x.device).current_stream()
            main.wait_stream(self.lookup_stream)
            if not prefetched.is_meta:
                prefetched.record_stream(main)
            m = prefetched
        kx, vx = self.wk(m), self.wv(m)
        g = torch.sigmoid((self.gate_nx(x) * self.gate_nk(kx)).sum(-1, keepdim=True) / math.sqrt(c.d_model))
        out = g * vx
        st = ctx.cache.fw.setdefault(self.idx, {})
        # Fast weights depend on the prefix state and incomplete prior
        # chunks. Replay the full recurrence and project only local outputs.
        fast = self._fast_weights(_gather_sequence(x, 1, ctx.cp_mesh), st, write)
        if ctx.cp_mesh is not None:
            fast = fast.narrow(1, ctx.cp_mesh.get_local_rank() * T, T)
        out = out + self.fw_o(fast)
        return out


def sinkhorn(logits: torch.Tensor, iterations: int) -> torch.Tensor:
    matrix = torch.exp(logits)
    for _ in range(iterations):
        matrix = matrix / matrix.sum(-1, keepdim=True)
        matrix = matrix / matrix.sum(-2, keepdim=True)
    return matrix


def collapse_streams(stream: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    return torch.einsum("btn,btnd->btd", pre.to(stream.dtype), stream)


def expand_streams(stream: torch.Tensor, matrix: torch.Tensor, post: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mixed = torch.einsum("btij,btjd->btid", matrix.to(stream.dtype), stream)
    return mixed + post.to(stream.dtype)[..., None] * y[:, :, None, :]


class StreamMix(Module):
    """X [B,T,n,d]:  x_in = sum_i a_i X_i ;  y = f(x_in) ;  X' = H X + b ⊗ y,
    a = sigmoid(.), b = 2 sigmoid(.), H = Sinkhorn(exp(.)) doubly stochastic; all input-dependent.
    All streams start as copies of the input and every other init is permutation-symmetric, so
    post_b favors stream `slot % n` (b = 1.5, others lower, mean b = 1) to break that symmetry."""

    def __init__(self, cfg: TinyGeometry, slot: int = 0):
        super().__init__()
        n, d = cfg.n_streams, cfg.d_model
        self.cfg, self.n = cfg, n
        self.norm = RMSNorm(cfg, n * d)
        self.proj = Linear(n * d, 2 * n + n * n)
        nn.init.zeros_(self.proj.weight)
        self.pre_b = nn.Parameter(torch.zeros(n))
        post = torch.zeros(n)
        if n > 1 and not isinstance(cfg, Omni20TTinyGeometry):
            hi, lo = 0.75, (n / 2.0 - 0.75) / (n - 1)  # sigmoid targets; mean = 0.5
            post = post + math.log(lo / (1.0 - lo))
            post[slot % n] = math.log(hi / (1.0 - hi))
        self.post_b = nn.Parameter(post)
        self.res_b = nn.Parameter(torch.eye(n) * 4.0)

    def _pre(self, X):
        c, n = self.cfg, self.n
        B, T, _, d = X.shape
        dyn = self.proj(self.norm(X.reshape(B, T, n * d))).float()
        a = torch.sigmoid(self.pre_b + dyn[..., :n])
        b = 2 * torch.sigmoid(self.post_b + dyn[..., n : 2 * n])
        matrix = sinkhorn(self.res_b + dyn[..., 2 * n :].view(B, T, n, n), c.sinkhorn_iters)
        return collapse_streams(X, a), b, matrix

    def forward(self, X, fn: Callable):
        collapsed, post, matrix = self._pre(X)
        return expand_streams(X, matrix, post, fn(collapsed))


class DecoderLayer(Module):
    def __init__(self, cfg: TinyGeometry, idx: int):
        super().__init__()
        self.cfg, self.idx = cfg, idx
        self.is_writer = cfg.kv_writer(idx) == idx
        self.attn_mix = StreamMix(cfg, 3 * idx)
        self.attn_norm = RMSNorm(cfg, cfg.d_model)
        self.ple_proj = Linear(cfg.ple_dim, cfg.d_model)
        self.attn: DSAGlobalAttention | GlobalAttention | SWAttention
        if cfg.is_global(idx):
            self.attn = (
                DSAGlobalAttention(cfg, idx) if isinstance(cfg, Omni100TDsaGeometry) else GlobalAttention(cfg, idx)
            )
        else:
            self.attn = SWAttention(cfg, idx)
        self.mem: MemoryLayer | None
        if cfg.is_mem(idx):
            self.mem_mix = StreamMix(cfg, 3 * idx + 1)
            self.mem_norm = RMSNorm(cfg, cfg.d_model)
            self.mem = MemoryLayer(cfg, idx)
        else:
            self.mem = None
        self.ffn: ChannelGroupMoE | MoE | SwiGLU | None
        if cfg.has_ffn(idx):
            self.ffn_mix = StreamMix(cfg, 3 * idx + 2)
            self.ffn_norm = RMSNorm(cfg, cfg.d_model)
            if cfg.is_moe(idx):
                self.ffn = ChannelGroupMoE(cfg) if isinstance(cfg, Omni20TTinyGeometry) else MoE(cfg)
            else:
                self.ffn = SwiGLU(cfg.d_model, cfg.dense_ff)
        else:
            self.ffn = None  # attention(+memory)-only layer

    def forward(
        self, x: torch.Tensor, ctx: StepCtx | LayerReplay, first_pass: bool, run_ffn: bool = True, *checkpoint_inputs
    ):
        keys = ("gk", "gv") if self.cfg.is_global(self.idx) else ("k", "v")
        if isinstance(ctx, LayerReplay):
            replay = ctx
            # Replay must neither append to SWA state nor advance fast weights.
            pos, ids_ctx, ple, *shared = checkpoint_inputs
            step_ctx = StepCtx(pos, SequenceState(), ids_ctx, ple, replay.cp_mesh)
            if not self.is_writer:
                k, v, selection = shared
                writer = self.attn.writer
                step_ctx.cache.kv[writer] = dict(zip(keys, (k, v), strict=True))
                step_ctx.cache.dsa_selection[writer] = selection
        else:
            replay = None
            step_ctx = ctx
            ple = step_ctx.ple[:, :, self.idx]
        # Keep the result local to this call so checkpoint replay cannot reuse stale rows.
        rows = self.mem.prefetch(step_ctx, x.shape[1]) if self.mem is not None and first_pass else None
        x = self.attn_mix(
            x,
            lambda y: self.attn(
                self.attn_norm(y + self.ple_proj(ple)),
                step_ctx,
                first_pass and self.is_writer,
            ),
        )
        if self.mem is not None and first_pass:
            x = self.mem_mix(x, lambda y: self.mem(self.mem_norm(y), step_ctx, True, prefetched=rows))
        if isinstance(self.ffn, MoE) and run_ffn:
            x = self.ffn_mix(
                x,
                lambda y: self.ffn(self.ffn_norm(y), later=not first_pass, replay=replay, cp_mesh=step_ctx.cp_mesh),
            )
        elif self.ffn is not None and run_ffn:
            x = self.ffn_mix(x, lambda y: self.ffn(self.ffn_norm(y)))
        if replay is not None:
            if not self.is_writer:
                return (x,)
            kv = step_ctx.cache.kv[self.idx]
            return x, kv[keys[0]], kv[keys[1]], step_ctx.cache.dsa_selection.get(self.idx)
        return x


class EncBlock(Module):
    """Pre-norm causal transformer block used by the MTP heads."""

    def __init__(self, cfg, d, heads, ff, causal=False):
        super().__init__()
        self.h, self.causal = heads, causal
        self.n1, self.n2 = RMSNorm(cfg, d), RMSNorm(cfg, d)
        self.qkv, self.o = Linear(d, 3 * d), Linear(d, d)
        self.fc1, self.fc2 = Linear(d, ff), Linear(ff, d)

    def forward(self, x, cp_mesh=None):
        B, T, d = x.shape
        H, hd = self.h, d // self.h
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        if cp_mesh is not None:
            k = _gather_sequence(k, 2, cp_mesh)
            v = _gather_sequence(v, 2, cp_mesh)
            pos = torch.arange(T, device=x.device) + cp_mesh.get_local_rank() * T
            mask = torch.arange(k.size(2), device=x.device)[None, :] <= pos[:, None]
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            o = causal_gqa(q, k, v) if self.causal else F.scaled_dot_product_attention(q, k, v)
        x = x + self.o(o.transpose(1, 2).reshape(B, T, d))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class MTPModule(Module):
    def __init__(self, cfg: TinyGeometry):
        super().__init__()
        d = cfg.d_model
        self.nh, self.ne = RMSNorm(cfg, d), RMSNorm(cfg, d)
        self.proj = Linear(2 * d, d)
        self.block = EncBlock(cfg, d, cfg.n_heads, cfg.dense_ff, causal=True)

    def forward(self, h, e, cp_mesh=None):
        return self.block(self.proj(torch.cat([self.nh(h), self.ne(e)], -1)), cp_mesh=cp_mesh)
