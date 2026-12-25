# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Head-parallel ETD attention with contiguous CP and TP token ownership."""

import math
from dataclasses import dataclass

import torch
from torch.distributed import DeviceMesh

from torchtitan_npu.models.system3 import model as system3

from .parallel import gather, mark_sharded, reduce_scatter, shard_linear
from .ulysses import heads_to_sequence, sequence_to_heads


def gather_tokens(value: torch.Tensor, tp: DeviceMesh | None, cp: DeviceMesh | None) -> torch.Tensor:
    return gather(gather(value, tp), cp)


def token_start(length: int, tp: DeviceMesh | None, cp: DeviceMesh | None) -> int:
    rank = cp.get_local_rank() if cp is not None else 0
    if tp is not None:
        rank = rank * tp.size() + tp.get_local_rank()
    return rank * length


class ETDIsa(system3.AlternatingAttention):
    """Use System3's full-sequence ISA kernel with CP-local heads and shared KV slots."""

    @dataclass(kw_only=True, slots=True)
    class Config(system3.AlternatingAttention.Config):
        pass

    tp_mesh: DeviceMesh | None = None
    cp_mesh: DeviceMesh | None = None

    def _global_selection(self, local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The fused indexer expects Q and the compressed keys to span the same
        # document. Score just the owned queries instead, using global key positions.
        tp, cp = self.tp_mesh, self.cp_mesh
        indexer = self.indexer
        q = indexer.q_norm(indexer.q_proj(local))
        k = indexer.k_norm(indexer.k_proj(local))
        stride = self.compress_ratio
        if k.size(1) % stride == 0:
            keys = gather_tokens(k[:, ::stride], tp, cp)
        else:
            # The first compressed token of a shard can depend on the shard offset.
            keys = gather_tokens(k, tp, cp)[:, ::stride]
        scores = torch.bmm(q, keys.transpose(1, 2)) / math.sqrt(q.size(-1))
        q_pos = torch.arange(q.size(1), device=q.device) + token_start(q.size(1), tp, cp)
        k_pos = torch.arange(keys.size(1), device=q.device) * stride
        scores = scores.masked_fill(k_pos[None, :] > q_pos[:, None], torch.finfo(scores.dtype).min)
        bias, indices = scores.topk(min(indexer.topk, keys.size(1)), dim=-1)
        # The same bias serves every attention head. The two all-gather adjoints
        # sum the contributions from those heads into the query owner's gradient.
        return gather_tokens(indices, tp, cp), gather_tokens(bias, tp, cp)

    def forward(self, hidden_states, kv_bufs=None, attention_mask=None):
        tp, cp = self.tp_mesh, self.cp_mesh
        if tp is None and cp is None:
            return super().forward(hidden_states, kv_bufs, attention_mask)
        if attention_mask is not None:
            raise ValueError("Parallel ETD ISA expects an unpadded document")
        x = gather(hidden_states, tp)
        shape = (self.num_heads, self.head_dim)
        q = sequence_to_heads(self.q_proj(x).unflatten(-1, shape), cp)
        cos, sin = self.rotary_emb(q.size(1), q.device)

        def rotate(tensor):
            rotary = system3.apply_rotary_to_q(tensor[..., self.nope_dim :], cos, sin)
            return torch.cat((tensor[..., : self.nope_dim], rotary), dim=-1)

        q = rotate(q)
        if kv_bufs is None:
            raise ValueError("ETD ISA requires a shared KV slot")
        slot = kv_bufs[self.kv_group]
        if self.role == "kv":
            k = sequence_to_heads(self.k_proj(x).unflatten(-1, shape), cp)
            v = sequence_to_heads(self.v_proj(x).unflatten(-1, shape), cp)
            slot["k_comp"] = rotate(k)[:, :: self.compress_ratio]
            slot["v_comp"] = v[:, :: self.compress_ratio]
            slot["topk_indices"], slot["topk_scores"] = self._global_selection(hidden_states)
        if self.role == "reindex":
            indices, scores = self._global_selection(hidden_states)
        else:
            indices, scores = slot["topk_indices"], slot["topk_scores"]
        out = self.isa(q, slot["k_comp"], slot["v_comp"], indices, scores)
        local = heads_to_sequence(out, cp, self.num_heads)
        return reduce_scatter(self.o_proj(local.flatten(2)), tp)


class ETDGdn2(system3.GDN2Attention):
    """Redistribute all scan operands together so no recurrence restarts at a CP boundary."""

    @dataclass(kw_only=True, slots=True)
    class Config(system3.GDN2Attention.Config):
        pass

    tp_mesh: DeviceMesh | None = None
    cp_mesh: DeviceMesh | None = None

    def forward(self, hidden_states, kv_bufs=None, attention_mask=None):
        tp, cp = self.tp_mesh, self.cp_mesh
        if tp is None and cp is None:
            return super().forward(hidden_states, kv_bufs, attention_mask)
        if attention_mask is not None:
            raise ValueError("Parallel ETD GDN2 expects an unpadded document")
        x = gather(hidden_states, tp)
        q = self.q_proj(x).unflatten(-1, (self.H, self.d_k))
        k = self.k_proj(x).unflatten(-1, (self.H, self.d_k))
        v = self.v_proj(x).unflatten(-1, (self.H, self.d_v))
        alpha = self.alpha_gate(x).unflatten(-1, (self.H, self.d_k)).sigmoid()
        beta = self.beta_gate(x).unflatten(-1, (2, self.H, self.d_state))
        erase, write = beta.sigmoid().unbind(2)
        # RMSNorm spans *all* read-gain channels. Keep that small projection
        # replicated, evaluate it on the local tokens and exchange just the gains.
        da = self.da_norm(self.da_proj(hidden_states)).unflatten(-1, (-1, self.d_a))
        gain = da.mean(dim=-1, keepdim=True).sigmoid()
        if tp is not None:
            gain = gather(gain, tp).narrow(2, tp.get_local_rank() * self.H, self.H)
        if cp is not None:
            parts = (q, k, v, alpha, erase, write, gain)
            combined = sequence_to_heads(torch.cat(parts, dim=-1), cp)
            q, k, v, alpha, erase, write, gain = combined.split([t.size(-1) for t in parts], dim=-1)
        out = self._delta_rule_scan(q, k, v, alpha, erase, write, gain.squeeze(-1), None)
        local = heads_to_sequence(out, cp, self.H)
        return reduce_scatter(self.o_proj(local.flatten(2)), tp)


def configure_attention(attn: ETDIsa | ETDGdn2, dims) -> None:
    """Shard projections before FSDP packs uneven matrices and installs its hooks."""
    tp = dims.get_optional_mesh("tp")
    attn.tp_mesh = tp
    attn.cp_mesh = dims.get_optional_mesh("cp")
    if tp is None:
        return
    heads = attn.H if isinstance(attn, ETDGdn2) else attn.num_heads
    if heads % tp.size():
        raise ValueError("ETD TP degree must divide both ISA and GDN2 head counts")
    shard_linear(attn.q_proj, tp)
    shard_linear(attn.o_proj, tp, dim=1)
    if isinstance(attn, ETDGdn2) or attn.role == "kv":
        shard_linear(attn.k_proj, tp)
        shard_linear(attn.v_proj, tp)
    if isinstance(attn, ETDGdn2):
        shard_linear(attn.alpha_gate, tp)
        # The reference stores all erase heads before all write heads.
        gate = attn.beta_gate
        weight = gate.weight.detach().view(2, heads, attn.d_state, gate.in_features)
        owned = weight.chunk(tp.size(), dim=1)[tp.get_local_rank()].reshape(-1, gate.in_features)
        gate.weight = mark_sharded(torch.nn.Parameter(owned.contiguous(), requires_grad=gate.weight.requires_grad))
        gate.out_features = owned.size(0)
        attn.H //= tp.size()
    else:
        attn.num_heads //= tp.size()
