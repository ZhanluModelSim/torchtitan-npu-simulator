# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A8 20T text backbone with shared Flash KV slots and Think-only recursion."""

import math
from dataclasses import dataclass, replace

import torch
from torchtitan.config import derive
from torchtitan.models.common.linear import Linear
from torchtitan.protocols.module import Module, ModuleList

from torchtitan_npu.models.omni100t.layers import Linear as OmniLinear
from torchtitan_npu.models.system3.config_registry import (
    _PREVIEW40T_GEOMETRY,
    _attention_config,
    _engram_config,
    _Geometry,
    _mhc_config,
    _norm,
)
from torchtitan_npu.models.system3.model import AlternatingAttention, EngramModule, MultiHeadHashTable

from .attention_etd_parallel import ETDGdn2, ETDIsa, gather_tokens, token_start
from .attention_etd_parallel import configure_attention as configure_attention
from .common import lookup_table, make_table
from .moe import A8MoE

# The A8 preset changes the preview's indexer, GDN2 and router dimensions.
# Physical layer count and KV groups are unchanged. Only Think repeats.
_ETD_FLASH = replace(
    _PREVIEW40T_GEOMETRY,
    num_recursion=1,
    indexer_heads=48,
    indexer_topk=1024,
    gdn2_heads=24,
    topk=29,
)


@dataclass(frozen=True, slots=True)
class ETDGeometry:
    flash: _Geometry = _ETD_FLASH
    encoder_layers: int = 28
    think_layers: int = 40
    decoder_layers: int = 32
    think_loops: int = 2
    mod_capacity: float = 0.5
    host_engram: bool = True

    def __post_init__(self) -> None:
        stages = (self.encoder_layers, self.think_layers, self.decoder_layers)
        if sum(stages) != self.n_layers or any(n <= 0 or n % self.flash.unit_size for n in stages):
            raise ValueError("ETD stages must span the physical stack in complete ISA/GDN2 units")
        if self.think_loops < 1 or not 0 < self.mod_capacity <= 1:
            raise ValueError("ETD requires positive Think loops and MoD capacity in (0, 1]")

    @classmethod
    def tiny(cls) -> "ETDGeometry":
        # Reference smoke geometry: one ISA writer, a Think reader and a Decoder reindexer.
        return cls(flash=_Geometry(num_recursion=1), encoder_layers=4, think_layers=4, decoder_layers=4)

    @property
    def dim(self) -> int:
        return self.flash.hidden_size

    @property
    def vocab_size(self) -> int:
        return self.flash.vocab_size

    @property
    def n_layers(self) -> int:
        return self.flash.base_depth

    @property
    def max_seq_len(self) -> int:
        return self.flash.max_seq_len

    @property
    def num_experts(self) -> int:
        return self.flash.num_experts

    @property
    def top_k(self) -> int:
        return self.flash.topk


class _OrderLookup(Module):
    """One table per n-gram order, using the same sparse row routing as Omni."""

    head_offsets: torch.Tensor

    @dataclass(kw_only=True, slots=True)
    class Config(MultiHeadHashTable.Config):
        host_engram: bool

        def __post_init__(self) -> None:
            # The child table owns row sharding. No local weight on this wrapper.
            if min(self.capacity, self.num_heads, self.head_dim) < 1:
                raise ValueError("Engram table dimensions must be positive")

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.table = make_table(config.num_heads * config.capacity, config.head_dim, config.host_engram, std=1.0)
        self.register_buffer("head_offsets", torch.arange(config.num_heads) * config.capacity)

    def forward(self, hash_indices: torch.Tensor) -> torch.Tensor:
        return lookup_table(self.table, hash_indices + self.head_offsets).flatten(2)


class _ETDEngram(EngramModule):
    @dataclass(kw_only=True, slots=True)
    class Config(EngramModule.Config):
        pass

    def forward(self, hidden_states, input_ids):
        length = hidden_states.size(1)
        if input_ids.size(1) == length:
            return super().forward(hidden_states, input_ids)
        # Include preceding tokens when hashing across shard boundaries.
        # Only owned tokens participate in table traffic and in the gate.
        parts = [
            table(hash_fn(input_ids)[:, -length:])
            for hash_fn, table in zip(self.hash_fns, self.hash_tables, strict=True)
        ]
        mem = torch.cat(parts, dim=-1)
        query = self.query_proj(self.input_norm(hidden_states))
        output = self._gate(query, self.key_proj(mem), self.value_proj(mem), input_ids[:, -length:])
        return output.to(hidden_states.dtype)


@dataclass(kw_only=True, slots=True)
class _Projection(Linear.Config):
    def build(self, **kwargs) -> OmniLinear:
        if self.bias:
            raise ValueError("A8 ETD only uses bias-free projections")
        return OmniLinear(self.in_features, self.out_features)


def _build_component(config: Module.Config) -> Module:
    # Retain System3's component math and fusion seams, with Omni's packed
    # FSDP weights and explicit matrix precision on every projection.
    for _, projection, parent, field in config.traverse(Linear.Config):
        assert isinstance(projection, Linear.Config) and isinstance(field, str)
        setattr(
            parent,
            field,
            _Projection(in_features=projection.in_features, out_features=projection.out_features, bias=projection.bias),
        )
    return config.build()


_SLOT_FIELDS = ("k_comp", "v_comp", "topk_indices", "topk_scores")


class ETDLayer(Module):
    def __init__(self, cfg: ETDGeometry, index: int) -> None:
        super().__init__()
        g = cfg.flash
        _, attention = _attention_config(layer_idx=index, g=g)
        self.kv_group = attention.kv_group if isinstance(attention, AlternatingAttention.Config) else None
        self.kv_role = attention.role if isinstance(attention, AlternatingAttention.Config) else None
        self.hc_pre_attn = _build_component(_mhc_config(g=g))
        self.hc_pre_ffn = _build_component(_mhc_config(g=g))
        config_type = ETDIsa.Config if isinstance(attention, AlternatingAttention.Config) else ETDGdn2.Config
        self.attention = _build_component(derive(attention, config_type))
        self.attn_pre_norm = _norm(cfg.dim, g).build()
        self.attn_post_norm = _norm(cfg.dim, g).build()
        self.moe_pre_norm = _norm(cfg.dim, g).build()
        self.moe_post_norm = _norm(cfg.dim, g).build()
        if index in g.engram_layers:
            engram = _engram_config(layer_idx=index, g=g)
            engram.hash_tables = [
                _OrderLookup.Config(
                    capacity=table.capacity,
                    num_heads=table.num_heads,
                    head_dim=table.head_dim,
                    host_engram=cfg.host_engram,
                )
                for table in engram.hash_tables
            ]
            self.engram = _build_component(derive(engram, _ETDEngram.Config))
            self.ffn = None
        else:
            self.ffn = A8MoE(
                dim=cfg.dim,
                num_experts=g.num_experts,
                top_k=g.topk,
                intermediate=g.moe_inter,
                shared=1,
                latent=g.moe_latent,
                clamp=g.swiglu_clamp,
                route_scale=g.route_scale,
            )

    def forward(self, x: torch.Tensor, tokens: torch.Tensor | None, *shared: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Local scratch only. AC receives every tensor it reads as an explicit
        # input, so replay cannot see a KV slot overwritten by a later pass.
        slot = dict(zip(_SLOT_FIELDS[: len(shared)], shared, strict=True))
        buffers = {self.kv_group: slot} if self.kv_group is not None else None
        x = self.hc_pre_attn(x)
        x = self.attn_post_norm(x + self.attention(self.attn_pre_norm(x), buffers))
        x = self.hc_pre_ffn(x)
        hidden = self.moe_pre_norm(x)
        if self.ffn is None:
            output = self.engram(hidden, tokens)
            aux = x.new_zeros((), dtype=torch.float32)
        else:
            output, aux = self.ffn(hidden)
        x = self.moe_post_norm(x + output)
        if self.kv_role == "kv":
            return x, aux, *(slot[name] for name in _SLOT_FIELDS)
        return x, aux


def build_layers(cfg: ETDGeometry) -> ModuleList:
    return ModuleList(ETDLayer(cfg, index) for index in range(cfg.n_layers))


def register_modules(model: Module, cfg: ETDGeometry) -> None:
    model.final_norm = _norm(cfg.dim, cfg.flash).build()
    # Only discrete top-k indices reach the reference's hard mask. Neither
    # the scorer nor its norm has a differentiable path to the loss.
    model.mod_norm = _norm(cfg.dim, cfg.flash).build().requires_grad_(False)
    model.mod_scorer = OmniLinear(cfg.dim, 1).requires_grad_(False)


def forward_layers(model, tokens: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cfg: ETDGeometry = model.config.geometry
    tp, cp = getattr(model, "tp_mesh", None), getattr(model, "cp_mesh", None)
    enc = cfg.encoder_layers
    dec = enc + cfg.think_layers
    spans = [(0, enc)] + [(enc, dec)] * cfg.think_loops + [(dec, cfg.n_layers)]
    slots: dict[int, tuple[torch.Tensor, ...]] = {}
    aux_sum = x.new_zeros((), dtype=torch.float32)
    for start, stop in spans:
        keep = None
        if start == enc:
            # Full-sequence reference execution preserves the common KV grid.
            # Unselected tokens bypass each Think layer, including its norms.
            scores = model.mod_scorer(model.mod_norm(x)).squeeze(-1)
            scores = gather_tokens(scores, tp, cp)
            count = max(1, math.ceil(cfg.mod_capacity * scores.size(1)))
            selected = scores.topk(count, dim=-1).indices
            keep = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, selected, True).unsqueeze(-1)
            if tp is not None or cp is not None:
                keep = keep.narrow(1, token_start(x.size(1), tp, cp), x.size(1))
        for index in range(start, stop):
            layer = model.layers[index]
            shared = ()
            if layer.kv_role == "reuse":
                shared = slots[layer.kv_group]
            elif layer.kv_role == "reindex":
                shared = slots[layer.kv_group][:2]
            output, aux, *written = layer(x, tokens if layer.ffn is None else None, *shared)
            if written:
                slots[layer.kv_group] = tuple(written)
            x = output if keep is None else torch.where(keep, output, x)
            aux_sum = aux_sum + aux
    return model.final_norm(x), cfg.flash.z_loss_alpha * aux_sum
