# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Context Parallel (Ulysses head/sequence all-to-all) for BSA + Multi-Head-MoE.

Mirrors ``torchtitan_npu.models.deepseek_v4.context_parallel``: a
``ModelConfigConverter`` wraps each ``BSAAttention`` layer's ``InnerBlockBSA``
when ``parallelism.context_parallel_degree > 1``.

Because BSA is bidirectional (maskless) and spans the full sequence for
mean-pooled block scoring and top-k KV block selection, CP redistributes
``[B, H, T_local, Dh]`` <-> ``[B, H // cp, T_global, Dh]`` across ``cp_mesh``
around ``InnerBlockBSA``. All non-attention layers (QKV/O projections, RMSNorm,
Multi-Head MoE, shared FFN, loss) execute on the sharded ``T_local = T / cp``
sequence without additional CP communication.
"""

from dataclasses import dataclass

import spmd_types as spmd
import torch
from torch.distributed._functional_collectives import all_to_all_single
from torchtitan.config import derive
from torchtitan.distributed.utils import get_spmd_backend
from torchtitan.protocols.model import ModelConfigConverter
from torchtitan.protocols.module import Module

from .model import BSAAttention


def _ulysses_seq_to_head(x_BHTD: torch.Tensor, cp_group) -> torch.Tensor:
    """Redistribute ``[B, H, T_local, Dh]`` -> ``[B, H // cp, T_global, Dh]`` across CP."""
    cp_size = cp_group.size()
    if cp_size <= 1:
        return x_BHTD
    if get_spmd_backend() == "spmd_types":
        return spmd.redistribute(
            x_BHTD,
            cp_group.get_group(),
            src=spmd.S(2),
            dst=spmd.S(1),
            backward_options={"op_dtype": x_BHTD.dtype},
        )
    b, h, t_local, d = x_BHTD.shape
    if h % cp_size != 0:
        raise ValueError(f"BSA context parallel requires n_heads ({h}) divisible by cp_size ({cp_size})")
    h_local = h // cp_size
    send = x_BHTD.reshape(b, cp_size, h_local, t_local, d).permute(1, 0, 2, 3, 4).contiguous()
    recv = all_to_all_single(
        send.reshape(cp_size * b * h_local * t_local, d),
        output_split_sizes=None,
        input_split_sizes=None,
        group=cp_group,
    )
    return recv.reshape(cp_size, b, h_local, t_local, d).permute(1, 2, 0, 3, 4).reshape(b, h_local, cp_size * t_local, d)


def _ulysses_head_to_seq(x_BHTD: torch.Tensor, cp_group) -> torch.Tensor:
    """Redistribute ``[B, H // cp, T_global, Dh]`` -> ``[B, H, T_local, Dh]`` across CP."""
    cp_size = cp_group.size()
    if cp_size <= 1:
        return x_BHTD
    if get_spmd_backend() == "spmd_types":
        return spmd.redistribute(
            x_BHTD,
            cp_group.get_group(),
            src=spmd.S(1),
            dst=spmd.S(2),
            backward_options={"op_dtype": x_BHTD.dtype},
        )
    b, h_local, t_global, d = x_BHTD.shape
    t_local = t_global // cp_size
    send = x_BHTD.reshape(b, h_local, cp_size, t_local, d).permute(2, 0, 1, 3, 4).contiguous()
    recv = all_to_all_single(
        send.reshape(cp_size * b * h_local * t_local, d),
        output_split_sizes=None,
        input_split_sizes=None,
        group=cp_group,
    )
    return recv.reshape(cp_size, b, h_local, t_local, d).permute(1, 0, 2, 3, 4).reshape(b, cp_size * h_local, t_local, d)


class CPInnerBlockBSA(Module):
    """Wraps ``InnerBlockBSA`` with Ulysses sequence<->head all-to-all across CP."""

    def __init__(self, inner: Module):
        super().__init__()
        self.inner = inner
        self.cp_group = None

    def parallelize(self, parallel_dims) -> None:
        self.cp_group = parallel_dims.get_optional_mesh("cp")
        super().parallelize(parallel_dims)

    def forward(
        self,
        q_BHTD: torch.Tensor,
        k_BHTD: torch.Tensor,
        v_BHTD: torch.Tensor,
        *,
        topk_blocks: int,
    ) -> torch.Tensor:
        if self.cp_group is None or self.cp_group.size() <= 1:
            return self.inner(q_BHTD, k_BHTD, v_BHTD, topk_blocks=topk_blocks)
        q_full = _ulysses_seq_to_head(q_BHTD, self.cp_group)
        k_full = _ulysses_seq_to_head(k_BHTD, self.cp_group)
        v_full = _ulysses_seq_to_head(v_BHTD, self.cp_group)
        out_full = self.inner(q_full, k_full, v_full, topk_blocks=topk_blocks)
        return _ulysses_head_to_seq(out_full, self.cp_group)


class ContextParallelBSAAttention(BSAAttention):
    """``BSAAttention`` subclass whose BSA core runs across the CP mesh via Ulysses all-to-all."""

    @dataclass(kw_only=True, slots=True)
    class Config(BSAAttention.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        self.inner = CPInnerBlockBSA(self.inner)

    def forward(
        self,
        x_BSD: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        _, S_local, _ = x_BSD.shape
        q = self.to_q(x_BSD).unflatten(2, (self.n_heads, self.head_dim))
        k = self.to_k(x_BSD).unflatten(2, (self.n_heads, self.head_dim))
        v = self.to_v(x_BSD).unflatten(2, (self.n_heads, self.head_dim))

        q = BSAAttention._apply_qk_rope(self, q, rotary_emb, is_q=True)
        k = BSAAttention._apply_qk_rope(self, k, rotary_emb, is_q=False)

        q_BHTD = q.transpose(1, 2)
        k_BHTD = k.transpose(1, 2)
        v_BHTD = v.transpose(1, 2)

        cp_size = self.inner.cp_group.size() if getattr(self.inner, "cp_group", None) is not None else 1
        out_BHTD = self.inner(q_BHTD, k_BHTD, v_BHTD, topk_blocks=self._get_topk_blocks(S_local * cp_size))
        return self.to_out(out_BHTD.transpose(1, 2).flatten(2, 3).type_as(x_BSD))


class ContextParallelConverter(ModelConfigConverter):
    """Swap ``BSAAttention.Config`` -> ``ContextParallelBSAAttention.Config`` when CP > 1."""

    @dataclass(kw_only=True, slots=True)
    class Config(ModelConfigConverter.Config):
        pass

    def __init__(self, config: Config):
        del config

    def convert(self, model_config) -> None:
        for layer in model_config.layers:
            if type(layer.attention) is BSAAttention.Config:
                layer.attention = derive(layer.attention, ContextParallelBSAAttention.Config)


__all__ = [
    "CPInnerBlockBSA",
    "ContextParallelBSAAttention",
    "ContextParallelConverter",
]
