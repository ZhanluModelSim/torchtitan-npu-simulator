# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pylint: disable=huawei-invalid-name

from collections.abc import Callable
from dataclasses import dataclass
from math import lcm

import spmd_types as spmd
import torch
from torchtitan.config import derive, override
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.attention.attention import VarlenAttentionMetadata
from torchtitan.models.common.attention.cp_attention import CPInnerAttention, UlyssesVarlenInnerAttention

from .parallelize import packed_attention_qkv_exchange


@dataclass(frozen=True, slots=True)
class _CANNSequenceLengths:
    query: tuple[int, ...]
    key_value: tuple[int, ...]

    @staticmethod
    def _nonempty_ends(offsets: torch.Tensor) -> tuple[int, ...]:
        cpu = offsets.to(device="cpu", dtype=torch.int64)
        return tuple(cpu[1:][cpu[1:] > cpu[:-1]].tolist())

    @classmethod
    def from_varlen(cls, metadata: VarlenAttentionMetadata) -> "_CANNSequenceLengths":
        query = cls._nonempty_ends(metadata.cu_seq_q)
        key_value = query if metadata.cu_seq_k is metadata.cu_seq_q else cls._nonempty_ends(metadata.cu_seq_k)
        return cls(query, key_value)


class AscVarlenInnerAttention(VarlenInnerAttention):
    """Use the CANN TND operator at the native varlen attention boundary."""

    @dataclass(kw_only=True, slots=True)
    class Config(VarlenInnerAttention.Config):
        native_gqa: bool = False

    def __init__(self, config: Config):
        Module.__init__(self)
        if config.window_size != (-1, 0):
            raise ValueError("The Qwen CANN adapter requires full causal attention.")
        self.native_gqa = config.native_gqa
        self._causal_mask = None

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata,
        scale: float | None = None,
        out_transform: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        enable_gqa: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        if kwargs:
            raise NotImplementedError(f"Unsupported Qwen CANN attention options: {sorted(kwargs)}")
        if out_transform is not None:
            raise NotImplementedError("NPU CP attention does not provide the LSE required by out_transform.")
        if enable_gqa and q_THK.shape[1] != k_THK.shape[1]:
            if q_THK.shape[1] % k_THK.shape[1] or v_THV.shape[1] != k_THK.shape[1]:
                raise ValueError("Grouped query attention requires compatible query and KV head counts.")
            if not self.native_gqa:
                repeats = q_THK.shape[1] // k_THK.shape[1]
                k_THK = k_THK.repeat_interleave(repeats, 1)
                v_THV = v_THV.repeat_interleave(repeats, 1)
        if not isinstance(attention_metadata, _CANNSequenceLengths):
            attention_metadata = _CANNSequenceLengths.from_varlen(attention_metadata)
        if self._causal_mask is None or self._causal_mask.device != q_THK.device:
            self._causal_mask = torch.triu(torch.ones(2048, 2048, dtype=torch.bool, device=q_THK.device), diagonal=1)
        output_THV = torch.ops.npu.npu_fusion_attention(
            query=q_THK,
            key=k_THK,
            value=v_THV,
            head_num=q_THK.shape[1],
            input_layout="TND",
            atten_mask=self._causal_mask,
            scale=q_THK.shape[-1] ** -0.5 if scale is None else scale,
            keep_prob=1.0,
            pre_tockens=q_THK.shape[0],
            next_tockens=0,
            actual_seq_qlen=attention_metadata.query,
            actual_seq_kvlen=attention_metadata.key_value,
            sparse_mode=7,
        )[0]
        return output_THV


class AscCPVarlenInnerAttention(
    CPInnerAttention[VarlenAttentionMetadata, _CANNSequenceLengths], AscVarlenInnerAttention
):
    """Replicate Qwen's four KV heads before Ulysses sharding across eight CP ranks."""

    @dataclass(kw_only=True, slots=True)
    class Config(CPInnerAttention.Config, AscVarlenInnerAttention.Config):
        packed_qkv_exchange: bool = False

    def __init__(self, config: Config):
        super().__init__(config)
        self.packed_qkv_exchange = config.packed_qkv_exchange

    @staticmethod
    def prepare_cp_metadata(attention_metadata, *, permutation):
        if permutation is not None:
            raise ValueError("NPU head exchange requires contiguous CP sharding without a load balancer.")
        # This metadata is shared by every full-attention layer in the microbatch.
        # Convert before model execution to avoid synchronizing the NPU in each layer.
        return _CANNSequenceLengths.from_varlen(attention_metadata)

    def forward(self, q_THK, k_THK, v_THV, *, out_transform=None, enable_gqa=False, **kwargs):
        if out_transform is not None:
            raise NotImplementedError("NPU CP attention does not provide the LSE required by out_transform.")
        group = spmd_mesh_group(MeshAxisName.CP)
        if group is None:
            raise RuntimeError("NPU context-parallel attention requires an active CP group.")
        if q_THK.shape[1] % group.size():
            raise ValueError("Qwen query heads must be divisible by CP.")
        if enable_gqa and k_THK.shape[1] % group.size():
            query_heads, kv_heads = q_THK.shape[1], k_THK.shape[1]
            if query_heads % kv_heads or v_THV.shape[1] != kv_heads:
                raise ValueError("Grouped query attention requires compatible query and KV head counts.")
            # Native GQA only needs the minimum head replication that fits CP.
            # For Qwen 24Q/4KV on CP8, this moves 8 rather than 24 KV heads.
            exchanged_heads = lcm(kv_heads, group.size()) if self.native_gqa else query_heads
            repeats = exchanged_heads // kv_heads
            k_THK = k_THK.repeat_interleave(repeats, 1)
            v_THV = v_THV.repeat_interleave(repeats, 1)
        if k_THK.shape[1] % group.size() or v_THV.shape[1] % group.size():
            raise ValueError("Qwen K/V heads must divide CP, or enable_gqa must allow head replication.")
        seq, heads = spmd.S(0), spmd.S(1)
        if self.packed_qkv_exchange:
            q_THK, k_THK, v_THV = packed_attention_qkv_exchange((q_THK, k_THK, v_THV), group)
        else:
            q_THK, k_THK, v_THV = (spmd.redistribute(x, group, src=seq, dst=heads) for x in (q_THK, k_THK, v_THV))
        output = super().forward(q_THK, k_THK, v_THV, enable_gqa=enable_gqa, **kwargs)
        return spmd.redistribute(output, group, src=heads, dst=seq)


@override(
    target=UlyssesVarlenInnerAttention.Config,
    fqns=["model.layers.*.attention.inner_attention"],
    exact=True,
    description="Use CANN TND attention with Qwen CP head exchange",
)
def asc_cp(cfg: UlyssesVarlenInnerAttention.Config) -> AscCPVarlenInnerAttention.Config:
    return derive(cfg, AscCPVarlenInnerAttention.Config)


@override(
    target=VarlenInnerAttention.Config,
    fqns=["model.layers.*.attention.inner_attention"],
    exact=True,
    description="Use CANN TND attention for Qwen",
)
def asc(cfg: VarlenInnerAttention.Config) -> AscVarlenInnerAttention.Config:
    return derive(cfg, AscVarlenInnerAttention.Config)
