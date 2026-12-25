# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared model geometry for DeepSeek-V3.2 and GLM-5.2."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Literal

GeometryValue = int | float | bool | tuple[int, ...] | None


def glm_index_share_pattern(n_layers: int) -> tuple[int, ...]:
    return tuple(int(layer < 3 or (layer - 2) % 4 == 0) for layer in range(n_layers))


@dataclass(frozen=True, slots=True, kw_only=True)
class DsaGeometry:
    dim: int
    n_layers: int
    vocab_size: int
    n_heads: int
    n_dense_layers: int
    inter_dim: int
    moe_inter_dim: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    num_experts: int
    num_shared_experts: int
    top_k: int
    route_norm: bool
    route_scale: float
    # GLM marks the layers that produce indices. DeepSeek-V3.2 always produces them.
    index_share_pattern: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        for item in fields(self):
            if item.name in ("route_norm", "route_scale", "index_share_pattern"):
                continue
            minimum = 0 if item.name in ("n_dense_layers", "num_shared_experts") else 1
            value = getattr(self, item.name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{item.name} must be an integer >= {minimum}.")
        if self.n_dense_layers > self.n_layers:
            raise ValueError("n_dense_layers must not exceed n_layers.")
        if self.top_k > self.num_experts:
            raise ValueError("top_k must not exceed num_experts.")
        if self.index_head_dim & (self.index_head_dim - 1):
            raise ValueError("index_head_dim must be a power of two for the indexer's Hadamard rotation.")
        if self.qk_rope_head_dim % 2 or self.qk_rope_head_dim > self.index_head_dim:
            raise ValueError("qk_rope_head_dim must be even and no larger than index_head_dim.")
        if type(self.route_norm) is not bool:
            raise ValueError("route_norm must be a boolean.")
        if type(self.route_scale) not in (float, int) or not math.isfinite(self.route_scale) or self.route_scale <= 0:
            raise ValueError("route_scale must be a finite positive number.")

        pattern = self.index_share_pattern
        if pattern is not None:
            if type(pattern) is not tuple or len(pattern) != self.n_layers:
                raise ValueError("index_share_pattern must contain one entry for each main layer.")
            if any(type(item) is not int or item not in (0, 1) for item in pattern) or pattern[0] != 1:
                raise ValueError("index_share_pattern must begin with Full (1) and contain only 0 or 1.")

    def owns_index(self, layer: int) -> bool:
        """MTP layers always have a separate indexer."""
        return self.index_share_pattern is None or layer >= self.n_layers or self.index_share_pattern[layer] == 1

    def with_overrides(self, **overrides: GeometryValue) -> DsaGeometry:
        unknown = set(overrides) - {item.name for item in fields(self)}
        if unknown:
            raise ValueError(f"Unknown DSA geometry fields: {', '.join(sorted(unknown))}.")
        if self.index_share_pattern is None and overrides.get("index_share_pattern") is not None:
            raise ValueError("index_share_pattern is only available for GLM-5.2.")
        n_layers = overrides.get("n_layers", self.n_layers)
        if type(n_layers) is not int or n_layers < 1:
            raise ValueError("n_layers must be an integer >= 1.")
        if n_layers < self.n_dense_layers and "n_dense_layers" not in overrides:
            overrides["n_dense_layers"] = n_layers
        if self.index_share_pattern is not None and (
            overrides.get("index_share_pattern", self.index_share_pattern) is None
            or (n_layers != self.n_layers and "index_share_pattern" not in overrides)
        ):
            overrides["index_share_pattern"] = glm_index_share_pattern(n_layers)
        return replace(self, **overrides)


@dataclass(frozen=True, slots=True, kw_only=True)
class DsaBuildOptions:
    """Native preset decisions preserved when rebuilding the geometry."""

    moe_comm_backend: str
    non_blocking_capacity_factor: float | None
    router_score_func: Literal["sigmoid", "softmax"] = "sigmoid"
    router_num_expert_groups: int | None = None
    router_num_limited_groups: int | None = None
    mscale: float = 1.0
    rms_norm_eps: float | None = None

    def validate_router(self, geometry: DsaGeometry) -> None:
        groups = self.router_num_expert_groups
        if groups is None:
            return
        experts_per_group, remainder = divmod(geometry.num_experts, groups)
        if remainder or experts_per_group < 2:
            raise ValueError(f"num_experts must be divisible by {groups} router groups with at least 2 experts each.")
        limited_groups = self.router_num_limited_groups
        assert limited_groups is not None
        if geometry.top_k > limited_groups * experts_per_group:
            raise ValueError("top_k exceeds the number of experts available in the selected router groups.")


def dsa_preset(
    name: str, *, moe_comm_backend: str = "standard", non_blocking_capacity_factor: float | None = None
) -> tuple[DsaGeometry, DsaBuildOptions]:
    """Pure preset declarations shared by the native config builders and shape-only tools."""
    if name == "deepseek_v3_2_671b":
        # https://huggingface.co/deepseek-ai/DeepSeek-V3.2/raw/main/config.json
        geometry = DsaGeometry(
            dim=7168,
            n_layers=61,
            vocab_size=129280,
            n_heads=128,
            n_dense_layers=3,
            inter_dim=18432,
            moe_inter_dim=2048,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            index_n_heads=64,
            index_head_dim=128,
            index_topk=2048,
            num_experts=256,
            num_shared_experts=1,
            top_k=8,
            route_norm=True,
            route_scale=2.5,
        )
        return geometry, DsaBuildOptions(
            moe_comm_backend=moe_comm_backend,
            non_blocking_capacity_factor=non_blocking_capacity_factor,
            router_num_expert_groups=8,
            router_num_limited_groups=4,
            rms_norm_eps=1e-6,
        )
    if name == "deepseek_v3_2_smoke":
        geometry = DsaGeometry(
            dim=64,
            n_layers=2,
            vocab_size=2048,
            n_heads=4,
            n_dense_layers=1,
            inter_dim=128,
            moe_inter_dim=32,
            q_lora_rank=32,
            kv_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
            index_n_heads=4,
            index_head_dim=16,
            index_topk=16,
            num_experts=8,
            num_shared_experts=1,
            top_k=2,
            route_norm=True,
            route_scale=2.5,
        )
        return geometry, DsaBuildOptions(
            moe_comm_backend=moe_comm_backend,
            non_blocking_capacity_factor=non_blocking_capacity_factor,
            rms_norm_eps=1e-6,
        )
    if name in ("glm5_2_full", "glm5_2_smoke"):
        # https://huggingface.co/zai-org/GLM-5.2/raw/main/config.json
        full = name == "glm5_2_full"
        n_layers = 78 if full else 7
        geometry = DsaGeometry(
            dim=6144 if full else 64,
            n_layers=n_layers,
            vocab_size=154880 if full else 2048,
            n_heads=64 if full else 4,
            n_dense_layers=3,
            inter_dim=12288 if full else 128,
            moe_inter_dim=2048 if full else 32,
            q_lora_rank=2048 if full else 32,
            kv_lora_rank=512 if full else 16,
            qk_nope_head_dim=192 if full else 16,
            qk_rope_head_dim=64 if full else 8,
            v_head_dim=256 if full else 16,
            index_n_heads=32 if full else 4,
            index_head_dim=128 if full else 16,
            index_topk=2048 if full else 16,
            num_experts=256 if full else 8,
            num_shared_experts=1,
            top_k=8 if full else 2,
            route_norm=True,
            route_scale=2.5,
            index_share_pattern=glm_index_share_pattern(n_layers),
        )
        return geometry, DsaBuildOptions(
            moe_comm_backend=moe_comm_backend,
            non_blocking_capacity_factor=non_blocking_capacity_factor,
            rms_norm_eps=1e-5,
        )
    raise ValueError(f"Unknown DSA preset {name!r}")
