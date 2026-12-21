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
