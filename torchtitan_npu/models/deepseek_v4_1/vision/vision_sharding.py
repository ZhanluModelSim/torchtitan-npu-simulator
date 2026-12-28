# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sharding declarations for the DeepSeek-V4.1-Flash vision path."""

import spmd_types as spmd
from spmd_types import SpmdType
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.base.sharding import ShardingConfig

DP = MeshAxisName.DP
CP = MeshAxisName.CP
TP = MeshAxisName.TP


def vision_encoder_sharding_config() -> ShardingConfig:
    """Vision encoder output is DP-local and TP/CP invariant."""
    layout = SpmdType({DP: spmd.V, CP: spmd.I, TP: spmd.I})
    return ShardingConfig(
        out_src_shardings=layout,
        out_dst_shardings=layout,
    )


def vision_aligner_sharding_config() -> ShardingConfig:
    """Aligner output: the CP-invariant vision path's declarative boundary.

    Declaring the output replicate across CP makes the boundary backward
    all-reduce sum the per-rank token gradients, like the other VLMs' encoder
    output.
    """
    layout = SpmdType({DP: spmd.V, CP: spmd.I, TP: spmd.I})
    return ShardingConfig(
        out_src_shardings=layout,
        out_dst_shardings=SpmdType({DP: spmd.V, CP: spmd.R, TP: spmd.I}),
    )


def vision_fused_colwise_sharding_config() -> ShardingConfig:
    """Stacked w13-style linear: [N, F, D] weight sharded on F across TP."""
    input_layout = SpmdType({DP: spmd.V, CP: spmd.I, TP: spmd.I})
    weight_layout = SpmdType({DP: spmd.R, CP: spmd.I, TP: spmd.S(1)})
    output_layout = SpmdType(
        {DP: spmd.V, CP: spmd.I, TP: spmd.V},
        partition_spec=spmd.PartitionSpec(DP, None, TP),
    )
    return ShardingConfig(
        state_shardings={"weight": weight_layout, "bias": weight_layout},
        in_src_shardings={"input": input_layout},
        out_src_shardings=output_layout,
        local_spmd=True,
    )


def vision_attention_positions_sharding_config() -> ShardingConfig:
    """Vision attention boundary: gather ``x`` and the 2D ``positions`` across TP."""
    layout = SpmdType({DP: spmd.V, CP: spmd.I, TP: spmd.I})
    gathered = SpmdType({DP: spmd.V, CP: spmd.I, TP: spmd.R})
    return ShardingConfig(
        in_src_shardings={"x": layout, "positions": layout},
        in_dst_shardings={"x": gathered, "positions": gathered},
    )
