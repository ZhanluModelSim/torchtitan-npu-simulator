# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this repository.

"""A8 simulator-native MXFP8 parameter selection checks."""

import torch

from torchtitan_simulator.mxfp8 import _is_mxfp8_parameter


def test_a8_mxfp8_selects_compute_weights_without_routers_or_tables():
    assert _is_mxfp8_parameter("layers.0.attn.wq.weight", torch.nn.Parameter(torch.empty(2, 2)))
    assert _is_mxfp8_parameter("layers.0.ffn.shared.0.w1.weight", torch.nn.Parameter(torch.empty(2, 2)))
    assert _is_mxfp8_parameter("layers.0.ffn.w_gate", torch.nn.Parameter(torch.empty(2, 2, 2)))
    assert _is_mxfp8_parameter(
        "layers.0.moe.routed_experts.inner_experts.w1_EFD",
        torch.nn.Parameter(torch.empty(2, 2, 2)),
    )
    assert not _is_mxfp8_parameter("layers.0.ffn.router.weight", torch.nn.Parameter(torch.empty(2, 2)))
    assert not _is_mxfp8_parameter("layers.0.block.engram.table.weight", torch.nn.Parameter(torch.empty(2, 2)))
    assert not _is_mxfp8_parameter("layers.0.block.engram.gate", torch.nn.Parameter(torch.empty(2)))
