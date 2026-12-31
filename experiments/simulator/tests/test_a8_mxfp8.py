# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this repository.

"""A8 simulator-native MXFP8 parameter selection checks."""

import torch

from torchtitan_simulator.mxfp8 import _is_mxfp8_parameter
from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.runner import simulate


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


def test_omni_mxfp8_tiny_capture_registers_wrapper_parameters():
    """Exercise the hand-built Omni path, including Meta parameter replacement."""
    workload = simulate(
        SimulationConfig(
            config="omni100t_dsa_tiny_host",
            seq_len=8,
            enable_quantized_training=True,
        )
    )
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["quantization_configuration"]["recipe"] == "all_mxfp8"
    assert len(annotations["quantization_configuration"]["quantized_parameters"]) > 0


def test_etd_mxfp8_debug_capture_registers_wrapper_parameters():
    workload = simulate(
        SimulationConfig(
            config="etd100t_debugmodel",
            seq_len=8,
            enable_quantized_training=True,
        )
    )
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["static_features_check"]["status"] == "pass"
    assert len(annotations["quantization_configuration"]["quantized_parameters"]) > 0
