# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Capture MotVLA's full-patch prefix, paired action stream, and AdamW step."""

from collections import Counter
from typing import Any

import pytest
from torchtitan_simulator.config import SimulationConfig, prepare_config
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.validation import validate_workload


@pytest.mark.parametrize(("world", "rank"), [(1, 0), (2, 0), (2, 1)])
def test_motvla_captures_reference_objective_and_gradients(world, rank):
    workload = simulate(
        SimulationConfig(
            config="motvla_tiny",
            seq_len=100,
            local_batch_size=1,
            world_size=world,
            data_parallel_shard_degree=world,
            logical_rank=rank,
        )
    )
    validation = validate_workload(workload)
    assert validation["graph_acyclic"] and validation["peak_storage_unique"]
    annotations = workload.iteration.schedule.annotations
    manifest = annotations["gradient_validation"]
    assert len(manifest) == 404
    assert not any(name.startswith("teacher.") for name in manifest)
    assert {
        "student.backbone.vision.patch.weight",
        "student.backbone.layers.0.attention.k.weight",
        "student.backbone.layers.7.attention.v.weight",
        "student.backbone.lm_head.weight",
        "student.action.out.weight",
        "distiller.project.weight",
    } <= manifest.keys()
    layouts = annotations["parameter_layouts"]
    assert layouts["student.backbone.vision.patch.weight"]["original_shape"] == (32, 3, 14, 14)
    assert layouts["student.backbone.vision.patch.weight"]["local_shape"] == (32 // world, 3, 14, 14)
    memory = annotations["memory_plan"]
    param_bytes = sum(layout["storage_bytes"] for layout in layouts.values())
    trainable_bytes = sum(layouts[name]["storage_bytes"] for name in manifest)
    assert memory.persistent_param_bytes == param_bytes
    assert memory.optimizer_state_bytes == 2 * trainable_bytes + 4 * len(manifest)

    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    counts = Counter(node.annotations["raw_op_type"] for node in nodes)
    assert counts["aten.nonzero_static.default"] == 8 * (4 + 2)
    assert counts["routing.bincount_with_size.default"] == 8 * 2
    assert counts["aten.mse_loss.default"] == counts["aten.mse_loss_backward.default"] == 1
    assert counts["aten.convolution.default"] == 1
    assert bool(counts["c10d._reduce_scatter_base_.default"]) == (world > 1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"seq_len": 99}, "text length"),
        ({"activation_checkpoint_mode": "full"}, "activation checkpointing"),
        ({"world_size": 2, "expert_parallel_degree": 2}, "data parallelism only"),
        ({"enable_quantized_training": True}, "quantization"),
        ({"num_mtp_modules": 1}, "no MTP"),
    ],
)
def test_unsupported_motvla_config_is_rejected(kwargs: dict[str, Any], message: str):
    options: dict[str, Any] = {"config": "motvla_tiny", "seq_len": 100, **kwargs}
    with pytest.raises(ValueError, match=message):
        prepare_config(SimulationConfig(**options))
