# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native GLM-5.2 index sharing, gradient ownership and static budget."""

import os
from collections import Counter
from math import prod

import pytest
from torchtitan_simulator.config import SimulationConfig, build_meta_model, prepare_capture_config
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.runtime import meta_runtime

_INDEXER = "npu.npu_lightning_indexer.default"
_SFA = "npu.npu_sparse_flash_attention.default"
_SFA_GRAD = "npu.npu_sparse_flash_attention_grad.default"
_INDEXER_GRAD = "npu.npu_sparse_lightning_indexer_grad_kl_loss.default"
_TRUNK_INDEXERS = frozenset((0, 1, 2, *range(6, 75, 4)))
_SMOKE_INDEXERS = frozenset((0, 1, 2, 6))
# Official main trunk: 8 attention and 2 norm tensors per layer, 3 dense
# FFN or 7 MoE tensors per layer, 5 tensors per full indexer and 3 root tensors.
_TRUNK_PARAMETERS = 743_377_000_704
_TRUNK_PARAMETER_TENSORS = 3 * 13 + 75 * 17 + 21 * 5 + 3
_SMOKE_PARAMETERS = 663_440
_SMOKE_PARAMETER_TENSORS = 3 * 13 + 4 * 17 + 4 * 5 + 3


def _layer_index(module_path):
    return int(module_path.split(".")[1])


def _assert_index_storage(workload, num_layers, index_layers):
    annotations = workload.iteration.schedule.annotations
    events = annotations["memory_plan"].raw_events
    selection = {_layer_index(event.module_path): event for event in events if event.raw_op_type == _INDEXER}
    forward = {_layer_index(event.module_path): event for event in events if event.raw_op_type == _SFA}
    backward = {_layer_index(event.module_path): event for event in events if event.raw_op_type == _SFA_GRAD}
    index_grad = {_layer_index(event.module_path): event for event in events if event.raw_op_type == _INDEXER_GRAD}
    assert set(selection) == set(index_grad) == index_layers
    assert set(forward) == set(backward) == set(range(num_layers))
    assert Counter(
        event.raw_op_type for event in events if event.raw_op_type in (_INDEXER, _SFA, _SFA_GRAD, _INDEXER_GRAD)
    ) == {
        _INDEXER: len(index_layers),
        _SFA: num_layers,
        _SFA_GRAD: num_layers,
        _INDEXER_GRAD: len(index_layers),
    }
    assert len({event.outputs[0].storage_key for event in selection.values()}) == len(index_layers)
    for layer in range(num_layers):
        producer = selection[max(index for index in index_layers if index <= layer)]
        storage = producer.outputs[0].storage_key
        assert forward[layer].inputs[3].storage_key == backward[layer].inputs[3].storage_key == storage
        if layer in index_layers:
            assert index_grad[layer].inputs[5].storage_key == storage
            assert producer.inputs[2].dtype == index_grad[layer].inputs[4].dtype == "bfloat16"
            assert producer.inputs[2].storage_key == index_grad[layer].inputs[4].storage_key
            assert [tensor.storage_key for tensor in forward[layer].outputs[1:]] == [
                tensor.storage_key for tensor in index_grad[layer].inputs[6:8]
            ]


def _assert_gradients_and_optimizer(workload, index_layers):
    annotations = workload.iteration.schedule.annotations
    layouts = annotations["parameter_layouts"]
    gradients = annotations["gradient_validation"]
    updated = Counter(
        name
        for template in workload.step_templates.values()
        for node in template.nodes.values()
        for name in node.annotations.get("optimizer_updated_parameter_names", ())
    )
    assert set(gradients) == set(layouts)
    assert not annotations["dense_gradient_exemptions"]
    assert updated == Counter(layouts.keys())
    for name, layout in layouts.items():
        gradient = gradients[name]
        assert gradient["shape"] == layout["original_shape"], name
        assert gradient["local_shape"] == layout["local_shape"], name
        assert gradient["dtype"] == layout["dtype"] == "torch.float32", name
    for suffix in ("wq_b.weight", "wk.weight", "weights_proj.weight", "k_norm.weight", "k_norm.bias"):
        assert {name for name in gradients if name.endswith(f".indexer.{suffix}")} == {
            f"layers.{layer}.attention.indexer.{suffix}" for layer in index_layers
        }
    return layouts


@pytest.mark.parametrize("rank", [0, 1])
def test_glm5_2_smoke_shares_selected_storage_and_captures_independent_gradients(rank):
    workload = simulate(
        SimulationConfig(
            config="glm5_2_smoke",
            seq_len=64,
            world_size=2,
            logical_rank=rank,
            data_parallel_shard_degree=2,
            expert_parallel_degree=2,
        )
    )

    _assert_index_storage(workload, 7, _SMOKE_INDEXERS)
    _assert_gradients_and_optimizer(workload, _SMOKE_INDEXERS)
    annotations = workload.iteration.schedule.annotations
    assert any("indexer auxiliary loss per full layer" in note for note in annotations["simulation_assumptions"])
    communication = annotations["communication_events"]
    assert any(event["comm_primitive"] == "all_to_all" and event["comm_ranks"] == [[0, 1]] for event in communication)
    assert any(event["comm_primitive"] == "allgather" and event["comm_dim"] == "fsdp" for event in communication)
    memory = annotations["memory_plan"]
    assert memory.persistent_param_bytes == _SMOKE_PARAMETERS * 4 // 2
    assert memory.optimizer_state_bytes == _SMOKE_PARAMETERS * 4 + _SMOKE_PARAMETER_TENSORS * 4
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["capture_validation"]["peak_storage_unique"]


@pytest.mark.parametrize("mode", ["full", "selective"])
def test_glm5_2_checkpoint_replay_preserves_shared_index_inputs(mode):
    workload = simulate(
        SimulationConfig(
            config="glm5_2_smoke",
            seq_len=64,
            activation_checkpoint_mode=mode,
            selective_ac_save_ops=["attention"] if mode == "selective" else None,
        )
    )

    events = workload.iteration.schedule.annotations["memory_plan"].raw_events
    original_selection = {
        _layer_index(event.module_path): event.outputs[0].storage_key
        for event in events
        if event.raw_op_type == _INDEXER and event.execution_kind == "original_forward"
    }
    recomputed_selection = {
        _layer_index(event.module_path): event.outputs[0].storage_key
        for event in events
        if event.raw_op_type == _INDEXER and event.execution_kind == "recompute"
    }
    recomputed_attention = {
        _layer_index(event.module_path): event.inputs[3].storage_key
        for event in events
        if event.raw_op_type == _SFA and event.execution_kind == "recompute"
    }
    assert set(recomputed_selection) == set(original_selection) == _SMOKE_INDEXERS
    assert all(recomputed_selection[layer] != original_selection[layer] for layer in _SMOKE_INDEXERS)
    if mode == "full":
        assert recomputed_attention == {**recomputed_selection, **dict.fromkeys((3, 4, 5), original_selection[2])}
    else:
        assert not recomputed_attention
    _assert_gradients_and_optimizer(workload, _SMOKE_INDEXERS)


def test_glm5_2_tp_sp_preserves_index_reuse_at_full_sequence_length():
    workload = simulate(SimulationConfig(config="glm5_2_smoke", seq_len=64, world_size=2, tensor_parallel_degree=2))

    _assert_index_storage(workload, 7, _SMOKE_INDEXERS)
    annotations = workload.iteration.schedule.annotations
    assert any(event["comm_dim"] == "tp" for event in annotations["communication_events"])
    assert any("local teacher heads" in note for note in annotations["simulation_assumptions"])
    events = annotations["memory_plan"].raw_events
    sparse = [event for event in events if event.raw_op_type == _SFA]
    assert all(event.inputs[0].shape == (64, 2, 16) for event in sparse)
    kl = [event for event in events if event.raw_op_type == _INDEXER_GRAD]
    assert all(event.inputs[0].shape == (64, 2, 16) for event in kl)
    assert all(event.inputs[6].shape == event.inputs[7].shape == (1, 64, 2) for event in kl)


def test_glm5_2_mtp1_trains_an_independent_indexer():
    workload = simulate(SimulationConfig(config="glm5_2_smoke", seq_len=64, num_mtp_modules=1))

    annotations = workload.iteration.schedule.annotations
    assert annotations["model_configuration"]["num_mtp_layers"] == 1
    assert any("independent full indexer" in note for note in annotations["simulation_assumptions"])
    events = annotations["memory_plan"].raw_events
    targets = [event.inputs[1] for event in events if event.raw_op_type == "aten.nll_loss_forward.default"]
    assert len(targets) == 2
    assert all(target.shape == (64,) and target.dtype == "int64" for target in targets)
    assert targets[0].storage_key != targets[1].storage_key
    mtp = [event for event in events if event.module_path.startswith("mtp_layers.0.")]
    select, attention, attention_grad, indexer_grad = (
        next(event for event in mtp if event.raw_op_type == name) for name in (_INDEXER, _SFA, _SFA_GRAD, _INDEXER_GRAD)
    )
    trunk_index_storages = {
        event.outputs[0].storage_key
        for event in events
        if event.raw_op_type == _INDEXER and event.module_path.startswith("layers.")
    }
    storage = select.outputs[0].storage_key
    assert storage not in trunk_index_storages
    assert storage == attention.inputs[3].storage_key == attention_grad.inputs[3].storage_key
    assert storage == indexer_grad.inputs[5].storage_key
    for layer in ("layers.0", "mtp_layers.0"):
        projection = next(
            event
            for event in events
            if event.raw_op_type == "aten.mm.default"
            and event.module_path == f"{layer}.attention.indexer.weights_proj"
            and event.phase == "forward"
        )
        assert all(tensor.dtype == "float32" for tensor in (*projection.inputs, *projection.outputs))
    assert select.inputs[2].dtype == indexer_grad.inputs[4].dtype == "bfloat16"
    assert select.inputs[2].storage_key == indexer_grad.inputs[4].storage_key
    for parameter in ("wq_b.weight", "wk.weight", "weights_proj.weight"):
        assert f"mtp_layers.0.attention.indexer.{parameter}" in annotations["gradient_validation"]


def test_glm5_2_full_meta_parameters_match_published_main_trunk():
    prepared = prepare_capture_config(SimulationConfig(config="glm5_2_full", seq_len=4096))
    with meta_runtime() as runtime:
        runtime.configure_model(prepared)
        model = build_meta_model(prepared)

    parameters = dict(model.named_parameters())
    assert len(model.layers) == 78
    assert len(parameters) == _TRUNK_PARAMETER_TENSORS
    assert sum(parameter.numel() for parameter in parameters.values()) == _TRUNK_PARAMETERS
    assert all(parameter.device.type == "meta" for parameter in parameters.values())
    assert {_layer_index(name) for name in parameters if ".indexer." in name} == _TRUNK_INDEXERS
    assert parameters["layers.0.attention.indexer.wq_b.weight"].shape == (4096, 2048)
    assert parameters["layers.3.attention.w_uv.weight"].shape == (16384, 512)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"world_size": 2, "context_parallel_degree": 2}, "context parallel"),
        ({"num_mtp_modules": 2}, "zero or one MTP layer"),
    ],
    ids=("context-parallel", "mtp"),
)
def test_glm5_2_rejects_unsupported_configuration_before_capture(settings, message):
    config = SimulationConfig(config="glm5_2_smoke", **settings)

    with pytest.raises(ValueError, match=message):
        prepare_capture_config(config)


@pytest.mark.skipif(
    os.environ.get("TORCHTITAN_SIMULATOR_RUN_GLM52_FULL") != "1",
    reason="opt in to 78-layer capture with TORCHTITAN_SIMULATOR_RUN_GLM52_FULL=1",
)
def test_glm5_2_full_fsdp_ep_captures_index_sharing_and_static_budget():
    workload = simulate(
        SimulationConfig(
            config="glm5_2_full", seq_len=4096, world_size=8, data_parallel_shard_degree=8, expert_parallel_degree=8
        )
    )

    _assert_index_storage(workload, 78, _TRUNK_INDEXERS)
    layouts = _assert_gradients_and_optimizer(workload, _TRUNK_INDEXERS)
    annotations = workload.iteration.schedule.annotations
    expected_param_bytes = _TRUNK_PARAMETERS * 4 // 8
    expected_state_bytes = 2 * expected_param_bytes + 4 * _TRUNK_PARAMETER_TENSORS
    assert len(layouts) == _TRUNK_PARAMETER_TENSORS
    assert sum(prod(layout["local_shape"]) for layout in layouts.values()) * 4 == expected_param_bytes
    for name, layout in layouts.items():
        leading, *rest = layout["original_shape"]
        assert layout["local_shape"] == (leading // 8, *rest), name
    memory = annotations["memory_plan"]
    sparse = next(event for event in memory.raw_events if event.raw_op_type == _SFA)
    assert sparse.inputs[0].shape == (4096, 64, 512)
    assert sparse.inputs[3].shape == (4096, 1, 2048)
    assert memory.persistent_param_bytes == expected_param_bytes
    assert memory.optimizer_state_bytes == expected_state_bytes
    assert memory.optimizer_state_storage_count == 3 * _TRUNK_PARAMETER_TENSORS
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["capture_validation"]["peak_storage_unique"]
