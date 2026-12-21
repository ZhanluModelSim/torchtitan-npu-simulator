# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native TND capture, forward/backward storage identity and checkpoint replay."""

import pytest
from torchtitan_simulator.config import SimulationConfig, prepare_capture_config
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.validation import validate_workload

_INDEXER = "npu.npu_lightning_indexer.default"
_SFA = "npu.npu_sparse_flash_attention.default"
_SFA_GRAD = "npu.npu_sparse_flash_attention_grad.default"
_INDEXER_GRAD = "npu.npu_sparse_lightning_indexer_grad_kl_loss.default"


def test_deepseek_v3_2_packed_tnd_preserves_index_selection_and_sfa_saved_values():
    workload = simulate(SimulationConfig(config="deepseek_v3_2_smoke", seq_len=24, local_batch_size=2))

    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    fused = [node for node in nodes if node.annotations["raw_op_type"] in (_INDEXER, _SFA, _SFA_GRAD, _INDEXER_GRAD)]
    # Two separate 24-token documents with top-16 selection per causal prefix.
    for node in fused:
        facts = dict(node.attrs["attention_geometry"])
        assert facts["query_lens"] == facts["kv_lens"] == (24, 24)
        assert facts["dense_qk_pairs"] == 1152
        assert facts["selected_pairs_by_request"] == (264, 264)
        assert facts["effective_qk_pairs"] == 528
    kl = next(node for node in fused if node.annotations["raw_op_type"] == _INDEXER_GRAD)
    assert kl.attrs["actual_seq_qlen"] == kl.attrs["actual_seq_klen"] == [24, 48]

    memory = workload.iteration.schedule.annotations["memory_plan"]
    layer = [event for event in memory.raw_events if event.module_path.startswith("layers.0.")]
    select, forward, backward, indexer_backward = (
        next(event for event in layer if event.raw_op_type == name)
        for name in (_INDEXER, _SFA, _SFA_GRAD, _INDEXER_GRAD)
    )
    assert select.outputs[0].shape == (48, 1, 16)
    assert select.outputs[0].dtype == "int32"
    assert select.outputs[0].storage_key == forward.inputs[3].storage_key == backward.inputs[3].storage_key
    assert select.outputs[0].storage_key == indexer_backward.inputs[5].storage_key
    assert forward.inputs[1].tensor_id == forward.inputs[2].tensor_id
    for output, consumed in zip(forward.outputs, backward.inputs[5:8], strict=True):
        assert output.storage_key == consumed.storage_key
        assert any(slot.storage_key == output.storage_key for slot in memory.autograd_saved_tensors)
    assert [tensor.storage_key for tensor in forward.outputs[1:]] == [
        tensor.storage_key for tensor in indexer_backward.inputs[6:8]
    ]
    assert [(tensor.shape, tensor.dtype) for tensor in forward.outputs] == [
        ((48, 4, 16), "bfloat16"),
        ((1, 48, 4), "float32"),
        ((1, 48, 4), "float32"),
    ]


@pytest.mark.parametrize(
    ("mode", "save_ops", "recompute_sfa"),
    [("full", None, 2), ("selective", ["attention"], 0)],
    ids=("full", "save-attention"),
)
def test_deepseek_v3_2_tp_sp_checkpoint_replays_native_attention(mode, save_ops, recompute_sfa):
    workload = simulate(
        SimulationConfig(
            config="deepseek_v3_2_smoke",
            seq_len=24,
            world_size=2,
            tensor_parallel_degree=2,
            activation_checkpoint_mode=mode,
            selective_ac_save_ops=save_ops,
        )
    )

    assert validate_workload(workload)["graph_acyclic"]
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    sfa = [node for node in nodes if node.annotations["raw_op_type"] == _SFA]
    assert sum(node.annotations["is_recompute"] for node in sfa) == recompute_sfa
    for node in sfa:
        assert node.inputs[dict(node.attrs["input_tensor_bindings"])["query"]].shape == (24, 2, 16)
        assert dict(node.attrs["attention_geometry"])["query_lens"] == (24,)
    assert any(node.annotations["is_recompute"] for node in nodes if node.annotations["raw_op_type"] == _INDEXER)
    annotations = workload.iteration.schedule.annotations
    index_grad = [node for node in nodes if node.annotations["raw_op_type"] == _INDEXER_GRAD]
    assert len(index_grad) == 2
    for node in index_grad:
        inputs = dict(node.attrs["input_tensor_bindings"])
        assert node.inputs[inputs["query"]].shape == (24, 2, 16)
        assert node.inputs[inputs["softmax_max"]].shape == node.inputs[inputs["softmax_sum"]].shape == (1, 24, 2)
    assert any("local teacher heads" in note for note in annotations["simulation_assumptions"])
    gradients = annotations["gradient_validation"]
    assert "layers.0.attention.wkv_a.weight" in gradients
    assert "layers.0.attention.indexer.wq_b.weight" in gradients


def test_deepseek_v3_2_rejects_context_parallel_before_capture():
    config = SimulationConfig(config="deepseek_v3_2_smoke", world_size=2, context_parallel_degree=2)

    with pytest.raises(ValueError, match=r"DeepSeek-V3\.2 does not support context parallel"):
        prepare_capture_config(config)


@pytest.mark.parametrize(
    ("activation_offload", "optimizer_offload", "num_mtp_modules"),
    [(True, False, 0), (False, True, 0), (True, True, 1)],
    ids=("activation-only", "optimizer-only", "mtp-both"),
)
def test_deepseek_v3_2_fsdp_offload_preserves_loss_backward_and_optimizer(
    activation_offload, optimizer_offload, num_mtp_modules
):
    workload = simulate(
        SimulationConfig(
            config="deepseek_v3_2_smoke",
            seq_len=64,
            world_size=2,
            logical_rank=1,
            data_parallel_shard_degree=2,
            memory_offload_ac_saved_tensors=activation_offload,
            memory_offload_optimizer_states=optimizer_offload,
            num_mtp_modules=num_mtp_modules,
        )
    )

    annotations = workload.iteration.schedule.annotations
    memory = annotations["memory_plan"]
    assert bool(memory.activation_offload_tensors) is activation_offload
    optimizer_state = [record for record in memory.device_budget_lifetimes() if record.kind == "optimizer_state"]
    assert optimizer_state
    assert all((record.modeled_num_bytes == 0) is optimizer_offload for record in optimizer_state)
    assert annotations["model_configuration"]["num_mtp_layers"] == num_mtp_modules
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    sfa_grad = [node for node in nodes if node.annotations["raw_op_type"] == _SFA_GRAD]
    assert len(sfa_grad) == 2 + num_mtp_modules
    assert any(node.annotations["raw_op_type"] == "aten._fused_adamw_.default" for node in nodes)
    gradients = annotations["gradient_validation"]
    assert "lm_head.weight" in gradients
    assert any(name.startswith("mtp_layers.") for name in gradients) is bool(num_mtp_modules)
