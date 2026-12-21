# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1 text presets inherit all layer roles with rebuilt MoE sizes."""

import pytest
from torchtitan_simulator.config import ConfigurationCheckError, SimulationConfig, prepare_capture_config
from torchtitan_simulator.configuration_metadata import describe_configuration_field
from torchtitan_simulator.model_overrides import ModelOverrides, MoEOverrides
from torchtitan_simulator.runner import simulate


@pytest.mark.parametrize(
    "flavor,dim,experts,width,world,ep,optimizer",
    [
        ("debugmodel", 512, 12, 128, 4, 2, "Muon"),
        ("flash", 5120, 256, 1024, 128, 128, "AdamW"),
    ],
)
def test_v41_moe_geometry_preserves_native_roles_and_is_captured(flavor, dim, experts, width, world, ep, optimizer):
    options = {
        "config": f"deepseek_v4_1_{flavor}_text",
        "target_npu_device_type": "a5",
        "seq_len": 128,
        "world_size": world,
        "expert_parallel_degree": ep,
        "optimizer_name": optimizer,
    }
    baseline = prepare_capture_config(SimulationConfig(**options)).trainer.model_spec.model
    draft = SimulationConfig(
        **options,
        model_overrides=ModelOverrides(moe_inter_dim=width, moe_args=MoEOverrides(num_experts=experts, top_k=4)),
    )
    rebuilt = prepare_capture_config(draft).trainer.model_spec.model
    assert len(rebuilt.layers) == len(baseline.layers) == 40
    assert rebuilt.compress_ratios == baseline.compress_ratios
    assert rebuilt.kv_source_layers == baseline.kv_source_layers
    assert rebuilt.index_source_layers == baseline.index_source_layers
    assert rebuilt.candidate_source_layer == baseline.candidate_source_layer
    assert [layer.engram for layer in rebuilt.layers] == [layer.engram for layer in baseline.layers]
    for layer in rebuilt.layers:
        moe = layer.moe
        assert moe.num_experts == moe.router.gate.out_features == experts
        assert moe.router.top_k == 4
        assert moe.router.sorted_topk and not moe.router.vision_enabled
        assert moe.routed_experts.inner_experts.hidden_dim == width
        assert moe.shared_experts.w1.out_features == width

    annotations = simulate(draft).iteration.schedule.annotations
    expected_geometry = {
        "moe_inter_dim": width,
        "moe_args": {"num_experts": experts, "top_k": 4},
    }
    if flavor == "flash":
        expected_geometry["table_padding_multiple"] = 2048
    assert annotations["model_configuration"]["geometry"] == expected_geometry
    name = "layers.0.moe.routed_experts.inner_experts.w1_EFD"
    assert annotations["parameter_layouts"][name]["original_shape"] == (experts, width, dim)
    assert annotations["gradient_validation"][name]["shape"] == (experts, width, dim)
    groups = annotations["optimizer_parameter_groups"]
    owners = {name: group["algorithm"] for group in groups for name in group["parameter_names"]}
    assert owners[name] == ("DistMuon" if optimizer == "Muon" else "AdamW")
    assert owners["layers.1.engram.table.weight"] == owners["layers.14.engram.table.weight"] == "SparseAdam"
    assert annotations["capture_validation"]["peak_storage_unique"]


def test_v41_moe_candidates_enforce_ep_and_reject_other_geometry():
    draft = SimulationConfig(
        config="deepseek_v4_1_debugmodel_text",
        target_npu_device_type="a5",
        world_size=4,
        expert_parallel_degree=2,
    )
    query = describe_configuration_field(draft, ["model_overrides", "moe_args", "num_experts"], candidates=[11, 12])
    assert query["field"]["default"] == 16
    assert [choice["available"] for choice in query["field"]["choices"]] == [False, True]
    assert "must divide num_experts" in query["field"]["choices"][0]["reason"]
    draft.model_overrides = ModelOverrides(n_layers=20)
    with pytest.raises(ConfigurationCheckError, match="n_layers is unsupported"):
        prepare_capture_config(draft)


def test_flash_engram_padding_preserves_hash_geometry_and_enables_ep96(monkeypatch):
    from torchtitan_npu.models.deepseek_v4_1 import model_registry

    monkeypatch.delenv("TORCHTITAN_ENGRAM_TABLE_ROWS", raising=False)
    preset = "deepseek_v4_1_flash_text"
    original = model_registry(preset).model
    draft = SimulationConfig(
        config=preset,
        world_size=96,
        expert_parallel_degree=96,
        seq_len=4096,
        activation_checkpoint_mode="full",
        enable_quantized_training=True,
    )
    path = ["model_overrides", "table_padding_multiple"]
    query = describe_configuration_field(draft, path, candidates=[2048, 6144, 0, True])
    assert query["field"]["default"] == 2048
    assert [item["available"] for item in query["field"]["choices"]] == [False, True, False, False]
    assert "384008192" in query["field"]["choices"][0]["reason"]

    draft.model_overrides = ModelOverrides(table_padding_multiple=6144)
    prepared = prepare_capture_config(draft).trainer.model_spec.model
    assert original.table_padding_multiple == 2048
    assert prepared.table_padding_multiple == 6144
    for layer_id, physical_rows in ((1, 384012288), (14, 384018432)):
        before = original.layers[layer_id].engram.table
        after = prepared.layers[layer_id].engram.table
        assert after.head_vocab_sizes == before.head_vocab_sizes
        assert after.embedding_dim == before.embedding_dim == 256
        assert after.num_embeddings == physical_rows
        assert after.num_embeddings % 96 == 0


def test_engram_padding_override_is_flash_text_only():
    with pytest.raises(ConfigurationCheckError, match="table_padding_multiple is unsupported"):
        prepare_capture_config(
            SimulationConfig(
                config="deepseek_v4_1_debugmodel_text",
                model_overrides=ModelOverrides(table_padding_multiple=6144),
            )
        )
