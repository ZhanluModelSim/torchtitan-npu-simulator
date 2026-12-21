# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise typed DSA geometry across discovery, preparation and capture."""

import pytest
from torchtitan_simulator.cli import main
from torchtitan_simulator.config import ConfigurationCheckError, SimulationConfig, prepare_capture_config
from torchtitan_simulator.configuration_metadata import describe_configuration, describe_configuration_field
from torchtitan_simulator.model_overrides import ModelOverrides, MoEOverrides
from torchtitan_simulator.runner import simulate

_FAMILIES = ("deepseek_v3_2", "glm5_2")
_MODEL_FIELDS = {
    "dim",
    "n_layers",
    "vocab_size",
    "n_heads",
    "n_dense_layers",
    "inter_dim",
    "moe_inter_dim",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
}
_MOE_FIELDS = {"num_experts", "num_shared_experts", "top_k", "route_norm", "route_scale"}


def test_catalog_uses_exact_dsa_fields_and_native_depth():
    expected = {"deepseek_v3_2_smoke": 2, "deepseek_v3_2_full": 61, "glm5_2_smoke": 7, "glm5_2_full": 78}
    for model in describe_configuration()["models"]:
        name = model["id"]
        if name not in expected:
            continue
        depth = expected.pop(name)
        model_fields = {
            tuple(field["path"][1:]): field for field in model["fields"] if field["path"][0] == "model_overrides"
        }
        glm = name.startswith("glm5_2")
        top_fields = _MODEL_FIELDS | ({"index_share_pattern"} if glm else set())
        assert set(model_fields) == {(name,) for name in top_fields} | {("moe_args", name) for name in _MOE_FIELDS}
        assert model_fields["n_layers",]["default"] == depth
        if glm:
            pattern = model_fields["index_share_pattern",]
            assert pattern["kind"] == "literal"
            assert len(pattern["default"]) == depth and pattern["default"][0] == 1
    assert not expected


@pytest.mark.parametrize("family", _FAMILIES)
def test_full_depth_override_rebuilds_loss_and_preserves_grouped_router(family):
    config = SimulationConfig(
        config=f"{family}_full",
        model_overrides=ModelOverrides(n_layers=4, vocab_size=8192, moe_args=MoEOverrides(top_k=4)),
    )
    trainer = prepare_capture_config(config).trainer
    model = trainer.model_spec.model
    assert len(model.layers) == 4 and not model.mtp_layers
    assert model.vocab_size == trainer.loss.loss_fn.global_vocab_size == 8192
    assert [layer.moe is None for layer in model.layers] == [True, True, True, False]
    if family == "glm5_2":
        assert model.geometry.index_share_pattern == (1, 1, 1, 0)
        assert model.layers[3].attention.indexer is None
    else:
        router = model.layers[3].moe.router
        assert router.num_expert_groups == 8 and router.num_limited_groups == 4 and router.top_k == 4


def test_glm_pattern_candidate_uses_draft_depth_and_preserves_inheritance():
    path = ["model_overrides", "index_share_pattern"]
    draft = SimulationConfig(config="glm5_2_smoke", model_overrides=ModelOverrides(n_layers=4))
    result = describe_configuration_field(draft, path)
    assert result["validation"]["valid"] and result["field"]["requested"] is None
    assert result["field"]["default"] == [1, 1, 1, 0]
    assert result["field"]["choices"][0]["available"]
    result = describe_configuration_field(draft, path, candidates=[[1, 0, 0, 0], [0, 1, 1, 1], [1, 0], [1, True, 0, 0]])
    assert [candidate["available"] for candidate in result["field"]["choices"]] == [True, False, False, False]
    assert draft.model_overrides.index_share_pattern is None

    shallow = SimulationConfig(config="glm5_2_full", model_overrides=ModelOverrides(n_layers=2))
    result = describe_configuration_field(shallow, ["model_overrides", "n_dense_layers"], candidates=[0, 2, 3])
    assert result["validation"]["valid"] and result["field"]["requested"] is None
    assert result["field"]["default"] == 2
    assert [candidate["available"] for candidate in result["field"]["choices"]] == [True, True, False]


@pytest.mark.parametrize(
    "preset,overrides,path",
    [
        ("deepseek_v3_2_smoke", ModelOverrides(index_share_pattern=(1, 0)), ("index_share_pattern",)),
        ("glm5_2_smoke", ModelOverrides(compress_ratios=(4,)), ("compress_ratios",)),
        ("glm5_2_smoke", ModelOverrides(moe_args=MoEOverrides(n_hash_layers=1)), ("moe_args", "n_hash_layers")),
        ("deepseek_v4_smoketest", ModelOverrides(n_dense_layers=1), ("n_dense_layers",)),
    ],
)
def test_cross_family_geometry_is_rejected_at_the_supplied_path(preset, overrides, path):
    config = SimulationConfig(config=preset, model_overrides=overrides)
    with pytest.raises(ConfigurationCheckError) as error:
        prepare_capture_config(config)
    expected = ["model_overrides", *path]
    assert error.value.field_name.split(".") == expected
    validation = describe_configuration_field(config, ["seq_len"], candidates=[64])["validation"]
    assert validation["failed_check"] == "model_geometry_field" and validation["failed_path"] == expected


@pytest.mark.parametrize(
    "path,values",
    [
        (["n_heads"], [3, 6]),
        (["index_n_heads"], [5, 6]),
        (["moe_args", "num_experts"], [9, 10]),
    ],
)
def test_parallel_geometry_candidates_use_native_divisibility(path, values):
    config = SimulationConfig(
        config="deepseek_v3_2_smoke", world_size=4, tensor_parallel_degree=2, expert_parallel_degree=2
    )
    report = describe_configuration_field(config, ["model_overrides", *path], candidates=values)
    assert report["validation"]["valid"]
    invalid, accepted = report["field"]["choices"]
    assert not invalid["available"] and f"must divide {path[-1]}" in invalid["reason"]
    assert accepted["available"]


@pytest.mark.parametrize("mtp", [0, 1])
def test_preflight_rejects_uneven_dsa_capture_shards(mtp):
    draft = SimulationConfig(
        config="glm5_2_smoke", seq_len=64, world_size=4, tensor_parallel_degree=2, num_mtp_modules=mtp
    )
    vocab = describe_configuration_field(draft, ["model_overrides", "vocab_size"], candidates=[127, 128])
    invalid, accepted = vocab["field"]["choices"]
    assert invalid["failed_check"] == "capture_vocab_partition"
    assert invalid["failed_path"] == ["model_overrides", "vocab_size"] and accepted["available"]

    seq = describe_configuration_field(draft, ["seq_len"], candidates=[66, 64])
    assert all(choice["available"] for choice in seq["field"]["choices"])

    draft.context_parallel_degree = 2
    seq = describe_configuration_field(draft, ["seq_len"], candidates=[66, 68])
    invalid, accepted = seq["field"]["choices"]
    assert "when sequence parallelism is enabled" in invalid["reason"] and accepted["available"]


def test_dsa_builtin_unsharded_loss_adapts_chunks_for_capture():
    draft = SimulationConfig(config="glm5_2_smoke", seq_len=66, world_size=2, tensor_parallel_degree=2)
    assert prepare_capture_config(draft).trainer.loss.num_chunks == 2
    report = simulate(draft).iteration.schedule.annotations
    assert any("2 chunks instead of the preset default 8" in note for note in report["simulation_assumptions"])


def test_cli_applies_glm_index_pattern_from_integer_array(monkeypatch):
    import torchtitan_simulator.cli as cli

    build_model = cli.build_meta_model

    def inspect_model(prepared):
        model = build_model(prepared)
        assert [layer.attention.indexer is not None for layer in model.layers.values()] == [True, False, False, True]
        assert model.mtp_layers[0].attention.indexer is not None
        return model

    monkeypatch.setattr(cli, "build_meta_model", inspect_model)
    report = main(
        [
            "--build-only",
            "--config",
            "glm5_2_smoke",
            "--training.num-mtp-modules",
            "1",
            "--model-overrides.n-layers",
            "4",
            "--model-overrides.index-share-pattern",
            "1",
            "0",
            "0",
            "1",
        ]
    )
    assert report["scope"] == "model_build_only"


@pytest.mark.parametrize("family", _FAMILIES)
def test_rebuilt_geometry_reaches_autograd_quantization_and_optimizer(family):
    glm = family == "glm5_2"
    config = SimulationConfig(
        config=f"{family}_smoke",
        seq_len=64,
        world_size=8,
        logical_rank=7,
        context_parallel_degree=2,
        tensor_parallel_degree=2,
        expert_parallel_degree=2,
        num_mtp_modules=1,
        activation_checkpoint_mode="full",
        enable_quantized_training=True,
        model_overrides=ModelOverrides(
            dim=96,
            n_layers=3,
            vocab_size=640,
            n_heads=6,
            n_dense_layers=1,
            inter_dim=160,
            moe_inter_dim=48,
            q_lora_rank=48,
            kv_lora_rank=32,
            qk_nope_head_dim=24,
            qk_rope_head_dim=16,
            v_head_dim=24,
            index_n_heads=6,
            index_head_dim=32,
            index_topk=8,
            index_share_pattern=(1, 0, 1) if glm else None,
            moe_args=MoEOverrides(num_experts=12, num_shared_experts=2, top_k=3, route_norm=False, route_scale=1.25),
        ),
    )
    trainer = prepare_capture_config(config).trainer
    assert trainer.loss.global_vocab_size == 640
    router = trainer.model_spec.model.layers[1].moe.router
    assert router.top_k == 3 and router.route_norm is False and router.route_scale == 1.25
    annotations = simulate(config).iteration.schedule.annotations
    geometry = annotations["model_configuration"]["geometry"]
    assert geometry["qk_rope_head_dim"] == 16 and geometry["moe_args"]["num_shared_experts"] == 2
    assert geometry.get("index_share_pattern") == ((1, 0, 1) if glm else None)
    assert annotations["model_configuration"]["num_mtp_layers"] == 1
    shapes = {
        "tok_embeddings.weight": (640, 96),
        "lm_head.weight": (640, 96),
        "layers.0.attention.wq_b.weight": (240, 48),
        "layers.0.attention.wkv_a.weight": (48, 96),
        "layers.0.feed_forward.w1.weight": (160, 96),
        "layers.1.moe.routed_experts.inner_experts.w1_EFD": (12, 48, 96),
        "layers.1.moe.shared_experts.w1.weight": (96, 96),
        "mtp_layers.0.attention.indexer.wq_b.weight": (192, 48),
    }
    layouts = annotations["parameter_layouts"]
    assert set(layouts) == set(annotations["gradient_validation"])
    for name, shape in shapes.items():
        assert layouts[name]["original_shape"] == annotations["gradient_validation"][name]["shape"] == shape
    selected = annotations["quantization_configuration"]["quantized_parameters"]
    assert "layers.1.moe.routed_experts.inner_experts.w1_EFD" in selected
    assert "mtp_layers.0.attention.indexer.wq_b.weight" not in selected
    events = annotations["memory_plan"].raw_events
    backward = [event for event in events if event.raw_op_type == "npu.npu_sparse_flash_attention_grad.default"]
    assert len(backward) == 4
    originals = [event for event in events if event.execution_kind == "original_forward"]
    attention = [event for event in originals if event.raw_op_type == "npu.npu_sparse_flash_attention.default"]
    assert len(attention) == 4
    assert all(
        [tensor.shape for tensor in event.inputs[:4]] == [(32, 3, 32), (64, 1, 32), (64, 1, 32), (32, 1, 8)]
        for event in attention
    )
    assert (attention[0].inputs[3].storage_key == attention[1].inputs[3].storage_key) is glm
    assert any(event.raw_op_type == "aten._fused_adamw_.default" for event in events)
    assert annotations["capture_validation"]["peak_storage_unique"]
