# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-check the training registry, constructor-only traversal and static feature accounting."""

import pytest
from torchtitan_simulator.static_analysis import analyze, describe


@pytest.mark.parametrize(
    ("preset", "overrides"),
    [
        (
            "deepseek_v3_2_smoke",
            {"n_layers": 3, "n_dense_layers": 0, "v_head_dim": 24, "moe_args": {"num_shared_experts": 0}},
        ),
        ("glm5_2_smoke", {"n_layers": 4, "n_dense_layers": 1, "index_share_pattern": [1, 0, 1, 0], "kv_lora_rank": 32}),
    ],
)
def test_rebuilt_native_weights_match_static_model(preset, overrides):
    import torch

    from torchtitan_npu.models import deepseek_v3_2, glm5_2

    registry = glm5_2 if preset == "glm5_2_smoke" else deepseek_v3_2
    changes = dict(overrides)
    moe = changes.pop("moe_args", {})
    if "index_share_pattern" in changes:
        changes["index_share_pattern"] = tuple(changes["index_share_pattern"])
    cfg = registry.model_registry("smoke").model.rebuild_geometry(**changes, **moe)
    with torch.device("meta"):
        native = cfg.build()
    task = {"config": preset, "seq_len": 16, "model_overrides": overrides}
    result = analyze(task)
    assert result == analyze(task, source="meta")
    assert result["memory"]["parameters_global"] == sum(p.numel() for p in native.parameters())
    owners = [layer.attention.indexer for layer in native.layers.values() if layer.attention.indexer is not None]
    assert result["layers_by_feature"]["indexer"] == len(owners)
    # Indexer linears are used once per token. Exclude the one-dimensional norm vectors.
    weights = sum(p.numel() for owner in owners for p in owner.parameters() if p.ndim == 2)
    assert result["compute"]["forward_components_per_rank_microbatch"]["indexer_projections"] == 2 * 16 * weights


@pytest.mark.parametrize(
    ("preset", "flavor"),
    [
        ("deepseek_v4_smoketest", "debugmodel"),
        ("deepseek_v4_flash", "deepseek_v4_flash"),
        ("deepseek_v4_pro", "deepseek_v4_pro"),
    ],
)
def test_v4_attention_pairs_match_native_training_accounting(preset, flavor):
    from torchtitan_npu.models.deepseek_v4 import model_registry

    native = model_registry(flavor).model
    for length in (3, 4, 127, 128, 129, 2049, 4224):
        result = analyze({"config": preset, "local_batch_size": 2, "seq_len": length})
        parts = result["compute"]["forward_components_per_rank_microbatch"]
        # The native useful-work estimator counts F/B for QK+PV, all candidates in
        # the indexer forward and only the selected pairs in the indexer backward.
        selected = result["indexer_per_rank_microbatch"]["selected_qk_gradient_flops"]
        useful = 3 * parts["attention_qk_pv"] + parts["indexer_scores"] + selected
        assert useful == native.attention_flops_for_documents([length, length])


@pytest.mark.parametrize(
    "preset",
    [
        "deepseek_v4_smoketest",
        "deepseek_v4_flash",
        "deepseek_v4_pro",
        "deepseek_v3_2_smoke",
        "deepseek_v3_2_full",
        "glm5_2_smoke",
        "glm5_2_full",
    ],
)
def test_meta_structure_matches_declarations_layer_by_layer(preset):
    task = {"config": preset, "seq_len": 128}
    assert describe(task, source="meta") == describe(task, source="config")


def test_meta_traversal_uses_native_constructors_only(monkeypatch):
    import torch

    from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model

    def forbidden(*args, **kwargs):
        pytest.fail("Static traversal must stop before init_states, preprocessing or forward")

    for name in ("init_states", "forward", "preprocess_inputs"):
        monkeypatch.setattr(DeepSeekV41Model, name, forbidden)
    state = torch.random.get_rng_state()
    model = describe({"config": "deepseek_v4_1_debugmodel_text"})
    assert torch.equal(state, torch.random.get_rng_state())
    assert [i for i, layer in enumerate(model.layers) if layer.attention.kv_source == i] == [2, 8, 14, 20]
    assert [i for i, layer in enumerate(model.layers) if layer.attention.index_source == i] == [
        2,
        8,
        14,
        20,
        24,
        28,
        32,
        36,
    ]
    assert (model.layers[27].attention.kv_source, model.layers[27].attention.index_source) == (20, 24)
    assert model.layers[27].attention.recipe_candidate_limit == 32
    assert model.layers[27].matrices.indexer == 0
    assert model.layers[24].matrices.indexer > 0
    assert model.layers[24].matrices.pooled_key == 0


@pytest.mark.parametrize(
    ("preset", "length", "total", "host"),
    [
        ("deepseek_v4_1_debugmodel_text", 16, 430_312_240, 2 * 8192 * 128),
        ("deepseek_v4_1_debugmodel_text", 128, 430_312_240, 2 * 8192 * 128),
        ("deepseek_v4_1_flash_text", 32768, 748_495_620_208, (384_008_192 + 384_018_432) * 256),
    ],
)
def test_v41_attention_matches_native_and_host_tables_stay_off_device(monkeypatch, preset, length, total, host):
    from torchtitan_npu.models.deepseek_v4_1 import model_registry

    monkeypatch.delenv("TORCHTITAN_ENGRAM_TABLE_ROWS", raising=False)
    cfg = model_registry(preset).model
    report = analyze(
        {"config": preset, "seq_len": length, "local_batch_size": 2, "world_size": 8, "expert_parallel_degree": 4}
    )
    assert report["layer_counts_by_compression_ratio"] == {0: 2, 2: 18, 1: 20}
    assert report["layers_by_feature"] == {
        "SWA": 2,
        "CSA": 38,
        "indexer": 8,
        "index_full": 4,
        "index_reindex": 4,
        "index_reuse": 30,
        "kv_sources": 4,
        "kv_reuse": 34,
        "moe": 40,
        "mhc": 40,
        "engram": 2,
        "hash_routing": 0,
    }
    parts = report["compute"]["forward_components_per_rank_microbatch"]
    index = report["indexer_per_rank_microbatch"]
    assert index["hadamard_forward_flops"] == index["hadamard_backward_flops"] == 0
    # The recipe applies a block cap. The BF16 Asc selector ignores the mask,
    # so every Reindex owner scans the whole visible prefix, including past the cap.
    useful = 3 * parts["attention_qk_pv"] + index["recipe_indexer_score_flops"] + index["selected_qk_gradient_flops"]
    assert useful == cfg.attention_flops_for_documents([length, length])
    full = sum(3 * (t // 2) + t for t in range(1, length + 1))
    reindex = 4 * sum(range(1, length + 1))
    assert report["indexer_pairs_per_rank_before_heads"] == 2 * (full + reindex)
    idx = cfg.layers[24].attention.indexer
    assert parts["indexer_scores"] == 2 * 2 * (full + reindex) * idx.num_index_heads * idx.index_head_dim
    if length > cfg.candidate_topk_blocks * cfg.candidate_block_size:
        assert parts["indexer_scores"] > index["recipe_indexer_score_flops"]
    assert parts["lm_head"] == 2 * 2 * length * cfg.dim * cfg.vocab_size
    mem = report["memory"]
    assert mem["parameters_global"] == total
    assert mem["device_parameters_global"] == total - host
    assert mem["host_parameters_global"] == host
    assert mem["host_parameter_bytes_per_rank"] == 4 * (host // 4)
    assert mem["host_sparse_adam_moments_bytes_per_rank"] == 8 * (host // 4)
    assert mem["resident_parameter_bytes"] == 4 * ((total - host + 7) // 8)


def test_v41_native_override_active_experts_and_projection_rows():
    task = {
        "config": "deepseek_v4_1_debugmodel_text",
        "seq_len": 128,
        "model_overrides": {"moe_inter_dim": 128, "moe_args": {"num_experts": 12, "top_k": 4}},
    }
    report = analyze(task, source="meta")
    compute = report["compute"]
    parts = compute["forward_components_per_rank_microbatch"]
    # Debug uses 3 pooled sources with gates, then one unpooled source.
    compressor = 128 * (3 * 2 + 1) * 512 * 64
    index_q = 128 * 8 * (128 * 8 * 32 + 512 * 8)
    index_k = (3 * 64 + 128) * 64 * 32
    assert parts["compressor_and_index_projections"] == 2 * (compressor + index_q + index_k)
    assert parts["moe"] == 2 * 128 * 40 * (512 * 12 + 3 * 512 * 128 * (4 + 1))
    assert parts["engram_gate"] == 2 * 128 * 2 * 768 * 2560
    expected = 2 * (sum(parts.values()) - parts["indexer_scores"]) - 2 * (index_q + index_k)
    expected += report["indexer_per_rank_microbatch"]["selected_qk_gradient_flops"]
    assert compute["backward_per_rank_microbatch_estimate"] == expected


def test_meta_refuses_unclassified_parameter(monkeypatch):
    import torch

    from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model

    build = DeepSeekV41Model.Config.build

    def with_unknown_matrix(self, *args, **kwargs):
        native = build(self, *args, **kwargs)
        native.layers["0"].register_parameter("unknown_matrix", torch.nn.Parameter(torch.empty(8, 8)))
        return native

    monkeypatch.setattr(DeepSeekV41Model.Config, "build", with_unknown_matrix)
    with pytest.raises(ValueError, match=r"layers\.0\.unknown_matrix"):
        analyze({"config": "deepseek_v4_1_debugmodel_text"})


def test_v41_compressor_requires_complete_groups():
    with pytest.raises(ValueError, match="divisible"):
        analyze({"config": "deepseek_v4_1_debugmodel_text", "seq_len": 127})


def test_v41_short_sequence_retains_full_width_scores_and_selected_ids_once():
    from torchtitan_simulator.static_features.attention import Batch
    from torchtitan_simulator.static_features.decoder import layer

    model = describe({"config": "deepseek_v4_1_debugmodel_text", "seq_len": 16})
    batch = Batch(1, 16, 2)
    residual = 16 * 512 * 4 * 2
    selection = 16 * 32 * (4 + 4)
    compressed_kv_and_index_key = (16 // 2) * (64 + 32) * 2
    assert layer(model, batch, 2).boundary_bytes == residual + selection + compressed_kv_and_index_key
    assert layer(model, batch, 3).boundary_bytes == residual
    assert layer(model, batch, 24).boundary_bytes == residual + selection


@pytest.mark.parametrize(("layer_id", "element_bytes", "copies"), [(0, 2, 2), (0, 4, 1), (1, 4, 2)])
def test_v41_unfused_mhc_retains_fp32_projection_inputs(layer_id, element_bytes, copies):
    from torchtitan_simulator.static_features.attention import Batch
    from torchtitan_simulator.static_features.decoder import layer

    model = describe({"config": "deepseek_v4_1_debugmodel_text", "seq_len": 16})
    result = layer(model, Batch(1, 16, element_bytes), layer_id)
    gate = 16 * (768 + 2560) * element_bytes if layer_id == 1 else 0
    assert (
        result.intermediate_bytes - result.attention.saved_bytes - result.ffn.saved_bytes - gate
        == copies * 16 * 4 * 512 * 4
    )
