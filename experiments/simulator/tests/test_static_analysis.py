# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from torchtitan_simulator.static_analysis import analyze


def test_pro_training_matches_causal_pairs_and_native_parameter_count():
    result = analyze(
        {
            "config": "deepseek_v4_pro",
            "seq_len": 4224,
            "world_size": 64,
            "data_parallel_replicate_degree": 4,
            "data_parallel_shard_degree": 16,
            "expert_parallel_degree": 16,
            "local_batch_size": 1,
            "global_batch_size": 64,
            "activation_checkpoint_mode": "selective",
        }
    )
    qk_pv = index_scores = 0
    for t in range(1, 4225):
        window = min(128, t)
        qk_pv += 4 * 128 * 512 * (31 * (window + t // 128) + 30 * (window + min(1024, t // 4)))
        index_scores += 30 * 2 * 64 * 128 * (t // 4)
    compute = result["compute"]
    assert compute["forward_components_per_rank_microbatch"]["attention_qk_pv"] == qk_pv
    assert compute["forward_components_per_rank_microbatch"]["indexer_scores"] == index_scores
    # Only the 30 CSA indexers detach x and qr. The main compressor still returns dX.
    index_weights = 64 * (1536 * 128 + 7168) + 2 * 256 * 7168
    detached_dx = 30 * 2 * 4224 * index_weights
    unselected = 30 * 4 * 64 * 128 * sum(max(0, t // 4 - 1024) for t in range(1, 4225))
    useful = 3 * compute["forward_per_rank_microbatch"] - detached_dx - unselected
    assert compute["step_global_range"][0] == useful * 64
    memory = result["memory"]
    # Independent sum(model.parameters()) for the native model constructed on Meta.
    assert memory["parameters_global"] == 1_572_997_179_491
    assert memory["resident_parameter_bytes"] == 4 * ((1_572_997_179_491 + 15) // 16)
    assert memory["peak_bytes_per_rank"] == max(
        memory[key] for key in ("forward_peak_bytes", "backward_peak_bytes", "optimizer_peak_bytes")
    )


def test_native_geometry_overrides_drive_window_and_batch():
    result = analyze(
        {
            "config": "deepseek_v4_smoketest",
            "local_batch_size": 2,
            "seq_len": 3,
            "model_overrides": {"n_layers": 1, "n_heads": 4, "head_dim": 64, "window_size": 2},
        }
    )
    assert result["q_shape_bshd_per_rank"] == [2, 3, 4, 64]
    assert result["shared_kv_shape_bshd_per_rank"] == [2, 3, 1, 64]
    assert (
        result["compute"]["forward_components_per_rank_microbatch"]["attention_qk_pv"] == 2 * (1 + 2 + 2) * 4 * 4 * 64
    )
    assert result["compute"]["recompute_per_rank_microbatch_range"] == [0, 0]


def test_checkpoint_and_parallel_memory():
    cfg = {"config": "deepseek_v4_smoketest", "seq_len": 1024, "world_size": 4, "data_parallel_shard_degree": 4}
    no_ac = analyze(cfg)
    full = analyze({**cfg, "activation_checkpoint_mode": "full", "expert_parallel_degree": 4})
    selective = analyze({**cfg, "activation_checkpoint_mode": "selective", "expert_parallel_degree": 4})
    assert no_ac["memory"]["resident_parameter_bytes"] == full["memory"]["resident_parameter_bytes"]
    assert full["memory"]["forward_peak_bytes"] < no_ac["memory"]["forward_peak_bytes"]
    assert selective["memory"]["peak_bytes_per_rank_range"][0] == full["memory"]["peak_bytes_per_rank"]
    assert full["compute"]["step_global_range"][0] > no_ac["compute"]["step_global_range"][0]


@pytest.mark.parametrize(
    "unsupported",
    [
        {"enable_quantized_training": True},
        {"optimizer_name": "Muon"},
        {"memory_offload_optimizer_states": True},
        {"global_batch_size": 3, "world_size": 2},
        {"model_overrides": {"n_heads": 3}},
    ],
)
def test_unmodeled_training_configuration_is_rejected(unsupported):
    with pytest.raises(ValueError):
        analyze(unsupported)


@pytest.mark.parametrize(
    ("preset", "layers", "owners", "dense", "heads", "idx_heads", "kv", "rope", "parameters"),
    [
        ("deepseek_v3_2_full", 61, 61, 3, 128, 64, 512, 64, 671_877_929_216),
        ("glm5_2_full", 78, 21, 3, 64, 32, 512, 64, 743_377_000_704),
    ],
)
def test_native_full_dsa_attention_and_index_owners(
    preset, layers, owners, dense, heads, idx_heads, kv, rope, parameters
):
    # Independent native Meta parameter totals recorded before the shared preset extraction.
    report = analyze({"config": preset, "seq_len": 2051, "local_batch_size": 2})
    assert report["memory"]["parameters_global"] == parameters
    assert report["q_shape_bshd_per_rank"] == [2, 2051, heads, kv + rope]
    assert report["shared_kv_shape_bshd_per_rank"] == [2, 2051, 1, kv + rope]
    assert report["layers_by_feature"] == {
        "DSA": layers,
        "indexer": owners,
        "index_reuse": layers - owners,
        "dense_ffn": dense,
        "moe": layers - dense,
    }
    selected = 2 * sum(min(t, 2048) for t in range(1, 2052))
    candidates = 2 * sum(range(1, 2052))
    assert report["attention_pairs_per_rank_before_heads"] == selected * layers
    assert report["indexer_pairs_per_rank_before_heads"] == candidates * owners
    parts = report["compute"]["forward_components_per_rank_microbatch"]
    assert parts["attention_qk_pv"] == 2 * selected * layers * heads * (kv + rope + kv)
    assert parts["indexer_scores"] == 2 * candidates * owners * idx_heads * 128
    assert "mhc_projections" not in parts


def test_shared_selection_skips_only_indexer_and_uses_selected_kl_slots():
    # Three queries select 1,2,2 rows and score 1,2,3 candidates on the producer.
    config = {"config": "glm5_2_smoke", "seq_len": 3}
    shared = analyze({**config, "model_overrides": {"n_layers": 2, "index_topk": 2, "index_share_pattern": [1, 0]}})
    independent = analyze({**config, "model_overrides": {"n_layers": 2, "index_topk": 2}})
    parts = shared["compute"]["forward_components_per_rank_microbatch"]
    assert parts == {
        "dense_ffn": 2 * 3 * 2 * 3 * 64 * 128,
        "attention_projections": 2 * 3 * 2 * (64 * 32 + 32 * 96 + 64 * 24 + 64 * 64),
        "mla_absorption": 2 * 3 * 2 * (64 * 16 + 64 * 16),
        "attention_qk_pv": 2 * 5 * 2 * 4 * (24 + 16),
        "indexer_projections": 2 * 3 * (32 * 64 + 64 * 16 + 64 * 4),
        "indexer_scores": 2 * 6 * 4 * 16,
        "lm_head": 2 * 3 * 64 * 2048,
    }
    for key, value in parts.items():
        multiplier = 2 if key.startswith("indexer_") else 1
        assert independent["compute"]["forward_components_per_rank_microbatch"][key] == multiplier * value
    assert independent["memory"]["parameters_global"] - shared["memory"]["parameters_global"] == 3360
    base = sum(v for k, v in parts.items() if not k.startswith("indexer_"))
    teacher, student = 2 * 5 * 4 * 24, 2 * 5 * 4 * 16
    expected = 2 * base + parts["indexer_projections"] + teacher + 3 * student
    assert shared["compute"]["backward_per_rank_microbatch_estimate"] == expected
    assert shared["compute"]["step_global_range"] == [sum(parts.values()) + expected] * 2


def test_dsa_moe_counts_active_experts_and_shares_training_step_rules():
    # Remove the shared expert, retain four routed experts and activate one per token.
    config = {
        "config": "deepseek_v3_2_smoke",
        "seq_len": 16,
        "world_size": 4,
        "expert_parallel_degree": 2,
        "local_batch_size": 2,
        "global_batch_size": 24,
        "activation_checkpoint_mode": "full",
        "model_overrides": {"moe_args": {"top_k": 1, "num_shared_experts": 0, "num_experts": 4}},
    }
    r = analyze(config)
    parts = r["compute"]["forward_components_per_rank_microbatch"]
    assert parts["moe"] == 2 * 32 * (64 * 4 + 3 * 64 * 32)
    assert r["gradient_accumulation"] == 3
    assert r["memory"]["parameters_global"] == 375_264 - 5 * 3 * 64 * 32 - 4 * 64
    assert r["memory"]["resident_parameter_bytes"] == r["memory"]["parameters_global"]
    assert r["memory"]["router_table_bytes"] == 0
    replay = sum(parts.values()) - parts["lm_head"]
    assert r["compute"]["recompute_per_rank_microbatch_range"] == [replay] * 2
    step = sum(parts.values()) + r["compute"]["backward_per_rank_microbatch_estimate"] + replay
    assert r["compute"]["step_global_range"] == [step * 12] * 2


@pytest.mark.parametrize(
    ("preset", "overrides", "reason"),
    [
        ("deepseek_v3_2_full", {"moe_args": {"num_experts": 12}}, "router groups"),
        ("deepseek_v3_2_smoke", {"index_share_pattern": [1, 0]}, "index_share_pattern"),
        ("glm5_2_smoke", {"index_share_pattern": [0] * 7}, "Full"),
        ("glm5_2_smoke", {"n_layers": 2, "index_share_pattern": [1]}, "one entry"),
        ("glm5_2_smoke", {"compress_ratios": [4] * 7}, "compress_ratios"),
        ("deepseek_v4_pro", {"compress_ratios": [True] * 61}, "integer array"),
    ],
)
def test_static_geometry_rejects_unsupported_layer_layouts(preset, overrides, reason):
    with pytest.raises(ValueError, match=reason):
        analyze({"config": preset, "model_overrides": overrides})


def test_v4_short_csa_still_has_an_indexer():
    result = analyze({"seq_len": 3, "model_overrides": {"n_layers": 3, "compress_ratios": [1, 4, 128]}})
    assert result["layer_counts_by_compression_ratio"] == {0: 1, 4: 1, 128: 1}
    assert result["layers_by_feature"]["indexer"] == 1
    assert result["indexer_pairs_per_rank_before_heads"] == 0
    assert result["compute"]["forward_components_per_rank_microbatch"]["compressor_and_index_projections"] > 0


def test_dsa_dense_only_does_not_partition_unused_experts():
    config = {"config": "deepseek_v3_2_smoke", "world_size": 3, "expert_parallel_degree": 3}
    report = analyze({**config, "model_overrides": {"n_layers": 1}})
    assert report["layers_by_feature"]["dense_ffn"] == 1
    assert "moe" not in report["compute"]["forward_components_per_rank_microbatch"]
    with pytest.raises(ValueError, match="Routed experts"):
        analyze(config)


@pytest.mark.parametrize("checkpoint", ["none", "full"])
def test_glm_shared_index_storage_is_charged_only_once(checkpoint):
    # The attention workspace dominates with a small vocabulary and wide top-k.
    config = {"config": "glm5_2_smoke", "seq_len": 8, "activation_checkpoint_mode": checkpoint}
    overrides = {"n_layers": 3, "vocab_size": 16, "index_share_pattern": [1, 0, 0]}

    def report(k):
        return analyze({**config, "model_overrides": {**overrides, "index_topk": k}})

    first, second = report(1024), report(2048)
    # The optimizer may dominate the whole step. Check the two consumers directly.
    for phase in ("forward.decoder", "backward.DSA"):
        delta = second["memory"]["peak_bytes_by_feature"][phase] - first["memory"]["peak_bytes_by_feature"][phase]
        assert delta == 8 * 1024 * 4
    assert first["compute"] == second["compute"]
    assert first["indexer_per_rank_microbatch"] == {
        "selected_pairs_before_heads": 36,
        "selected_qk_gradient_flops": 4 * 36 * 4 * 16,
        "hadamard_forward_flops": 2 * 8 * 5 * 16**2,
        "hadamard_backward_flops": 2 * 8 * 5 * 16**2,
    }


def test_csa_indexer_counts_completed_keys_and_only_selected_gradients():
    report = analyze(
        {
            "config": "deepseek_v4_pro",
            "seq_len": 11,
            "model_overrides": {
                "n_layers": 1,
                "compress_ratios": [4],
                "index_topk": 1,
                "index_n_heads": 4,
                "index_head_dim": 128,
            },
        }
    )
    assert report["indexer_pairs_per_rank_before_heads"] == 12
    assert report["indexer_per_rank_microbatch"] == {
        "selected_pairs_before_heads": 8,
        "selected_qk_gradient_flops": 4 * 8 * 4 * 128,
        "hadamard_forward_flops": 2 * (11 * 4 + 2) * 128**2,
        "hadamard_backward_flops": 2 * (11 * 4 + 2) * 128**2,
    }


def test_static_source_is_explicit_and_only_resolves_registered_presets():
    with pytest.raises(ValueError, match="source"):
        analyze({}, source="bad")
    with pytest.raises(ValueError, match="Unsupported static training preset"):
        analyze({"config": "other.module.factory"}, source="meta")
    with pytest.raises(ValueError, match="Unsupported static training preset"):
        analyze({"config": "deepseek_v4_1_flash_text"}, source="config")


def test_v4_score_slots_contribute_to_saved_and_backward_workspace():
    def backward_peak(k):
        return analyze(
            {
                "config": "deepseek_v4_pro",
                "seq_len": 16,
                "model_overrides": {"n_layers": 1, "compress_ratios": [4], "index_topk": k},
            }
        )["memory"]["peak_bytes_by_feature"]["backward.CSA"]

    # One int32 index, FP32 score and FP32 score gradient per token.
    # The native selector keeps all slots even beyond the four completed keys.
    assert backward_peak(2) - backward_peak(1) == 3 * 16 * 4
    assert backward_peak(5) - backward_peak(4) == 3 * 16 * 4


def test_execution_work_counts_rebuild_once_and_rotations_for_each_replay():
    task = {
        "config": "deepseek_v3_2_smoke",
        "seq_len": 8,
        "global_batch_size": 3,
        "activation_checkpoint_mode": "selective",
    }
    report = analyze(task)
    c = report["compute"]
    # Both layers own their index, with four 16-wide heads and one key.
    rotation = 2 * 2 * 8 * (4 + 1) * 16**2
    qk = 2 * 2 * 36 * 4 * 24
    assert c["backward_qk_rebuild_per_rank_microbatch"] == qk
    for j in (0, 1):
        extra = c["execution_matrix_step_global_range"][j] - c["step_global_range"][j]
        assert extra == 3 * (qk + (2 + j) * rotation)
    vector = report["vector_operations"]
    assert vector["forward_per_rank_microbatch"]["softmax"] == 5 * 2 * 36 * 4
    assert vector["backward_per_rank_microbatch"]["rope"] == 3 * 2 * 8 * 5 * 8
    assert vector["step_global_range"][1] - vector["step_global_range"][0] == (
        3 * sum(vector["forward_per_rank_microbatch"].values())
    )


def test_v4_projection_backward_skips_detached_inputs_even_without_topk_truncation():
    task = {"config": "deepseek_v4_pro", "seq_len": 8, "model_overrides": {"n_layers": 1, "compress_ratios": [4]}}
    c = analyze(task)["compute"]
    # 8 input rows to the query, scalar head weights and two overlapping compressor projections.
    detached = 2 * 8 * (1536 * 8192 + 7168 * 64 + 2 * 7168 * 256)
    assert 2 * c["forward_per_rank_microbatch"] - c["backward_per_rank_microbatch_estimate"] == detached
