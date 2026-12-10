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
    assert compute["step_global_range"][0] == 3 * compute["forward_per_rank_microbatch"] * 64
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
