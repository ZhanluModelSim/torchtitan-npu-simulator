# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Independent byte counts for the distributed static estimator."""

import pytest
from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.static_analysis import analyze


def sent(report, op):
    return report["communication"]["by_operation"][op]["send_bytes_per_rank_range"]


def test_data_parallel_shards_weights_once_and_syncs_per_backward():
    task = {"config": "deepseek_v3_2_smoke", "seq_len": 16, "global_batch_size": 8}
    single = analyze(task)
    assert single["communication"]["by_operation"] == {}
    assert single["communication"]["step_send_bytes_global_range"] == [0, 0]
    hybrid = analyze(
        {
            **task,
            "world_size": 4,
            "data_parallel_replicate_degree": 2,
            "mixed_precision_reduce": "float32",
        }
    )
    assert hybrid["gradient_accumulation"] == 2
    assert hybrid["compute"]["step_global_range"] == single["compute"]["step_global_range"]
    assert hybrid["compute"]["step_per_rank_range"][0] * 4 == single["compute"]["step_global_range"][0]
    # Two GA rounds. Shard two ways. Keep the final norm and head through backward.
    params, head = 375_264, 64 * 2048 + 64
    assert hybrid["memory"]["resident_parameter_bytes"] == params * 4 // 2
    assert "expert_fsdp.all_gather" not in hybrid["communication"]["by_operation"]
    ag = sent(hybrid, "fsdp.all_gather")[0]
    rs = sent(hybrid, "fsdp.reduce_scatter")[0]
    assert ag == (2 * params - head) * 2 // 2 * 2
    assert sent(hybrid, "fsdp.head_regather") == [head * 2 // 2 * 2] * 2
    assert rs == params * 4 // 2 * 2
    assert sent(hybrid, "dp.all_reduce") == [params // 2 * 4 * 2] * 2


def test_ep_overlay_and_checkpoint_replay():
    task = {
        "config": "deepseek_v3_2_smoke",
        "seq_len": 16,
        "world_size": 8,
        "expert_parallel_degree": 4,
        "global_batch_size": 16,
        "activation_checkpoint_mode": "selective",
    }
    r = analyze(task)
    assert r["parallelism"]["expert_fsdp"] == 2
    assert r["gradient_accumulation"] == 2
    # One MoE layer, two active experts per row. Dispatch and combine, then their gradients.
    one_exchange = 16 * 2 * 64 * 2 * 3 // 4
    assert sent(r, "ep.all_to_all") == [one_exchange * 4 * 2, one_exchange * 6 * 2]
    assert sent(r, "ep.token_counts") == [8 * 8 * 3 // 4 * count for count in (2, 4)]
    assert sent(r, "ep.router_scores") == [16 * 2 * 4 * 3 // 4 * count for count in (4, 6)]
    one_expert = 3 * 64 * 32
    assert sent(r, "expert_fsdp.all_gather") == [2 * one_expert * 2 // 2 * 2 * 2] * 2
    assert sent(r, "expert_fsdp.reduce_scatter") == [2 * one_expert * 2 // 2 * 2] * 2
    assert r["memory"]["resident_parameter_bytes"] == 375_264 * 4 // 8


def test_tp_preserves_replicated_projections_and_splits_heads():
    cfg = {"config": "deepseek_v3_2_smoke", "seq_len": 16, "world_size": 2, "tensor_parallel_degree": 2}
    r = analyze(cfg)
    assert r["global_batch_size"] == 1
    assert r["q_shape_bshd_per_rank"] == [1, 16, 2, 24]
    parts = r["compute"]["forward_components_per_rank_microbatch"]
    replicated = 64 * (32 + 24)
    assert parts["attention_projections"] == 2 * 16 * 2 * (replicated + (32 * 96 + 64 * 64) // 2)
    assert parts["attention_qk_pv"] == 2 * 2 * sum(range(1, 17)) * 2 * (24 + 16)
    assert parts["indexer_projections"] == 2 * 16 * 2 * (32 * 64 // 2 + 64 * (16 + 4))
    assert parts["lm_head"] == 2 * 16 * 64 * 2048 // 2
    assert sent(r, "tp.index_all_gather") == [2 * 16 * 4 * 16 * 2 // 2] * 2
    # Replicas include Q/KV low-rank projections, index K and per-head weights,
    # the norms, and the router. Index Q is sharded on TP.
    replicated_per_layer = 64 * (32 + 24 + 16 + 4) + 32 + 16 + 2 * 16 + 2 * 64
    assert sent(r, "tp.replicated_all_reduce") == [(2 * replicated_per_layer + 64 * 8 + 64) * 2] * 2
    assert "tp.index_reduce_scatter" not in r["communication"]["by_operation"]
    hidden = 16 * 64 * 2 // 2
    # Embedding and head, four decoder inputs, five outputs including both expert paths.
    assert sent(r, "tp.all_gather") == [hidden * (2 + 4 + 5)] * 2
    assert sent(r, "tp.reduce_scatter") == [hidden * (2 + 5 + 4)] * 2


def test_cp_uses_global_positions_and_gathers_index_key_only_at_source():
    task = {
        "config": "glm5_2_smoke",
        "seq_len": 8,
        "model_overrides": {"n_layers": 2, "index_topk": 5, "index_share_pattern": [1, 0]},
    }
    r = analyze({**task, "world_size": 2, "context_parallel_degree": 2, "logical_rank": 1})
    assert r["attention_pairs_per_rank_before_heads"] == 2 * sum(min(i, 5) for i in range(5, 9))
    assert r["indexer_pairs_per_rank_before_heads"] == sum(range(5, 9))
    assert r["compute"]["step_global_range"] == analyze(task)["compute"]["step_global_range"]
    assert r["compute"]["step_max_rank"] == 1
    assert r["parallelism"]["fsdp"] == 2
    assert sent(r, "cp.all_gather") == sent(r, "cp.reduce_scatter") == [4 * (24 * 2 + 16) * 2] * 2


def test_pp_shared_selection_moves_forward_without_index_gradients():
    task = {
        "config": "glm5_2_smoke",
        "seq_len": 8,
        "global_batch_size": 3,
        "model_overrides": {"n_layers": 2, "index_topk": 5, "index_share_pattern": [1, 0]},
    }
    layout = {**task, "world_size": 2, "pipeline_parallel_degree": 2}
    first, last = analyze(layout), analyze({**layout, "logical_rank": 1})
    assert (
        first["compute"]["step_global_range"]
        == last["compute"]["step_global_range"]
        == analyze(task)["compute"]["step_global_range"]
    )
    assert "lm_head" not in first["compute"]["forward_components_per_rank_microbatch"]
    assert "lm_head" in last["compute"]["forward_components_per_rank_microbatch"]
    assert first["memory"]["live_microbatches"] == 2
    assert last["memory"]["live_microbatches"] == 1
    assert sent(first, "pp.activations") == [3 * 8 * (64 * 2 + 5 * 4)] * 2
    assert sent(last, "pp.gradients") == [3 * 8 * 64 * 2] * 2
    assert first["communication"]["step_send_bytes_global_range"] == [3 * 8 * (2 * 64 * 2 + 5 * 4)] * 2
    assert (
        sum(x["memory"]["resident_parameter_bytes"] for x in (first, last))
        == analyze(task)["memory"]["resident_parameter_bytes"]
    )
    with pytest.raises(ValueError, match="PP is deferred"):
        SimulationConfig(world_size=2, pipeline_parallel_degree=2).validate()


def test_v4_compression_overlap_and_window_replay_are_directional():
    task = {"config": "deepseek_v4_pro", "seq_len": 256, "model_overrides": {"n_layers": 1, "compress_ratios": [4]}}
    r = analyze({**task, "world_size": 2, "context_parallel_degree": 2})
    # One extra four-token slab through KV and index compressors, both overlapping.
    main = 2 * 4 * 2 * 7168 * (2 * 512)
    detached = 2 * 4 * 2 * 7168 * (2 * 128)
    assert (
        r["compute"]["step_global_range"][0] - analyze(task)["compute"]["step_global_range"][0]
        == 3 * main + 2 * detached
    )
    assert sent(r, "cp.compressor") == [2 * 4 * 7168 * 2] * 2
    assert r["communication"]["by_operation"]["cp.compressor"]["receive_bytes_per_rank_range"] == [4 * 7168 * 2] * 2
    full = analyze({**task, "world_size": 2, "context_parallel_degree": 2, "activation_checkpoint_mode": "full"})
    window = full["communication"]["by_operation"]["cp.window"]
    assert window["send_bytes_per_rank_range"] == [2 * 127 * 512 * 2] * 2
    assert window["receive_bytes_per_rank_range"] == [127 * 512 * 2] * 2


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"world_size": 4, "pipeline_parallel_degree": 3}, "divide world_size"),
        ({"world_size": 2, "pipeline_parallel_degree": 2, "logical_rank": 2}, "logical_rank"),
        ({"world_size": 4, "tensor_parallel_degree": 2, "context_parallel_degree": 2, "seq_len": 18}, "CP \\* TP"),
        ({"world_size": 2, "context_parallel_degree": 2, "local_batch_size": 2}, "local_batch_size"),
        (
            {"config": "deepseek_v4_1_flash_text", "world_size": 2, "tensor_parallel_degree": 2},
            "tensor_parallel_degree=1",
        ),
    ],
)
def test_invalid_static_mesh(values, message):
    with pytest.raises(ValueError, match=message):
        analyze(values)


def test_default_pipeline_holds_gathered_units_and_reduces_after_schedule():
    task = {
        "config": "glm5_2_smoke",
        "seq_len": 8,
        "global_batch_size": 6,
        "model_overrides": {"n_layers": 2, "index_topk": 5, "index_share_pattern": [1, 0]},
        "world_size": 4,
        "pipeline_parallel_degree": 2,
        "mixed_precision_reduce": None,
    }
    r = analyze(task)
    # Embedding + one dense GLM layer including the full indexer.
    dense = 64 * 2048 + 3 * 64 * 128 + 64 * 32 + 32 * 96 + 64 * 24 + 64 * 64
    dense += 2 * 64 * 16 + 32 * 64 + 64 * 20 + 32 + 16 + 2 * 16 + 2 * 64
    assert r["gradient_accumulation"] == 3
    assert r["memory"]["gathered_bytes_held_after_forward"] == dense * 2
    assert sent(r, "fsdp.all_gather") == [dense * 2 // 2] * 2
    assert sent(r, "fsdp.reduce_scatter") == [dense * 4 // 2] * 2


@pytest.mark.parametrize(
    ("preset", "tp"),
    [
        ("deepseek_v4_pro", 2),
        ("deepseek_v4_1_flash_text", 1),
        ("deepseek_v3_2_full", 2),
        ("glm5_2_full", 2),
    ],
)
def test_native_distributed_models_and_global_conservation(preset, tp):
    args = {
        "config": preset,
        "world_size": 32,
        "seq_len": 4096,
        "global_batch_size": 32,
        "tensor_parallel_degree": tp,
        "context_parallel_degree": 2,
        "expert_parallel_degree": 4,
        "pipeline_parallel_degree": 2,
        "logical_rank": 31,
        "activation_checkpoint_mode": "selective",
    }
    r = analyze(args, source="meta")
    if tp == 2:
        assert r == analyze(args, source="config")
    p = r["parallelism"]
    assert (p["pp_rank"], p["cp_rank"], p["dp"], p["fsdp"], p["expert_fsdp"]) == (1, 1, 8 // tp, 16 // tp, 4)
    assert r["gradient_accumulation"] == 4 * tp
    assert sum(group["rank_count"] for group in p["rank_groups"]) == 32
    c = r["communication"]
    mem = r["memory"]
    assert sum(mem["peak_components_bytes"].values()) == max(mem["peak_bytes_by_feature"].values())
    assert max(mem["peak_bytes_by_feature"].values()) == mem["peak_bytes_per_rank"]
    for end in (0, 1):
        totals = sum(group["step_flops_range"][end] * group["rank_count"] for group in p["rank_groups"])
        assert totals == r["compute"]["step_global_range"][end]
        assert c["step_send_bytes_global_range"][end] == c["step_receive_bytes_global_range"][end]
        assert c["step_send_bytes_global_range"][end] == sum(
            op["send_bytes_global_range"][end] for op in c["by_operation"].values()
        )
        assert r["memory"]["max_peak_bytes_range"][end] == max(
            group["peak_bytes_range"][end] for group in p["rank_groups"]
        )
    assert c["step_send_bytes_per_rank_range"][0] < c["step_send_bytes_per_rank_range"][1]


def test_v41_cp_uses_four_sources_and_pp_forwards_reused_state(monkeypatch):
    monkeypatch.delenv("TORCHTITAN_ENGRAM_TABLE_ROWS", raising=False)
    args = {"config": "deepseek_v4_1_debugmodel_text", "world_size": 2, "seq_len": 128, "context_parallel_degree": 2}
    r = analyze(args)
    # Three ratio-2 sources, one ratio-1. Reindex and Reuse never gather keys.
    assert sent(r, "cp.all_gather") == [(3 * 32 + 64) * (64 + 32) * 2] * 2
    assert sent(r, "cp.reduce_scatter") == sent(r, "cp.all_gather")
    assert "dp.engram_all_gather" in r["communication"]["by_operation"]
    # A cut at 27 crosses KV from 20 and selected scores/indices from 24.
    pp = analyze({**args, "world_size": 6, "pipeline_parallel_degree": 3, "logical_rank": 2})
    hidden = 64 * 512 * 4 * 2
    mix = 64 * 4 * 4
    keys = 128 * (64 + 32) * 2
    selection = 64 * 32 * 4
    assert sent(pp, "pp.activations") == [hidden + mix + keys + selection * 2] * 2
    assert (
        pp["communication"]["by_operation"]["pp.gradients"]["receive_bytes_per_rank_range"]
        == [hidden + mix + keys + selection] * 2
    )


def test_fsdp_pads_each_projection_and_switches_expert_shard_axis():
    r = analyze({"config": "deepseek_v3_2_smoke", "world_size": 32, "seq_len": 16}, source="meta")
    # Dense rows to pad per layer: KV (24), index K (16), index scores (4).
    # KV norm and both index norm vectors have 16 entries. One 8-row router.
    # The eight routed experts shard their inner matrix axis (32 or 64), with no padding.
    extra = 2 * ((8 + 16 + 28) * 64 + 3 * 16) + 24 * 64
    group = r["communication"]["fsdp_groups"]["dense"]
    assert group["logical_elements"] == 375_264
    assert group["padded_elements"] == 375_264 + extra
    assert sent(r, "fsdp.reduce_scatter") == [(375_264 + extra) * 2 * 31 // 32] * 2
    assert r["memory"]["fsdp_parameter_padding_bytes"] == extra // 32 * 4


def test_v4_fp32_gather_overrides_apply_to_padded_rows_only():
    cfg = {
        "config": "deepseek_v4_pro",
        "seq_len": 128,
        "world_size": 8,
        "model_overrides": {"n_layers": 1, "compress_ratios": [4]},
    }
    r = analyze(cfg, source="meta")
    group = r["communication"]["fsdp_groups"]["dense"]
    # Two mHC pre modules, final mHC, router, two APE tensors, sink.
    pre = 2 * (24 * 28672 + 24 + 8)
    head = 8 * 28672 + 8 + 8
    extra = 2 * (pre + head + 384 * 7168 + 8 * (1024 + 256) + 128)
    assert group["fp32_extra_bytes_per_gather"] == extra
    assert sent(r, "fsdp.all_gather") == [(group["padded_elements"] * 2 + extra) * 7 // 8 * 2] * 2
    fp32 = analyze({**cfg, "mixed_precision_param": "float32"}, source="meta")
    assert fp32["communication"]["fsdp_groups"]["dense"]["fp32_extra_bytes_per_gather"] == 0


def test_engram_unique_rows_scale_payload_but_not_split_counts():
    cfg = {"config": "deepseek_v4_1_debugmodel_text", "world_size": 8, "expert_parallel_degree": 4, "seq_len": 128}
    full = analyze(cfg)
    half = analyze(cfg, engram_unique_fraction=0.5)
    # One exchange of four int64 split counts on each of two layers, self excluded.
    assert 2 * sent(half, "ep.engram")[0] - sent(full, "ep.engram")[0] == 2 * 3 * 8
    assert 2 * sent(half, "dp.engram_all_gather")[0] == sent(full, "dp.engram_all_gather")[0]
    low, high = half["communication"]["engram_send_bytes_per_rank_bounds"]
    assert low < sent(half, "ep.engram")[0] + sent(half, "dp.engram_all_gather")[0] < high
    assert high == sent(full, "ep.engram")[0] + sent(full, "dp.engram_all_gather")[0]
    with pytest.raises(ValueError, match="unique_fraction"):
        analyze(cfg, engram_unique_fraction=0)
