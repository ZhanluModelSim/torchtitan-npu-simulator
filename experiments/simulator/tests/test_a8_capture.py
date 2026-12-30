# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A8 full geometry and stable text capture on a single logical rank."""

from collections import Counter

import pytest
from torchtitan_simulator.config import SimulationConfig, build_meta_model, prepare_config
from torchtitan_simulator.configuration_metadata import describe_configuration
from torchtitan_simulator.runner import simulate

from torchtitan_npu.models.a8.model_a import DSA, KDA
from torchtitan_npu.models.omni100t import layers as omni_layers
from torchtitan_npu.models.omni100t.host_engram import OmniHostTable
from torchtitan_npu.models.system3 import model as system3_model


def test_a8_catalog_exposes_both_sizes_and_text_execution_limits():
    entries = {m["id"]: m for m in describe_configuration()["models"] if m["id"].startswith("a8_")}
    assert set(entries) == {"a8_100t_model_a", "a8_100t_model_a_tiny", "a8_20t_etd", "a8_20t_etd_tiny"}
    for entry in entries.values():
        assert entry["assignments"][-1] == {"path": ["num_mtp_modules"], "value": 0}
        assert any("EP > 1" in limit for limit in entry["limitations"])


def test_model_a_full_geometry_shares_one_table_across_four_injections():
    model = build_meta_model(prepare_config(SimulationConfig(config="a8_100t_model_a", seq_len=8192)))
    assert [type(layer.attn) for layer in model.layers] == [KDA, KDA, KDA, DSA] * 35
    assert [i for i, layer in enumerate(model.layers, 1) if layer.engram is not None] == [2, 36, 70, 105]
    assert model.engram_table.weight.shape == (38_400_000_000, 256)
    assert model.layers[3].attn.o_down.shape == (8, 8192, 128)
    assert model.layers[0].attn.q_proj.weight.shape == (19968, 10240)
    assert model.layers[0].ffn.w_gate.shape == (4096, 5120, 10240)
    assert model.layers[0].ffn.routing.top_k == 22 and len(model.layers[0].ffn.shared) == 2
    assert model.lm_head.weight is model.tok_embeddings.weight
    # Exact reference parameter count includes norms and private injection gates.
    assert sum(p.numel() for p in model.parameters()) == 100_280_188_462_440


def test_etd_full_geometry_keeps_physical_parameters_and_cross_stage_kv_slots():
    model = build_meta_model(prepare_config(SimulationConfig(config="a8_20t_etd", seq_len=8192)))
    g = model.config.geometry
    assert (g.encoder_layers, g.think_layers, g.decoder_layers, g.think_loops, g.mod_capacity) == (28, 40, 32, 2, 0.5)
    roles = [(layer.kv_group, layer.kv_role) for layer in model.layers if layer.kv_role]
    assert roles == [(group, role) for group in range(5) for role in ("kv", "reuse", "reindex", "reuse", "reuse")]
    assert [i for i, layer in enumerate(model.layers) if layer.ffn is None] == list(range(1, 100, 10))
    assert sum(isinstance(m, OmniHostTable) for m in model.modules()) == 30
    assert model.layers[0].ffn.w_gate.shape == (4096, 4096, 4096)
    assert model.layers[0].ffn.routing.top_k == 29
    assert model.lm_head.weight is model.tok_embeddings.weight
    assert sum(p.numel() for p in model.parameters()) == 20_732_203_155_864
    assert sum(p.numel() for p in model.parameters() if not p.requires_grad) == 32_768


@pytest.mark.parametrize("preset", ["a8_100t_model_a_tiny", "a8_20t_etd_tiny"])
@pytest.mark.parametrize("world", [1, 4], ids=["single", "tail-ep2-ac"])
def test_a8_tiny_trains_tied_vocabulary_and_sparse_rows(preset, world):
    shared, routed = omni_layers.gated_activation, system3_model.swiglu
    distributed = world > 1
    workload = simulate(
        SimulationConfig(
            config=preset,
            seq_len=17,
            world_size=world,
            logical_rank=world - 1,
            expert_parallel_degree=2 if distributed else 1,
            mixed_precision_param="bfloat16" if distributed else "float32",
            activation_checkpoint_mode="full" if distributed else "none",
            memory_offload_ac_saved_tensors=distributed,
            memory_offload_optimizer_states=distributed,
        )
    )
    assert omni_layers.gated_activation is shared
    assert system3_model.swiglu is routed
    ann = workload.iteration.schedule.annotations
    assert ann["capture_validation"]["graph_acyclic"] and ann["capture_validation"]["peak_storage_unique"]
    assert ann["batch_configuration"]["global_valid_tokens"] == 16 * world
    assert ann["model_configuration"]["num_mtp_layers"] == 0
    layouts = ann["parameter_layouts"]
    grads = ann["gradient_validation"]
    assert "lm_head.weight" not in layouts
    model_a = "100t" in preset
    assert grads["tok_embeddings.weight"]["local_shape"] == (512 // world, 64 if model_a else 128)
    assert "layers.0.ffn.w_gate" in grads
    rows = {name for name, item in layouts.items() if item["residency"] == "host"}
    assert len(rows) == (1 if model_a else 3)
    assert set(ann["dense_gradient_exemptions"]) == rows
    assert all(item["pending_consumed"] for item in ann["sparse_optimizer_validation"].values())
    memory = ann["memory_plan"]
    # Model A shares 3 orders x 2 heads x 64 rows. ETD has 3 separate
    # tables, each with 2 heads x 64 rows. Both have FP32 rows of width 16.
    assert memory.host_param_bytes == 3 * 2 * 64 * 16 * 4 // world
    assert memory.host_optimizer_state_bytes == 2 * memory.host_param_bytes

    nodes = [node for step in workload.step_templates.values() for node in step.nodes.values()]
    raw = Counter(node.annotations["raw_op_type"] for node in nodes)
    assert raw["virt.sparse_adam_update.default"] == len(rows)
    assert raw["aten._grouped_mm.default"] == (4 if model_a else 12) * 3 * (4 if distributed else 3)
    if distributed:
        assert raw["simulator.optimizer_h2d"] == raw["simulator.optimizer_d2h"] == 1
        assert layouts["tok_embeddings.weight"]["mesh_dim_names"] == ("fsdp",)
        assert any(n.attrs.get("collective_facts", {}).get("source") == "omni_vocab_balanced_lookup_v1" for n in nodes)
    if model_a:
        assert rows == {"engram_table.weight"}
        for projection in ("index_q", "index_k", "index_weight"):
            assert f"layers.3.attn.{projection}.weight" in grads
        # The two shared experts each see 17 tokens. Of the 34 top-2 assignments
        # per source, the last EP rank owns experts 4-7 and gets 16 from each source.
        activations = [n for n in nodes if n.annotations["raw_op_type"] == "virt.swiglu_clamp.default"]
        gradients = [n for n in nodes if n.annotations["raw_op_type"] == "virt.swiglu_clamp_backward.default"]
        routed_rows = 32 if distributed else 34
        expected = Counter({(17, 24): 8, (routed_rows, 24): 4})
        assert Counter(n.inputs[0].shape for n in gradients) == expected
        for kind in ("original_forward", "recompute"):
            shapes = Counter(n.inputs[0].shape for n in activations if n.annotations["execution_kind"] == kind)
            assert shapes == (expected if distributed or kind == "original_forward" else Counter())
        assert all(n.attrs["clamp_val"] is None for n in activations + gradients)
        # Only the three KDA short convolutions per attention layer keep a standalone SiLU.
        assert raw["aten.silu.default"] == 9 * (2 if distributed else 1)
        assert raw["virt.chunk_kda_grad.default"] == 3
        assert raw["virt.dsa_attention_grad.default"] == 1
        assert raw["virt.chunk_kda.default"] == (6 if distributed else 3)
        # Kimi K3 computes beta in FP32 and keeps the projections, short
        # convolutions, chunk recurrence and output normalization distinct.
        calls = 6 if distributed else 3
        dtype = "bfloat16" if distributed else "float32"
        chunks = [n for n in nodes if n.annotations["raw_op_type"] == "virt.chunk_kda.default"]
        for chunk in chunks:
            assert [t.dtype for t in chunk.inputs] == [dtype] * 4 + ["float32", dtype, dtype]
            assert chunk.inputs[0].shape == (1, 17, 8, 16)
            assert chunk.attrs["lower_bound"] is None
        assert raw["npu.npu_rms_norm.default"] == calls
        assert raw["npu.npu_rms_norm_backward.default"] == 3
        assert "layers.0.attn.o_norm.weight" in grads
        convs = [n for n in nodes if n.annotations["raw_op_type"] == "aten.convolution.default"]
        assert len(convs) == 3 * calls
        assert all(n.inputs[0].shape == (1, 128, 17) and n.inputs[0].dtype == dtype for n in convs)
    else:
        assert "mod_scorer.weight" not in grads and "mod_norm.weight" not in grads
        assert len([name for name in grads if name.endswith("ffn.w_gate")]) == 9
        # The 4/4/4 tiny stack executes 16 layers, reading the same writer
        # twice in Think and using a fresh index in the Decoder.
        assert raw["virt.isa_indexer_grad.default"] == 2
        assert raw["virt.isa_sparse_attention_grad.default"] == 4
        assert raw["virt.gdn2_chunked_backward.default"] == 12
        assert raw["virt.mhc_sinkhorn_backward.default"] == 32
        if distributed:
            copies = [n for n in nodes if "activation_transfer" in n.attrs]
            sizes = {r["layer"]: r["transfer_bytes"] for r in ann["memory_summary"]["activation_offload_by_layer"]}
            assert "layers.4" not in sizes
            # Only the second forward saves the shared index/KV inputs.
            # Its backward recomputes first, while the first saves just x.
            assert sizes["layers.4.call.0"] == 17 * 128 * 4
            assert sizes["layers.4.call.1"] > sizes["layers.4.call.0"]
            for node in copies:
                transfer = node.attrs["activation_transfer"]
                assert sizes[transfer["layer"]] == transfer["bytes"]
            for direction, calls in (("d2h", [0, 1]), ("h2d", [1, 0])):
                think = [
                    n.attrs["activation_transfer"]["layer"]
                    for n in sorted(copies, key=lambda n: n.seq_idx)
                    if n.annotations["module_path"] == "layers.4"
                    and n.attrs["activation_transfer"]["direction"] == direction
                ]
                assert think == [f"layers.4.call.{call}" for call in calls]


@pytest.mark.parametrize("preset", ["a8_100t_model_a_tiny", "a8_20t_etd_tiny"])
def test_shared_activation_resident_at_every_backward_read(preset):
    workload = simulate(SimulationConfig(config=preset, seq_len=16, memory_offload_ac_saved_tensors=True))
    memory = workload.iteration.schedule.annotations["memory_plan"]
    # One Engram output feeds two injections. ETD's index and KV are read
    # across stages. The last saved slot released may be the last to read.
    windows = {}
    for span in memory.activation_buffer_lifetimes:
        windows.setdefault(span.storage_key, []).append((span.birth_seq, span.death_seq))
    shared = set()
    for lifetime in memory.tensor_lifetimes:
        if lifetime.storage_key not in windows:
            continue
        reads = [
            seq
            for seq, phase in zip(lifetime.consumer_seqs, lifetime.consumer_phases, strict=True)
            if phase == "backward"
        ]
        if len(reads) > 1:
            shared.add(lifetime.storage_key)
        for seq in reads:
            assert any(start <= seq <= end for start, end in windows[lifetime.storage_key])
    assert shared


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"num_mtp_modules": 1}, "no MTP"),
        ({"seq_len": 129}, "seq_len"),
        ({"world_size": 2}, "EP > 1"),
        ({"world_size": 3, "expert_parallel_degree": 3}, "divide the expert count"),
        ({"world_size": 2, "context_parallel_degree": 2, "seq_len": 17, "expert_parallel_degree": 2}, "divisible"),
        ({"world_size": 8, "tensor_parallel_degree": 8, "expert_parallel_degree": 2}, "attention head"),
        ({"enable_quantized_training": True, "quantization_recipe": "W4A8_MXFP"}, "all_mxfp8"),
    ],
    ids=["mtp", "sequence", "no-ep", "uneven-ep", "uneven-sequence", "tp-heads", "quantized"],
)
def test_model_a_preflight_rejects_unsupported_capture(options, reason):
    with pytest.raises(ValueError, match=reason):
        prepare_config(SimulationConfig(config="a8_100t_model_a_tiny", **options))


@pytest.mark.parametrize("preset", ["a8_100t_model_a_tiny", "a8_20t_etd_tiny"])
@pytest.mark.parametrize(("tp", "cp"), [(1, 2), (2, 1), (2, 2)], ids=["cp", "tp", "tp-cp"])
def test_sequence_parallel_capture_owns_heads_and_local_moe_tokens(preset, tp, cp):
    # Two data ranks, with a full document per data rank. TP is the inner
    # sequence axis. Use the last shard to exercise both the halo and the label tail.
    degree = tp * cp
    world = degree * 2
    rank = world - 1
    combined = tp > 1 and cp > 1
    workload = simulate(
        SimulationConfig(
            config=preset,
            seq_len=32,
            world_size=world,
            logical_rank=rank,
            tensor_parallel_degree=tp,
            context_parallel_degree=cp,
            expert_parallel_degree=4 if combined else 2,
            mixed_precision_param="bfloat16",
            activation_checkpoint_mode="full" if combined else "none",
            memory_offload_ac_saved_tensors=combined,
            memory_offload_optimizer_states=combined,
        )
    )
    ann = workload.iteration.schedule.annotations
    assert ann["batch_configuration"]["global_batch_size"] == 2
    assert ann["batch_configuration"]["global_valid_tokens"] == 62
    assert ann["model_configuration"]["local_sequence_length"] == 32 // degree
    assert ann["model_configuration"]["ngram_prefix_length"] == 3
    assert ann["capture_validation"]["graph_acyclic"] and ann["capture_validation"]["peak_storage_unique"]
    assert ann["memory_plan"].host_param_bytes == 3 * 2 * 64 * 16 * 4 // world
    assert all(v["pending_consumed"] for v in ann["sparse_optimizer_validation"].values())
    model_a = "100t" in preset
    hidden = 64 if model_a else 128
    layouts = ann["parameter_layouts"]
    head = "layers.0.attn.q_proj.weight" if model_a else "layers.0.attention.q_proj.weight"
    assert layouts[head]["mesh_shape"] == (2 * cp,)
    assert layouts[head]["local_shape"] == (128 // world, hidden)
    assert layouts["layers.0.ffn.router.weight"]["mesh_shape"] == (world,)
    assert layouts["tok_embeddings.weight"]["local_shape"] == (512 // world, hidden)
    assert head in ann["gradient_validation"]
    assert "layers.0.ffn.w_gate" in ann["gradient_validation"]
    nodes = [n for step in workload.step_templates.values() for n in step.nodes.values()]

    def ops(raw):
        return [n for n in nodes if n.annotations["raw_op_type"] == raw]

    kernel = "virt.chunk_kda.default" if model_a else "virt.gdn2_chunked.default"
    expected = (1, 32, (8 if model_a else 4) // degree, 16 if model_a else 8)
    assert len(ops(kernel)) == (3 if model_a else 12) * (2 if combined else 1)
    assert all(n.inputs[0].shape == expected for n in ops(kernel))
    assert ops("aten._grouped_mm.default")[0].inputs[0].shape[0] == (32 // degree) * 2

    def groups(primitive):
        return {
            tuple(n.attrs["collective_facts"]["ordered_group"])
            for n in ops("_c10d_functional." + primitive + ".default")
            if "collective_facts" in n.attrs
        }

    # WORLD carries the shared FSDP weights, even when TP groups are
    # present. A TP fallback here would silently truncate the rank list.
    reductions = [e for e in ann["communication_events"] if e["gradient_reduction"]]
    assert any(e["comm_primitive"] == "reduce_scatter" and e["comm_ranks"] == [list(range(world))] for e in reductions)
    assert all(e["world_size"] == len(e["comm_ranks"][0]) for e in reductions)
    assert all(e["comm_dim"] != "tp" for e in reductions)
    if tp > 1:
        assert (rank - 1, rank) in groups("all_gather_into_tensor")
        assert (rank - 1, rank) in groups("reduce_scatter_tensor")
    if cp > 1:
        assert (rank - tp, rank) in groups("all_to_all_single")
        # With TP1, CP2 and EP2 have identical membership. Identify the
        # attention exchanges by producer and check their actual ranks.
        exchanges = [
            n
            for n in ops("_c10d_functional.all_to_all_single.default")
            if n.attrs["collective_facts"]["source"] == "a8_ulysses_equal_blocks_v1"
        ]
        assert {n.annotations["phase"] for n in exchanges} == {"forward", "backward"}
        for n in exchanges:
            facts = n.attrs["collective_facts"]
            assert tuple(facts["ordered_group"]) == (rank - tp, rank)
            assert facts["tensor_contract"]["uniform_across_ranks"]
            assert facts["send_rows"] == facts["recv_rows"]
            assert all(tuple(row) == (n.inputs[0].shape[0] // cp,) * cp for row in facts["send_rows"])
    if combined:
        assert len([n for n in nodes if "activation_transfer" in n.attrs]) == (8 if model_a else 32)


def test_tp_can_share_world_with_sharded_vocab_without_reclassifying_weight_gradients():
    workload = simulate(
        SimulationConfig(
            config="a8_100t_model_a_tiny",
            seq_len=32,
            world_size=4,
            logical_rank=3,
            tensor_parallel_degree=4,
            expert_parallel_degree=2,
        )
    )
    events = workload.iteration.schedule.annotations["communication_events"]
    gathers = [e for e in events if e["comm_primitive"] == "allgather" and e["world_size"] == 4]
    assert any(e["comm_dim"] == "fsdp" and not e["fsdp_group_id"] for e in gathers)
    assert any(e["comm_dim"] == "tp" for e in gathers)
    reductions = [e for e in events if e["comm_primitive"] == "reduce_scatter" and e["world_size"] == 4]
    assert any(e["comm_dim"] == "tp" and not e["gradient_reduction"] for e in reductions)
    assert any(e["comm_dim"] == "fsdp" and e["gradient_reduction"] and not e["fsdp_group_id"] for e in reductions)


@pytest.mark.parametrize("preset", ["a8_100t_model_a_tiny", "a8_20t_etd_tiny"])
def test_mxfp8_after_tp_and_recurrent_pipeline_order(preset):
    workload = simulate(
        SimulationConfig(
            config=preset,
            seq_len=64,
            world_size=8,
            tensor_parallel_degree=2,
            context_parallel_degree=2,
            expert_parallel_degree=4,
            mixed_precision_param="bfloat16",
            activation_checkpoint_mode="full",
            enable_quantized_training=True,
        )
    )
    ann = workload.iteration.schedule.annotations
    model_a = "100t" in preset
    selected = set(ann["quantization_configuration"]["quantized_parameters"])
    assert "layers.0.ffn.w_gate" in selected
    assert all("router" not in name and "lm_head" not in name for name in selected)
    assert "layers.0.ffn.w_gate" in ann["gradient_validation"]
    stages = ann["pipeline_stages"]
    assert len(stages) == 4 and stages[0][0] == "tok_embeddings"
    assert stages[-1][-2:] == ("final_norm", "logits_loss")
    if not model_a:
        assert stages[1] == ("mod_norm", "mod_scorer", "layers.4", "layers.5", "layers.6", "layers.7") * 2
    nodes = [n for step in workload.step_templates.values() for n in step.nodes.values()]
    grouped = [n for n in nodes if n.annotations["raw_op_type"] == "npu.npu_grouped_matmul.default"]
    count = 12 if model_a else 36
    assert len(grouped) == 4 * count
    assert sum(n.annotations["phase"] == "forward" for n in grouped) == count
    assert any(n.annotations["raw_op_type"] == "npu.npu_quant_matmul.default" for n in nodes)
    assert any(t.dtype == "float8_e4m3fn" for node in nodes for t in node.outputs)
