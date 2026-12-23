# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import pytest
from torchtitan_simulator.config import SimulationConfig, build_meta_model, prepare_config
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.runtime import meta_runtime

if TYPE_CHECKING:
    from torchtitan_simulator.ir.workload_graph import WorkloadGraph
    from torchtitan_simulator.memory.records import RawMemoryEvent


@dataclass(frozen=True)
class Geometry:
    vocab: int
    hidden: int
    layers: int
    dense_layers: int
    heads: int
    query_rank: int
    kv_rank: int
    nope: int
    rope: int
    value: int
    index_heads: int
    index_dim: int
    index_topk: int
    dense_ffn: int
    expert_ffn: int
    routed_experts: int


SMOKE = Geometry(
    vocab=2048,
    hidden=64,
    layers=2,
    dense_layers=1,
    heads=4,
    query_rank=32,
    kv_rank=16,
    nope=16,
    rope=8,
    value=16,
    index_heads=4,
    index_dim=16,
    index_topk=16,
    dense_ffn=128,
    expert_ffn=32,
    routed_experts=8,
)
# Published DeepSeek-V3.2 config at a7e62ac04ecb2c0a54d736dc46601c5606cf10a6, main trunk only.
FULL = Geometry(
    vocab=129280,
    hidden=7168,
    layers=61,
    dense_layers=3,
    heads=128,
    query_rank=1536,
    kv_rank=512,
    nope=128,
    rope=64,
    value=128,
    index_heads=64,
    index_dim=128,
    index_topk=2048,
    dense_ffn=18432,
    expert_ffn=2048,
    routed_experts=256,
)


def _parameter_shapes(geometry: Geometry) -> dict[str, tuple[int, ...]]:
    g = geometry
    shapes = {
        "tok_embeddings.weight": (g.vocab, g.hidden),
        "lm_head.weight": (g.vocab, g.hidden),
        "norm.weight": (g.hidden,),
    }
    # MLA absorbs the checkpoint's KV up-projection as two per-head matrices.
    # Linear parameter layouts are [out, in]; routed expert matrices add an expert axis.
    common = {
        "attention_norm.weight": (g.hidden,),
        "ffn_norm.weight": (g.hidden,),
        "attention.wq_a.weight": (g.query_rank, g.hidden),
        "attention.q_norm.weight": (g.query_rank,),
        "attention.wq_b.weight": (g.heads * (g.nope + g.rope), g.query_rank),
        "attention.wkv_a.weight": (g.kv_rank + g.rope, g.hidden),
        "attention.kv_norm.weight": (g.kv_rank,),
        "attention.w_uk.weight": (g.heads * g.kv_rank, g.nope),
        "attention.w_uv.weight": (g.heads * g.value, g.kv_rank),
        "attention.wo.weight": (g.hidden, g.heads * g.value),
        "attention.indexer.wq_b.weight": (g.index_heads * g.index_dim, g.query_rank),
        "attention.indexer.wk.weight": (g.index_dim, g.hidden),
        "attention.indexer.k_norm.weight": (g.index_dim,),
        "attention.indexer.k_norm.bias": (g.index_dim,),
        "attention.indexer.weights_proj.weight": (g.index_heads, g.hidden),
    }
    for layer in range(g.layers):
        prefix = f"layers.{layer}."
        shapes.update({prefix + name: shape for name, shape in common.items()})
        if layer < g.dense_layers:
            ffn, hidden = "feed_forward", g.dense_ffn
        else:
            ffn, hidden = "moe.shared_experts", g.expert_ffn
            experts = prefix + "moe.routed_experts.inner_experts"
            shapes.update(
                {
                    prefix + "moe.router.gate.weight": (g.routed_experts, g.hidden),
                    experts + ".w1_EFD": (g.routed_experts, hidden, g.hidden),
                    experts + ".w2_EDF": (g.routed_experts, g.hidden, hidden),
                    experts + ".w3_EFD": (g.routed_experts, hidden, g.hidden),
                }
            )
        shapes.update(
            {
                prefix + ffn + ".w1.weight": (hidden, g.hidden),
                prefix + ffn + ".w2.weight": (g.hidden, hidden),
                prefix + ffn + ".w3.weight": (hidden, g.hidden),
            }
        )
    return shapes


def test_dsv32_full_meta_model_matches_official_main_trunk():
    prepared = prepare_config(SimulationConfig(config="deepseek_v3_2_full", seq_len=4096))
    config = prepared.trainer.model_spec.model
    assert not config.mtp_layers
    for layer in config.layers:
        attention = layer.attention
        assert attention.n_heads == FULL.heads
        assert attention.indexer.index_n_heads == FULL.index_heads
        assert attention.inner_attention.index_topk == FULL.index_topk
        assert attention.rope.scaling == "yarn"
        assert attention.rope.rope_factor == 40
        assert attention.rope.original_seq_len == 4096
        assert layer.attention_norm.eps == layer.ffn_norm.eps == 1e-6
        if layer.moe is not None:
            router = layer.moe.router
            assert (router.top_k, router.num_expert_groups, router.num_limited_groups) == (8, 8, 4)
            assert (router.score_func, router.route_norm, router.route_scale) == ("sigmoid", True, 2.5)
    with meta_runtime() as runtime:
        runtime.configure_model(prepared)
        model = build_meta_model(prepared)
    parameters = dict(model.named_parameters())
    assert {name: tuple(parameter.shape) for name, parameter in parameters.items()} == _parameter_shapes(FULL)
    assert all(parameter.device.type == "meta" for parameter in parameters.values())
    assert sum(parameter.numel() for parameter in parameters.values()) == 671_877_929_216


def _assert_sparse_graph(workload: WorkloadGraph, geometry: Geometry, *, seq_len: int) -> None:
    indexer = "npu.npu_lightning_indexer.default"
    attention = "npu.npu_sparse_flash_attention.default"
    attention_grad = "npu.npu_sparse_flash_attention_grad.default"
    indexer_grad = "npu.npu_sparse_lightning_indexer_grad_kl_loss.default"
    operators = {indexer, attention, attention_grad, indexer_grad}
    # A single causal document contributes one capped prefix per query.
    selected_pairs = sum(min(query + 1, geometry.index_topk) for query in range(seq_len))

    memory = workload.iteration.schedule.annotations["memory_plan"]
    events: dict[tuple[str, str], RawMemoryEvent] = {}
    for event in memory.raw_events:
        if event.raw_op_type in operators:
            layer = ".".join(event.module_path.split(".")[:2])
            identity = (layer, event.raw_op_type)
            assert identity not in events
            events[identity] = event
    assert len(events) == geometry.layers * len(operators)

    delivered = {
        node.op_id: node
        for template in workload.step_templates.values()
        for node in template.nodes.values()
        if node.annotations["raw_op_type"] in operators
    }
    assert set(delivered) == {event.op_id for event in events.values()}
    for layer in range(geometry.layers):
        prefix = f"layers.{layer}"
        selection, forward, backward, auxiliary = (
            events[prefix, operator] for operator in (indexer, attention, attention_grad, indexer_grad)
        )
        for event in (selection, forward, backward, auxiliary):
            attrs = dict(delivered[event.op_id].attrs["attention_geometry"])
            assert attrs["query_lens"] == attrs["kv_lens"] == (seq_len,)
            assert attrs["effective_qk_pairs"] == selected_pairs
            assert attrs["dense_qk_pairs"] == seq_len**2
        indices = selection.outputs[0]
        assert (indices.shape, indices.dtype) == ((seq_len, 1, geometry.index_topk), "int32")
        assert selection.inputs[0].shape == (seq_len, geometry.index_heads, geometry.index_dim)
        assert forward.outputs[0].shape == (seq_len, geometry.heads, geometry.kv_rank)
        assert forward.inputs[1].storage_key == forward.inputs[2].storage_key
        assert selection.op_id in delivered[forward.op_id].predecessors
        for event in (forward, backward, auxiliary):
            assert indices.storage_key in {ref.storage_key for ref in event.inputs}
        out, softmax_max, softmax_sum = forward.outputs
        assert {out.storage_key, softmax_max.storage_key, softmax_sum.storage_key} <= {
            ref.storage_key for ref in backward.inputs
        }
        assert {softmax_max.storage_key, softmax_sum.storage_key} <= {ref.storage_key for ref in auxiliary.inputs}


def _assert_delivery(workload: WorkloadGraph, geometry: Geometry, *, seq_len: int, shards: int) -> None:
    annotations = workload.iteration.schedule.annotations
    configuration = annotations["model_configuration"]
    assert (configuration["dim"], configuration["vocab_size"]) == (geometry.hidden, geometry.vocab)
    assert (configuration["num_layers"], configuration["num_mtp_layers"]) == (geometry.layers, 0)

    shapes = _parameter_shapes(geometry)
    layouts, gradients = annotations["parameter_layouts"], annotations["gradient_validation"]
    assert set(layouts) == set(gradients) == set(shapes)
    assert annotations["dense_gradient_exemptions"] == []
    expected_param_by_layer: Counter[str] = Counter()
    expected_state_by_layer: Counter[str] = Counter()
    for name, shape in shapes.items():
        # The tested layouts shard dimension zero. In the full case EP shards
        # experts over eight owners, and FSDP shards the other weights over eight ranks.
        local_shape = (shape[0] // shards, *shape[1:])
        layout, gradient = layouts[name], gradients[name]
        size = 4 * prod(local_shape)
        assert layout["original_shape"] == gradient["shape"] == shape, name
        assert layout["local_shape"] == gradient["local_shape"] == local_shape, name
        assert layout["dtype"] == gradient["dtype"] == "torch.float32", name
        assert layout["storage_bytes"] == size, name
        assert layout["placements"] == gradient["placements"], name
        parts = name.split(".")
        layer = ".".join(parts[:2]) if parts[0] == "layers" else parts[0]
        expected_param_by_layer[layer] += size
        expected_state_by_layer[layer] += 2 * size + 4  # AdamW: two FP32 moments and one FP32 step.

    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    _assert_sparse_graph(workload, geometry, seq_len=seq_len)
    updated = Counter(name for node in nodes for name in node.annotations.get("optimizer_updated_parameter_names", []))
    assert updated == Counter(shapes.keys())

    memory = annotations["memory_plan"]
    summary = annotations["memory_summary"]
    assert memory.to_summary_dict() == summary
    assert summary["persistent_param_bytes_by_layer"] == dict(expected_param_by_layer)
    assert summary["optimizer_state_bytes_by_layer"] == dict(expected_state_by_layer)
    assert summary["persistent_param_bytes"] == sum(expected_param_by_layer.values())
    assert summary["optimizer_state_bytes"] == sum(expected_state_by_layer.values())
    assert memory.optimizer_state_storage_count == 3 * len(shapes)
    resident = summary["persistent_param_bytes"] + summary["optimizer_state_bytes"]
    phase_peaks = [summary[f"steady_state_{phase}_active_bytes_peak"] for phase in ("forward", "backward", "optimizer")]
    assert all(peak > resident for peak in phase_peaks)
    assert summary["steady_state_active_bytes_peak"] == max(phase_peaks)
    assert annotations["capture_validation"]["graph_acyclic"]
    assert annotations["capture_validation"]["peak_storage_unique"]
    assert workload.captured_workload is not None


def test_dsv32_smoke_delivers_sparse_training_and_memory(tmp_path):
    destination = tmp_path / "smoke"
    workload = simulate(SimulationConfig(config="deepseek_v3_2_smoke", seq_len=64, output_dir=str(destination)))
    _assert_delivery(workload, SMOKE, seq_len=64, shards=1)
    assert not destination.exists()


@pytest.mark.skipif(
    os.environ.get("TORCHTITAN_SIMULATOR_RUN_DSV32_FULL") != "1",
    reason="opt in to the 61-layer DeepSeek-V3.2 capture with TORCHTITAN_SIMULATOR_RUN_DSV32_FULL=1",
)
def test_dsv32_full_fsdp_ep_delivers_all_layers(tmp_path):
    destination = tmp_path / "full"
    workload = simulate(
        SimulationConfig(
            config="deepseek_v3_2_full",
            seq_len=4096,
            world_size=8,
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
            output_dir=str(destination),
        )
    )
    _assert_delivery(workload, FULL, seq_len=4096, shards=8)
    assert not destination.exists()
