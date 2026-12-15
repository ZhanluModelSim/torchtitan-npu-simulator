# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1 text-capture contracts: metadata-map adapter, engram bridge."""

import pytest
import torch
from torchtitan_simulator.cli import main
from torchtitan_simulator.compat.deepseek_v4_1 import install_deepseek_v4_1_meta_support
from torchtitan_simulator.compat.patches import PatchScope
from torchtitan_simulator.config import (
    ConfigurationCheckError,
    SimulationConfig,
    prepare_capture_config,
    prepare_config,
)
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.validation import validate_workload

# Native deepseek_v4_1_debugmodel geometry, text-only: dim=512, 40 layers,
# vocab=129280, hc_mult=4, 16 experts, FP32 parameters.  The stack carries two
# host-offload Engram tables (one per KV-source layer) with 2,097,152 FP32
# elements in total; production keeps them CPU-resident, so they report the
# host budget, never device bytes (PR #19 review).  40 odd-numel dense
# parameters skew the FSDP2 shards by one element each (shard 0 up,
# shard 1 down); the degree-1 shard needs no padding.
_ENGRAM_NUMEL = 2_097_152
_TOTAL_NUMEL = 430_312_240
_DENSE_NUMEL = _TOTAL_NUMEL - _ENGRAM_NUMEL
_TOTAL_PARAM_TENSORS = 966
_DENSE_GRADIENT_TENSORS = 964
_FSDP_ODD_SKEW = 40


@pytest.mark.parametrize(
    "world,replicate,rank,ac",
    [
        (1, 1, 0, "none"),
        (2, 1, 0, "none"),
        (2, 1, 1, "none"),
        (1, 1, 0, "full"),
    ],
    ids=["single", "fsdp-first", "fsdp-last", "full-ac"],
)
def test_deepseek_v4_1_capture_reaches_iteration_with_metadata_map(world, replicate, rank, ac):
    workload = simulate(
        SimulationConfig(
            config="deepseek_v4_1_debugmodel_text",
            seq_len=128,
            world_size=world,
            logical_rank=rank,
            data_parallel_shard_degree=world // replicate,
            data_parallel_replicate_degree=replicate,
            mixed_precision_param="bfloat16",
            activation_checkpoint_mode=ac,
        )
    )
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]

    # The metadata-map adapter binds the runner's transitional input seam to
    # the per-backend map the patched decoder builds; the capture reaches a
    # steady-state F/B/O iteration with every dense gradient present.
    gradients = workload.iteration.schedule.annotations["gradient_validation"]
    assert len(gradients) == _DENSE_GRADIENT_TENSORS
    # Only the sparse host tables are exempt from the dense gradient contract;
    # their gate projections stay ordinary dense parameters.
    assert not any(name.endswith("engram.table.weight") for name in gradients)

    # The stack has exactly two custom-semantics dispatches: the shared NPU
    # MoE token unpermute, once per layer forward (twice under full AC,
    # which replays the forward inside the checkpoint), and the sparse
    # table update boundary, once per host Engram table in the O phase
    # (PR #19 review).
    custom = {
        node.annotations["raw_op_type"]
        for template in workload.step_templates.values()
        for node in template.nodes.values()
        if "tensor_semantics" in node.attrs
    }
    assert custom == {"torchtitan_npu.npu_moe_token_unpermute.default", "virt.sparse_adam_update.default"}

    nodes = [n for template in workload.step_templates.values() for n in template.nodes.values()]
    unpermute = "torchtitan_npu.npu_moe_token_unpermute.default"
    unpermutes = sum(1 for n in nodes if n.annotations["raw_op_type"] == unpermute)
    assert unpermutes == (80 if ac == "full" else 40)
    sparse_update = "virt.sparse_adam_update.default"
    assert sum(1 for n in nodes if n.annotations["raw_op_type"] == sparse_update) == 2

    # The sparse boundary keeps explicit cross-boundary dependencies (PR #19
    # review): the host-only accumulation/scale/extraction work is suppressed
    # from the graph, so the update consumes tensors that must trace back to
    # the Engram lookup backward gradient AND the clip coefficient chain.
    nodes_by_id = {n.op_id: n for n in nodes}

    def _ancestors(op_id):
        seen, frontier = set(), [op_id]
        while frontier:
            current = frontier.pop()
            if current in seen:
                continue
            seen.add(current)
            frontier.extend(nodes_by_id[current].predecessors)
        return seen

    lookup_backward = {
        n.op_id for n in nodes if n.annotations["raw_op_type"] == "torchtitan_npu.host_engram_lookup_backward.default"
    }
    assert lookup_backward
    update_nodes = [n for n in nodes if n.annotations["raw_op_type"] == sparse_update]
    for update in update_nodes:
        reach = _ancestors(update.op_id)
        assert reach & lookup_backward, "sparse update disconnected from the Engram backward gradient"
    corrections = [
        n
        for n in nodes
        if n.annotations.get("raw_op_type") == "aten.mul_.Tensor"
        and "gradient_clip_sparse_correction" in n.annotations.get("framework_scopes", ())
    ]
    assert corrections
    coefficient_reach = _ancestors(corrections[0].op_id)
    # Without the squares boundary dependency the coefficient chain only
    # reaches the backward through the dense norm; the lookup backward must
    # be reachable too, which only the host squares link provides.
    assert coefficient_reach & lookup_backward, "clip coefficient misses the host squares link"
    for update in update_nodes:
        assert _ancestors(update.op_id) & coefficient_reach, "sparse update misses the clip coefficient chain"

    degree = world // replicate
    memory = workload.iteration.schedule.annotations["memory_plan"]
    # FP32 residency split by production residency (PR #19 review): dense
    # parameters shard under FSDP2 with the odd-numel skew (shard 0 up,
    # shard 1 down), while the host-offload Engram tables stay whole on
    # every rank (EP degree is 1) and report the host budget only.
    if degree == 1:
        local_moment_elements = _DENSE_NUMEL
    elif rank == 0:
        local_moment_elements = _DENSE_NUMEL // 2 + _FSDP_ODD_SKEW
    else:
        local_moment_elements = _DENSE_NUMEL // 2 - _FSDP_ODD_SKEW
    assert memory.persistent_param_bytes == local_moment_elements * 4
    assert memory.host_param_bytes == _ENGRAM_NUMEL * 4
    # Two FP32 AdamW moments per local dense element plus one FP32 step
    # scalar per dense parameter; the host-offload tables' SparseAdam
    # moments (two tables x exp_avg + exp_avg_sq, EP degree 1 keeps them
    # whole per rank) report the host budget, never device bytes.
    assert memory.optimizer_state_bytes == local_moment_elements * 8 + _DENSE_GRADIENT_TENSORS * 4
    assert memory.host_optimizer_state_bytes == _ENGRAM_NUMEL * 8
    layouts = workload.iteration.schedule.annotations["parameter_layouts"]
    assert {name for name in layouts if name.endswith("engram.table.weight")} == {
        name for name, item in layouts.items() if item["residency"] == "host"
    }
    assert not any(item.kind == "host_parameter" for item in memory.tensor_lifetimes)


def test_deepseek_v4_1_multimodal_flavor_is_not_a_capture_preset():
    # The multimodal flavor needs pixel_values the text-only runner does not
    # synthesize, so its vision parameters would fail the gradient manifest
    # (PR #19 review). The capture preset table exposes the text flavor only;
    # the native multimodal factory stays available to native training.
    with pytest.raises(ValueError, match="Unknown simulator preset"):
        simulate(SimulationConfig(config="deepseek_v4_1_debugmodel_multimodal", seq_len=16))


def test_deepseek_v4_1_storage_projection_keeps_host_weights_original():
    # The storage-dtype projection estimates device residency only; the
    # host-offload Engram tables keep their real CPU dtype, so one simulate()
    # must reconcile the projected device weights AND the original-precision
    # host weights at once (PR #19 review).
    workload = simulate(
        SimulationConfig(
            config="deepseek_v4_1_debugmodel_text",
            seq_len=128,
            world_size=1,
            logical_rank=0,
            data_parallel_shard_degree=1,
            data_parallel_replicate_degree=1,
            mixed_precision_param="bfloat16",
            memory_parameter_storage_dtype="bfloat16",
        )
    )
    validate_workload(workload)
    memory = workload.iteration.schedule.annotations["memory_plan"]
    assert memory.parameter_storage_dtype == "bfloat16"
    # Device dense parameters are projected to BF16; the host tables are not.
    assert memory.persistent_param_bytes == _DENSE_NUMEL * 2
    assert memory.host_param_bytes == _ENGRAM_NUMEL * 4
    layouts = workload.iteration.schedule.annotations["parameter_layouts"]
    host = [item for item in layouts.values() if item["residency"] == "host"]
    assert {item["dtype"] for item in host} == {"torch.float32"}
    assert memory.host_optimizer_state_bytes == _ENGRAM_NUMEL * 8


def test_engram_table_meta_buffer_init_skips_disk_and_preserves_cpu_validation():
    from torchtitan_npu.models.deepseek_v4_1.engram.core import EngramTable
    from torchtitan_npu.models.deepseek_v4_1.engram.host import HostEngramTable

    original_init = EngramTable._init_self_buffers
    missing_path = "/nonexistent/engram_token_id_map.npy"
    config = HostEngramTable.Config(
        vocab_size=129280,
        layer_id=1,
        ngram_orders=(2, 3, 4),
        num_heads=8,
        head_vocab_sizes=tuple(17 + 2 * i for i in range(24)),
        embedding_dim=256,
        num_embeddings=4096,
        pad_id=2,
        token_id_map_path=missing_path,
        require_token_id_map=True,
        compressed_vocab_size=99_092,
        param_init={"weight": torch.nn.init.ones_},
    )
    with torch.device("meta"):
        table = config.build()

    with PatchScope() as scope:
        install_deepseek_v4_1_meta_support(scope)
        table.init_states(buffer_device=torch.device("meta"))
        expected_shapes = {
            "token_id_map": (129280,),
            "head_vocab_sizes": (24,),
            "offsets": (24,),
            "hash_multipliers": (4,),
            "compressed_pad_id": (),
        }
        for name, shape in expected_shapes.items():
            buf = getattr(table, name)
            assert buf.device.type == "meta"
            assert buf.dtype == torch.int64
            assert tuple(buf.shape) == shape
        assert set(table.state_dict()) == {"weight"}
        assert table._grad_keepalive.device.type == "meta"
        assert table._grad_keepalive.requires_grad

        # Re-initializing with buffer_device=None follows the meta buffer/weight device,
        # and string "meta" works the same as torch.device("meta").
        table._init_self_buffers(buffer_device=None)
        EngramTable._init_self_buffers(table, buffer_device=None)
        EngramTable._init_self_buffers(table, buffer_device="meta")  # type: ignore[arg-type]
        assert table.token_id_map.device.type == "meta"

        # Also cover the post-update_from_config state (token_id_map_path=None,
        # tokenizer_path pointing to a nonexistent tokenizer.json).
        table.token_id_map_path = None
        table.tokenizer_path = "/nonexistent/tokenizer.json"
        table._init_self_buffers(buffer_device=torch.device("meta"))
        assert table.token_id_map.device.type == "meta"
        table.token_id_map_path = missing_path
        table.tokenizer_path = None

        # Invalid compressed vocab configuration still fails fast on meta.
        table.expected_compressed_vocab_size = 0
        with pytest.raises(ValueError, match="compressed_vocab_size must be positive"):
            table._init_self_buffers(buffer_device=torch.device("meta"))
        table.expected_compressed_vocab_size = 99_092

        # Real-device initialization inside an active scope stays untouched.
        with pytest.raises(FileNotFoundError, match="Engram token compression map does not exist"):
            table._init_self_buffers(buffer_device=torch.device("cpu"))

    assert EngramTable._init_self_buffers is original_init
    with pytest.raises(FileNotFoundError, match="Engram token compression map does not exist"):
        table._init_self_buffers(buffer_device=torch.device("meta"))


def test_deepseek_v4_1_flash_text_preset_requires_no_external_token_map(monkeypatch):
    monkeypatch.delenv("TORCHTITAN_ENGRAM_TOKEN_ID_MAP", raising=False)
    monkeypatch.delenv("TORCHTITAN_ENGRAM_TABLE_ROWS", raising=False)
    prepared = prepare_config(SimulationConfig(config="deepseek_v4_1_flash_text", seq_len=128))
    engram_layers = [
        (idx, layer.engram.table)
        for idx, layer in enumerate(prepared.trainer.model_spec.model.layers)
        if layer.engram is not None
    ]
    assert [idx for idx, _ in engram_layers] == [1, 14]
    for _, table in engram_layers:
        assert table.require_token_id_map is True
        assert table.compressed_vocab_size == 99_092
        assert table.token_id_map_path is None

    report = main(["--config", "deepseek_v4_1_flash_text", "--build-only"])
    assert report["scope"] == "model_build_only"
    assert report["num_layers"] == 40
    assert report["parameter_devices"] == ["meta"]
    assert report["token_embedding_shape"] == [129280, 5120]


def test_deepseek_v4_1_base_bfloat16_fails_before_capture():
    prepared = prepare_config(SimulationConfig(config="deepseek_v4_1_flash_text", training_dtype="bfloat16"))
    assert prepared.trainer.training.dtype == "bfloat16"
    with pytest.raises(ConfigurationCheckError, match="uniform original parameter dtype") as exc_info:
        prepare_capture_config(SimulationConfig(config="deepseek_v4_1_flash_text", training_dtype="bfloat16"))
    assert exc_info.value.check == "capture_dtype"
    assert exc_info.value.field_name == "training_dtype"


def test_deepseek_v4_1_flash_text_capture_without_external_token_map(monkeypatch):
    monkeypatch.delenv("TORCHTITAN_ENGRAM_TOKEN_ID_MAP", raising=False)
    monkeypatch.delenv("TORCHTITAN_ENGRAM_TABLE_ROWS", raising=False)
    workload = simulate(
        SimulationConfig(
            config="deepseek_v4_1_flash_text",
            seq_len=128,
            world_size=128,
            logical_rank=0,
            data_parallel_shard_degree=128,
            data_parallel_replicate_degree=1,
            expert_parallel_degree=128,
            mixed_precision_param="bfloat16",
            activation_checkpoint_mode="full",
        )
    )
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]
    assert set(workload.step_templates) == {"s0_F", "s0_B", "s0_OPTIMIZER"}

    annotations = workload.iteration.schedule.annotations
    assert annotations["model_configuration"]["preset"] == "deepseek_v4_1_flash_text"
    assert annotations["model_configuration"]["dim"] == 5120
    assert annotations["model_configuration"]["vocab_size"] == 129280
    assert annotations["model_configuration"]["num_layers"] == 40

    gradients = annotations["gradient_validation"]
    assert not any(name.endswith("engram.table.weight") for name in gradients)
    assert annotations["dense_gradient_exemptions"] == [
        "layers.1.engram.table.weight",
        "layers.14.engram.table.weight",
    ]
    sparse_evidence = annotations["sparse_optimizer_validation"]
    assert set(sparse_evidence) == {"layers.1.engram.table.weight", "layers.14.engram.table.weight"}
    assert all({"exp_avg", "exp_avg_sq"} <= set(record["state_keys"]) for record in sparse_evidence.values())
    assert all(record["pending_consumed"] for record in sparse_evidence.values())

    # Published Flash Engram physical rows (384,008,192 and 384,018,432) shard
    # evenly across EP=128 into (3,000,064, 256) and (3,000,144, 256) FP32 host
    # tables, excluded from device parameter/optimizer totals.
    layouts = annotations["parameter_layouts"]
    assert layouts["layers.1.engram.table.weight"]["local_shape"] == (3_000_064, 256)
    assert layouts["layers.14.engram.table.weight"]["local_shape"] == (3_000_144, 256)
    assert layouts["layers.1.engram.table.weight"]["residency"] == "host"
    assert layouts["layers.14.engram.table.weight"]["residency"] == "host"

    host_numel = (3_000_064 + 3_000_144) * 256
    memory = annotations["memory_plan"]
    assert memory.host_param_bytes == host_numel * 4
    assert memory.host_optimizer_state_bytes == host_numel * 8
    assert memory.persistent_param_bytes > 0
    assert memory.optimizer_state_bytes > 0
    assert not any(item.kind == "host_parameter" for item in memory.tensor_lifetimes)

    nodes = [n for template in workload.step_templates.values() for n in template.nodes.values()]
    nodes_by_id = {n.op_id: n for n in nodes}

    def _ancestors(op_id):
        seen, frontier = set(), [op_id]
        while frontier:
            current = frontier.pop()
            if current in seen:
                continue
            seen.add(current)
            frontier.extend(nodes_by_id[current].predecessors)
        return seen

    lookup_backward = {
        n.op_id for n in nodes if n.annotations["raw_op_type"] == "torchtitan_npu.host_engram_lookup_backward.default"
    }
    update_nodes = [n for n in nodes if n.annotations["raw_op_type"] == "virt.sparse_adam_update.default"]
    corrections = [
        n
        for n in nodes
        if n.annotations.get("raw_op_type") == "aten.mul_.Tensor"
        and "gradient_clip_sparse_correction" in n.annotations.get("framework_scopes", ())
    ]
    ep_sparse_allreduce = [
        n
        for n in nodes
        if n.annotations.get("raw_op_type") == "_c10d_functional.all_reduce.default"
        and n.annotations.get("comp_type") == "OPTIMIZER"
    ]
    assert len(lookup_backward) == 2
    assert len(update_nodes) == 2
    assert corrections
    assert len(ep_sparse_allreduce) == 1
    coefficient_reach = _ancestors(corrections[0].op_id)
    assert coefficient_reach & lookup_backward
    assert ep_sparse_allreduce[0].op_id in coefficient_reach
    for update in update_nodes:
        reach = _ancestors(update.op_id)
        assert reach & lookup_backward
        assert reach & coefficient_reach
