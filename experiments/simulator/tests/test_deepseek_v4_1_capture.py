# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1 text-capture contracts: A5 fused stack, Engram EP lookup, Muon."""

from collections import Counter, defaultdict

import pytest
import torch
from torchtitan_simulator.capture.dispatch_capture import OpDispatchCapture
from torchtitan_simulator.capture.saved_tensors import AutogradSavedTensorCapture
from torchtitan_simulator.cli import main
from torchtitan_simulator.compat.deepseek_v4_1 import install_deepseek_v4_1_meta_support
from torchtitan_simulator.compat.mhc import install_meta_sinkhorn_autograd
from torchtitan_simulator.compat.patches import PatchScope
from torchtitan_simulator.config import (
    ConfigurationCheckError,
    SimulationConfig,
    prepare_capture_config,
    prepare_config,
)
from torchtitan_simulator.configuration_metadata import describe_configuration_field
from torchtitan_simulator.runner import _isolated_aux_loss_state, simulate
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


def test_native_aux_loss_normalization_and_state_restoration(monkeypatch):
    from torchtitan_npu.models.deepseek_v4.indexer_loss import IndexerLoss
    from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss

    previous_denominator = torch.tensor(7)
    previous_counts = defaultdict(int, {("loss", "indexer_loss"): 3})
    previous_accumulators = {("loss", "indexer_loss"): torch.tensor(4.0)}
    monkeypatch.setattr(AuxLoss, "_step_denominator", previous_denominator)
    monkeypatch.setattr(AuxLoss, "_group_counts", previous_counts)
    monkeypatch.setattr(AuxLoss, "group_acc", previous_accumulators)

    def run_auxiliary_backward(token_count):
        with _isolated_aux_loss_state() as aux:
            assert aux._step_denominator is None and not aux._group_counts and not aux.group_acc
            loss = IndexerLoss.Config(coeff=0.5).build()
            aux.set_step_denominator(torch.tensor(token_count))
            student = torch.tensor(3.0, requires_grad=True)
            carrier = torch.tensor(9.0, requires_grad=True)
            loss.inject(2 * student, carrier=carrier).backward()
            # The carrier passes its own gradient unchanged. The independent
            # auxiliary gradient is 2 * 0.5 divided by this step's token count.
            torch.testing.assert_close(carrier.grad, torch.tensor(1.0))
            torch.testing.assert_close(student.grad, torch.tensor(1 / token_count))
            torch.testing.assert_close(loss.instance_acc, torch.tensor(6 / token_count))
            assert dict(aux._group_counts) == {("loss", "indexer_loss"): 1}

    with pytest.raises(RuntimeError, match="aborted capture"), _isolated_aux_loss_state() as aux:
        aux.set_step_denominator(torch.tensor(80))
        aux.group_acc[("loss", "indexer_loss")] = torch.tensor(80.0)
        raise RuntimeError("aborted capture")

    run_auxiliary_backward(40)
    run_auxiliary_backward(112)
    assert AuxLoss._step_denominator is previous_denominator
    assert previous_denominator.item() == 7
    assert AuxLoss._group_counts is previous_counts and previous_counts[("loss", "indexer_loss")] == 3
    assert AuxLoss.group_acc is previous_accumulators and previous_accumulators[("loss", "indexer_loss")].item() == 4


def _ancestors(nodes_by_id, op_id):
    seen, frontier = set(), [op_id]
    while frontier:
        current = frontier.pop()
        if current in seen:
            continue
        seen.add(current)
        frontier.extend(nodes_by_id[current].predecessors)
    return seen


def _engram_h2d_transfers(nodes):
    return [
        n
        for n in nodes
        if n.annotations["raw_op_type"] == "simulator.engram_h2d.default"
        and "engram.table" in n.annotations.get("module_path", "")
        and n.inputs
        and n.inputs[0].device == "cpu"
        and n.outputs
        and n.outputs[0].device == "meta"
    ]


def _assert_v41_a5_fused_op_counts(workload, counts: Counter, *, full_ac: bool) -> None:
    """Assert the complete 40-layer A5 fused operator stack ran (no eager fallback)."""
    mult = 2 if full_ac else 1
    assert counts["cann_ops_transformer.sparse_flash_mla.default"] == 40 * mult
    assert counts["cann_ops_transformer.sparse_flash_mla_grad.default"] == 40
    assert counts["cann_ops_transformer.lightning_indexer.default"] == 8 * mult
    assert counts["cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad.default"] == 8
    # 40*3 attention (q/swa_k/inv-o) + 4 compressor (cmp_k) + 8+4 indexer (idx_q/idx_k) = 136
    assert counts["cann_ops_transformer.inplace_partial_rotary_mul.default"] == 136 * mult
    assert counts["cann_ops_transformer.inplace_partial_rotary_mul_backward.default"] == 136
    assert counts["cann_ops_transformer.mhc_post.default"] == 80 * mult
    assert counts["cann_ops_transformer.mhc_post_backward.default"] == 80
    assert counts["npu.npu_mhc_sinkhorn.default"] == 80 * mult
    assert counts["npu.npu_mhc_sinkhorn_backward.default"] == 80
    # Native CANN saves y_origin in forward. The Meta bridge recomputes it
    # once per weighted routed expert layer on software without native autograd.
    swiglu_autograd = workload.iteration.schedule.annotations["runtime_capabilities"]["swiglu_meta_autograd"]
    assert swiglu_autograd in {"native", "bridge_fake_vendor_ops", "bridge_vendor_gradient_arity"}
    extra_y_origin = 0 if swiglu_autograd == "native" else 40
    assert counts["cann_ops_nn.swiglu_group.default"] == 80 * mult + extra_y_origin
    assert counts["cann_ops_nn.swiglu_group_backward.default"] == 80
    # 40*4 layer norms + 4 compressor + 4 indexer k_norm (x2 under full AC) + 1 final norm
    assert counts["npu.npu_rms_norm.default"] == 168 * mult + 1
    assert counts["npu.npu_rms_norm_backward.default"] == 169
    # Opaque custom-op lookup must be replaced by the formal HostEngramLookup boundary.
    assert counts["torchtitan_npu.host_engram_lookup.default"] == 0
    assert counts["torchtitan_npu.host_engram_lookup_backward.default"] == 0


def _assert_v41_cp_key_aggregation(nodes):
    nodes_by_id = {node.op_id: node for node in nodes}
    source_layers = (2, 8, 14, 20)
    gathers = [
        node
        for node in nodes
        if node.annotations["raw_op_type"] == "c10d._allgather_base_.default"
        and any(
            f".attention.{component}" in node.annotations.get("module_path", "")
            for component in ("compressor", "indexer")
        )
    ]
    assert Counter(
        (
            "cmp_k" if ".attention.compressor" in node.annotations["module_path"] else "idx_k",
            node.annotations["execution_kind"],
        )
        for node in gathers
    ) == {
        ("cmp_k", "original_forward"): 4,
        ("cmp_k", "recompute"): 4,
        ("idx_k", "original_forward"): 4,
        ("idx_k", "recompute"): 4,
    }
    for gather in gathers:
        shard, full = gather.inputs[1], gather.outputs[0]
        facts = gather.attrs["collective_facts"]
        assert facts["ordered_group"] == [0, 1]
        assert "unresolved_fields" not in facts
        assert full.shape == (2 * shard.shape[0], *shard.shape[1:])

    for layer in source_layers:
        for component in ("compressor", "indexer"):
            prefix = f"layers.{layer}._checkpoint_wrapped_module.attention.{component}"
            layer_gathers = [
                node for node in gathers if node.annotations["module_path"].startswith(prefix)
            ]
            reductions = [
                node
                for node in nodes
                if node.annotations["raw_op_type"] == "c10d._reduce_scatter_base_.default"
                and node.annotations.get("module_path", "").startswith(prefix)
                and node.annotations["execution_kind"] == "backward"
            ]
            assert len(layer_gathers) == 2
            assert len(reductions) == 1
            recompute = [
                node for node in layer_gathers if node.annotations["execution_kind"] == "recompute"
            ]
            assert len(recompute) == 1
            reduction = reductions[0]
            local, full = reduction.outputs[0], reduction.inputs[1]
            assert full.shape == (2 * local.shape[0], *local.shape[1:])
            assert reduction.attrs["collective_facts"]["reduction"]["operation"] == "SUM"
            assert recompute[0].op_id in _ancestors(nodes_by_id, reduction.op_id)


@pytest.mark.parametrize(
    "world,replicate,rank,ac,ga",
    [
        (1, 1, 0, "none", 1),
        (2, 1, 0, "none", 2),
        (2, 1, 1, "none", 1),
        (1, 1, 0, "full", 1),
    ],
    ids=["single", "fsdp-first-ga2", "fsdp-last", "full-ac"],
)
def test_deepseek_v4_1_capture_reaches_iteration_with_metadata_map(world, replicate, rank, ac, ga, monkeypatch):
    from torchtitan.components.optimizer import OptimizersContainer

    # Simulate an earlier task constructing the base container.
    base_step = OptimizersContainer.step
    if getattr(base_step, "hooked", False):
        base_step = base_step.__wrapped__
    wrapped = torch.optim.Optimizer.profile_hook_step(base_step)
    wrapped.hooked = True
    monkeypatch.setattr(OptimizersContainer, "step", wrapped)
    workload = simulate(
        SimulationConfig(
            config="deepseek_v4_1_debugmodel_text",
            seq_len=128,
            world_size=world,
            local_batch_size=1,
            global_batch_size=world * ga,
            logical_rank=rank,
            data_parallel_shard_degree=world // replicate,
            data_parallel_replicate_degree=replicate,
            mixed_precision_param="bfloat16",
            activation_checkpoint_mode=ac,
        )
    )
    assert OptimizersContainer.step is wrapped
    optimizer_nodes = workload.step_templates["s0_OPTIMIZER"].nodes.values()
    optimizer_counts = Counter(node.annotations["raw_op_type"] for node in optimizer_nodes)
    # One update for each of the 40 MoE layers.
    assert optimizer_counts["aten.sign.default"] == 40
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]

    annotations = workload.iteration.schedule.annotations
    assert annotations["batch_configuration"]["global_valid_tokens"] == 128 * world * ga
    assert annotations["capture"]["warmup_microbatches"] == ga
    # Native preprocess_inputs builds the metadata consumed by the F/B/O iteration.
    gradients = workload.iteration.schedule.annotations["gradient_validation"]
    assert len(gradients) == _DENSE_GRADIENT_TENSORS
    # The first four source layers own index keys. The last four reindex the
    # shared bank. Reuse layers must contribute teacher gradients without
    # creating their own query projections.
    assert {name for name in gradients if name.endswith(".indexer.wq_b.weight")} == {
        f"layers.{layer}.attention.indexer.wq_b.weight" for layer in (2, 8, 14, 20, 24, 28, 32, 36)
    }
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
    counts = Counter(n.annotations["raw_op_type"] for n in nodes)
    _assert_v41_a5_fused_op_counts(workload, counts, full_ac=(ac == "full"))

    unpermute = "torchtitan_npu.npu_moe_token_unpermute.default"
    assert counts[unpermute] == (80 if ac == "full" else 40)
    sparse_update = "virt.sparse_adam_update.default"
    assert counts[sparse_update] == 2
    # At EP=1 HostEngramLookup exposes the host-scratch rows H2D copy per table execution.
    h2d_transfers = _engram_h2d_transfers(nodes)
    assert len(h2d_transfers) == (4 if ac == "full" else 2)
    assert {n.attrs["target_device"] for n in h2d_transfers} == {"meta"}
    assert {n.attrs["layer"] for n in h2d_transfers} == {"layers.1", "layers.14"}
    assert counts["aten.indices.default"] == 0

    # The sparse boundary keeps explicit cross-boundary dependencies (PR #19
    # review): the host-only accumulation/scale/extraction work is suppressed
    # from the graph, so the update consumes tensors that must trace back to
    # the Engram lookup backward gradient AND the clip coefficient chain.
    nodes_by_id = {n.op_id: n for n in nodes}
    # The 3-D BF16->FP32 input-gradient cast from the native wkv projection
    # feeds the host sparse accumulator through HostEngramLookup, never any
    # dense parameter gradient; verifying it reaches both the clip correction and
    # the sparse update proves the cross-boundary host link is intact.
    engram_table_bwd = {
        n.op_id
        for n in nodes
        if n.annotations.get("comp_type") == "B"
        and n.annotations.get("execution_kind") != "recompute"
        and n.annotations["raw_op_type"] == "aten._to_copy.default"
        and n.annotations.get("module_path", "").endswith(".engram.gate.wkv")
        and n.inputs
        and n.inputs[0].dtype == "bfloat16"
        and n.outputs
        and len(n.outputs[0].shape) == 3
        and n.outputs[0].dtype == "float32"
    }
    assert len(engram_table_bwd) == 2
    update_nodes = [n for n in nodes if n.annotations["raw_op_type"] == sparse_update]
    for update in update_nodes:
        reach = _ancestors(nodes_by_id, update.op_id)
        assert reach & engram_table_bwd, "sparse update disconnected from the Engram backward gradient"
    corrections = [
        n
        for n in nodes
        if n.annotations.get("raw_op_type") == "aten.mul_.Tensor"
        and "gradient_clip_sparse_correction" in n.annotations.get("framework_scopes", ())
    ]
    assert corrections
    coefficient_reach = _ancestors(nodes_by_id, corrections[0].op_id)
    assert engram_table_bwd <= coefficient_reach, "clip coefficient misses the host squares link"
    for update in update_nodes:
        assert _ancestors(nodes_by_id, update.op_id) & coefficient_reach, (
            "sparse update misses the clip coefficient chain"
        )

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


def test_mhc_sinkhorn_meta_autograd_bridge_and_restoration():
    import torch_npu

    original = torch_npu.npu_mhc_sinkhorn
    had_meta_bwd = torch._C._dispatch_has_kernel_for_dispatch_key("npu::npu_mhc_sinkhorn_backward", "Meta")
    x = torch.empty((1, 16, 4, 4), dtype=torch.float32, device="meta", requires_grad=True)
    capture = OpDispatchCapture()
    with PatchScope() as scope:
        status = install_meta_sinkhorn_autograd(scope)
        assert status in {"bridge", "native"}
        with capture, AutogradSavedTensorCapture():
            y, norm, sum_out = torch_npu.npu_mhc_sinkhorn(x.sin(), eps=1e-6, num_iters=20, out_flag=1)
            y.sum().backward()
        capture.finalize_autograd_saved_tensors()
        assert x.grad is not None and x.grad.shape == x.shape and x.grad.dtype == x.dtype
        assert norm.device.type == "meta" and sum_out.device.type == "meta"
    assert torch_npu.npu_mhc_sinkhorn is original
    assert torch._C._dispatch_has_kernel_for_dispatch_key("npu::npu_mhc_sinkhorn_backward", "Meta") == had_meta_bwd

    nodes = capture.build_nodes()
    raw_ops = {n.annotations["raw_op_type"] for n in nodes.values()}
    assert {"npu.npu_mhc_sinkhorn.default", "npu.npu_mhc_sinkhorn_backward.default"} <= raw_ops
    assert capture.autograd_saved_tensor_events()

    with pytest.raises(RuntimeError, match="boom"), PatchScope() as scope:
        install_meta_sinkhorn_autograd(scope)
        raise RuntimeError("boom")
    assert torch_npu.npu_mhc_sinkhorn is original
    assert torch._C._dispatch_has_kernel_for_dispatch_key("npu::npu_mhc_sinkhorn_backward", "Meta") == had_meta_bwd


def test_deepseek_v4_1_a5_target_selection_and_catalog(monkeypatch):
    from importlib import import_module

    from torchtitan_simulator.runtime import meta_runtime

    v41_target = describe_configuration_field(
        SimulationConfig(config="deepseek_v4_1_flash_text"), ["target_npu_device_type"]
    )
    assert [(i["value"], i["available"]) for i in v41_target["field"]["choices"]] == [("non_a5", False), ("a5", True)]
    with pytest.raises(ConfigurationCheckError, match="target_npu_device_type='a5'") as exc_info:
        prepare_capture_config(
            SimulationConfig(config="deepseek_v4_1_debugmodel_text", target_npu_device_type="non_a5")
        )
    assert exc_info.value.check == "capture_target"
    v4_target = describe_configuration_field(
        SimulationConfig(config="deepseek_v4_smoketest"), ["target_npu_device_type"]
    )
    assert [(i["value"], i["available"]) for i in v4_target["field"]["choices"]] == [("non_a5", True), ("a5", True)]

    prepared = prepare_capture_config(
        SimulationConfig(config="deepseek_v4_1_debugmodel_text", target_npu_device_type="a5")
    )
    owners = [
        import_module(name)
        for name in (
            "torchtitan_npu.override",
            "torchtitan_npu.override.deepseek_v4.sparse_attn.ascendc",
            "torchtitan_npu.override.deepseek_v4.lightning_indexer.ascendc",
        )
    ]
    for owner in owners:
        monkeypatch.setattr(owner, "_IS_A5", False)
    # Simulate a submodule imported lazily during the active PatchScope: its
    # module-level _IS_A5 binding must also restore to the base override value on exit.
    import sys
    import types

    late_name = "torchtitan_npu.override._synthetic_late_a5_probe"
    late_module = types.ModuleType(late_name)
    try:
        with meta_runtime() as runtime:
            runtime.configure_model(prepared)
            assert all(owner._IS_A5 is True for owner in owners)
            assert runtime.capabilities["target_npu_device_type"] == "a5"
            late_module._IS_A5 = owners[0]._IS_A5
            sys.modules[late_name] = late_module
        assert all(owner._IS_A5 is False for owner in owners)
        assert late_module._IS_A5 is False
    finally:
        sys.modules.pop(late_name, None)


@pytest.mark.parametrize("positions,per_owner", [(3, [2, 1]), (5, [3, 2])])
def test_deepseek_v4_1_engram_ep_lookup_unit_facts_and_restoration(positions, per_owner):
    from torch.distributed.device_mesh import DeviceMesh
    from torch.testing._internal.distributed.fake_pg import FakeStore

    from torchtitan_npu.models.deepseek_v4_1.engram.host import HostEngramTable
    from torchtitan_npu.models.deepseek_v4_1.engram.lookup import HostEngramLookup

    original_bindings = (HostEngramTable._distributed_lookup, HostEngramLookup.forward, HostEngramLookup.backward)
    torch.distributed.init_process_group(backend="fake", store=FakeStore(), rank=3, world_size=4)
    try:
        group = torch.distributed.new_group(ranks=[1, 3])
        mesh = DeviceMesh.from_group(group, "cpu", mesh=[1, 3])
        config = HostEngramTable.Config(
            vocab_size=64,
            layer_id=1,
            ngram_orders=(2,),
            num_heads=1,
            head_vocab_sizes=(16,),
            embedding_dim=8,
            num_embeddings=16,
            pad_id=2,
            require_token_id_map=False,
            param_init={"weight": torch.nn.init.ones_},
        )
        with torch.device("meta"):
            table = config.build()
            row_ids = torch.empty((positions,), dtype=torch.int64)
        table.ep_mesh = mesh
        table._ep_size = mesh.size()
        table._ep_rank = mesh.get_local_rank()
        table._grad_keepalive = torch.zeros((), device="meta", requires_grad=True)

        capture = OpDispatchCapture(record_memory=False)
        with PatchScope() as scope:
            install_deepseek_v4_1_meta_support(scope)
            with capture:
                rows = table._distributed_lookup(row_ids)
                rows.sum().backward()

        assert (HostEngramTable._distributed_lookup, HostEngramLookup.forward, HostEngramLookup.backward) == (
            original_bindings
        )
        nodes = [
            node
            for node in capture.build_nodes().values()
            if node.annotations["raw_op_type"] == "_c10d_functional.all_to_all_single.default"
        ]
        assert len(nodes) == 4
        requests = [per_owner, per_owner]
        replies = [[per_owner[0]] * 2, [per_owner[1]] * 2]
        counts = [[1, 1], [1, 1]]
        for node, (send, receive) in zip(
            nodes, [(counts, counts), (requests, replies), (replies, requests), (requests, replies)], strict=True
        ):
            facts = node.attrs["collective_facts"]
            assert facts["source"] == "system3_engram_balanced_lookup_v1"
            assert facts["ordered_group"] == [1, 3] and facts["capture_rank"] == 3
            assert facts["send_rows"] == send and facts["recv_rows"] == receive
            assert node.attrs["input_split_sizes"] == send[1] and node.attrs["output_split_sizes"] == receive[1]
            assert "unresolved_fields" not in facts
        assert rows.shape == (positions, 8)
        assert table.has_pending_sparse_grad()
        ((row_ids, grad_rows),) = table.consume_pending_grad_blocks()
        assert row_ids.shape == (2 * per_owner[1],)
        assert grad_rows.shape == (2 * per_owner[1], 8)
        assert not table.has_pending_sparse_grad()
    finally:
        torch.distributed.destroy_process_group()


def test_deepseek_v4_1_a5_engram_ep_and_mxfp8_capture():
    # EP=2 + FullAC + target=a5: verifies balanced Engram EP A2A decomposition,
    # A5 lightning_indexer_metadata path, and backward A2A -> clip/update ancestry.
    workload = simulate(
        SimulationConfig(
            config="deepseek_v4_1_debugmodel_text",
            seq_len=128,
            world_size=4,
            expert_parallel_degree=2,
            mixed_precision_param="bfloat16",
            activation_checkpoint_mode="full",
            target_npu_device_type="a5",
        )
    )
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]
    annotations = workload.iteration.schedule.annotations
    assert annotations["capture_coordinates"]["target_device_type"] == "a5"
    assert annotations["runtime_capabilities"]["target_npu_device_type"] == "a5"
    assert annotations["runtime_capabilities"]["mhc_sinkhorn_meta_autograd"] in {"bridge", "native"}

    nodes = [n for template in workload.step_templates.values() for n in template.nodes.values()]
    nodes_by_id = {n.op_id: n for n in nodes}
    counts = Counter(n.annotations["raw_op_type"] for n in nodes)
    _assert_v41_a5_fused_op_counts(workload, counts, full_ac=True)

    # 2 tables x (3 fwd + 3 recompute + 1 bwd) = 14 Engram A2As; 4 visible H2D transfers.
    engram_a2a = [
        n
        for n in nodes
        if n.annotations["raw_op_type"] == "_c10d_functional.all_to_all_single.default"
        and "engram.table" in n.annotations.get("module_path", "")
    ]
    assert len(engram_a2a) == 14
    assert len(_engram_h2d_transfers(nodes)) == 4
    for node in engram_a2a:
        facts = node.attrs["collective_facts"]
        assert facts["source"] == "system3_engram_balanced_lookup_v1"
        assert "unresolved_fields" not in facts
    engram_bwd_a2a = {
        n.op_id
        for n in engram_a2a
        if n.annotations.get("comp_type") == "B" and n.annotations.get("execution_kind") != "recompute"
    }
    assert len(engram_bwd_a2a) == 2
    updates = [n for n in nodes if n.annotations["raw_op_type"] == "virt.sparse_adam_update.default"]
    corrections = [
        n
        for n in nodes
        if n.annotations.get("raw_op_type") == "aten.mul_.Tensor"
        and "gradient_clip_sparse_correction" in n.annotations.get("framework_scopes", ())
    ]
    assert len(updates) == 2 and corrections
    coefficient_reach = _ancestors(nodes_by_id, corrections[0].op_id)
    assert engram_bwd_a2a <= coefficient_reach
    for update in updates:
        reach = _ancestors(nodes_by_id, update.op_id)
        assert reach & engram_bwd_a2a
        assert reach & coefficient_reach

    memory = annotations["memory_plan"]
    assert memory.host_param_bytes == (_ENGRAM_NUMEL // 2) * 4
    assert memory.host_optimizer_state_bytes == (_ENGRAM_NUMEL // 2) * 8

    # Quantized all_mxfp8 training coexists cleanly with the A5 fused stack
    # (NpuQuantizedAscGroupedExpertsModule + AscFeedForward + SMLA/LI/Sinkhorn/RoPE).
    quant_workload = simulate(
        SimulationConfig(
            config="deepseek_v4_1_debugmodel_text",
            seq_len=128,
            world_size=2,
            expert_parallel_degree=2,
            mixed_precision_param="bfloat16",
            enable_quantized_training=True,
            target_npu_device_type="a5",
        )
    )
    assert validate_workload(quant_workload)["graph_acyclic"]
    quant_nodes = [n for template in quant_workload.step_templates.values() for n in template.nodes.values()]
    quant_counts = Counter(n.annotations["raw_op_type"] for n in quant_nodes)
    _assert_v41_a5_fused_op_counts(quant_workload, quant_counts, full_ac=False)
    quantized = set(quant_workload.iteration.schedule.annotations["quantization_configuration"]["quantized_parameters"])
    assert {f"layers.{layer}.engram.gate.wkv.weight" for layer in (1, 14)} <= quantized
    quant_updates = [n for n in quant_nodes if n.annotations["raw_op_type"] == "virt.sparse_adam_update.default"]
    assert len(quant_updates) == 2
    for update in quant_updates:
        assert update.inputs[1].shape == (1, 768)
        assert update.inputs[2].shape == (768, 128)
        assert update.inputs[1].dtype == "int64" and update.inputs[2].dtype == "float32"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"world_size": 1},
        {
            "world_size": 8,
            "data_parallel_replicate_degree": 2,
            "expert_parallel_degree": 2,
            "logical_rank": 5,
            "activation_checkpoint_mode": "full",
            "memory_offload_optimizer_states": True,
        },
    ],
    ids=["single", "hsdp-ep2-ac-offload-rank5"],
)
def test_deepseek_v4_1_muon_captures_mixed_distmuon_adamw_and_sparse_adam(kwargs):
    from torchtitan.distributed.flex_shard.dist_muon import DistMuon

    original_muon = (
        DistMuon._validate_parameter_storage,
        DistMuon._validate_plan_across_ranks,
        DistMuon._apply_update,
    )
    workload = simulate(
        SimulationConfig(
            config="deepseek_v4_1_debugmodel_text",
            seq_len=128,
            mixed_precision_param="bfloat16",
            optimizer_name="Muon",
            muon_ns_steps=2,
            target_npu_device_type="a5",
            **kwargs,
        )
    )
    assert (
        DistMuon._validate_parameter_storage,
        DistMuon._validate_plan_across_ranks,
        DistMuon._apply_update,
    ) == original_muon
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]

    annotations = workload.iteration.schedule.annotations
    groups = annotations["optimizer_parameter_groups"]
    owners = {name: group["algorithm"] for group in groups for name in group["parameter_names"]}
    assert {group["algorithm"] for group in groups} == {"SparseAdam", "DistMuon", "AdamW"}
    assert owners["layers.1.engram.table.weight"] == "SparseAdam"
    assert owners["layers.14.engram.table.weight"] == "SparseAdam"
    assert owners["layers.1.engram.gate.wkv.weight"] == "DistMuon"
    assert owners["layers.0.hc_attn_pre.hc_fn"] == "DistMuon"
    assert owners["layers.0.moe.routed_experts.inner_experts.w1_EFD"] == "DistMuon"
    assert owners["tok_embeddings.weight"] == "AdamW"
    assert owners["layers.2.attention.indexer.wq_b.weight"] == "AdamW"

    opt_nodes = list(workload.step_templates["s0_OPTIMIZER"].nodes.values())
    opt_counts = Counter(n.annotations["raw_op_type"] for n in opt_nodes)
    assert opt_counts["aten._fused_adamw_.default"] == 1
    assert opt_counts["virt.sparse_adam_update.default"] == 2
    assert opt_counts["aten.bmm.default"] > 0 and opt_counts["aten.baddbmm.default"] > 0
    muon_updates = [n for n in opt_nodes if n.annotations.get("optimizer_algorithm") == "DistMuon"]
    assert all(n.annotations["raw_op_type"] == "aten.add_.Tensor" for n in muon_updates)
    assert {name for n in muon_updates for name in n.annotations["optimizer_updated_parameter_names"]} == {
        name for name, owner in owners.items() if owner == "DistMuon"
    }

    layouts = annotations["parameter_layouts"]
    expected_device_state = sum(
        layouts[name]["storage_bytes"] * (1 if owner == "DistMuon" else 2) + (0 if owner == "DistMuon" else 4)
        for name, owner in owners.items()
        if owner != "SparseAdam"
    )
    expected_host_state = sum(
        layouts[name]["storage_bytes"] * 2 for name, owner in owners.items() if owner == "SparseAdam"
    )
    memory = annotations["memory_plan"]
    assert memory.optimizer_state_bytes == expected_device_state
    assert memory.host_optimizer_state_bytes == expected_host_state

    if kwargs["world_size"] > 1:
        assert opt_counts["c10d.alltoall_base_.default"] > 0
        for node in opt_nodes:
            if node.annotations["raw_op_type"] != "c10d.alltoall_base_.default":
                continue
            facts = node.attrs["collective_facts"]
            assert facts["source"] == "torchtitan_muon_packed_routes_v1"
            assert "unresolved_fields" not in facts
        plan = annotations["optimizer_transfer_plan"]
        assert plan["window_scope"] == "native_optimizer_step"
        assert plan["transfer_bytes_per_direction"] == expected_device_state
    else:
        assert opt_counts["c10d.alltoall_base_.default"] == 0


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

    report = main(["--config", "deepseek_v4_1_flash_text", "--simulation.target-npu-device-type", "a5", "--build-only"])
    assert report["scope"] == "model_build_only"
    assert report["num_layers"] == 40
    assert report["parameter_devices"] == ["meta"]
    assert report["token_embedding_shape"] == [129280, 5120]
    assert report["capabilities"]["target_npu_device_type"] == "a5"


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
            target_npu_device_type="a5",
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
    assert annotations["capture_coordinates"]["target_device_type"] == "a5"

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
    counts = Counter(n.annotations["raw_op_type"] for n in nodes)
    _assert_v41_a5_fused_op_counts(workload, counts, full_ac=True)

    engram_a2a = [
        n
        for n in nodes
        if n.annotations["raw_op_type"] == "_c10d_functional.all_to_all_single.default"
        and "engram.table" in n.annotations.get("module_path", "")
    ]
    assert len(engram_a2a) == 14
    assert len(_engram_h2d_transfers(nodes)) == 4
    engram_bwd_a2a = {
        n.op_id
        for n in engram_a2a
        if n.annotations.get("comp_type") == "B" and n.annotations.get("execution_kind") != "recompute"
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
    assert len(engram_bwd_a2a) == 2
    assert len(update_nodes) == 2
    assert corrections
    assert len(ep_sparse_allreduce) == 1
    coefficient_reach = _ancestors(nodes_by_id, corrections[0].op_id)
    assert engram_bwd_a2a <= coefficient_reach
    assert ep_sparse_allreduce[0].op_id in coefficient_reach
    for update in update_nodes:
        reach = _ancestors(nodes_by_id, update.op_id)
        assert reach & engram_bwd_a2a
        assert reach & coefficient_reach


def test_optimizer_step_wrapper_is_scoped_and_restored():
    from torchtitan.components.optimizer import OptimizersContainer
    from torchtitan_simulator.runner import _isolated_optimizer_step

    original = OptimizersContainer.step
    base = getattr(original, "__wrapped__", original)

    def wrapped(*args, **kwargs):
        return base(*args, **kwargs)

    wrapped.__wrapped__ = base
    wrapped.hooked = True
    OptimizersContainer.step = wrapped
    try:
        with pytest.raises(RuntimeError, match="aborted"):
            with _isolated_optimizer_step():
                assert OptimizersContainer.step is base
                OptimizersContainer.step = lambda *args, **kwargs: None
                raise RuntimeError("aborted")
        assert OptimizersContainer.step is wrapped
    finally:
        OptimizersContainer.step = original


@pytest.mark.parametrize(
    "world,rank,ep",
    [(2, 1, 1), (4, 1, 2)],
    ids=["cp-last-rank", "cp-ep"],
)
def test_deepseek_v4_1_cp_capture_retains_native_exchange_facts(world, rank, ep):
    workload = simulate(
        SimulationConfig(
            config="deepseek_v4_1_debugmodel_text",
            seq_len=128,
            world_size=world,
            logical_rank=rank,
            context_parallel_degree=2,
            expert_parallel_degree=ep,
            mixed_precision_param="bfloat16",
            activation_checkpoint_mode="full",
        )
    )
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]
    assert (
        len(workload.iteration.schedule.annotations["gradient_validation"])
        == _DENSE_GRADIENT_TENSORS
    )
    nodes = [node for template in workload.step_templates.values() for node in template.nodes.values()]
    counts = Counter(node.annotations["raw_op_type"] for node in nodes)
    _assert_v41_a5_fused_op_counts(workload, counts, full_ac=True)
    cp_nodes = [
        node
        for node in nodes
        if node.attrs.get("collective_facts", {}).get("source") == "deepseek_v4_cp_routing_geometry_v2"
    ]
    assert cp_nodes
    assert all("unresolved_fields" not in node.attrs["collective_facts"] for node in cp_nodes)
    assert all(
        node.attrs["collective_facts"]["ordered_group"] == [0, 1]
        for node in cp_nodes
    )
    assert Counter(node.annotations["execution_kind"] for node in cp_nodes) == {
        "original_forward": 40,
        "recompute": 40,
        "backward": 40,
    }
    for node in cp_nodes:
        facts = node.attrs["collective_facts"]
        local = facts["ordered_group"].index(facts["capture_rank"])
        assert list(facts["rank_input_shapes"][local]) == list(node.inputs[0].shape)
        assert list(facts["rank_output_shapes"][local]) == list(node.outputs[0].shape)
    _assert_v41_cp_key_aggregation(nodes)
