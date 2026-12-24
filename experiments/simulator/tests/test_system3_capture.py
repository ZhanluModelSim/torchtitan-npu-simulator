# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""System3 Flash capture contracts: reference eager operators, gradients and memory."""

from collections import Counter

import pytest
from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.runner import simulate
from torchtitan_simulator.validation import validate_workload

from torchtitan_npu.models.system3.model import GDN2Attention

# Debug-model geometry (torchtitan_npu.models.system3.config_registry, the
# reference smoke_test config): hidden=128, vocab=512, 12 physical blocks
# looped twice, [ISA, GDN2 x 3] units, 4 experts top-2 + 1 shared in a
# 48-wide latent, Engram on layers 1/5/9 (orders [2], 2 heads x 64 rows x
# 16 dim — each module executes twice per pass with the block loop), mHC
# hc_mult=2 x branch 1024, FP32 parameters. The multimodal flavor adds the
# four encoders (image 64, audio/point3d/haptic).
# Engram runs the official host-table paradigm: the three hash tables are
# CPU-resident (device "cpu" in the parameter layouts, excluded from the
# device persistent bytes and the dense gradient contract), each pass
# gathers rows on the host and moves them over as visible transfers, EP>1
# routes the lookups through the production all-to-all exchange, and the
# tables train through owner-local sparse gradients fed to SparseAdam.
_TEXT_PARAMS = 13_886_412
_TEXT_PARAM_TENSORS = 373
_ENGRAM_TABLE_PARAMS = 3 * 2 * 64 * 16
_TEXT_DENSE_PARAMS = _TEXT_PARAMS - _ENGRAM_TABLE_PARAMS
_TEXT_DENSE_TENSORS = 370
_MM_PARAMS = 14_214_060
_MM_PARAM_TENSORS = 440
_MM_DENSE_PARAMS = _MM_PARAMS - _ENGRAM_TABLE_PARAMS
_MM_DENSE_TENSORS = 437


def _table_host_transfers(nodes):
    """The visible rows H2D transfers of the host hash tables."""
    return [
        n
        for n in nodes
        if n.annotations["raw_op_type"] == "simulator.engram_h2d.default"
        and n.annotations.get("module_path", "").endswith("engram.hash_tables.0")
    ]


def test_system3_param_formula_matches_reference_smoke_geometry():
    # The reference smoke_test counts 14,148,524 parameters with a tied LM
    # head; the capture flavor keeps the head untied (+512 x 128). Encoder
    # towers and stem convs match the reference exactly (no conv biases).
    assert _MM_PARAMS == 14_148_524 + 512 * 128
    # The encoder towers over the untied text backbone.
    assert _MM_PARAMS - _TEXT_PARAMS == 327_648
    # The dense contract excludes exactly the three host tables.
    assert _TEXT_DENSE_PARAMS == _TEXT_PARAMS - _ENGRAM_TABLE_PARAMS
    assert _TEXT_DENSE_TENSORS == _TEXT_PARAM_TENSORS - 3
    assert _MM_DENSE_PARAMS == _MM_PARAMS - _ENGRAM_TABLE_PARAMS
    assert _MM_DENSE_TENSORS == _MM_PARAM_TENSORS - 3


def test_system3_text_capture_reaches_iteration_with_reference_operators():
    workload = simulate(SimulationConfig(config="system3_debugmodel_text", seq_len=16))
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]
    nodes = [n for template in workload.step_templates.values() for n in template.nodes.values()]
    counts = Counter(n.annotations["raw_op_type"] for n in nodes)
    # The compatibility layer installs the system3 virtual fusions and the
    # npu_rms_norm recipe: the per-token delta-rule loop collapses into
    # ``virt.gdn2_chunked`` (absorbing the eager pad/mask branches),
    # the MoE FFN activation collapses into ``virt.swiglu_clamp``
    # (absorbing silu/gelu), the ISA top-K selection and the selected-key
    # attention core collapse into ``virt.isa_indexer`` /
    # ``isa_sparse_attention`` (absorbing the indexer topk/softmax and the
    # gather/score/combine einsums), and the reference RMSNorm math
    # dispatches as ``npu_rms_norm``.  The remaining eager operators (MoE
    # routing topk, grouped GEMMs, router softmax) keep their counts.
    assert counts["virt.gdn2_chunked.default"] == 18
    assert counts["virt.gdn2_chunked_backward.default"] == 18
    assert counts["virt.swiglu_clamp.default"] == 36
    assert counts["virt.swiglu_clamp_backward.default"] == 36
    assert counts["virt.isa_indexer.default"] == 4
    assert counts["virt.isa_indexer_grad.default"] == 4
    assert counts["virt.isa_sparse_attention.default"] == 6
    assert counts["virt.isa_sparse_attention_grad.default"] == 6
    assert counts["npu.npu_rms_norm.default"] == 225
    assert counts["npu.npu_rms_norm_backward.default"] == 225
    assert counts["aten.constant_pad_nd.default"] == 0
    assert counts["aten.masked_fill_.Scalar"] == 0
    assert counts["aten.silu.default"] == 0
    assert counts["aten.topk.default"] == 18
    assert counts["aten._grouped_mm.default"] == 162
    assert counts["aten._softmax.default"] == 18
    # The tok embedding is the only dense lookup left: the six per-pass
    # Engram table executions no longer dispatch per-head F.embedding; each
    # one gathers its rows on the host instead, leaving a host-scratch
    # ``empty`` and a visible rows H2D ``simulator::engram_h2d`` per execution.
    assert counts["aten.embedding.default"] == 1
    assert counts["aten.embedding_dense_backward.default"] == 1
    assert counts["aten.empty.memory_format"] == 6
    transfers = _table_host_transfers(nodes)
    assert len(transfers) == 6
    assert {n.attrs["layer"] for n in transfers} == {"layers.1", "layers.5", "layers.9"}
    assert {n.attrs["target_device"] for n in transfers} == {"meta"}
    # No foreign virtual fusions: the only virtual ops are this workspace's
    # virt family (the shared swiglu boundary included), and they are the
    # only nodes carrying ``tensor_semantics`` schema attributes.
    assert not any(raw.startswith(("multi_head_moe_sim.", "dsv41_sim.", "sys2mot_sim.")) for raw in counts)
    semantic_nodes = [n for n in nodes if "tensor_semantics" in n.attrs]
    assert {n.annotations["raw_op_type"] for n in semantic_nodes} == {
        "virt.gdn2_chunked.default",
        "virt.gdn2_chunked_backward.default",
        "virt.swiglu_clamp.default",
        "virt.swiglu_clamp_backward.default",
        "virt.isa_indexer.default",
        "virt.isa_indexer_grad.default",
        "virt.isa_sparse_attention.default",
        "virt.isa_sparse_attention_grad.default",
        "virt.sparse_adam_update.default",
        "virt.mhc_sinkhorn.default",
        "virt.mhc_sinkhorn_backward.default",
        "virt.engram_hash_gate.default",
        "virt.engram_hash_gate_backward.default",
        "virt.engram_hash.default",
    }
    gradients = workload.iteration.schedule.annotations["gradient_validation"]
    # Only the dense parameters carry the gradient contract; the three host
    # tables reach SparseAdam through their pending sparse gradients.
    assert len(gradients) == _TEXT_DENSE_TENSORS
    assert not any("hash_tables" in name for name in gradients)
    groups = workload.iteration.schedule.annotations["optimizer_parameter_groups"]
    sparse_groups = [group for group in groups if group["algorithm"] == "SparseAdam"]
    assert len(sparse_groups) == 1
    assert len(sparse_groups[0]["parameter_names"]) == 3
    memory = workload.iteration.schedule.annotations["memory_plan"]
    # The CPU tables are not device-persistent; only the dense parameters
    # hold device residency.
    assert memory.persistent_param_bytes == _TEXT_DENSE_PARAMS * 4
    # Native fused AdamW keeps two FP32 moments and one device FP32 step
    # scalar per participating dense parameter; the host tables hold their
    # SparseAdam moments host-side and stay out of the device budget.
    assert memory.optimizer_state_bytes == _TEXT_DENSE_PARAMS * 8 + _TEXT_DENSE_TENSORS * 4
    # The sparse update actually executes: one declared SparseAdam update per
    # table, with captured state materialization and pending-gradient
    # consumption behind the dense gradient exemption (PR #24 review).
    assert counts["virt.sparse_adam_update.default"] == 3
    layouts = workload.iteration.schedule.annotations["parameter_layouts"]
    evidence = workload.iteration.schedule.annotations["sparse_optimizer_validation"]
    assert set(evidence) == {name for name in layouts if "hash_tables" in name}
    assert all({"exp_avg", "exp_avg_sq"} <= set(record["state_keys"]) for record in evidence.values())
    assert all(record["pending_consumed"] for record in evidence.values())


def test_system3_full_ac_recomputes_forward_math():
    workload = simulate(
        SimulationConfig(config="system3_debugmodel_text", seq_len=16, activation_checkpoint_mode="full")
    )
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]
    nodes = [n for template in workload.step_templates.values() for n in template.nodes.values()]
    counts = Counter(n.annotations["raw_op_type"] for n in nodes)
    # Full AC recomputes the forward inside backward: the forward-only math
    # doubles (topk/indexer, grouped GEMMs, softmax, router math, and the
    # virtual fusion forward stems), while the backward-side counts keep
    # their single-pass population.
    assert counts["virt.gdn2_chunked.default"] == 36
    assert counts["virt.gdn2_chunked_backward.default"] == 18
    assert counts["virt.swiglu_clamp.default"] == 72
    assert counts["virt.swiglu_clamp_backward.default"] == 36
    assert counts["virt.isa_indexer.default"] == 8
    assert counts["virt.isa_indexer_grad.default"] == 4
    assert counts["virt.isa_sparse_attention.default"] == 12
    assert counts["virt.isa_sparse_attention_grad.default"] == 6
    assert counts["npu.npu_rms_norm.default"] == 449
    assert counts["npu.npu_rms_norm_backward.default"] == 225
    assert counts["aten.topk.default"] == 36
    assert counts["aten._grouped_mm.default"] == 216
    assert counts["aten._softmax.default"] == 36
    # Full AC replays the Engram host lookups with the recompute: the
    # tok embedding stays single (outside the checkpointed blocks).
    assert counts["aten.embedding.default"] == 1
    assert counts["aten.empty.memory_format"] == 12
    assert len(_table_host_transfers(nodes)) == 12
    gradients = workload.iteration.schedule.annotations["gradient_validation"]
    assert len(gradients) == _TEXT_DENSE_TENSORS


def test_system3_multimodal_capture_includes_encoder_gradients():
    workload = simulate(SimulationConfig(config="system3_debugmodel_multimodal", seq_len=16))
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]
    gradients = workload.iteration.schedule.annotations["gradient_validation"]
    # 370 dense backbone + 67 encoder parameter tensors — the reference smoke
    # counts exactly 67 encoder grads as well; the host tables stay outside
    # the dense gradient contract.
    assert len(gradients) == _MM_DENSE_TENSORS
    nodes = [n for template in workload.step_templates.values() for n in template.nodes.values()]
    counts = Counter(n.annotations["raw_op_type"] for n in nodes)
    # The encoders are plain bidirectional blocks (qkv bmm attention + gelu
    # MLP) behind Conv/patch stems; the modality type lookup joins the
    # sequence (backbone lookups + one per modality segment).  The encoder
    # attention runs as ``npu_fusion_attention`` (8 forward + 8 gradient
    # stems), and the backbone ISA units fuse into the virtual selection and
    # selected-key boundaries, so the softmax count keeps only the eager
    # router math.
    assert counts["npu.npu_fusion_attention.default"] == 8
    assert counts["npu.npu_fusion_attention_grad.default"] == 8
    assert counts["virt.isa_indexer.default"] == 4
    assert counts["virt.isa_sparse_attention.default"] == 6
    # tok embedding + one modality-segment lookup per encoder; the Engram
    # per-head lookups are host gathers now.
    assert counts["aten.embedding.default"] == 5
    assert counts["aten._softmax.default"] == 18  # eager router math only
    assert counts["aten.gelu.default"] == 13  # encoder MLP activations stay eager
    assert counts["aten.empty.memory_format"] == 6
    assert len(_table_host_transfers(nodes)) == 6
    memory = workload.iteration.schedule.annotations["memory_plan"]
    assert memory.persistent_param_bytes == _MM_DENSE_PARAMS * 4
    assert memory.optimizer_state_bytes == _MM_DENSE_PARAMS * 8 + _MM_DENSE_TENSORS * 4


def test_system3_ep2_dispatches_all_to_all_and_reaches_iteration():
    workload = simulate(
        SimulationConfig(
            config="system3_debugmodel_text",
            seq_len=16,
            world_size=2,
            expert_parallel_degree=2,
        )
    )
    result = validate_workload(workload)
    assert result["graph_acyclic"] and result["peak_storage_unique"]
    nodes = [n for template in workload.step_templates.values() for n in template.nodes.values()]
    counts = Counter(n.annotations["raw_op_type"] for n in nodes)
    # 9 MoE layers x (dispatch + combine paths) carry the latent pair per
    # exchange; the routed grouped GEMM count is unchanged (per-rank local
    # experts shrink with EP, the per-layer GEMM count does not). The Engram
    # lookups join the routed path: 6 table executions x the production
    # counts/ids/rows exchange triple adds 18 more all-to-alls, and the
    # captured sparse lifecycle adds the owner-local backward row exchange
    # per execution (6 more) plus one EP-group row-square all-reduce for the
    # combined clip norm (PR #24 review).
    assert counts["_c10d_functional.all_to_all_single.default"] == 114
    assert counts["_c10d_functional.all_reduce.default"] == 1
    engram_a2a = [
        n
        for n in nodes
        if n.annotations["raw_op_type"] == "_c10d_functional.all_to_all_single.default"
        and "engram" in n.annotations.get("module_path", "")
    ]
    assert len(engram_a2a) == 24
    transfers = _table_host_transfers(nodes)
    assert len(transfers) == 6
    assert {n.attrs["layer"] for n in transfers} == {"layers.1", "layers.5", "layers.9"}
    assert {n.attrs["target_device"] for n in transfers} == {"meta"}
    assert counts["aten._grouped_mm.default"] == 162
    gradients = workload.iteration.schedule.annotations["gradient_validation"]
    assert len(gradients) == _TEXT_DENSE_TENSORS
    # The tables shard their rows over EP: 128 flat rows / 2 = 64 local rows
    # on each owner. The capture build keeps the weight on the ambient meta
    # device (the host-offload flag carries the production CPU residency);
    # it stays outside FSDP and outside every counted device byte total.
    layouts = workload.iteration.schedule.annotations["parameter_layouts"]
    table_layouts = {name: layout for name, layout in layouts.items() if "hash_tables" in name}
    assert len(table_layouts) == 3
    assert all(layout["device"] == "meta" for layout in table_layouts.values())
    assert all(layout["residency"] == "host" for layout in table_layouts.values())
    assert all(tuple(layout["local_shape"]) == (64, 16) for layout in table_layouts.values())
    # The routed path accumulates and updates the sparse gradients too: the
    # balanced-exchange lookup keeps the formal autograd boundary, so every
    # table holds pending evidence and executes its SparseAdam update.
    assert counts["virt.sparse_adam_update.default"] == 3
    evidence = workload.iteration.schedule.annotations["sparse_optimizer_validation"]
    # Evidence keys follow the SparseAdam group naming (stable canonical FQNs;
    # master's cross-EP-topology checkpoint scheme keeps shard identity in
    # tensor metadata, not the name), so they reconcile against the declared
    # sparse parameters, not the logical layout names.
    sparse_groups = [
        group
        for group in workload.iteration.schedule.annotations["optimizer_parameter_groups"]
        if group["algorithm"] == "SparseAdam"
    ]
    sparse_group_names = sparse_groups[0]["parameter_names"]
    assert set(evidence) == set(sparse_group_names)
    assert all({"exp_avg", "exp_avg_sq"} <= set(record["state_keys"]) for record in evidence.values())
    assert all(record["pending_consumed"] for record in evidence.values())


def _torch_numel(shape):
    result = 1
    for dim in shape:
        result *= dim
    return result


def test_system3_replicated_small_params_all_reduce_instead_of_padded_shards():
    """Replicate+AR placement for the dim-0 padding bloat (owner-approved set).

    Dim-0 FSDP pads every parameter with ``dim0 % fsdp_world != 0`` in every
    all-gather/reduce-scatter of its unit; at the production geometry
    (preview40t_l20, dp_shard 1024) the padding audit flags 183 parameters
    worth 59.45 GB/step, dominated by the multimodal ``pos_embed`` tables
    (1024x padded: 25.8/19.3/12.9 GB/step), ``modality_type_embedding``
    (204.8x) and the GDN2 ``da_proj`` (5.33x per layer). They ride a
    replicated FSDP unit (``shard_mesh_size=1``) instead: stored whole with no
    all-gather, gradients summed by one all-reduce over the DP mesh. The
    ratio-1.33 encoder weights (replicate all-reduce exactly equals the
    padded all-gather+reduce-scatter), the sub-2 MiB/step padding tail
    (``da_norm``, ``mix_weights``, the encoder norms and stems) and the
    unpadded router stay dim-0 sharded.
    """
    workload = simulate(
        SimulationConfig(
            config="system3_debugmodel_multimodal",
            seq_len=16,
            world_size=8,
            expert_parallel_degree=2,
        )
    )
    nodes = [n for template in workload.step_templates.values() for n in template.nodes.values()]
    counts = Counter(n.annotations["raw_op_type"] for n in nodes)
    # The dense all-gather/reduce-scatter chain keeps its unit counts (the
    # replicated units dispatch no all-gather), and the EP exchanges and the
    # host-sparse clip all-reduce are untouched.
    assert counts["c10d._allgather_base_.default"] == 89
    assert counts["c10d._reduce_scatter_base_.default"] == 25
    assert counts["_c10d_functional.all_to_all_single.default"] == 114
    assert counts["_c10d_functional.all_reduce.default"] == 1

    # One gradient all-reduce per FSDP unit carrying replicated params:
    # 9 GDN2 blocks (da_proj) + the root (the three pos_embed tables and the
    # modality type embedding), each over the whole DP mesh.
    events = workload.iteration.schedule.annotations["communication_events"]
    replicate_ars = [
        event for event in events if event["comm_primitive"] == "allreduce" and event["gradient_reduction"]
    ]
    assert counts["c10d.allreduce_.default"] == 10
    assert len(replicate_ars) == 10
    for event in replicate_ars:
        assert event["comm_dim"] == event["group_name"] == "dp_replicate"
        assert event["comm_ranks"] == [list(range(8))]

    # The replicated parameters store the full fp32 parameter (no dim-0
    # sharding, no padding) with a Replicate placement.
    layouts = workload.iteration.schedule.annotations["parameter_layouts"]
    for name, original_shape in (
        ("modality_encoder.image_encoder.pos_embed", (1, 64, 64)),
        ("modality_encoder.audio_encoder.pos_embed", (1, 64, 48)),
        ("modality_encoder.haptic_encoder.pos_embed", (1, 64, 48)),
        ("modality_encoder.modality_type_embedding.weight", (5, 128)),
        ("layers.1.attention.da_proj.weight", (12, 128)),
    ):
        layout = layouts[name]
        assert layout["original_shape"] == original_shape
        assert layout["local_shape"] == original_shape
        assert layout["placements"] == "(Replicate(),)"
        assert layout["storage_bytes"] == _torch_numel(original_shape) * 4
    # The excluded parameters keep their dim-0 shards (no padding-free ride).
    for name, expected_local0 in (
        ("layers.1.attention.da_norm.weight", 2),
        ("layers.0.moe.router.router_weight", 16),
        ("layers.0.hc_pre_attn.mix_weights", 1),
    ):
        layout = layouts[name]
        assert layout["placements"] == "(Shard(dim=0),)"
        assert layout["local_shape"][0] == expected_local0
    # The replicated parameters still register dense gradients.
    gradients = workload.iteration.schedule.annotations["gradient_validation"]
    assert len(gradients) == _MM_DENSE_TENSORS


def test_system3_rejects_tensor_parallel_at_config_level():
    with pytest.raises(NotImplementedError, match="tensor parallelism"):
        simulate(
            SimulationConfig(
                config="system3_debugmodel_text",
                seq_len=16,
                world_size=2,
                tensor_parallel_degree=2,
            )
        )


def test_system3_rejects_context_parallel():
    with pytest.raises(NotImplementedError, match="context parallel"):
        simulate(
            SimulationConfig(
                config="system3_debugmodel_text",
                seq_len=16,
                world_size=2,
                context_parallel_degree=2,
            )
        )


def test_system3_preset_rejects_mtp_modules():
    from torchtitan_npu.models.system3.config_registry import system3_debugmodel_text

    with pytest.raises(ValueError, match="no MTP modules"):
        system3_debugmodel_text(num_mtp_layers=1)


# ---------------------------------------------------------------------------
# Review regressions (PR #24): mask propagation, virtual-op value geometry
# and the shared fusion-attention fake contracts.
# ---------------------------------------------------------------------------


def _built_debugmodel():
    from torchtitan_npu.models.system3.config_registry import system3_configs

    return system3_configs["debugmodel_text"]().build()


def test_gdn2_block_call_forwards_padding_mask():
    """GDN2 layers own the block's attention slot directly; the uniform block
    call must land the mask in GDN2Attention.attention_mask (not kv_bufs)."""
    import torch

    model = _built_debugmodel()
    block = next(mod for name, mod in model.named_modules() if name.endswith("layers.2"))
    gdn2 = block.attention
    assert isinstance(gdn2, GDN2Attention)

    captured = {}
    original = gdn2.forward

    def spy(hidden_states, kv_bufs=None, attention_mask=None):
        captured["kv_bufs"] = kv_bufs
        captured["attention_mask"] = attention_mask
        return original(hidden_states, kv_bufs=kv_bufs, attention_mask=attention_mask)

    gdn2.forward = spy
    mask = torch.ones(2, 16, dtype=torch.bool)
    block(torch.zeros(2, 16, 128), None, None, mask)
    assert captured["attention_mask"] is mask
    assert captured["kv_bufs"] is None


def test_gdn2_delta_rule_scan_gates_state_writes_by_padding_mask():
    """Leading padding must not write the delta-rule state: with the mask,
    valid-position reads equal the outputs of the truncated sequence; without
    it, the garbage writes pollute the state and the reads drift."""
    import torch

    model = _built_debugmodel()
    gdn2 = next(mod for name, mod in model.named_modules() if name.endswith("layers.1.attention"))

    torch.manual_seed(3)
    b, s, lead = 1, 16, 4
    hidden = torch.randn(b, s, 128)
    mask = torch.ones(b, s, dtype=torch.bool)
    mask[:, :lead] = False

    def scan(sequence_length, sequence_mask):
        h = hidden[:, s - sequence_length :]
        q = gdn2.q_proj(h).view(b, sequence_length, gdn2.H, gdn2.d_k)
        k = gdn2.k_proj(h).view(b, sequence_length, gdn2.H, gdn2.d_k)
        v = gdn2.v_proj(h).view(b, sequence_length, gdn2.H, gdn2.d_v)
        alpha = torch.sigmoid(gdn2.alpha_gate(h).view(b, sequence_length, gdn2.H, gdn2.d_k))
        beta = gdn2.beta_gate(h).view(b, sequence_length, 2, gdn2.H, gdn2.d_state)
        da = torch.sigmoid(gdn2.da_norm(gdn2.da_proj(h)).view(b, sequence_length, gdn2.H, gdn2.d_a).mean(dim=-1))
        return gdn2._delta_rule_scan(q, k, v, alpha, beta[:, :, 0], beta[:, :, 1], da, sequence_mask)

    truncated = scan(s - lead, None)
    masked = scan(s, mask)
    unmasked = scan(s, None)

    assert torch.equal(masked[:, lead:], truncated)
    assert not torch.equal(unmasked[:, lead:], truncated)


def test_isa_sparse_attention_meta_output_follows_value_width():
    """The selected-key attention boundary declares value_head_dim outputs;
    the fake must allocate (b, s, heads, v_width), not the query width."""
    import torch
    from torchtitan_simulator.compat.system3_fusions import _isa_sparse_attention_meta

    b, s, heads, qk, value = 1, 8, 2, 8, 16
    q = torch.empty(b, s, heads, qk, dtype=torch.bfloat16, device="meta")
    k = torch.empty(b, s // 2, heads, qk, dtype=torch.bfloat16, device="meta")
    v = torch.empty(b, s // 2, heads, value, dtype=torch.bfloat16, device="meta")
    indices = torch.zeros(b, s, 4, dtype=torch.int64, device="meta")
    bias = torch.zeros(b, s, 4, dtype=torch.bfloat16, device="meta")

    out, lse = _isa_sparse_attention_meta(q, k, v, indices, bias, None, 0.25, 50.0, 2)
    assert out.shape == (b, s, heads, value)
    assert lse.shape == (b, heads, s)


def test_isa_sparse_attention_mask_excludes_padded_keys_before_clamp():
    """Eager selected-key attention (PR #24 review): the clamp runs before
    the padding fill, so masked keys contribute exactly zero weight and a
    row without a single valid key produces zeros instead of a uniform
    average (the reference clamps after the fill, which revives masked
    keys at the clamp value; owner-approved deviation)."""
    import torch

    from torchtitan_npu.models.system3.model import IndexedSparseAttention

    isa = IndexedSparseAttention(IndexedSparseAttention.Config(head_dim=8, softmax_clamp=50.0, compress_ratio=2))
    b, s, nh, hd, cl, topk = 2, 8, 2, 8, 4, 4
    torch.manual_seed(7)
    q = torch.randn(b, s, nh, hd)
    k = torch.randn(b, cl, nh, hd)
    v = torch.randn(b, cl, nh, hd)
    indices = torch.arange(cl).repeat(b, s, 1).reshape(b, s, cl)  # every query selects every grid key
    bias = torch.zeros(b, s, cl)
    # Batch 0 fully valid; batch 1 has every compressed-grid key padded.
    mask = torch.tensor([[True] * s, [False] * s])

    out = isa(q, k, v, indices, bias, mask)
    # Fully padded rows attend to nothing: zeros, not a uniform average.
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[1]) == 0

    # A masked key's value must not leak: perturbing the padded key of a
    # partially padded row leaves the output bit-identical. Tokens 6/7 pad
    # grid key 3.
    mask_partial = torch.tensor([[True, True, True, True, True, True, False, False]])
    k_perturbed = k.clone()
    k_perturbed[0, 3] *= 97.0
    v_perturbed = v.clone()
    v_perturbed[0, 3] = torch.randn(nh, hd) * 100.0
    base = isa(q[:1], k[:1], v[:1], indices[:1], bias[:1], mask_partial)
    perturbed = isa(q[:1], k_perturbed[:1], v_perturbed[:1], indices[:1], bias[:1], mask_partial)
    assert torch.equal(base, perturbed)

    # The clamp saturates: scores far beyond +-softmax_clamp stop mattering.
    q_hot = q.clone()
    q_hot[0, 0, 0, :] = 1e6
    q_hotter = q.clone()
    q_hotter[0, 0, 0, :] = 1e9
    hot = isa(q_hot, k, v, indices, bias, None)
    hotter = isa(q_hotter, k, v, indices, bias, None)
    assert torch.allclose(hot[0, 0], hotter[0, 0])


def test_fusion_attention_meta_follows_native_contracts():
    """The shared BSND fusion-attention fakes follow the native contracts:
    FP32 (B, N, S, 8) softmax statistics, GQA-operand backward geometry, and
    an explicit rejection of unequal head widths."""
    import pytest
    import torch
    from torchtitan_simulator.compat.attention import (
        _npu_fusion_attention_grad_meta,
        _npu_fusion_attention_meta,
    )

    q = torch.empty(1, 8, 4, 16, dtype=torch.bfloat16, device="meta")
    k = torch.empty(1, 8, 2, 16, dtype=torch.bfloat16, device="meta")
    v = torch.empty(1, 8, 2, 16, dtype=torch.bfloat16, device="meta")

    out, softmax_max, softmax_sum = _npu_fusion_attention_meta(q, k, v, 4, "BSND")[:3]
    assert out.shape == q.shape
    assert softmax_max.shape == (1, 4, 8, 8) and softmax_max.dtype == torch.float32
    assert softmax_sum.shape == (1, 4, 8, 8) and softmax_sum.dtype == torch.float32

    dy = torch.empty(1, 8, 4, 16, dtype=torch.bfloat16, device="meta")
    dq, dk, dv = _npu_fusion_attention_grad_meta(q, k, v, dy, 4, "BSND")[:3]
    assert dq.shape == q.shape
    assert dk.shape == k.shape
    assert dv.shape == v.shape

    v_wide = torch.empty(1, 8, 2, 32, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="equal query/key/value head dims"):
        _npu_fusion_attention_meta(q, k, v_wide, 4, "BSND")


def test_system3_rejects_full_dtensor_backend():
    """The spmd_types backend is the only supported one; full_dtensor's input
    path was removed stack-wide and the previously kept default-DTensor mesh
    branch was unreachable dead code (PR #24 review)."""
    from torchtitan.config import ParallelismConfig

    from torchtitan_npu.models.system3.parallelize import parallelize_system3

    parallelism = ParallelismConfig(data_parallel_shard_degree=1, spmd_backend="full_dtensor")
    with pytest.raises(NotImplementedError, match="spmd_types backend only"):
        parallelize_system3(
            None,
            parallel_dims=None,
            training=None,
            parallelism=parallelism,
            compile_config=None,
            ac_config=None,
            dump_folder=None,
        )


def _gdn2_independent_dims(d_k, d_v, d_state):
    """Build a GDN2Attention whose key/value/state widths are all free."""
    from torchtitan.models.common.linear import Linear

    from torchtitan_npu.models.system3.model import GDN2Attention, RopeGeometry, System3RMSNorm

    hidden, heads = 64, 2

    def linear(out):
        return Linear.Config(in_features=hidden, out_features=out, bias=False)

    config = GDN2Attention.Config(
        hidden_size=hidden,
        num_heads=heads,
        d_state=d_state,
        d_k=d_k,
        d_v=d_v,
        d_a=d_k,
        rope=RopeGeometry(max_seq_len=64),
        q_proj=linear(heads * d_k),
        k_proj=linear(heads * d_k),
        v_proj=linear(heads * d_v),
        o_proj=Linear.Config(in_features=heads * d_v, out_features=hidden, bias=False),
        alpha_gate=linear(heads * d_k),
        beta_gate=linear(2 * heads * d_state),
        da_proj=linear(heads * d_k),
        da_norm=System3RMSNorm.Config(dim=heads * d_k),
    )
    return config.build()


@pytest.mark.parametrize(
    ("d_k", "d_v", "d_state"),
    [(16, 24, 16), (24, 8, 16), (8, 8, 32)],
    ids=["dk-eq-ds", "dk-gt-ds-dv-lt-ds", "debug-geometry"],
)
def test_gdn2_delta_rule_scan_handles_independent_key_value_state_widths(d_k, d_v, d_state):
    """The key and value state conversions are independent: deriving the
    value conversion from the dk relation crashed on dk==ds/dv!=ds and
    dk>ds/dv<ds geometries (reference carries the same latent defect;
    owner-approved deviation, bitwise-identical on the debug geometry)."""
    import torch

    gdn2 = _gdn2_independent_dims(d_k, d_v, d_state)
    b, s, hidden = 1, 8, 64
    h = torch.randn(b, s, hidden)
    q = gdn2.q_proj(h).view(b, s, gdn2.H, gdn2.d_k)
    k = gdn2.k_proj(h).view(b, s, gdn2.H, gdn2.d_k)
    v = gdn2.v_proj(h).view(b, s, gdn2.H, gdn2.d_v)
    alpha = torch.sigmoid(gdn2.alpha_gate(h).view(b, s, gdn2.H, gdn2.d_k))
    beta = gdn2.beta_gate(h).view(b, s, 2, gdn2.H, gdn2.d_state)
    da = torch.sigmoid(gdn2.da_norm(gdn2.da_proj(h)).view(b, s, gdn2.H, gdn2.d_a).mean(dim=-1))
    out = gdn2._delta_rule_scan(q, k, v, alpha, beta[:, :, 0], beta[:, :, 1], da, None)
    assert out.shape == (b, s, gdn2.H, d_v)


def test_mixed_precision_mm_nodes_carry_compute_precision_fact():
    # PR #33 review: the lint-only import move (a7734892) dropped the
    # helper's final ``return "bfloat16"``, so the fact silently vanished
    # from every mixed projection and the cost model was left guessing.
    # Assert the helper directly and the attr on the captured engram kv
    # projections (fp32 host rows x bf16 parameter views).
    import torch
    from torchtitan_simulator.capture.dispatch_capture import (
        _MIXED_PRECISION_PROJECTIONS,
        _mixed_precision_compute,
    )

    f32 = torch.zeros(4, 8)
    bf16 = torch.zeros(8, 2, dtype=torch.bfloat16)
    assert _mixed_precision_compute("aten.mm.default", (f32, bf16)) == "bfloat16"
    assert _mixed_precision_compute("aten.mm.default", (bf16, f32)) == "bfloat16"
    assert _mixed_precision_compute("aten.mm.default", (bf16, bf16)) is None
    assert _mixed_precision_compute("aten.mm.default", (f32, f32)) is None
    assert _mixed_precision_compute("aten.mm.default", (f32, torch.zeros(8, 2, dtype=torch.float64))) is None

    workload = simulate(SimulationConfig(config="system3_debugmodel_text", seq_len=16))
    nodes = [n for template in workload.step_templates.values() for n in template.nodes.values()]
    mixed = [
        n
        for n in nodes
        if n.annotations["raw_op_type"] in _MIXED_PRECISION_PROJECTIONS and n.attrs.get("compute_precision")
    ]
    assert all(n.attrs["compute_precision"] == "bfloat16" for n in mixed)
    assert {"engram.key_proj", "engram.value_proj"} <= {
        ".".join(n.annotations["module_path"].split(".")[-2:]) for n in mixed
    }
    # 12 engram layers x (key, value) kv projections — the only mixed pair at
    # this geometry.
    assert len(mixed) == 24
