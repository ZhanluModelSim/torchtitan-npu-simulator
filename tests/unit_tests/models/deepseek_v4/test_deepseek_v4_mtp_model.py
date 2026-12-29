# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.models.deepseek_v3.mtp import MTPDecoder
from torchtitan.models.deepseek_v4.attention import HeavilyCompressedAttention, SlidingWindowAttention
from torchtitan.models.deepseek_v4.mtp import MTPBlock

from tests.unit_tests.models.mtp_test_utils import (
    PACKED_POSITIONS,
    SEQ_LEN,
    VOCAB_SIZE,
    assert_packed_mtp_training_v04,
    build_cpu_model,
    preprocess_v04,
)
from torchtitan_npu.models.common.linear import SharedLinear
from torchtitan_npu.models.deepseek_v4.attention import Attention, CompressedSparseAttention
from torchtitan_npu.models.deepseek_v4.compressor import InnerIndexer
from torchtitan_npu.models.deepseek_v4.flavors import _make_dsv4_config
from torchtitan_npu.models.deepseek_v4.mtp import MTPChunkedLossWrapper
from torchtitan_npu.models.deepseek_v4.state_dict_adapter import (
    DeepSeekV4StateDictAdapter,
)


def _build_model_config(
    *,
    compress_ratios=(1, 1, 1),
    rope_head_dim=4,
    original_seq_len=SEQ_LEN,
    num_mtp_layers=1,
):
    return _make_dsv4_config(
        dim=32,
        n_layers=3,
        vocab_size=VOCAB_SIZE,
        n_heads=4,
        head_dim=8,
        rope_head_dim=rope_head_dim,
        q_lora_rank=16,
        o_lora_rank=8,
        n_groups=2,
        compress_ratios=compress_ratios,
        window_size=SEQ_LEN,
        norm_eps=1e-6,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        moe_inter_dim=16,
        num_experts=2,
        num_shared_experts=1,
        top_k=1,
        n_hash_layers=0,
        route_norm=False,
        route_scale=1.0,
        load_balance_coeff=1e-3,
        hc_mult=2,
        sinkhorn_iters=2,
        hc_eps=1e-6,
        max_seq_len=SEQ_LEN,
        compress_rope_theta=10000.0,
        original_seq_len=original_seq_len,
        num_mtp_layers=num_mtp_layers,
    )


def test_deepseek_v4_mtp_model_supports_packed_sequences():
    assert_packed_mtp_training_v04(build_cpu_model(_build_model_config()))


def test_deepseek_v4_mtp_metadata_includes_uncompressed_plan():
    model = build_cpu_model(
        _build_model_config(
            compress_ratios=(128, 128, 4),
            rope_head_dim=8,
            original_seq_len=65536,
        )
    )
    tokens = torch.arange(SEQ_LEN) % VOCAB_SIZE
    labels = (tokens + 1) % VOCAB_SIZE
    positions = torch.arange(SEQ_LEN)

    inputs, _, extra_kwargs = preprocess_v04(model, tokens, labels, positions)

    # One entry per geometry: the stack's ratios -- the MTP depths' uncompressed one included --
    # are one map key each, and each entry carries only its own ratio's plan.
    entries = extra_kwargs["attention_metadata"]

    ratio_by_backend = {
        SlidingWindowAttention: 1,
        CompressedSparseAttention: 4,
        HeavilyCompressedAttention: 128,
    }
    assert len(entries) == 3
    assert {ratio_by_backend[key] for key in entries} == {1, 4, 128}
    output = model(inputs, **extra_kwargs)
    assert isinstance(output, tuple) and len(output) == 2
    main_attention = model.layers["2"].attention
    mtp_attention = model.mtp_layers[0].attention
    assert isinstance(main_attention.indexer.inner_indexer, InnerIndexer)
    assert isinstance(main_attention.inner_attention, CompressedSparseAttention)
    assert isinstance(mtp_attention, Attention) and isinstance(mtp_attention.inner_attention, SlidingWindowAttention)
    assert getattr(mtp_attention, "indexer", None) is None
    assert type(model.mtp_layers[0]) is MTPBlock
    assert type(model).preprocess_inputs is MTPDecoder.preprocess_inputs


@pytest.mark.parametrize("num_mtp_layers", [1, 2], ids=["one-depth", "two-depths"])
def test_deepseek_v4_mtp_model_supports_chunked_loss(num_mtp_layers):
    model = build_cpu_model(_build_model_config(num_mtp_layers=num_mtp_layers))
    tokens = torch.arange(SEQ_LEN) % VOCAB_SIZE
    positions = PACKED_POSITIONS.clone()
    labels = (tokens + 1) % VOCAB_SIZE
    tokens, labels, extra_kwargs = preprocess_v04(model, tokens, labels, positions)
    assert "mtp_batch" not in extra_kwargs
    object.__setattr__(model, "_skip_lm_head", True)
    hc_transitions = []

    def record_hc_transition(module, args, result):
        hc_transitions.append((args[1], result[0]))

    handles = [layer.register_forward_hook(record_hc_transition) for layer in model.mtp_layers]
    try:
        output = model(tokens, **extra_kwargs)
    finally:
        for handle in handles:
            handle.remove()
    for depth in range(1, num_mtp_layers):
        assert hc_transitions[depth][0] is hc_transitions[depth - 1][1]

    assert isinstance(output, tuple) and len(output) == num_mtp_layers + 1
    assert all(item.shape[0] == SEQ_LEN for item in output)

    loss_fn = MTPChunkedLossWrapper(
        MTPChunkedLossWrapper.Config(
            num_chunks=2,
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=VOCAB_SIZE),
        )
    )
    loss_fn.set_lm_head(model.lm_head)
    counts = torch.tensor([SEQ_LEN - 2 * depth for depth in range(num_mtp_layers + 1)])
    expected_loss = sum(
        (1.0 if depth == 0 else 0.3 / num_mtp_layers)
        * torch.nn.functional.cross_entropy(model.lm_head(hidden).float(), target, reduction="sum")
        / count
        for depth, (hidden, target, count) in enumerate(zip(output, labels, counts, strict=True))
    )
    loss, _ = loss_fn(output, labels, counts)
    torch.testing.assert_close(loss, expected_loss)

    loss.backward()
    for layer in model.mtp_layers:
        assert layer.e_proj.weight.grad is not None
        assert layer.e_proj.weight.grad.count_nonzero()


def test_deepseek_v4_mtp_gradient_isolation_detaches_shared_parameters():
    config = _build_model_config()
    config.mtp_isolate_gradients = True
    model = build_cpu_model(config)

    assert isinstance(model.lm_head, SharedLinear)
    tokens = torch.arange(SEQ_LEN) % VOCAB_SIZE
    labels = (tokens + 1) % VOCAB_SIZE
    tokens, _, extra_kwargs = preprocess_v04(model, tokens, labels, PACKED_POSITIONS.clone())

    output = model(tokens, **extra_kwargs)
    sum(item.square().sum() for item in output[1:]).backward()

    for name, parameter in model.named_parameters():
        if not name.startswith("mtp_layers."):
            assert parameter.grad is None or not parameter.grad.count_nonzero(), name
    assert model.mtp_layers[0].e_proj.weight.grad is not None


def test_deepseek_v4_mtp_state_dict_round_trip():
    model_config = _build_model_config()
    model = build_cpu_model(model_config)
    local_state_dict = {
        key: value.detach().clone() for key, value in model.state_dict().items() if key.startswith("mtp_layers.0.")
    }
    required_local_prefixes = (
        "mtp_layers.0.attention.",
        "mtp_layers.0.hc_attn_pre.",
        "mtp_layers.0.hc_ffn_pre.",
        "mtp_layers.0.hc_head.",
        "mtp_layers.0.feed_forward.router.",
        "mtp_layers.0.feed_forward.shared_experts.",
        "mtp_layers.0.feed_forward.routed_experts.",
    )
    assert all(any(key.startswith(prefix) for key in local_state_dict) for prefix in required_local_prefixes)

    adapter = DeepSeekV4StateDictAdapter(model_config, hf_assets_path=None)
    hf_state_dict = adapter.to_hf(local_state_dict)
    required_hf_keys = {
        "mtp.0.e_proj.weight",
        "mtp.0.h_proj.weight",
        "mtp.0.enorm.weight",
        "mtp.0.hnorm.weight",
        "mtp.0.norm.weight",
        "mtp.0.hc_head_fn",
        "mtp.0.attn.wq_a.weight",
        "mtp.0.ffn.gate.weight",
        "mtp.0.ffn.shared_experts.w1.weight",
        "mtp.0.ffn.experts.0.w1.weight",
    }
    assert required_hf_keys <= hf_state_dict.keys()
    assert all(key.startswith("mtp.0.") for key in hf_state_dict)

    restored_state_dict = adapter.from_hf(hf_state_dict)
    assert restored_state_dict.keys() == local_state_dict.keys()
    for key, expected in local_state_dict.items():
        torch.testing.assert_close(
            restored_state_dict[key],
            expected,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize(
    ("method_name", "key"),
    (
        ("from_hf", "mtp.1.e_proj.weight"),
        ("to_hf", "mtp_layers.1.e_proj.weight"),
    ),
)
def test_deepseek_v4_mtp_state_dict_rejects_invalid_depth(method_name, key):
    model_config = _build_model_config()
    adapter = DeepSeekV4StateDictAdapter(model_config, hf_assets_path=None)

    with pytest.raises(ValueError, match="not present"):
        getattr(adapter, method_name)({key: torch.ones(1)})


def test_deepseek_v4_without_mtp_returns_main_logits():
    config = _build_model_config(num_mtp_layers=0)
    config.mtp_layers = None
    model = build_cpu_model(config)
    tokens = torch.arange(SEQ_LEN) % VOCAB_SIZE
    inputs, labels, kwargs = preprocess_v04(model, tokens, (tokens + 1) % VOCAB_SIZE, PACKED_POSITIONS.clone())
    output = model(inputs, **kwargs)
    assert model.mtp_layers is None
    assert isinstance(output, torch.Tensor)
    assert output.shape == (SEQ_LEN, VOCAB_SIZE)
    torch.nn.functional.cross_entropy(output.float(), labels).backward()
    assert model.lm_head.weight.grad is not None


def test_deepseek_v4_isolated_chunked_loss_preserves_main_gradients():
    config = _build_model_config(num_mtp_layers=2)
    config.mtp_isolate_gradients = True
    model = build_cpu_model(config)
    model._skip_lm_head = True
    tokens = torch.arange(SEQ_LEN) % VOCAB_SIZE
    inputs, labels, kwargs = preprocess_v04(model, tokens, (tokens + 1) % VOCAB_SIZE, PACKED_POSITIONS.clone())
    output = model(inputs, **kwargs)
    counts = torch.tensor([SEQ_LEN, SEQ_LEN - 2, SEQ_LEN - 4])
    # Save the main-only gradients, then compare after all objectives backpropagate.
    main_loss = (
        torch.nn.functional.cross_entropy(model.lm_head(output[0]).float(), labels[0], reduction="sum") / counts[0]
    )
    main_loss.backward(retain_graph=True)
    expected_grads = {
        name: param.grad.clone()
        for name, param in model.named_parameters()
        if not name.startswith("mtp_layers.") and param.grad is not None
    }
    model.zero_grad(set_to_none=True)
    loss_fn = MTPChunkedLossWrapper(
        MTPChunkedLossWrapper.Config(
            num_chunks=2,
            mtp_isolate_gradients=True,
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=VOCAB_SIZE),
        )
    )
    loss_fn.set_lm_head(model.lm_head)
    loss, _ = loss_fn(output, labels, counts)
    loss.backward()
    for name, param in model.named_parameters():
        if name.startswith("mtp_layers."):
            continue
        if name in expected_grads:
            torch.testing.assert_close(param.grad, expected_grads[name], rtol=1e-5, atol=1e-6)
        else:
            assert param.grad is None or not param.grad.count_nonzero(), name
    for layer in model.mtp_layers:
        assert layer.e_proj.weight.grad is not None
        assert layer.e_proj.weight.grad.count_nonzero()


@pytest.fixture
def expert_mesh(single_rank_spmd):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    # FSDP requires distinct process groups for dense and expert mesh info.
    group = dist.new_group(backend="gloo")
    try:
        yield DeviceMesh.from_group(group, "cpu", mesh_dim_names=("edp_shard",))
    finally:
        dist.destroy_process_group(group)


@pytest.mark.parametrize("chunked", [False, True])
def test_mtp_fsdp_gather_schedule(single_rank_spmd, expert_mesh, chunked):
    from torchtitan.models.deepseek_v4.model import apply_fsdp_to_mtp_decoder

    model = build_cpu_model(_build_model_config(num_mtp_layers=2))
    model._skip_lm_head = chunked
    tokens = torch.arange(SEQ_LEN) % VOCAB_SIZE
    inputs, _, kwargs = preprocess_v04(model, tokens, (tokens + 1) % VOCAB_SIZE, PACKED_POSITIONS.clone())
    with torch.no_grad():
        expected = model(inputs, **kwargs)

    # Use real CPU FSDP units and exercise 0.4.0's explicit EP prefetch chain.
    apply_fsdp_to_mtp_decoder(
        model,
        single_rank_spmd.get_mesh("dp_shard"),
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        pp_enabled=False,
        ep_degree=2,
        edp_mesh=expert_mesh,
    )
    first_groups = model.layers["0"]._get_fsdp_state()._fsdp_param_groups
    (embedding,) = model.tok_embeddings._get_fsdp_state()._fsdp_param_groups
    events = []

    def record_embedding(module, args, output):
        events.append((any(g._all_gather_result is not None for g in first_groups), embedding.is_unsharded))

    def record_norm(module, args, output):
        if chunked:
            # Check before root forward can force-complete the norm/head group.
            assert not module._get_fsdp_state()._modules_to_run_forward
        events.append("norm")

    model.tok_embeddings.register_forward_hook(record_embedding)
    model.norm.register_forward_hook(record_norm)
    model.lm_head.register_forward_hook(lambda *_: events.append("head"))
    for _ in range(2):
        events.clear()
        actual = model(inputs, **kwargs)
        torch.testing.assert_close(actual, expected)
        assert events == [(True, False), (False, True), (False, True), "norm"] + ([] if chunked else ["head"])
        assert not embedding.is_unsharded
        assert all(g._all_gather_result is None for g in first_groups)
        sum(item.sum() for item in actual).backward()


@torch.no_grad()
def _check_mtp_forward_update(config, dp_mesh, expert_mesh, *, chunked):
    from torchtitan.models.deepseek_v3.mtp import apply_fsdp_to_mtp_decoder

    model = build_cpu_model(config).eval()
    reference = build_cpu_model(config).eval()
    model._skip_lm_head = reference._skip_lm_head = chunked
    tokens = torch.arange(SEQ_LEN) % VOCAB_SIZE
    inputs, labels, kwargs = preprocess_v04(model, tokens, (tokens + 1) % VOCAB_SIZE, torch.arange(SEQ_LEN))
    apply_fsdp_to_mtp_decoder(
        model,
        dp_mesh,
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        pp_enabled=False,
        reshard_after_forward_policy="always",
        ep_degree=2,
        edp_mesh=expert_mesh,
    )
    first = model(inputs, **kwargs)
    is_v3 = isinstance(model, MTPDecoder)
    if chunked and not is_v3:
        loss_fn = MTPChunkedLossWrapper(
            MTPChunkedLossWrapper.Config(num_chunks=2, loss_fn=CrossEntropyLoss.Config(global_vocab_size=VOCAB_SIZE))
        )
        loss_fn.set_lm_head(model.lm_head)
        counts = torch.tensor([SEQ_LEN - depth for depth in range(len(labels))])
        loss, _ = loss_fn(first, labels, counts)
        assert torch.isfinite(loss)

    # No backward or reset between forwards. A pending gather would hide this update.
    target = model.norm if is_v3 else model.layers["0"]
    expected_target = reference.norm if is_v3 else reference.layers["0"]
    assert all(group._all_gather_result is None for group in target._get_fsdp_state()._fsdp_param_groups)
    for param in target.parameters():
        param.to_local().mul_(0.75)
    for param in expected_target.parameters():
        param.mul_(0.75)
    expected = reference(inputs, **kwargs)
    assert not torch.equal(first[0], expected[0])
    torch.testing.assert_close(model(inputs, **kwargs), expected, rtol=0, atol=0)


def _run_mtp_forward_updates(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.deepseek_v3.flavors import _debugmodel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        dp_mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp_shard",))
        expert_mesh = DeviceMesh.from_group(dist.new_group(), "cpu", mesh_dim_names=("edp_shard",))
        v3 = _debugmodel("flex", num_mtp_layers=2, seq_len=SEQ_LEN, parallelism=ParallelismConfig())
        v3.layers = v3.layers[:2]
        for chunked in (False, True):
            _check_mtp_forward_update(v3, dp_mesh, expert_mesh, chunked=chunked)

        for chunked, tied, isolated in [(False, True, True), (True, True, False), (True, False, False)]:
            v4 = _build_model_config(num_mtp_layers=2)
            v4.enable_weight_tying = tied
            v4.mtp_isolate_gradients = isolated
            _check_mtp_forward_update(v4, dp_mesh, expert_mesh, chunked=chunked)
    finally:
        dist.destroy_process_group()


def test_mtp_fsdp_forward_only_weight_updates(tmp_path):
    torch.multiprocessing.spawn(_run_mtp_forward_updates, args=((tmp_path / "gloo-init").as_uri(),), nprocs=2)
