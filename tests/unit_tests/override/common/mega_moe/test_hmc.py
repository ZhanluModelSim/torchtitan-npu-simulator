# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import sys
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
import torch.distributed as dist
import torchtitan.distributed.parallelism_context as context_module
import torchtitan.distributed.spmd_types as spmd_runtime
from torch.distributed.tensor.debug import _clear_sharding_prop_cache
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.config import apply_overrides, derive
from torchtitan.distributed.parallelism_context import DistributedTopology, ParallelismContext
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear

from torchtitan_npu.override.common.mega_moe import MegaMoeRoutedExperts
from torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4_1 import (
    graph_trainer_deepseek_v4_1_debugmodel_text_hmc_megamoe,
)
from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import (
    deepseek_v4_1_debugmodel_text_hmc_megamoe,
)


def test_text_recipe_replaces_routed_experts_and_preserves_parameter_layout():
    config = deepseek_v4_1_debugmodel_text_hmc_megamoe()
    original = config.model.layers[0].feed_forward.routed_experts
    shared = config.model.layers[0].feed_forward.shared_experts

    apply_overrides(config.override, config)

    experts = config.model.layers[0].feed_forward.routed_experts
    assert isinstance(experts, MegaMoeRoutedExperts.Config)
    assert all(isinstance(layer.feed_forward.routed_experts, type(experts)) for layer in config.model.layers)
    assert config.model.layers[0].feed_forward.shared_experts is shared
    assert experts.w13 is original.w13
    assert experts.w2 is original.w2
    assert experts.sharding_config is original.sharding_config
    assert experts.precision == "bf16" and not experts.use_fx
    assert experts.top_k == 6
    assert experts.swiglu_limit == 10.0

    with torch.device("meta"):
        baseline = original.build()
        fused = experts.build()

    assert {name: weight.shape for name, weight in fused.state_dict().items()} == {
        name: weight.shape for name, weight in baseline.state_dict().items()
    }


@pytest.fixture
def fake_hmc_megamoe(monkeypatch):
    class FakeExecutor:
        """CPU stand-in for the external fused operator and workspace."""

        share_execution_resources = Mock()

        def __init__(self, **kwargs):
            self.options = kwargs

        def __call__(self, x, *, topk_ids, topk_weights, expert_weights):
            return self._execute(x, topk_ids, topk_weights, expert_weights, use_fx=False)

        def forward_fx(self, x, *, topk_ids, topk_weights, expert_weights):
            return self._execute(x, topk_ids, topk_weights, expert_weights, use_fx=True)

        def _execute(self, x, topk_ids, topk_weights, expert_weights, *, use_fx):
            self.use_fx = use_fx
            self.operands = (x, topk_ids, topk_weights, *expert_weights)
            gate_up, down = expert_weights
            return (x.float() * topk_weights + gate_up.float().sum() + down.float().sum()).to(x.dtype)

    module = SimpleNamespace(
        MegaMoeExperts=FakeExecutor,
        experimental=SimpleNamespace(MegaMoeTuningOptions=SimpleNamespace),
        MegaMoeRecomputeOptions=Mock(),
        MegaMoeNumericsOptions=Mock(),
        SwiGLUParameters=Mock(),
    )
    monkeypatch.setitem(sys.modules, "hyper_multicore", module)
    monkeypatch.setitem(sys.modules, "hyper_multicore.experimental", module.experimental)
    return module


@pytest.fixture
def registered_ep_group(monkeypatch):
    group = object()
    mesh = SimpleNamespace(get_group=lambda: group)
    monkeypatch.setattr(spmd_runtime, "_MESH_TLS", SimpleNamespace(sparse_mesh={"ep": mesh}))
    return group


@pytest.mark.parametrize("use_fx", [False, True], ids=["eager", "fx"])
def test_hmc_megamoe_forward_passes_eoi_weights_and_preserves_autograd(
    monkeypatch, fake_hmc_megamoe, registered_ep_group, use_fx
):
    monkeypatch.setattr(Module, "_parallelize", lambda self, context: None)
    original_ep_mesh = SimpleNamespace(get_group=lambda: object())
    context = SimpleNamespace(tp=1, cp=1, pp=1, ep=2, get_mesh=lambda _: original_ep_mesh)
    experts = MegaMoeRoutedExperts.Config(
        w13=GroupedLinear.Config(group_size=2, in_features=2, out_features=1, num_linears=2),
        w2=GroupedLinear.Config(group_size=2, in_features=1, out_features=2),
        top_k=1,
        swiglu_limit=10.0,
        use_fx=use_fx,
    ).build()
    experts._parallelize(context)
    with torch.no_grad():
        experts.w13.weight.copy_(torch.arange(8).view(2, 2, 1, 2))
        experts.w2.weight.fill_(1)
    x = torch.tensor([[2.0, 4.0]], requires_grad=True)
    scores = torch.tensor([[0.5]], requires_grad=True)
    ids = torch.tensor([[1]])

    output = experts(x, scores, ids, torch.tensor([0, 1]))
    output.sum().backward()

    executor = experts._executor
    assert executor.use_fx is use_fx
    assert "tuning_options" not in executor.options
    assert executor.options["ep_group"] is registered_ep_group
    fake_hmc_megamoe.SwiGLUParameters.assert_called_once_with(clamp_limit=10.0, clamp_after_silu=False)
    fake_hmc_megamoe.MegaMoeNumericsOptions.assert_called_once_with(apply_probs_before_fc2=True, token_reduction=None)
    fake_hmc_megamoe.MegaMoeExperts.share_execution_resources.assert_called_once_with([executor])
    _, received_ids, received_scores, w13, w2 = executor.operands
    assert received_ids is ids and received_scores is scores
    torch.testing.assert_close(w13, torch.arange(8, dtype=torch.bfloat16).view(2, 2, 2))
    torch.testing.assert_close(w2, torch.ones((2, 2, 1), dtype=torch.bfloat16))
    torch.testing.assert_close(output, torch.tensor([[33.0, 34.0]]))
    torch.testing.assert_close(x.grad, torch.full_like(x, 0.5))
    torch.testing.assert_close(scores.grad, torch.tensor([[6.0]]))
    torch.testing.assert_close(experts.w13.weight.grad, torch.full_like(experts.w13.weight, 2))
    torch.testing.assert_close(experts.w2.weight.grad, torch.full_like(experts.w2.weight, 2))


class _AlternativeGroupedLinearConfig(GroupedLinear.Config):
    """Stand-in for a projection config that changes the expert implementation."""


@pytest.mark.parametrize(
    "options, message",
    [
        ({"precision": "fp8"}, "Unsupported MegaMoE precision"),
        ({"use_fx": True, "forward_dispatch_dtype": "mxfp8"}, "require Block FP8"),
        ({"precision": "block_fp8", "token_reduction": "default"}, "require Block FP8"),
    ],
)
def test_hmc_rejects_unsupported_options(options, message):
    config = deepseek_v4_1_debugmodel_text_hmc_megamoe()
    config.override.imports = [("torchtitan_npu.override.common.mega_moe.hmc", options)]
    with pytest.raises(ValueError, match=message):
        apply_overrides(config.override, config)


@pytest.mark.parametrize(
    "invalid_setting, message",
    [
        pytest.param("router_scores", "requires clamped SwiGLU with pre-W2 router scores", id="post-w2-scores"),
        pytest.param("w13", "requires plain grouped linears and no expert output postprocessing", id="projection-type"),
    ],
)
def test_hmc_megamoe_override_rejects_unsupported_expert_config(invalid_setting, message):
    config = deepseek_v4_1_debugmodel_text_hmc_megamoe()
    experts = config.model.layers[0].feed_forward.routed_experts
    if invalid_setting == "router_scores":
        experts.token_dispatcher = replace(experts.token_dispatcher, absorb_router_scores=False)
    else:
        experts.w13 = derive(experts.w13, _AlternativeGroupedLinearConfig)

    with pytest.raises(ValueError, match=message):
        apply_overrides(config.override, config)


@pytest.mark.parametrize(
    "overrides, message",
    [
        pytest.param({"cp": 2}, "requires TP=CP=PP=1 and EP>1", id="cp2"),
        pytest.param({"ep": 3}, "expert count to be divisible by EP", id="uneven-experts"),
    ],
)
def test_hmc_megamoe_parallelize_rejects_unsupported_topology(overrides, message):
    config = deepseek_v4_1_debugmodel_text_hmc_megamoe()
    apply_overrides(config.override, config)
    with torch.device("meta"):
        experts = config.model.layers[0].feed_forward.routed_experts.build()
    context = SimpleNamespace(**({"tp": 1, "cp": 1, "pp": 1, "ep": 4} | overrides))

    with pytest.raises(ValueError, match=message):
        experts._parallelize(context)


@pytest.fixture
def cpu_ep_world(monkeypatch):
    assert not dist.is_initialized()
    _clear_sharding_prop_cache()
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    monkeypatch.setattr(context_module, "device_type", "cpu")
    monkeypatch.setattr(spmd_runtime, "_MESH_TLS", threading.local())
    try:
        yield
    finally:
        _clear_sharding_prop_cache()
        dist.destroy_process_group()


def test_hmc_megamoe_parallelize_preserves_local_spmd_contract(cpu_ep_world, fake_hmc_megamoe):
    config = deepseek_v4_1_debugmodel_text_hmc_megamoe()
    apply_overrides(config.override, config)
    context = ParallelismContext.from_config(config.parallelism, DistributedTopology(world_size=4), dump_folder="")
    context.build_mesh()
    with torch.device("meta"):
        experts = config.model.layers[0].feed_forward.routed_experts.build()
    forward_before = experts.forward

    with context.activate_spmd():
        experts._parallelize(context)
        assert experts._executor.options["ep_group"] is spmd_runtime.spmd_sparse_mesh()["ep"].get_group()

    assert experts.forward != forward_before
    assert isinstance(experts._executor, fake_hmc_megamoe.MegaMoeExperts)


def test_hmc_megamoe_layers_share_resources_in_parallelization_order(
    monkeypatch, fake_hmc_megamoe, registered_ep_group
):
    monkeypatch.setattr(Module, "_parallelize", lambda self, context: None)
    context = SimpleNamespace(tp=1, cp=1, pp=1, ep=2)
    config = MegaMoeRoutedExperts.Config(
        w13=GroupedLinear.Config(group_size=2, in_features=2, out_features=1, num_linears=2),
        w2=GroupedLinear.Config(group_size=2, in_features=1, out_features=2),
        top_k=1,
        swiglu_limit=10.0,
    )
    first, second = config.build(), config.build()
    first._parallelize(context)
    second._parallelize(context)
    share = fake_hmc_megamoe.MegaMoeExperts.share_execution_resources
    share.assert_not_called()
    inputs = (torch.ones((1, 2)), torch.ones((1, 1)), torch.tensor([[0]]), torch.tensor([1, 0]))

    second(*inputs)
    share.assert_called_once_with([first._executor, second._executor])
    first(*inputs)
    share.assert_called_once_with([first._executor, second._executor])

    next_first, next_second = config.build(), config.build()
    next_first._parallelize(context)
    next_second._parallelize(context)
    next_first(*inputs)
    first(*inputs)
    assert share.call_args_list == [
        call([first._executor, second._executor]),
        call([next_first._executor, next_second._executor]),
    ]


def test_graph_recipe_recomputes_hmc_megamoe_forward():
    config = graph_trainer_deepseek_v4_1_debugmodel_text_hmc_megamoe()
    apply_overrides(config.override, config)
    assert config.model.layers[0].feed_forward.routed_experts.use_fx
    assert config.compile.memory_policy == "full"
    assert not config.compile.full_recompute_save_ops
    assert not config.compile.ep_overlap.enabled
    assert "cudagraph_pass" in config.compile.disable_passes


def test_block_fp8_eio_weight_axes_and_gradients(monkeypatch, fake_hmc_megamoe, registered_ep_group):
    pytest.importorskip("torchao")
    block_mx = pytest.importorskip("torchao_npu.quantization.quant_primitives.block_mx")

    def quantize(weight, config):
        assert weight.is_contiguous() and not torch.is_grad_enabled()
        assert config.elem_dtype == torch.float8_e4m3fn and config.scale_alg == 0
        e, m, n = weight.shape
        row = torch.ones_like(weight, dtype=torch.float8_e4m3fn)
        return (
            row,
            torch.ones(e, m, n // 64, 2, dtype=torch.uint8),
            torch.zeros(e, m // 64, n, 2, dtype=torch.uint8),
        )

    monkeypatch.setattr(block_mx, "block_mx_quantize", quantize)
    monkeypatch.setattr(Module, "_parallelize", lambda self, context: None)
    experts = MegaMoeRoutedExperts.Config(
        w13=GroupedLinear.Config(group_size=2, in_features=64, out_features=128, num_linears=2),
        w2=GroupedLinear.Config(group_size=2, in_features=128, out_features=64),
        top_k=1,
        swiglu_limit=10.0,
        precision="block_fp8",
    ).build()
    experts._parallelize(SimpleNamespace(tp=1, cp=1, pp=1, ep=2))
    with torch.no_grad():
        for proj in (experts.w13, experts.w2):
            proj.weight.copy_(torch.arange(proj.weight.numel()).reshape_as(proj.weight) % 17)
    x = torch.ones(1, 64, requires_grad=True)
    scores = torch.tensor([[0.5]], requires_grad=True)
    result = experts(x, scores, torch.tensor([[0]]), torch.tensor([1, 0]))
    executor = experts._executor
    assert executor.options["precision"] == "block_fp8"
    assert executor.options["tuning_options"].forward_dispatch_dtype == "bf16"
    fake_hmc_megamoe.MegaMoeNumericsOptions.assert_called_once_with(
        apply_probs_before_fc2=True, token_reduction="default"
    )
    assert executor.options["numerics_options"] is fake_hmc_megamoe.MegaMoeNumericsOptions.return_value
    gate_up, down = executor.operands[-2:]
    torch.testing.assert_close(gate_up, experts.w13.weight.bfloat16().reshape(2, 256, 64).mT)
    torch.testing.assert_close(down, experts.w2.weight.bfloat16().mT)
    for root in (gate_up, down):
        e, m, n = root.shape
        assert root.qdata.float().eq(1).all()
        assert root.scale1.shape == (e, m, n // 64, 2)
        assert root.scale2.shape == (e, m // 64, n, 2)
    result.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 0.5))
    torch.testing.assert_close(scores.grad, torch.tensor([[64.0]]))
    for proj in (experts.w13, experts.w2):
        torch.testing.assert_close(proj.weight.grad, torch.full_like(proj.weight, 64))


def test_block_fp8_graph_selective_recompute(monkeypatch, fake_hmc_megamoe, registered_ep_group):
    monkeypatch.setattr(Module, "_parallelize", lambda self, context: None)
    experts = MegaMoeRoutedExperts.Config(
        w13=GroupedLinear.Config(group_size=2, in_features=64, out_features=128, num_linears=2),
        w2=GroupedLinear.Config(group_size=2, in_features=128, out_features=64),
        top_k=1,
        swiglu_limit=10.0,
        precision="block_fp8",
        use_fx=True,
    ).build()
    experts._parallelize(SimpleNamespace(tp=1, cp=1, pp=1, ep=2))
    fake_hmc_megamoe.MegaMoeNumericsOptions.assert_called_once_with(apply_probs_before_fc2=True, token_reduction=None)
    assert experts._executor.options["tuning_options"].forward_dispatch_dtype == "bf16"
    fake_hmc_megamoe.MegaMoeRecomputeOptions.assert_called_once_with(permute=True, activation=True)
    assert experts._executor.options["recompute_options"] is fake_hmc_megamoe.MegaMoeRecomputeOptions.return_value

    x = torch.ones(1, 64, requires_grad=True)
    scores = torch.tensor([[0.5]], requires_grad=True)
    result = experts(x, scores, torch.tensor([[0]]), torch.tensor([1, 0]))
    gate_up, down = experts._executor.operands[-2:]
    assert experts._executor.use_fx is True
    assert not hasattr(gate_up, "qdata") and not hasattr(down, "qdata")
    torch.testing.assert_close(gate_up, experts.w13.weight.bfloat16().reshape(2, 256, 64).mT)
    torch.testing.assert_close(down, experts.w2.weight.bfloat16().mT)
    result.sum().backward()
    for proj in (experts.w13, experts.w2):
        torch.testing.assert_close(proj.weight.grad, torch.full_like(proj.weight, 64))


@pytest.mark.parametrize(
    ("hidden", "inter"),
    [pytest.param(32, 64, id="hidden"), pytest.param(64, 32, id="intermediate")],
)
def test_block_fp8_rejects_dimensions_not_divisible_by_64(hidden, inter):
    with pytest.raises(ValueError, match="divisible by 64"):
        MegaMoeRoutedExperts.Config(
            w13=GroupedLinear.Config(group_size=2, in_features=hidden, out_features=inter, num_linears=2),
            w2=GroupedLinear.Config(group_size=2, in_features=inter, out_features=hidden),
            top_k=1,
            swiglu_limit=10.0,
            precision="block_fp8",
        ).build()


def test_block_fp8_graph_recipe(monkeypatch):
    pytest.importorskip("torchao")
    pytest.importorskip("torchao_npu")
    from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter
    from torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4 import (
        graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5_fp8_hmc_megamoe,
    )

    monkeypatch.setattr("torchtitan_npu.override.common.swiglu_group._ensure_cann_ops_loaded", lambda: None)
    cfg = graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5_fp8_hmc_megamoe()
    quant = cfg.extension.quantization
    assert quant.recipe == "all_block_fp8"
    cfg.model = apply_quantization_converter(cfg.model, quant, override_config=cfg.override)
    apply_overrides(cfg.override, cfg)
    for layer in cfg.model.layers:
        experts = layer.feed_forward.routed_experts
        assert isinstance(experts, MegaMoeRoutedExperts.Config)
        assert experts.use_fx and experts.precision == "block_fp8"
        assert type(experts.w13) is type(experts.w2) is GroupedLinear.Config


def test_block_fp8_compile_recipe(monkeypatch):
    pytest.importorskip("torchao")
    pytest.importorskip("torchao_npu")
    from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter
    from torchtitan_npu.override.deepseek_v4_1 import mhc as v41_mhc
    from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import (
        deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile_hmc_megamoe,
    )

    monkeypatch.setattr("torchtitan_npu.override.common.swiglu_group._ensure_cann_ops_loaded", lambda: None)
    monkeypatch.setattr(v41_mhc, "_require_premix_operator", lambda: None)
    cfg = deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile_hmc_megamoe()
    assert cfg.model.block_compile is not None
    assert cfg.activation_remat.save_regions == ["*megamoe*"]
    assert cfg.training.enable_activation_offload and cfg.training.activation_offload_block_input
    assert cfg.training.activation_offload_regions == []
    cfg.model = apply_quantization_converter(cfg.model, cfg.extension.quantization, override_config=cfg.override)
    apply_overrides(cfg.override, cfg)
    for layer in cfg.model.layers:
        experts_cfg = layer.feed_forward.routed_experts
        assert isinstance(experts_cfg, MegaMoeRoutedExperts.Config)
        assert experts_cfg.use_fx and experts_cfg.precision == "block_fp8"
        assert experts_cfg.forward_dispatch_dtype == "mxfp8"
        assert experts_cfg.token_reduction == "default"
        assert type(experts_cfg.w13) is type(experts_cfg.w2) is GroupedLinear.Config


def test_configure_dispatchers_for_compile_prepares_only_moe_routed_experts(
    monkeypatch, fake_hmc_megamoe, registered_ep_group
):
    monkeypatch.setattr(Module, "_parallelize", lambda self, context: None)
    from torchtitan.models.common.moe import MoE

    from torchtitan_npu.override.common.token_dispatcher import configure_dispatchers_for_compile

    experts_cfg = MegaMoeRoutedExperts.Config(
        w13=GroupedLinear.Config(group_size=2, in_features=64, out_features=128, num_linears=2),
        w2=GroupedLinear.Config(group_size=2, in_features=128, out_features=64),
        top_k=1,
        swiglu_limit=10.0,
        precision="block_fp8",
        use_fx=True,
        forward_dispatch_dtype="mxfp8",
        token_reduction="default",
    )
    context = SimpleNamespace(tp=1, cp=1, pp=1, ep=2)
    first, second = experts_cfg.build(), experts_cfg.build()
    first._parallelize(context)
    assert first._executor.options["tuning_options"].forward_dispatch_dtype == "mxfp8"
    fake_hmc_megamoe.MegaMoeNumericsOptions.assert_called_once_with(
        apply_probs_before_fc2=True, token_reduction="default"
    )
    fake_hmc_megamoe.MegaMoeRecomputeOptions.assert_called_once_with(permute=True, activation=True)
    second._parallelize(context)

    def _wrap_moe(routed_experts: torch.nn.Module) -> MoE:
        moe = object.__new__(MoE)
        torch.nn.Module.__init__(moe)
        moe.routed_experts = routed_experts
        return moe

    unrelated = torch.nn.Module()
    unrelated.prepare_for_compile = Mock()
    model = torch.nn.ModuleList([_wrap_moe(first), _wrap_moe(second), unrelated])
    configure_dispatchers_for_compile(model, eager_all_to_all=False)
    fake_hmc_megamoe.MegaMoeExperts.share_execution_resources.assert_called_once_with(
        [first._executor, second._executor]
    )
    unrelated.prepare_for_compile.assert_not_called()
