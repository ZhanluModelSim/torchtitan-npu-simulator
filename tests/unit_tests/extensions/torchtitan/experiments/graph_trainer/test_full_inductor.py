# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer import fsdp_passes, runner


@pytest.mark.parametrize("base", ["default", "mutation-functionalization"])
def test_full_inductor_preserves_base_pipeline(monkeypatch, base):
    from torchtitan.experiments.graph_trainer.spmd_graph_builder import construct_joint_train_step_passes

    from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer import inductor_passes, passes
    from torchtitan_npu_recipes.tests.graph_trainer import deepseek_v4_1 as recipes

    monkeypatch.setattr(passes, "is_a5", lambda: True)
    config = recipes.graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a5_multimodal_ga1_full_inductor()
    ctx = SimpleNamespace(pp_enabled=False, dp_shard=8, dp_replicate=1)
    assert config.compile.pass_pipeline == "mutation-functionalization"
    config.compile.pass_pipeline = base
    passes.configure_full_inductor(config, ctx)
    assert passes.uses_full_inductor(config)
    pipeline = construct_joint_train_step_passes(SimpleNamespace(state_fqns=[]), config, parallelism_context=ctx)
    assert pipeline[-1].func is inductor_passes.compile_full_inductor
    names = [getattr(fn, "func", fn).__name__ for fn in pipeline]
    tag = names.index("tag_with_memory_policy_pass")
    functionalize = "functionalize_recompute_mutations_pass"
    assert [i for i, name in enumerate(names) if name == functionalize] == ([] if base == "default" else [tag + 1])
    config.compile.inductor_compilation = "regional"
    with pytest.raises(ValueError, match="inductor_compilation"):
        construct_joint_train_step_passes(None, config, parallelism_context=ctx)


def test_rejects_separate_loss_intervals():
    from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer.inductor_passes import _model_regions

    graph = torch.fx.Graph()
    value = graph.placeholder("x")
    for scope in ("layers.0", "loss", "layers.1", "loss", "layers.0"):
        value = graph.call_function(torch.neg, (value,))
        value.meta["custom"] = {"module_fqn": scope}
    graph.output(value)
    with pytest.raises(ValueError, match="Multiple"):
        _model_regions(graph)


@pytest.mark.parametrize("boxed", [False, True])
def test_explicit_model_regions_keep_chunk_loss_in_parent(monkeypatch, boxed):
    from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer import inductor_passes as compiler

    graph = torch.fx.Graph()
    x = value = graph.placeholder("x")
    sample = torch.tensor([2.0])
    scopes = ["lm_head", "layers.0", "lm_head", "loss", "layers.0", "lm_head"]
    for scope in scopes:
        value = graph.call_function(torch.neg, (value,))
        value.meta.update(custom={"module_fqn": scope}, val=sample)
    graph.output((value, x))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    expected = gm(sample)
    calls = []

    def compile_region(module, inputs, *, backward, **kwargs):
        calls.append((backward, [n.meta["custom"]["module_fqn"] for n in module.graph.nodes if n.target is torch.neg]))
        return compiler._compile_backward(module, inputs, {}) if backward else module

    def standalone(module, inputs, **kwargs):
        (args,) = module.graph.find_nodes(op="placeholder")
        assert args.meta["steal_arg"] and len(inputs) == 1
        module.graph.lint()
        return module

    monkeypatch.setattr(compiler, "_compile_model_region", compile_region)
    monkeypatch.setattr(torch._inductor, "standalone_compile", standalone)
    result = compiler.compile_full_inductor(gm, (sample,), engram_options={}, boxed_codegen=boxed)
    assert calls == [(False, scopes[:2]), (True, scopes[4:])]
    assert [n.meta["custom"]["module_fqn"] for n in result.graph.nodes if n.target is torch.neg] == scopes[2:4]
    torch.testing.assert_close(result([sample] if boxed else sample), expected)


def test_full_inductor_rounds_storage_casts_only_during_compilation(monkeypatch):
    from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer import inductor_passes as compiler

    original = Mock(return_value="compute")
    overrides = SimpleNamespace(to_dtype=original)
    package = "torch_npu._inductor.ascendc"
    ops = SimpleNamespace(cast=lambda x, dst: x.to(dst))
    monkeypatch.setitem(sys.modules, package, SimpleNamespace(asc_ops=ops))
    monkeypatch.setitem(sys.modules, package + ".asc_overrides", SimpleNamespace(NPUOverrides=overrides))
    monkeypatch.setitem(sys.modules, package + ".npu", SimpleNamespace(NpuWrapperCodeGen=Mock()))

    def lower(module, inputs, *, inductor_configs, boxed_codegen):
        assert inductor_configs["emulate_precision_casts"]
        assert overrides.to_dtype(inputs[0], torch.bfloat16) == "compute"
        return overrides.to_dtype(inputs[0], torch.bfloat16, use_compute_types=False)

    monkeypatch.setattr(compiler, "full_inductor_compilation_pass", lower)
    x = torch.tensor([1.001, 2.013])
    result = compiler._compile_model_region(None, (x,), inductor_configs=None, engram_options={})
    torch.testing.assert_close(result, x.bfloat16().float(), rtol=0, atol=0)
    assert overrides.to_dtype is original


def test_mixed_gather_aligns_ranks_and_restores_input_order(monkeypatch):
    bf16, fp32 = torch.ones(3, dtype=torch.bfloat16), torch.ones(2)

    def pack(inputs, group, world_size, dtype, out_dtypes, rank):
        assert out_dtypes == [torch.float32, torch.bfloat16, torch.bfloat16]
        assert inputs[0] is fp32 and inputs[1] is bf16
        assert inputs[2].numel() == 1 and inputs[2].item() == 0
        return inputs

    monkeypatch.setattr(fsdp_passes, "_ORIGINAL_PACK", pack)
    first, second = fsdp_passes._pack_mixed_all_gather([bf16, fp32], "0", 8, torch.uint8, [bf16.dtype, fp32.dtype], 1)
    assert first is bf16 and second is fp32


@pytest.mark.parametrize("full_inductor", [False, True])
def test_v41_graph_runtime_binds_block_mx_shared_w13(monkeypatch, full_inductor):
    quant = pytest.importorskip("torchao_npu.quantization.quant_configs")
    from torchao_npu.ops import block_mx_ops

    swap = Mock(activation_config=quant.MXQuantizeConfig(), weight_config=quant.BlockMXQuantizeConfig())
    model, config = Mock(layers={"0": Mock()}), Mock()
    config.feed_forward.shared_experts.w13._torchao_npu_config = swap
    model.config.layers = [config]
    proj = model.layers["0"].feed_forward.shared_experts.w13
    proj._flatten_weight_and_bias.side_effect = lambda w, b: (w, b)
    mm = Mock()
    monkeypatch.setattr(block_mx_ops, "to_block_mx_then_mm", mm)
    runtime = Mock(is_spmd=True, num_microbatches=1)
    handlers = {"fb": runtime._handle_forward_backward}
    runtime.schedule._comp_type_to_function_map = handlers
    runner.configure_v41_graph_runtime(runtime, model, quantized=True, full_inductor=full_inductor)
    x, weight = torch.ones(2, 4), torch.arange(24.0).reshape(6, 4)
    assert proj._linear(x, weight, None) is mm.return_value
    torch.testing.assert_close(mm.call_args.args[1], weight.T)
    assert mm.call_args.args[2:] == (swap.activation_config, swap.weight_config)
    assert (handlers["fb"] is not runtime._handle_forward_backward) == full_inductor


def test_empty_local_grad_is_preserved_but_excluded_from_foreach(monkeypatch):
    grads = [torch.empty(0, 4), torch.ones(3, 4)]
    params = [torch.nn.Parameter(torch.empty_like(g)) for g in grads]
    stage = Mock(state=Mock(trainable_params=params))
    graphs = Mock(param_grads_for_accumulation=list)
    monkeypatch.setattr(runner, "_can_batch_copy", lambda param, grad: True)
    copy = Mock(wraps=torch._foreach_copy_)
    monkeypatch.setattr(torch, "_foreach_copy_", copy)
    runner._accumulate_single_microbatch_grads(stage, graphs, grads)
    copy.assert_called_once()
    assert [t.shape for t in copy.call_args.args[1]] == [(3, 4)]
    torch.testing.assert_close([p.grad for p in params], grads)
