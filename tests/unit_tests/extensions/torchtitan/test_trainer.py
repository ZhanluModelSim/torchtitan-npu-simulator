# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
import types
from typing import Any

import pytest
import torch
from torchtitan.components.data.types import TokenizedTrainingMicrobatch

from torchtitan_npu.extensions.torchtitan import trainer as trainer_module


def test_trainer_config_revalidates_after_swap_optimizer_override():
    from torchtitan.config.override import OverrideConfig, apply_overrides

    from torchtitan_npu.override.common.optimizer import OptimizerStateSwapContainer
    from torchtitan_npu_recipes.tests.models.deepseek_v4 import deepseek_v4_debugmodel

    config = deepseek_v4_debugmodel()
    apply_overrides(OverrideConfig(imports=["torchtitan_npu.override.common.optimizer.swap_optimizer"]), config)

    config.__post_init__()

    assert isinstance(config.optim.optimizer, OptimizerStateSwapContainer.Config)


@pytest.mark.parametrize(
    "allow_hf32",
    [False, True],
    ids=("disabled", "enabled"),
)
def test_set_allow_hf32_updates_all_backends(monkeypatch, allow_hf32):
    fake_torch_npu = types.SimpleNamespace(
        npu=types.SimpleNamespace(
            matmul=types.SimpleNamespace(allow_hf32=None),
            conv=types.SimpleNamespace(allow_hf32=None),
            aclnn=types.SimpleNamespace(allow_hf32=None),
        )
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

    trainer_module.set_allow_hf32(allow_hf32)

    assert fake_torch_npu.npu.matmul.allow_hf32 is allow_hf32
    assert fake_torch_npu.npu.conv.allow_hf32 is allow_hf32
    assert fake_torch_npu.npu.aclnn.allow_hf32 is allow_hf32


@pytest.mark.parametrize("rank", [0, 1])
def test_training_engine_groups_prequantize_warnings_per_stage(monkeypatch, rank):
    from torchtitan.training_engine import TrainingEngine

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for layer in model.layers:
        layer.attention = torch.nn.Module()
        layer.attention.wkv = torch.nn.Linear(2, 2)
        layer.attention.wkv.weight.weight_config = types.SimpleNamespace(fsdp_prequantize=True)

    def initialize(engine, **kwargs):
        engine.model_parts = [model]

    monkeypatch.setattr(TrainingEngine, "_initialize_model", initialize)
    engine = object.__new__(trainer_module.TrainingEngineEx)
    engine.config = trainer_module.TrainerEx.Config(model=None)
    engine.config.extension.quantization.enable_quantized_training = True
    engine.config.extension.quantization.enable_fsdp_prequantize = True
    mesh = types.SimpleNamespace(get_local_rank=lambda: rank)
    engine.parallelism_context = types.SimpleNamespace(get_optional_mesh=lambda axis: mesh if axis == "dp" else None)
    engine._initialize_model(hf_assets_path="")
    first, second = (layer.attention.wkv for layer in model.layers)
    name, seen = first._fsdp_prequantize_diagnostics
    assert name == "layers.*.attention.wkv"
    assert second._fsdp_prequantize_diagnostics[0] == name
    assert second._fsdp_prequantize_diagnostics[1] is seen
    if rank == 0:
        assert seen == set()
        seen.add("previous run")
        engine._initialize_model(hf_assets_path="")
        assert first._fsdp_prequantize_diagnostics[1] == set()
    else:
        assert seen is None


def test_training_engine_bridges_compile_model_before_super_init(monkeypatch):
    from dataclasses import dataclass

    from torchtitan.training_engine import TrainingEngine

    from torchtitan_npu.config import CompileConfig, ModelCompileConfig

    @dataclass
    class _ModelCfg:
        block_compile: ModelCompileConfig | None = None

    seen: list[ModelCompileConfig | None] = []
    monkeypatch.setattr(
        TrainingEngine,
        "_initialize_model",
        lambda self, *, hf_assets_path, create_seed_checkpoint=False: seen.append(self.model_config.block_compile),
    )

    def _make_engine(compile_cfg, model_cfg, *, graph=False):
        engine = object.__new__(trainer_module.TrainingEngineEx)
        engine.config = types.SimpleNamespace(compile=compile_cfg, _supports_graph_compile=graph)
        engine.model_config = model_cfg
        engine.parallelism_context = types.SimpleNamespace(pp_enabled=False)
        return engine

    source_model = _ModelCfg()
    compile_model = ModelCompileConfig(backend="aot_eager")
    engine = _make_engine(CompileConfig(model=compile_model), source_model)
    engine._initialize_model(hf_assets_path="")
    assert seen == [compile_model]
    assert source_model.block_compile is None

    # GraphTrainer must bypass eager bridging.
    seen.clear()
    graph_engine = _make_engine(CompileConfig(model=compile_model), _ModelCfg(), graph=True)
    graph_engine._initialize_model(hf_assets_path="")
    assert seen == [None]

    # Conflicting model.block_compile and non-empty compile.components must fail fast.
    with pytest.raises(ValueError, match="Conflicting"):
        _make_engine(
            CompileConfig(model=compile_model),
            _ModelCfg(block_compile=ModelCompileConfig(backend="inductor")),
        )._initialize_model(hf_assets_path="")

    with pytest.raises(ValueError, match="local_compile_regions"):
        _make_engine(CompileConfig(components=["loss"]), _ModelCfg())._initialize_model(hf_assets_path="")


def test_document_flops_follow_metrics_window_and_sum_over_dp(monkeypatch):
    # Use a large per-pair cost so the logged DP sum exceeds int64.
    cost = 10**18

    def attention_flops(positions):
        return int((positions + 1).sum()) * cost

    dp_mesh = object()
    parallel = types.SimpleNamespace(dp_enabled=True, get_mesh={"dp": dp_mesh}.__getitem__)
    metrics = types.SimpleNamespace(
        step_last_log=3,
        should_log=lambda step: step == 6,
        num_flops_per_token=1,
        ntokens_since_last_log=0,
        data_loading_times=[],
    )
    trainer: Any = object.__new__(trainer_module.TrainerEx)
    trainer.gradient_accumulation_steps = trainer.num_pp_microbatches = 1
    trainer.metrics_processor = metrics
    trainer.engine = types.SimpleNamespace(num_completed_steps=3, parallelism_context=parallel, device="cpu")
    trainer._attention_flops = attention_flops
    trainer._parameter_flops_per_token = 100
    reductions = []

    def reduce(totals, mesh, extra_pg):
        assert mesh is dp_mesh and extra_pg is None
        # The other seven ranks each contribute (cost + 100) over 12 slots.
        high, low = divmod(7 * (cost + 100), 1 << 32)
        reductions.append(totals)
        return totals + torch.tensor([high, low, 7 * 12], dtype=torch.int64)

    monkeypatch.setattr(trainer_module, "dist_sum_tensor", reduce)

    def consume(positions, padding, *, fail=False):
        tokens = torch.tensor(positions)
        mask = torch.tensor(padding, dtype=torch.bool)
        microbatch = TokenizedTrainingMicrobatch(
            input=tokens,
            labels=torch.full_like(tokens, -100),
            positions=tokens,
            padding_mask=mask,
            routing_token_counts=(~mask).sum().reshape(1),
            loss_token_counts=torch.tensor(0),
        )
        with trainer._document_flops_window():
            if metrics.step_last_log == trainer.engine.num_completed_steps:
                metrics.ntokens_since_last_log = 0
                metrics.data_loading_times.clear()
            metrics.ntokens_since_last_log += tokens.numel()
            metrics.data_loading_times.append(0.1)
            assert list(trainer.step_batches([microbatch])) == [microbatch]
            if fail:
                raise RuntimeError("transient")
        trainer.engine.num_completed_steps += 1

    consume([0, 1, 2, 3, 4, 5], [False] * 6)
    # Validation closes the window. Step 5 includes padding slots in both 3-slot segments.
    metrics.step_last_log = 4
    consume([0, 1, 2, 0, 1, 2], [False, False, True, False, False, True])
    assert not reductions

    # A failed mid-window step must restore step 5's counts and the prior rate.
    with pytest.raises(RuntimeError, match="transient"):
        consume([0, 1, 2, 3, 4, 5], [False] * 6, fail=True)
    assert metrics.num_flops_per_token == 1
    assert metrics.ntokens_since_last_log == 6
    assert len(metrics.data_loading_times) == 1

    consume([0, 1, 2, 3, 4, 5], [False] * 6)
    expected_flops = (12 + 21 + 7) * cost + (6 + 6 + 7) * 100
    assert len(reductions) == 2
    assert reductions[0].tolist() == reductions[1].tolist()
    assert expected_flops > torch.iinfo(torch.int64).max
    assert metrics.num_flops_per_token == expected_flops // (8 * 12)
