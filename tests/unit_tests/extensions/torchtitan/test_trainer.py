# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import sys
import types

import pytest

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
