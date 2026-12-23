# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the NPU conversion at the upstream recipe loader boundary."""

import sys
import types

from torchtitan.config import ConfigLoader
from torchtitan.trainer import Trainer

from torchtitan_npu.config import OptimConfig, OptimizerConfig, TrainingConfig
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx


def test_loader_converts_upstream_recipe_before_applying_launch_options(monkeypatch, tmp_path):
    module = types.ModuleType("_npu_config_loader_recipe")
    module.recipe = lambda: Trainer.Config(model=None)
    monkeypatch.setitem(sys.modules, module.__name__, module)

    config = ConfigLoader().load(["--module", module.__name__, "--config", "recipe", "--output-dir", str(tmp_path)])

    assert isinstance(config, TrainerEx.Config)
    assert isinstance(config.optim, OptimConfig)
    assert isinstance(config.optim.optimizer, OptimizerConfig)
    assert isinstance(config.training, TrainingConfig)
    assert config.compile is None
    assert config.dump_folder == str(tmp_path)


def test_loader_preserves_upstream_ema_config(monkeypatch):
    from torchtitan.components.optim import EMA, Optim

    module = types.ModuleType("_npu_config_loader_ema_recipe")
    module.recipe = lambda: Trainer.Config(model=None, optim=Optim.Config(ema=EMA.Config(decays=[0.9])))
    monkeypatch.setitem(sys.modules, module.__name__, module)

    config = ConfigLoader().load(["--module", module.__name__, "--config", "recipe"])

    assert isinstance(config, TrainerEx.Config)
    assert type(config.optim.ema) is EMA.Config
    assert config.optim.ema.decays == [0.9]
