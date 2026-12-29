# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from dataclasses import dataclass, field
from typing import ClassVar, cast

from torchtitan.config import derive
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer

from torchtitan_npu.config import (
    OptimizerConfig,
)
from torchtitan_npu.extensions.torchtitan.experiments import graph_trainer
from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer import GraphTrainerEx, NPUGraphTrainingEngine
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx, TrainingEngineEx
from torchtitan_npu.models.deepseek_v4_1.engram.core import EngramTable
from torchtitan_npu.models.deepseek_v4_1.engram.host import HostEngramTable
from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model, DeepSeekV41MultimodalModel
from torchtitan_npu.models.deepseek_v4_1.optimizer import EngramTableOptimizerConfig
from torchtitan_npu.patches.torchtitan.experiments.graph_trainer import GraphTrainerCompileConfig


def _validate_engram_ema(config: object) -> None:
    """Reject Engram+EMA combinations across config build, direct Trainer init, and overrides."""
    optim = getattr(config, "optim", None)
    model = getattr(config, "model", None)
    if (
        getattr(optim, "ema", None) is not None
        and isinstance(model, DeepSeekV41Model.Config)
        and any(layer.engram is not None for layer in model.layers)
    ):
        raise NotImplementedError("EMA is not supported when DeepSeek-V4.1 Engram layers are enabled")


class DeepSeekV41TrainingEngine(TrainingEngineEx):
    def __init__(self, config, *args, **kwargs) -> None:
        # Re-validate after Trainer.__init__ applies config.override.imports
        # and before initializing distributed runtime or building optimizers/EMA.
        _validate_engram_ema(config)
        super().__init__(config, *args, **kwargs)


class DeepSeekV41Trainer(TrainerEx):
    """Build the V4.1 optimizer for the configured Engram tables."""

    engine_cls = DeepSeekV41TrainingEngine

    @dataclass(kw_only=True, slots=True)
    class Config(TrainerEx.Config):
        """Expose the model switch while DeepSeekV41Model.Config is suppressed from the CLI."""

        engram_enabled: bool = True

        def __post_init__(self) -> None:
            assert self.model is not None and isinstance(self.model, DeepSeekV41Model.Config)
            if not self.engram_enabled:
                model = copy.deepcopy(self.model)
                self.model = model
                assert isinstance(model, DeepSeekV41Model.Config)
                # Remove the HostSparse capability together with Engram.
                optimizer = derive(copy.deepcopy(self.optim.optimizer), OptimizerConfig)
                self.optim.optimizer = optimizer
                for layer in model.layers:
                    layer.engram = None
                optimizer.optimizers = [
                    group for group in optimizer.optimizers if not isinstance(group, EngramTableOptimizerConfig)
                ]
            _validate_engram_ema(self)
            TrainerEx.Config.__post_init__(self)

    def __init__(self, config: Config) -> None:
        _validate_engram_ema(config)
        super().__init__(config)


class DeepSeekV41GraphTrainingEngine(DeepSeekV41TrainingEngine, NPUGraphTrainingEngine):
    def _initialize_forward_backward(self) -> None:
        full_inductor = graph_trainer.uses_full_inductor(self.config)
        # Optimizer groups must claim the trainable host weights first. Graph
        # replay then differentiates gate anchors while SparseAdam continues to
        # update the same CPU parameters from the lookup's sparse gradients.
        for part in self.model_parts:
            for module in part.modules():
                if full_inductor and isinstance(module, EngramTable):
                    module.functional_shifts = True
                if isinstance(module, HostEngramTable):
                    module.enable_graph_training()
        super()._initialize_forward_backward()
        quantized = cast("GraphTrainerEx.Config", self.config).extension.quantization.enable_quantized_training
        graph_trainer.configure_v41_graph_runtime(
            self.pp_schedule, self.model_parts[0], quantized=quantized, full_inductor=full_inductor
        )


class DeepSeekV41GraphTrainer(DeepSeekV41Trainer, GraphTrainerEx):
    engine_cls = DeepSeekV41GraphTrainingEngine

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV41Trainer.Config):  # pyrefly: ignore [bad-override]
        _supports_graph_compile: ClassVar[bool] = True
        compile: GraphTrainerCompileConfig = field(  # pyrefly: ignore [bad-override]
            default_factory=GraphTrainerCompileConfig
        )
        npu_auto_overlap_debug: bool = False

        def full_inductor_options(self):
            from .parallelize import ENGRAM_COMPILE_OPTIONS

            model = DeepSeekV41MultimodalModel
            buckets = ("image_special_embeddings", *model.multimodal_encoder_fqns)
            return ENGRAM_COMPILE_OPTIONS.copy(), buckets if isinstance(self.model, model.Config) else ()

        def _validate_upstream_config(self) -> None:
            GraphTrainer.Config.__post_init__(self)  # pyrefly: ignore [bad-argument-type]
