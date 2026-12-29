# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# GraphTrainingEngine's overridden method signature follows TorchTitan v0.4.0:
# https://github.com/pytorch/torchtitan/blob/45e33cd413b64cb37a7840cfd3c9765d3c639ae1/torchtitan/experiments/graph_trainer/trainer.py
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NPU extensions for TorchTitan's graph trainer."""

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

import torch
import torch.distributed as dist
from torch.utils import _pytree as pytree
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer, GraphTrainingEngine

from torchtitan_npu.config import manager as config_manager
from torchtitan_npu.config.configs import OptimConfig, OptimizerConfig, TrainingConfig
from torchtitan_npu.config.converters import TrainerConfigConverter
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu.patches.torchtitan.experiments.graph_trainer import (
    GraphTrainerCompileConfig,
    graph_trainer_runtime_context,
)

from ...tools.profiler import CANNProfiler
from ...trainer import TrainerEx, TrainingEngineEx
from . import auto_overlap
from .graph_sdc import apply_graph_sdc_compile_config
from .passes import configure_full_inductor
from .passes import uses_full_inductor as uses_full_inductor
from .runner import configure_v41_graph_runtime as configure_v41_graph_runtime

logger = logging.getLogger(__name__)


def _apply_auto_overlap_runtime_context_patch(config) -> None:
    pipeline = auto_overlap.resolve_cp_overlap_pipeline(config.compile)
    if not auto_overlap.is_npu_auto_overlap_pipeline(pipeline):
        return
    from .whole_graph_benchmark import make_calibration_runner

    graph_trainer_runtime_context.apply(
        uses_candidate_runner=auto_overlap.is_npu_auto_overlap_pipeline,
        make_runner=make_calibration_runner,
    )


class NPUGraphTrainingEngine(TrainingEngineEx, GraphTrainingEngine):
    """Keep GraphTrainingEngine ownership when adding NPU trainer features."""

    def __init__(self, config: "GraphTrainerEx.Config", *args: Any, **kwargs: Any) -> None:
        if config.compile is not None:
            pipeline = auto_overlap.resolve_cp_overlap_pipeline(config.compile)
            if pipeline != config.compile.pass_pipeline:
                config = copy.copy(config)
                config.compile = copy.copy(config.compile)
                config.compile.pass_pipeline = pipeline
        apply_graph_sdc_compile_config(config)
        super().__init__(cast("GraphTrainer.Config", config), *args, **kwargs)
        if config.compile is not None and (uses_full_inductor(config) or hasattr(config, "full_inductor_options")):
            configure_full_inductor(config, self.parallelism_context)

    def _initialize_forward_backward(self) -> None:
        config = self.config
        if (
            self.parallelism_context.cp > 1
            and not self.parallelism_context.pp_enabled
            and getattr(self.model_config, "_requires_cp_layout_specialization", False)
            and config.training.num_tokens_per_train_step
            // (
                config.training.num_tokens_per_microbatch_per_dp_rank
                * self.parallelism_context.dp_replicate
                * self.parallelism_context.dp_shard
            )
            > 1
        ):
            # Construct document CP's one-microbatch runtime before upstream
            # validates native GA rewrites. Trainer still owns the full step.
            runtime_config = copy.copy(config)
            runtime_config.training = copy.copy(config.training)
            runtime_config.training.num_tokens_per_train_step = -1
            self.config = runtime_config
            try:
                super()._initialize_forward_backward()
            finally:
                # Runtime graph providers retain this view for later tracing.
                runtime_config.training.num_tokens_per_train_step = config.training.num_tokens_per_train_step
                self.config = config
        else:
            super()._initialize_forward_backward()

    def forward_backward(self, *args: Any, **kwargs: Any):
        # GraphTrainingEngine routes PP=1 execution through GraphRuntime instead of
        # TrainingEngine._non_pp_forward_backward_microbatch. Finalize SDC after
        # forward_backward completes so PagedStashRunner blocking retries and
        # _run_forward_backward capture boundaries never submit partial gradients.
        result = super().forward_backward(*args, **kwargs)
        if self._sdc is not None:
            self._sdc.finalize_sdc_step()
        return result

    def _pp_forward_backward_microbatch_group(
        self,
        *,
        inputs: list[tuple[torch.Tensor, ...]] | None,
        labels: list[torch.Tensor] | None,
        model_kwargs: list[dict[str, Any]],
        loss_kwargs: list[dict[str, Any]],
        finalize_gradients: bool = True,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        if (
            self.parallelism_context.cp > 1
            and not self.parallelism_context.pp_enabled
            and getattr(self.model_config, "_requires_cp_layout_specialization", False)
        ):
            leaves, spec = pytree.tree_flatten((inputs, labels, model_kwargs, loss_kwargs, finalize_gradients))

            def tensor_signature(value):
                dynamic_dims = getattr(value, "_dynamo_unbacked_indices", ())
                shape = tuple(None if dim in dynamic_dims else size for dim, size in enumerate(value.shape))
                return type(value), shape, value.stride(), value.dtype, value.device

            signature = (
                spec,
                tuple(
                    tensor_signature(value) if isinstance(value, torch.Tensor) else (type(value), value)
                    for value in leaves
                ),
            )
            need_rebuild = signature != getattr(self, "_cp_graph_input_signature", None) or any(
                stage.graphs is None for stage in self.pp_schedule.schedule._stages
            )
            if dist.is_available() and dist.is_initialized():
                # Auto-overlap calibration aligns costs on WORLD, beyond a CP
                # group. All ranks must vote before choosing trace or replay.
                vote = torch.tensor(int(need_rebuild), dtype=torch.int32, device=self.device)
                dist.all_reduce(vote, op=dist.ReduceOp.MAX)
                need_rebuild = bool(vote.item())
            if need_rebuild:
                # Unmarked dimensions and Python values remain specialized.
                # Dynamic CP metadata can reuse the graph across document layouts.
                if hasattr(self, "_cp_graph_input_signature"):
                    logger.debug(
                        "Rebuilding document CP graph: static input signature changed or a rank's graph cache is empty."
                    )
                for stage in self.pp_schedule.schedule._stages:
                    stage.graphs = None
                self._cp_graph_input_signature = signature
        return super()._pp_forward_backward_microbatch_group(
            inputs=inputs,
            labels=labels,
            model_kwargs=model_kwargs,
            loss_kwargs=loss_kwargs,
            finalize_gradients=finalize_gradients,
        )


class GraphTrainerEx(TrainerEx, GraphTrainer):
    """GraphTrainer with the NPU behavior provided by :class:`TrainerEx`."""

    engine_cls = NPUGraphTrainingEngine

    @dataclass(kw_only=True, slots=True)
    class Config(TrainerEx.Config):  # pyrefly: ignore [bad-override]
        _supports_graph_compile: ClassVar[bool] = True
        compile: GraphTrainerCompileConfig = field(  # pyrefly: ignore [bad-override]
            default_factory=GraphTrainerCompileConfig,
        )
        npu_auto_overlap_debug: bool = False
        """Dump Auto Overlap FX graphs, log per-node costs, and retain profiler files."""

        def _validate_upstream_config(self) -> None:
            # Reuse validation without inheriting a second slotted config.
            GraphTrainer.Config.__post_init__(self)  # pyrefly: ignore [bad-argument-type]

    def __init__(self, config: Config) -> None:
        if getattr(config.compile, "inductor_compilation", None) == "full":
            # Resolve the pipeline on the config shared by Trainer, its loggers and the engine.
            config = copy.copy(config)
            config.compile = copy.copy(config.compile)
        # This patch must wrap GraphTrainer before its first trace.
        _apply_auto_overlap_runtime_context_patch(config)
        super().__init__(config)


config_manager.register_config_converter(
    GraphTrainer.Config,
    TrainerConfigConverter(
        target_type=GraphTrainerEx.Config,
        component_types={
            "optim": OptimConfig,
            "optim.optimizer": OptimizerConfig,
            "checkpointer": CheckpointManager.Config,
            "profiler": CANNProfiler.Config,
            "training": TrainingConfig,
        },
    ),
)
