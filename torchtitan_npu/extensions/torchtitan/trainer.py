# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# ``CheckpointManager`` installs its upstream replacement at import time; keep
# this import before the remaining extension dependencies.
# ruff: noqa: I001
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, ClassVar, cast

import torch
import tyro
from torchtitan.components.optim import DistMuon
from torchtitan.components.checkpointer.base import BaseCheckpointManager
from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig as _BaseParallelismConfig
from torchtitan.distributed.utils import dist_sum_tensor
from torchtitan.trainer import Trainer
from torchtitan.training_engine import TrainingEngine

from torchtitan_npu.config import manager as config_manager
from torchtitan_npu.config.configs import (
    CompileConfig,
    ExtensionConfig,
    OptimConfig,
    OptimizerConfig,
    ParallelismConfig,
    TrainingConfig,
)
from torchtitan_npu.config.converters import TrainerConfigConverter
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu.extensions.components.gradient_clipping import GradientClippingOptim  # noqa: F401
from torchtitan_npu.extensions.components.sdc import SDC, validate_sdc_replay_config
from torchtitan_npu.extensions.experiment.anticipatory_routing.config import (
    AnticipatoryRoutingConfig,
    validate_anticipatory_config,
)
from torchtitan_npu.extensions.experiment.anticipatory_routing.schedule import AnticipatorySchedule

from .tools.profiler import CANNProfiler


if TYPE_CHECKING:
    from torchtitan.components.data.types import TrainingMicrobatch

    from torchtitan_npu.extensions.cpu_offload.activation_offload import ActivationOffloadManager


logger = logging.getLogger(__name__)


def _validate_expert_replication(config: object) -> None:
    """Validate routed-expert replica sharding across construction and recipe mutations."""
    parallelism = getattr(config, "parallelism", None)
    if parallelism is None or not getattr(parallelism, "disable_expert_replication", False):
        return
    if parallelism.data_parallel_replicate_degree <= 1:
        raise ValueError("disable_expert_replication requires data_parallel_replicate_degree > 1")
    if parallelism.expert_parallel_degree <= 1:
        raise ValueError("disable_expert_replication requires expert_parallel_degree > 1")
    if (
        parallelism.tensor_parallel_degree != 1
        or parallelism.context_parallel_degree != 1
        or parallelism.pipeline_parallel_degree != 1
    ):
        raise ValueError("disable_expert_replication currently requires TP=CP=PP=1")
    if getattr(config, "_supports_graph_compile", False):
        raise ValueError("disable_expert_replication is not supported by GraphTrainer")
    if not getattr(getattr(config, "model", None), "_supports_disable_expert_replication", False):
        raise ValueError("disable_expert_replication currently requires DeepSeek-V4 or DeepSeek-V4.1")
    optim = getattr(config, "optim", None)
    optimizer_cfg = getattr(optim, "optimizer", None)
    if any(
        getattr(optimizer, "enable_hsdp_replica_dedup", False) for optimizer in getattr(optimizer_cfg, "optimizers", ())
    ):
        raise ValueError("disable_expert_replication is incompatible with enable_hsdp_replica_dedup")


def set_allow_hf32(allow: bool) -> None:
    """Set HF32 consistently on the NPU math backends."""

    import torch_npu

    torch_npu.npu.matmul.allow_hf32 = allow
    torch_npu.npu.conv.allow_hf32 = allow
    torch_npu.npu.aclnn.allow_hf32 = allow


class TrainingEngineEx(TrainingEngine):
    """Upstream ``TrainingEngine`` with NPU microbatch hooks."""

    anticipatory_schedule: AnticipatorySchedule | None = None
    _sdc: SDC | None = None
    activation_offload: "ActivationOffloadManager | None" = None

    def _initialize_model(self, *, hf_assets_path: str, create_seed_checkpoint: bool = False) -> None:
        compile_config = getattr(self.config, "compile", None)
        if getattr(self.config, "_supports_graph_compile", False):
            compile_config = None
        if compile_config is not None:
            # TODO: temporary bridge from config.compile.model to model.block_compile;
            # the planned local compile path will supersede this approach.
            if getattr(compile_config, "components", None):
                raise ValueError(
                    "Eager compile.components is unsupported; configure model.local_compile_regions instead."
                )
            model_compile = getattr(compile_config, "model", None)
            if model_compile is not None and not create_seed_checkpoint:
                if self.parallelism_context.pp_enabled:
                    logger.warning("Eager model compile is not applied under pipeline parallelism; running eagerly.")
                elif not hasattr(self.model_config, "block_compile"):
                    logger.warning(
                        "Eager model compile is not implemented for %s; running eagerly.",
                        type(self.model_config).__name__,
                    )
                else:
                    existing = getattr(self.model_config, "block_compile", None)
                    if existing is not None and existing != model_compile:
                        raise ValueError("Conflicting config.compile.model and model.block_compile configurations.")
                    if existing is None:
                        model_config = copy(self.model_config)
                        setattr(model_config, "block_compile", model_compile)  # noqa: B010
                        self.model_config = model_config
        super()._initialize_model(hf_assets_path=hf_assets_path, create_seed_checkpoint=create_seed_checkpoint)
        # Bind before graph capture as well as eager forward, after FSDP has
        # established the actual parameter owners and pipeline partitions.
        extension = getattr(self.config, "extension", None)
        if (
            extension is not None
            and extension.quantization.enable_quantized_training
            and extension.quantization.enable_fsdp_prequantize
        ):
            from torchtitan_npu.extensions.adaptor.torchao.logging_utils import bind_prequantize_diagnostics

            bind_prequantize_diagnostics(self.model_parts, self.parallelism_context)

    def _non_pp_forward_backward_microbatch(self, **kwargs):
        if self.anticipatory_schedule is not None:
            self.anticipatory_schedule.prepare_microbatch()
        with self.activation_offload.microbatch() if self.activation_offload is not None else nullcontext():
            result = super()._non_pp_forward_backward_microbatch(**kwargs)
        if self.anticipatory_schedule is not None:
            self.anticipatory_schedule.accumulate_microbatch_loss(result)
        if self._sdc is not None:
            self._sdc.finalize_sdc_step()
        return result


class TrainerEx(Trainer):
    """Base trainer for NPU-specific training features."""

    engine_cls = TrainingEngineEx

    _attention_flops: Callable[[torch.Tensor], int] | None = None
    _parameter_flops_per_token: int = 0
    _local_num_flops_since_last_log: int = 0

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        _supports_graph_compile: ClassVar[bool] = False
        extension: ExtensionConfig = field(default_factory=ExtensionConfig)
        # These mutable schemas intentionally specialize upstream fields. The
        # registered converter preserves concrete recipe owners, while defaults
        # expose NPU fields to Tyro; recipes explicitly instantiate optional components.
        optim: OptimConfig = field(default_factory=OptimConfig)  # pyrefly: ignore [bad-override]
        checkpointer: Annotated[  # pyrefly: ignore [bad-override]
            BaseCheckpointManager.Config | None, tyro.conf.AvoidSubcommands
        ] = None
        compile: Annotated[CompileConfig | None, tyro.conf.AvoidSubcommands] = None  # pyrefly: ignore [bad-override]
        profiler: CANNProfiler.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=CANNProfiler.Config,
        )
        training: TrainingConfig = field(  # pyrefly: ignore [bad-override]
            default_factory=TrainingConfig,
        )
        parallelism: _BaseParallelismConfig = field(
            default_factory=ParallelismConfig,
        )
        sdc: SDC.Config = field(default_factory=SDC.Config)
        anticipatory: AnticipatoryRoutingConfig = field(default_factory=AnticipatoryRoutingConfig)

        def _validate_upstream_config(self) -> None:
            # ``slots=True`` dataclasses are recreated by the decorator, so a
            # zero-argument ``super()`` can retain the pre-decoration class cell.
            Trainer.Config.__post_init__(self)

        def __post_init__(self) -> None:
            self._validate_upstream_config()
            if type(self.checkpointer).__module__ == "torchtitan.components.checkpointer.torch_checkpointing":
                from torchtitan.components.checkpointer import torch_checkpointing as native

                from torchtitan_npu.extensions.torchtitan.components import torch_checkpointing as npu_native

                if type(self.checkpointer) is native.TorchCheckpointingManager.Config:
                    self.checkpointer = derive(self.checkpointer, npu_native.TorchCheckpointingManager.Config)
            # Single switch: ``--training.enable-cpu-offload`` drives both the
            # FSDP offload policy (read by parallelize) and, through this
            # carrier field, the optimizer-container selection in the
            # swap_optimizer override branch (applied inside Trainer.__init__).
            # NPU optimizer schemas carry this field, including configs already
            # derived to an offload owner; upstream TorchFT containers do not.
            if hasattr(self.optim.optimizer, "_cpu_offload"):
                setattr(  # noqa: B010 - recipe-selected subtypes own the carrier
                    self.optim.optimizer, "_cpu_offload", self.training.enable_cpu_offload
                )
            self._post_init_optimizer()
            _validate_expert_replication(self)
            validate_anticipatory_config(self)
            if self.sdc_replayer is not None:
                validate_sdc_replay_config(self.sdc)

        def _post_init_optimizer(self) -> None:
            if not isinstance(self.optim.optimizer, OptimizerConfig):
                return
            if any(isinstance(optimizer, DistMuon.Config) for optimizer in self.optim.optimizer.optimizers) and (
                self.parallelism.tensor_parallel_degree > 1 or self.parallelism.pipeline_parallel_degree > 1
            ):
                raise ValueError(
                    "DeepSeek-V4 DistMuon requires "
                    "tensor_parallel_degree=1 and pipeline_parallel_degree=1; "
                    "TP _StridedShard and PP stage-local parameter groups are not admitted yet"
                )

    def _carve_grad_slots(self, pool) -> None:
        """Pre-carve one pinned D2H gradient slot per offloaded FSDP param.

        The slots are carved from the same chunk pool as the parameters
        and stashed on each ``FSDPParam`` (``_pooled_grad_dest``), so they
        live with the model. Parameters that never use a slot are skipped:
        frozen parameters (no gradient) and parameters whose backward runs
        the synchronous fallback (post-accumulate hooks installed). The
        D2H gradient is the reduce-scatter shard, so the slot shape is the
        unpadded ``sharded_size``; on any shape or dtype mismatch the
        gradient offload path falls back to the original
        ``.to(non_blocking=True)`` allocation.
        """
        from torch.distributed.fsdp._fully_shard._fsdp_state import (
            _get_module_fsdp_state,
        )

        seen: set[int] = set()
        for model in self.engine.model_parts:
            for module in model.modules():
                state = _get_module_fsdp_state(module)
                if state is None or id(state) in seen:
                    continue
                seen.add(id(state))
                for group in state._fsdp_param_groups:
                    for fsdp_param in group.fsdp_params:
                        sharded = fsdp_param.sharded_param
                        if (
                            not (fsdp_param.offload_to_cpu and fsdp_param.pin_memory)
                            or sharded is None
                            or not sharded.requires_grad
                            or getattr(sharded, "_post_accumulate_grad_hooks", None)
                        ):
                            continue
                        fsdp_param._pooled_grad_dest = pool.allocate(  # pyrefly: ignore [missing-attribute]
                            tuple(fsdp_param.sharded_size), sharded.dtype
                        )

    def __init__(self, config: Config):
        # CPU affinity early phase: bind main and every existing thread to
        # this rank's device domain BEFORE the quantization converter, the
        # pinned pools, and upstream Trainer.__init__ (model, DeepEP-dedicated
        # HCCL group) allocate memory — first-touch locality, and native
        # binding stays off so born threads inherit the domain.
        from torchtitan_npu.extensions.affinity import AffinityExtension

        self.affinity: AffinityExtension | None = AffinityExtension.early_start()

        _validate_expert_replication(config)
        self.activation_offload: ActivationOffloadManager | None = None
        if getattr(config.training, "enable_activation_offload", False):
            from torchtitan_npu.extensions.cpu_offload.activation_offload import configure_offload

            policy = configure_offload(config)
            config = copy(config)
            config.activation_remat = policy
            self.activation_offload = policy.manager
        if config.extension.quantization.all_to_all_quant_format is not None and config._supports_graph_compile:
            raise NotImplementedError("MXFP8 all-to-all requires eager training; GraphTrainer is unsupported")
        quantization_config = config.extension.quantization
        if quantization_config.enable_quantized_training:
            from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter

            logger.info(
                "Applying TorchAO-NPU quantization recipe=%s before Trainer initialization",
                quantization_config.recipe,
            )
            config.model = apply_quantization_converter(
                config.model,
                quantization_config,
                override_config=config.override,
            )

        set_allow_hf32(config.training.extension.allow_hf32)
        if getattr(config.training, "enable_cpu_offload", False):
            # CPU DTensor parameters need NPU-side initialization during
            # model materialization: Module._init_param fires inside
            # init_weights (after parallelize_fn applies the offload
            # policy), which is earlier than the optimizer container
            # exists. Without CPU offload the module is never imported.
            from torchtitan_npu.patches.torch_npu import cpu_dtensor_init

            cpu_dtensor_init.install()
            if hasattr(config.optim.optimizer, "_cpu_offload"):
                # Default the optimizer container to NPU-resident state so
                # ``--training.enable-cpu-offload`` works without listing an
                # optimizer override; a listed ``swap_optimizer`` (applied
                # inside Trainer.__init__) re-derives to the CPU-canonical-
                # state container, keeping optimizer-state offload opt-in.
                # Deriving here rather than in Config.__post_init__ keeps
                # config rebuilds (dataclasses.replace) on the plain schema,
                # and recipes already provide the final optimizer groups;
                # the carrier-field guard keeps
                # foreign schemas (e.g. TorchFT) on their own containers.
                from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import (
                    HostSparseOptimizersContainer,
                )
                from torchtitan_npu.override.common.optimizer import (
                    CpuOffloadHostSparseNpuStateOptimizersContainer,
                    CpuOffloadNpuStateOptimizersContainer,
                )

                target = CpuOffloadNpuStateOptimizersContainer.Config
                if isinstance(config.optim.optimizer, HostSparseOptimizersContainer.Config):
                    # HostSparse schemas carry the carrier through
                    # OptimizerConfig; deriving them to the plain container
                    # would silently drop the sparse-table lifecycle.
                    target = CpuOffloadHostSparseNpuStateOptimizersContainer.Config
                config = copy(config)
                config.optim = copy(config.optim)
                # pyrefly: ignore [bad-argument-type, bad-assignment]
                config.optim.optimizer = derive(config.optim.optimizer, target)

            # Carve the per-parameter pins (to_empty()'s _apply ->
            # reset_sharded_param pins the offloaded shards there, before
            # the optimizer is built) and the per-parameter D2H gradient
            # slots from one flat pool of power-of-two chunks, defeating
            # the host pinned allocator's per-request size-class rounding.
            # Ownership follows the carved tensors: chunks stay alive via
            # the parameters and gradient slots, so they are released with
            # the model and a rebuilt Trainer does not accumulate pools.
            from torchtitan_npu.extensions.cpu_offload.pinned_pool import (
                PinnedFlatPool,
            )

            pool = PinnedFlatPool("fsdp-offload")
            with pool.pinned_pin_window():
                self._initialize_trainer(config)
            self._carve_grad_slots(pool)
        else:
            self._initialize_trainer(config)
        build_estimator = getattr(getattr(config, "model", None), "build_attention_flops_estimator", None)
        if build_estimator is not None:
            self._attention_flops = build_estimator()
            seq_len = config.training.max_context_length
            # TorchTitan 0.4 exposes a single rate for a full-length document.
            static_attention_rate = self._attention_flops(torch.arange(seq_len, device="cpu")) // seq_len
            self._parameter_flops_per_token = self.engine.num_flops_per_token - static_attention_rate
        engine = cast("TrainingEngineEx", self.engine)
        engine.activation_offload = self.activation_offload
        engine._sdc = config.sdc.build(
            trainer_config=config,
            model_parts=self.engine.model_parts,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
        )
        if getattr(config.training, "enable_cpu_offload", False):
            from torchtitan_npu.override.common.optimizer import CpuOffloadOptimizersContainer

            if not isinstance(self.engine.optim.optimizers, CpuOffloadOptimizersContainer):
                raise ValueError(
                    "--training.enable-cpu-offload requires a CPU-offload optimizer "
                    "container, and this optimizer schema does not carry the NPU "
                    "offload carrier field, so no CPU-offload container can be "
                    "derived for it automatically"
                )

        if digest := getattr(config.training, "replica_placement_digest", ""):
            from torchtitan_npu.extensions.experiment.moe_offload.replica_routing import verify_replica_placement

            mesh = engine.parallelism_context.get_optional_mesh("ep")
            if mesh is None:
                raise ValueError("A3 replicas require an expert-parallel mesh")
            verify_replica_placement(digest, mesh.get_group(), engine.device)

        self.anticipatory_schedule = AnticipatorySchedule(self) if config.anticipatory.enable else None
        engine.anticipatory_schedule = self.anticipatory_schedule

        # CPU affinity final phase: every runtime thread it manages (acl /
        # release / watchdog / CANN internals) is born by now, so binding
        # here cannot propagate a narrow mask to threads that do not exist
        # yet. Later arrivals are healed by the daemon. When the early phase
        # ran, this rebinds precisely on top of the domain-wide first-touch
        # bind; mode 1 keeps the early bind as its final state.
        # No retry when early_start() returned None: it already reported why
        # (disabled by default, or degraded) — re-running it would duplicate
        # the disabled log on every default run and re-block startup on a
        # failed probe (npu-smi timeouts) for no benefit.
        if self.affinity is not None:
            self.affinity = self.affinity.finalize()

    def _initialize_trainer(self, config: Config) -> None:
        """Build the trainer while allowing experiments to own data partitioning."""
        super().__init__(config)

    @contextmanager
    def _document_flops_window(self) -> Iterator[None]:
        if self._attention_flops is None:
            yield
            return
        metrics = self.metrics_processor
        # The 0.4 trainer resets throughput before fetching the first batch
        # after initialization, logging or validation.
        new_window = metrics.step_last_log in (None, self.engine.num_completed_steps)
        if new_window:
            self._local_num_flops_since_last_log = 0
        previous_flops = self._local_num_flops_since_last_log
        previous_rate = metrics.num_flops_per_token
        previous_tokens = 0 if new_window else metrics.ntokens_since_last_log
        previous_loads = 0 if new_window else len(metrics.data_loading_times)
        try:
            yield
        except Exception:
            self._local_num_flops_since_last_log = previous_flops
            metrics.num_flops_per_token = previous_rate
            metrics.ntokens_since_last_log = previous_tokens
            del metrics.data_loading_times[previous_loads:]
            raise

    def train_step(self, data_iterator):
        with self._document_flops_window():
            if self.anticipatory_schedule is not None:
                with self.anticipatory_schedule.training_step_context(data_iterator) as batches:
                    return super().train_step(self.step_batches(batches))
            return super().train_step(self.step_batches(data_iterator))

    def step_batches(self, batches):
        """Adapt this step's batches after any anticipatory scheduling."""
        if self._attention_flops is None:
            return batches
        return self._count_document_flops(batches)

    def _count_document_flops(self, batches):
        metrics = self.metrics_processor
        should_log = metrics.should_log(self.engine.num_completed_steps + 1)
        num_batches = self.gradient_accumulation_steps * self.num_pp_microbatches
        for index, microbatch in enumerate(batches, start=1):
            self._accumulate_flops(microbatch)
            if should_log and index == num_batches:
                metrics.num_flops_per_token = self._document_flops_per_token()
            yield microbatch

    def _accumulate_flops(self, microbatch: "TrainingMicrobatch") -> None:
        if self._attention_flops is None:
            return
        # Match upstream TorchTitan's MFU convention and include padding slots:
        # dense/MoE GEMMs and attention kernels execute on all microbatch slots.
        positions = microbatch.as_input_dict()["positions"]
        parameter_flops = self._parameter_flops_per_token * positions.numel()
        self._local_num_flops_since_last_log += parameter_flops + self._attention_flops(positions)

    def _document_flops_per_token(self, *, extra_pg=None) -> int:
        engine = self.engine
        context = engine.parallelism_context
        mesh = context.get_mesh("dp") if context.dp_enabled else None
        flops = self._local_num_flops_since_last_log
        throughput_tokens = self.metrics_processor.ntokens_since_last_log
        if mesh is not None or extra_pg is not None:
            # A long-context log window can exceed int64 before the DP sum.
            radix = 1 << 32
            high, low = divmod(flops, radix)
            totals = torch.tensor([high, low, throughput_tokens], dtype=torch.int64, device=engine.device)
            high, low, throughput_tokens = dist_sum_tensor(totals, mesh, extra_pg).tolist()
            flops = high * radix + low
        # Match the 0.4 metrics processor's per-slot TPS denominator.
        return flops // throughput_tokens

    def microbatch_generator(self, data_iterable):
        if self.anticipatory_schedule is not None:
            if data_iterable is not self.dataloader:
                raise ValueError("Anticipatory mode requires the trainer's own resumable dataloader")
            return self.anticipatory_schedule.data
        return super().microbatch_generator(data_iterable)

    def close(self) -> None:
        offload = getattr(self, "activation_offload", None)
        optimizers = getattr(getattr(getattr(self, "engine", None), "optim", None), "optimizers", None)
        affinity = getattr(self, "affinity", None)
        first_error: Exception | None = None
        for close in (
            getattr(offload, "close", None),
            super().close,
            getattr(affinity, "stop", None),
            getattr(optimizers, "close", None),
        ):
            if close is not None:
                try:
                    close()
                except Exception as exc:
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error


config_manager.register_config_converter(
    Trainer.Config,
    TrainerConfigConverter(
        target_type=TrainerEx.Config,
        component_types={
            "optim": OptimConfig,
            "optim.optimizer": OptimizerConfig,
            "checkpointer": CheckpointManager.Config,
            "profiler": CANNProfiler.Config,
            "training": TrainingConfig,
        },
    ),
)
