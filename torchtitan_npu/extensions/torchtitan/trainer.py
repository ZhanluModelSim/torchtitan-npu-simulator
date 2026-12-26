# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# ``CheckpointManager`` installs its upstream replacement at import time; keep
# this import before the remaining extension dependencies.
# ruff: noqa: I001
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from copy import copy
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torchtitan.config import derive
from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
from torchtitan.tools.logging import logger
from torchtitan.trainer import Trainer

from torchtitan_npu.config import manager as config_manager
from torchtitan_npu.config.configs import (
    ExtensionConfig,
    OptimizerConfig,
    ParallelismConfig,
    TrainingConfig,
)
from torchtitan_npu.config.converters import TrainerConfigConverter
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu.extensions.components.sdc import SDC
from torchtitan_npu.extensions.experiment.anticipatory_routing.config import (
    AnticipatoryRoutingConfig,
    validate_anticipatory_config,
)
from torchtitan_npu.extensions.experiment.anticipatory_routing.router import configure_router_override
from torchtitan_npu.extensions.experiment.anticipatory_routing.schedule import AnticipatorySchedule

from .tools.profiler import CANNProfiler
from .distributed.cp_exchange import install as install_cp_exchange
from .distributed.expert_replication import shard_experts_across_replicas

if TYPE_CHECKING:
    from torchtitan_npu.extensions.cpu_offload.activation_offload import ActivationBoundaryOffload


def set_allow_hf32(allow: bool) -> None:
    """Set HF32 consistently on the NPU math backends."""

    import torch_npu

    torch_npu.npu.matmul.allow_hf32 = allow
    torch_npu.npu.conv.allow_hf32 = allow
    torch_npu.npu.aclnn.allow_hf32 = allow


class TrainerEx(Trainer):
    """Base trainer for NPU-specific training features."""

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        extension: ExtensionConfig = field(default_factory=ExtensionConfig)
        optimizer: OptimizerConfig = field(  # pyrefly: ignore [bad-override]
            default_factory=OptimizerConfig,
        )
        checkpoint: CheckpointManager.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=CheckpointManager.Config,
        )
        profiler: CANNProfiler.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=CANNProfiler.Config,
        )
        training: TrainingConfig = field(  # pyrefly: ignore [bad-override]
            default_factory=TrainingConfig,
        )
        parallelism: ParallelismConfig = field(  # pyrefly: ignore [bad-override]
            default_factory=ParallelismConfig,
        )
        sdc: SDC.Config = field(default_factory=SDC.Config)
        anticipatory: AnticipatoryRoutingConfig = field(default_factory=AnticipatoryRoutingConfig)

        def __post_init__(self) -> None:
            # ``slots=True`` dataclasses are recreated by the decorator, so a
            # zero-argument ``super()`` can retain the pre-decoration class cell.
            Trainer.Config.__post_init__(self)
            # Single switch: ``--training.enable-cpu-offload`` drives both the
            # FSDP offload policy (read by parallelize) and, through this
            # carrier field, the optimizer-container selection in the
            # swap_optimizer override branch (applied inside Trainer.__init__).
            # Only our OptimizerConfig carries the _cpu_offload carrier
            # field; upstream containers (e.g. TorchFT) do not.
            if hasattr(self.optimizer, "_cpu_offload"):
                self.optimizer._cpu_offload = self.training.enable_cpu_offload
            self._post_init_optimizer()
            validate_anticipatory_config(self)
            if self.parallelism.extensions.disable_expert_replication:
                from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig

                if self.model_spec is None or self.model_spec.name not in ("deepseek_v4", "deepseek_v4_1"):
                    raise ValueError("disable_expert_replication currently requires DeepSeek-V4 or DeepSeek-V4.1")
                if (
                    isinstance(self.optimizer, OptimizerConfig)
                    and self.optimizer.name == "Muon"
                    and self.optimizer.muon_enable_hsdp_replica_dedup
                ):
                    raise ValueError("disable_expert_replication is incompatible with muon_enable_hsdp_replica_dedup")
                if isinstance(self.compile, GraphTrainerCompileConfig):
                    raise ValueError("disable_expert_replication is not supported by GraphTrainer")

        def _post_init_optimizer(self) -> None:
            self.optimizer.materialize()
            if self.optimizer.name == "Muon" and (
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
        for model in self.model_parts:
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

        # Boundary for run-wide switches: a constructed-but-never-built config must not patch
        # anything, and a later run in this process must not inherit this one's bound -- at the
        # default degree `install` revokes it and the exchange falls back to the flat collective.
        install_cp_exchange(config.parallelism.extensions.context_parallel_intra_degree)
        if config.parallelism.extensions.disable_expert_replication:
            config = copy(config)
            assert config.model_spec is not None
            config.model_spec = replace(
                config.model_spec,
                parallelize_fn=partial(config.model_spec.parallelize_fn, decoder_fsdp=shard_experts_across_replicas),
            )
        quantization_config = config.extension.quantization
        if (
            quantization_config.all_to_all_quant_format is not None
            and not quantization_config.enable_quantized_training
        ):
            quantization_config.validate()
        if quantization_config.enable_quantized_training:
            from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter

            logger.info(
                "Applying TorchAO-NPU quantization recipe=%s before Trainer initialization",
                quantization_config.recipe,
            )
            model_compile_enabled = config.compile.enable and "model" in config.compile.components
            config.model_spec = apply_quantization_converter(
                config.model_spec,
                quantization_config,
                model_compile_enabled=model_compile_enabled,
                override_config=config.override,
            )

        set_allow_hf32(config.training.extension.allow_hf32)
        pinned_cache_gb = getattr(config.training, "novaswap_pinned_cache_gb", None)
        if pinned_cache_gb is not None:
            from torchtitan_npu.extensions.novaswap.storage.pinned_cpu_memory_pool import PinnedCpuStorage

            max_cached_bytes = -1 if pinned_cache_gb < 0 else pinned_cache_gb * (1 << 30)
            PinnedCpuStorage.configure(max_cached_bytes=max_cached_bytes)
        # Both parent initialization paths apply overrides before building the model.
        configure_router_override(config)
        if getattr(config.training, "enable_cpu_offload", False):
            # CPU DTensor parameters need NPU-side initialization during
            # model materialization: Module._init_param fires inside
            # init_weights (after parallelize_fn applies the offload
            # policy), which is earlier than the optimizer container
            # exists. Without CPU offload the module is never imported.
            from torchtitan_npu.patches.torch_npu import cpu_dtensor_init

            cpu_dtensor_init.install()
            if hasattr(config.optimizer, "_cpu_offload"):
                # Default the optimizer container to NPU-resident state so
                # ``--training.enable-cpu-offload`` works without listing an
                # optimizer override; a listed ``swap_optimizer`` (applied
                # inside Trainer.__init__) re-derives to the CPU-canonical-
                # state container, keeping optimizer-state offload opt-in.
                # Deriving here rather than in Config.__post_init__ keeps
                # config rebuilds (dataclasses.replace) on the plain schema,
                # and materialize() has already baked the Muon profile into
                # upstream param-group fields; the carrier-field guard keeps
                # foreign schemas (e.g. TorchFT) on their own containers.
                from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import (
                    HostSparseOptimizersContainer,
                )
                from torchtitan_npu.override.common.optimizer import (
                    CpuOffloadHostSparseNpuStateOptimizersContainer,
                    CpuOffloadNpuStateOptimizersContainer,
                )

                target = CpuOffloadNpuStateOptimizersContainer.Config
                if isinstance(config.optimizer, HostSparseOptimizersContainer.Config):
                    # HostSparse schemas carry the carrier through
                    # OptimizerConfig; deriving them to the plain container
                    # would silently drop the sparse-table lifecycle.
                    target = CpuOffloadHostSparseNpuStateOptimizersContainer.Config
                config = copy(config)
                # pyrefly: ignore [bad-argument-type, bad-assignment]
                config.optimizer = derive(config.optimizer, target)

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
                super().__init__(config)
            self._carve_grad_slots(pool)
        else:
            super().__init__(config)
        if quantization_config.enable_quantized_training and quantization_config.enable_fsdp_prequantize:
            from torchtitan_npu.extensions.adaptor.torchao.logging_utils import bind_prequantize_diagnostics

            bind_prequantize_diagnostics(self.model_parts, self.parallel_dims)
        self._window_attention_flops = 0
        self._window_flops_tokens = 0
        self._flops_window_started_at: float | None = None
        self._parameter_flops_per_token: int | None = None
        self._ga_mb_idx = 0
        self._completed_train_steps = 0
        self._guard_skip_logged = False
        self._sdc = config.sdc.build(
            trainer_config=config,
            model_parts=self.model_parts,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
        )
        if getattr(config.training, "enable_cpu_offload", False):
            from torchtitan_npu.override.common.optimizer import CpuOffloadOptimizersContainer

            if not isinstance(self.optimizers, CpuOffloadOptimizersContainer):
                raise ValueError(
                    "--training.enable-cpu-offload requires a CPU-offload optimizer "
                    "container, and this optimizer schema does not carry the NPU "
                    "offload carrier field, so no CPU-offload container can be "
                    "derived for it automatically"
                )

        self.anticipatory_schedule = AnticipatorySchedule(self) if config.anticipatory.enable else None

        self.activation_offload: ActivationBoundaryOffload | None = self._build_activation_offload(config)

        # CPU affinity final phase: every runtime thread it manages (acl /
        # release / watchdog / CANN internals) is born by now, so binding
        # here cannot propagate a narrow mask to threads that do not exist
        # yet. Later arrivals are healed by the daemon. When the early phase
        # ran, this rebinds precisely on top of the domain-wide first-touch
        # bind; mode 1 keeps the early bind as its final state.
        if self.affinity is None:
            from torchtitan_npu.extensions.affinity import AffinityExtension

            self.affinity = AffinityExtension.start()
        else:
            self.affinity = self.affinity.finalize()

    def _build_activation_offload(self, config: Config) -> "ActivationBoundaryOffload | None":
        if not getattr(config.training, "enable_activation_offload", False):
            return None
        from torchtitan_npu.extensions.cpu_offload import activation_offload

        selective = isinstance(config.activation_checkpoint, SelectiveAC.Config)
        model_compile_requested = bool(config.compile.enable and "model" in (config.compile.components or ()))
        compiled = model_compile_requested and activation_offload.ActivationBoundaryOffload.has_compiled_targets(
            self.model_parts
        )
        if model_compile_requested and not compiled:
            logger.info(
                "Model blocks are not outer-compiled (e.g. inner-compiled under FullAC or compile disabled "
                "under CP); falling back to eager activation boundary offload"
            )
        if not compiled and not selective and not isinstance(config.activation_checkpoint, FullAC.Config):
            raise ValueError("--training.enable-activation-offload requires FullAC or SelectiveAC in eager mode")
        if config.parallelism.pipeline_parallel_degree > 1:
            raise ValueError("--training.enable-activation-offload does not support pipeline parallelism")
        scheduler = activation_offload.ActivationBoundaryOffload(
            min_tensor_bytes=config.training.activation_offload_min_bytes,
            selective=selective,
            compiled=compiled,
            prefetch_depth=getattr(config.training, "activation_offload_prefetch_depth", None),
            skip_last_layers=getattr(config.training, "activation_offload_skip_last_layers", 2),
        )
        scheduler.install(self.model_parts)
        return scheduler

    @staticmethod
    def _set_fsdp_reshard_after_backward(model_parts: list[Any], reshard: bool) -> int:
        """Toggle FSDP2 ``reshard_after_backward`` on transformer blocks and embeddings."""
        from torch.distributed.fsdp import FSDPModule

        count = 0
        seen: set[int] = set()

        def _apply(module: Any, *, recurse: bool) -> None:
            nonlocal count
            targets = module.modules() if recurse and hasattr(module, "modules") else (module,)
            for sub in targets:
                if isinstance(sub, FSDPModule) and id(sub) not in seen:
                    seen.add(id(sub))
                    sub.set_reshard_after_backward(reshard)
                    count += 1

        for model in model_parts:
            layers = getattr(model, "layers", None)
            if layers is not None and hasattr(layers, "values"):
                for block in layers.values():
                    _apply(block, recurse=True)
                tok_emb = getattr(model, "tok_embeddings", None)
                if tok_emb is not None:
                    _apply(tok_emb, recurse=False)
            else:
                _apply(model, recurse=True)
        return count

    def _skip_guard_eval_context(self) -> AbstractContextManager[Any]:
        training_cfg = getattr(getattr(self, "config", None), "training", None)
        after_step = int(getattr(training_cfg, "skip_guard_eval_after_step", 0))
        completed = int(getattr(self, "_completed_train_steps", 0))
        if after_step <= 0 or completed < after_step:
            return nullcontext()
        if not getattr(self, "_guard_skip_logged", False):
            self._guard_skip_logged = True
            logger.info("Enabled scoped skip_guard_eval_unsafe=True for train_step after step %d", completed)
        return torch.compiler.set_stance("default", skip_guard_eval_unsafe=True)

    def forward_backward_step(self, *args: Any, **kwargs: Any) -> Any:
        training_cfg = getattr(getattr(self, "config", None), "training", None)
        if getattr(training_cfg, "fsdp_keep_unsharded_across_ga", False):
            ga = int(getattr(self, "gradient_accumulation_steps", 1))
            if ga > 1:
                mb_idx = getattr(self, "_ga_mb_idx", 0)
                is_last_mb = mb_idx >= (ga - 1)
                self._set_fsdp_reshard_after_backward(self.model_parts, is_last_mb)
                self._ga_mb_idx = (mb_idx + 1) % ga
        if self.anticipatory_schedule is not None:
            self.anticipatory_schedule.prepare_microbatch()
        activation_offload = getattr(self, "activation_offload", None)
        if activation_offload is None:
            result = super().forward_backward_step(*args, **kwargs)
        else:
            with activation_offload.microbatch():
                result = super().forward_backward_step(*args, **kwargs)
        if self.anticipatory_schedule is not None:
            self.anticipatory_schedule.accumulate_microbatch_loss(result)
        # Advancing SDC state after a failed or partial step would corrupt its
        # accumulation window, so post-processing is intentionally success-only.
        self._sdc.finalize_sdc_step()
        return result

    def _run_upstream_train_step(self, data_iterator):
        self._ga_mb_idx = 0
        try:
            with self._skip_guard_eval_context():
                if self.anticipatory_schedule is not None:
                    with self.anticipatory_schedule.training_step_context(data_iterator) as batches:
                        result = super().train_step(self.step_batches(batches))
                else:
                    result = super().train_step(self.step_batches(data_iterator))
        finally:
            self._ga_mb_idx = 0
        self._completed_train_steps = getattr(self, "_completed_train_steps", 0) + 1
        return result

    def train_step(self, data_iterator):
        estimate_attention = getattr(getattr(self, "model_config", None), "attention_flops_for_documents", None)
        if estimate_attention is None:
            return self._run_upstream_train_step(data_iterator)

        window_started_at = self._flops_window_started_at
        attention_flops = self._window_attention_flops
        flops_tokens = self._window_flops_tokens
        flops_per_token = self.metrics_processor.num_flops_per_token
        try:
            return self._run_upstream_train_step(data_iterator)
        except Exception:
            self._flops_window_started_at = window_started_at
            self._window_attention_flops = attention_flops
            self._window_flops_tokens = flops_tokens
            self.metrics_processor.num_flops_per_token = flops_per_token
            raise

    def step_batches(self, batches):
        """Adapt this step's batches after any anticipatory scheduling."""
        estimate_attention = getattr(getattr(self, "model_config", None), "attention_flops_for_documents", None)
        if estimate_attention is None:
            return batches
        return self._count_document_flops(batches, estimate_attention)

    # Temporary adapter for https://github.com/pytorch/torchtitan/pull/6325
    # and https://github.com/pytorch/torchtitan/pull/6372 on TorchTitan 0.3.
    # Remove with the DeepSeek-V4 estimator once upstream batch FLOPs are available.
    def _count_document_flops(
        self,
        batches: Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]],
        estimate_attention: Callable[[list[int]], int],
    ) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]]:
        # Validation also starts a new throughput window between training logs.
        if self._flops_window_started_at != self.metrics_processor.time_last_log:
            self._window_attention_flops = self._window_flops_tokens = 0
            self._flops_window_started_at = self.metrics_processor.time_last_log
        num_batches = self.gradient_accumulation_steps * self.num_pipeline_parallel_microbatches
        should_log = self.metrics_processor.should_log(self.step)
        for batch_index, (inputs, labels) in enumerate(batches, start=1):
            self._window_attention_flops += self._batch_attention_flops(inputs, labels, estimate_attention)
            self._window_flops_tokens += labels.numel()
            if should_log and batch_index == num_batches:
                self.metrics_processor.num_flops_per_token = self._document_flops_per_token(
                    self._window_attention_flops, self._window_flops_tokens, estimate_attention
                )
                self._window_attention_flops = 0
                self._window_flops_tokens = 0
            yield inputs, labels

    @staticmethod
    def _batch_attention_flops(
        inputs: dict[str, torch.Tensor],
        labels: torch.Tensor,
        estimate_attention: Callable[[list[int]], int],
    ) -> int:
        from itertools import pairwise

        positions = inputs.get("positions")
        row_length = labels.size(-1)
        if positions is None:
            document_lengths = [row_length] * (labels.numel() // row_length)
        else:
            starts = positions.reshape(-1, row_length) == 0
            starts[:, 0] = True
            offsets = starts.flatten().nonzero().flatten().tolist()
            offsets.append(labels.numel())
            document_lengths = [end - start for start, end in pairwise(offsets)]

        # The pinned data pipeline carries aligned positions, without a padding mask.
        return estimate_attention(document_lengths)

    def _document_flops_per_token(
        self,
        attention_flops: int,
        tokens: int,
        estimate_attention: Callable[[list[int]], int],
        *,
        extra_pg: torch.distributed.ProcessGroup | None = None,
    ) -> int:
        if self._parameter_flops_per_token is None:
            seq_len = self.config.training.seq_len
            static_attention = estimate_attention([seq_len]) // seq_len
            self._parameter_flops_per_token = self.metrics_processor.num_flops_per_token - static_attention

        if self.parallel_dims.dp_enabled or extra_pg is not None:
            from torchtitan.distributed.utils import dist_sum_tensor

            # Raw batches are replicated across CP, TP and PP. Sum only over DP
            # and, for TorchFT, across the active replicas.
            batch_mesh = self.parallel_dims.get_mesh("batch") if self.parallel_dims.dp_enabled else None
            flops_per_mflop = 1_000_000
            totals = torch.tensor([attention_flops // flops_per_mflop, tokens], dtype=torch.int64, device=self.device)
            attention_mflops, tokens = dist_sum_tensor(totals, batch_mesh, extra_pg).tolist()
            attention_flops = attention_mflops * flops_per_mflop

        return self._parameter_flops_per_token + attention_flops // tokens

    def batch_generator(self, data_iterable):
        if self.anticipatory_schedule is not None:
            if data_iterable is not self.dataloader:
                raise ValueError("Anticipatory mode requires the trainer's own resumable dataloader")
            return self.anticipatory_schedule.data
        return super().batch_generator(data_iterable)

    def close(self) -> None:
        activation_offload = getattr(self, "activation_offload", None)
        if activation_offload is not None:
            activation_offload.close()
        super().close()
        affinity = getattr(self, "affinity", None)
        if affinity is not None:
            affinity.stop()
        # ``train.py`` calls ``trainer.close()`` on both the normal and the
        # exception path; give optimizer containers (e.g. the CPU-offload
        # runtime owner) a chance to release their resources there.
        optimizers = getattr(self, "optimizers", None)
        if optimizers is not None and hasattr(optimizers, "close"):
            optimizers.close()


config_manager.register_config_converter(
    Trainer.Config,
    TrainerConfigConverter(
        target_type=TrainerEx.Config,
        component_types={
            "optimizer": OptimizerConfig,
            "checkpoint": CheckpointManager.Config,
            "profiler": CANNProfiler.Config,
            "training": TrainingConfig,
            "parallelism": ParallelismConfig,
        },
    ),
)
