# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit NPU TorchFT trainer configuration and normal training lifecycle."""

import contextlib
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import timedelta
from typing import cast

import torch
import torch.distributed as dist
import torch_npu
from torch import nn
from torch.distributed.checkpoint.api import CheckpointException
from torchtitan.components.data.loader import DataloaderExhaustedError
from torchtitan.distributed import utils as dist_utils
from torchtitan.experiments.torchft.trainer import FaultTolerantTrainer, FaultTolerantTrainingEngine
from torchtitan.models.common.aux_loss import collect_aux_loss_metrics

from torchtitan_npu.extensions.torchtitan.experiments.torchft.ft_manager import FTManagerEx
from torchtitan_npu.extensions.torchtitan.experiments.torchft.last_words.checkpoint import LastWordsCheckpointManager
from torchtitan_npu.extensions.torchtitan.experiments.torchft.last_words.checkpoint_schema import (
    checkpoint_config_signatures,
    tokenizer_asset_digest,
)
from torchtitan_npu.extensions.torchtitan.experiments.torchft.last_words.worker import (
    LastWordsExitError,
    LastWordsStopRequestedError,
    LastWordsWorkerController,
)
from torchtitan_npu.extensions.torchtitan.experiments.torchft.manager import ManagerEx
from torchtitan_npu.extensions.torchtitan.experiments.torchft.optimizer import (
    TorchFTOptimEx,
    TorchFTOptimizersContainerEx,
)
from torchtitan_npu.extensions.torchtitan.experiments.torchft.recovery.step_recovery import (
    StepRecovery,
    reset_failed_iteration,
)
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx, TrainingEngineEx
from torchtitan_npu.models.deepseek_v4.model import DeepSeekV4Model

from .last_words.rng import RNG_STATE, RNGCheckpointState


class FaultTolerantTrainingEngineEx(TrainingEngineEx, FaultTolerantTrainingEngine):
    """TorchFT training engine with the NPU microbatch lifecycle hooks."""

    ft_manager: FTManagerEx
    fault_tolerance: FTManagerEx.Config  # pyrefly: ignore [bad-override]
    checkpointer: LastWordsCheckpointManager  # pyrefly: ignore [bad-override]
    optim: TorchFTOptimEx  # pyrefly: ignore [bad-override]
    last_words_completed: dict | None = None

    def _initialize_optim(self) -> None:
        # Overrides run after recipe validation and may change component owners.
        if not isinstance(self.config.optim, TorchFTOptimEx.Config) or not isinstance(
            self.config.optim.optimizer, TorchFTOptimizersContainerEx.Config
        ):
            raise ValueError("NPU TorchFT requires TorchFTOptimEx and TorchFTOptimizersContainerEx")
        super()._initialize_optim()

    def state_dict(self):
        if self.last_words_completed is not None:
            return dict(self.last_words_completed)
        return super().state_dict()

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        if self.fault_tolerance.last_words.enable:
            self.last_words_completed = dict(
                state_dict, last_words_num_updates=state_dict.get("last_words_num_updates", state_dict["step"])
            )

    def record_last_words_boundary(self, *, committed: bool):
        state = super().state_dict()
        previous = self.last_words_completed
        updates = previous["last_words_num_updates"] if previous is not None else state["step"] - int(committed)
        self.last_words_completed = dict(state, last_words_num_updates=updates + int(committed))
        return self.last_words_completed

    def finish_discarded_step(self) -> None:
        """Advance the consumed attempt without updating weights or EMA.

        Match upstream FT rejection: training.steps counts consumed attempts,
        including rejected ones, rather than successful parameter updates.
        """
        self.optim.lr_schedulers.step()
        self.num_completed_steps += 1


class FaultTolerantTrainerEx(TrainerEx, FaultTolerantTrainer):
    engine: FaultTolerantTrainingEngineEx  # pyrefly: ignore [bad-override]
    last_words: LastWordsWorkerController | None
    _last_words_rng_state: RNGCheckpointState | None

    @dataclass(kw_only=True, slots=True)
    class Config(TrainerEx.Config):  # pyrefly: ignore [bad-override]
        optim: TorchFTOptimEx.Config = field(default_factory=TorchFTOptimEx.Config)  # pyrefly: ignore [bad-override]
        fault_tolerance: FTManagerEx.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=FTManagerEx.Config
        )
        checkpointer: LastWordsCheckpointManager.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=lambda: LastWordsCheckpointManager.Config(enable_ft_dataloader_checkpoints=True)
        )

        def _post_init_optimizer(self) -> None:
            # The TorchFT optimizer config uses its own container schema.
            pass

    def __init__(self, config: Config) -> None:
        self.last_words = None
        self._last_words_rng_state = None
        self._last_words_updating = False
        self._validate_supported_config(config)
        signatures = checkpoint_config_signatures(config) if config.fault_tolerance.last_words.enable else None
        super().__init__(config)
        engine = self.engine
        ft_manager = engine.ft_manager
        if not isinstance(ft_manager, FTManagerEx):
            raise TypeError("FaultTolerantTrainerEx requires FTManagerEx")
        manager = ft_manager.manager
        if not isinstance(manager, ManagerEx):
            raise TypeError("FaultTolerantTrainerEx requires ManagerEx")
        self.recovery = StepRecovery(
            ft_manager.process_group.recovery,
            manager=manager,
            model_parts=cast("list[nn.Module]", engine.model_parts),
            train_state=engine,
            finish_discarded_step=engine.finish_discarded_step,
            max_consecutive_recoveries=config.fault_tolerance.max_consecutive_hccl_recoveries,
            reset_auxiliary_state=self._reset_auxiliary_state,
        )

        if signatures is not None:
            if not isinstance(engine.checkpointer, LastWordsCheckpointManager):
                raise TypeError("Last words requires LastWordsCheckpointManager")
            # DCP requests only the keys declared by its destination state.
            engine.record_last_words_boundary(committed=False)
            engine.checkpointer.last_words_cursor_current = True
            engine.checkpointer.tokenizer_sha256 = tokenizer_asset_digest(config.hf_assets_path)
            self._last_words_rng_state = RNGCheckpointState(engine.device, dist.get_rank())
            self._last_words_rng_state.capture()
            engine.checkpointer.rng_state = self._last_words_rng_state
            engine.checkpointer.ft_states[RNG_STATE] = self._last_words_rng_state
            self.last_words = LastWordsWorkerController(
                config.fault_tolerance.last_words,
                folder=engine.checkpointer.folder,
                replica_id=ft_manager.replica_id,
                num_replicas=ft_manager.group_size,
                rank=dist.get_rank(),
                world_size=dist.get_world_size(),
                on_stop=self._request_fixed_last_words_stop,
            )
            engine.optim.optimizers.on_last_words_update = self._mark_last_words_updating
            engine.checkpointer.last_words = self.last_words
            engine.checkpointer.last_words_signature = signatures[0]
            engine.checkpointer.last_words_resume_signatures = signatures
            # Cursor DCP uploads run in background threads on checkpointer.pg.
            # Control collectives must never share their ordering domain.
            engine.checkpointer._last_words_control_pg = dist.new_group(
                backend="gloo", timeout=timedelta(seconds=config.fault_tolerance.last_words.timeout_seconds)
            )
            ft_manager.process_group.recovery.last_words_request = self.last_words.request_terminal_stop

            def stop_requested():
                assert self.last_words is not None
                return self.last_words.requested

            ft_manager.process_group.recovery.last_words_stop_requested = stop_requested
            manager.last_words_stop_requested = stop_requested
            manager.last_words_request = self.last_words.request_terminal_stop
            self.last_words.start()

    def _request_fixed_last_words_stop(self):
        control = self.last_words
        assert control is not None
        completed = self.engine.last_words_completed
        updates = completed.get("last_words_num_updates", completed["step"]) if completed is not None else 0
        if (
            threading.current_thread() is control._thread
            and updates == 0
            and not self._last_words_updating
            and not self.engine.ft_manager.manager.commit_authorized
        ):
            # Initial compilation cannot create a completed cursor. Advertise
            # this CPU fact instead of consuming the save deadline waiting for
            # compilation/first communication. The external job manager owns
            # terminal teardown. A local training-thread error still finishes
            # its iteration cleanup before its usual explicit save refusal.
            control.update_status("ineligible")
            return
        self.engine.ft_manager.process_group.recovery.request_last_words_stop()

    def _initialize_trainer(self, config: TrainerEx.Config) -> None:
        # Native FT initialization accounts for all replicas in dataloader
        # sharding and accumulation; the ordinary Trainer cannot do that.
        FaultTolerantTrainer.__init__(self, cast("FaultTolerantTrainer.Config", config))

    @staticmethod
    def _validate_supported_config(config: Config) -> None:
        FTManagerEx.validate_config(config.fault_tolerance)
        if not isinstance(config.optim, TorchFTOptimEx.Config) or not isinstance(
            config.optim.optimizer, TorchFTOptimizersContainerEx.Config
        ):
            raise ValueError("NPU TorchFT requires TorchFTOptimEx and TorchFTOptimizersContainerEx")
        if config.sdc_replayer is not None:
            raise ValueError("The pinned TorchFT trainer does not support the upstream SDC replay engine")
        if config.checkpointer is None or not config.checkpointer.enable_ft_dataloader_checkpoints:
            raise ValueError("NPU TorchFT requires checkpoint and per-replica dataloader checkpointing")

        if config.fault_tolerance.last_words.enable:
            if config.fault_tolerance.enable_elastic:
                raise ValueError("Last words is save-only; disable elastic recovery")
            if not os.environ.get("LAST_WORDS_SESSION_FILE"):
                raise ValueError("Last words requires a service-issued LAST_WORDS_SESSION_FILE")
            if config.checkpointer.load_only:
                raise ValueError("TorchFT last words requires writable checkpointing")
            if config.optim.ema is not None:
                raise ValueError("TorchFT last words does not support EMA weights")
            required = {"model", "optimizer", "lr_scheduler", "train_state", "dataloader", "torchft"}
            excluded = required.intersection(config.checkpointer.exclude_from_loading)
            if excluded:
                raise ValueError(f"Last words complete recovery cannot exclude training state: {sorted(excluded)}")

        if not isinstance(config.model, DeepSeekV4Model.Config):
            raise ValueError("NPU TorchFT currently supports DeepSeek-V4 Flash recipes only")

        parallelism = config.parallelism
        if parallelism.data_parallel_replicate_degree != 1 and not getattr(
            parallelism, "disable_expert_replication", False
        ):
            raise ValueError(
                "NPU TorchFT requires data_parallel_replicate_degree=1 unless disable_expert_replication is enabled"
            )
        if parallelism.data_parallel_shard_degree <= 1 or parallelism.expert_parallel_degree <= 1:
            raise ValueError("NPU TorchFT currently requires both FSDP and expert parallelism")
        if (
            parallelism.tensor_parallel_degree != 1
            or parallelism.context_parallel_degree != 1
            or parallelism.pipeline_parallel_degree != 1
        ):
            raise ValueError("NPU TorchFT currently supports FSDP+EP only; TP, CP and PP are unsupported")

    @torch.no_grad()
    def _reset_auxiliary_state(self) -> None:
        engine = self.engine
        if engine._sdc is not None:
            engine._sdc.discard_step()
        # Auxiliary-loss modules expose a local accumulator and shared step metrics.
        # Inspect that state without coupling recovery to a model's patch class.
        for part in self.engine.model_parts:
            for module in part.modules():
                accumulator = module._buffers.get("instance_acc")
                step_metrics = getattr(type(module), "group_acc", None)
                if isinstance(accumulator, torch.Tensor) and isinstance(step_metrics, dict):
                    accumulator.zero_()
                    step_metrics.clear()

    def train_step(self, data_iterator):
        if self.last_words is not None:
            return self._last_words_train_step(data_iterator)
        return self.recovery.run_step(self._train_step, data_iterator)

    def _last_words_train_step(self, data_iterator):
        control = self.last_words
        assert control is not None
        if self.engine.checkpointer.last_words_stop_requested():
            raise LastWordsStopRequestedError
        control.update_status("forward_backward", state=self.engine.last_words_completed)
        self.engine.checkpointer.last_words_cursor_current = False
        self._last_words_updating = False
        attempt_failed = False
        exhausted = None
        result = None
        try:
            result = self._train_step(data_iterator)
        except DataloaderExhaustedError as error:
            exhausted = error
        except (Exception, CheckpointException) as error:
            control.request_terminal_stop(f"{type(error).__name__}: {error}")
            # The optimizer wrapper marks this before the first optimizer/pre-hook.
            if self._last_words_updating or self.engine.ft_manager.manager.last_words_restore_incomplete:
                control.update_status("ineligible")
                raise LastWordsExitError("Optimizer or scheduler update incomplete; replica cannot dump") from error
            self._discard_last_words_attempt()
            attempt_failed = True
        manager = self.engine.ft_manager.manager
        assert isinstance(manager, ManagerEx)
        if exhausted is None and not attempt_failed and not manager.commit_authorized:
            control.request_terminal_stop("TorchFT rejected an uncommitted attempt")
            self._discard_last_words_attempt()
        # Recoverable failures and normal returns must enter the same vote.
        # Otherwise one shard can wait for frozen files while its peer waits
        # in this collective, losing an otherwise complete healthy replica.
        if self.engine.checkpointer.last_words_stop_requested():
            raise LastWordsStopRequestedError
        if exhausted is not None:
            # The upstream loop cancels this partial step and finishes normally.
            raise exhausted
        return result

    def _last_words_step_batches(self, data_iterator):
        # Agree on the whole accumulation window before entering the DP token reduction.
        batches = []
        control = self.last_words
        assert control is not None
        try:
            for _ in range(self.gradient_accumulation_steps * self.num_pp_microbatches):
                batches.append(next(data_iterator))
        except (StopIteration, DataloaderExhaustedError):
            ready = 0
        except Exception as error:
            control.request_terminal_stop(f"Failed to read a training batch: {error}")
            # A negative sum distinguishes read errors from any mix of EOF and ready ranks.
            ready = -control.world_size
        else:
            ready = 1
        group = self.engine.checkpointer._last_words_control_pg
        available = torch.tensor(ready, dtype=torch.int32)
        dist.all_reduce(available, group=group)
        count = int(available.item())
        if count < 0:
            control.request_terminal_stop()
            raise DataloaderExhaustedError()
        if control.rank == 0:
            control.record_input(self.engine.num_completed_steps + 1, exhausted=count == 0)
        if count != dist.get_world_size(group):
            if count:
                control.request_terminal_stop("Replica ranks exhausted their inputs at different times")
            raise DataloaderExhaustedError()
        return batches

    def _discard_last_words_attempt(self):
        try:
            self.engine.ft_manager.process_group.recovery.prepare_for_terminal_save()
            reset_failed_iteration(self.engine.model_parts)
            self._reset_auxiliary_state()
            torch_npu.npu.synchronize()
        except Exception as error:
            assert self.last_words is not None
            self.last_words.update_status("ineligible")
            raise LastWordsExitError("Device state unavailable for emergency save") from error

    def _finish_last_words(self):
        assert self.engine.last_words_completed is not None and self.last_words is not None
        manager = self.engine.ft_manager.manager
        if self._last_words_updating or manager.last_words_restore_incomplete or manager.commit_unknown:
            self.last_words.request_terminal_stop("Incomplete update/healing or unknown commit")
            self.last_words.update_status("ineligible")
            raise LastWordsExitError("Incomplete update/healing or unknown commit; replica cannot dump")
        if self._last_words_rng_state is None:
            self.last_words.update_status("ineligible")
            raise LastWordsExitError("Completed random streams are unavailable; replica cannot dump")
        # This snapshot is updated only at a committed boundary or by DCP load.
        self._last_words_rng_state.restore()
        self.engine.load_state_dict(self.engine.last_words_completed)
        self.engine.checkpointer.save_last_words(self.engine.last_words_completed)

    def train(self):
        try:
            try:
                result = FaultTolerantTrainer.train(self)
                if self.last_words is not None:
                    self.engine.checkpointer.finish_pending_save()
                    self.last_words.finish_training()
            except LastWordsStopRequestedError:
                self._finish_last_words()
                return
        except BaseException:
            if self.last_words is not None:
                with contextlib.suppress(Exception):
                    self.last_words.fail_training()
            raise
        return result

    def _mark_last_words_updating(self):
        self._last_words_updating = True
        assert self.last_words is not None
        self.last_words.update_status("updating")

    def close(self):
        control = getattr(self, "last_words", None)
        try:
            return super().close()
        finally:
            if control is not None:
                control.close()

    def _step_optimizer_and_scheduler(self):
        grad_norm = self.engine.optim_step()
        if self.last_words is None:
            self.recovery.mark_step_finished()
        else:
            torch_npu.npu.synchronize()
            assert self._last_words_rng_state is not None
            self._last_words_rng_state.capture()
            state = self.engine.record_last_words_boundary(committed=True)
            self.engine.checkpointer.last_words_state = state
            self.engine.checkpointer.last_words_cursor_current = True
            self._last_words_updating = False
            self.last_words.update_status("completed", state=state)
        return grad_norm

    def _train_step(self, data_iterator: Iterator):
        with self._document_flops_window():
            return self._run_ft_train_step(data_iterator)

    def _run_ft_train_step(self, data_iterator: Iterator):
        """Finish cross-replica metrics collectives before authorizing an update."""
        engine = self.engine
        parallelism_context = engine.parallelism_context
        current_step = engine.num_completed_steps + 1
        lr = engine.optim.lr_schedulers.schedulers[0].get_last_lr()[0]
        should_log = self.metrics_processor.should_log(current_step)
        if self.metrics_processor.step_last_log == engine.num_completed_steps:
            self.metrics_processor.reset()

        if self.last_words is not None:
            data_iterator = iter(self._last_words_step_batches(data_iterator))
        microbatch_groups = []
        local_loss_tokens: torch.Tensor | None = None
        local_routing_tokens: torch.Tensor | None = None
        for _ in range(self.gradient_accumulation_steps):
            microbatches = []
            for _ in range(self.num_pp_microbatches):
                microbatch = next(data_iterator)
                self._accumulate_flops(microbatch)
                if local_loss_tokens is None:
                    local_loss_tokens = torch.zeros_like(microbatch.loss_token_counts)
                    local_routing_tokens = torch.zeros_like(microbatch.routing_token_counts)
                local_loss_tokens.add_(microbatch.loss_token_counts)
                assert local_routing_tokens is not None
                local_routing_tokens.add_(microbatch.routing_token_counts)
                microbatches.append(microbatch)
            microbatch_groups.append(microbatches)

        assert local_loss_tokens is not None
        assert local_routing_tokens is not None
        num_loss_objectives = local_loss_tokens.numel()
        global_token_counts = torch.cat((local_loss_tokens.reshape(-1), local_routing_tokens.reshape(-1))).to(
            engine.device
        )
        if parallelism_context.dp_enabled:
            dp_mesh = parallelism_context.get_mesh("dp")
            global_token_counts = dist_utils.dist_sum_tensor(global_token_counts, dp_mesh)
        global_loss_token_counts = global_token_counts[:num_loss_objectives].reshape(local_loss_tokens.shape)
        global_routing_token_counts = global_token_counts[num_loss_objectives:].reshape(local_routing_tokens.shape)

        forward_backward_result = engine.forward_backward(
            microbatch_groups=microbatch_groups,
            global_loss_token_counts=global_loss_token_counts,
            global_routing_token_counts=global_routing_token_counts,
        )

        if not should_log:
            self._step_optimizer_and_scheduler()
            return

        # No new cross-replica collective may be issued after a successful vote,
        # so finish the logging metrics before the optimizer commit.
        accumulated_loss = forward_backward_result.loss
        if parallelism_context.dp_cp_enabled:
            ft_pg = engine.ft_manager.loss_sync_pg
            assert ft_pg is not None, "Synchronous TorchFT requires a loss process group"
            loss_mesh = parallelism_context.get_optional_mesh("loss")
            local_main_tokens = local_loss_tokens if local_loss_tokens.ndim == 0 else local_loss_tokens[0]
            global_main_tokens = (
                global_loss_token_counts if global_loss_token_counts.ndim == 0 else global_loss_token_counts[0]
            )
            local_avg_loss = accumulated_loss * global_main_tokens / local_main_tokens
            global_avg_loss = dist_utils.dist_sum(accumulated_loss, loss_mesh, ft_pg) / ft_pg.size()
            global_max_loss = dist_utils.dist_max(local_avg_loss, loss_mesh, ft_pg)
            global_ntokens_seen = dist_utils.dist_sum(
                torch.tensor(engine.ntokens_seen, dtype=torch.int64, device=engine.device),
                loss_mesh,
                ft_pg,
            )
        else:
            global_avg_loss = global_max_loss = accumulated_loss.item()
            global_ntokens_seen = engine.ntokens_seen

        if self._attention_flops is not None:
            self.metrics_processor.num_flops_per_token = self._document_flops_per_token(
                extra_pg=engine.ft_manager.loss_sync_pg
            )
        grad_norm = self._step_optimizer_and_scheduler()

        self.metrics_processor.log(
            current_step,
            global_avg_loss,
            global_max_loss,
            grad_norm.item(),
            extra_metrics={
                "n_tokens_seen": global_ntokens_seen,
                "lr": lr,
                **collect_aux_loss_metrics(parallelism_context),
            },
        )
