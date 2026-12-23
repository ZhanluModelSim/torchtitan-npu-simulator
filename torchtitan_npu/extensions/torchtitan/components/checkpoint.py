# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint manager extension with NPU-aware save and hash verification."""

from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
import torchtitan.components.checkpoint
from torch.distributed.checkpoint.state_dict_saver import AsyncSaveResponse
from torchtitan.components.checkpoint import (
    MODEL,
    AsyncMode,
)
from torchtitan.components.checkpoint import (
    CheckpointManager as _CheckpointManager,
)
from torchtitan.observability import structured_logger as sl
from torchtitan.tools.logging import logger
from torchtitan.tools.utils import GarbageCollection

from torchtitan_npu.extensions.components.validation import (
    mark_checkpoint_manifest_pending,
    verify_checkpoint_manifest,
    write_checkpoint_manifest,
)


@dataclass(kw_only=True, slots=True)
class CheckpointExtensions:
    verify_hash_manifest: bool = False
    """
    ``verify_hash_manifest`` enables per-file SHA-256 integrity verification.
    On save, a ``_checkpoint_hash_manifest.json`` is written containing the
    SHA-256 hash of every file in the checkpoint directory.  On load,
    the manifest is verified before any weight is materialised; a hash
    mismatch raises ``CheckpointManifestError`` and the load is rejected.
    A missing manifest raises ``FileNotFoundError`` with guidance to set
    ``verify_hash_manifest=False`` when loading a checkpoint without a
    manifest. Verification is not silently skipped. An existing pending
    marker raises ``CheckpointManifestError`` because manifest creation
    did not complete.

    In distributed runs, only rank 0 performs manifest I/O and verification.
    Verification results and exceptions are not broadcast to other ranks.
    If rank 0 raises, other ranks may enter DCP loading; their termination
    relies on launcher failure handling or communication errors/timeouts,
    rather than a synchronized verification failure on every rank.
    """


class CheckpointManager(_CheckpointManager):
    """Checkpoint manager with NPU-specific extensions."""

    @dataclass(kw_only=True, slots=True)
    class Config(_CheckpointManager.Config):
        extensions: CheckpointExtensions = field(default_factory=CheckpointExtensions)

    def __init__(self, config: Config, **kwargs):
        optimizers = kwargs.get("optimizers")
        # NovaSwap views share live CPU swap buffers. Pinned-memory staging
        # overlaps their copy with training, which can reuse those buffers.
        if (
            not getattr(optimizers, "supports_async_with_pinned_mem", True)
            and config.enable
            and config.async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM.value
        ):
            raise ValueError(
                "checkpoint.async_mode='async_with_pinned_mem' is unsupported "
                "with swap_optimizer; use 'disabled' or 'async'"
            )

        self.verify_hash_manifest = config.extensions.verify_hash_manifest
        super().__init__(config=config, **kwargs)

    @torch.no_grad()
    def _save_last_step(self, curr_step: int) -> None:
        if self.last_save_in_hf:
            assert self.last_save_model_only, "Only model can be saved when saving in HF safetensors format."
        if not self.last_save_model_only:
            return super()._save_last_step(curr_step)

        # TorchTitan 0.3.0 drops row-shard attributes during dtype conversion.
        # Recheck this model-only branch when upgrading the upstream checkpointer.
        states = dict(self.states[MODEL].state_dict())
        for key, value in states.items():
            if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.dtype == self.export_dtype:
                continue
            converted = value.to(self.export_dtype)
            for name in ("global_shape", "global_offsets", "local_offsets", "local_sizes"):
                if hasattr(value, name):
                    setattr(converted, name, getattr(value, name))
            states[key] = converted
        logger.info(f"Saving a model only checkpoint in {self.export_dtype} at last step, step {curr_step}.")
        self.dcp_save(
            states,
            checkpoint_id=self._create_checkpoint_id(curr_step),
            async_mode=AsyncMode.DISABLED,
            enable_garbage_collection=True,
            to_hf=self.last_save_in_hf,
        )

    @torch.no_grad()
    def dcp_save(
        self,
        state_dict: dict[str, Any],
        checkpoint_id: str,
        async_mode: AsyncMode,
        enable_garbage_collection: bool = False,
        to_hf: bool = False,
    ) -> Future | AsyncSaveResponse | None:
        if async_mode != AsyncMode.DISABLED or to_hf:
            return super().dcp_save(
                state_dict=state_dict,
                checkpoint_id=checkpoint_id,
                async_mode=async_mode,
                enable_garbage_collection=enable_garbage_collection,
                to_hf=to_hf,
            )

        dcp.save(
            state_dict,
            storage_writer=dcp.FileSystemWriter(
                checkpoint_id,
                per_thread_copy_ahead=0,
            ),
        )
        if enable_garbage_collection:
            GarbageCollection.collect("GC collection invoked by checkpointer.")
        return None

    @sl.log_trace_span("checkpoint_save")
    @torch.no_grad()
    def save(self, curr_step: int, last_step: bool = False) -> bool:
        if self.verify_hash_manifest:
            mark_checkpoint_manifest_pending(self, curr_step, last_step)

        result = super().save(curr_step, last_step)

        if self.verify_hash_manifest:
            write_checkpoint_manifest(self, curr_step, last_step)

        return result

    def dcp_load(self, state_dict, checkpoint_id, from_hf=False, from_quantized=False):
        if self.verify_hash_manifest:
            verify_checkpoint_manifest(checkpoint_id)

        return super().dcp_load(
            state_dict,
            checkpoint_id,
            from_hf,
            from_quantized,
        )


torchtitan.components.checkpoint.CheckpointManager = CheckpointManager
