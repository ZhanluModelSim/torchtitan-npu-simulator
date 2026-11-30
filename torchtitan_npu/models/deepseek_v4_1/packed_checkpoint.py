# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import dataclass

from torchtitan.components.checkpointer.utils import canonical_fqn

from .checkpoint import DeepSeekV41LoRACheckpointManager
from .packed_loading import PACKED_KEY, load_packed_expert_state


class PackedExpertCheckpoint(DeepSeekV41LoRACheckpointManager):
    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV41LoRACheckpointManager.Config):
        pass

    def __init__(self, config, **kwargs):
        if not config.periodic_save_adapter_only or not config.initial_load_in_hf or not config.initial_load_path:
            raise ValueError("Packed experts require a frozen HF base and adapter-only checkpoints")
        super().__init__(config, **kwargs)

    def _validate_native_resume(self, saved_keys):
        if any(PACKED_KEY.fullmatch(key) for key in saved_keys):
            raise ValueError("Native packed base weights cannot be restored; use the frozen HF base")
        super()._validate_native_resume(saved_keys)

    def _hf_base_tensors(self, model_state, checkpoint_id):
        state = super()._hf_base_tensors(model_state, checkpoint_id)
        packed = {name: value for name, value in state.items() if PACKED_KEY.fullmatch(name)}
        if not packed:
            raise ValueError("Expected packed routed projections in the Flash LoRA checkpoint")
        expert_meshes = {
            canonical_fqn(name): module.expert_mesh
            for part in model_state.model
            for name, module in part.named_modules()
            if hasattr(module, "frozen_packed_parameters")
        }
        load_packed_expert_state(
            packed, checkpoint_id, expert_meshes=expert_meshes, process_group=getattr(self, "_metadata_pg", None)
        )
        model_state.load_state_dict(packed)
        return {name: value for name, value in state.items() if name not in packed}
