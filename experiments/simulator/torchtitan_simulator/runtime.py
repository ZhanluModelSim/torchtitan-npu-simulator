# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit runtime activation; imports alone never install simulator patches."""

from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from weakref import WeakValueDictionary

import torch

from torchtitan_simulator import meta_env
from torchtitan_simulator.compat.amp import install_meta_autocast, install_meta_checkpoint_recompute_cast
from torchtitan_simulator.compat.cann_metadata import install_metadata_dispatch
from torchtitan_simulator.compat.fsdp import validate_fsdp_capture
from torchtitan_simulator.compat.loss import install_chunked_loss_policy_restore
from torchtitan_simulator.compat.optimizer import install_meta_optimizer
from torchtitan_simulator.compat.patches import PatchScope
from torchtitan_simulator.compat.rotary import install_rotary_bridge
from torchtitan_simulator.config import override_target


@dataclass
class RuntimeSession:
    patches: PatchScope
    capabilities: dict

    def configure_model(self, prepared):
        from torchtitan_simulator.compat.target import install_target_selection

        self.capabilities.update(
            install_target_selection(
                self.patches,
                prepared.simulation.target_npu_device_type,
                model_name=prepared.trainer.model_spec.name,
            )
        )
        if (
            prepared.trainer.model_spec.name == "block_diffusion"
            and prepared.simulation.activation_checkpoint_mode == "selective"
        ):
            from torch.utils import checkpoint

            # Nested router FSDP may emit different record scopes on replay.
            # Keep the profiler calls, but exclude their handles from the SAC cache.
            profiler_ops = {
                torch.ops.profiler._record_function_enter_new.default,
                torch.ops.profiler._record_function_exit._RecordFunction,
            }
            self.patches.replace(checkpoint, "SAC_IGNORED_OPS", checkpoint.SAC_IGNORED_OPS | profiler_ops)
        if any(group.optimizer_name == "DistMuon" for group in prepared.trainer.optimizer.param_groups):
            from torchtitan_simulator.compat.muon import install_meta_muon

            self.capabilities.update(
                install_meta_muon(self.patches, bucket_count=prepared.simulation.muon_bucket_count)
            )
        imports = prepared.trainer.override.imports
        import_targets = [override_target(entry) for entry in imports]
        if prepared.trainer.model_spec.name in {"deepseek_v3_2", "glm5_2"}:
            from torchtitan_simulator.compat.sparse_attention import (
                install_tnd_sparse_attention_meta_support,
                observe_tnd_sparse_cp,
            )

            self.capabilities[f"{prepared.trainer.model_spec.name}_sparse_autograd"] = (
                install_tnd_sparse_attention_meta_support(self.patches)
            )
            if prepared.simulation.context_parallel_degree > 1:
                observe_tnd_sparse_cp(self.patches)
        if prepared.simulation.enable_quantized_training or any(
            target.startswith("torchtitan_npu.override.common.swiglu_group.") for target in import_targets
        ):
            from torchtitan_simulator.compat.swiglu import install_meta_swiglu_autograd

            self.capabilities["swiglu_meta_autograd"] = install_meta_swiglu_autograd(self.patches)
        if (
            prepared.simulation.enable_omni_fusion
            or prepared.trainer.model_spec.name in {"kimi_k3", "kimi_k3_1", "qwen3_5"}
            or any(
                target
                in {
                    "torchtitan_npu.override.common.varlen_attention.asc",
                    "torchtitan_npu.override.common.varlen_attention.asc_cp",
                }
                for target in import_targets
            )
        ):
            import spmd_types

            from torchtitan_simulator.compat.attention import _FusionAttentionV3MetaAutograd

            spmd_types.register_local_autograd_function(_FusionAttentionV3MetaAutograd)
        if prepared.trainer.model_spec.name in {"kimi_k3", "kimi_k3_1"}:
            from torchtitan_simulator.compat.kimi import install_kimi_virtual_fusions

            install_kimi_virtual_fusions(self.patches)
            self.capabilities["kimi_virtual_fusions"] = "dispatcher Meta/autograd; legacy fusion boundaries"
        if prepared.trainer.model_spec.name == "kimi_k3_1":
            from torchtitan_simulator.compat.kimi_dsa import install_kimi_dsa_native_capture

            install_kimi_dsa_native_capture(self.patches, short_sparse=prepared.simulation.kimi_k31_short_sparse)
            self.capabilities["kimi_dsa_native_capture"] = "absorbed SFA with shared latent KV and native gradients"
        if prepared.trainer.model_spec.name == "etd100t":
            from torchtitan_simulator.compat.etd import install_etd_virtual_fusions

            install_etd_virtual_fusions(self.patches)
            self.capabilities["etd_virtual_fusions"] = (
                "chunked KDA dispatcher Meta/autograd boundary over the A8 delta-rule recurrence"
            )
            from torchtitan_simulator.compat.system3_engram import install_system3_engram_meta_support

            self.capabilities["etd_engram_sparse_table"] = install_system3_engram_meta_support(self.patches)
        if prepared.trainer.model_spec.name == "a8":
            from torchtitan_simulator.compat.cp_exchange import observe_a8_cp_exchange
            from torchtitan_simulator.compat.system3_engram import install_system3_engram_meta_support

            observe_a8_cp_exchange(self.patches)
            self.capabilities["a8_engram_host_table"] = install_system3_engram_meta_support(self.patches)
            if prepared.trainer.model_spec.flavor.startswith("20t_etd"):
                from torchtitan_simulator.compat.system3_fusions import install_system3_virtual_fusions

                install_system3_virtual_fusions(self.patches)
                self.capabilities["a8_etd_fusions"] = "System3 ISA, GDN2, mHC and Engram"
            else:
                from torchtitan_simulator.compat.a8_model_a import install_model_a_fusions

                self.capabilities.update(install_model_a_fusions(self.patches))
        if prepared.trainer.model_spec.name == "omni100t" and prepared.trainer.activation_checkpoint is not None:
            from torchtitan.distributed import activation_checkpoint

            # Eager-only Omni needs no compile/PP workaround. Do not change
            # process-global Dynamo cache policy for subsequent simulations.
            self.patches.replace(activation_checkpoint, "_disable_dynamo_lru_cache", lambda: None)
        if prepared.simulation.enable_omni_fusion:
            from torchtitan_simulator.compat.omni100t import install_omni_fusions

            self.capabilities.update(install_omni_fusions(self.patches))
        if getattr(prepared.trainer.model_spec.model, "fsdp_capture_layout", False):
            from torchtitan_simulator.compat.omni100t import install_vocab_routing

            install_vocab_routing(self.patches)
        if prepared.trainer.model_spec.name == "omni100t" and getattr(
            prepared.trainer.model_spec.model.geometry, "host_engram", False
        ):
            from torchtitan_simulator.compat.system3_engram import install_system3_engram_meta_support

            description = install_system3_engram_meta_support(self.patches)
            if prepared.simulation.omni_engram_residency == "npu":
                self.capabilities["omni_engram_device_table"] = "balanced row routing, device gather and sparse updates"
            else:
                self.capabilities["omni_engram_host_table"] = description
            if prepared.simulation.enable_omni_engram_prefetch:
                self.capabilities["omni_engram_prefetch"] = "same-layer attention and independent lookup stream"
        if prepared.trainer.model_spec.name == "system3":
            from torchtitan_simulator.compat.system3_engram import install_system3_engram_meta_support
            from torchtitan_simulator.compat.system3_fusions import install_system3_virtual_fusions

            install_system3_virtual_fusions(self.patches)
            self.capabilities["system3_virtual_fusions"] = (
                "swiglu_clamp, gdn2_chunked, isa_indexer, isa_sparse_attention, mhc_sinkhorn, "
                "engram_hash and engram_gate dispatcher Meta/autograd boundaries; "
                "native npu_rotary_mul half-mode rope"
            )
            self.capabilities["system3_engram_host_table"] = install_system3_engram_meta_support(self.patches)
        if prepared.trainer.model_spec.name == "qwen3_5":
            from torchtitan_simulator.compat.qwen3_5 import install_qwen3_5_meta_support

            install_qwen3_5_meta_support(self.patches)
            self.capabilities["qwen3_5_gdn_meta_bridge"] = (
                "dispatcher Meta/autograd; Triton GDN fusion boundary and text input adapter"
            )
            if prepared.simulation.context_parallel_degree > 1:
                self.capabilities["qwen3_5_cp_capture"] = (
                    "contiguous native head exchanges; host-planned global document offsets; "
                    "native TND attention autograd"
                )
        if prepared.trainer.model_spec.name == "multi_head_moe" and prepared.trainer.model_spec.model.head_parallel:
            from torchtitan_simulator.compat.routing import observe_head_parallel_exchange

            observe_head_parallel_exchange(self.patches)
        if prepared.trainer.model_spec.name == "multi_head_moe" and prepared.simulation.enable_bsa_fusion:
            from torchtitan_simulator.compat.multi_head_moe import install_multi_head_moe_meta_support

            install_multi_head_moe_meta_support(self.patches)
            self.capabilities["multi_head_moe_bsa_virtual_fusions"] = (
                "dispatcher Meta/autograd; opt-in BSA block-sparse attention fusion boundary"
            )
        if prepared.trainer.model_spec.name == "sys2mot":
            # The host Engram table's capture faces are the family's storage
            # semantics, not a fusion knob: they install with or without the
            # fused boundaries.
            from torchtitan_simulator.compat.sys2mot_engram import install_sys2mot_host_engram_meta_support

            self.capabilities["sys2mot_engram_host_table"] = install_sys2mot_host_engram_meta_support(self.patches)
        if prepared.trainer.model_spec.name == "sys2mot" and prepared.simulation.enable_sys2mot_fusion:
            from torchtitan_simulator.compat.sys2mot import install_sys2mot_meta_support

            bridges = install_sys2mot_meta_support(self.patches)
            self.capabilities["sys2mot_flash_attention_meta_bridge"] = (
                "dispatcher Meta/autograd; NPU FlashAttention fusion boundary for the ViT SDPA"
            )
            self.capabilities["sys2mot_norm_rotary_capture_boundaries"] = (
                f"vendor fused npu.npu_rms_norm / npu.npu_rotary_mul[half] with Meta autograd bridges ({bridges})"
            )
        if prepared.trainer.model_spec.name == "block_diffusion" and prepared.simulation.enable_block_diffusion_fusion:
            from torchtitan_simulator.compat.block_diffusion import install_block_diffusion_fusion

            install_block_diffusion_fusion(self.patches)
            self.capabilities["block_diffusion_fused_boundaries"] = (
                "dispatcher Meta/autograd; opt-in gated retrieval tiles and linear attention scan fusion boundaries"
            )
        if prepared.trainer.model_spec.name == "glm5_next":
            from torchtitan_simulator.compat.flash_attention import install_meta_flash_attention
            from torchtitan_simulator.compat.glm5_next import (
                install_glm5_next_input_adapter,
                install_glm5_next_meta_support,
            )
            from torchtitan_simulator.compat.swiglu import install_npu_swiglu_autograd

            install_glm5_next_meta_support(self.patches)
            install_glm5_next_input_adapter(self.patches)
            self.capabilities["glm5_next_meta_bridge"] = (
                "meta nonzero assumption for the DSA indexer pooling; maskless text input adapter"
            )
            self.capabilities["glm5_next_swiglu_meta_autograd"] = install_npu_swiglu_autograd(self.patches)
            self.capabilities["glm5_next_flash_attention_bridge"] = install_meta_flash_attention(self.patches)
        if prepared.trainer.model_spec.name == "motvla":
            from torchtitan_simulator.compat.motvla import (
                install_motvla_fusions,
                install_motvla_meta_routing,
            )

            cfg = prepared.trainer.model_spec.model
            image_tokens = cfg.views * cfg.geometry.image_tokens
            install_motvla_meta_routing(
                self.patches,
                image_tokens=image_tokens,
                prefix_tokens=image_tokens + prepared.simulation.seq_len,
            )
            install_motvla_fusions(self.patches)
            self.capabilities["motvla_fusions"] = (
                "fused::rms_norm and fused::gqa_sink_attention boundaries; kernels keep the "
                "reference math verbatim; RMSNorm priced by the RMSNorm family, attention by "
                "FlashAttention with causal-bound mask ratio and one sink softmax slot"
            )
            if cfg.grouped_experts:
                from torchtitan_simulator.compat.motvla import install_motvla_grouped_offsets

                install_motvla_grouped_offsets(self.patches)
            self.capabilities["motvla_routing"] = (
                "fixed-shape nonzero and bincount; balanced expert counts, all image tokens valid, "
                "seven text pads; " + ("grouped expert GEMMs" if cfg.grouped_experts else "eager experts")
            )
        if prepared.trainer.model_spec.name == "deepseek_v4_1":
            from torchtitan_simulator.compat.deepseek_v4_1 import install_deepseek_v4_1_meta_support

            install_deepseek_v4_1_meta_support(self.patches)
            self.capabilities["deepseek_v4_1_engram_meta_bridge"] = (
                "Meta parameter and buffer init for the host-offload Engram table (real residency stays CPU); "
                "HostEngramLookup exposes visible H2D transfers (EP=1) and balanced functional all-to-all "
                "exchanges (EP>1) with SparseAdam updates through virt.sparse_adam_update"
            )
            self.capabilities["deepseek_v4_1_metadata_map"] = (
                "native preprocess_inputs producing the per-backend AttentionMetadataMap"
            )
        if "torchtitan_npu.override.common.rms_norm.asc" in import_targets:
            from torchtitan_simulator.compat.norm import install_meta_norm_autograd, install_meta_norm_buffers

            owner = import_module("torchtitan_npu.override.common.rms_norm")
            install_meta_norm_buffers(self.patches, owner.AscRMSNorm)
            self.capabilities["rms_norm_buffer_device"] = "meta"
            self.capabilities["rms_norm_meta_autograd"] = install_meta_norm_autograd(self.patches)
        if "torchtitan_npu.override.deepseek_v4_1.mhc.asc_sinkhorn" in import_targets:
            from torchtitan_simulator.compat.mhc import install_meta_sinkhorn_autograd

            self.capabilities["mhc_sinkhorn_meta_autograd"] = install_meta_sinkhorn_autograd(self.patches)
        if "torchtitan_npu.override.common.token_dispatcher.asc" in import_targets:
            from torchtitan_simulator.compat.permute import install_meta_permute_autograd

            self.capabilities["token_permute_meta_autograd"] = install_meta_permute_autograd(self.patches)
        if "torchtitan_npu.override.common.fusion_attention.asc" in import_targets:
            from torchtitan_simulator.compat.attention import install_npu_fusion_attention_autograd

            self.capabilities["npu_fusion_attention_meta_autograd"] = install_npu_fusion_attention_autograd(
                self.patches
            )
        if any(
            target
            in {
                "torchtitan_npu.override.common.varlen_attention.asc",
                "torchtitan_npu.override.common.varlen_attention.asc_cp",
            }
            for target in import_targets
        ):
            from torchtitan_simulator.compat.attention import install_meta_fusion_attention_autograd

            self.capabilities["fusion_attention_meta_autograd"] = install_meta_fusion_attention_autograd(self.patches)
        if any(target.startswith("torchtitan_npu.override.common.rope.") for target in import_targets):
            owner = import_module("torchtitan_npu.override.common.rope")
            if hasattr(owner, "_INTERLEAVED_CACHE_POOL"):
                # Buffers receive mesh-specific SPMD annotations. Sharing them
                # across captures with different logical worlds is invalid.
                self.patches.replace(owner, "_INTERLEAVED_CACHE_POOL", WeakValueDictionary())
                self.capabilities["rope_cache_scope"] = "capture"
        if any(
            target.startswith(
                (
                    "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
                    "torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc",
                )
            )
            for target in import_targets
        ):
            self.capabilities["cann_metadata"] = install_metadata_dispatch(self.patches)


@contextmanager
def meta_runtime():
    if meta_env._is_meta_simulation:
        raise RuntimeError("Nested simulator runtime activation is not supported")
    fsdp_compatibility = validate_fsdp_capture()
    # Static declarations for simulator-supported main-package custom wrappers.
    import_module("torchtitan_simulator.compat.moe_tensor_semantics")
    previous_context = dict(meta_env._pp_context)
    previous_fsdp_state = dict(meta_env._fsdp_state)
    previous_comm_layer = meta_env._comm_layer
    previous_metadata_inference = meta_env._in_metadata_inference
    with PatchScope() as scope:
        capabilities = install_rotary_bridge(scope)
        capabilities["fsdp_capture_compatibility"] = fsdp_compatibility
        install_meta_autocast(scope)
        install_meta_checkpoint_recompute_cast(scope)
        install_meta_optimizer(scope)
        install_chunked_loss_policy_restore(scope)
        previous_multithreading = torch.autograd.is_multithreading_enabled()
        # SPMD contexts carry TLS and must remain on the executing thread.
        torch.autograd.set_multithreading_enabled(False)
        meta_env._is_meta_simulation = True
        try:
            yield RuntimeSession(scope, capabilities)
        finally:
            meta_env._is_meta_simulation = False
            meta_env._pp_context.clear()
            meta_env._pp_context.update(previous_context)
            meta_env._fsdp_state.clear()
            meta_env._fsdp_state.update(previous_fsdp_state)
            meta_env._comm_layer = previous_comm_layer
            meta_env._in_metadata_inference = previous_metadata_inference
            torch.autograd.set_multithreading_enabled(previous_multithreading)
