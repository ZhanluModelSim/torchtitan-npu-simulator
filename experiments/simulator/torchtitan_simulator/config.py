# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compose simulation settings around a native training configuration."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, replace
from importlib import import_module
from math import gcd
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from torchtitan_simulator.model_overrides import ModelOverrides
    from torchtitan_simulator.selective_ac import SelectiveACSaveOp


PRECISION_CHOICES = {
    "training_dtype": ("float32", "bfloat16"),
    "mixed_precision_param": ("float32", "bfloat16"),
    "mixed_precision_reduce": ("bfloat16", "float32"),
}
ACTIVATION_CHECKPOINT_MODES = ("none", "full", "selective")
TARGET_NPU_DEVICE_TYPES = ("non_a5", "a5")


class ConfigurationCheckError(ValueError):
    """A failed native check, optionally attributable to a single simulation field."""

    def __init__(self, check: str, detail: str, field_name: str | None = None):
        super().__init__(detail)
        self.check = check
        self.field_name = field_name


@dataclass(kw_only=True)
class SimulationConfig:
    config: str = "deepseek_v4_smoketest"
    world_size: int = 1
    logical_rank: int = 0
    pipeline_parallel_degree: int = 1
    seq_len: int = 128
    training_dtype: str | None = None
    mixed_precision_param: str | None = None
    mixed_precision_reduce: str | None = "bfloat16"
    optimizer_name: Literal["AdamW", "Muon"] | None = None
    muon_ns_steps: int | None = None
    num_mtp_modules: int = 0
    output_dir: str = "./simulator_output"
    output_formats: list[str] = field(default_factory=list)
    enable_fsdp_allgather_fp8: bool = False
    enable_ep_dispatch_fp8: bool = False
    target_npu_device_type: str = "a5"
    override_imports: list[str | tuple[str, dict[str, Any]]] | None = None
    data_parallel_replicate_degree: int = 1
    data_parallel_shard_degree: int = -1
    tensor_parallel_degree: int = 1
    context_parallel_degree: int = 1
    expert_parallel_degree: int = 1
    activation_checkpoint_mode: str = "none"
    selective_ac_save_ops: list[SelectiveACSaveOp] | None = None
    # Group IDs are in native FSDP registration or optimizer manifest order.
    stream_policy: dict[str, Any] | None = None
    # Explicit SAC placement: {"actions": [{"action":"offload","op":"aten.mm.default",
    # "layer":"layers.0","occurrences":[1,3]}, ...]}. Missing occurrences match all.
    activation_policy: dict[str, Any] | None = None
    memory_parameter_storage_dtype: str = ""
    memory_offload_ac_saved_tensors: bool = False
    memory_offload_optimizer_states: bool = False
    # Capture native FSDP2 CPUOffloadPolicy parameter streaming (sharded
    # parameters host-resident with H2D before all-gather, native prefetch
    # structure). Gradient D2H and optimizer-state capture semantics stay
    # unchanged. The static memory plan is not modified by this flag.
    memory_offload_params: bool = False
    # Fraction of FSDP groups that stream parameters/gradients under
    # CPUOffloadPolicy: "all" or a float in (0, 1]. Groups are ordered by
    # registration order, so a fraction selects whole groups.
    memory_offload_params_scope: str | float = "all"
    # Opt-in virtual BSA attention fusion for multi_head_moe capture. Default
    # off: the model runs the reference's own eager operators.
    enable_bsa_fusion: bool = False
    # Opt-in virtual fusion families for sys2mot capture (flash attention,
    # rms_norm / rotary_mul boundaries, CSA2, engram, mHC, MoE helpers).
    # Default off per the fusion switch policy; delivered tomls opt in.
    enable_sys2mot_fusion: bool = False
    enable_omni_fusion: bool = False
    omni_absorb_router_scores: bool = False
    omni_engram_residency: Literal["host", "npu"] | None = None
    enable_omni_engram_prefetch: bool = False
    # Opt-in fused retrieval/linear-scan boundaries for block_diffusion
    # capture. Default off: the model runs its own tiled eager operators.
    enable_block_diffusion_fusion: bool = False
    local_batch_size: int | None = None
    global_batch_size: int | None = None
    enable_quantized_training: bool = False
    quantization_recipe: Literal["all_mxfp8", "W4A8_MXFP", "W8A8_MXFP8"] = "all_mxfp8"
    model_overrides: ModelOverrides | None = None
    kimi_k31_short_sparse: bool = False
    muon_bucket_count: int | None = None

    def validate(self):
        if self.optimizer_name not in {None, "AdamW", "Muon"}:
            raise ValueError("optimizer_name must be AdamW or Muon")
        if self.muon_ns_steps is not None and (type(self.muon_ns_steps) is not int or self.muon_ns_steps < 1):
            raise ValueError("muon_ns_steps must be a positive integer")
        if self.muon_bucket_count is not None and (
            type(self.muon_bucket_count) is not int or self.muon_bucket_count < 1
        ):
            raise ValueError("muon_bucket_count must be a positive integer")
        # Muon option applicability is validated in _prepare_optimizer against
        # the final optimizer selection (optimizer_name or a native Muon recipe).
        if type(self.memory_offload_optimizer_states) is not bool:
            raise ValueError("memory_offload_optimizer_states must be boolean")
        if type(self.memory_offload_params) is not bool:
            raise ValueError("memory_offload_params must be boolean")
        if self.stream_policy is not None:
            from torchtitan_simulator.capture.stream_groups import validate_groups

            validate_groups(self.stream_policy)
            if self.memory_offload_params != bool(
                self.stream_policy["param"] or self.stream_policy["grad"]
            ) or self.memory_offload_optimizer_states != bool(self.stream_policy["optimizer"]):
                raise ValueError("Group choices disagree with offload flags")
            if self.memory_offload_params_scope != "all":
                raise ValueError("Explicit groups cannot be combined with fractional scope")
        scope = self.memory_offload_params_scope
        if scope == "all":
            pass
        elif isinstance(scope, (int, float)) and not isinstance(scope, bool) and 0 < float(scope) <= 1:
            self.memory_offload_params_scope = float(scope)
        else:
            raise ValueError("memory_offload_params_scope must be 'all' or a float in (0, 1]")
        if type(self.kimi_k31_short_sparse) is not bool:
            raise ValueError("kimi_k31_short_sparse must be boolean")
        if type(self.enable_bsa_fusion) is not bool:
            raise ValueError("enable_bsa_fusion must be boolean")
        if self.omni_engram_residency not in (None, "host", "npu"):
            raise ValueError("omni_engram_residency must be host or npu")
        if type(self.enable_omni_engram_prefetch) is not bool:
            raise ValueError("enable_omni_engram_prefetch must be boolean")
        if type(self.omni_absorb_router_scores) is not bool:
            raise ValueError("omni_absorb_router_scores must be boolean")
        if type(self.enable_omni_fusion) is not bool:
            raise ValueError("enable_omni_fusion must be boolean")
        if type(self.enable_sys2mot_fusion) is not bool:
            raise ValueError("enable_sys2mot_fusion must be boolean")
        if type(self.enable_block_diffusion_fusion) is not bool:
            raise ValueError("enable_block_diffusion_fusion must be boolean")
        preset, separator, precision = self.config.rpartition("_baseline_")
        if (
            separator
            and preset in {"deepseek_v4_flash", "deepseek_v4_pro", "deepseek_v4_pro_20t"}
            and precision in {"bf16", "mxfp8"}
        ):
            raise ValueError(
                f"Precision-specific simulator preset {self.config!r} was removed; use config={preset!r}. "
                "Control quantization explicitly with enable_quantized_training "
                "(CLI: --extension.quantization.enable-quantized-training); "
                "it is disabled by default."
            )
        for name, choices in PRECISION_CHOICES.items():
            value = getattr(self, name)
            if value is not None and value not in choices:
                raise ConfigurationCheckError("precision", f"{name} must be one of {sorted(choices)}", name)
        if self.model_overrides is not None:
            self.model_overrides.validate()
        if self.quantization_recipe not in {"all_mxfp8", "W4A8_MXFP", "W8A8_MXFP8"}:
            raise ValueError(
                "This simulator stage supports the native all_mxfp8, W4A8_MXFP and "
                "W8A8_MXFP8 quantization recipes (per-model recipe matrices gate availability)"
            )
        if self.activation_checkpoint_mode not in ACTIVATION_CHECKPOINT_MODES:
            raise ValueError("activation_checkpoint_mode must be none, full, or selective")
        if self.selective_ac_save_ops is not None:
            from torchtitan_simulator.selective_ac import _validate_selection

            if self.activation_checkpoint_mode != "selective":
                raise ValueError("selective_ac_save_ops requires selective activation checkpointing")
            _validate_selection(self.selective_ac_save_ops)
        if self.activation_policy is not None:
            from torchtitan_simulator.selective_offload import parse_activation_policy

            if self.activation_checkpoint_mode != "selective":
                raise ValueError("activation_policy requires selective activation checkpointing")
            if not self.memory_offload_ac_saved_tensors:
                raise ValueError("activation_policy requires memory_offload_ac_saved_tensors")
            parse_activation_policy(self.activation_policy)
            if self.activation_policy.get("profile") and (
                self.activation_policy.get("strict") or self.activation_policy["actions"]
            ):
                raise ValueError("Profiling uses an empty SAC rule list")
            if self.selective_ac_save_ops is not None:
                raise ValueError("Use either activation_policy or selective_ac_save_ops")
        for name in (
            "world_size",
            "logical_rank",
            "seq_len",
            "num_mtp_modules",
            "pipeline_parallel_degree",
            "data_parallel_replicate_degree",
            "data_parallel_shard_degree",
            "tensor_parallel_degree",
            "context_parallel_degree",
            "expert_parallel_degree",
        ):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if any(
            value is not None and (type(value) is not int or value < 1)
            for value in (self.local_batch_size, self.global_batch_size)
        ):
            raise ValueError("Explicit batch sizes must be positive integers")
        if self.memory_parameter_storage_dtype:
            from torchtitan_simulator.capture.tensor_utils import normalize_supported_dtype

            normalize_supported_dtype(self.memory_parameter_storage_dtype)
        if not 0 <= self.logical_rank < self.world_size:
            raise ValueError("logical_rank must be in [0, world_size)")
        if self.pipeline_parallel_degree != 1:
            raise ValueError("PP is deferred; pipeline_parallel_degree must be 1")
        if self.world_size < 1 or self.seq_len < 1 or self.num_mtp_modules < 0:
            raise ValueError("world_size/seq_len must be positive; num_mtp_modules must be nonnegative")
        if self.enable_ep_dispatch_fp8:
            raise ValueError("FP8 communication modeling is deferred for EP dispatch")
        if self.enable_fsdp_allgather_fp8 and not self.enable_quantized_training:
            raise ValueError("enable_fsdp_allgather_fp8 requires enable_quantized_training=True (FP8 training)")
        if self.target_npu_device_type not in TARGET_NPU_DEVICE_TYPES:
            raise ValueError("target_npu_device_type must be 'non_a5' or 'a5'")
        unknown = set(self.output_formats) - {"mem"}
        if unknown:
            raise ValueError(f"Unsupported output formats: {sorted(unknown)}")
        degrees = (
            self.data_parallel_replicate_degree,
            self.tensor_parallel_degree,
            self.context_parallel_degree,
            self.expert_parallel_degree,
        )
        if any(degree < 1 for degree in degrees):
            raise ValueError("Parallel degrees must be positive")
        fixed = self.data_parallel_replicate_degree * self.tensor_parallel_degree * self.context_parallel_degree
        shard = self.data_parallel_shard_degree
        if shard == -1:
            if self.world_size % fixed:
                raise ConfigurationCheckError(
                    "parallel_layout", "world_size must be divisible by DP replicate * TP * CP"
                )
            shard = self.world_size // fixed
        if shard < 1 or fixed * shard != self.world_size:
            raise ConfigurationCheckError("parallel_layout", "world_size must equal DP replicate * DP shard * TP * CP")
        if (shard * self.tensor_parallel_degree * self.context_parallel_degree) % self.expert_parallel_degree:
            raise ConfigurationCheckError("parallel_layout", "EP must divide DP shard * TP * CP")


@dataclass(frozen=True)
class TrainingBatch:
    local_batch_size: int
    global_batch_size: int
    data_parallel_replicate_degree: int
    data_parallel_shard_degree: int
    data_parallel_degree: int
    gradient_accumulation: int

    @classmethod
    def from_trainer(cls, trainer: Any, world_size: int) -> TrainingBatch:
        from torchtitan.distributed import ParallelDims

        # This resolves the native -1 shard sentinel without constructing a mesh.
        dims = ParallelDims.from_config(trainer.parallelism, world_size)
        degree = dims.dp_replicate * dims.dp_shard
        local = trainer.training.local_batch_size
        global_size = trainer.training.global_batch_size
        if type(local) is not int or local < 1 or type(global_size) is not int:
            raise ValueError("Native batch sizes must be integers and local_batch_size must be positive")
        minimum = local * degree
        if global_size < 0:
            global_size = minimum
        if global_size < 1 or global_size % minimum:
            raise ConfigurationCheckError(
                "batch_divisibility",
                f"global_batch_size={global_size} must be a positive multiple of local_batch_size={local} "
                f"* data_parallel_degree={degree} ({dims.dp_replicate} replicas * {dims.dp_shard} shards); "
                f"the batch per microstep is {minimum}",
            )
        return cls(local, global_size, dims.dp_replicate, dims.dp_shard, degree, global_size // minimum)


@dataclass
class PreparedConfig:
    simulation: SimulationConfig
    trainer: Any
    config_factory: str
    adaptations: list[str]
    batch: TrainingBatch

    @property
    def batch_configuration(self) -> dict[str, int]:
        return asdict(self.batch)


_COMMON_OVERRIDES = [
    "torchtitan_npu.override.common.rms_norm.asc",
    "torchtitan_npu.override.common.token_dispatcher.asc",
]

_DSV32_SPARSE_OVERRIDE = "torchtitan_npu.override.deepseek_v3_2.sparse_attn.asc"
_GLM52_SPARSE_OVERRIDE = "torchtitan_npu.override.glm5_2.sparse_attn.asc"
_DSA_SPARSE_OVERRIDES = {"deepseek_v3_2": _DSV32_SPARSE_OVERRIDE, "glm5_2": _GLM52_SPARSE_OVERRIDE}


_SYSTEM3_OVERRIDES = [
    # common.rms_norm.asc gates the simulator npu_rms_norm Meta bridge; the
    # recipe itself has no targets because system3 ships its own norm class.
    "torchtitan_npu.override.common.rms_norm.asc",
    "torchtitan_npu.override.system3.rms_norm.asc",
    "torchtitan_npu.override.common.token_dispatcher.asc",
    "torchtitan_npu.override.common.fusion_attention.asc",
]

_QWEN3_OVERRIDES = [
    "torchtitan_npu.override.common.rms_norm.asc",
    # Dense GQA attention on the real fused CANN kernel; the simulator bridges
    # its autograd on Meta (see compat/attention.py).
    "torchtitan_npu.override.common.varlen_attention.asc",
]
_QWEN3_CP_OVERRIDES = [
    "torchtitan_npu.override.common.rms_norm.asc",
    "torchtitan_npu.override.common.varlen_attention.asc_cp",
]

_DSV4_OVERRIDES = [
    *_COMMON_OVERRIDES,
    "torchtitan_npu.override.common.rope.asc_complex",
    "torchtitan_npu.override.deepseek_v4.lightning_indexer.asc",
    "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
    "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
]


def override_target(entry: Any) -> str:
    """Return the dotted override target string for a bare or parameterized import."""
    return entry[0] if isinstance(entry, tuple) else entry


def _dsv4_overrides(model: Any) -> list[str | tuple[str, dict[str, Any]]]:
    layers = [*getattr(model, "layers", ()), *(getattr(model, "mtp_layers", None) or ())]
    attention = layers[0].attention
    sparse_kwargs: dict[str, int] = {
        "num_heads": attention.n_heads,
        "head_dim": attention.head_dim,
    }
    indexer = next((layer.attention.indexer for layer in layers if layer.attention.indexer is not None), None)
    if indexer is not None:
        sparse_kwargs["index_num_heads"] = indexer.num_index_heads
        sparse_kwargs["index_head_dim"] = indexer.index_head_dim
    return [
        *_DSV4_OVERRIDES,
        ("torchtitan_npu.override.deepseek_v4.sparse_attn.asc", sparse_kwargs),
    ]


_QWEN3_5_OVERRIDES = [
    *_COMMON_OVERRIDES,
    "torchtitan_npu.override.qwen3_5.gated_delta.npu",
]
_QWEN3_5_CP_OVERRIDES = [
    *_COMMON_OVERRIDES,
    "torchtitan_npu.override.qwen3_5.varlen_attention.asc_cp",
    "torchtitan_npu.override.qwen3_5.gated_delta.context_parallel",
]

# BSA uses the fused interleave RoPE like the DSV4 families; the ASC MoE
# dispatcher entries reuse the shared common overrides. The BSA attention
# fusions are installed by runtime.configure_model, not through override.imports.
# multi_head_moe ships its own local RMSNorm class (reference fp32 math), so
# common.rms_norm.asc cannot reach it; the model-local override mirrors the
# system3 AscSystem3RMSNorm precedent and only gates the Meta bridge below.
_MULTI_HEAD_MOE_OVERRIDES = [
    *_COMMON_OVERRIDES,
    "torchtitan_npu.override.common.rope.asc_complex",
    "torchtitan_npu.override.multi_head_moe.rms_norm.asc",
]

# Match the production A5 text recipe (examples/deepseek_v4_1/*_a5.sh):
# fused RMSNorm, MoE token dispatcher, partial RoPE, SwiGLU-Group for routed
# and shared experts, mHC Sinkhorn + HcPost, and the fused SMLA +
# LightningIndexer/SLIKG teacher pair. The optimizer swap wrapper is
# trainer-level and stays out.
_DSV4_1_OVERRIDES = [
    *_COMMON_OVERRIDES,
    "torchtitan_npu.override.common.rope.asc_partial",
    "torchtitan_npu.override.common.swiglu_group.asc",
    "torchtitan_npu.override.common.swiglu_group.asc_shared_experts",
    "torchtitan_npu.override.deepseek_v4_1.mhc.asc_sinkhorn",
    "torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_post",
    "torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc",
]


def _dsv4_1_overrides(model: Any) -> list[str | tuple[str, dict[str, Any]]]:
    layers = getattr(model, "layers", ())
    attention = layers[0].attention
    sparse_kwargs: dict[str, int] = {
        "num_heads": attention.n_heads,
        "head_dim": attention.head_dim,
    }
    indexer = next((layer.attention.indexer for layer in layers if layer.attention.indexer is not None), None)
    if indexer is not None:
        sparse_kwargs["index_topk"] = indexer.index_topk
        sparse_kwargs["index_num_heads"] = indexer.num_index_heads
        sparse_kwargs["index_head_dim"] = indexer.index_head_dim
    return [
        *_DSV4_1_OVERRIDES,
        ("torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc", sparse_kwargs),
    ]


def _optimizer_selection(simulation: SimulationConfig, trainer: Any) -> str:
    optimizer = trainer.optimizer
    has_muon = any(group.optimizer_name == "DistMuon" for group in optimizer.param_groups)
    if simulation.optimizer_name == "AdamW" and has_muon:
        raise ValueError("Explicit AdamW requires a recipe with AdamW groups; the factory already materialized Muon")
    return simulation.optimizer_name or ("Muon" if has_muon else getattr(optimizer, "name", "AdamW"))


def _prepare_optimizer(simulation: SimulationConfig, trainer: Any, *, materialize: bool = True) -> None:
    """Materialize the model-owned Muon policy after geometry and overrides."""
    selected = _optimizer_selection(simulation, trainer)
    optimizer = trainer.optimizer
    if selected != "Muon":
        for option in ("muon_ns_steps", "muon_bucket_count"):
            if getattr(simulation, option) is not None:
                raise ValueError(f"{option} requires optimizer_name=Muon or a native Muon recipe")
        if materialize and simulation.optimizer_name is not None and hasattr(optimizer, "name"):
            optimizer.name = simulation.optimizer_name
        return
    if (
        trainer.model_spec.name
        not in {"deepseek_v4", "deepseek_v4_1", "kimi_k3", "qwen3_5", "multi_head_moe", "sys2mot", "system3"}
        or getattr(optimizer, "_muon_profile", None) is None
    ):
        raise ValueError(
            "Muon simulation requires a DeepSeek-V4, DeepSeek-V4.1 or Kimi-K3 recipe with a native Muon profile"
        )
    if simulation.tensor_parallel_degree != 1 or simulation.context_parallel_degree != 1:
        raise ValueError("Muon simulation currently requires TP=1 and CP=1")
    if simulation.enable_quantized_training:
        raise ValueError("Muon simulation with quantized training is not supported")
    if getattr(optimizer, "muon_enable_hsdp_replica_dedup", False):
        raise ValueError("Muon simulation does not yet support HSDP replica dedup")
    if any(
        override_target(entry).startswith("torchtitan_npu.override.common.optimizer.")
        for entry in trainer.override.imports
    ):
        raise ValueError("Muon simulation does not support native swap or virtual optimizer overrides")
    if not materialize:
        return
    optimizer.name = "Muon"
    if simulation.muon_ns_steps is not None:
        optimizer.muon_ns_steps = simulation.muon_ns_steps
    optimizer.materialize()


PRESET_FACTORIES = {
    "deepseek_v3_2_smoke": "torchtitan_npu.models.deepseek_v3_2.config_registry.deepseek_v3_2_smoke",
    "deepseek_v3_2_full": "torchtitan_npu.models.deepseek_v3_2.config_registry.deepseek_v3_2_671b",
    "block_diffusion_debugmodel": "torchtitan_npu.models.block_diffusion.config_registry.block_diffusion_debugmodel",
    "block_diffusion_hybrid_10t": "torchtitan_npu.models.block_diffusion.config_registry.block_diffusion_hybrid_10t",
    "block_diffusion_hybrid_10t_batched": (
        "torchtitan_npu.models.block_diffusion.config_registry.block_diffusion_hybrid_10t_batched"
    ),
    "motvla_tiny": "torchtitan_npu.models.motvla.training.motvla_tiny",
    "motvla_tiny_grouped": "torchtitan_npu.models.motvla.training.motvla_tiny_grouped",
    "motvla_student30b": "torchtitan_npu.models.motvla.training.motvla_student30b",
    "motvla_student300b": "torchtitan_npu.models.motvla.training.motvla_student300b",
    "motvla_student300b_grouped": "torchtitan_npu.models.motvla.training.motvla_student300b_grouped",
    "kimi_k3_smoketest": "torchtitan_npu.models.kimi_k3.config_registry.kimi_k3_debugmodel",
    "kimi_k3_full": "torchtitan_npu.models.kimi_k3.config_registry.kimi_k3_full",
    "kimi_k3_16layer_reduced": "torchtitan_npu.models.kimi_k3.config_registry.kimi_k3_16layer_reduced",
    "kimi_k3_1_smoketest": "torchtitan_npu.models.kimi_k3_1.config_registry.kimi_k3_1_debugmodel",
    "kimi_k3_1_full": "torchtitan_npu.models.kimi_k3_1.config_registry.kimi_k3_1_full",
    "kimi_k3_1_16layer_reduced": "torchtitan_npu.models.kimi_k3_1.config_registry.kimi_k3_1_16layer_reduced",
    "deepseek_v4_smoketest": "torchtitan_npu.models.deepseek_v4.config_registry.deepseek_v4_debugmodel",
    "deepseek_v4_flash": "torchtitan_npu.models.deepseek_v4.config_registry.deepseek_v4_flash",
    "deepseek_v4_pro": "torchtitan_npu.models.deepseek_v4.config_registry.deepseek_v4_pro",
    "deepseek_v4_pro_16layers_4experts": (
        "torchtitan_npu.models.deepseek_v4.config_registry.deepseek_v4_pro_16layers_4experts"
    ),
    "deepseek_v4_pro_20t": "torchtitan_simulator.presets.deepseek_v4_pro_20t",
    "qwen3_32b_smoketest": "torchtitan_npu.models.qwen3.config_registry.qwen3_32b_smoketest",
    "omni20t_tiny": "torchtitan_npu.models.omni100t.config_registry.omni20t_tiny",
    "omni100t_dsa_tiny": "torchtitan_npu.models.omni100t.config_registry.omni100t_dsa_tiny",
    "omni100t_dsa": "torchtitan_npu.models.omni100t.config_registry.omni100t_dsa",
    "omni100t_dsa_tiny_host": "torchtitan_simulator.presets.omni100t_dsa_tiny_host",
    "omni100t_dsa_host": "torchtitan_simulator.presets.omni100t_dsa_host",
    # ModelB is the accepted Omni host-table recipe. Keep the alias for
    # existing launch commands while maintaining one implementation.
    "modelb_omni100t_dsa": "torchtitan_simulator.presets.omni100t_dsa_host",
    "omni100t_v3_tiny": "torchtitan_npu.models.omni100t.config_registry.omni100t_v3_tiny",
    "qwen3_32b": "torchtitan_npu.models.qwen3.config_registry.qwen3_32b",
    "system3_debugmodel_text": "torchtitan_npu.models.system3.config_registry.system3_debugmodel_text",
    "system3_debugmodel_multimodal": "torchtitan_npu.models.system3.config_registry.system3_debugmodel_multimodal",
    "system3_full_text": "torchtitan_npu.models.system3.config_registry.system3_full_text",
    "system3_full_multimodal": "torchtitan_npu.models.system3.config_registry.system3_full_multimodal",
    "system3_preview40t_text": "torchtitan_npu.models.system3.config_registry.system3_preview40t_text",
    "system3_preview40t_multimodal": "torchtitan_npu.models.system3.config_registry.system3_preview40t_multimodal",
    "system3_preview40t_l20_multimodal": (
        "torchtitan_npu.models.system3.config_registry.system3_preview40t_l20_multimodal"
    ),
    "system3_unit_text": "torchtitan_npu.models.system3.config_registry.system3_unit_text",
    "etd100t_debugmodel": "torchtitan_npu.models.etd100t.config_registry.etd100t_debugmodel",
    "etd100t_full": "torchtitan_npu.models.etd100t.config_registry.etd100t_full",
    "qwen3_5_debugmodel": "torchtitan_simulator.presets.qwen3_5_debugmodel",
    "qwen3_5_debugmodel_moe": "torchtitan_simulator.presets.qwen3_5_debugmodel_moe",
    "qwen3_5_397b_full": "torchtitan_simulator.presets.qwen3_5_397b_full",
    "qwen3_5_397b_a17b": "torchtitan_simulator.presets.qwen3_5_397b_a17b",
    "deepseek_v4_1_debugmodel_text": "torchtitan_simulator.presets.deepseek_v4_1_debugmodel_text",
    "deepseek_v4_1_flash_text": "torchtitan_simulator.presets.deepseek_v4_1_flash_text",
    "multi_head_moe_debugmodel": "torchtitan_simulator.presets.multi_head_moe_debugmodel",
    "multi_head_moe_magi_extend_1t": "torchtitan_simulator.presets.multi_head_moe_magi_extend_1t",
    "multi_head_moe_magi_extend_1t_head_parallel": (
        "torchtitan_simulator.presets.multi_head_moe_magi_extend_1t_head_parallel"
    ),
    "multi_head_moe_debugmodel_head_parallel": "torchtitan_simulator.presets.multi_head_moe_debugmodel_head_parallel",
    "multi_head_moe_2p5t": "torchtitan_simulator.presets.multi_head_moe_2p5t",
    "multi_head_moe_2p5t_head_parallel": "torchtitan_simulator.presets.multi_head_moe_2p5t_head_parallel",
    "sys2mot_debugmodel_multimodal": "torchtitan_npu.models.sys2mot.config_registry.sys2mot_debugmodel_multimodal",
    "sys2mot_mid_multimodal": "torchtitan_npu.models.sys2mot.config_registry.sys2mot_mid_multimodal",
    "sys2mot_student30b_multimodal": "torchtitan_npu.models.sys2mot.config_registry.sys2mot_student30b_multimodal",
    "sys2mot_student300b_multimodal": "torchtitan_npu.models.sys2mot.config_registry.sys2mot_student300b_multimodal",
    "glm5_next_debugmodel_text": "torchtitan_simulator.presets.glm5_next_debugmodel_text",
    "glm5_next_debugmodel_multimodal": "torchtitan_simulator.presets.glm5_next_debugmodel_multimodal",
    "glm5_next_reduced_2l": "torchtitan_simulator.presets.glm5_next_reduced_2l",
    "glm5_next": "torchtitan_simulator.presets.glm5_next",
    "glm5_next_910b_test": "torchtitan_simulator.presets.glm5_next_910b_test",
    "glm5_2_smoke": "torchtitan_npu.models.glm5_2.config_registry.glm5_2_smoke",
    "glm5_2_full": "torchtitan_npu.models.glm5_2.config_registry.glm5_2_full",
}

# GLM-5.3-Flash is NoPE (no rope override) and its KDA/DSA mixers are custom
# modules outside the upstream override surface. The common RMSNorm
# replacement applies, the MoE rides the shared ``MoE`` wrapper so the ASC
# token dispatcher and the ``swiglu_group`` routed-expert/shared-expert
# swaps hit their ``*.moe.*`` FQNs.
_GLM5_NEXT_OVERRIDES = [
    *_COMMON_OVERRIDES,
    "torchtitan_npu.override.common.swiglu_group.asc",
    "torchtitan_npu.override.common.swiglu_group.asc_shared_experts",
]


def prepare_config(simulation: SimulationConfig) -> PreparedConfig:
    """Resolve a fresh native config before any model or parallel initialization."""
    simulation.validate()
    simulation = copy.deepcopy(simulation)
    target = PRESET_FACTORIES.get(simulation.config, simulation.config)
    if "." not in target:
        raise ValueError(f"Unknown simulator preset {simulation.config!r}; use a supported preset or module.factory")
    module_name, factory_name = target.rsplit(".", 1)
    factory = getattr(import_module(module_name), factory_name)
    trainer = factory(num_mtp_layers=simulation.num_mtp_modules)
    if simulation.omni_engram_residency or simulation.enable_omni_engram_prefetch:
        if trainer.model_spec.name != "omni100t" or trainer.model_spec.flavor not in {"dsa", "dsa_tiny"}:
            raise ValueError("Engram residency and prefetch require Omni100T DSA")
        if not trainer.model_spec.model.geometry.host_engram:
            if simulation.omni_engram_residency is None:
                raise ValueError("Choose host or npu residency to prefetch a sharded Engram table")
            from torchtitan_simulator.presets import _omni_host_trainer

            # Both placements need cyclic ownership and the same sparse optimizer.
            trainer = _omni_host_trainer(trainer)
    if simulation.model_overrides is not None:
        from torchtitan_simulator.model_overrides import apply_model_overrides

        if target not in PRESET_FACTORIES.values():
            raise ValueError(
                "Flat model_overrides require a supported simulator preset; custom factories own their config trees"
            )
        apply_model_overrides(trainer, simulation.model_overrides, num_mtp_modules=simulation.num_mtp_modules)
    for source, target_name in (
        ("training_dtype", "dtype"),
        ("mixed_precision_param", "mixed_precision_param"),
        ("mixed_precision_reduce", "mixed_precision_reduce"),
    ):
        value = getattr(simulation, source)
        if value is not None:
            setattr(trainer.training, target_name, value)
    model = trainer.model_spec.model
    if simulation.kimi_k31_short_sparse and trainer.model_spec.name != "kimi_k3_1":
        raise ValueError("kimi_k31_short_sparse is specific to Kimi K3.1")
    if trainer.model_spec.name == "kimi_k3_1" and simulation.enable_quantized_training:
        raise ValueError("Kimi K3.1 capture currently supports unquantized training only")
    if trainer.model_spec.name not in {
        "deepseek_v3_2",
        "deepseek_v4",
        "deepseek_v4_1",
        "kimi_k3",
        "kimi_k3_1",
        "qwen3",
        "qwen3_5",
        "multi_head_moe",
        "system3",
        "block_diffusion",
        "sys2mot",
        "glm5_next",
        "glm5_2",
        "omni100t",
        "motvla",
        "etd100t",
    }:
        raise ValueError(
            "Supported model families are deepseek_v3_2, deepseek_v4, deepseek_v4_1, kimi_k3, "
            "kimi_k3_1, qwen3, qwen3_5, multi_head_moe, block_diffusion, system3, sys2mot, "
            "glm5_next, glm5_2, omni100t, motvla and etd100t"
        )
    if trainer.model_spec.name == "block_diffusion" and simulation.enable_quantized_training:
        raise ValueError("Block Diffusion capture currently supports unquantized training only")
    if (
        trainer.model_spec.name in {"omni100t", "etd100t"}
        and simulation.enable_quantized_training
        and simulation.quantization_recipe != "all_mxfp8"
    ):
        raise ValueError("Omni/ETD A8 quantized training supports only the all_mxfp8 recipe")
    adaptations = []
    if trainer.model_spec.name == "glm5_2":
        adaptations.append("GLM-5.2 training assumes one DeepSeek-V3.2-style indexer auxiliary loss per full layer")
        adaptations.append("GLM-5.2 projects indexer weights in FP32 and casts them to the native indexer input dtype")
        if simulation.num_mtp_modules:
            adaptations.append("GLM-5.2 MTP uses one independent full indexer and standard shifted-label cross entropy")
    if trainer.model_spec.name in {"deepseek_v3_2", "glm5_2"} and simulation.tensor_parallel_degree > 1:
        adaptations.append(
            "Native TP indexer KL receives the local teacher heads and softmax statistics. "
            "Numerical equivalence to global-head KL is unverified."
        )
    if simulation.model_overrides is not None:
        adaptations.append("typed geometry overrides rebuilt the complete native model configuration tree")
    if trainer.compile.enable:
        adaptations.append("compile disabled for dispatch capture")
    trainer.compile.enable = False
    if not hasattr(trainer.training, "disable_cuda_graphs"):
        raise RuntimeError("Training configuration has no explicit CUDA graph control; capability review required")
    trainer.training.disable_cuda_graphs = True
    if simulation.memory_offload_params and not hasattr(trainer.training, "enable_cpu_offload"):
        raise RuntimeError("Training configuration has no cpu_offload field; capability review required")
    trainer.training.enable_cpu_offload = simulation.memory_offload_params
    if simulation.memory_offload_params:
        adaptations.append(
            "native FSDP2 CPUOffloadPolicy parameter streaming captured on Meta; "
            "gradient D2H and optimizer-state capture semantics stay unchanged"
        )
    trainer.training.seq_len = simulation.seq_len
    if simulation.local_batch_size is not None:
        trainer.training.local_batch_size = simulation.local_batch_size
    if simulation.global_batch_size is not None:
        trainer.training.global_batch_size = simulation.global_batch_size
    trainer.parallelism.pipeline_parallel_degree = 1
    for name in (
        "data_parallel_replicate_degree",
        "data_parallel_shard_degree",
        "tensor_parallel_degree",
        "context_parallel_degree",
        "expert_parallel_degree",
    ):
        setattr(trainer.parallelism, name, getattr(simulation, name))
    if trainer.model_spec.name in _DSA_SPARSE_OVERRIDES:
        cp = simulation.context_parallel_degree
        if cp > 1:
            trainer.parallelism.context_parallel_load_balancer = None
            adaptations.append(
                "TND sparse CP uses contiguous queries, full latent KV and index-key all-gathers, "
                "and document-local end-aligned KV prefixes. Fused device kernel execution is assumed."
            )
        if simulation.config in PRESET_FACTORIES and simulation.seq_len % cp == 0:
            from torchtitan.components.loss import ChunkedLossWrapper

            loss = trainer.loss
            if isinstance(loss, ChunkedLossWrapper.Config):
                local_seq_len = simulation.seq_len // cp
                chunks = gcd(loss.num_chunks, local_seq_len)
                if chunks != loss.num_chunks:
                    sequence = "CP-local sequence length" if cp > 1 else "sequence length"
                    adaptations.append(
                        f"Native chunked loss uses {chunks} chunks instead of the preset default {loss.num_chunks} "
                        f"for {sequence} {local_seq_len}."
                    )
                    trainer.loss = replace(loss, num_chunks=chunks)
    if trainer.model_spec.name == "qwen3_5" and simulation.context_parallel_degree > 1:
        # The production CP recipe uses the varlen consumer for both hybrid
        # branches. Keep the existing reduced geometry and text parallelizer.
        from torchtitan_npu.models.qwen3_5 import model_registry

        trainer.model_spec = replace(
            trainer.model_spec,
            model=model_registry(trainer.model_spec.flavor, attn_backend="varlen").model,
        )
        model = trainer.model_spec.model
        trainer.parallelism.context_parallel_load_balancer = None
        adaptations.append("Qwen3.5 native varlen CP attention and GDN head exchanges")
        adaptations.append(
            "Qwen3.5 CP preserves the native reset AG; host-derived indices and "
            "document offsets replace only Meta-unreadable data reads"
        )
    if trainer.model_spec.name == "qwen3" and simulation.context_parallel_degree > 1:
        adaptations.append("Qwen3 dense CP uses native K/V gathering and Q/output head exchanges")
    from torchtitan.distributed.activation_checkpoint import FullAC

    from torchtitan_simulator.selective_ac import SimulatorSelectiveAC

    policies = {"none": None, "full": FullAC.Config, "selective": SimulatorSelectiveAC.Config}
    policy = policies[simulation.activation_checkpoint_mode]
    trainer.activation_checkpoint = policy() if policy is not None else None
    if simulation.activation_checkpoint_mode == "selective":
        trainer.activation_checkpoint = SimulatorSelectiveAC.Config(
            save_ops=simulation.selective_ac_save_ops,
            activation_policy=simulation.activation_policy,
        )
    adaptations.append(f"native activation checkpoint policy: {simulation.activation_checkpoint_mode}")
    if simulation.omni_absorb_router_scores:
        if (
            trainer.model_spec.name != "omni100t"
            or trainer.model_spec.flavor not in {"dsa", "dsa_tiny"}
            or simulation.expert_parallel_degree <= 1
            or simulation.world_size <= 1
        ):
            raise ValueError("omni_absorb_router_scores requires Omni100T DSA with EP > 1")
        model.geometry = replace(model.geometry, absorb_router_scores=True)
        adaptations.append("Omni EP: dispatch FP32 router scores and weight masked activations before down projection")
    if simulation.enable_omni_fusion:
        if trainer.model_spec.name != "omni100t" or trainer.model_spec.flavor not in {"dsa", "dsa_tiny"}:
            raise ValueError("enable_omni_fusion requires Omni100T DSA")
        adaptations.append(
            "Omni100T Meta: fused RMSNorm, rotary and causal attention; masked paths use SDPA."
            " Virtual unclamped SwiGLU, Sinkhorn, stream mixing and complete fast-weight chunks."
        )
    trainer.debug.moe_force_load_balance = trainer.model_spec.name != "omni100t"
    if trainer.debug.moe_force_load_balance:
        adaptations.append("balanced round-robin routing; actual data-dependent expert imbalance is not simulated")
    else:
        dsa = trainer.model_spec.flavor in {"dsa", "dsa_tiny"}
        if dsa and trainer.training.mixed_precision_param == "bfloat16":
            adaptations.append("Omni BF16 matrix products including output loss and gradients, FP32 master weights")
        if not dsa and simulation.activation_checkpoint_mode != "none":
            raise ValueError("Omni Tiny does not support activation checkpointing")
        if simulation.world_size != 1:
            cp = simulation.context_parallel_degree
            if simulation.tensor_parallel_degree != 1:
                raise ValueError("Omni distributed capture requires TP=1")
            if cp > 1:
                if not dsa or cp != 2 or simulation.seq_len % cp:
                    raise ValueError("Omni CP requires DSA, CP=2 and an even sequence length")
                adaptations.append(
                    "Omni CP: contiguous shards, full K/V and index keys, full-sequence fast weights on each "
                    "rank, document-level n-gram history and padded MTP targets"
                )
            if simulation.data_parallel_replicate_degree > 1:
                if not dsa:
                    raise ValueError("Omni DP replication requires DSA")
                adaptations.append("Omni HSDP: replica gradient sums for dense, expert and vocabulary shards")
            ep = simulation.expert_parallel_degree
            if trainer.model_spec.flavor in {"dsa", "dsa_tiny"}:
                model.fsdp_capture_layout = True
                adaptations.append(
                    "Omni FSDP: balanced request routing to nonempty vocabulary shards, streamed full-vocabulary "
                    "loss shared with MTP, and flat shards for uneven linear weights"
                )
                if ep <= 1 or trainer.model_spec.model.geometry.n_experts % ep:
                    raise ValueError("Omni100T DSA requires EP > 1 dividing the expert count")
                if simulation.enable_omni_fusion:
                    slots = trainer.training.local_batch_size * (simulation.seq_len // cp) * round(model.geometry.k_avg)
                    if slots >= 16_777_215:
                        raise ValueError(
                            "Omni100T fused token permute requires fewer than 16777215 local route indices"
                        )
                adaptations.append(
                    "Omni100T Meta: round-robin mean fanout, mean-width BF16 grouped MM, full parameter storage"
                )
            elif trainer.model_spec.flavor != "20t_tiny" or ep != 1:
                raise ValueError("Omni Tiny multi-rank supports only Omni20T with pure FSDP or DSA with EP")
        if simulation.enable_quantized_training and trainer.model_spec.flavor not in {"dsa", "dsa_tiny"}:
            raise ValueError("Omni Tiny supports unquantized training only")
        if trainer.model_spec.flavor == "20t_tiny":
            adaptations.append("Omni20T Meta uses two passes with balanced expert and channel-group assignments")
        elif trainer.model_spec.flavor in {"dsa", "dsa_tiny"}:
            adaptations.append("Omni100T DSA uses static depth with balanced Meta expert rows and channel widths")
            if model.geometry.host_engram:
                adaptations.append(
                    f"Omni Engram: {simulation.omni_engram_residency or 'host'} SparseAdam, "
                    "unique row ownership across EP, expert FSDP and DP replicas, "
                    "balanced pre-deduplication requests on each routing axis"
                )
        else:
            adaptations.append(
                "Omni100T Meta uses a two-pass loop budget and balanced expert rows with configured mean channel width"
            )
    if trainer.debug.seed is None:
        trainer.debug.seed = 42
    trainer.override.imports = list(
        (
            _dsv4_overrides(model)
            if trainer.model_spec.name == "deepseek_v4"
            else _dsv4_1_overrides(model)
            if trainer.model_spec.name == "deepseek_v4_1"
            else {
                "deepseek_v3_2": [*_COMMON_OVERRIDES, _DSV32_SPARSE_OVERRIDE],
                "kimi_k3": _COMMON_OVERRIDES,
                "kimi_k3_1": _COMMON_OVERRIDES,
                "multi_head_moe": _MULTI_HEAD_MOE_OVERRIDES,
                "qwen3": _QWEN3_CP_OVERRIDES if simulation.context_parallel_degree > 1 else _QWEN3_OVERRIDES,
                "qwen3_5": (_QWEN3_5_CP_OVERRIDES if simulation.context_parallel_degree > 1 else _QWEN3_5_OVERRIDES),
                "system3": _SYSTEM3_OVERRIDES,
                # sys2mot reproduces the reference's own RMSNorm math (the
                # compat module bridges its own classes), so the shared
                # RMSNorm/rotary config overrides find no target in its tree;
                # its dispatcher config is the shared AllToAll one, so the
                # fused npu_moe_token_permute/unpermute boundary applies.
                "sys2mot": ["torchtitan_npu.override.common.token_dispatcher.asc"],
                "glm5_next": _GLM5_NEXT_OVERRIDES,
                "block_diffusion": [],
                "glm5_2": [*_COMMON_OVERRIDES, _GLM52_SPARSE_OVERRIDE],
                "omni100t": [],
                "motvla": [],
                "etd100t": [],
            }[trainer.model_spec.name]
        )
        if simulation.override_imports is None
        else simulation.override_imports
    )
    if trainer.model_spec.name == "motvla" and (simulation.enable_quantized_training or trainer.override.imports):
        raise ValueError("MotVLA capture does not support quantization or operator overrides")
    if trainer.model_spec.name == "deepseek_v4_1" and target in PRESET_FACTORIES.values():
        ep = simulation.expert_parallel_degree
        num_experts = model.layers[0].moe.num_experts
        if num_experts % ep:
            raise ValueError(f"expert_parallel_degree ({ep}) must divide num_experts ({num_experts}).")
    model.update_from_config(config=trainer)
    _prepare_optimizer(simulation, trainer, materialize=False)
    quantization = None
    if hasattr(trainer, "extension"):
        quantization = trainer.extension.quantization
    elif simulation.enable_quantized_training:
        from torchtitan_npu.config.configs import QuantizationExtensionConfig

        quantization = QuantizationExtensionConfig()
    if quantization is not None:
        quantization.enable_quantized_training = simulation.enable_quantized_training
        quantization.recipe = simulation.quantization_recipe
    if simulation.enable_quantized_training:
        from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter

        assert quantization is not None
        if trainer.model_spec.name in {"omni100t", "etd100t"}:
            # These A8 models use hand-built module trees rather than
            # TorchTitan Config nodes.  Their production MXFP8 path is applied
            # directly to the built Meta model in runner._simulate, where the
            # Omni/ETD projection names and grouped expert tensors are visible.
            # Calling the generic TorchAO config-tree converter here would
            # either reject Omni's model name or report no matching nodes.
            adaptations.append("simulator-native A8 MXFP8 parameter selection")
        elif trainer.model_spec.name == "kimi_k3":
            from torchtitan_simulator.compat.kimi_quantization import apply_kimi_mxfp8

            trainer.model_spec = apply_kimi_mxfp8(trainer.model_spec)
            adaptations.append("Kimi K3 expert MXFP8 using TorchAO-NPU")
        else:
            trainer.model_spec = apply_quantization_converter(
                trainer.model_spec,
                quantization,
                model_compile_enabled=False,
                override_config=trainer.override if trainer.model_spec.name in {"deepseek_v3_2", "glm5_2"} else None,
            )
            adaptations.append("native TorchAO-NPU all_mxfp8 recipe; native FQN selection without simulator overrides")
    from torchtitan.config.override import apply_overrides

    adaptations.extend(apply_overrides(trainer.override, trainer))
    _prepare_optimizer(simulation, trainer)
    for source, choices in PRECISION_CHOICES.items():
        name = "dtype" if source == "training_dtype" else source
        if getattr(trainer.training, name) not in choices:
            raise ValueError(f"Native training.{name} must be one of {sorted(choices)}")
    batch = TrainingBatch.from_trainer(trainer, simulation.world_size)
    if trainer.model_spec.name == "omni100t" and batch.gradient_accumulation != 1:
        raise ValueError("Omni Tiny currently supports one microbatch per step")
    return PreparedConfig(simulation, trainer, target, adaptations, batch)


def prepare_capture_config(simulation: SimulationConfig) -> PreparedConfig:
    """Prepare the configuration and reject known capture-only restrictions before model construction."""
    from torchtitan_simulator.compat.target import validate_target_selection

    try:
        validate_target_selection(simulation.target_npu_device_type, config_name=simulation.config)
    except ValueError as exc:
        raise ConfigurationCheckError("capture_target", str(exc), "target_npu_device_type") from exc
    prepared = prepare_config(simulation)
    sparse_override = _DSA_SPARSE_OVERRIDES.get(prepared.trainer.model_spec.name)
    if sparse_override is not None and not any(
        override_target(entry) == sparse_override for entry in prepared.trainer.override.imports
    ):
        raise ConfigurationCheckError(
            "capture_backend",
            f"Capture requires the native AscendC sparse-attention override {sparse_override!r}",
            "override_imports",
        )
    if sparse_override is not None:
        from torchtitan.components.loss import ChunkedLossWrapper

        trainer = prepared.trainer
        tp = simulation.tensor_parallel_degree
        cp = simulation.context_parallel_degree
        vocab_size = trainer.model_spec.model.vocab_size
        if vocab_size % tp:
            raise ConfigurationCheckError(
                "capture_vocab_partition",
                f"DSA Meta capture requires vocab_size ({vocab_size}) divisible by tensor_parallel_degree ({tp}) "
                "for equal vocabulary shards in loss.",
                "model_overrides.vocab_size"
                if simulation.model_overrides is not None and simulation.model_overrides.vocab_size is not None
                else "tensor_parallel_degree",
            )
        local_seq_len = simulation.seq_len // cp
        sequence = "CP-local sequence length" if cp > 1 else "sequence length"
        if trainer.parallelism.enable_sequence_parallel and local_seq_len % tp:
            raise ConfigurationCheckError(
                "capture_context_sequence",
                f"The {sequence} {local_seq_len} must be divisible by tensor_parallel_degree ({tp}) "
                "when sequence parallelism is enabled.",
                "seq_len",
            )
        loss = trainer.loss
        if isinstance(loss, ChunkedLossWrapper.Config) and local_seq_len % loss.num_chunks:
            raise ConfigurationCheckError(
                "capture_context_sequence",
                f"The {sequence} {local_seq_len} must be divisible by the native loss chunk count ({loss.num_chunks}).",
                "seq_len",
            )
    try:
        validate_target_selection(
            simulation.target_npu_device_type,
            model_name=prepared.trainer.model_spec.name,
        )
    except ValueError as exc:
        raise ConfigurationCheckError("capture_target", str(exc), "target_npu_device_type") from exc
    if prepared.trainer.model_spec.name == "deepseek_v4" and prepared.trainer.training.dtype != "float32":
        raise ConfigurationCheckError(
            "capture_dtype",
            "DeepSeek V4 capture requires training.dtype=float32: native FSDP expects uniform original "
            "parameter dtype, but base bfloat16 mixes with explicit float32 attn_sink/ape parameters. "
            "Use mixed_precision_param=bfloat16 for native BF16 compute, or memory_parameter_storage_dtype "
            "for a storage-only estimate. Build-only can still inspect the native bfloat16 model.",
            "training_dtype",
        )
    if prepared.trainer.model_spec.name == "deepseek_v4_1" and prepared.trainer.training.dtype != "float32":
        raise ConfigurationCheckError(
            "capture_dtype",
            "DeepSeek V4.1 capture requires training.dtype=float32: native FSDP expects uniform original "
            "parameter dtype, but base bfloat16 mixes with explicit float32 attn_sink/mHC parameters. "
            "Use mixed_precision_param=bfloat16 for native BF16 compute, or memory_parameter_storage_dtype "
            "for a storage-only estimate. Build-only can still inspect the native bfloat16 model.",
            "training_dtype",
        )
    if prepared.trainer.model_spec.name in {"kimi_k3", "kimi_k3_1"} and prepared.trainer.training.dtype != "float32":
        raise ConfigurationCheckError(
            "capture_dtype",
            "Kimi K3/K3.1 capture requires training.dtype=float32: native FSDP expects uniform original "
            "parameter dtype, "
            "but the model defines A_log/dt_bias in float32. Use mixed_precision_param=bfloat16 for BF16 compute, "
            "or memory_parameter_storage_dtype for a storage-only estimate. Build-only can inspect bfloat16.",
            "training_dtype",
        )
    if prepared.trainer.model_spec.name in {"qwen3", "qwen3_5"} and prepared.trainer.training.dtype != "float32":
        raise ConfigurationCheckError(
            "capture_dtype",
            "Qwen3/Qwen3.5 capture requires training.dtype=float32: the fused AdamW gradient manifest and the "
            "static memory accounting are validated for FP32 original parameters only (capability matrix). "
            "Use mixed_precision_param=bfloat16 for BF16 compute, or memory_parameter_storage_dtype "
            "for a storage-only estimate.",
            "training_dtype",
        )
    return prepared


def build_meta_model(prepared: PreparedConfig):
    import torch
    from torchtitan.config import TORCH_DTYPE_MAP
    from torchtitan.tools import utils

    with utils.set_default_dtype(TORCH_DTYPE_MAP[prepared.trainer.training.dtype]), torch.device("meta"):
        model = prepared.trainer.model_spec.model.build()
        model.init_states(buffer_device=torch.device("meta"))
        sim = prepared.simulation
        if sim.omni_engram_residency == "npu" or sim.enable_omni_engram_prefetch:
            from torchtitan_npu.models.omni100t.host_engram import OmniHostTable
            from torchtitan_npu.models.omni100t.layers import MemoryLayer
            from torchtitan_simulator.compat.device import MetaDeviceModule

            # Build-only callers have no active logical world or registered Meta device.
            stream = MetaDeviceModule.Stream() if sim.enable_omni_engram_prefetch else None
            for module in model.modules():
                if isinstance(module, MemoryLayer):
                    module.lookup_stream = stream
                    if sim.omni_engram_residency == "npu":
                        if not isinstance(module.table, OmniHostTable):
                            raise ValueError("Device-resident Omni Engram requires a sharded table")
                        module.table.use_device_rows()
    return model
