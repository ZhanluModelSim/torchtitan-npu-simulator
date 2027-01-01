# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Typed NPU extensions to TorchTitan's training configuration."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import tyro
from torchtitan.components.optim import Optim, OptimizersContainer
from torchtitan.config import TrainingConfig as _BaseTrainingConfig
from torchtitan.config.parallelism import ParallelismConfig as _BaseParallelismConfig
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout
from torchtitan.observability.profiler import Profiler as _BaseProfiler

QuantizationRecipe = Literal["all_mxfp8", "all_hif8", "mix", "all_block_fp8", "W8A8_INT"]
LIQuantization = Literal["mxfp4", "mxfp8", "fp8", "hif8"]
KVNormQuantization = Literal["mxfp8"]
AllToAllQuantFormat = Literal["mxfp8"]


@dataclass(kw_only=True, slots=True)
class ModelCompileConfig:
    """NPU block compilation, applied by the model before FSDP wrapping."""

    backend: str = "inductor"
    fullgraph: bool = True


@dataclass(kw_only=True, slots=True)
class CompileConfig:
    """Upstream non-model compilation plus an explicit NPU model policy."""

    components: list[str] = field(default_factory=list)
    model: Annotated[ModelCompileConfig | None, tyro.conf.AvoidSubcommands] = None


@dataclass(frozen=True, slots=True)
class MuonOptimizerProfile:
    """Model-owned metadata required to construct DistMuon.

    Scalar hyperparameters belong to the recipe's typed optimizer configs.
    """

    muon_pattern: str
    compute_sharding_by_fqn: Mapping[str, ComputeLayout]
    bucket_configs: tuple[BucketConfig, ...]


@dataclass(kw_only=True, slots=True)
class OptimizerConfig(OptimizersContainer.Config):
    """Final typed optimizer groups, with the NPU CPU-offload carrier."""

    _cpu_offload: Annotated[bool, tyro.conf.Suppress] = False


@dataclass(kw_only=True, slots=True)
class OptimConfig(Optim.Config):
    """Optimization policy with the NPU optimizer container config."""

    optimizer: OptimizersContainer.Config = field(default_factory=OptimizerConfig)


@dataclass(kw_only=True, slots=True)
class KVNormQuantizationConfig:
    """KV norm fake quantization: the format and the norm sites to wrap.

    Always present on the quantization config (so the CLI stays
    ``--extension.quantization.kv-norm-quantization.<field>``); ``format=None``
    disables the transform.
    """

    format: KVNormQuantization | None = None
    """``mxfp8`` fake-quantizes the nope prefix (the channels RoPE leaves untouched)
    with MX block scales. ``None`` disables it.
    """
    fqns: list[str] = field(default_factory=list)
    """Config-tree FQN suffixes of the norm nodes to fake-quantize.

    A node is selected when its FQN is one of the suffixes or ends with
    ``"." + suffix``. Empty by default (nothing is selected): the
    launch scripts state the sites explicitly.
    """
    block_size: int = 32
    """MX block size of the fake quantization.
    """

    def __post_init__(self) -> None:
        if self.format not in (None, "mxfp8"):
            raise ValueError("format must be None or one of: mxfp8")


@dataclass(kw_only=True, slots=True)
class QuantizationExtensionConfig:
    """TorchAO-NPU quantized-training options set by Python recipes."""

    enable_quantized_training: bool = False
    enable_sparse_attention_quantization: bool = False
    recipe: QuantizationRecipe = "all_block_fp8"
    enable_mxfp4_qat: bool = False
    li_quantization: LIQuantization | None = None
    """LI Q/K format.

    MXFP4/MXFP8 use MX block scales, FP8 uses per-token-head scales, and HiF8
    uses per-tensor scales.
    """
    dst_type_max: float = 0.0
    enable_fsdp_prequantize: bool = False
    fsdp_prequantize_dtype: Literal["fp8", "mxfp4"] = "fp8"
    """Routed-expert communication format when FSDP prequantization is enabled.

    MXFP4 requires MXFP4 QAT. Selected dense weights retain FP8 communication
    under the ``all_block_fp8`` recipe.
    """
    fsdp_prequantize_fqns: list[str] | None = None
    """FQN suffix patterns that ENABLE FSDP pre-quantize, only meaningful with
    ``enable_fsdp_prequantize=True``. Unset or empty selects recipe defaults.
    A nonempty request selects only matching, supported quantized projections.
    Unmatched patterns are logged and skipped, never replaced by defaults.
    """
    kv_norm_quantization: KVNormQuantizationConfig = field(default_factory=KVNormQuantizationConfig)
    enable_hif8_save_quant_codes: bool = False
    """Keep HiF8's quantized operands and result across the
    selective-AC boundary instead of re-deriving them in the backward. Off
    by default (bit-identical to not patching the save list at all)."""
    save_block_ops_level: int = 0
    """Add attention/mHC/MoE-routing NPU ops to the selective-AC MUST_SAVE
    list (1-3, cumulative; recipe-independent). Off (0) by default."""
    skip_w2_gemm_replay: bool = False
    """Skip eligible V4.1 Block FP8 W2 projections during DeepEP checkpoint replay.
    Backward still rebuilds the operands needed for input and weight gradients."""
    all_to_all_quant_format: AllToAllQuantFormat | None = None
    """Optional EP activation wire format; ``None`` preserves BF16 communication."""

    def validate(self) -> None:
        if self.fsdp_prequantize_dtype not in ("fp8", "mxfp4"):
            raise ValueError("fsdp_prequantize_dtype must be fp8 or mxfp4")
        if self.li_quantization not in (None, "mxfp4", "mxfp8", "fp8", "hif8"):
            raise ValueError("li_quantization must be None or one of: mxfp4, mxfp8, fp8, hif8")
        if self.all_to_all_quant_format not in (None, "mxfp8"):
            raise ValueError("all_to_all_quant_format must be None or 'mxfp8'")
        fqns = self.fsdp_prequantize_fqns
        if self.enable_fsdp_prequantize and fqns is not None:
            if not isinstance(fqns, list) or not all(isinstance(pattern, str) for pattern in fqns):
                raise ValueError("fsdp_prequantize_fqns must be a list of strings or None")
            # Normalize the request, not its matches: an all-miss list must not restore defaults.
            patterns = (pattern.strip() for pattern in fqns)
            self.fsdp_prequantize_fqns = list(dict.fromkeys(pattern for pattern in patterns if pattern)) or None


@dataclass(kw_only=True, slots=True)
class ExtensionConfig:
    """Global NPU extensions without an upstream component owner.

    Add a semantic group as a nested dataclass, then expose it with
    ``field(default_factory=...)``. For example::

        @dataclass(kw_only=True, slots=True)
        class RuntimeExtensionConfig:
            enable_feature: bool = False

        @dataclass(kw_only=True, slots=True)
        class ExtensionConfig:
            runtime: RuntimeExtensionConfig = field(
                default_factory=RuntimeExtensionConfig,
            )

    This produces the CLI option ``--extension.runtime.enable-feature``.
    """

    quantization: QuantizationExtensionConfig = field(
        default_factory=QuantizationExtensionConfig,
    )


@dataclass(kw_only=True, slots=True)
class TrainingExtensionConfig:
    """NPU extensions owned by the training configuration."""

    allow_hf32: bool = True
    """Enable HF32 for the NPU matmul, convolution, and ACLNN backends."""


@dataclass(kw_only=True, slots=True)
class TrainingConfig(_BaseTrainingConfig):
    """Training options that are specific to NPU execution."""

    replica_placement_digest: str = field(default="", init=False, repr=False)
    enable_activation_offload: bool = False
    """Offload retained remat activations to host memory with backward prefetch."""

    activation_offload_min_bytes: int = 1 << 20
    """Minimum activation storage size in bytes to offload."""

    activation_offload_block_input: bool = True
    """Offload checkpointed block inputs (CHECKPOINT_INPUT requiring grad)."""

    activation_offload_regions: list[str] = field(default_factory=list)
    """Retained remat regions to offload: [] or ['*'] (globs need torch_remat SavedTensorInfo.region)."""

    activation_offload_keep_last_n_blocks: int = 1
    """Number of trailing blocks kept resident on NPU (0 offloads all blocks including the last)."""

    activation_offload_block_overrides: Annotated[list[Any], tyro.conf.Suppress] = field(default_factory=list)
    """Optional recipe-level per-block BlockRematOverride policies."""

    extension: TrainingExtensionConfig = field(
        default_factory=TrainingExtensionConfig,
    )


@dataclass(kw_only=True, slots=True)
class ProfilerExtensionConfig:
    """NPU-specific options for the profiler component."""

    profiler_start: int | None = None
    """Absolute first training step to profile, inclusive."""

    profiler_end: int | None = None
    """Absolute training step at which profiling stops, exclusive."""

    profile_ranks: list[int] = field(default_factory=lambda: [-1])
    """Ranks to profile. ``[-1]`` profiles every rank."""

    profile_with_memory: bool = False
    """Whether to record memory events in the profiler trace."""

    profile_with_stack: bool = False
    """Whether to record Python/C++ stack information in the trace."""

    enable_online_parse: bool = True
    """Whether CANN should parse traces online via its trace handler."""


@dataclass(kw_only=True, slots=True)
class ProfilerConfig(_BaseProfiler.Config):
    """TorchTitan profiler configuration with NPU-specific extensions."""

    extension: ProfilerExtensionConfig = field(
        default_factory=ProfilerExtensionConfig,
    )


@dataclass(kw_only=True, slots=True)
class ParallelismConfig(_BaseParallelismConfig):
    """TorchTitan parallelism configuration with NPU-specific extensions."""

    disable_expert_replication: bool = False
    """Shard routed experts across dense HSDP replicas so experts keep replica degree 1."""

    def __post_init__(self) -> None:
        base_post_init = getattr(_BaseParallelismConfig, "__post_init__", None)
        if base_post_init is not None:
            base_post_init(self)
        if not self.disable_expert_replication:
            return
        if self.data_parallel_replicate_degree <= 1:
            raise ValueError("disable_expert_replication requires data_parallel_replicate_degree > 1")
        if self.expert_parallel_degree <= 1:
            raise ValueError("disable_expert_replication requires expert_parallel_degree > 1")
        if self.tensor_parallel_degree != 1 or self.context_parallel_degree != 1 or self.pipeline_parallel_degree != 1:
            raise ValueError("disable_expert_replication currently requires TP=CP=PP=1")
