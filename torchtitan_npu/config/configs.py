# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Typed NPU extensions to TorchTitan's training configuration."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import tyro
from torchtitan.components.optimizer import OptimizersContainer, ParamGroupConfig
from torchtitan.config import ParallelismConfig as _BaseParallelismConfig
from torchtitan.config import TrainingConfig as _BaseTrainingConfig
from torchtitan.tools.profiler import Profiler as _BaseProfiler

QuantizationRecipe = Literal[
    "all_mxfp8",
    "all_hif8",
    "mix",
    "all_block_fp8",
    "W4A8_MXFP",
    "W8A8_MXFP8",
    "W4A8_W8A8_MIX",
]
LIQuantization = Literal["mxfp4", "mxfp8", "fp8", "hif8"]
KVNormQuantization = Literal["mxfp8"]


@dataclass(frozen=True, slots=True)
class MuonOptimizerProfile:
    """Model-owned metadata required to construct DistMuon.

    The profile intentionally excludes scalar optimizer hyperparameters. Those
    are public CLI fields on :class:`OptimizerConfig` and are materialized only
    after Tyro has applied command-line overrides.
    """

    muon_pattern: str
    optimizer_factory_kwargs: Mapping[str, Mapping[str, Any]]


@dataclass(kw_only=True, slots=True)
class OptimizerConfig(OptimizersContainer.Config):
    """NPU optimizer CLI schema while preserving recipe-provided AdamW configs."""

    name: Literal["AdamW", "Muon"] = "AdamW"
    lr: float = 1e-5
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    muon_momentum: float = 0.95
    muon_enable_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_adjust_lr_fn: Literal["original", "match_rms_adamw", "spectral_unclamped"] = "match_rms_adamw"
    muon_ns_coefficients: tuple[float, float, float] = (
        3.4445,
        -4.7750,
        2.0315,
    )
    muon_eps: float = 1e-7
    muon_enable_hsdp_replica_dedup: bool = False
    """Assign each DistMuon tensor state to one HSDP replica domain."""
    _muon_profile: Annotated[MuonOptimizerProfile | None, tyro.conf.Suppress] = None
    _cpu_offload: Annotated[bool, tyro.conf.Suppress] = False
    """Carrier for ``--training.enable-cpu-offload``, set by the trainer
    config so the optimizer-container override can branch on it; not a
    user-facing switch."""

    def materialize(self) -> None:
        """Turn an explicit Muon selection into upstream optimizer groups.

        ``AdamW`` is intentionally a strict no-op so converting every NPU
        recipe to this schema cannot alter its existing optimizer behavior.
        """
        if self.name == "AdamW":
            return
        if self._muon_profile is None:
            raise ValueError("optimizer.name=Muon requires a recipe with a DSV4 Muon profile")

        self.param_groups = [
            ParamGroupConfig(
                pattern=self._muon_profile.muon_pattern,
                optimizer_name="DistMuon",
                optimizer_kwargs={
                    "lr": self.lr,
                    "weight_decay": self.weight_decay,
                    "momentum": self.muon_momentum,
                    "nesterov": self.muon_enable_nesterov,
                    "ns_steps": self.muon_ns_steps,
                    "adjust_lr_fn": self.muon_adjust_lr_fn,
                    "ns_coefficients": self.muon_ns_coefficients,
                    "eps": self.muon_eps,
                    "fused": False,
                    "foreach": False,
                },
            ),
            ParamGroupConfig(
                pattern=r".*",
                optimizer_name="AdamW",
                optimizer_kwargs={
                    "lr": self.lr,
                    "betas": (self.beta1, self.beta2),
                    "eps": self.eps,
                    "weight_decay": self.weight_decay,
                    "fused": True,
                    "foreach": False,
                },
            ),
        ]
        self.optimizer_factory_kwargs_by_name = {
            name: dict(kwargs) for name, kwargs in self._muon_profile.optimizer_factory_kwargs.items()
        }
        self.optimizer_factory_kwargs_by_name["DistMuon"]["enable_hsdp_replica_dedup"] = (
            self.muon_enable_hsdp_replica_dedup
        )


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
    """TorchAO-NPU quantized-training options.

    These fields define the public CLI schema. The quantization integration can
    consume them after CLI parsing without adding model-specific options to the
    upstream TorchTitan configuration.
    """

    enable_quantized_training: bool = False
    all_to_all_quant_format: Literal["mxfp8"] | None = None
    """Dispatch forward/combine backward format. MoonEP also uses it for expert weight transfer (default BF16)."""
    enable_sparse_attention_quantization: bool = False
    recipe: QuantizationRecipe = "all_block_fp8"
    enable_mxfp4_qat: bool = False
    """Enable MXFP4 fake quant for DeepSeek routed experts in ``mix`` and
    ``all_block_fp8``. Qwen3.5 ``W4A8_MXFP`` / ``W4A8_W8A8_MIX`` enable it
    intrinsically for their W4A8 dense weights and do not require this switch.
    """
    li_quantization: LIQuantization | None = None
    """LI Q/K format.

    MXFP4/MXFP8 use MX block scales, FP8 uses per-token-head scales, and HiF8
    uses per-tensor scales.
    """
    dst_type_max: float = 0.0
    enable_fsdp_prequantize: bool = False
    fsdp_prequantize_dtype: Literal["fp8", "mxfp4"] = "fp8"
    """Communication format for FSDP-prequantized routed experts.

    ``mxfp4`` requires MXFP4 QAT and only applies to DeepSeek routed experts.
    Selected dense weights retain FP8 communication under DeepSeek
    ``all_block_fp8`` and every Qwen3.5 dense-model recipe
    (``W4A8_MXFP``/``W8A8_MXFP8``/``W4A8_W8A8_MIX``); selecting ``mxfp4`` for a
    Qwen3.5 dense-model recipe is rejected.
    """
    fsdp_prequantize_fqns: list[str] | None = None
    """FQN suffix patterns that ENABLE FSDP pre-quantize, only meaningful with
    ``enable_fsdp_prequantize=True``. ``None`` (unset) falls back to the recipe
    default whitelist; only whitelisted weights are enabled, non-whitelisted
    weights are explicitly disabled. A whitelisted weight whose shard breaks
    the pre-quantize alignment contract fails fast at runtime with a fix hint.
    An explicitly empty list with the master switch on is a contradictory
    configuration and raises ``ValueError``.
    """
    w4a8_fqns: list[str] | None = None
    """Config-tree FQN suffix patterns quantized as W4A8 by
    ``recipe="W4A8_W8A8_MIX"``.

    ``None`` (unset) uses the recipe default (the dense FFN projections, see
    ``configs.qwen3_5.QWEN35_MIX_W4A8_FQNS``); an explicitly empty list
    quantizes nothing as W4A8 (pass an empty string on the CLI). Patterns are dotted FQN suffixes, so
    ``layers.3.feed_forward.w1`` selects a single projection while
    ``feed_forward.w1`` selects it in every layer. Setting this for any other
    recipe raises ``ValueError`` instead of being silently ignored.
    """
    w8a8_fqns: list[str] | None = None
    """Config-tree FQN suffix patterns quantized as W8A8 by
    ``recipe="W4A8_W8A8_MIX"``.

    ``None`` (unset) uses the recipe default (dense attention and DeltaNet
    projections, see ``configs.qwen3_5.QWEN35_MIX_W8A8_FQNS``); an explicitly
    empty list quantizes nothing as W8A8 (pass an empty string on the CLI). Weights matched by neither list stay
    BF16. A pattern may not overlap a ``w4a8_fqns`` pattern (one a dotted
    suffix of the other).
    """
    kv_norm_quantization: KVNormQuantizationConfig = field(default_factory=KVNormQuantizationConfig)
    enable_save_quant_codes: bool = False
    """Keep a quantized matmul's operands and result across the selective-AC
    boundary instead of re-deriving them in the backward. Off by default
    (bit-identical to not patching the save list at all); only the all_hif8
    recipe wires this flag today."""
    save_block_ops_level: int = 0
    """Add NPU ops to the selective-AC MUST_SAVE list, by level: 1 is
    MoE-routing, 2 adds attention, 3 adds mHC (cumulative;
    recipe-independent). Off (0) by default."""
    hif8_scale_interval: int = 1
    """HiF8 delayed tensor scaling (DTS) interval, in optimizer steps. 1
    (default) is current scaling; above 1 refreshes the scale once per window
    from an amax MAX-all-reduced across ranks. ``all_hif8`` only."""
    hif8_amax_history_len: int = 16
    """How many past amax observations -- one per window, taken on its last
    step -- each HiF8 DTS scale is the max of. 16 by default; 1 makes the
    newest observation the whole history. Read only when
    ``hif8_scale_interval`` is above 1."""

    def validate(self) -> None:
        if self.all_to_all_quant_format not in (None, "mxfp8"):
            raise ValueError("all_to_all_quant_format must be None or 'mxfp8'")
        if self.all_to_all_quant_format == "mxfp8":
            if not self.enable_quantized_training:
                raise ValueError("all_to_all_quant_format='mxfp8' requires enable_quantized_training=True")
            if self.recipe not in ("all_mxfp8", "all_block_fp8", "mix"):
                raise ValueError(
                    "all_to_all_quant_format='mxfp8' requires an MX-compatible expert recipe "
                    "(all_mxfp8, all_block_fp8, or mix)"
                )
        if self.fsdp_prequantize_dtype not in ("fp8", "mxfp4"):
            raise ValueError("fsdp_prequantize_dtype must be fp8 or mxfp4")
        if self.li_quantization not in (None, "mxfp4", "mxfp8", "fp8", "hif8"):
            raise ValueError("li_quantization must be None or one of: mxfp4, mxfp8, fp8, hif8")
        if self.enable_fsdp_prequantize and self.fsdp_prequantize_fqns is not None and not self.fsdp_prequantize_fqns:
            raise ValueError(
                "fsdp_prequantize_fqns is explicitly empty while enable_fsdp_prequantize is enabled; "
                "unset it to use the recipe default whitelist, or list the FQN patterns to enable."
            )
        if self.hif8_scale_interval < 1:
            raise ValueError(f"hif8_scale_interval must be >= 1 (1 = current scaling), got {self.hif8_scale_interval}")
        if self.hif8_amax_history_len < 1:
            raise ValueError(f"hif8_amax_history_len must be >= 1, got {self.hif8_amax_history_len}")
        if self.hif8_scale_interval > 1 and self.recipe != "all_hif8":
            raise ValueError(
                f"hif8_scale_interval={self.hif8_scale_interval} only applies to the all_hif8 recipe, "
                f"got recipe={self.recipe!r}"
            )
        if self.hif8_scale_interval > 1 and self.dst_type_max != 0.0:
            raise ValueError(
                f"hif8_scale_interval={self.hif8_scale_interval} (delayed scaling) takes each "
                f"quantization point's target from its role (15 for the activation and the weight, "
                f"224 for the gradient), so dst_type_max must stay 0, got {self.dst_type_max}"
            )
        self._validate_mixed_precision_fqns()

    def _validate_mixed_precision_fqns(self) -> None:
        """Gate ``w4a8_fqns``/``w8a8_fqns`` to the mixed recipe and normalize them.

        The recipe builder validates the normalized selections after resolving
        defaults, including empty selections and cross-bucket overlap.
        """
        mixed_recipe = self.recipe == "W4A8_W8A8_MIX"
        for name in ("w4a8_fqns", "w8a8_fqns"):
            fqns = getattr(self, name)
            if fqns is None:
                continue
            if not mixed_recipe:
                raise ValueError(
                    f"{name} is only supported with recipe 'W4A8_W8A8_MIX', got {self.recipe!r}; "
                    "unset it or switch to the mixed recipe."
                )
            # TorchTitan's comma-separated list parser returns [""] for an empty CLI value.
            cleaned = [] if fqns == [""] else [pattern.strip() for pattern in fqns]
            setattr(self, name, cleaned)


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
class ParallelismExtensionConfig:
    """NPU-only parallelism knobs, namespaced so the CLI stays ``--parallelism.extensions.*``.

    Kept in one nested group instead of flat fields on ``ParallelismConfig``: the
    upstream schema is the review surface for parallelism, and these switches only
    exist because of this repository's NPU paths.
    """

    disable_expert_replication: bool = False
    """Shard routed experts across the dense replica axis as well as EFSDP."""

    context_parallel_intra_degree: int = -1
    """CP ranks that may share one AllToAllV, i.e. the NPUs of one supernode.

    ``-1`` keeps the whole CP axis as one all-to-all domain, which is the flat exchange and the
    only shape today's hardware needs.  ``8`` covers ``cp=16`` over two 8-NPU supernodes, ``128``
    a full supernode; the exchange lives in ``extensions/torchtitan/distributed/cp_exchange``.

    A CP axis that is wider than one supernode reads its exchange plan on the host, so it cannot
    run under ``torch.compile``: that combination raises instead of tracing a graph that would
    disagree with the flat exchange.  A CP axis that fits in one supernode keeps the flat
    collective and compiles normally.
    """


@dataclass(kw_only=True, slots=True)
class ParallelismConfig(_BaseParallelismConfig):
    """NPU parallelism options."""

    extensions: ParallelismExtensionConfig = field(default_factory=ParallelismExtensionConfig)

    def __post_init__(self) -> None:
        _BaseParallelismConfig.__post_init__(self)
        intra = self.extensions.context_parallel_intra_degree
        if intra != -1 and (intra < 1 or self.context_parallel_degree % intra):
            raise ValueError(
                f"context_parallel_intra_degree ({intra}) must be -1 (whole CP axis) or divide "
                f"context_parallel_degree ({self.context_parallel_degree}): pass the NPU count of one "
                "supernode, e.g. 128 or 8"
            )
        if intra > 0 and self.tensor_parallel_degree != 1:
            # Supernodes are runs of NPUs, and the CP axis only holds consecutive NPUs while TP is
            # 1: with TP=2 an `intra` block of CP ranks would span twice as many NPUs.
            raise ValueError(
                f"context_parallel_intra_degree requires tensor_parallel_degree == 1, got {self.tensor_parallel_degree}"
            )
        if not self.extensions.disable_expert_replication:
            return
        if self.data_parallel_replicate_degree <= 1 or self.expert_parallel_degree <= 1:
            raise ValueError("disable_expert_replication requires data_parallel_replicate_degree > 1 and EP > 1")
        if self.spmd_backend not in ("full_dtensor", "spmd_types"):
            raise ValueError("disable_expert_replication requires full_dtensor or spmd_types")
        if (self.tensor_parallel_degree, self.context_parallel_degree, self.pipeline_parallel_degree) != (1, 1, 1):
            raise ValueError("disable_expert_replication currently requires TP=CP=PP=1")


@dataclass(kw_only=True, slots=True)
class TrainingExtensionConfig:
    """NPU extensions owned by the training configuration."""

    allow_hf32: bool = True
    """Enable HF32 for the NPU matmul, convolution, and ACLNN backends."""


@dataclass(kw_only=True, slots=True)
class TrainingConfig(_BaseTrainingConfig):
    """Training options that are specific to NPU execution."""

    enable_activation_offload: bool = False
    """Offload checkpoint boundary inputs and eligible SelectiveAC cached outputs to host memory."""

    activation_offload_min_bytes: int = 1 << 20
    """Minimum eligible activation size for the first offload prototype."""

    activation_offload_prefetch_depth: int | None = None
    """Number of layers to prefetch ahead during activation offload backward.

    ``None`` (default) uses ``1`` in eager mode and ``2`` in compiled mode.
    """

    activation_offload_skip_last_layers: int = 2
    """Keep the last N layers' activations device-resident to overlap initial backward H2D."""

    novaswap_pinned_cache_gb: int = 0
    """Pinned CPU slab cache budget in GiB for NovaSwap reuse across microbatches.

    ``0`` disables caching; ``-1`` allows unlimited retention.
    """

    fsdp_keep_unsharded_across_ga: bool = False
    """Keep FSDP2 parameters unsharded across the first GA-1 microbatches.

    Pair with ``--parallelism.fsdp-reshard-after-forward never`` to reduce
    per-step weight all-gathers during gradient accumulation.
    """

    skip_guard_eval_after_step: int = 0
    """Scope ``with torch.compiler.set_stance("default", skip_guard_eval_unsafe=True)``
    around each ``train_step`` after this many completed training steps on fixed-shape
    static graphs.

    ``0`` (default) disables guard skipping; keep ``0`` for dynamic or
    heterogeneous graphs.
    """

    extension: TrainingExtensionConfig = field(
        default_factory=TrainingExtensionConfig,
    )

    def __post_init__(self) -> None:
        base_post_init = getattr(_BaseTrainingConfig, "__post_init__", None)
        if base_post_init is not None:
            base_post_init(self)
        if self.activation_offload_min_bytes < 0:
            raise ValueError(
                f"activation_offload_min_bytes must be non-negative, got {self.activation_offload_min_bytes}"
            )
        if self.activation_offload_prefetch_depth is not None and self.activation_offload_prefetch_depth < 1:
            raise ValueError(
                f"activation_offload_prefetch_depth must be >= 1, got {self.activation_offload_prefetch_depth}"
            )
        if self.activation_offload_skip_last_layers < 0:
            raise ValueError(
                f"activation_offload_skip_last_layers must be >= 0, got {self.activation_offload_skip_last_layers}"
            )
        if self.novaswap_pinned_cache_gb < -1:
            raise ValueError(f"novaswap_pinned_cache_gb must be >= -1, got {self.novaswap_pinned_cache_gb}")
        if self.skip_guard_eval_after_step < 0:
            raise ValueError(f"skip_guard_eval_after_step must be >= 0, got {self.skip_guard_eval_after_step}")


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
