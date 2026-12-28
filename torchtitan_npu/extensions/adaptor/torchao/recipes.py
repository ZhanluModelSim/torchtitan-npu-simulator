# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchAO-NPU quant inference: generic fixed pipeline template + converters.

Owns the shared recipe contract types (``RecipeContext`` / ``ParamSwapSpec`` /
``FilterSpec``), the dynamic quantized-module class factory, and the converter
classes (``NpuQuantizeConverter`` / ``NpuAllToAllQuantizeConverter``)
so callers and the family config modules import
everything from here.  ``configs`` is imported lazily in the methods below to
avoid an import cycle (configs -> deepseek/components -> recipes).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Literal, TypedDict, cast

import torch
import tyro
from torchao.core.config import AOBaseConfig  # noqa: TC002
from torchao.quantization.quant_api import quantize_
from torchao_npu.configs import ParamSwapConfig
from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
from torchtitan.config import derive
from torchtitan.config.transform.quantization import QuantizationConverter

from .filters import ConfigFilterFn, _match_fqn_suffix, _override_kwargs, _replace_config
from .logging_utils import GroupedConverterLogger
from .param_swaps import _is_prequantizing_block_mx, _param_swap_without_prequantize

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from torchtitan.models.base.module import Module

    from torchtitan_npu.config.configs import KVNormQuantizationConfig, LIQuantization

    from .configs import ModelType


@dataclass(frozen=True)
class RecipeContext:
    """Typed, strongly-checked recipe/extension inputs (no bare ``**kwargs``)."""

    model_type: ModelType
    fsdp_prequantize_dtype: Literal["fp8", "mxfp4"]
    enable_mxfp4_qat: bool = False
    dst_type_max: float = 0.0
    enable_fsdp_prequantize: bool = False
    enable_hif8_save_quant_codes: bool = False
    enable_sparse_attention_quantization: bool = False
    li_quantization: LIQuantization | None = None
    kv_norm_quantization: object | None = None
    unified_npu_quant_modules: Annotated[tuple[type, ...] | None, tyro.conf.Suppress] = None
    specific_npu_quant_modules: dict[type, type] | None = None
    model_config: object | None = None
    override_config: object | None = None


@dataclass(frozen=True)
class ParamSwapSpec:
    """One param-swap specification: concrete swap config + filter (+ optional scope)."""

    swap_config: ParamSwapConfig
    filter: ConfigFilterFn
    scope: str | None = None
    replacement_kwargs: dict[str, object] = field(default_factory=dict)
    unsupported_prequantize_layouts: tuple[str, ...] = ()


class FilterSpec(TypedDict):
    """How one config-tree scope's filter is described declaratively."""

    suffixes: tuple[str, ...]


_SUPPORTED_RECIPES = ("all_mxfp8", "all_hif8", "mix", "all_block_fp8", "W8A8_INT")


_npu_quantized_module_cache: dict[type[Module], type[Module]] = {}


def _get_npu_quantized_module_cls(parent_cls: type[Module]) -> type[Module]:
    """Create a quantized subclass while preserving host behavior.

    The generated class inherits the concrete config owner so custom forward
    methods and config fields remain intact, including first-class grouped
    projections and their fused projection axis.
    """

    if parent_cls in _npu_quantized_module_cache:
        return _npu_quantized_module_cache[parent_cls]

    parent_config_cls = parent_cls.Config

    class NpuQuantizedModule(parent_cls):  # type: ignore[valid-type, misc]
        @dataclass(kw_only=True, slots=True)
        class Config(parent_config_cls):  # type: ignore[misc, valid-type]
            # TorchAO configs contain Python objects and are supplied by the
            # recipe, not by Tyro CLI parsing or config serialization.
            _torchao_npu_config: Annotated[AOBaseConfig | None, tyro.conf.Suppress] = None

        def __init__(self, config: Config) -> None:
            super().__init__(config)
            if config._torchao_npu_config is None:
                raise ValueError(f"{type(self).__name__}.Config requires _torchao_npu_config")
            quantize_(
                self,
                config._torchao_npu_config,
                filter_fn=lambda candidate, _fqn: candidate is self,
            )

    NpuQuantizedModule.__name__ = f"NpuQuantized{parent_cls.__name__}"
    NpuQuantizedModule.__qualname__ = f"NpuQuantized{parent_cls.__name__}"
    _npu_quantized_module_cache[parent_cls] = NpuQuantizedModule
    return NpuQuantizedModule


def _quantization_converter(
    base_config: AOBaseConfig | None,
    filter_fn: ConfigFilterFn | None = None,
    *,
    replacement_config_type: type | None = None,
    replacement_kwargs: dict[str, object] | None = None,
    prequantize_fqns: tuple[str, ...] | None = None,
    unsupported_prequantize_layouts: tuple[str, ...] = (),
    unified_npu_quant_modules: tuple[type, ...] | None = None,
    specific_npu_quant_modules: dict[type, type] | None = None,
    recurse: bool = False,
) -> NpuQuantizeConverter.Config:
    return NpuQuantizeConverter.Config(
        base_config=base_config,
        filter_fn=filter_fn,
        replacement_config_type=replacement_config_type,
        replacement_kwargs=replacement_kwargs or {},
        prequantize_fqns=prequantize_fqns,
        unsupported_prequantize_layouts=unsupported_prequantize_layouts,
        unified_npu_quant_modules=unified_npu_quant_modules,
        specific_npu_quant_modules=specific_npu_quant_modules,
        recurse=recurse,
    )


def _resolve_prequantize_fqns(
    user_fqns: list[str] | None,
    *,
    enabled: bool,
    prequantize_default_fqns: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]] | None:
    if not enabled:
        return None
    if not user_fqns:
        return dict(prequantize_default_fqns)
    resolved = tuple(user_fqns)
    return dict.fromkeys(prequantize_default_fqns, resolved)


class NpuQuantizeConverter(QuantizationConverter):
    """Replace selected quantizable module or metadata config nodes."""

    @dataclass(kw_only=True, slots=True)
    class Config(QuantizationConverter.Config):
        base_config: Annotated[AOBaseConfig | None, tyro.conf.Suppress] = None
        filter_fn: Annotated[ConfigFilterFn | None, tyro.conf.Suppress] = None
        replacement_config_type: Annotated[type | None, tyro.conf.Suppress] = None
        replacement_kwargs: Annotated[dict[str, object], tyro.conf.Suppress] = field(default_factory=dict)
        require_match: bool = True
        unified_npu_quant_modules: Annotated[tuple[type, ...] | None, tyro.conf.Suppress] = None
        """Config-node types this converter may unify (param-swap).
        An error will be raised if this parameter is not provided.".
        """
        specific_npu_quant_modules: Annotated[dict[type, type] | None, tyro.conf.Suppress] = None
        """Per-model map: config-node type -> dedicated quantized module class.

        Overrides the generic unified factory for specific nodes (e.g. routed
        experts), which otherwise get a dynamically generated subclass.
        """
        recurse: Annotated[bool, tyro.conf.Suppress] = False
        """Descend into matched configs too; a FQN-filtered replacement of one node needs it."""
        prequantize_fqns: Annotated[tuple[str, ...] | None, tyro.conf.Suppress] = None
        """Whitelist of FQN suffix patterns that keep ``fsdp_prequantize=True``.
        Matched nodes keep the flag, unmatched nodes get an explicit per-node
        ``fsdp_prequantize=False``. ``None`` disables the policy (the base
        config's flag applies to every node). Alignment is checked at runtime.
        """
        unsupported_prequantize_layouts: Annotated[tuple[str, ...], tyro.conf.Suppress] = ()
        """Module suffixes that cannot gather a multi-component payload, even when explicitly requested."""

        def __post_init__(self) -> None:
            if self.base_config is None and self.replacement_config_type is None:
                raise ValueError("NpuQuantizeConverter.Config requires base_config or replacement_config_type")

    def __init__(self, config: Config) -> None:
        self.config = config
        self.matched_prequantize_fqns: set[str] = set()
        self.unsupported_layout_patterns: set[str] = set()

    def _apply_prequantize_policy(
        self,
        base_config: AOBaseConfig,
        fqn: str,
        *,
        policy_logger: GroupedConverterLogger,
    ) -> AOBaseConfig:
        if self.config.prequantize_fqns is None:
            return base_config
        weight_config = getattr(base_config, "weight_config", None)
        if not _is_prequantizing_block_mx(weight_config):
            return base_config

        patterns = self.config.prequantize_fqns
        matched = [pattern for pattern in patterns if _match_fqn_suffix(fqn, pattern)]
        if matched and any(_match_fqn_suffix(fqn, suffix) for suffix in self.config.unsupported_prequantize_layouts):
            self.unsupported_layout_patterns.update(matched)
            policy_logger.record("fsdp_prequantize=disabled (unsupported_layout)", fqn)
            return _param_swap_without_prequantize(base_config)
        if matched:
            self.matched_prequantize_fqns.update(matched)
            policy_logger.record(
                "fsdp_prequantize=enabled",
                fqn,
                debug_detail=f"fsdp_prequantize=enabled (whitelist {matched[0]})",
            )
            return base_config

        policy_logger.record("fsdp_prequantize=disabled (not in whitelist)", fqn)
        return _param_swap_without_prequantize(base_config)

    def convert(self, model_config):
        converted = 0
        matches = []
        seen_fqns = set()
        unified_npu_quant_modules = self.config.unified_npu_quant_modules
        specific_npu_quant_modules = self.config.specific_npu_quant_modules

        specific_npu_quant_modules_config = (
            _get_configs(specific_npu_quant_modules) if specific_npu_quant_modules else ()
        )
        if unified_npu_quant_modules is None:
            raise ValueError(
                "NpuQuantizeConverter requires unified_npu_quant_modules: "
                "cannot determine config-node types to configure"
            )
        for config_type in unified_npu_quant_modules:
            for match in model_config.traverse(config_type, recurse=self.config.recurse):
                if match[0] not in seen_fqns:
                    matches.append(match)
                    seen_fqns.add(match[0])
        filtered = 0
        idempotent_skipped = 0
        replacement_logger = GroupedConverterLogger(self)
        prequantize_logger = GroupedConverterLogger(self)
        for fqn, config, parent, attr in matches:
            if self.config.filter_fn is not None and not self.config.filter_fn(config, fqn):
                filtered += 1
                continue
            if self.config.replacement_config_type is not None:
                replacement = derive(config, self.config.replacement_config_type, **self.config.replacement_kwargs)
                replacement_name = self.config.replacement_config_type.__qualname__
            else:
                if self.config.base_config is None:
                    raise ValueError(
                        f"NpuQuantizeConverter has no base_config and no replacement_config_type at {fqn!r}"
                    )
                parent_cls = cast("type[Module] | None", type(config)._owner)
                if parent_cls is None:
                    raise TypeError(f"Config at {fqn!r} has no owning module class")
                # Config-node types that are already the result of quantization (either a
                # generated class or a model-declared quantized-class override) -- converting
                # them again is a no-op, so we skip them for idempotence.
                if (
                    specific_npu_quant_modules_config and isinstance(config, specific_npu_quant_modules_config)
                ) or parent_cls in _npu_quantized_module_cache.values():
                    idempotent_skipped += 1
                    continue
                quantized_cls = (specific_npu_quant_modules or {}).get(type(config))
                if quantized_cls is None:
                    quantized_cls = _get_npu_quantized_module_cls(parent_cls)
                assert hasattr(quantized_cls, "Config"), f"{quantized_cls} missing Config attribute"
                node_base_config = self._apply_prequantize_policy(
                    self.config.base_config, fqn, policy_logger=prequantize_logger
                )
                replacement = derive(
                    config,
                    quantized_cls.Config,
                    _torchao_npu_config=node_base_config,
                    **self.config.replacement_kwargs,
                )
                replacement_name = f"{quantized_cls.__qualname__}.Config"
            model_config = _replace_config(model_config, parent, attr, replacement)
            converted += 1
            replacement_logger.record(f"{type(config).__qualname__} -> {replacement_name}", f"model.{fqn}")

        if converted == 0 and self.config.require_match:
            raise ValueError("NpuQuantizeConverter did not match any config nodes")
        replacement_logger.flush()
        prequantize_logger.flush()
        logger.info(
            "Converted %d config node(s) for torchao-npu%s",
            converted,
            f" ({filtered} filtered, {idempotent_skipped} already-quantized skipped)"
            if filtered or idempotent_skipped
            else "",
        )
        return model_config


class NpuAllToAllQuantizeConverter(QuantizationConverter):
    """Select the EP dispatcher for MXFP8 token communication."""

    @dataclass(kw_only=True, slots=True)
    class Config(QuantizationConverter.Config):
        # The trainer applies overrides after quantization conversion. Keep the
        # pending override list as selection context; the dispatcher owner is
        # still the source of truth once overrides have already been applied.
        override_config: Annotated[object | None, tyro.conf.Suppress] = None

    def __init__(self, config: Config) -> None:
        self.config = config

    def _resolve_dispatcher_factory(self, routed_config, fqn):
        from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher, DeepEPTokenDispatcher

        dispatcher_config = routed_config.token_dispatcher
        pending_moonep = (
            _override_kwargs(
                self.config.override_config,
                "torchtitan_npu.override.common.token_dispatcher.asc_moonep",
            )
            is not None
        )
        if pending_moonep:
            if not isinstance(dispatcher_config, DeepEPTokenDispatcher.Config):
                raise ValueError(f"{fqn}.token_dispatcher: MoonEP requires DeepEPTokenDispatcher.Config")
            from .moonep_token_dispatcher import resolve_moonep_dispatcher_factory

            return DeepEPTokenDispatcher.Config, resolve_moonep_dispatcher_factory(routed_config), True
        if isinstance(dispatcher_config, DeepEPTokenDispatcher.Config):
            from .token_dispatcher import resolve_mxfp8_deepep_dispatcher_factory

            return DeepEPTokenDispatcher.Config, resolve_mxfp8_deepep_dispatcher_factory(routed_config), False
        if isinstance(dispatcher_config, AllToAllTokenDispatcher.Config):
            from .standard_token_dispatcher import resolve_mxfp8_alltoall_dispatcher_factory

            return AllToAllTokenDispatcher.Config, resolve_mxfp8_alltoall_dispatcher_factory(routed_config), False
        raise ValueError(
            f"MXFP8 communication does not support {type(dispatcher_config).__qualname__} at {fqn}.token_dispatcher"
        )

    def _expert_activation_config(
        self, param_swap: ParamSwapConfig | None, path: str, *, moonep: bool
    ) -> MXQuantizeConfig | None:
        if moonep:
            if not isinstance(param_swap, ParamSwapConfig):
                raise ValueError(f"{path}: MoonEP requires quantized expert weights from the compute recipe")
            weight = param_swap.weight_config
            if (
                type(weight) not in (MXQuantizeConfig, BlockMXQuantizeConfig)
                or weight.elem_dtype is not torch.float8_e4m3fn
                or weight.block_size != 32
            ):
                raise ValueError(f"{path}: MoonEP requires E4M3 MX or BlockMX weights with block_size=32")
            activation = param_swap.activation_config
            if (
                not isinstance(activation, MXQuantizeConfig)
                or activation.elem_dtype is not torch.float8_e4m3fn
                or activation.block_size != 32
            ):
                raise ValueError(f"{path}: MoonEP requires E4M3 MX activations with block_size=32")
            return activation
        if not isinstance(param_swap, ParamSwapConfig) or not isinstance(
            param_swap.weight_config, BlockMXQuantizeConfig
        ):
            raise ValueError(f"{path}: MXFP8 all-to-all requires Block MX grouped expert compute")
        config = param_swap.activation_config
        if not isinstance(config, MXQuantizeConfig) or config.elem_dtype is not torch.float8_e4m3fn:
            raise ValueError(f"{path}: MXFP8 all-to-all requires an E4M3 MX activation config on the experts")
        return config

    def convert(self, model_config):
        from torchtitan.models.common.moe import RoutedExperts

        routed_configs = list(model_config.traverse(RoutedExperts.Config))
        if not routed_configs:
            raise ValueError("EP communication conversion requires RoutedExperts nodes")

        first_fqn, first_routed_config, _, _ = routed_configs[0]
        dispatcher_family, dispatcher_factory, moonep = self._resolve_dispatcher_factory(
            first_routed_config, f"model.{first_fqn}" if first_fqn else "model"
        )
        replacements = []
        for fqn, routed_config, _, _ in routed_configs:
            expert_path = f"model.{fqn}" if fqn else "model"
            dispatcher_config = routed_config.token_dispatcher
            if not isinstance(dispatcher_config, dispatcher_family):
                raise ValueError(
                    "EP communication requires one dispatcher family per model; "
                    f"{expert_path}.token_dispatcher is {type(dispatcher_config).__qualname__}, "
                    f"expected {dispatcher_family.__qualname__}"
                )
            try:
                quantized_dispatcher = dispatcher_factory(type(dispatcher_config)._owner)
            except ValueError as error:
                raise ValueError(f"{expert_path}.token_dispatcher: {error}") from error

            w13_swap = getattr(routed_config.w13, "_torchao_npu_config", None)
            w2_swap = getattr(routed_config.w2, "_torchao_npu_config", None)
            activation_config = self._expert_activation_config(w13_swap, f"{expert_path}.w13", moonep=moonep)
            if w2_swap is not w13_swap:
                w2_activation_config = self._expert_activation_config(w2_swap, f"{expert_path}.w2", moonep=moonep)
                # Dataclass equality excludes rounding and the scale algorithm.
                if w2_activation_config is not activation_config and (
                    w2_activation_config is None
                    or activation_config is None
                    or w2_activation_config != activation_config
                    or w2_activation_config.round_mode != activation_config.round_mode
                    or w2_activation_config.scale_alg != activation_config.scale_alg
                ):
                    raise ValueError(f"{expert_path}.w2 must use the same MXFP8 activation quantizer as w13")

            if (
                type(dispatcher_config) is quantized_dispatcher.Config
                and getattr(dispatcher_config, "_activation_quant_config", None) is activation_config
            ):
                continue
            replacement = derive(
                dispatcher_config, quantized_dispatcher.Config, _activation_quant_config=activation_config
            )
            replacements.append((expert_path, routed_config, dispatcher_config, replacement))

        replacement_logger = GroupedConverterLogger(self)
        for expert_path, routed_config, dispatcher_config, replacement in replacements:
            routed_config.token_dispatcher = replacement
            replacement_logger.record(
                f"{type(dispatcher_config).__qualname__} -> {type(replacement).__qualname__}",
                f"{expert_path}.token_dispatcher",
            )

        replacement_logger.flush()
        logger.info("Installed torchao-npu MXFP8 MoonEP/EP communication on %d dispatcher node(s)", len(replacements))
        return model_config


def _get_configs(modules_dict):
    configs = set()
    for cls in modules_dict.values():
        if not hasattr(cls, "Config"):
            raise ValueError(f"Module '{cls.__name__}' configuration error, need to configure 'Config' subclass.")
        configs.add(cls.Config)
    return tuple(configs)


def _recipe_converters(
    recipe: str,
    *,
    model_type: ModelType,
    model_config=None,
    override_config=None,
    enable_sparse_attention_quantization: bool = False,
    enable_mxfp4_qat: bool,
    dst_type_max: float,
    enable_fsdp_prequantize: bool,
    li_quantization: LIQuantization | None = None,
    kv_norm_quantization: KVNormQuantizationConfig | None = None,
    fsdp_prequantize_fqns: list[str] | None = None,
    fsdp_prequantize_dtype: Literal["fp8", "mxfp4"] = "fp8",
    enable_hif8_save_quant_codes: bool = False,
) -> list[QuantizationConverter.Config]:
    from .components import component_names_for_model, instantiate_component_for_model_and_name
    from .configs import get_model_config

    model_quant_config = get_model_config(model_type)
    filters = model_quant_config.filters
    if filters is None:
        raise ValueError(f"model type {model_type!r} found, but filters config is missing")
    prequantize_fqns_by_scope = _resolve_prequantize_fqns(
        fsdp_prequantize_fqns,
        enabled=enable_fsdp_prequantize,
        prequantize_default_fqns=model_quant_config.prequantize_default_fqns,
    )
    ctx = RecipeContext(
        model_type=model_type,
        enable_mxfp4_qat=enable_mxfp4_qat,
        dst_type_max=dst_type_max,
        enable_fsdp_prequantize=enable_fsdp_prequantize,
        enable_hif8_save_quant_codes=enable_hif8_save_quant_codes,
        enable_sparse_attention_quantization=enable_sparse_attention_quantization,
        li_quantization=li_quantization,
        fsdp_prequantize_dtype=fsdp_prequantize_dtype,
        kv_norm_quantization=kv_norm_quantization,
        unified_npu_quant_modules=model_quant_config.unified_npu_quant_modules,
        specific_npu_quant_modules=model_quant_config.specific_npu_quant_modules,
        model_config=model_config,
        override_config=override_config,
    )

    recipe_spec_func = model_quant_config.recipe_matrix.get(recipe)
    if recipe_spec_func is None:
        raise ValueError(f"recipe must be one of {_SUPPORTED_RECIPES}, got {recipe!r}")
    param_swap_specs = recipe_spec_func(filters, ctx)

    def _scope_fqns(param_swap_spec: ParamSwapSpec) -> tuple[str, ...] | None:
        if param_swap_spec.scope is None or prequantize_fqns_by_scope is None:
            return None
        if not _is_prequantizing_block_mx(param_swap_spec.swap_config.weight_config):
            return None
        return prequantize_fqns_by_scope.get(param_swap_spec.scope)

    converters: list[QuantizationConverter.Config] = []
    for param_swap_spec in param_swap_specs:
        converters.append(
            _quantization_converter(
                param_swap_spec.swap_config,
                param_swap_spec.filter,
                prequantize_fqns=_scope_fqns(param_swap_spec),
                unsupported_prequantize_layouts=param_swap_spec.unsupported_prequantize_layouts,
                replacement_kwargs=param_swap_spec.replacement_kwargs,
                unified_npu_quant_modules=model_quant_config.unified_npu_quant_modules,
                specific_npu_quant_modules=model_quant_config.specific_npu_quant_modules,
            )
        )

    triggered_components = []
    for component_name in component_names_for_model(model_type):
        component = instantiate_component_for_model_and_name(model_type, component_name)
        if component.should_trigger(filters, ctx):
            triggered_components.append(component_name)
            converters.extend(component.build_converters(filters, ctx))

    logger.info(
        "recipe=%s model=%s: built %d converter(s); components triggered=%s",
        recipe,
        model_type.value,
        len(converters),
        triggered_components or "none",
    )
    return converters
