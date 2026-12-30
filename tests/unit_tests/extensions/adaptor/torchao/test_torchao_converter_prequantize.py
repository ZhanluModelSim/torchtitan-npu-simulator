# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for recipe-scoped FSDP prequantization and whitelist diagnostics."""

import logging
import re

import pytest
from torchtitan.config.parallelism import ParallelismConfig

# TorchAO and TorchAO-NPU are optional dependencies (see the adaptor converter's
# module docstring): the adaptor's configs/recipe modules import them at module
# top, so environments without them (e.g. the CI UT runner) must skip this
# module at collection *before* the imports below, instead of failing the
# import.  Mirrors the importorskip in the converter_module fixture of
# test_converter.py (which defers the heavy import into a fixture).
pytest.importorskip("torchao")
pytest.importorskip("torchao_npu")

from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear, Linear

from torchtitan_npu.config.configs import QuantizationExtensionConfig
from torchtitan_npu.extensions.adaptor.torchao.configs import get_model_config
from torchtitan_npu.extensions.adaptor.torchao.converter import (
    _match_fqn_suffix,
    _model_type_for_config,
    apply_quantization_converter,
)
from torchtitan_npu.models.deepseek_v4 import build_model_config
from torchtitan_npu.models.deepseek_v4_1 import build_model_config as v41_build_model_config
from torchtitan_npu_recipes.models.deepseek_v4 import deepseek_v4_flash_cpt_4k_a5


def _quantization_config(**overrides) -> QuantizationExtensionConfig:
    return QuantizationExtensionConfig(enable_quantized_training=True, recipe="all_block_fp8", **overrides)


def _collect_flags(model_config) -> dict[str, bool]:
    """Collect {fqn: fsdp_prequantize} for every quantized Linear node."""
    flags: dict[str, bool] = {}
    for fqn, config, _, _ in model_config.traverse(Linear.Config):
        ao_config = getattr(config, "_torchao_npu_config", None)
        weight_config = getattr(ao_config, "weight_config", None)
        if weight_config is not None and hasattr(weight_config, "fsdp_prequantize"):
            flags[fqn] = weight_config.fsdp_prequantize
    return flags


# Stacked gate/up weight: FSDP shards it on dim 1, where the multi-component
# Block MX payload cannot be reassembled, so the recipe default whitelist keeps
# it on the high-precision gather. It is still Block FP8 quantized after
# unshard, which is why it shows up in ``_collect_flags`` at all.
_STACKED_GATE_UP = ".feed_forward.shared_experts.w13"

# MTP projections (``mtp_layers.N``): ordinary dim-0 shards that the dense
# filter quantizes, but the recipe default whitelist keeps them off
# pre-quantize as well, on the same high-precision gather.
_MTP_PROJECTIONS = (".e_proj", ".h_proj")

# Everything the dense filter quantizes without pre-quantizing it by default.
_OFF_PREQUANTIZE_BY_DEFAULT = (_STACKED_GATE_UP, *_MTP_PROJECTIONS)


@pytest.mark.parametrize("family", ["v4", "v41"])
@pytest.mark.parametrize("fqns", [None, [], ["", "  "]], ids=["unset", "empty", "blank"])
def test_default_whitelist_excludes_stacked_gate_up(family, fqns, caplog):
    spec = (
        build_model_config("debugmodel", num_mtp_layers=0, parallelism=ParallelismConfig())
        if family == "v4"
        else v41_build_model_config("deepseek_v4_1_debugmodel_text")
    )
    quantization = _quantization_config(enable_fsdp_prequantize=True, fsdp_prequantize_fqns=fqns)

    with caplog.at_level(logging.INFO):
        converted = apply_quantization_converter(spec, quantization)

    assert "source=default" in caplog.text
    flags = _collect_flags(converted)
    assert flags, "debugmodel must expose quantized Linear nodes"
    stacked = {fqn: flag for fqn, flag in flags.items() if fqn.endswith(_STACKED_GATE_UP)}
    assert stacked, f"{family} must expose the stacked gate/up weight"
    assert not any(stacked.values()), f"stacked gate/up must keep the high-precision gather: {stacked}"
    kept = {fqn: flag for fqn, flag in flags.items() if fqn not in stacked}
    assert kept and all(kept.values()), f"default whitelist must enable every dim-0 projection: {kept}"


def test_mtp_projections_quantize_without_prequantize():
    """``e_proj``/``h_proj`` join the dense filter, not the default whitelist.

    The MTP block's other dense projections are covered by the backbone
    suffixes and pre-quantize like their ``layers.N`` counterparts; only the
    two MTP-specific projections stay on the high-precision gather.
    """
    spec = build_model_config("debugmodel", num_mtp_layers=1, parallelism=ParallelismConfig())
    quantization = _quantization_config(enable_fsdp_prequantize=True)

    converted = apply_quantization_converter(spec, quantization)

    flags = _collect_flags(converted)
    projections = {fqn: flag for fqn, flag in flags.items() if fqn.endswith(_MTP_PROJECTIONS)}
    assert sorted(projections) == ["mtp_layers.0.e_proj", "mtp_layers.0.h_proj"], projections
    assert not any(projections.values()), f"MTP projections must keep the high-precision gather: {projections}"
    block_rest = {
        fqn: flag
        for fqn, flag in flags.items()
        if fqn.startswith("mtp_layers.") and not fqn.endswith(_OFF_PREQUANTIZE_BY_DEFAULT)
    }
    assert block_rest and all(block_rest.values()), f"the rest of the MTP block must pre-quantize: {block_rest}"


def test_full_a5_graphtrainer_quantizes_shared_and_routed_experts():
    from torchtitan_npu.override.common.rms_norm import AscRMSNorm
    from torchtitan_npu.override.deepseek_v4.compressor import asc

    config = deepseek_v4_flash_cpt_4k_a5()
    converted = apply_quantization_converter(
        config.model,
        config.extension.quantization,
        override_config=config.override,
    )
    for suffix, config_type, prequantize in (
        (".feed_forward.shared_experts.w13", Linear.Config, False),
        (".feed_forward.shared_experts.w2", Linear.Config, False),
        (".feed_forward.routed_experts.w13", GroupedLinear.Config, True),
        (".feed_forward.routed_experts.w2", GroupedLinear.Config, True),
    ):
        projections = [node for fqn, node, _, _ in converted.traverse(config_type) if fqn.endswith(suffix)]
        assert projections, suffix
        assert all(node._torchao_npu_config.weight_config.fsdp_prequantize is prequantize for node in projections)
    assert converted.layers[0].attention.kv_norm.nope_head_dim == 448
    hca_norms = [layer.attention.compressor_128.norm for layer in converted.layers if layer.attention.compressor_128]
    assert hca_norms
    assert all(norm.nope_head_dim == 448 for norm in hca_norms)
    for field in ("compressor", "compressor_128"):
        compressor = next(cfg for layer in converted.layers if (cfg := getattr(layer.attention, field)) is not None)
        fused_norm = asc(compressor).norm
        assert isinstance(fused_norm.norm, AscRMSNorm.Config)
        assert fused_norm.norm.normalized_shape == compressor.head_dim
        assert fused_norm._fake_quant_config is compressor.norm._fake_quant_config


def test_user_whitelist_disables_non_whitelisted_weights():
    """Only whitelisted FQNs keep fsdp_prequantize=True; the rest are explicitly off."""
    spec = build_model_config("debugmodel", num_mtp_layers=0, parallelism=ParallelismConfig())
    quantization = _quantization_config(
        enable_fsdp_prequantize=True,
        fsdp_prequantize_fqns=[".attention.wq_a"],
    )

    converted = apply_quantization_converter(spec, quantization)

    flags = _collect_flags(converted)
    wq_a = [flag for fqn, flag in flags.items() if fqn.endswith(".attention.wq_a")]
    wkv = [flag for fqn, flag in flags.items() if fqn.endswith(".attention.wkv")]
    assert wq_a and all(wq_a), "whitelisted wq_a must stay enabled"
    assert wkv and not any(wkv), "non-whitelisted wkv must be explicitly disabled"


def test_whitelist_filters_user_patterns_across_scopes(caplog):
    spec = build_model_config("debugmodel", num_mtp_layers=0, parallelism=ParallelismConfig())
    patterns = [" layers.0.attention.wq_a ", "", ".attention.wk_b", "lm_head", "w13", "w13"]
    quantization = _quantization_config(enable_fsdp_prequantize=True, fsdp_prequantize_fqns=patterns)

    with caplog.at_level(logging.INFO):
        converted = apply_quantization_converter(spec, quantization)

    assert [fqn for fqn, flag in _collect_flags(converted).items() if flag] == ["layers.0.attention.wq_a"]
    experts = list(converted.traverse(GroupedLinear.Config))
    assert experts
    for fqn, node, _, _ in experts:
        assert node._torchao_npu_config.weight_config.fsdp_prequantize == fqn.endswith(".routed_experts.w13")
    assert not hasattr(converted.lm_head, "_torchao_npu_config")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "[FSDP Prequantize] skipped=.attention.wk_b reason=not_found" in warnings
    assert "[FSDP Prequantize] skipped=lm_head reason=not_quantized" in warnings
    assert "configured=['layers.0.attention.wq_a', 'w13']" in caplog.text
    assert "skipped_patterns=2" in caplog.text


@pytest.mark.parametrize("family", ["v4", "v41"])
def test_shared_stacked_layout_cannot_be_enabled_explicitly(family, caplog):
    spec = (
        build_model_config("debugmodel", parallelism=ParallelismConfig())
        if family == "v4"
        else v41_build_model_config("deepseek_v4_1_debugmodel_text")
    )
    quantization = _quantization_config(enable_fsdp_prequantize=True, fsdp_prequantize_fqns=[_STACKED_GATE_UP])
    with caplog.at_level(logging.INFO):
        converted = apply_quantization_converter(spec, quantization)

    flags = _collect_flags(converted)
    assert any(fqn.endswith(_STACKED_GATE_UP) for fqn in flags)
    assert not any(flags.values())
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert f"[FSDP Prequantize] skipped={_STACKED_GATE_UP} reason=unsupported_layout" in warnings
    assert any("no_eligible_match" in msg for msg in warnings)
    assert "configured=[] enabled_nodes=0" in caplog.text


def test_explicit_mtp_request_can_override_default_exclusion():
    spec = build_model_config("debugmodel", num_mtp_layers=1, parallelism=ParallelismConfig())
    quantization = _quantization_config(enable_fsdp_prequantize=True, fsdp_prequantize_fqns=[".e_proj", ".h_proj"])
    flags = _collect_flags(apply_quantization_converter(spec, quantization))
    assert sorted(name for name, flag in flags.items() if flag) == ["mtp_layers.0.e_proj", "mtp_layers.0.h_proj"]


def test_absent_default_module_is_logged_at_info(caplog):
    spec = v41_build_model_config("deepseek_v4_1_debugmodel_text")
    for layer in spec.layers:
        layer.engram = None
    with caplog.at_level(logging.INFO):
        converted = apply_quantization_converter(spec, _quantization_config(enable_fsdp_prequantize=True))
    assert _collect_flags(converted)["layers.0.attention.wq_b"]
    records = [r.levelno for r in caplog.records if "skipped=.engram.gate.wkv reason=not_found" in r.getMessage()]
    assert records == [logging.INFO]
    assert ".engram.gate.wkv" not in next(msg for msg in caplog.messages if "source=default" in msg)


@pytest.mark.parametrize("recipe", ["mix", "all_mxfp8", "all_hif8"])
def test_whitelist_does_not_promote_unsupported_weights(recipe, caplog):
    spec = build_model_config("debugmodel", num_mtp_layers=0, parallelism=ParallelismConfig())
    quantization = QuantizationExtensionConfig(
        enable_quantized_training=True,
        recipe=recipe,
        enable_fsdp_prequantize=True,
        fsdp_prequantize_fqns=[".attention.wq_a", ".feed_forward.routed_experts.w2"],
    )
    with caplog.at_level(logging.INFO):
        converted = apply_quantization_converter(spec, quantization)
    dense = converted.layers[0].attention.wq_a._torchao_npu_config.weight_config
    assert not hasattr(dense, "fsdp_prequantize")
    assert "skipped=.attention.wq_a reason=unsupported_weight_config" in caplog.text
    if recipe == "mix":
        assert "configured=['.feed_forward.routed_experts.w2']" in caplog.text
    else:
        assert any(r.levelno == logging.WARNING and "no_eligible_scope" in r.getMessage() for r in caplog.records)
        assert "configured=[] enabled_nodes=0" in caplog.text


def test_bert_int8_without_prequantize_scope_keeps_compute_recipe(caplog):
    from torchao_npu.quantization.quant_configs import Int8QuantizeConfig

    from torchtitan_npu.models.bert import model_registry

    spec = model_registry("debugmodel", task="question_answering")
    config = QuantizationExtensionConfig(
        enable_quantized_training=True, recipe="W8A8_INT", enable_fsdp_prequantize=True
    )
    with caplog.at_level(logging.INFO):
        converted = apply_quantization_converter(spec, config)
    weights = [
        node._torchao_npu_config.weight_config
        for _, node, _, _ in converted.traverse(Linear.Config)
        if getattr(node, "_torchao_npu_config", None) is not None
    ]
    assert len(weights) == 4 and all(isinstance(weight, Int8QuantizeConfig) for weight in weights)
    assert "no_eligible_scope" in caplog.text and "configured=[] enabled_nodes=0" in caplog.text


@pytest.mark.parametrize("value", [".attention.wq_a", [None]], ids=["bare-string", "invalid-element"])
def test_malformed_recipe_whitelist_is_rejected(value):
    spec = build_model_config("debugmodel", num_mtp_layers=0, parallelism=ParallelismConfig())
    quantization = _quantization_config(enable_fsdp_prequantize=True, fsdp_prequantize_fqns=value)
    with pytest.raises(ValueError, match="fsdp_prequantize_fqns must be a list of strings"):
        apply_quantization_converter(spec, quantization)


def test_master_switch_off_leaves_policy_inert():
    """Without enable_fsdp_prequantize no whitelist policy is applied at all."""
    spec = build_model_config("debugmodel", num_mtp_layers=0, parallelism=ParallelismConfig())
    quantization = _quantization_config(enable_fsdp_prequantize=False)

    converted = apply_quantization_converter(spec, quantization)

    flags = _collect_flags(converted)
    assert flags and not any(flags.values()), "disabled master switch must keep every weight off pre-quantize"


@pytest.mark.parametrize("num_mtp_layers", [0, 1])
def test_default_whitelist_covers_every_prequantizable_projection(num_mtp_layers):
    """The default whitelist must stay in sync with the recipe's quantized set.

    Every quantized Linear the converter produces on the real debugmodel tree
    matches a default entry -- except the weights that stay off pre-quantize by
    design, the stacked gate/up weight and the MTP projections -- so a renamed
    or removed projection surfaces here (or as a zero-match error) instead of
    silently dropping pre-quantize coverage. With MTP layers the tree also
    carries ``mtp_layers.N.*``.
    Matching the config tree, not a literal copy of the constant, is what keeps
    the whitelist and the recipe in sync.
    """
    spec = build_model_config("debugmodel", num_mtp_layers=num_mtp_layers, parallelism=ParallelismConfig())
    quantization = _quantization_config(enable_fsdp_prequantize=True)
    converted = apply_quantization_converter(spec, quantization)

    defaults = get_model_config(_model_type_for_config(spec)).prequantize_default_fqns
    all_patterns = tuple(pattern for scope in defaults.values() for pattern in scope)
    flags = _collect_flags(converted)
    assert flags, "debugmodel must expose quantized Linear nodes"
    for fqn in flags:
        if fqn.endswith(_OFF_PREQUANTIZE_BY_DEFAULT):
            continue
        assert any(_match_fqn_suffix(fqn, pattern) for pattern in all_patterns), (
            f"quantized weight {fqn!r} matches no default whitelist entry; update the model's prequantize_default_fqns"
        )


def test_mxfp4_communication_keeps_dense_fp8_and_experts_mxfp4():
    spec = build_model_config("debugmodel", num_mtp_layers=0, parallelism=ParallelismConfig())
    config = _quantization_config(
        enable_mxfp4_qat=True,
        enable_fsdp_prequantize=True,
        fsdp_prequantize_dtype="mxfp4",
    )
    converted = apply_quantization_converter(spec, config)
    dense = [
        (fqn, node._torchao_npu_config.weight_config)
        for fqn, node, _, _ in converted.traverse(Linear.Config)
        if getattr(node, "_torchao_npu_config", None) is not None
    ]
    assert dense
    prequantized_dense = [(fqn, weight) for fqn, weight in dense if not fqn.endswith(_STACKED_GATE_UP)]
    assert prequantized_dense
    for _, weight in prequantized_dense:
        assert weight.fsdp_prequantize
        assert weight.fsdp_prequantize_dtype == "fp8"
        assert weight.mxfp4_fake_quantize_config is None
    experts = list(converted.traverse(GroupedLinear.Config))
    assert experts
    for _, node, _, _ in experts:
        weight = node._torchao_npu_config.weight_config
        assert weight.fsdp_prequantize
        assert weight.fsdp_prequantize_dtype == "mxfp4"
        assert weight.mxfp4_fake_quantize_config is not None


def test_mxfp4_communication_config_reaches_only_selected_experts():
    spec = build_model_config("debugmodel", num_mtp_layers=0, parallelism=ParallelismConfig())
    config = _quantization_config(
        enable_mxfp4_qat=True,
        enable_fsdp_prequantize=True,
        fsdp_prequantize_dtype="mxfp4",
        fsdp_prequantize_fqns=[".feed_forward.routed_experts.w13", ".feed_forward.routed_experts.w2"],
    )
    converted = apply_quantization_converter(spec, config)
    experts = list(converted.traverse(GroupedLinear.Config))
    assert experts
    for _, node, _, _ in experts:
        weight = node._torchao_npu_config.weight_config
        assert weight.fsdp_prequantize
        assert weight.fsdp_prequantize_dtype == "mxfp4"
        assert weight.mxfp4_fake_quantize_config is not None
    assert not any(_collect_flags(converted).values())


def test_prequantize_policy_groups_enabled_and_disabled_logs(caplog):
    spec = build_model_config("debugmodel", num_mtp_layers=0, parallelism=ParallelismConfig())
    quantization = _quantization_config(
        enable_fsdp_prequantize=True,
        fsdp_prequantize_fqns=[".attention.wq_a", ".attention.wq_b"],
    )

    with caplog.at_level(logging.DEBUG):
        converted = apply_quantization_converter(spec, quantization)

    all_flags = {
        fqn: node._torchao_npu_config.weight_config.fsdp_prequantize
        for fqn, node, _, _ in converted.traverse(Module.Config, recurse=True)
        if getattr(getattr(node, "_torchao_npu_config", None), "weight_config", None) is not None
        and hasattr(node._torchao_npu_config.weight_config, "fsdp_prequantize")
    }
    enabled_count = sum(1 for enabled in all_flags.values() if enabled)
    disabled_count = sum(1 for enabled in all_flags.values() if not enabled)
    info_policy = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO and "fsdp_prequantize=" in record.getMessage()
    ]
    debug_policy = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG and "fsdp_prequantize=" in record.getMessage()
    ]

    enabled_lines = [msg for msg in info_policy if "fsdp_prequantize=enabled matched=" in msg]
    disabled_lines = [msg for msg in info_policy if "fsdp_prequantize=disabled (not in whitelist)" in msg]
    assert len(enabled_lines) == 1
    assert f"matched={enabled_count}" in enabled_lines[0]
    assert "layers.{0..3}.attention.wq_a" in enabled_lines[0]
    assert "layers.{0..3}.attention.wq_b" in enabled_lines[0]
    # One disabled summary per pre-quantizing converter scope (dense + routed experts).
    assert len(disabled_lines) == 2
    disabled_matched = sum(int(match.group(1)) for msg in disabled_lines if (match := re.search(r"matched=(\d+)", msg)))
    assert disabled_matched == disabled_count
    assert len(debug_policy) == len(all_flags)
    assert any("fsdp_prequantize=enabled (whitelist .attention.wq_a)" in msg for msg in debug_policy)
    assert any("fsdp_prequantize=enabled (whitelist .attention.wq_b)" in msg for msg in debug_policy)


@pytest.mark.parametrize("hmc", [False, True])
def test_v4_fp8_routed_expert_quantization(monkeypatch, hmc):
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig
    from torchtitan.config import apply_overrides

    from torchtitan_npu.override.common.mega_moe import MegaMoeRoutedExperts
    from torchtitan_npu_recipes.tests.models import deepseek_v4

    monkeypatch.setattr("torchtitan_npu.override.common.swiglu_group._ensure_cann_ops_loaded", lambda: None)
    if hmc:
        config = deepseek_v4.deepseek_v4_flash_43layers_16experts_eager_block_fp8_hmc_megamoe()
    else:
        config = deepseek_v4.deepseek_v4_flash_43layers_16experts_eager_fp8()
    quantization = config.extension.quantization
    assert quantization.recipe == "all_block_fp8"
    config.model = apply_quantization_converter(config.model, quantization, override_config=config.override)
    apply_overrides(config.override, config)
    for layer in config.model.layers:
        moe = layer.feed_forward
        for proj in (layer.attention.wq_a, moe.shared_experts.w2):
            weight = proj._torchao_npu_config.weight_config
            assert isinstance(weight, BlockMXQuantizeConfig) and weight.fsdp_prequantize
        experts = moe.routed_experts
        if hmc:
            assert isinstance(experts, MegaMoeRoutedExperts.Config)
            assert experts.precision == "block_fp8" and not experts.use_fx
            assert type(experts.w13) is type(experts.w2) is GroupedLinear.Config
        else:
            for proj in (experts.w13, experts.w2):
                assert isinstance(proj._torchao_npu_config.weight_config, BlockMXQuantizeConfig)


def test_v4_fp8_hmc_megamoe_rejects_mxfp4_qat():
    from torchtitan_npu_recipes.tests.models import deepseek_v4

    config = deepseek_v4.deepseek_v4_flash_43layers_16experts_eager_block_fp8_hmc_megamoe()
    config.extension.quantization.enable_mxfp4_qat = True
    with pytest.raises(ValueError, match="does not support MXFP4 QAT"):
        apply_quantization_converter(config.model, config.extension.quantization, override_config=config.override)
