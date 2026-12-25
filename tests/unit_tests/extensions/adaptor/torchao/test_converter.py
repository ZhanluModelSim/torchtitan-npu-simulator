# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU coverage for converter selection and weight-wrapper dispatch to NPU ops."""

import importlib
import logging
import sys
from copy import deepcopy
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def converter_module():
    # TorchAO-NPU is an optional dependency of the training plugin.
    pytest.importorskip("torchao_npu")
    importlib.import_module("torchtitan_npu")
    return importlib.import_module("torchtitan_npu.extensions.adaptor.torchao.converter")


@pytest.fixture(autouse=True)
def restore_quantized_module_cache(converter_module):
    from torchtitan_npu.extensions.adaptor.torchao.converter import _npu_quantized_module_cache

    original = _npu_quantized_module_cache.copy()
    yield
    _npu_quantized_module_cache.clear()
    _npu_quantized_module_cache.update(original)


@pytest.fixture
def quantization_calls(monkeypatch, converter_module):
    calls = []

    def quantize(module, config, *, filter_fn):
        calls.append((module, config, filter_fn))

    # Patch where the call sites live (generated modules in recipes + the DeepSeek
    # quantized-expert class in configs.deepseek_v4), not the facade, so the patched
    # quantize_ is what NpuQuantized*Module.__init__ resolves.
    for mod in (
        "torchtitan_npu.extensions.adaptor.torchao.recipes",
        "torchtitan_npu.extensions.adaptor.torchao.configs.deepseek_v4",
    ):
        monkeypatch.setattr(importlib.import_module(mod), "quantize_", quantize)
    monkeypatch.setitem(sys.modules, "cann_ops_nn.ops", ModuleType("cann_ops_nn.ops"))
    with torch.random.fork_rng(devices=[]):
        yield calls


@pytest.mark.parametrize("source_kind", ["grouped", "asc"])
def test_quantized_grouped_experts_keep_config_and_skip_reconversion(converter_module, quantization_calls, source_kind):
    from torchtitan_npu.extensions.adaptor.torchao.converter import mxfp8_param_swap

    source_cls = converter_module.GroupedExperts if source_kind == "grouped" else converter_module.AscGroupedExperts
    source = source_cls.Config(dim=2, hidden_dim=4, num_experts=2, swiglu_limit=1.5)
    quant_config = mxfp8_param_swap()
    converter = converter_module.NpuQuantizeConverter.Config(
        base_config=quant_config,
        require_match=False,
        unified_npu_quant_modules=converter_module.UNIFIED_NPU_QUANTIZED_MODULES,
        specific_npu_quant_modules=converter_module.SPECIFIC_NPU_QUANTIZED_MODULES,
    ).build()

    converted = converter.convert(source)

    assert isinstance(converted, converter_module.NpuQuantizedAscGroupedExpertsModule.Config)
    assert (converted.dim, converted.hidden_dim, converted.num_experts, converted.swiglu_limit) == (2, 4, 2, 1.5)
    assert converter.convert(converted) is converted
    swiglu_module = importlib.import_module("torchtitan_npu.override.common.swiglu_group")
    assert swiglu_module.asc(converted) is converted
    experts = converted.build()
    assert len(quantization_calls) == 1
    module, received_config, filter_fn = quantization_calls[0]
    assert module is experts
    assert received_config is quant_config
    assert filter_fn(experts, "")
    assert not filter_fn(torch.nn.Identity(), "child")


def test_quantization_converter_preserves_custom_experts(converter_module, quantization_calls):
    from torchtitan_npu.extensions.adaptor.torchao.converter import mxfp8_param_swap

    class CustomExperts(converter_module.GroupedExperts):
        @dataclass(kw_only=True, slots=True)
        class Config(converter_module.GroupedExperts.Config):
            output_scale: float = 3.0

        def __init__(self, config):
            super().__init__(config)
            self.output_scale = config.output_scale

        def forward(self, x, num_tokens_per_expert, *, routed_scores_R=None):
            return x * self.output_scale

    source = CustomExperts.Config(dim=2, hidden_dim=4, num_experts=2, output_scale=5.0)
    converter = converter_module.NpuQuantizeConverter.Config(
        base_config=mxfp8_param_swap(),
        require_match=False,
        unified_npu_quant_modules=converter_module.UNIFIED_NPU_QUANTIZED_MODULES,
        specific_npu_quant_modules=converter_module.SPECIFIC_NPU_QUANTIZED_MODULES,
    ).build()

    converted = converter.convert(source)

    assert isinstance(converted, CustomExperts.Config)
    assert converted.output_scale == 5.0
    assert converter.convert(converted) is converted
    experts = converted.build()
    assert quantization_calls[0][0] is experts
    torch.testing.assert_close(experts(torch.tensor([[1.0, 2.0]]), torch.tensor([1, 0])), torch.tensor([[5.0, 10.0]]))


def test_quantization_converter_keeps_linear_forward(converter_module, quantization_calls):
    from torchtitan_npu.extensions.adaptor.torchao.converter import mxfp8_param_swap

    source = converter_module.Linear.Config(in_features=2, out_features=2, bias=False)
    quant_config = mxfp8_param_swap()
    converter = converter_module.NpuQuantizeConverter.Config(
        base_config=quant_config,
        require_match=False,
        unified_npu_quant_modules=converter_module.UNIFIED_NPU_QUANTIZED_MODULES,
        specific_npu_quant_modules=converter_module.SPECIFIC_NPU_QUANTIZED_MODULES,
    ).build()

    converted = converter.convert(source)
    assert converter.convert(converted) is converted
    linear = converted.build()

    assert isinstance(linear, converter_module.Linear)
    assert not isinstance(linear, converter_module.NpuQuantizedAscGroupedExpertsModule)
    assert quantization_calls[0][0] is linear
    assert quantization_calls[0][1] is quant_config
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    torch.testing.assert_close(linear(torch.tensor([[2.0, 3.0]])), torch.tensor([[8.0, 18.0]]))


def _v41_attention(pool=(2048, 8)):
    """One layer's own numbers: the five widths, and the pool its selector declares."""
    return SimpleNamespace(
        n_heads=64,
        head_dim=512,
        indexer=SimpleNamespace(
            index_topk=512,
            num_index_heads=32,
            index_head_dim=128,
            inner_indexer=SimpleNamespace(candidate_topk_blocks=pool[0], candidate_block_size=pool[1]),
        ),
    )


@pytest.mark.parametrize(
    ("model_type", "expect_sparse_attention_converter"),
    [("v4", False), ("v41", True)],
)
def test_recipe_converters_select_filters_for_model_type(
    converter_module, model_type, expect_sparse_attention_converter
):
    converters = converter_module._recipe_converters(
        "mix",
        model_type=converter_module.ModelType(model_type),
        enable_sparse_attention_quantization=True,
        enable_mxfp4_qat=False,
        dst_type_max=0.0,
        enable_fsdp_prequantize=False,
        model_compile_enabled=False,
        # The sparse-attention replacement is sized from the stack's single geometry.
        model_config=SimpleNamespace(
            layers=[SimpleNamespace(attention=_v41_attention())],
            candidate_topk_blocks=2048,
            candidate_block_size=8,
        ),
    )

    sparse_attention_converters = [
        converter
        for converter in converters
        if converter.filter_fn is converter_module._DSV41_CONFIG_FILTERS["sparse_attention"]
    ]
    assert bool(sparse_attention_converters) is expect_sparse_attention_converter


def test_qwen35_w4a8_mxfp_recipe_quantizes_only_dense_modules(converter_module):
    converters = converter_module._recipe_converters(
        "W4A8_MXFP",
        model_type=converter_module.ModelType.QWEN3_5,
        enable_mxfp4_qat=False,
        dst_type_max=7.0,
        enable_fsdp_prequantize=False,
        model_compile_enabled=False,
    )

    assert len(converters) == 1
    converter = converters[0]
    param_swap = converter.base_config
    assert isinstance(param_swap.activation_config, converter_module.MXQuantizeConfig)
    assert isinstance(param_swap.weight_config, converter_module.BlockMXQuantizeConfig)
    mxfp4_config = param_swap.weight_config.mxfp4_fake_quantize_config
    assert isinstance(mxfp4_config, converter_module.MXQuantizeConfig)
    assert mxfp4_config.elem_dtype is torch.float4_e2m1fn_x2
    assert mxfp4_config.dst_type_max == 7.0
    assert converter.filter_fn(SimpleNamespace(), "layers.0.attention.wq")
    assert converter.filter_fn(SimpleNamespace(), "layers.0.delta_net.in_proj_q")
    assert converter.filter_fn(SimpleNamespace(), "layers.0.feed_forward.w1")
    assert not converter.filter_fn(SimpleNamespace(), "layers.0.moe.routed_experts.inner_experts")
    assert not converter.filter_fn(SimpleNamespace(), "layers.0.moe.shared_experts.w1")
    assert not converter.filter_fn(SimpleNamespace(), "layers.0.moe.router")
    assert not converter.filter_fn(SimpleNamespace(), "lm_head")


@pytest.mark.parametrize("explicit_selection", [False, True])
def test_qwen35_mixed_recipe_configures_projection_precision(converter_module, explicit_selection):
    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.qwen3_5 import model_registry

    model_spec = model_registry("debugmodel")
    attention_layer = next(i for i, layer in enumerate(model_spec.model.layers) if layer.attention is not None)
    delta_layer = next(i for i, layer in enumerate(model_spec.model.layers) if layer.delta_net is not None)
    quantization = QuantizationExtensionConfig(
        enable_quantized_training=True,
        enable_fsdp_prequantize=True,
        recipe="W4A8_W8A8_MIX",
        w4a8_fqns=[] if explicit_selection else None,
        w8a8_fqns=[f"  ..layers.{attention_layer}.feed_forward.w1  "] if explicit_selection else None,
    )
    converted = converter_module.apply_quantization_converter(
        model_spec, quantization, model_compile_enabled=False
    ).model
    attention = converted.layers[attention_layer]
    delta = converted.layers[delta_layer]

    ffn_weight = attention.feed_forward.w1._torchao_npu_config.weight_config
    assert ffn_weight.fsdp_prequantize and ffn_weight.fsdp_prequantize_dtype == "fp8"
    assert not hasattr(delta.delta_net.in_proj_a, "_torchao_npu_config")
    if explicit_selection:
        assert ffn_weight.mxfp4_fake_quantize_config is None
        assert not hasattr(delta.feed_forward.w1, "_torchao_npu_config")
        assert not hasattr(attention.attention.wq, "_torchao_npu_config")
    else:
        assert ffn_weight.mxfp4_fake_quantize_config.elem_dtype is torch.float4_e2m1fn_x2
        for projection in (attention.attention.wq, delta.delta_net.in_proj_q):
            config = projection._torchao_npu_config.weight_config
            assert config.mxfp4_fake_quantize_config is None
            assert config.fsdp_prequantize and config.fsdp_prequantize_dtype == "fp8"


def test_qwen35_mixed_recipe_normalizes_direct_fqn_selection(converter_module):
    converters = converter_module._recipe_converters(
        "W4A8_W8A8_MIX",
        model_type=converter_module.ModelType.QWEN3_5,
        enable_mxfp4_qat=False,
        dst_type_max=0.0,
        enable_fsdp_prequantize=True,
        model_compile_enabled=False,
        w4a8_fqns=["  ..layers.0.feed_forward.w1  "],
        w8a8_fqns=[],
    )

    (converter,) = converters
    assert converter.filter_fn(SimpleNamespace(), "layers.0.feed_forward.w1")
    assert not converter.filter_fn(SimpleNamespace(), "layers.1.feed_forward.w1")
    assert converter.prequantize_fqns == ("layers.0.feed_forward.w1",)


@pytest.mark.parametrize(
    ("w4a8_fqns", "message"),
    [
        (["feed_forward.w1", "feed_forward.stale"], "matched no quantized projection"),
        (["  ..layers.0.delta_net.in_proj_q  "], "overlapping w4a8_fqns/w8a8_fqns"),
        ([". delta_net.in_proj_q"], "whitespace after a leading dot"),
    ],
)
def test_qwen35_mixed_recipe_rejects_invalid_selection(converter_module, w4a8_fqns, message):
    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.qwen3_5 import model_registry

    with pytest.raises(ValueError, match=message):
        converter_module.apply_quantization_converter(
            model_registry("debugmodel"),
            QuantizationExtensionConfig(
                enable_quantized_training=True, recipe="W4A8_W8A8_MIX", w4a8_fqns=w4a8_fqns
            ),
            model_compile_enabled=False,
        )


def test_qwen35_w8a8_mxfp8_recipe_quantizes_only_dense_modules(converter_module):
    converters = converter_module._recipe_converters(
        "W8A8_MXFP8",
        model_type=converter_module.ModelType.QWEN3_5,
        enable_mxfp4_qat=True,
        dst_type_max=7.0,
        enable_fsdp_prequantize=False,
        model_compile_enabled=False,
    )

    assert len(converters) == 1
    converter = converters[0]
    param_swap = converter.base_config
    assert isinstance(param_swap.activation_config, converter_module.MXQuantizeConfig)
    assert isinstance(param_swap.weight_config, converter_module.BlockMXQuantizeConfig)
    assert param_swap.weight_config.mxfp4_fake_quantize_config is None
    assert converter.filter_fn(SimpleNamespace(), "layers.0.attention.wq")
    assert converter.filter_fn(SimpleNamespace(), "layers.0.delta_net.in_proj_q")
    assert converter.filter_fn(SimpleNamespace(), "layers.0.feed_forward.w1")
    assert not converter.filter_fn(SimpleNamespace(), "layers.0.moe.routed_experts.inner_experts")
    assert not converter.filter_fn(SimpleNamespace(), "layers.0.moe.shared_experts.w1")
    assert not converter.filter_fn(SimpleNamespace(), "layers.0.moe.router")
    assert not converter.filter_fn(SimpleNamespace(), "lm_head")


@pytest.mark.parametrize("recipe", ["W4A8_MXFP", "W8A8_MXFP8"])
@pytest.mark.parametrize(
    "fqn",
    [
        "layers.0.delta_net.in_proj_a",
        "layers.0.delta_net.in_proj_b",
        "vision_encoder.block.attn.wq",
        "vision_encoder.block.attn.wk",
        "vision_encoder.block.attn.wv",
        "vision_encoder.block.attn.proj",
        "vision_encoder.block.mlp.fc1",
        "vision_encoder.block.mlp.fc2",
        "vision_encoder.merger.fc1",
        "vision_encoder.merger.fc2",
    ],
)
def test_qwen35_dense_recipes_exclude_gates_and_vision_encoder(converter_module, recipe, fqn):
    converters = converter_module._recipe_converters(
        recipe,
        model_type=converter_module.ModelType.QWEN3_5,
        enable_mxfp4_qat=False,
        dst_type_max=7.0,
        enable_fsdp_prequantize=True,
        model_compile_enabled=False,
    )

    assert len(converters) == 1
    converter = converters[0]
    assert not converter.filter_fn(SimpleNamespace(), fqn)
    assert ".delta_net.in_proj_q" in converter.prequantize_fqns
    assert not any(fqn.endswith(suffix) for suffix in converter.prequantize_fqns)


@pytest.mark.parametrize("recipe", ["W4A8_MXFP", "W8A8_MXFP8", "W4A8_W8A8_MIX"])
def test_qwen35_dense_prequantize_rejects_mxfp4_payload(converter_module, recipe):
    with pytest.raises(ValueError, match="supports only FP8 FSDP-prequantized dense weights"):
        converter_module._recipe_converters(
            recipe,
            model_type=converter_module.ModelType.QWEN3_5,
            enable_mxfp4_qat=False,
            dst_type_max=7.0,
            enable_fsdp_prequantize=True,
            fsdp_prequantize_dtype="mxfp4",
            model_compile_enabled=False,
        )


@pytest.mark.parametrize("model_type", ["v4", "v41"])
@pytest.mark.parametrize("recipe", ["W4A8_MXFP", "W8A8_MXFP8"])
def test_qwen35_dense_recipes_are_rejected_for_deepseek(converter_module, model_type, recipe):
    with pytest.raises(ValueError, match=rf"recipe for model '{model_type}'.*{recipe}"):
        converter_module._recipe_converters(
            recipe,
            model_type=converter_module.ModelType(model_type),
            enable_mxfp4_qat=False,
            dst_type_max=7.0,
            enable_fsdp_prequantize=False,
            model_compile_enabled=False,
        )


def test_v41_li_quantization_alone_is_refused(converter_module):
    """The quantized selector launches the quantized sparse attention's schedules."""
    with pytest.raises(ValueError, match=r"requires .*enable-sparse-attention-quantization"):
        converter_module._recipe_converters(
            "mix",
            model_type="v41",
            enable_sparse_attention_quantization=False,
            enable_mxfp4_qat=False,
            dst_type_max=0.0,
            enable_fsdp_prequantize=False,
            model_compile_enabled=False,
            li_quantization="mxfp4",
        )


def test_sparse_attention_component_triggers_on_real_v41_filters(converter_module, caplog):
    """On the real V4.1 filter set the sparse_attention component must trigger.

    V4.1 always registers a ``sparse_attention`` filter, so ``should_trigger``
    returns True and never warns. (Passing an empty filter dict -- the only way
    to reach the warning branch -- is not a real V4.1 model state.)
    """
    from torchtitan_npu.extensions.adaptor.torchao.components import instantiate_component_for_model_and_name
    from torchtitan_npu.extensions.adaptor.torchao.recipes import RecipeContext

    component = instantiate_component_for_model_and_name(converter_module.ModelType.DSV4_1, "sparse_attention")
    ctx = RecipeContext(
        model_type=converter_module.ModelType.DSV4_1,
        model_compile_enabled=False,
        enable_sparse_attention_quantization=True,
        fsdp_prequantize_dtype="fp8",
    )

    with caplog.at_level(logging.WARNING):
        triggered = component.should_trigger(converter_module._DSV41_CONFIG_FILTERS, ctx)

    assert triggered is True
    assert "has no sparse_attention filter" not in caplog.text


def test_v4_kv_norm_fake_quant_traces_with_dynamic_sequence():
    from torchao_npu.quantization.quant_configs import MXQuantizeConfig
    from torchtitan.models.common import RMSNorm

    from torchtitan_npu.extensions.adaptor.torchao.components.deepseek_v4 import FakeQuantizedNormFactory

    norm = FakeQuantizedNormFactory.Config(
        norm=RMSNorm.Config(normalized_shape=512),
        _fake_quant_config=MXQuantizeConfig(block_size=64),
        head_dim=512,
        nope_head_dim=448,
    ).build()
    graph = torch.export.export(
        norm, (torch.randn(1, 17, 512),), dynamic_shapes=({1: torch.export.Dim("seq", min=2)},), strict=True
    ).graph
    assert any(node.target == torch.ops.torchao_npu.mx_last_dim_fake_quantize.default for node in graph.nodes)


def test_model_type_rejects_unknown_model_spec_name(converter_module):
    with pytest.raises(ValueError, match=r"supports DeepSeek V4, DeepSeek V4\.1 and Qwen3\.5 model specs"):
        converter_module._model_type_for_spec(SimpleNamespace(name="deepseek_v3", model=object()))


def test_model_type_comes_from_model_spec_name(converter_module):
    kinds = {
        "deepseek_v4": converter_module.ModelType.DSV4,
        "deepseek_v4_1": converter_module.ModelType.DSV4_1,
        "qwen3_5": converter_module.ModelType.QWEN3_5,
    }
    for spec_name, expected in kinds.items():
        assert converter_module._model_type_for_spec(SimpleNamespace(name=spec_name, model=object())) is expected


def test_family_configs_are_split_and_registered(converter_module):
    from torchtitan_npu.extensions.adaptor.torchao.components import (
        component_names_for_model,
        instantiate_component_for_model_and_name,
    )
    from torchtitan_npu.extensions.adaptor.torchao.configs import get_model_config

    v4 = get_model_config(converter_module.ModelType.DSV4)
    v41 = get_model_config(converter_module.ModelType.DSV4_1)
    qwen35 = get_model_config(converter_module.ModelType.QWEN3_5)

    # Component ownership now comes from the components registry, not configs.
    assert set(component_names_for_model(converter_module.ModelType.DSV4)) == {
        "lightning_indexer",
        "v4_sparse_attention",
        "kv_norm",
    }
    assert set(component_names_for_model(converter_module.ModelType.DSV4_1)) == {
        "lightning_indexer",
        "compressor",
        "sparse_attention",
    }
    assert component_names_for_model(converter_module.ModelType.QWEN3_5) == ()
    assert tuple(qwen35.recipe_matrix) == ("W4A8_MXFP", "W8A8_MXFP8", "W4A8_W8A8_MIX")
    assert tuple(qwen35.filters) == ("dense_model",)

    # Order is deterministic: component_names_for_model must preserve registration
    # order (a set would randomize across processes and break reproducible
    # converter ordering).
    assert component_names_for_model(converter_module.ModelType.DSV4) == (
        "lightning_indexer",
        "v4_sparse_attention",
        "kv_norm",
    )
    assert component_names_for_model(converter_module.ModelType.DSV4_1) == (
        "lightning_indexer",
        "compressor",
        "sparse_attention",
    )

    # The lightning_indexer suffix differs per family; sparse_attention is V4.1-only.
    assert (
        converter_module._DSV4_CONFIG_FILTERS["lightning_indexer"]
        is not converter_module._DSV41_CONFIG_FILTERS["lightning_indexer"]
    )
    assert "sparse_attention" not in converter_module._DSV4_CONFIG_FILTERS
    assert "sparse_attention" in converter_module._DSV41_CONFIG_FILTERS

    # V4.1 owns its own (distinct) recipe matrix object.
    assert v41.recipe_matrix is not v4.recipe_matrix

    # Per-model components resolve under their feature name for each family.
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.DSV4_1, "sparse_attention")).__name__
        == "DeepSeekV41QuantSparseAttentionComponent"
    )
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.DSV4_1, "compressor")).__name__
        == "DeepSeekV41QuantCompressorComponent"
    )
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.DSV4, "kv_norm")).__name__
        == "KVNormComponent"
    )
    # lightning_indexer is split per model: V4 vs V4.1 have their own class.
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.DSV4, "lightning_indexer")).__name__
        == "DeepSeekV4QuantLightningIndexerComponent"
    )
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.DSV4_1, "lightning_indexer")).__name__
        == "DeepSeekV41QuantLightningIndexerComponent"
    )
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.DSV4, "v4_sparse_attention")).__name__
        == "DeepSeekV4QuantSparseAttentionComponent"
    )


def test_recipe_converters_reject_unknown_model_type(converter_module):
    with pytest.raises(ValueError, match="unsupported quantized model type"):
        converter_module._recipe_converters(
            "mix",
            model_type="v3",  # type: ignore[arg-type]
            enable_mxfp4_qat=False,
            dst_type_max=0.0,
            enable_fsdp_prequantize=False,
            model_compile_enabled=False,
        )


@pytest.mark.parametrize(
    ("model_name", "expected_model_type"),
    [("deepseek_v4", "v4"), ("deepseek_v4_1", "v41"), ("qwen3_5", "qwen3_5")],
)
def test_apply_quantization_converter_passes_model_type(converter_module, monkeypatch, model_name, expected_model_type):
    from torchtitan_npu.config.configs import QuantizationExtensionConfig

    @dataclass(frozen=True)
    class FakeModelSpec:
        name: str
        model: object

    quantization_config = QuantizationExtensionConfig(enable_quantized_training=True, recipe="mix")
    calls = []
    monkeypatch.setattr(converter_module, "_recipe_converters", lambda *args, **kwargs: calls.append(kwargs) or [])
    monkeypatch.setattr(converter_module, "validate_converter_order", lambda converters: None)

    model_spec = FakeModelSpec(name=model_name, model=converter_module.Module.Config())
    converted = converter_module.apply_quantization_converter(
        model_spec,
        quantization_config,
        model_compile_enabled=False,
    )

    assert converted is not model_spec
    assert calls[0]["model_type"] == converter_module.ModelType(expected_model_type)


def test_alltoall_quantization_requires_compute_quantization(converter_module):
    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4 import model_registry

    with pytest.raises(ValueError, match="requires enable_quantized_training=True"):
        converter_module.apply_quantization_converter(
            model_registry("debugmodel", moe_comm_backend="standard"),
            QuantizationExtensionConfig(
                enable_quantized_training=False,
                all_to_all_quant_format="mxfp8",
            ),
            model_compile_enabled=False,
        )


@pytest.mark.parametrize("recipe", ["all_mxfp8", "all_block_fp8", "mix"])
@pytest.mark.parametrize("use_asc_override", [False, True], ids=["plain_standard", "asc_override"])
def test_alltoall_quantization_replaces_standard_dispatcher(converter_module, recipe, use_asc_override):
    from torchtitan.config.override import OverrideConfig, apply_overrides
    from torchtitan.models.common.moe import RoutedExperts

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4 import model_registry
    from torchtitan_npu.override.common.token_dispatcher import AscAllToAllTokenDispatcher

    model_spec = model_registry("debugmodel", moe_comm_backend="standard")
    if use_asc_override:
        apply_overrides(
            OverrideConfig(imports=["torchtitan_npu.override.common.token_dispatcher.asc"]), model_spec.model
        )
    original = []
    for _, config, _, _ in model_spec.model.traverse(RoutedExperts.Config):
        inner_experts = config.inner_experts  # pyrefly: ignore [missing-attribute]
        original.append((type(config)._owner, type(inner_experts)._owner))
    converted = converter_module.apply_quantization_converter(
        model_spec,
        QuantizationExtensionConfig(
            enable_quantized_training=True,
            recipe=recipe,
            all_to_all_quant_format="mxfp8",
        ),
        model_compile_enabled=False,
    )
    routed = list(converted.model.traverse(RoutedExperts.Config))
    assert routed
    for (_, routed_config, _, _), (routed_owner, experts_owner) in zip(routed, original, strict=True):
        dispatcher_cls = type(routed_config.token_dispatcher)._owner
        assert issubclass(dispatcher_cls, AscAllToAllTokenDispatcher)
        assert dispatcher_cls.dispatch is AscAllToAllTokenDispatcher.dispatch
        assert dispatcher_cls.combine is AscAllToAllTokenDispatcher.combine
        assert (
            dispatcher_cls._dispatch_activation_exchange is not AscAllToAllTokenDispatcher._dispatch_activation_exchange
        )
        assert dispatcher_cls._reroute_activation is not AscAllToAllTokenDispatcher._reroute_activation
        assert (
            dispatcher_cls._combine_activation_exchange is not AscAllToAllTokenDispatcher._combine_activation_exchange
        )
        activation_config = routed_config.inner_experts._torchao_npu_config.activation_config
        assert routed_config.token_dispatcher.mxfp8_quant_params == (
            activation_config.block_size,
            activation_config.round_mode,
            activation_config.scale_alg,
            activation_config.dst_type_max,
        )
        routed_owner_after = type(routed_config)._owner
        experts_owner_after = type(routed_config.inner_experts)._owner
        assert routed_owner is not None and routed_owner_after is not None
        assert experts_owner is not None and experts_owner_after is not None
        assert issubclass(routed_owner_after, routed_owner)
        assert issubclass(experts_owner_after, experts_owner)


def test_alltoall_quantization_uses_expert_activation_block_size(converter_module):
    from torchtitan.models.common.moe import RoutedExperts

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4 import model_registry

    model_spec = model_registry("debugmodel", moe_comm_backend="standard")
    converted = converter_module.apply_quantization_converter(
        model_spec,
        QuantizationExtensionConfig(enable_quantized_training=True, recipe="all_block_fp8"),
        model_compile_enabled=False,
    )
    routed = list(converted.model.traverse(RoutedExperts.Config))
    assert routed
    for _, routed_config, _, _ in routed:
        routed_config.inner_experts._torchao_npu_config.activation_config = converter_module.MXQuantizeConfig(
            block_size=64, scale_alg=0
        )

    converter = converter_module.NpuAllToAllQuantizeConverter.Config(model_compile_enabled=False).build()
    converter.convert(converted.model)

    assert all(config.token_dispatcher.mxfp8_quant_params == (64, "rint", 0, 0.0) for _, config, _, _ in routed)


def test_alltoall_quantization_reports_unresolved_scale_algorithm_without_replacing_dispatchers(converter_module):
    from torchtitan.models.common.moe import RoutedExperts

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4 import model_registry

    model_spec = converter_module.apply_quantization_converter(
        model_registry("debugmodel", moe_comm_backend="standard"),
        QuantizationExtensionConfig(enable_quantized_training=True, recipe="all_block_fp8"),
        model_compile_enabled=False,
    )
    routed = list(model_spec.model.traverse(RoutedExperts.Config))
    assert len(routed) > 1
    original_dispatchers = [config.token_dispatcher for _, config, _, _ in routed]
    fqn, last_config, _, _ = routed[-1]
    # The recipe shares its parameter-swap config across layers.
    last_expert_quant_config = deepcopy(last_config.inner_experts._torchao_npu_config)
    last_expert_quant_config.activation_config.scale_alg = None
    last_config.inner_experts._torchao_npu_config = last_expert_quant_config
    converter = converter_module.NpuAllToAllQuantizeConverter.Config(model_compile_enabled=False).build()

    with pytest.raises(ValueError, match=r"inner_experts: .*scale_alg") as error:
        converter.convert(model_spec.model)

    assert f"model_spec.model.{fqn}.inner_experts" in str(error.value)
    assert all(
        config.token_dispatcher is original
        for (_, config, _, _), original in zip(routed, original_dispatchers, strict=True)
    )


@pytest.mark.parametrize(
    ("override_name", "override_first", "comm_format", "recipe"),
    [
        (None, False, "mxfp8", "all_mxfp8"),
        ("asc_deepep", False, "mxfp8", "all_mxfp8"),
        ("asc_moonep", False, "mxfp8", "all_block_fp8"),
        ("asc_moonep", True, "mxfp8", "all_block_fp8"),
        ("asc_moonep", False, None, "all_block_fp8"),
        ("asc_moonep", False, "mxfp8", "all_mxfp8"),
    ],
    ids=[
        "deepep",
        "deepep-late-override",
        "moonep-late-override",
        "moonep-early-override",
        "moonep-block-bf16-tokens",
        "moonep-mx-mxfp8-tokens",
    ],
)
def test_alltoall_quantization_preserves_deepep_backend(
    override_name, override_first, comm_format, recipe, converter_module, monkeypatch
):
    # The CPU test converts configs without building CANN kernels.
    monkeypatch.setitem(sys.modules, "cann_ops_nn", ModuleType("cann_ops_nn"))
    monkeypatch.setitem(sys.modules, "cann_ops_nn.ops", ModuleType("cann_ops_nn.ops"))
    cann = sys.modules["cann_ops_transformer"]
    monkeypatch.setattr(cann, "ElasticBuffer", object, raising=False)
    monkeypatch.setattr(cann, "EPHandle", object, raising=False)
    from torchtitan.config.override import OverrideConfig, apply_overrides
    from torchtitan.models.common.moe import RoutedExperts

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.extensions.adaptor.torchao import deepep_token_dispatcher, moonep_token_dispatcher
    from torchtitan_npu.models.deepseek_v4 import model_registry
    from torchtitan_npu.override.common.token_dispatcher import AscDeepEPTokenDispatcher, AscMoonEPTokenDispatcher

    monkeypatch.setattr(deepep_token_dispatcher, "_dispatcher_cache", {})
    monkeypatch.setattr(moonep_token_dispatcher, "_dispatcher_cache", {})
    model_spec = model_registry("debugmodel", moe_comm_backend="deepep")
    for _, routed_config, _, _ in model_spec.model.traverse(RoutedExperts.Config):
        routed_config.token_dispatcher.absorb_router_scores = True
        routed_config.token_dispatcher.expert_hidden_dim = 256
    override_config = OverrideConfig(
        imports=[f"torchtitan_npu.override.common.token_dispatcher.{override_name}"] if override_name else []
    )
    if comm_format is None:

        def unexpected_alltoall_converter(*args, **kwargs):
            pytest.fail("BF16 communication must skip the all-to-all quantization converter")

        monkeypatch.setattr(converter_module.NpuAllToAllQuantizeConverter, "Config", unexpected_alltoall_converter)
    if override_first:
        apply_overrides(override_config, model_spec.model)
    converted = converter_module.apply_quantization_converter(
        model_spec,
        QuantizationExtensionConfig(
            enable_quantized_training=True,
            recipe=recipe,
            all_to_all_quant_format=comm_format,
        ),
        model_compile_enabled=False,
        override_config=None if override_first else override_config,
    )
    if override_name and not override_first:
        # Match Trainer's order: converter first, explicit overrides before build.
        apply_overrides(override_config, converted.model)
    routed = list(converted.model.traverse(RoutedExperts.Config))
    assert routed
    parent_cls = AscMoonEPTokenDispatcher if override_name == "asc_moonep" else AscDeepEPTokenDispatcher
    for _, config, _, _ in routed:
        token_dispatcher = config.token_dispatcher  # pyrefly: ignore [missing-attribute]
        dispatcher_cls = type(token_dispatcher)._owner
        if comm_format is None:
            assert dispatcher_cls is parent_cls
            assert not hasattr(token_dispatcher, "mxfp8_quant_params")
            continue
        if parent_cls is AscMoonEPTokenDispatcher:
            assert dispatcher_cls is moonep_token_dispatcher.get_mxfp8_moonep_dispatcher_cls(parent_cls)
            assert dispatcher_cls is moonep_token_dispatcher.get_mxfp8_moonep_dispatcher_cls(dispatcher_cls)
        else:
            assert dispatcher_cls is deepep_token_dispatcher.get_mxfp8_deepep_dispatcher_cls(parent_cls)
        assert type(token_dispatcher) is dispatcher_cls.Config
        assert token_dispatcher.mxfp8_quant_params[0] == 32
        assert token_dispatcher.absorb_router_scores is True
        assert token_dispatcher.expert_hidden_dim == 256
        if parent_cls is AscMoonEPTokenDispatcher:
            assert dispatcher_cls._dispatch_planned_tokens is not parent_cls._dispatch_planned_tokens
        else:
            assert dispatcher_cls._dispatch_activation_exchange is not parent_cls._dispatch_activation_exchange
        assert dispatcher_cls._combine_activation_exchange is not parent_cls._combine_activation_exchange

    if parent_cls is AscMoonEPTokenDispatcher:
        with torch.device("meta"):
            routed_module = routed[0][1].build()
        expected_dtype = torch.bfloat16 if comm_format is None else torch.float8_e4m3fn
        assert routed_module.token_dispatcher._weight_dtype == expected_dtype


def test_deepep_accepts_weight_layout_rejected_only_by_moonep(converter_module):
    from torchtitan.models.common.moe import RoutedExperts

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4 import model_registry
    from torchtitan_npu.override.common.token_dispatcher import AscDeepEPTokenDispatcher

    spec = converter_module.apply_quantization_converter(
        model_registry("debugmodel", moe_comm_backend="deepep"),
        QuantizationExtensionConfig(enable_quantized_training=True, recipe="all_block_fp8"),
        model_compile_enabled=False,
    )
    routed = next(iter(spec.model.traverse(RoutedExperts.Config)))[1]
    expert_quant_config = deepcopy(routed.inner_experts._torchao_npu_config)
    expert_quant_config.weight_config.block_size = 64
    routed.inner_experts._torchao_npu_config = expert_quant_config
    converter_module.NpuAllToAllQuantizeConverter.Config(model_compile_enabled=False).build().convert(spec.model)

    config = routed.token_dispatcher
    assert issubclass(type(config)._owner, AscDeepEPTokenDispatcher)
    assert config.mxfp8_quant_params[0] == 32
    moonep_converter = converter_module.NpuAllToAllQuantizeConverter.Config(
        model_compile_enabled=False, use_moonep=True
    ).build()
    with pytest.raises(ValueError, match=r"MoonEP requires.*block_size=32"):
        moonep_converter.convert(spec.model)


def test_moonep_quantization_rejects_standard_dispatcher(converter_module):
    from torchtitan_npu.models.deepseek_v4 import model_registry

    spec = model_registry("debugmodel", moe_comm_backend="standard")
    converter = converter_module.NpuAllToAllQuantizeConverter.Config(
        model_compile_enabled=False, use_moonep=True
    ).build()
    with pytest.raises(ValueError, match=r"requires a DeepEPTokenDispatcher.Config"):
        converter.convert(spec.model)


@pytest.mark.parametrize("quant_format", ["mx", "block_mx"])
def test_quantized_experts_preserve_wrappers_through_forward(monkeypatch, converter_module, quant_format):
    from torchtitan_npu.extensions.adaptor.torchao.converter import block_fp8_param_swap, mxfp8_param_swap

    wrapper_module = importlib.import_module(f"torchao_npu.wrapper_tensors.{quant_format}_wrapper_tensor")
    if quant_format == "mx":
        quant_config = mxfp8_param_swap()
        wrapper_cls = wrapper_module.MXTrainingWeightWrapperTensor
    else:
        quant_config = block_fp8_param_swap()
        wrapper_cls = wrapper_module.BlockMXTrainingWeightWrapperTensor
    monkeypatch.setitem(sys.modules, "cann_ops_nn.ops", ModuleType("cann_ops_nn.ops"))
    source = converter_module.GroupedExperts.Config(dim=32, hidden_dim=32, num_experts=2)
    converter = converter_module.NpuQuantizeConverter.Config(
        base_config=quant_config,
        unified_npu_quant_modules=converter_module.UNIFIED_NPU_QUANTIZED_MODULES,
        specific_npu_quant_modules=converter_module.SPECIFIC_NPU_QUANTIZED_MODULES,
    ).build()

    # Keep real quantize_, parameter wrappers, casts and torch._grouped_mm
    # dispatch. Replace only the NPU grouped-matmul and SwiGLU boundaries.
    with torch.random.fork_rng(devices=[]):
        experts = converter.convert(source).build()
    for weight in (experts.w1_EFD, experts.w3_EFD, experts.w2_EDF):
        assert isinstance(weight, wrapper_cls)
        assert isinstance(weight.bfloat16().transpose(-2, -1), wrapper_cls)

    matmul_calls = []

    def quantized_grouped_mm(x, weight, offsets, activation_config, weight_config):
        matmul_calls.append((offsets, activation_config, weight_config))
        return torch.cat((x[:1] @ weight[0], x[1:] @ weight[1]))

    monkeypatch.setattr(wrapper_module, f"to_{quant_format}_then_grouped_mm", quantized_grouped_mm)
    swiglu_calls = []

    def swiglu(x, *, weight, group_index, clamp_limit):
        swiglu_calls.append((x, weight, group_index, clamp_limit))
        # This fixed boundary contract isolates dispatch from CANN numerics.
        return (x[..., :32].float() * weight.reshape(-1, 1)).to(x.dtype)

    monkeypatch.setattr(torch.ops, "cann_ops_nn", SimpleNamespace(swiglu_group=SimpleNamespace(default=swiglu)))
    ascendc = importlib.import_module("torchtitan_npu.override.common.swiglu_group.ascendc")
    monkeypatch.setattr(ascendc, "get_spmd_backend", lambda: "torch")
    with torch.no_grad():
        identity = torch.eye(32)
        experts.w1_EFD.copy_(torch.stack((identity, identity * 2)))
        experts.w3_EFD.copy_(torch.stack((identity * 0.5, identity * 1.5)))
        experts.w2_EDF.copy_(torch.stack((identity * 3, identity * 4)))
    scores = torch.tensor([0.25, 0.5, 0.75])

    output = experts(torch.full((3, 32), 0.25), torch.tensor([1, 2]), routed_scores_R=scores)

    torch.testing.assert_close(output, torch.tensor([[0.1875], [1.0], [1.5]]).expand(3, 32))
    assert len(matmul_calls) == 3
    for offsets, activation_config, weight_config in matmul_calls:
        torch.testing.assert_close(offsets, torch.tensor([1, 3], dtype=torch.int32))
        assert activation_config is quant_config.activation_config
        assert weight_config is quant_config.weight_config
    assert len(swiglu_calls) == 1
    packed, weight, group_index, clamp_limit = swiglu_calls[0]
    torch.testing.assert_close(packed[:, :32], torch.tensor([[0.25], [0.5], [0.5]], dtype=torch.bfloat16).expand(3, 32))
    torch.testing.assert_close(
        packed[:, 32:], torch.tensor([[0.125], [0.375], [0.375]], dtype=torch.bfloat16).expand(3, 32)
    )
    torch.testing.assert_close(weight, scores)
    assert group_index is None
    assert clamp_limit == -1.0


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_v41_recipe_couples_source_compressor_and_sparse_attention(converter_module, enabled):
    from torchao_npu.configs import DeepSeekV41QuantCompressorConfig, DeepSeekV41QuantSparseAttentionConfig

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4_1 import model_registry

    # The released geometry (512-wide KV, 2048x8 pool): the quantized kernels are built for it.
    spec = model_registry("deepseek_v4_1_stripped")
    converted = converter_module.apply_quantization_converter(
        spec,
        QuantizationExtensionConfig(
            enable_quantized_training=True,
            enable_sparse_attention_quantization=enabled,
            recipe="all_mxfp8",
        ),
        model_compile_enabled=False,
    )

    for layer in converted.model.layers:
        compressor = layer.attention.compressor
        compressor_quant = getattr(compressor, "_torchao_npu_config", None)
        attention_quant = getattr(layer.attention.inner_attention, "_torchao_npu_config", None)
        if enabled and compressor.is_source:
            assert isinstance(compressor_quant, DeepSeekV41QuantCompressorConfig)
            assert compressor_quant.group_size == 16
            assert type(compressor)._owner.__name__ == "NpuQuantizedCompressor"
        else:
            assert compressor_quant is None
        assert isinstance(attention_quant, DeepSeekV41QuantSparseAttentionConfig) is enabled


def _source_compressor_layer(spec, ratio):
    return next(
        i
        for i, layer in enumerate(spec.model.layers)
        if layer.attention.compressor.is_source and layer.attention.compressor.compress_ratio == ratio
    )


def _build_cpu_compressor(config):
    module = config.build()
    module.init_states(buffer_device=torch.device("cpu"))
    return module.to(dtype=torch.bfloat16)


def _capture_compressor_encoding(monkeypatch, width):
    captured = []

    def encode(cache, rows, slots, **kwargs):
        captured.append(rows.detach().clone())
        assert kwargs["quant_group_size"] == 16
        assert kwargs["quant_mode"] == "nope_rope_fp4_bf16"
        cache[:, : width // 2] = 0x21
        scales = torch.full((rows.shape[0], width // 16), 0.5, dtype=torch.bfloat16)
        cache[:, width // 2 : width // 2 + 2 * (width // 16)] = scales.view(torch.uint8)

    monkeypatch.setattr(
        torch.ops.cann_ops_transformer,
        "kv_compress_epilog",
        SimpleNamespace(default=encode),
        raising=False,
    )
    return captured


@pytest.mark.parametrize("li_enabled, sparse_enabled", [(False, False), (False, True), (True, True)])
def test_v41_teacher_pair_survives_each_supported_switch_combination(
    converter_module,
    li_enabled,
    sparse_enabled,
):
    """Every combination a V4.1 recipe may state keeps both sides of the teacher edge intact.

    ``li_enabled`` without the sparse-attention switch is not among them: the quantized selector
    launches the quantized attention's schedules, so the converter refuses that pairing outright.
    """
    from torchao_npu.configs import DeepSeekV41QuantLightningIndexerConfig, DeepSeekV41QuantSparseAttentionConfig
    from torchtitan.config.override import OverrideConfig, apply_overrides

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4_1 import model_registry

    converted = converter_module.apply_quantization_converter(
        model_registry("deepseek_v4_1_stripped"),
        QuantizationExtensionConfig(
            enable_quantized_training=True,
            enable_sparse_attention_quantization=sparse_enabled,
            li_quantization="mxfp4" if li_enabled else None,
            recipe="all_mxfp8",
        ),
        model_compile_enabled=False,
    )
    apply_overrides(
        OverrideConfig(
            imports=[
                "torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc",
                "torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc",
            ]
        ),
        converted.model,
    )

    for layer in converted.model.layers:
        selector = layer.attention.indexer.inner_indexer
        inner_attention = layer.attention.inner_attention
        selector_quant = getattr(selector, "_torchao_npu_config", None)
        attention_quant = getattr(inner_attention, "_torchao_npu_config", None)

        assert isinstance(selector_quant, DeepSeekV41QuantLightningIndexerConfig) is li_enabled
        assert isinstance(attention_quant, DeepSeekV41QuantSparseAttentionConfig) is sparse_enabled


@pytest.mark.parametrize("li_quantization", ["mxfp8", "fp8", "hif8"])
def test_v41_recipe_rejects_non_mxfp4_lightning_indexer(converter_module, li_quantization):
    with pytest.raises(ValueError, match="supports only li_quantization='mxfp4'"):
        converter_module._recipe_converters(
            "mix",
            model_type=converter_module.ModelType.DSV4_1,
            enable_sparse_attention_quantization=True,
            enable_mxfp4_qat=False,
            dst_type_max=0.0,
            enable_fsdp_prequantize=False,
            model_compile_enabled=False,
            li_quantization=li_quantization,
        )


@pytest.mark.parametrize("pool", [(4, 8), (2048, 16), (2048, -1)])
def test_v41_quantized_selector_rejects_a_pool_the_candidate_kernel_is_not_built_for(converter_module, pool):
    """Only the released pool, or none: ``quant_lightning_indexer.candidate`` accepts no other pair."""
    model_config = SimpleNamespace(
        layers=[SimpleNamespace(attention=_v41_attention(pool))],
        candidate_topk_blocks=pool[0],
        candidate_block_size=pool[1],
    )

    with pytest.raises(ValueError, match="candidate pool must be one of"):
        converter_module._recipe_converters(
            "mix",
            model_type=converter_module.ModelType.DSV4_1,
            enable_sparse_attention_quantization=True,
            enable_mxfp4_qat=False,
            dst_type_max=0.0,
            enable_fsdp_prequantize=False,
            model_compile_enabled=False,
            model_config=model_config,
        )


def test_v41_debug_flavor_is_refused_by_the_quantized_sparse_attention(converter_module):
    """The debug flavor's 4-block pool cannot run the quantized selector, and is refused up front."""
    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4_1 import model_registry

    with pytest.raises(ValueError, match=r"candidate pool must be one of .*got \(4, 8\)"):
        converter_module.apply_quantization_converter(
            model_registry("deepseek_v4_1_debugmodel"),
            QuantizationExtensionConfig(
                enable_quantized_training=True,
                enable_sparse_attention_quantization=True,
                recipe="all_mxfp8",
            ),
            model_compile_enabled=False,
        )


@pytest.mark.parametrize("ratio", [1, 2], ids=["full-resolution", "compressed"])
def test_converted_v41_compressor_quantizes_post_rope_and_preserves_gradients(converter_module, monkeypatch, ratio):
    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4_1 import model_registry

    # A released-geometry flavor: each source compressor has the reusing layer right after it, and
    # its 512-wide KV is what kv_compress_epilog encodes.
    reference_spec = model_registry("deepseek_v4_1_flash_text")
    converted = converter_module.apply_quantization_converter(
        model_registry("deepseek_v4_1_flash_text"),
        QuantizationExtensionConfig(
            enable_quantized_training=True,
            enable_sparse_attention_quantization=True,
            recipe="all_mxfp8",
        ),
        model_compile_enabled=False,
    )
    from torchtitan_npu.models.deepseek_v4.context_parallel import ContextParallelCompressor41, ContextParallelConverter
    from torchtitan_npu.models.deepseek_v4_1.sharding import set_deepseek_v4_1_sharding_config

    set_deepseek_v4_1_sharding_config(converted.model, enable_sp=False, enable_ep=False)
    ContextParallelConverter.Config().build().convert(converted.model)
    layer_id = _source_compressor_layer(reference_spec, ratio)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        reference = _build_cpu_compressor(reference_spec.model.layers[layer_id].attention.compressor)
        quantized = _build_cpu_compressor(converted.model.layers[layer_id].attention.compressor)
    assert isinstance(quantized, ContextParallelCompressor41)
    quantized.load_state_dict(reference.state_dict())
    d = reference_spec.model.layers[layer_id].attention.compressor.wkv.out_features
    captured = _capture_compressor_encoding(monkeypatch, d)
    dim = reference_spec.model.dim
    x_ref = torch.linspace(-1, 1, 4 * dim, dtype=torch.bfloat16).reshape(1, 4, dim).requires_grad_()
    x_quant = x_ref.detach().clone().requires_grad_()
    positions = torch.arange(4).unsqueeze(0)

    expected_kv, expected_latent = reference(x_ref, positions)
    actual_kv, actual_latent = quantized(x_quant, positions)

    assert len(captured) == 1
    assert torch.equal(captured[0], expected_kv.detach().reshape(-1, d))
    assert torch.equal(actual_latent, expected_latent)
    expected_qdq = torch.tensor([0.25, 0.5], dtype=actual_kv.dtype).repeat(actual_kv.numel() // 2).reshape_as(actual_kv)
    assert torch.equal(actual_kv, expected_qdq)
    assert actual_kv.dtype == expected_kv.dtype
    reuser = converted.model.layers[layer_id + 1].attention.compressor.build()
    shared, latent = reuser(x_quant, positions, actual_kv)
    assert shared is actual_kv
    assert latent is None
    assert len(captured) == 1

    kv_grad = torch.linspace(-0.5, 0.5, actual_kv.numel()).reshape_as(actual_kv)
    latent_grad = torch.linspace(0.25, 0.75, actual_latent.numel()).reshape_as(actual_latent)
    ((expected_kv.float() * kv_grad).sum() + (expected_latent.float() * latent_grad).sum()).backward()
    ((actual_kv.float() * kv_grad).sum() + (actual_latent.float() * latent_grad).sum()).backward()
    torch.testing.assert_close(x_quant.grad, x_ref.grad, rtol=0, atol=0)
    for (_, parameter), (_, reference_parameter) in zip(
        quantized.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad, reference_parameter.grad, rtol=0, atol=0)


def test_v4_quantized_indexer_adapter_preserves_backward_record_and_frames(converter_module):
    from torchao_npu.quantized_modules.deepseek_v4.attention_metadata import QuantV4Metadata

    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata
    from torchtitan_npu.override.deepseek_v4.asc_metadata import (
        AicpuGeometry,
        AicpuMetadata,
        AscLightningIndexerMetadata,
        AscSparseAttentionMetadata,
    )

    positions = torch.arange(8).unsqueeze(0)
    row = DeepSeekV4Metadata.from_positions(positions, 4)
    forward_record = torch.tensor([7], dtype=torch.int32)
    backward_record = torch.tensor([9], dtype=torch.int32)
    metadata = QuantV4Metadata(
        ratio=row.ratio,
        cu_seqlens=row.cu_seqlens,
        position_k=row.position_k,
        q=row.q,
        swa_k=row.swa_k,
        cmp_k=row.cmp_k,
        xchg=row.xchg,
        aicpu_metadata=AicpuMetadata(
            geometry=AicpuGeometry(
                num_heads=2, head_dim=8, window_size=8, index_topk=4, index_num_heads=2, index_head_dim=4
            ),
            sparse_attn=AscSparseAttentionMetadata(),
            lightning_indexer=AscLightningIndexerMetadata(fwd=forward_record, bwd=backward_record),
        ),
        quant_mode=1,
    )
    query = torch.zeros(1, 8, 2, 4, dtype=torch.bfloat16)
    key = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
    weights = torch.zeros(1, 8, 2, dtype=torch.bfloat16)

    inputs = converter_module._prepare_quant_lightning_indexer_inputs(
        SimpleNamespace(index_topk=4), query, key, weights, metadata
    )

    assert inputs.query.shape == (8, 2, 4)
    assert inputs.key.shape == (2, 1, 4)
    assert inputs.weights.shape == (8, 2) and inputs.weights.dtype == torch.float32
    assert inputs.metadata is forward_record and inputs.backward_metadata is backward_record
    assert inputs.seqused_q is metadata.q.seqused
    assert inputs.seqused_k is metadata.cmp_k.seqused
    assert inputs.cu_seqlens_q is row.q.cu_seqlens
    assert inputs.cu_seqlens_k is row.cmp_k.cu_seqlens
    assert inputs.cmp_residual_k is row.cmp_k.residual


def test_apply_quantization_converter_groups_converter_logs_across_layers(converter_module, caplog):
    from torchtitan.models.common.moe import RoutedExperts

    from torchtitan_npu.config.configs import KVNormQuantizationConfig, QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4 import model_registry

    spec = model_registry("debugmodel", moe_comm_backend="standard", num_mtp_layers=0)
    num_layers = len(spec.model.layers)
    num_routed = len(list(spec.model.traverse(RoutedExperts.Config)))
    assert num_layers == 4 and num_routed > 1

    with caplog.at_level(logging.DEBUG):
        converter_module.apply_quantization_converter(
            spec,
            QuantizationExtensionConfig(
                enable_quantized_training=True,
                recipe="all_mxfp8",
                all_to_all_quant_format="mxfp8",
                kv_norm_quantization=KVNormQuantizationConfig(
                    format="mxfp8",
                    block_size=64,
                    fqns=[".attention.kv_norm", ".attention.compressor.norm"],
                ),
            ),
            model_compile_enabled=False,
        )

    info_converter = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO and record.getMessage().startswith("[Converter] ")
    ]
    debug_converter = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG and record.getMessage().startswith("[Converter] ")
    ]

    assert info_converter
    assert all(" matched=" in msg and " fqns=[" in msg for msg in info_converter)
    assert len(info_converter) < len(debug_converter)
    assert any(
        "NpuQuantizeConverter:" in msg and "model_spec.model.layers.{0..3}.attention.wq_a" in msg
        for msg in info_converter
    )
    assert any(
        "KVNormFakeQuantConverter:" in msg
        and "model_spec.model.layers.{0..3}.attention.kv_norm" in msg
        and "model_spec.model.layers.{2,3}.attention.compressor.norm" in msg
        for msg in info_converter
    )
    assert any("NpuAllToAllQuantizeConverter:" in msg and f"matched={num_routed}" in msg for msg in info_converter)
    assert any("model_spec.model.layers.0.attention.wq_a " in msg for msg in debug_converter)


@pytest.mark.parametrize("recipe", ["all_mxfp8", "all_hif8", "mix", "all_block_fp8"])
def test_v4_mtp_projections_join_the_dense_quantization_scope(converter_module, recipe):
    """``e_proj``/``h_proj`` are MTP-specific: only ``_MTP_PROJECTIONS`` brings them under the dense filter.

    The MTP block's attention and shared experts are already covered by the backbone suffixes;
    the two projections must end up with the same quantized wrapper and swap config as them.
    """
    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4 import model_registry

    converted = converter_module.apply_quantization_converter(
        model_registry("debugmodel", num_mtp_layers=1),
        QuantizationExtensionConfig(enable_quantized_training=True, recipe=recipe),
        model_compile_enabled=False,
    )
    nodes = {fqn: node for fqn, node, _, _ in converted.model.traverse(converter_module.Linear.Config)}

    backbone = nodes["layers.0.attention.wq_a"]
    assert getattr(backbone, "_torchao_npu_config", None) is not None, recipe
    for fqn in ("mtp_layers.0.e_proj", "mtp_layers.0.h_proj"):
        assert fqn in nodes, f"{recipe}: {fqn} missing from the debugmodel"
        assert type(nodes[fqn]) is type(backbone), f"{recipe}: {fqn} was not replaced by the quantized wrapper"
        assert type(nodes[fqn]._torchao_npu_config.weight_config) is type(backbone._torchao_npu_config.weight_config), (
            f"{recipe}: {fqn} does not share the dense scope's weight quantization"
        )


def test_selective_ac_save_op_hooks_deduplicate_repeated_logs(converter_module, monkeypatch, caplog):
    from torchtitan.distributed import activation_checkpoint as ac

    from torchtitan_npu.extensions.adaptor.torchao import param_swaps

    monkeypatch.setattr(ac, "_get_default_save_ops", lambda: set())
    monkeypatch.setattr(converter_module, "_AC_BLOCK_OPS_PATCHED", [False])
    monkeypatch.setattr(param_swaps, "_AC_QUANT_CODES_PATCHED", [False])

    resolved_ops: dict[str, object] = {
        "npu.npu_moe_token_permute.default": object(),
        "torchtitan_npu.npu_moe_re_routing.default": object(),
        "torchtitan_npu.npu_moe_token_unpermute.default": object(),
        "cann_ops_transformer.sparse_flash_mla.default": object(),
    }
    monkeypatch.setattr(param_swaps, "_resolve_torch_op", lambda path: resolved_ops.get(path))

    converter_module._save_block_ops_under_selective_ac(2)
    param_swaps._save_quant_codes_under_selective_ac(True)

    with caplog.at_level(logging.INFO):
        for _ in range(4):
            ac._get_default_save_ops()
        resolved_ops["cann_ops_transformer.lightning_indexer.default"] = object()
        ac._get_default_save_ops()

    block_logs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("save_block_ops_level=2:")]
    hif8_logs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("enable_save_quant_codes:")]
    assert len(block_logs) == 2
    assert "not registered: cann_ops_transformer.lightning_indexer.default" in block_logs[0]
    assert "not registered:" not in block_logs[1]
    assert len(hif8_logs) == 1


def test_selective_ac_save_block_ops_mhc_level_tracks_fused_mhc_pre(converter_module, monkeypatch):
    """The mHC level must save the ops the mHC forward actually dispatches.

    The unified AscHcPre forward runs ``cann_ops_transformer.mhc_pre_sinkhorn``
    on both A3 and A5, so that op has to be on the mHC save list while the
    now caller-less split-only ``npu.npu_mhc_pre`` must not be.
    """
    from torchtitan.distributed import activation_checkpoint as ac

    from torchtitan_npu.extensions.adaptor.torchao import param_swaps

    monkeypatch.setattr(ac, "_get_default_save_ops", lambda: set())
    monkeypatch.setattr(converter_module, "_AC_BLOCK_OPS_PATCHED", [False])

    resolved_ops: dict[str, object] = {
        "cann_ops_transformer.mhc_pre_sinkhorn.default": object(),
        "cann_ops_transformer.mhc_post.default": object(),
        "npu.npu_mhc_sinkhorn.default": object(),
    }
    requested: list[str] = []

    def _fake_resolve(path):
        requested.append(path)
        return resolved_ops.get(path)

    monkeypatch.setattr(param_swaps, "_resolve_torch_op", _fake_resolve)

    converter_module._save_block_ops_under_selective_ac(3)
    ops = ac._get_default_save_ops()

    assert "cann_ops_transformer.mhc_pre_sinkhorn.default" in requested
    assert "npu.npu_mhc_pre.default" not in requested
    assert set(ops) == set(resolved_ops.values())
