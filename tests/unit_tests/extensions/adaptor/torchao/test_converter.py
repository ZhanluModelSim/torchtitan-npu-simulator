# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU coverage for converter selection and weight-wrapper dispatch to NPU ops."""

import importlib
import logging
import re
import sys
from dataclasses import dataclass, replace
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
    monkeypatch.setattr(
        importlib.import_module("torchtitan_npu.extensions.adaptor.torchao.recipes"), "quantize_", quantize
    )
    monkeypatch.setitem(sys.modules, "cann_ops_nn.ops", ModuleType("cann_ops_nn.ops"))
    with torch.random.fork_rng(devices=[]):
        yield calls


def test_quantized_grouped_projection_keeps_fused_axis_and_skips_reconversion(converter_module, quantization_calls):
    from torchtitan_npu.extensions.adaptor.torchao.converter import mxfp8_param_swap

    source = converter_module.GroupedLinear.Config(group_size=2, in_features=2, out_features=4, num_linears=2)
    quant_config = mxfp8_param_swap()
    converter = converter_module.NpuQuantizeConverter.Config(
        base_config=quant_config,
        require_match=False,
        unified_npu_quant_modules=converter_module.UNIFIED_NPU_QUANTIZED_MODULES,
        specific_npu_quant_modules=converter_module.SPECIFIC_NPU_QUANTIZED_MODULES,
    ).build()

    converted = converter.convert(source)

    assert isinstance(converted, converter_module.GroupedLinear.Config)
    assert (converted.group_size, converted.in_features, converted.out_features, converted.num_linears) == (2, 2, 4, 2)
    assert converter.convert(converted) is converted
    projection = converted.build()
    assert projection.weight.shape == (2, 2, 4, 2)
    assert len(quantization_calls) == 1
    module, received_config, filter_fn = quantization_calls[0]
    assert module is projection
    assert received_config is quant_config
    assert filter_fn(projection, "")
    assert not filter_fn(torch.nn.Identity(), "child")


def test_quantization_converter_preserves_custom_experts(converter_module, quantization_calls):
    from torchtitan_npu.extensions.adaptor.torchao.converter import mxfp8_param_swap

    class CustomExperts(converter_module.GroupedLinear):
        @dataclass(kw_only=True, slots=True)
        class Config(converter_module.GroupedLinear.Config):
            output_scale: float = 3.0

        def __init__(self, config):
            super().__init__(config)
            self.output_scale = config.output_scale

        def forward(self, x, num_tokens_per_expert, *, routed_scores_R=None):
            return x * self.output_scale

    source = CustomExperts.Config(group_size=2, in_features=2, out_features=4, output_scale=5.0)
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


def test_bert_w8a8_wraps_only_ffn_weights(converter_module):
    from torchao_npu.wrapper_tensors.int8_wrapper_tensor import Int8TrainingWeightWrapperTensor

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.bert import model_registry

    config = model_registry("debugmodel", task="question_answering")
    before = {fqn: node.inplace_wgrad_accum for fqn, node, _, _ in config.traverse(converter_module.Linear.Config)}
    with torch.device("meta"):
        config = converter_module.apply_quantization_converter(
            config,
            QuantizationExtensionConfig(enable_quantized_training=True, recipe="W8A8_INT"),
        )
        model = config.build()
    quantized = {name for name, param in model.named_parameters() if isinstance(param, Int8TrainingWeightWrapperTensor)}
    assert quantized == {
        f"bert.encoder.layer.{layer}.{projection}.weight"
        for layer in range(2)
        for projection in ("intermediate.dense", "output.dense")
    }
    for fqn, node, _, _ in config.traverse(converter_module.Linear.Config):
        assert node.inplace_wgrad_accum is before[fqn]


def test_bert_bf16_retains_linear_wgrad_policy(converter_module):
    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.bert import model_registry

    config = model_registry("debugmodel", task="question_answering")
    before = [
        (fqn, type(node), node.inplace_wgrad_accum)
        for fqn, node, _, _ in config.traverse(converter_module.Linear.Config)
    ]
    assert any(enabled for _, _, enabled in before)
    converted = converter_module.apply_quantization_converter(
        config, QuantizationExtensionConfig(enable_quantized_training=False)
    )
    after = [
        (fqn, type(node), node.inplace_wgrad_accum)
        for fqn, node, _, _ in converted.traverse(converter_module.Linear.Config)
    ]
    assert after == before


@pytest.mark.parametrize("model_type", ["v4", "v41"])
def test_deepseek_rejects_bert_w8a8_int_recipe(converter_module, model_type):
    with pytest.raises(ValueError, match="W8A8_INT"):
        converter_module._recipe_converters(
            "W8A8_INT",
            model_type=converter_module.ModelType(model_type),
            enable_mxfp4_qat=False,
            dst_type_max=0.0,
            enable_fsdp_prequantize=False,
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

    component = instantiate_component_for_model_and_name(converter_module.ModelType.V4_1, "sparse_attention")
    ctx = RecipeContext(
        model_type=converter_module.ModelType.V4_1,
        enable_sparse_attention_quantization=True,
        fsdp_prequantize_dtype="fp8",
    )

    with caplog.at_level(logging.WARNING):
        triggered = component.should_trigger(converter_module._DSV41_CONFIG_FILTERS, ctx)

    assert triggered is True
    assert "has no sparse_attention filter" not in caplog.text


def test_model_type_rejects_unknown_model_config(converter_module):
    with pytest.raises(ValueError, match=r"supports DeepSeek V4, V4\.1 and BERT model configs"):
        converter_module._model_type_for_config(SimpleNamespace())


@pytest.mark.parametrize("family", ["deepseek_v4", "deepseek_v4_1"])
def test_model_type_uses_real_config_owner(converter_module, family):
    from torchtitan.config.parallelism import ParallelismConfig

    registry = importlib.import_module(f"torchtitan_npu.models.{family}")
    config = (
        registry.build_model_config("debugmodel", parallelism=ParallelismConfig())
        if family == "deepseek_v4"
        else registry.build_model_config("deepseek_v4_1_debugmodel")
    )
    expected = converter_module.ModelType.V4 if family == "deepseek_v4" else converter_module.ModelType.V4_1

    assert converter_module._model_type_for_config(config) is expected


def test_family_configs_are_split_and_registered(converter_module):
    from torchtitan_npu.extensions.adaptor.torchao.components import (
        component_names_for_model,
        instantiate_component_for_model_and_name,
    )
    from torchtitan_npu.extensions.adaptor.torchao.configs import get_model_config

    v4 = get_model_config(converter_module.ModelType.V4)
    v41 = get_model_config(converter_module.ModelType.V4_1)

    # Component ownership now comes from the components registry, not configs.
    assert set(component_names_for_model(converter_module.ModelType.V4)) == {
        "lightning_indexer",
        "v4_sparse_attention",
        "kv_norm",
    }
    assert set(component_names_for_model(converter_module.ModelType.V4_1)) == {
        "lightning_indexer",
        "compressor",
        "sparse_attention",
    }

    # Order is deterministic: component_names_for_model must preserve registration
    # order (a set would randomize across processes and break reproducible
    # converter ordering).
    assert component_names_for_model(converter_module.ModelType.V4) == (
        "lightning_indexer",
        "v4_sparse_attention",
        "kv_norm",
    )
    assert component_names_for_model(converter_module.ModelType.V4_1) == (
        "lightning_indexer",
        "compressor",
        "sparse_attention",
    )

    for filters in (converter_module._DSV4_CONFIG_FILTERS, converter_module._DSV41_CONFIG_FILTERS):
        matches_indexer = filters["lightning_indexer"]
        assert matches_indexer(_v41_attention().indexer.inner_indexer, "layers.0.attention.indexer.inner_indexer")
        assert not matches_indexer(_v41_attention().indexer, "layers.0.attention.indexer")
    assert "sparse_attention" not in converter_module._DSV4_CONFIG_FILTERS
    assert "sparse_attention" in converter_module._DSV41_CONFIG_FILTERS

    # V4.1 owns its own (distinct) recipe matrix object.
    assert v41.recipe_matrix is not v4.recipe_matrix

    # Per-model components resolve under their feature name for each family.
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.V4_1, "sparse_attention")).__name__
        == "DeepSeekV41QuantSparseAttentionComponent"
    )
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.V4_1, "compressor")).__name__
        == "DeepSeekV41QuantCompressorComponent"
    )
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.V4, "kv_norm")).__name__
        == "KVNormComponent"
    )
    # lightning_indexer is split per model: V4 vs V4.1 have their own class.
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.V4, "lightning_indexer")).__name__
        == "DeepSeekV4QuantLightningIndexerComponent"
    )
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.V4_1, "lightning_indexer")).__name__
        == "DeepSeekV41QuantLightningIndexerComponent"
    )
    assert (
        type(instantiate_component_for_model_and_name(converter_module.ModelType.V4, "v4_sparse_attention")).__name__
        == "DeepSeekV4QuantSparseAttentionComponent"
    )


def test_recipe_converters_reject_unknown_model_type(converter_module):
    with pytest.raises(ValueError, match="unsupported quantized model type 'v3'"):
        converter_module._recipe_converters(
            "mix",
            model_type="v3",  # type: ignore[arg-type]
            enable_mxfp4_qat=False,
            dst_type_max=0.0,
            enable_fsdp_prequantize=False,
        )


@pytest.mark.parametrize(
    ("model_name", "expected_model_type"),
    [("deepseek_v4", "v4"), ("deepseek_v4_1", "v41")],
)
def test_apply_quantization_converter_passes_model_type(converter_module, monkeypatch, model_name, expected_model_type):
    from torchtitan.config.parallelism import ParallelismConfig

    from torchtitan_npu.config.configs import QuantizationExtensionConfig

    registry = importlib.import_module(f"torchtitan_npu.models.{model_name}")
    model_config = (
        registry.build_model_config("debugmodel", parallelism=ParallelismConfig())
        if model_name == "deepseek_v4"
        else registry.build_model_config("deepseek_v4_1_debugmodel")
    )
    quantization_config = QuantizationExtensionConfig(enable_quantized_training=True, recipe="mix")
    calls = []
    monkeypatch.setattr(converter_module, "_recipe_converters", lambda *args, **kwargs: calls.append(kwargs) or [])

    converted = converter_module.apply_quantization_converter(
        model_config,
        quantization_config,
    )

    assert converted is model_config
    assert calls[0]["model_type"] == converter_module.ModelType(expected_model_type)


@pytest.mark.parametrize("quant_format", ["mx", "block_mx"])
def test_quantized_experts_preserve_wrappers_through_forward(monkeypatch, converter_module, quant_format):
    from torchtitan_npu.extensions.adaptor.torchao.converter import block_fp8_param_swap, mxfp8_param_swap

    # Only the grouped-matmul boundary below runs; registration has no CPU op.
    monkeypatch.setitem(sys.modules, "cann_ops_nn", ModuleType("cann_ops_nn"))
    wrapper_module = importlib.import_module(f"torchao_npu.wrapper_tensors.{quant_format}_wrapper_tensor")
    if quant_format == "mx":
        quant_config = mxfp8_param_swap()
        wrapper_cls = wrapper_module.MXTrainingWeightWrapperTensor
    else:
        quant_config = block_fp8_param_swap()
        wrapper_cls = wrapper_module.BlockMXTrainingWeightWrapperTensor
    source = converter_module.GroupedLinear.Config(group_size=2, in_features=32, out_features=32, num_linears=2)
    converter = converter_module.NpuQuantizeConverter.Config(
        base_config=quant_config,
        unified_npu_quant_modules=converter_module.UNIFIED_NPU_QUANTIZED_MODULES,
        specific_npu_quant_modules=converter_module.SPECIFIC_NPU_QUANTIZED_MODULES,
    ).build()

    with torch.random.fork_rng(devices=[]):
        projection = converter.convert(source).build()
    assert isinstance(projection.weight, wrapper_cls)
    assert isinstance(projection.weight.flatten(1, -2).bfloat16().transpose(-2, -1), wrapper_cls)
    matmul_calls = []

    def quantized_grouped_mm(x, weight, offsets, activation_config, weight_config):
        matmul_calls.append((offsets, activation_config, weight_config))
        return torch.cat((x[:1] @ weight[0], x[1:] @ weight[1]))

    monkeypatch.setattr(wrapper_module, f"to_{quant_format}_then_grouped_mm", quantized_grouped_mm)
    with torch.no_grad():
        identity = torch.eye(32)
        projection.weight.copy_(
            torch.stack((torch.stack((identity, identity * 2)), torch.stack((identity * 3, identity * 4))))
        )

    output = projection(torch.full((3, 32), 0.25, dtype=torch.bfloat16), torch.tensor([1, 3], dtype=torch.int32))

    expected = torch.tensor([[[0.25], [0.5]], [[0.75], [1.0]], [[0.75], [1.0]]], dtype=torch.bfloat16).expand(3, 2, 32)
    torch.testing.assert_close(output, expected)
    assert len(matmul_calls) == 1
    offsets, activation_config, weight_config = matmul_calls[0]
    torch.testing.assert_close(offsets, torch.tensor([1, 3], dtype=torch.int32))
    assert activation_config is quant_config.activation_config
    assert weight_config is quant_config.weight_config


@pytest.mark.cpu
@pytest.mark.parametrize(
    "case,expected_replay",
    [
        ("local", ["M"]),
        ("score_after", ["K", "M", "routed"]),
        ("postprocess", ["K", "M", "routed"]),
        ("moonep", ["K", "M", "routed", "shared"]),
        ("no_compile", ["M"]),
        ("disabled", ["K", "M", "routed", "shared"]),
    ],
)
def test_local_compile_w2_replay_and_gradients(converter_module, monkeypatch, case, expected_replay):
    import torch_npu
    import torch_remat as remat
    from torchao_npu.ops import block_mx_ops as mx
    from torchtitan.models.common.nn_modules import Identity

    from torchtitan_npu_recipes.tests.models import deepseek_v4_1 as v41

    monkeypatch.setattr(torch.utils.checkpoint.DefaultDeviceType, "_default_device_type", "cpu")
    recipe = v41.deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_local_compile()
    experts = recipe.model.layers[0].feed_forward.routed_experts
    if case == "score_after":
        experts.token_dispatcher = replace(experts.token_dispatcher, absorb_router_scores=False)
    elif case == "postprocess":
        experts.output_postprocess = Identity.Config()
    elif case == "moonep":
        recipe.override.imports = ["torchtitan_npu.override.common.token_dispatcher.asc_moonep"]
    elif case == "no_compile":
        recipe.model.local_compile_regions = []
    elif case == "disabled":
        recipe.extension.quantization.skip_w2_gemm_replay = False
    model = converter_module.apply_quantization_converter(
        recipe.model, recipe.extension.quantization, override_config=recipe.override
    )
    moe = model.layers[0].feed_forward
    for projection in (moe.routed_experts.w13, moe.shared_experts.w13, model.layers[0].attention.wq_b):
        assert projection._torchao_npu_config.weight_config.forward_only_region is None

    dims = dict(in_features=32, out_features=32, sharding_config=None)
    with torch.random.fork_rng(devices=[]):
        routed = replace(moe.routed_experts.w2, group_size=1, **dims).build()
        shared = replace(moe.shared_experts.w2, **dims).build()
    for layer in (routed, shared):
        layer.configure_remat_regions([])

    # Unit-scale CPU kernels keep the real Block MX autograd saves and remat replay.
    replay = []

    def record(name, result):
        if remat.is_recomputing():
            replay.append(name)
        return result

    def grouped_mm(a, b, *, offs):
        if b.ndim == 3:
            return record("routed", a @ b[0])
        return (a.qdata.float() @ b.qdata.float()).unsqueeze(0)

    def grouped_quantize(x, offs, **kwargs):
        scales = torch.ones((1, x.size(1), 2), dtype=torch.float8_e8m0fnu)
        return record("M", (x.to(torch.float8_e4m3fn), scales))

    def dense_saved(ctx):
        a, b = ctx.saved_tensors
        a.quant_config = None
        return a, b

    def dual(x, *args, **kwargs):
        return SimpleNamespace(to_mx_tensor=lambda quant_axis: x)

    monkeypatch.setattr(mx, "_maybe_quantize_weight_operand", lambda b, *args, **kw: (b.bfloat16(), b.bfloat16()))
    monkeypatch.setattr(mx, "_retrieve_backward_operands_and_maybe_requantize", dense_saved)
    monkeypatch.setattr(mx.DualAxisMXTensor, "from_hp", dual)
    monkeypatch.setattr(mx.MXTensor, "from_hp", lambda x, config, axis: record("K", x))
    monkeypatch.setattr(torch_npu, "npu_grouped_dynamic_mx_quant", grouped_quantize)
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", grouped_mm)
    monkeypatch.setattr(torch, "mm", lambda a, b: record("shared", a @ b))

    with torch.no_grad():
        routed.weight.copy_(torch.eye(32).unsqueeze(0))
        shared.weight.copy_(2 * torch.eye(32))
    offsets = torch.tensor([4], dtype=torch.int32)
    add = remat.region(torch.add, "shared_add", recompute=False)
    x = (torch.arange(128).reshape(4, 32) % 5).bfloat16().requires_grad_()
    dy = torch.arange(1, 5, dtype=x.dtype)[:, None].expand_as(x).contiguous()
    out = remat.checkpoint()(lambda x: add(routed(x, offsets), shared(2 * x)))(x)
    out.backward(dy)
    dw = dy.float().T @ x.detach().float()
    torch.testing.assert_close((out, x.grad), (5 * x, 5 * dy), rtol=0, atol=0)
    torch.testing.assert_close((routed.weight.grad.float(), shared.weight.grad.float()), (dw[None], 2 * dw))
    assert sorted(replay) == expected_replay


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_v41_recipe_couples_source_compressor_and_sparse_attention(converter_module, enabled):
    from torchao_npu.configs import DeepSeekV41QuantCompressorConfig, DeepSeekV41QuantSparseAttentionConfig

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4_1 import build_model_config

    # The released geometry (512-wide KV, 2048x8 pool): the quantized kernels are built for it.
    spec = build_model_config("deepseek_v4_1_flash_text")
    converted = converter_module.apply_quantization_converter(
        spec,
        QuantizationExtensionConfig(
            enable_quantized_training=True,
            enable_sparse_attention_quantization=enabled,
            recipe="all_mxfp8",
        ),
    )

    for layer in converted.layers:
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
        for i, layer in enumerate(spec.layers)
        if layer.attention.compressor.is_source and layer.attention.compressor.compress_ratio == ratio
    )


def _build_cpu_compressor(config):
    module = config.build()
    module._apply(lambda value: value.to(dtype=torch.bfloat16) if value.is_floating_point() else value)
    module.init_states(buffer_device=torch.device("cpu"))
    return module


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
    from torchtitan_npu.models.deepseek_v4_1 import build_model_config
    from torchtitan_npu.models.deepseek_v4_1.indexer import InnerIndexer

    converted = converter_module.apply_quantization_converter(
        build_model_config("deepseek_v4_1_flash_text"),
        QuantizationExtensionConfig(
            enable_quantized_training=True,
            enable_sparse_attention_quantization=sparse_enabled,
            li_quantization="mxfp4" if li_enabled else None,
            recipe="all_mxfp8",
        ),
    )
    apply_overrides(
        OverrideConfig(
            imports=[
                "torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc",
                "torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc",
            ]
        ),
        converted,
    )

    for layer in converted.layers:
        selector = layer.attention.indexer.inner_indexer
        inner_attention = layer.attention.inner_attention
        selector_quant = getattr(selector, "_torchao_npu_config", None)
        attention_quant = getattr(inner_attention, "_torchao_npu_config", None)

        assert isinstance(selector_quant, DeepSeekV41QuantLightningIndexerConfig) is li_enabled
        assert isinstance(attention_quant, DeepSeekV41QuantSparseAttentionConfig) is sparse_enabled
        if inner_attention.compress_ratio > 0:
            selector_module = selector.build()
            assert isinstance(selector_module, InnerIndexer)
            assert inner_attention.aux_loss is not None and inner_attention.aux_loss.mass_weighted


@pytest.mark.parametrize("li_quantization", ["mxfp8", "fp8", "hif8"])
def test_v41_recipe_rejects_non_mxfp4_lightning_indexer(converter_module, li_quantization):
    with pytest.raises(ValueError, match="supports only li_quantization='mxfp4'"):
        converter_module._recipe_converters(
            "mix",
            model_type=converter_module.ModelType.V4_1,
            enable_sparse_attention_quantization=True,
            enable_mxfp4_qat=False,
            dst_type_max=0.0,
            enable_fsdp_prequantize=False,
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
            model_type=converter_module.ModelType.V4_1,
            enable_sparse_attention_quantization=True,
            enable_mxfp4_qat=False,
            dst_type_max=0.0,
            enable_fsdp_prequantize=False,
            model_config=model_config,
        )


def test_v41_debug_flavor_is_refused_by_the_quantized_sparse_attention(converter_module):
    """The debug flavor's 4-block pool cannot run the quantized selector, and is refused up front."""
    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4_1 import build_model_config

    with pytest.raises(ValueError, match=r"candidate pool must be one of .*got \(4, 8\)"):
        converter_module.apply_quantization_converter(
            build_model_config("deepseek_v4_1_debugmodel"),
            QuantizationExtensionConfig(
                enable_quantized_training=True,
                enable_sparse_attention_quantization=True,
                recipe="all_mxfp8",
            ),
        )


@pytest.mark.parametrize("ratio", [1, 2], ids=["full-resolution", "compressed"])
def test_converted_v41_compressor_quantizes_post_rope_and_preserves_gradients(converter_module, monkeypatch, ratio):
    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4_1 import build_model_config

    # A released-geometry flavor: each source compressor has the reusing layer right after it, and
    # its 512-wide KV is what kv_compress_epilog encodes.
    reference_spec = build_model_config("deepseek_v4_1_flash_text")
    converted = converter_module.apply_quantization_converter(
        build_model_config("deepseek_v4_1_flash_text"),
        QuantizationExtensionConfig(
            enable_quantized_training=True,
            enable_sparse_attention_quantization=True,
            recipe="all_mxfp8",
        ),
    )
    layer_id = _source_compressor_layer(reference_spec, ratio)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        reference = _build_cpu_compressor(reference_spec.layers[layer_id].attention.compressor)
        quantized = _build_cpu_compressor(converted.layers[layer_id].attention.compressor)
    quantized.load_state_dict(reference.state_dict())
    d = reference_spec.layers[layer_id].attention.compressor.wkv.out_features
    captured = _capture_compressor_encoding(monkeypatch, d)
    dim = reference_spec.dim
    x_ref = torch.linspace(-1, 1, 4 * dim, dtype=torch.bfloat16).reshape(4, dim).requires_grad_()
    x_quant = x_ref.detach().clone().requires_grad_()
    positions = torch.arange(4)

    expected_kv, expected_latent = reference(x_ref, positions)
    actual_kv, actual_latent = quantized(x_quant, positions)

    assert len(captured) == 1
    assert torch.equal(captured[0], expected_kv.detach().reshape(-1, d))
    assert torch.equal(actual_latent, expected_latent)
    expected_qdq = torch.tensor([0.25, 0.5], dtype=actual_kv.dtype).repeat(actual_kv.numel() // 2).reshape_as(actual_kv)
    assert torch.equal(actual_kv, expected_qdq)
    assert actual_kv.dtype == expected_kv.dtype
    reuser = converted.layers[layer_id + 1].attention.compressor.build()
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


def test_v4_quantized_indexer_adapter_preserves_backward_record_and_frames(converter_module, monkeypatch):
    from torchao_npu.quantized_modules.deepseek_v4.attention_metadata import attach_selector_record
    from torchtitan.models.common.attention import create_varlen_metadata_for_document

    from torchtitan_npu.models.deepseek_v4.metadata import build_v4_metadata
    from torchtitan_npu.override.deepseek_v4.metadata import (
        AicpuGeometry,
        AicpuMetadata,
        AscLightningIndexerMetadata,
        AscSparseAttentionMetadata,
        AscV4Metadata,
    )

    positions = torch.arange(8)
    documents = create_varlen_metadata_for_document(positions, max_num_documents=3, max_context_length=8)
    row = build_v4_metadata(positions, ratio=4, build_slots=False)
    forward_record = torch.tensor([7], dtype=torch.int32)
    backward_record = torch.tensor([9], dtype=torch.int32)
    base_metadata = AscV4Metadata(
        ratio=row.ratio,
        documents=documents,
        position_k=row.position_k,
        q=row.q,
        swa_k=row.swa_k,
        cmp_k=row.cmp_k,
        aicpu_metadata=AicpuMetadata(
            geometry=AicpuGeometry(
                num_heads=2, head_dim=8, window_size=8, index_topk=4, index_num_heads=2, index_head_dim=4
            ),
            sparse_attn=AscSparseAttentionMetadata(),
            lightning_indexer=AscLightningIndexerMetadata(bwd=backward_record),
        ),
    )
    monkeypatch.setattr(
        torch.ops.cann_ops_transformer,
        "quant_lightning_indexer_metadata",
        lambda *a, **kw: forward_record,
        raising=False,
    )
    metadata = attach_selector_record(base_metadata, geometry=base_metadata.aicpu_metadata.geometry, quant_mode=0)
    assert metadata.documents is documents
    torch.testing.assert_close(metadata.cu_seq_q, torch.tensor([0, 8, 8, 8], dtype=torch.int32))
    query = torch.zeros(8, 2, 4, dtype=torch.bfloat16)
    key = torch.zeros(2, 4, dtype=torch.bfloat16)
    weights = torch.zeros(8, 2, dtype=torch.bfloat16)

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
    from torchtitan.config.parallelism import ParallelismConfig

    from torchtitan_npu.config.configs import KVNormQuantizationConfig, QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4 import build_model_config

    model_config = build_model_config("debugmodel", num_mtp_layers=0, parallelism=ParallelismConfig())
    assert len(model_config.layers) == 4

    with caplog.at_level(logging.DEBUG):
        converter_module.apply_quantization_converter(
            model_config,
            QuantizationExtensionConfig(
                enable_quantized_training=True,
                recipe="all_mxfp8",
                kv_norm_quantization=KVNormQuantizationConfig(
                    format="mxfp8",
                    block_size=64,
                    fqns=[".attention.kv_norm", ".attention.compressor.norm"],
                ),
            ),
        )

    info_records = [
        record
        for record in caplog.records
        if record.levelno == logging.INFO and record.getMessage().startswith("[Converter] ")
    ]
    debug_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG and record.getMessage().startswith("[Converter] ")
    ]
    info_messages = [record.getMessage() for record in info_records]

    assert info_messages
    assert all(" matched=" in msg and " fqns=[" in msg for msg in info_messages)
    assert len(info_messages) < len(debug_messages)
    assert sum(int(m.group(1)) for msg in info_messages if (m := re.search(r"matched=(\d+)", msg))) == len(
        debug_messages
    )
    assert any(
        record.name == "torchtitan_npu.extensions.adaptor.torchao.recipes"
        and "NpuQuantizeConverter:" in record.getMessage()
        and "model.layers.{0..3}.attention.wq_a" in record.getMessage()
        for record in info_records
    )
    assert any(
        record.name == "torchtitan_npu.extensions.adaptor.torchao.components.deepseek_v4"
        and "KVNormFakeQuantConverter:" in record.getMessage()
        and "matched=5" in record.getMessage()
        and "fqns=['model.layers.{0..3}.attention.kv_norm', 'model.layers.2.attention.compressor.norm']"
        in record.getMessage()
        for record in info_records
    )
    assert any("model.layers.0.attention.wq_a " in msg for msg in debug_messages)


@pytest.mark.parametrize("recipe", ["all_mxfp8", "all_hif8", "mix", "all_block_fp8"])
def test_v4_mtp_projections_join_the_dense_quantization_scope(converter_module, recipe):
    """``e_proj``/``h_proj`` are MTP-specific: only ``_MTP_PROJECTIONS`` brings them under the dense filter.

    The MTP block's attention and shared experts are already covered by the backbone suffixes;
    the two projections must end up with the same quantized wrapper and swap config as them.
    """
    from torchtitan.config.parallelism import ParallelismConfig

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4 import build_model_config

    converted = converter_module.apply_quantization_converter(
        build_model_config("debugmodel", num_mtp_layers=1, parallelism=ParallelismConfig()),
        QuantizationExtensionConfig(enable_quantized_training=True, recipe=recipe),
    )
    nodes = {fqn: node for fqn, node, _, _ in converted.traverse(converter_module.Linear.Config)}

    backbone = nodes["layers.0.attention.wq_a"]
    assert getattr(backbone, "_torchao_npu_config", None) is not None, recipe
    for fqn in ("mtp_layers.0.e_proj", "mtp_layers.0.h_proj"):
        assert fqn in nodes, f"{recipe}: {fqn} missing from the debugmodel"
        assert type(nodes[fqn]) is type(backbone), f"{recipe}: {fqn} was not replaced by the quantized wrapper"
        assert type(nodes[fqn]._torchao_npu_config.weight_config) is type(backbone._torchao_npu_config.weight_config), (
            f"{recipe}: {fqn} does not share the dense scope's weight quantization"
        )


def test_quantization_converter_empty_match_emits_no_converter_logs(converter_module, caplog):
    source = converter_module.Linear.Config(in_features=4, out_features=4)
    converter = converter_module.NpuQuantizeConverter.Config(
        base_config=converter_module.mxfp8_param_swap(),
        filter_fn=lambda _cfg, _fqn: False,
        require_match=False,
        unified_npu_quant_modules=converter_module.UNIFIED_NPU_QUANTIZED_MODULES,
    ).build()

    with caplog.at_level(logging.DEBUG):
        converted = converter.convert(source)

    assert converted is source
    assert not [record for record in caplog.records if record.getMessage().startswith("[Converter] ")]


def test_v4_quantized_cp_preserves_wrappers_and_rebuilds_quant_metadata(converter_module, monkeypatch):
    from torchao_npu.configs import DeepSeekV4QuantLightningIndexerConfig
    from torchao_npu.quantized_modules.deepseek_v4.attention_metadata import QuantV4Metadata
    from torchao_npu.quantized_modules.deepseek_v4.sparse_attention import QuantizedV4SparseAttention
    from torchtitan.config import OverrideConfig
    from torchtitan.config.parallelism import ParallelismConfig

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.models.deepseek_v4 import build_model_config
    from torchtitan_npu.override.deepseek_v4.context_parallel import (
        CPAttention,
        CPIndexer,
        configure_context_parallel,
    )
    from torchtitan_npu.override.deepseek_v4.cp_metadata import DocumentCPLoadBalancer, DocumentCPPlan

    parallelism = ParallelismConfig(context_parallel_degree=2)
    spec = configure_context_parallel(
        build_model_config("debugmodel", num_mtp_layers=0, parallelism=parallelism),
        parallelism,
    )
    converted = converter_module.apply_quantization_converter(
        spec,
        QuantizationExtensionConfig(
            enable_quantized_training=True,
            recipe="all_block_fp8",
            li_quantization="fp8",
        ),
        override_config=OverrideConfig(imports=["torchtitan_npu.override.deepseek_v4.sparse_attn.asc"]),
    )

    ratio4_layer = None
    for layer in converted.layers:
        assert isinstance(layer.attention.inner_attention, CPAttention.Config)
        assert isinstance(layer.attention.inner_attention.kernel, QuantizedV4SparseAttention.Config)
        if layer.attention.indexer is not None:
            assert isinstance(layer.attention.indexer.inner_indexer, CPIndexer.Config)
            assert isinstance(
                getattr(layer.attention.indexer.inner_indexer.kernel, "_torchao_npu_config", None),
                DeepSeekV4QuantLightningIndexerConfig,
            )
            ratio4_layer = layer
    assert ratio4_layer is not None

    from torchao_npu.quantized_modules.deepseek_v4 import sparse_attention as quantized_sparse_attention

    from torchtitan_npu.override.deepseek_v4.sparse_attn import ascendc as v4_ascendc

    original_attach_selector_record = quantized_sparse_attention.attach_selector_record
    swapped_records: list[tuple] = []

    def spy_attach_selector_record(metadata, **kwargs):
        result = original_attach_selector_record(metadata, **kwargs)
        swapped_records.append((metadata, result))
        return result

    monkeypatch.setattr(quantized_sparse_attention, "attach_selector_record", spy_attach_selector_record)
    captured_qli: list[dict] = []
    for name in (
        "lightning_indexer_metadata",
        "sparse_flash_mla_metadata",
        "sparse_flash_mla_grad_metadata",
        "sparse_lightning_indexer_kl_loss_grad_metadata",
    ):
        monkeypatch.setattr(v4_ascendc, name, lambda *a, **kw: torch.tensor([1], dtype=torch.int32))
    monkeypatch.setattr(
        torch.ops.cann_ops_transformer,
        "quant_lightning_indexer_metadata",
        lambda *a, **kw: captured_qli.append(kw) or torch.tensor([7], dtype=torch.int32),
        raising=False,
    )

    positions = torch.cat([torch.arange(16), torch.arange(16)])
    packed = ratio4_layer.attention.inner_attention.build_attention_metadata(positions)
    layout = DocumentCPLoadBalancer.Config().build(seq_len=positions.numel(), attention_metadata=packed, cp_size=2)
    permutation = layout.generate_permutation()
    plan_r0 = DocumentCPPlan.build(permutation, packed.row.q.cu_seqlens, cp_size=2, cp_rank=0, head_tail=False)
    plan_r1 = DocumentCPPlan.build(permutation, packed.row.q.cu_seqlens, cp_size=2, cp_rank=1, head_tail=False)
    entry_r0 = CPAttention.prepare_cp_metadata(packed, permutation=permutation, plan=plan_r0).entries[0]
    entry_r1 = CPAttention.prepare_cp_metadata(packed, permutation=permutation, plan=plan_r1).entries[0]

    assert type(entry_r0) is QuantV4Metadata
    assert type(entry_r1) is QuantV4Metadata
    assert swapped_records
    for fused_entry, quantized_entry in swapped_records:
        assert quantized_entry.batch_size == fused_entry.batch_size
        assert quantized_entry.slots is fused_entry.slots
    assert len(captured_qli) == 2
    torch.testing.assert_close(captured_qli[0]["seqused_q"], torch.tensor([8, 8], dtype=torch.int32))
    torch.testing.assert_close(captured_qli[0]["seqused_k"], torch.tensor([2, 2], dtype=torch.int32))
    torch.testing.assert_close(captured_qli[1]["seqused_q"], torch.tensor([8, 8], dtype=torch.int32))
    torch.testing.assert_close(captured_qli[1]["seqused_k"], torch.tensor([4, 4], dtype=torch.int32))
