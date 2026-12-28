# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU coverage for selecting the final MXFP8 dispatcher before build."""

from dataclasses import dataclass

import pytest
import torch

# TorchAO-NPU is an optional dependency of the training plugin: skip at
# collection before the adaptor imports below run.
pytest.importorskip("torchao")
pytest.importorskip("torchao_npu")

from torchao_npu.configs import ParamSwapConfig
from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
from torchtitan.config import Configurable, OverrideConfig, apply_overrides
from torchtitan.models.common.linear import GroupedLinear

from torchtitan_npu.config.configs import QuantizationExtensionConfig
from torchtitan_npu.extensions.adaptor.torchao import converter
from torchtitan_npu.override.common.token_dispatcher import AscAllToAllTokenDispatcher, AscDeepEPTokenDispatcher
from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import (
    AllToAllTokenDispatcher,
    DeepEPTokenDispatcher,
)


@dataclass(kw_only=True, slots=True)
class _QuantizedGroupedLinearConfig(GroupedLinear.Config):
    _torchao_npu_config: ParamSwapConfig


@dataclass(kw_only=True, slots=True)
class _ExpertStackConfig(Configurable.Config):
    layers: list[Configurable.Config]


def _experts():
    # Resolve RoutedExperts after torchtitan_npu has installed its patch.
    from torchtitan.models.common.moe import RoutedExperts

    # Start after the compute recipe; this test covers communication selection.
    param_swap = ParamSwapConfig(activation_config=MXQuantizeConfig(), weight_config=BlockMXQuantizeConfig())
    return RoutedExperts.Config(
        token_dispatcher=DeepEPTokenDispatcher.Config(
            num_experts=8,
            top_k=2,
            num_max_tokens_per_rank=64,
            hidden_dim=128,
            absorb_router_scores=True,
        ),
        w13=_QuantizedGroupedLinearConfig(
            group_size=8,
            in_features=128,
            out_features=256,
            num_linears=2,
            _torchao_npu_config=param_swap,
        ),
        w2=_QuantizedGroupedLinearConfig(
            group_size=8, in_features=256, out_features=128, _torchao_npu_config=param_swap
        ),
    )


@pytest.fixture
def apply_mxfp8(monkeypatch):
    monkeypatch.setattr(converter, "_model_type_for_config", lambda cfg: "deepseek_v4")
    monkeypatch.setattr(converter, "_recipe_converters", lambda *args, **kwargs: [])
    quantization = QuantizationExtensionConfig(
        enable_quantized_training=True, recipe="all_block_fp8", all_to_all_quant_format="mxfp8"
    )

    def apply(model, override=None):
        return converter.apply_quantization_converter(model, quantization, override_config=override)

    return apply


@pytest.mark.parametrize("include_override", [False, True], ids=["automatic-cann", "explicit-cann"])
def test_converter_selects_mxfp8_cann_for_plain_deepep(apply_mxfp8, include_override):
    experts = _experts()
    override = OverrideConfig(
        imports=["torchtitan_npu.override.common.token_dispatcher.asc_deepep"] if include_override else []
    )

    apply_mxfp8(experts, override)

    dispatcher = experts.token_dispatcher
    assert issubclass(type(dispatcher)._owner, AscDeepEPTokenDispatcher)
    assert type(dispatcher) is not AscDeepEPTokenDispatcher.Config
    assert dispatcher._activation_quant_config is experts.w13._torchao_npu_config.activation_config
    assert dispatcher.num_max_tokens_per_rank == 64
    assert dispatcher.absorb_router_scores is True

    # The ordinary Trainer override pass must not discard the final config.
    apply_overrides(override, experts)
    assert experts.token_dispatcher is dispatcher


def test_converter_keeps_already_quantized_dispatcher(apply_mxfp8):
    experts = _experts()
    apply_mxfp8(experts)
    dispatcher = experts.token_dispatcher

    apply_mxfp8(experts)

    assert experts.token_dispatcher is dispatcher


@pytest.mark.parametrize("weight_config", [BlockMXQuantizeConfig, MXQuantizeConfig])
def test_converter_keeps_moonep_override_and_expert_quantizer(apply_mxfp8, weight_config):
    from torchtitan_npu.override.common.token_dispatcher import AscMoonEPTokenDispatcher

    experts = _experts()
    swap = ParamSwapConfig(activation_config=MXQuantizeConfig(), weight_config=weight_config())
    experts.w13._torchao_npu_config = experts.w2._torchao_npu_config = swap
    override = OverrideConfig(imports=["torchtitan_npu.override.common.token_dispatcher.asc_moonep"])
    apply_mxfp8(experts, override)
    cfg = experts.token_dispatcher
    assert isinstance(cfg, AscMoonEPTokenDispatcher.Config)
    assert cfg._activation_quant_config is swap.activation_config
    apply_overrides(override, experts)
    apply_mxfp8(experts, override)
    assert experts.token_dispatcher is cfg
    cfg.expert_hidden_dim = 256
    assert cfg.build().weight_dtype == torch.float8_e4m3fn


def test_moonep_rejects_standard_dispatcher(apply_mxfp8):
    experts = _experts()
    experts.token_dispatcher = AllToAllTokenDispatcher.Config(num_experts=8, top_k=2)
    override = OverrideConfig(imports=["torchtitan_npu.override.common.token_dispatcher.asc_moonep"])
    with pytest.raises(ValueError, match=r"MoonEP requires DeepEPTokenDispatcher.Config"):
        apply_mxfp8(experts, override)


def test_deepep_does_not_restrict_the_weight_transport_layout(apply_mxfp8):
    experts = _experts()
    experts.w13._torchao_npu_config = ParamSwapConfig(
        activation_config=MXQuantizeConfig(), weight_config=BlockMXQuantizeConfig(block_size=64)
    )
    apply_mxfp8(experts)
    assert isinstance(experts.token_dispatcher, AscDeepEPTokenDispatcher.Config)


@pytest.mark.parametrize("projection", ["w13", "w2"])
def test_moonep_rejects_incompatible_expert_before_dispatcher_replacement(apply_mxfp8, projection):
    experts = _experts()
    original = experts.token_dispatcher
    getattr(experts, projection)._torchao_npu_config = ParamSwapConfig(
        activation_config=MXQuantizeConfig(), weight_config=MXQuantizeConfig(block_size=64)
    )
    override = OverrideConfig(imports=["torchtitan_npu.override.common.token_dispatcher.asc_moonep"])
    with pytest.raises(ValueError, match=rf"model\.{projection}: .*block_size=32"):
        apply_mxfp8(experts, override)
    assert experts.token_dispatcher is original


@pytest.mark.parametrize("include_override", [False, True], ids=["automatic-asc", "explicit-asc"])
def test_converter_selects_mxfp8_standard_alltoall(apply_mxfp8, include_override):
    experts = _experts()
    experts.token_dispatcher = AllToAllTokenDispatcher.Config(num_experts=8, top_k=2, absorb_router_scores=True)
    override = OverrideConfig(
        imports=["torchtitan_npu.override.common.token_dispatcher.asc"] if include_override else []
    )
    apply_overrides(override, experts)

    apply_mxfp8(experts, override)

    dispatcher = experts.token_dispatcher
    assert isinstance(dispatcher.build(), AscAllToAllTokenDispatcher)
    assert type(dispatcher) is not AscAllToAllTokenDispatcher.Config
    assert dispatcher._activation_quant_config is experts.w13._torchao_npu_config.activation_config
    assert dispatcher.absorb_router_scores
    apply_overrides(override, experts)
    apply_mxfp8(experts, override)
    assert experts.token_dispatcher is dispatcher


def test_converter_rejects_mixed_dispatcher_families_before_replacing_deepep(apply_mxfp8):
    deepep_experts, standard_experts = _experts(), _experts()
    original_dispatcher = deepep_experts.token_dispatcher
    standard_experts.token_dispatcher = AllToAllTokenDispatcher.Config(num_experts=8, top_k=2)
    model = _ExpertStackConfig(layers=[deepep_experts, standard_experts])

    with pytest.raises(ValueError, match=r"one dispatcher family.*model\.layers\.1\.token_dispatcher"):
        apply_mxfp8(model)

    assert deepep_experts.token_dispatcher is original_dispatcher


def test_converter_rejects_w2_without_block_mx_compute(apply_mxfp8):
    experts = _experts()
    experts.w2 = GroupedLinear.Config(group_size=8, in_features=256, out_features=128)

    with pytest.raises(ValueError, match=r"model\.w2: .*Block MX grouped expert compute"):
        apply_mxfp8(experts)


def test_converter_rejects_a_different_w2_scale_algorithm(apply_mxfp8):
    experts = _experts()
    experts.w2._torchao_npu_config = ParamSwapConfig(
        activation_config=MXQuantizeConfig(scale_alg=0), weight_config=BlockMXQuantizeConfig()
    )

    with pytest.raises(ValueError, match=r"model\.w2 must use the same MXFP8 activation quantizer as w13"):
        apply_mxfp8(experts)
