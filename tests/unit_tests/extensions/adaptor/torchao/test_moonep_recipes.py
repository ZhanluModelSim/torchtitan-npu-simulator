# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check the 0.4 recipe, converter and override order before device initialization."""

import pytest
import torch

pytest.importorskip("torchao")
pytest.importorskip("torchao_npu")

from torchao_npu.wrapper_tensors import BaseTrainingWeightWrapperTensor
from torchtitan.config import apply_overrides
from torchtitan.models.common.moe import RoutedExperts

from tests.integration_tests import deepep_config
from tests.integration_tests.deepseek_v4 import build_deepseek_v4_quantized_test_list
from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter
from torchtitan_npu.override.common.moonep import MoonEPRoutedExperts
from torchtitan_npu.override.common.token_dispatcher import AscDeepEPTokenDispatcher, AscMoonEPTokenDispatcher


@pytest.mark.parametrize(
    "name",
    [
        case.test_name
        for case in build_deepseek_v4_quantized_test_list()
        if case.env_vars["MODULE"] == deepep_config.__name__
    ],
)
def test_quantized_ep_recipe_builds_experts(name):
    config = getattr(deepep_config, name)()
    quant = config.extension.quantization
    bf16_transport = name == "dsv4_moonep_bf16_transport_ep2_fsdp2"
    assert quant.enable_quantized_training
    assert quant.all_to_all_quant_format == (None if bf16_transport else "mxfp8")
    if bf16_transport:
        assert config.expect_moonep
        assert quant.recipe == "all_block_fp8"

    config.model = apply_quantization_converter(config.model, quant, override_config=config.override)
    apply_overrides(config.override, config)
    layers = list(config.model.traverse(RoutedExperts.Config))
    assert len(layers) == 4
    with torch.device("meta"):
        for _, layer, _, _ in layers:
            experts = layer.build()
            dispatcher = experts.token_dispatcher
            assert isinstance(experts.w13.weight, BaseTrainingWeightWrapperTensor)
            assert isinstance(experts.w2.weight, BaseTrainingWeightWrapperTensor)
            assert dispatcher.num_max_tokens_per_rank == 256
            if config.expect_moonep:
                assert isinstance(experts, MoonEPRoutedExperts)
                assert isinstance(dispatcher, AscMoonEPTokenDispatcher)
                assert dispatcher.weight_dtype == (torch.bfloat16 if bf16_transport else torch.float8_e4m3fn)
            else:
                assert isinstance(dispatcher, AscDeepEPTokenDispatcher)
            if bf16_transport:
                assert getattr(dispatcher, "activation_quant_config", None) is None
            else:
                assert dispatcher.activation_quant_config is not None
