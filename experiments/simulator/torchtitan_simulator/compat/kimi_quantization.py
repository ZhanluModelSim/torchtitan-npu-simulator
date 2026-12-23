# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kimi K3 expert MXFP8 selection using the native TorchAO-NPU converter."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan.protocols.model_spec import ModelSpec


def apply_kimi_mxfp8(model_spec: ModelSpec) -> ModelSpec:
    from torchtitan.models.common.linear import Linear

    from torchtitan_npu.extensions.adaptor.torchao.filters import match_config_fqn_suffix
    from torchtitan_npu.extensions.adaptor.torchao.param_swaps import mxfp8_param_swap
    from torchtitan_npu.extensions.adaptor.torchao.recipes import NpuQuantizeConverter
    from torchtitan_npu.models.kimi_k3.feed_forward import KimiGroupedExperts

    converter = NpuQuantizeConverter.Config(
        base_config=mxfp8_param_swap(),
        filter_fn=match_config_fqn_suffix(
            "moe.routed_experts.inner_experts",
            "moe.shared_experts.w1",
            "moe.shared_experts.w2",
            "moe.shared_experts.w3",
        ),
        model_compile_enabled=False,
        unified_npu_quant_modules=(Linear.Config, KimiGroupedExperts.Config),
    ).build()
    model_spec.model = converter.convert(model_spec.model)
    return model_spec
