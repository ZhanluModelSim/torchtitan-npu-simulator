# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DSA recipes select the native GEMMs and preserve the sparse core's precision."""

import importlib
from collections import defaultdict

import pytest
import torch

_FAMILIES = [
    ("deepseek_v3_2", "deepseek_v3_2_smoke", "deepseek_v3_2_671b", 2, 61),
    ("glm5_2", "glm5_2_smoke", "glm5_2_full", 7, 78),
]


@pytest.mark.parametrize(("family", "smoke", "full", "smoke_layers", "full_layers"), _FAMILIES)
@pytest.mark.parametrize("num_mtp_layers", [0, 1], ids=["smoke", "full-mtp"])
def test_dsa_mxfp8_builds_wrappers_on_exact_native_parameters(
    monkeypatch, family, smoke, full, smoke_layers, full_layers, num_mtp_layers
):
    pytest.importorskip("torchao_npu")
    from torchao_npu.wrapper_tensors.mx_wrapper_tensor import MXTrainingWeightWrapperTensor
    from torchtitan.config import apply_overrides
    from torchtitan.models.common.moe import GroupedExperts

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.extensions.adaptor.torchao import recipes
    from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter
    from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss

    monkeypatch.setattr(recipes, "_npu_quantized_module_cache", {})
    module = importlib.import_module(f"torchtitan_npu.models.{family}.config_registry")
    factory = getattr(module, full if num_mtp_layers else smoke)
    trainer = factory(num_mtp_layers=num_mtp_layers)
    trainer.training.seq_len = 64
    trainer.override.imports = [f"torchtitan_npu.override.{family}.sparse_attn.asc"]
    trainer.model_spec = apply_quantization_converter(
        trainer.model_spec,
        QuantizationExtensionConfig(enable_quantized_training=True, recipe="all_mxfp8"),
        model_compile_enabled=False,
        override_config=trainer.override,
    )
    config = trainer.model_spec.model
    config.update_from_config(config=trainer)
    apply_overrides(trainer.override, trainer)

    num_layers = full_layers if num_mtp_layers else smoke_layers
    num_dense = 1 if (family == "deepseek_v3_2" and num_layers == 2) else 3
    expected = {
        f"layers.{layer}.attention.{projection}.weight"
        for layer in range(num_layers)
        for projection in ("wq_a", "wq_b", "wkv_a", "wo")
    }
    expected.update(
        f"layers.{layer}.feed_forward.{projection}.weight"
        for layer in range(num_dense)
        for projection in ("w1", "w2", "w3")
    )
    expert_parameters = (
        "shared_experts.w1.weight",
        "shared_experts.w2.weight",
        "shared_experts.w3.weight",
        "routed_experts.inner_experts.w1_EFD",
        "routed_experts.inner_experts.w2_EDF",
        "routed_experts.inner_experts.w3_EFD",
    )
    expected.update(
        f"layers.{layer}.moe.{parameter}" for layer in range(num_dense, num_layers) for parameter in expert_parameters
    )
    if num_mtp_layers:
        expected.update(f"mtp_layers.0.attention.{projection}.weight" for projection in ("wq_a", "wq_b", "wkv_a", "wo"))
        expected.update(f"mtp_layers.0.moe.{parameter}" for parameter in expert_parameters)
        expected.add("mtp_layers.0.eh_proj.weight")

    monkeypatch.setattr(AuxLoss, "_group_counts", defaultdict(int))
    with torch.device("meta"):
        model = config.build()

    actual = dict(model.named_parameters())
    wrapped = {name for name, value in actual.items() if isinstance(value, MXTrainingWeightWrapperTensor)}
    assert wrapped == expected
    assert actual["lm_head.weight"].dtype == torch.float32
    assert isinstance(model.layers[str(num_dense)].moe.routed_experts.inner_experts, GroupedExperts)


@pytest.mark.parametrize("family", ["deepseek_v3_2", "glm5_2"])
@pytest.mark.parametrize(
    ("recipe", "flags", "message"),
    [
        ("all_block_fp8", {}, "must be one of .*all_mxfp8"),
        ("all_mxfp8", {"enable_sparse_attention_quantization": True}, "only quantizes the selected GEMMs"),
        ("all_mxfp8", {"li_quantization": "mxfp8"}, "only quantizes the selected GEMMs"),
        ("all_mxfp8", {"enable_fsdp_prequantize": True}, "does not support FSDP prequantization"),
    ],
)
def test_dsa_rejects_unsupported_precision_requests_before_conversion(family, recipe, flags, message):
    pytest.importorskip("torchao_npu")
    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter

    model = importlib.import_module(f"torchtitan_npu.models.{family}").model_registry("smoke")
    with pytest.raises(ValueError, match=message):
        apply_quantization_converter(
            model,
            QuantizationExtensionConfig(enable_quantized_training=True, recipe=recipe, **flags),
            model_compile_enabled=False,
        )
    assert not hasattr(model.model.layers[0].attention.wq_b, "_torchao_npu_config")


def test_dsa_rejects_routed_override_that_would_remove_weight_wrappers():
    pytest.importorskip("torchao_npu")
    from torchtitan.config.override import OverrideConfig

    from torchtitan_npu.config.configs import QuantizationExtensionConfig
    from torchtitan_npu.extensions.adaptor.torchao.converter import apply_quantization_converter
    from torchtitan_npu.models.glm5_2 import model_registry

    model = model_registry("smoke")
    with pytest.raises(ValueError, match="native routed experts"):
        apply_quantization_converter(
            model,
            QuantizationExtensionConfig(enable_quantized_training=True, recipe="all_mxfp8"),
            model_compile_enabled=False,
            override_config=OverrideConfig(imports=["torchtitan_npu.override.common.swiglu_group.asc"]),
        )
