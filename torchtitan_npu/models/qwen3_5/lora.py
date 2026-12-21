# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Qwen dense-text LoRA using the upstream TorchTitan transform."""

import math
from dataclasses import dataclass

from torchtitan.config import derive
from torchtitan.config.transform import LoRATransform
from torchtitan.models.common.linear import Linear

from . import Qwen35TextModel
from .peft_adapter import QWEN_DENSE_LORA_TARGETS, QwenPEFTAdapter


class Qwen35LoRAModel(Qwen35TextModel):
    """Select PEFT conversion only for LoRA text recipes."""

    state_dict_adapter_cls = QwenPEFTAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35TextModel.Config):
        pass


def apply_qwen_dense_lora(model_config: Qwen35TextModel.Config, *, rank: int = 64, alpha: float = 128.0):
    if type(rank) is not int or rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive and finite.")
    targets = [
        name
        for name, _, _, _ in model_config.traverse(Linear.Config, recurse=True)
        if any(name.endswith("." + target) for target in QWEN_DENSE_LORA_TARGETS)
    ]
    # Three separate dense FFN projections per layer, plus the four regular
    # attention projections. GDN and all other base parameters remain frozen.
    if not targets or not all(
        any(name.endswith("." + target) for name in targets) for target in QWEN_DENSE_LORA_TARGETS
    ):
        raise ValueError("Qwen LoRA requires separated dense FFN and regular-attention projections.")
    model = derive(model_config, Qwen35LoRAModel.Config)
    transformed = LoRATransform(rank=rank, alpha=alpha, target_modules=targets).transform(model)
    assert isinstance(transformed, Qwen35LoRAModel.Config)
    return transformed
