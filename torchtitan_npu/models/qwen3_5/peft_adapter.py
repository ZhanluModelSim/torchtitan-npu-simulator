# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Standard PEFT state conversion for Qwen dense-text LoRA."""

import math
import re
from typing import Any, Protocol, runtime_checkable

import torch
from torchtitan.models.common.linear import Linear

from . import Qwen35TextModel, Qwen35TextStateDictAdapter

_PEFT_MODULES = {
    "feed_forward.w1": "mlp.gate_proj",
    "feed_forward.w2": "mlp.down_proj",
    "feed_forward.w3": "mlp.up_proj",
    "attention.wq": "self_attn.q_proj",
    "attention.wk": "self_attn.k_proj",
    "attention.wv": "self_attn.v_proj",
    "attention.wo": "self_attn.o_proj",
}
QWEN_DENSE_LORA_TARGETS = tuple(_PEFT_MODULES)

_ADAPTER = re.compile(r"^layers\.(\d+)\.(.+)\.lora_([ab])\.weight$")
_PEFT = re.compile(
    r"^base_model\.model\.model(?:\.language_model)?\.layers\.(\d+)\.(.+)\.lora_([AB])(?:\.default)?\.weight$"
)


def is_lora_parameter(name: str) -> bool:
    return any(part in {"lora_a", "lora_b", "lora_A", "lora_B"} for part in name.split("."))


def native_to_peft(name: str, *, language_prefix: str = "model.language_model") -> str:
    match = _ADAPTER.fullmatch(name)
    if match is None or match[2] not in _PEFT_MODULES:
        raise ValueError(f"Unsupported Qwen adapter parameter: {name}")
    if language_prefix not in {"model", "model.language_model"}:
        raise ValueError(f"Unsupported Qwen HF language prefix: {language_prefix}")
    return (
        f"base_model.model.{language_prefix}.layers.{match[1]}.{_PEFT_MODULES[match[2]]}.lora_{match[3].upper()}.weight"
    )


def peft_to_native(name: str) -> str:
    match = _PEFT.fullmatch(name)
    inverse = {value: key for key, value in _PEFT_MODULES.items()}
    if match is None or match[2] not in inverse:
        raise ValueError(f"Unsupported Qwen PEFT parameter: {name}")
    return f"layers.{match[1]}.{inverse[match[2]]}.lora_{match[3].lower()}.weight"


@runtime_checkable
class _LoRAProjection(Protocol):
    """Fields supplied by TorchTitan's dynamically generated LoRA linear configs."""

    in_features: int
    out_features: int
    rank: int
    alpha: float


class QwenPEFTAdapter(Qwen35TextStateDictAdapter):
    """PEFT conversion from the actual native LoRA projection configurations."""

    def __init__(self, model_config: Qwen35TextModel.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self._lora_configs = {
            name: config
            for name, config, _, _ in model_config.traverse(Linear.Config, recurse=True)
            if isinstance(config, _LoRAProjection)
        }

    def to_hf(self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False) -> dict[str, Any]:
        base_state = {key: value for key, value in state_dict.items() if not is_lora_parameter(key)}
        return super().to_hf(base_state, to_quantized_layout=to_quantized_layout)

    def adapter_shapes(self) -> dict[str, tuple[int, int]]:
        shapes = {}
        for name, config in self._lora_configs.items():
            shapes[f"{name}.lora_a.weight"] = (config.rank, config.in_features)
            shapes[f"{name}.lora_b.weight"] = (config.out_features, config.rank)
        if not shapes:
            raise ValueError("The model has no standard Qwen LoRA adapters.")
        return shapes

    def _validate_state(self, state_dict):
        expected = self.adapter_shapes()
        if set(state_dict) != set(expected):
            missing = sorted(set(expected) - set(state_dict))
            extra = sorted(set(state_dict) - set(expected))
            raise ValueError(f"Qwen LoRA target set mismatch: missing={missing[:4]}, unexpected={extra[:4]}")
        for name, shape in expected.items():
            value = state_dict[name]
            if tuple(value.shape) != shape or not value.is_floating_point() or not torch.isfinite(value).all().item():
                raise ValueError(f"Invalid Qwen adapter tensor: {name}")

    def to_peft(self, state_dict):
        adapters = {name: value for name, value in state_dict.items() if is_lora_parameter(name)}
        self._validate_state(adapters)
        return {
            native_to_peft(name, language_prefix=self.hf_language_model_prefix): value.contiguous()
            for name, value in adapters.items()
        }

    def from_peft(self, state_dict):
        adapters = {}
        for name, value in state_dict.items():
            native_name = peft_to_native(name)
            if native_name in adapters:
                raise ValueError(f"Duplicate Qwen PEFT adapter target: {native_name}")
            adapters[native_name] = value
        self._validate_state(adapters)
        return adapters

    def peft_adapter_config(self, *, base_model_name_or_path=None):
        if not self._lora_configs:
            raise ValueError("The model has no standard Qwen LoRA adapters.")
        configs = tuple(self._lora_configs.values())
        rank, alpha = configs[0].rank, configs[0].alpha
        if type(rank) is not int or rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Qwen PEFT requires a positive rank and finite positive alpha.")
        if any(config.rank != rank or config.alpha != alpha for config in configs):
            raise ValueError("PEFT export requires a shared adapter rank and alpha.")
        target_modules = sorted(
            native_to_peft(f"{name}.lora_a.weight", language_prefix=self.hf_language_model_prefix)
            .removeprefix("base_model.model.")
            .removesuffix(".lora_A.weight")
            for name in self._lora_configs
        )
        return {
            "base_model_name_or_path": base_model_name_or_path or self.hf_assets_path or "",
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": rank,
            "lora_alpha": alpha,
            "bias": "none",
            "lora_dropout": 0.0,
            "inference_mode": True,
            "target_modules": target_modules,
            "fan_in_fan_out": False,
            "use_dora": False,
            "use_rslora": False,
        }

    def validate_peft_config(self, config):
        expected = self.peft_adapter_config()
        alpha = config.get("lora_alpha")
        dropout = config.get("lora_dropout", 0)
        if (
            config.get("peft_type") != "LORA"
            or config.get("task_type", "CAUSAL_LM") != "CAUSAL_LM"
            or config.get("bias", "none") != "none"
            or type(config.get("r")) is not int
            or config["r"] != expected["r"]
            or type(alpha) not in (int, float)
            or alpha != expected["lora_alpha"]
            or type(dropout) not in (int, float)
            or dropout != 0
        ):
            raise ValueError("PEFT rank, alpha and configuration must match Qwen standard LoRA.")
        for key in (
            "use_rslora",
            "use_dora",
            "use_qalora",
            "fan_in_fan_out",
            "lora_bias",
            "modules_to_save",
            "rank_pattern",
            "alpha_pattern",
            "target_parameters",
        ):
            if config.get(key):
                raise ValueError(f"Unsupported Qwen PEFT option: {key}")
        targets = config.get("target_modules")
        expected_targets = expected["target_modules"]
        if isinstance(targets, str):
            try:
                pattern = re.compile(targets)
            except re.error as error:
                raise ValueError("Invalid PEFT target module pattern.") from error
            if not all(pattern.fullmatch(name) for name in expected_targets):
                raise ValueError("PEFT target modules must match the loaded Qwen HF layout.")
        elif not isinstance(targets, (list, tuple)) or not targets or any(not isinstance(t, str) for t in targets):
            raise ValueError("PEFT target modules must be a list of names or a regular expression.")
        elif not (
            all(any(name == target or name.endswith("." + target) for target in targets) for name in expected_targets)
            and all(
                any(name == target or name.endswith("." + target) for name in expected_targets) for target in targets
            )
        ):
            raise ValueError("PEFT target modules must match the loaded Qwen HF layout.")
