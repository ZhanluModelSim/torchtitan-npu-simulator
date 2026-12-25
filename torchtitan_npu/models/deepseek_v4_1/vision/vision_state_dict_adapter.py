# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""State-dict adapter for the DeepSeek-V4.1-Flash vision path.

Only vision_encoder, aligner, and the three learned image-special embeddings
are mapped; the text decoder uses the shared V4.1 state-dict mapping.
"""

from __future__ import annotations

import re
from typing import Any

import torch

_SPECIAL_PARAM_NAMES = ("image_start", "image_end", "image_newline")


class DeepSeekV41VisionStateDictAdapter:
    _HF_EXACT = {"image_start", "image_end", "image_newline"}
    _HF_PREFIXES = ("vision.", "aligner.")
    _LOCAL_PREFIXES = ("vision_encoder.", "aligner.", "image_special_embeddings.")
    _HF_VL_BIAS = re.compile(r"^layers\.\d+\.ffn\.gate\.bias_vl$")
    _LOCAL_VL_BIAS = re.compile(r"^layers\.\d+\.feed_forward\.router\.bias_vl$")

    def __init__(
        self,
        *,
        patch_size: int | None = None,
        in_channels: int = 3,
    ):
        self.patch_size = patch_size
        self.in_channels = in_channels

    @classmethod
    def owns_hf_key(cls, key: str) -> bool:
        return key in cls._HF_EXACT or key.startswith(cls._HF_PREFIXES) or cls._HF_VL_BIAS.match(key) is not None

    @classmethod
    def owns_local_key(cls, key: str) -> bool:
        return key.startswith(cls._LOCAL_PREFIXES) or cls._LOCAL_VL_BIAS.match(key) is not None

    @staticmethod
    def _layer_prefix(index: str) -> str:
        return f"vision_encoder.layers.{index}"

    def to_hf(self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False) -> dict[str, Any]:
        if to_quantized_layout:
            raise ValueError("DeepSeek-V4.1-Flash vision path does not support quantized state-dict conversion")
        hf_state_dict: dict[str, Any] = {}
        qkv_parts: dict[tuple[str, str], dict[str, Any]] = {}

        simple_map = {
            "vision_encoder.patch_embed.weight": "vision.patch_embed.proj.weight",
            "vision_encoder.patch_embed.bias": "vision.patch_embed.proj.bias",
            "vision_encoder.norm.weight": "vision.norm.weight",
            "aligner.layers.0.w1.weight": "aligner.w1.weight",
            "aligner.layers.0.w1.bias": "aligner.w1.bias",
            "aligner.layers.0.w2.weight": "aligner.w2.weight",
            "aligner.layers.0.w2.bias": "aligner.w2.bias",
        }

        for key, value in state_dict.items():
            if self._LOCAL_VL_BIAS.match(key):
                hf_state_dict[key.replace(".feed_forward.router.", ".ffn.gate.")] = value
                continue
            if key == "image_special_embeddings.weight":
                if value.shape[0] != len(_SPECIAL_PARAM_NAMES):
                    raise ValueError(f"image_special_embeddings.weight must have {len(_SPECIAL_PARAM_NAMES)} rows")
                for row, name in enumerate(_SPECIAL_PARAM_NAMES):
                    hf_state_dict[name] = value[row]
                continue
            if key == "vision_encoder.patch_embed.weight" and self.patch_size is not None:
                expected_in_features = self.in_channels * self.patch_size * self.patch_size
                if value.ndim != 2 or value.shape[1] != expected_in_features:
                    raise ValueError(
                        "vision_encoder.patch_embed.weight must have shape "
                        f"[out_channels, {expected_in_features}], got {tuple(value.shape)}"
                    )
                # The released V4.1-Flash checkpoint stores patch_embed.proj as a
                # Linear weight [out_channels, in_channels * patch_size ** 2], not
                # a 4D Conv3d weight. Preserve that layout so HF checkpoint load
                # and export stay compatible with the original checkpoint.
                hf_state_dict["vision.patch_embed.proj.weight"] = value
                continue
            if key in simple_map:
                hf_state_dict[simple_map[key]] = value
                continue

            match = re.match(r"vision_encoder\.layers\.(\d+)\.(.+)", key)
            if match is None:
                continue
            index, suffix = match.groups()
            if suffix in ("attn.wq.weight", "attn.wk.weight", "attn.wv.weight"):
                name = suffix.split(".")[1]
                qkv_parts.setdefault((index, "weight"), {})[name] = value
            elif suffix in ("attn.wq.bias", "attn.wk.bias", "attn.wv.bias"):
                name = suffix.split(".")[1]
                qkv_parts.setdefault((index, "bias"), {})[name] = value
            elif suffix == "attn.proj.weight":
                hf_state_dict[f"vision.blocks.{index}.attn.wo.weight"] = value
            elif suffix == "attn.proj.bias":
                hf_state_dict[f"vision.blocks.{index}.attn.wo.bias"] = value
            elif suffix in (
                "norm1.weight",
                "norm2.weight",
            ):
                hf_state_dict[f"vision.blocks.{index}.{suffix}"] = value
            elif suffix == "mlp.linear_fc1.weight":
                hf_state_dict[f"vision.blocks.{index}.mlp.w1.weight"] = value.flatten(0, 1)
            elif suffix == "mlp.linear_fc2.weight":
                hf_state_dict[f"vision.blocks.{index}.mlp.w2.weight"] = value

        for (index, suffix), parts in qkv_parts.items():
            if set(parts) == {"wq", "wk", "wv"}:
                hf_state_dict[f"vision.blocks.{index}.attn.wqkv.{suffix}"] = torch.cat(
                    [parts["wq"], parts["wk"], parts["wv"]], dim=0
                )
        return hf_state_dict

    def from_hf(self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("DeepSeek-V4.1-Flash vision path does not support quantized state-dict conversion")
        tt_state_dict: dict[str, Any] = {}
        special_parts: dict[str, Any] = {}

        for key, value in hf_state_dict.items():
            if self._HF_VL_BIAS.match(key):
                tt_state_dict[key.replace(".ffn.gate.", ".feed_forward.router.")] = value
                continue
            if key in _SPECIAL_PARAM_NAMES:
                special_parts[key] = value
                continue
            if key.startswith("aligner."):
                tt_state_dict[key.replace("aligner.", "aligner.layers.0.", 1)] = value
                continue
            if key == "vision.patch_embed.proj.weight":
                expected_in_features = self.in_channels * self.patch_size * self.patch_size if self.patch_size else None
                if value.ndim != 2 or (expected_in_features is not None and value.shape[1] != expected_in_features):
                    raise ValueError(
                        "vision.patch_embed.proj.weight must use the released 2D Linear layout "
                        f"[out_channels, in_channels * patch_size ** 2], got {tuple(value.shape)}"
                    )
                tt_state_dict["vision_encoder.patch_embed.weight"] = value
                continue
            if key == "vision.patch_embed.proj.bias":
                tt_state_dict["vision_encoder.patch_embed.bias"] = value
                continue
            if key == "vision.norm.weight":
                tt_state_dict["vision_encoder.norm.weight"] = value
                continue

            match = re.match(r"vision\.blocks\.(\d+)\.(.+)", key)
            if match is None:
                continue
            index, suffix = match.groups()
            prefix = self._layer_prefix(index)
            if suffix in ("attn.wqkv.weight", "attn.wqkv.bias"):
                kind = suffix.rsplit(".", 1)[1]
                q, k, v = value.chunk(3, dim=0)
                tt_state_dict[f"{prefix}.attn.wq.{kind}"] = q
                tt_state_dict[f"{prefix}.attn.wk.{kind}"] = k
                tt_state_dict[f"{prefix}.attn.wv.{kind}"] = v
            elif suffix == "attn.wo.weight":
                tt_state_dict[f"{prefix}.attn.proj.weight"] = value
            elif suffix == "attn.wo.bias":
                tt_state_dict[f"{prefix}.attn.proj.bias"] = value
            elif suffix in ("norm1.weight", "norm2.weight"):
                tt_state_dict[f"{prefix}.{suffix}"] = value
            elif suffix == "mlp.w1.weight":
                if value.shape[0] % 2 != 0:
                    raise ValueError(f"{key} must have an even first dimension for gate/up")
                tt_state_dict[f"{prefix}.mlp.linear_fc1.weight"] = value.reshape(
                    2, value.shape[0] // 2, *value.shape[1:]
                )
            elif suffix == "mlp.w2.weight":
                tt_state_dict[f"{prefix}.mlp.linear_fc2.weight"] = value

        if set(special_parts) == set(_SPECIAL_PARAM_NAMES):
            tt_state_dict["image_special_embeddings.weight"] = torch.stack(
                [special_parts[name] for name in _SPECIAL_PARAM_NAMES], dim=0
            )
        return tt_state_dict
