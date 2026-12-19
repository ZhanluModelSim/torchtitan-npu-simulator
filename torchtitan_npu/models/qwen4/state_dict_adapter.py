# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, cast

from safetensors import safe_open
from torchtitan.protocols.state_dict_adapter import StateDictAdapter

from .expert_checkpoint import pack_experts, unpack_experts
from .ple_checkpoint import restore_ple_weight, split_ple_weight

if TYPE_CHECKING:
    from .model import Qwen4Model


class Qwen4StateDictAdapter(StateDictAdapter):
    """Map native packed and Transformers save_pretrained expert layouts."""

    def __init__(self, model_config: "Qwen4Model.Config", hf_assets_path):
        source = model_config.weight_path or hf_assets_path
        super().__init__(model_config, source)
        self.split_layers = set()
        self.ple_parts = {}
        self.composite = model_config.composite_checkpoint
        if not source:
            return
        root = Path(source)
        index = root / "model.safetensors.index.json"
        names = []
        if index.is_file():
            names = json.loads(index.read_text(encoding="utf-8"))["weight_map"].keys()
        elif (root / "model.safetensors").is_file():
            with safe_open(root / "model.safetensors", framework="pt", device="cpu") as shard:
                names = list(shard.keys())
        if names:
            self.composite = any(name.startswith("model.language_model.") for name in names)
        part_numbers = {}
        for name in names:
            match = re.fullmatch(r"(model\..*\.ngram_embedding)\.shard_(\d+)\.weight", name)
            if match:
                part_numbers.setdefault(match[1], set()).add(int(match[2]))
            if name.startswith("model.") and name.endswith(".mlp.experts.0.gate_proj.weight"):
                self.split_layers.add(name.removesuffix(".0.gate_proj.weight"))

        expected_parts = model_config.text_config().split_ngram_parts
        for prefix, parts in part_numbers.items():
            if parts != set(range(expected_parts)):
                raise ValueError(f"Incomplete PLE table {prefix}: expected shards 0 through {expected_parts - 1}")
            self.ple_parts[prefix] = expected_parts

    def to_hf(self, state_dict):
        model_config = cast("Qwen4Model.Config", self.model_config)
        output = {}
        for name, value in state_dict.items():
            if name == "lm_head.weight" and model_config.text_config().tie_word_embeddings:
                continue
            if self.composite and name.startswith("model."):
                name = "model.language_model." + name.removeprefix("model.")
            prefix, _, kind = name.rpartition(".")
            if kind == "weight" and prefix in self.ple_parts:
                count = self.ple_parts[prefix]
                for i, part in enumerate(split_ple_weight(value, count)):
                    output[f"{prefix}.shard_{i}.weight"] = part
                continue
            if prefix not in self.split_layers or kind not in {"gate_up_proj", "down_proj"}:
                output[name] = value
                continue
            unpack_experts(output, prefix, kind, value)
        return output

    def from_hf(self, hf_state_dict):
        state = dict(hf_state_dict)
        cfg = cast("Qwen4Model.Config", self.model_config).text_config()
        for prefix, count in self.ple_parts.items():
            parts = [state.pop(f"{prefix}.shard_{i}.weight") for i in range(count)]
            state[f"{prefix}.weight"] = restore_ple_weight(parts)
        for prefix in self.split_layers:
            for kind in ("down_proj", "gate_up_proj"):
                state[f"{prefix}.{kind}"] = pack_experts(state, prefix, kind, cfg.num_experts)
        if self.composite:
            state = {
                ("model." + k.removeprefix("model.language_model.") if k.startswith("model.language_model.") else k): v
                for k, v in state.items()
                if k.startswith("model.language_model.") or k == "lm_head.weight"
            }
        if cfg.tie_word_embeddings and "model.embed_tokens.weight" in state:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        return state
