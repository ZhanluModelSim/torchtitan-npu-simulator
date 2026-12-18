# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Strict HF safetensors import for native BERT, including sharded checkpoints."""

import logging
from typing import Any

import torch
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torchtitan.models.base.state_dict_adapter import BaseStateDictAdapter

from .pretrained import read_bert_config, validate_architecture

logger = logging.getLogger(__name__)


class BertStateDictAdapter(BaseStateDictAdapter):
    def __init__(self, model_config, hf_assets_path: str | None):
        self.model_config = model_config
        self.hf_assets_path = hf_assets_path
        self.fqn_to_index_mapping = None
        self._mapping: dict[str, str] | None = None
        self._retained: dict[str, Any] = {}

    def prepare_load(self, state_dict: dict[str, Any], path: str, *, load_classifier: bool) -> None:
        hf_config = read_bert_config(path)
        validate_architecture(self.model_config, hf_config)
        if "cls.predictions.decoder.weight" in state_dict and not hf_config.get("tie_word_embeddings", True):
            raise ValueError("BERT pretraining requires an HF checkpoint with tie_word_embeddings=true")
        reader = self.get_hf_storage_reader(path)
        metadata = reader.read_metadata().state_dict_metadata
        prefix = "bert." if "bert.embeddings.word_embeddings.weight" in metadata else ""
        mapping = {}
        retained = {}
        for name, tensor in state_dict.items():
            if name.startswith("classifier.") and not load_classifier:
                retained[name] = tensor
                continue
            if name.startswith("bert."):
                hf_name = prefix + name.removeprefix("bert.")
                hf_name = hf_name.replace(".self_attention.", ".self.").replace(".layer_norm.", ".LayerNorm.")
            elif name.startswith("cls."):
                # BERT pre-training checkpoints keep MLM and NSP heads under
                # ``cls`` regardless of whether the encoder has a ``bert`` prefix.
                hf_name = name.replace(".layer_norm.", ".LayerNorm.")
                if name == "cls.predictions.decoder.weight":
                    hf_name = prefix + "embeddings.word_embeddings.weight"
                elif name == "cls.predictions.decoder.bias" and hf_name not in metadata:
                    hf_name = "cls.predictions.bias"
            elif name.startswith("classifier."):
                hf_name = name
            else:
                raise ValueError(f"Unsupported BERT parameter in HF import: {name}")
            if hf_name not in metadata:
                # The original Google BERT checkpoints use gamma/beta names
                # for LayerNorm parameters, while newer Transformers exports
                # commonly use weight/bias. Keep the native model names stable
                # and accept both established HF spellings.
                if hf_name.endswith(".LayerNorm.weight"):
                    alternate_hf_name = hf_name.removesuffix(".weight") + ".gamma"
                elif hf_name.endswith(".LayerNorm.bias"):
                    alternate_hf_name = hf_name.removesuffix(".bias") + ".beta"
                else:
                    alternate_hf_name = None
                if alternate_hf_name is None or alternate_hf_name not in metadata:
                    raise ValueError(f"Missing pretrained BERT parameter: {hf_name}; refusing partial encoder loading")
                hf_name = alternate_hf_name
            info = metadata[hf_name]
            shape = getattr(tensor, "global_shape", tensor.shape)
            if tuple(info.size) != tuple(shape):  # pyrefly: ignore [missing-attribute, bad-argument-type]
                # pyrefly: ignore [missing-attribute, bad-argument-type]
                raise ValueError(f"Shape mismatch for {hf_name}: HF {tuple(info.size)}, model {tuple(shape)}")
            info_dtype = info.properties.dtype  # pyrefly: ignore [missing-attribute]
            if not torch.empty((), dtype=info_dtype).is_floating_point():
                raise ValueError(f"Expected floating-point pretrained parameter: {hf_name}")
            mapping[name] = hf_name
        self._mapping = mapping
        self._retained = retained
        task_head_status = (
            "pretraining heads loaded"
            if any(name.startswith("cls.") for name in state_dict)
            else ("classifier loaded" if load_classifier else "classifier random initialization")
        )
        logger.info(
            "BERT HF import: %d tensors; %s",
            len(mapping),
            task_head_status,
        )

    def to_hf(self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False) -> dict[str, Any]:
        # DCP also calls to_hf to construct its HF *read* destination tensors.
        if to_quantized_layout:
            raise ValueError("BERT HF import requires floating-point weights")
        if self._mapping is None:
            raise RuntimeError("BERT supports prepared HF imports only; HF export is not implemented")
        return {hf_name: state_dict[name] for name, hf_name in self._mapping.items()}

    def from_hf(self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False) -> dict[str, Any]:
        if is_quantized_layout:
            raise ValueError("BERT HF import requires floating-point weights")
        if self._mapping is None or set(hf_state_dict) != set(self._mapping.values()):
            raise ValueError("HF BERT import does not match the validated read plan")
        result = {name: hf_state_dict[hf_name] for name, hf_name in self._mapping.items()}
        result.update(self._retained)
        self._mapping, self._retained = None, {}
        return result

    def get_hf_storage_reader(  # pyrefly: ignore [bad-override]
        self, path: str, from_quantized: bool = False, *, thread_count: int | None = None
    ) -> HuggingFaceStorageReader:
        if from_quantized:
            raise ValueError("BERT high-precision training requires floating-point HF weights")
        return HuggingFaceStorageReader(path, thread_count=1 if thread_count is None else thread_count)
