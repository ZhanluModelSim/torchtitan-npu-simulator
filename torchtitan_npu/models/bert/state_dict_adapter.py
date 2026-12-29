# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Strict HF safetensors import for native BERT, including sharded checkpoints."""

import logging
from pathlib import Path
from typing import Any

import torch
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torchtitan.models.base.state_dict_adapter import BaseStateDictAdapter

from .hf_config import hf_forward_settings, read_bert_config, validate_architecture
from .tokenizer import read_bert_vocab

logger = logging.getLogger(__name__)


class BertStateDictAdapter(BaseStateDictAdapter):
    def __init__(self, model_config, hf_assets_path: str | None):
        self.model_config = model_config
        self.hf_assets_path = hf_assets_path
        self.fqn_to_index_mapping = None
        self._mapping: dict[str, str] | None = None
        self._retained: dict[str, Any] = {}

    def prepare_load(self, state_dict: dict[str, Any], path: str, *, load_head: bool | None) -> dict:
        hf_config = read_bert_config(path)
        validate_architecture(self.model_config, hf_config)
        embeddings = self.model_config.bert.embeddings
        for key, expected in (
            ("vocab_size", embeddings.word_embeddings.num_embeddings),
            ("max_position_embeddings", embeddings.position_embeddings.num_embeddings),
            ("type_vocab_size", embeddings.token_type_embeddings.num_embeddings),
            ("pad_token_id", embeddings.word_embeddings.padding_idx),
        ):
            if hf_config.get(key, 0) != expected:
                raise ValueError(f"HF tokenizer assets and pretrained weights disagree on {key}")
        forward = hf_forward_settings(hf_config)
        weights = Path(path).resolve()
        assets = Path(self.hf_assets_path).resolve() if self.hf_assets_path else weights
        if weights != assets and read_bert_vocab(weights) != read_bert_vocab(assets):
            raise ValueError(f"BERT token-to-ID mappings differ between {weights} and {assets}")
        reader = self.get_hf_storage_reader(path)
        metadata = reader.read_metadata().state_dict_metadata
        prefix = "bert." if "bert.embeddings.word_embeddings.weight" in metadata else ""
        hf_head_names = {name for name in metadata if name.startswith("qa_outputs.")}
        if load_head is None:
            load_head = bool(hf_head_names)
        mapping = {}
        retained = {}
        for name, tensor in state_dict.items():
            if name.startswith("qa_outputs.") and not load_head:
                retained[name] = tensor
                continue
            if name.startswith("bert."):
                hf_name = prefix + name.removeprefix("bert.")
                hf_name = hf_name.replace(".self_attention.", ".self.").replace(".layer_norm.", ".LayerNorm.")
            elif name.startswith("qa_outputs."):
                hf_name = name
            else:
                raise ValueError(f"Unsupported BERT parameter in HF import: {name}")
            if hf_name not in metadata:
                # BERT's pooler is not part of the standard
                # ``BertForQuestionAnswering`` checkpoint.  It remains in the
                # native model for compatibility with the pretraining encoder
                # and native DCP checkpoints, but is optional for HF imports.
                if name.startswith("bert.pooler."):
                    retained[name] = tensor
                    continue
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
        # Only freshly initialized parameters are retained. Preserve their random draws
        # when a separate source specifies a different normal initialization scale.
        scale = hf_config.get("initializer_range", 0.02) / self.model_config.initializer_range
        if scale != 1.0:
            for name, value in retained.items():
                if name.endswith(".weight"):
                    retained[name] = value * scale
        self._mapping = mapping
        self._retained = retained
        task_head_status = (
            "question-answering head loaded"
            if any(name.startswith("qa_outputs.") for name in mapping)
            else "question-answering head random initialization"
        )
        logger.info(
            "BERT HF import: %d tensors; %s",
            len(mapping),
            task_head_status,
        )
        return forward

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
