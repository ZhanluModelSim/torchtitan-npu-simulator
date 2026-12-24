# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Any, cast

import tyro
from datasets import Dataset, load_dataset
from torchtitan.components.dataloader import ParallelAwareDataloader
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import BaseTokenizer, HuggingFaceTokenizer
from torchtitan.hf_datasets.text_datasets import ChatDataLoader, ChatDataset

from torchtitan_npu.patches.torchtitan.hf_datasets.text_datasets import pad_segments_to_multiple

from .vision.language_encoder import DeepSeekV41VisionLanguageEncoder, ReasoningEffort, ThinkingMode


def _contains_image(value: Any) -> bool:
    if isinstance(value, list):
        return any(_contains_image(item) for item in value)
    if isinstance(value, dict):
        return value.get("type") in ("image", "image_url") or _contains_image(value.get("content"))
    return False


def _text_messages(value: Any) -> list[dict[str, Any]]:
    messages = json.loads(value) if isinstance(value, str) else value
    if not isinstance(messages, list) or any(not isinstance(message, dict) for message in messages):
        raise ValueError("V4.1 text SFT requires a list of messages")
    aliases = {"developer": "system", "last_reminder": "latest_reminder"}
    normalized = []
    for message in messages:
        role = message.get("role")
        role = aliases.get(role, role)
        if role not in {"system", "user", "assistant", "tool", "latest_reminder"}:
            raise ValueError(f"Unsupported DeepSeek V4.1 role: {role!r}")
        if _contains_image(message.get("content")) or _contains_image(message.get("content_blocks")):
            raise ValueError("V4.1 text SFT requires text-only messages")
        normalized.append({**{key: item for key, item in message.items() if item is not None}, "role": role})
    return normalized


def sft_messages(sample: dict[str, Any]) -> list[dict[str, Any]]:
    return _text_messages(sample["messages"])


class DeepSeekV41ChatDataset(ChatDataset):
    def __init__(
        self, *args, encoder_factory: Callable[[], DeepSeekV41VisionLanguageEncoder], per_doc_alignment: int, **kwargs
    ):
        super().__init__(*args, **kwargs)
        if per_doc_alignment < 1 or self.seq_len % per_doc_alignment:
            raise ValueError("seq_len must be a multiple of a positive per_doc_alignment")
        if isinstance(self._data, Dataset) and len(self._data) == 0:
            raise ValueError("V4.1 text SFT data shard is empty")
        self.per_doc_alignment = per_doc_alignment
        self._encoder_factory = encoder_factory
        self._encoder: DeepSeekV41VisionLanguageEncoder | None = None
        self._scanning_empty_shard = False

    def _tokenize_sample(self, sample: dict[str, Any]) -> tuple[list[int], list[int]] | None:
        if self._sample_idx == 0:
            self._scanning_empty_shard = True
        messages = self._sample_processor(sample)
        if not any(message["role"] == "assistant" for message in messages):
            raise ValueError("V4.1 text SFT requires an assistant turn")
        tools = sample.get("tools")
        if isinstance(tools, str):
            tools = json.loads(tools)
        if tools:
            if messages[0]["role"] == "system":
                messages[0]["tools"] = tools
            else:
                messages.insert(0, {"role": "system", "content": "", "tools": tools})
        context = _text_messages(sample["context"]) if sample.get("context") else None
        if self._encoder is None:
            self._encoder = self._encoder_factory()
        _, tokens, mask, image_positions, images = self._encoder.encode_messages_with_assistant_mask(
            messages, cast("HuggingFaceTokenizer", self._tokenizer), context=context
        )
        if image_positions or images:
            raise ValueError("V4.1 text SFT requires text-only messages")
        if len(tokens) - 1 > self.seq_len or not any(mask[1:]):
            if (
                self.infinite
                and self._scanning_empty_shard
                and isinstance(self._data, Dataset)
                and self._sample_idx == len(self._data) - 1
            ):
                raise ValueError("V4.1 text SFT data shard has no valid samples")
            return None
        self._scanning_empty_shard = False
        inputs = tokens[:-1]
        labels = [token if keep else IGNORE_INDEX for token, keep in zip(tokens[1:], mask[1:], strict=True)]
        return pad_segments_to_multiple((inputs, labels), multiple=self.per_doc_alignment)

    def state_dict(self):
        # The worker can refill mutable packing buffers before its snapshot is serialized.
        return {key: value.copy() if isinstance(value, list) else value for key, value in super().state_dict().items()}

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._scanning_empty_shard = False


class DeepSeekV41ChatDataLoader(ChatDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(ChatDataLoader.Config):
        dataset: str = "json"
        sample_processor: Annotated[Callable, tyro.conf.Suppress] = sft_messages
        per_doc_alignment: int = 1
        thinking_mode: ThinkingMode = "chat"
        drop_thinking: bool = True
        add_default_bos_token: bool = True
        reasoning_effort: ReasoningEffort | None = None

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        seq_len: int,
        local_batch_size: int,
        snapshot_every_n_steps: int | None = 1,
        **kwargs,
    ):
        if not isinstance(tokenizer, HuggingFaceTokenizer):
            raise TypeError("V4.1 text SFT requires HuggingFaceTokenizer")
        if config.load_dataset_kwargs.keys() & {"data_files", "split"}:
            raise ValueError("Use dataset_path for V4.1 text SFT; data_files and split are reserved")
        dataset = DeepSeekV41ChatDataset(
            dataset=load_dataset(
                config.dataset,
                data_files=config.dataset_path,
                split="train",
                **config.load_dataset_kwargs,
            ),
            tokenizer=tokenizer,
            sample_processor=config.sample_processor,
            seq_len=seq_len,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            infinite=config.infinite,
            per_doc_alignment=config.per_doc_alignment,
            encoder_factory=partial(
                DeepSeekV41VisionLanguageEncoder,
                str(Path(tokenizer.tokenizer_path) / "encoding" / "encoding.py"),
                thinking_mode=config.thinking_mode,
                drop_thinking=config.drop_thinking,
                add_default_bos_token=config.add_default_bos_token,
                reasoning_effort=config.reasoning_effort,
            ),
        )
        ParallelAwareDataloader.__init__(
            self,
            dataset,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            num_workers=config.num_workers,
            persistent_workers=config.persistent_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor,
            snapshot_every_n_steps=snapshot_every_n_steps,
            batch_size=local_batch_size,
        )
