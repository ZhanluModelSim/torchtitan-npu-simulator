# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from typing import cast

from datasets import load_dataset
from torch.utils.data import IterableDataset
from torchtitan.components.dataloader import ParallelAwareDataloader
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.hf_datasets.text_datasets import ChatDataLoader, ChatDataset

from .tokenizer import CheckpointTokenizer


class Qwen4ChatDataset(ChatDataset):
    def _tokenize_sample(self, sample):
        tokenizer = cast("CheckpointTokenizer", self._tokenizer)
        token_ids, labels = tokenizer.encode_chat_with_labels(self._sample_processor(sample), tools=sample.get("tools"))
        labels = labels[1:]
        if len(labels) > self.seq_len or not any(label != IGNORE_INDEX for label in labels):
            return None
        return token_ids[:-1], labels


class FixedChatPack(IterableDataset):
    """Repeat one pack per data-parallel rank for an overfitting check."""

    def __init__(self, dataset):
        self.pack = next(iter(dataset), None)
        if self.pack is None or not self.pack[1].ne(IGNORE_INDEX).any():
            raise ValueError("A fixed Qwen4 pack requires supervised assistant tokens")

    def __iter__(self):
        while True:
            yield self.pack


class Qwen4ChatDataLoader(ParallelAwareDataloader):
    """Pack conversations with token IDs and supervision from the official encoder."""

    @dataclass(kw_only=True, slots=True)
    class Config(ChatDataLoader.Config):
        repeat_first_pack: bool = False

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: CheckpointTokenizer,
        seq_len: int,
        local_batch_size: int,
        snapshot_every_n_steps: int | None = 1,
        **kwargs,
    ):
        dataset_path = config.dataset_path
        if dataset_path is None:
            raise ValueError("Qwen4 chat training requires a dataset path")
        dataset = load_dataset(dataset_path, **config.load_dataset_kwargs)
        chat = Qwen4ChatDataset(
            dataset=dataset,
            tokenizer=tokenizer,
            sample_processor=config.sample_processor,
            seq_len=seq_len,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            infinite=config.infinite and not config.repeat_first_pack,
        )
        super().__init__(
            FixedChatPack(chat) if config.repeat_first_pack else chat,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            num_workers=config.num_workers,
            persistent_workers=config.persistent_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor,
            snapshot_every_n_steps=snapshot_every_n_steps,
            batch_size=local_batch_size,
        )
