# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Feature-based SQuAD v1.1/v2.0 batches for BERT fine-tuning."""

import hashlib
import logging
import random
import struct
from dataclasses import dataclass
from pathlib import Path

import torch
from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.data.types import TrainingMicrobatch

from .squad import build_features
from .tokenizer import BertTokenizer

logger = logging.getLogger(__name__)


class BertQuestionAnsweringDataLoader(BaseDataLoader):
    """Feature-based SQuAD v1.1/v2.0 loader with sliding context windows."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        dataset_path: str | None = None
        max_query_length: int = 64
        doc_stride: int = 128
        max_answer_length: int = 30
        version_2_with_negative: bool | None = None
        shuffle: bool = True
        seed: int = 42
        infinite: bool = True
        drop_last: bool = True
        include_metadata: bool = False

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BertTokenizer,
        seq_len: int,
        local_batch_size: int,
        training: bool = True,
        **kwargs,
    ):
        del kwargs
        if not config.dataset_path:
            raise ValueError("SQuAD requires dataset_path")
        if not 0 <= dp_rank < dp_world_size or local_batch_size <= 0:
            raise ValueError("Invalid SQuAD rank or batch size")
        if not isinstance(tokenizer, BertTokenizer):
            raise TypeError("SQuAD requires BertTokenizer")
        if config.max_query_length <= 0 or config.doc_stride <= 0 or config.max_answer_length <= 0:
            raise ValueError("SQuAD max_query_length, doc_stride and max_answer_length must be positive")
        self.config = config
        self.dp_world_size, self.dp_rank = dp_world_size, dp_rank
        self.batch_size = local_batch_size
        self._rank_key = f"dp_rank_{dp_rank}"
        self.examples, self.features, self.version_2_with_negative = build_features(
            config.dataset_path,
            tokenizer,
            max_seq_length=seq_len,
            doc_stride=config.doc_stride,
            max_query_length=config.max_query_length,
            training=training,
            version_2_with_negative=config.version_2_with_negative,
        )
        global_batch = local_batch_size * dp_world_size
        self.num_batches = (
            len(self.features) // global_batch
            if config.drop_last
            else (len(self.features) + global_batch - 1) // global_batch
        )
        if self.num_batches == 0:
            raise ValueError("SQuAD dataset must contain at least one global batch")
        self.epoch = self.batch_index = 0
        input_signature = hashlib.sha256(
            repr(
                (
                    hashlib.sha256(Path(config.dataset_path).read_bytes()).hexdigest(),
                    hashlib.sha256(tokenizer.tokenizer.to_str().encode()).hexdigest(),
                    seq_len,
                    config.max_query_length,
                    config.doc_stride,
                    config.max_answer_length,
                    self.version_2_with_negative,
                    config.shuffle,
                    config.seed,
                    config.drop_last,
                    dp_world_size,
                    local_batch_size,
                )
            ).encode()
        ).hexdigest()
        # Hash the ordered training rows as well as their source. Filtering a question
        # can change the meaning of every subsequent batch index in the same JSON.
        feature_hash = hashlib.sha256()
        pack_tokens = struct.Struct(f"<{seq_len}I").pack
        for feature in self.features:
            question_id = self.examples[feature.example_index].example_id
            feature_hash.update(repr((question_id, feature.start_position, feature.end_position)).encode())
            feature_hash.update(pack_tokens(*feature.input_ids))
            feature_hash.update(bytes(feature.token_type_ids))
            feature_hash.update(bytes(feature.attention_mask))
        self.signature = f"{input_signature}:{feature_hash.hexdigest()}"
        logger.info(
            "SQuAD data: %d examples, %d features, %d global batches/epoch, v2=%s, rank %d/%d",
            len(self.examples),
            len(self.features),
            self.num_batches,
            self.version_2_with_negative,
            dp_rank,
            dp_world_size,
        )

    def _rank_batches(self):
        global_batch = self.batch_size * self.dp_world_size
        offset = self.dp_rank * self.batch_size
        while True:
            order = list(range(len(self.features)))
            if self.config.shuffle:
                random.Random(self.config.seed + self.epoch).shuffle(order)
            while self.batch_index < self.num_batches:
                global_start = self.batch_index * global_batch
                start = global_start + offset
                end = start + self.batch_size
                self.batch_index += 1
                yield order[start:end], order[0], min(global_batch, len(order) - global_start)
            if not self.config.infinite:
                return
            self.epoch += 1
            self.batch_index = 0

    def validation_batches(self, steps: int):
        """Keep every window of a selected question on one rank, including the cutoff question."""
        if steps != -1 and steps <= 0:
            raise ValueError("SQuAD validation steps must be positive or -1")
        limit = (
            len(self.features) if steps == -1 else min(len(self.features), steps * self.batch_size * self.dp_world_size)
        )
        indices = []
        counts = [0] * self.dp_world_size
        last_example = self.features[limit - 1].example_index
        for index, feature in enumerate(self.features):
            if feature.example_index > last_example:
                break
            owner = feature.example_index % self.dp_world_size
            counts[owner] += 1
            if owner == self.dp_rank:
                indices.append(index)
        # FSDP forward has collectives even on ranks with no real rows left.
        for offset in range(0, max(counts), self.batch_size):
            end = offset + self.batch_size
            yield self._batch(indices[offset:end], 0)

    def __iter__(self):  # pyrefly: ignore[bad-override]
        for indices, pad_index, _ in self._rank_batches():
            yield self._batch(indices, pad_index)

    def _batch(self, indices, pad_index):
        input_ids, attention_masks, token_type_ids, labels, feature_ids = [], [], [], [], []
        for offset in range(self.batch_size):
            is_padding = offset >= len(indices)
            feature_index = pad_index if is_padding else indices[offset]
            feature = self.features[feature_index]
            input_ids.append(feature.input_ids)
            attention_masks.append(feature.attention_mask)
            token_type_ids.append(feature.token_type_ids)
            labels.append((-100, -100) if is_padding else (feature.start_position, feature.end_position))
            feature_ids.append(-1 if is_padding else feature_index)
        inputs = {
            "input": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "token_type_ids": torch.tensor(token_type_ids, dtype=torch.long),
        }
        if self.config.include_metadata:
            inputs["qa_feature_id"] = torch.tensor(feature_ids, dtype=torch.long)
        return inputs, torch.tensor(labels, dtype=torch.long)

    def state_dict(self):
        return {self._rank_key: {"epoch": self.epoch, "batch_index": self.batch_index, "signature": self.signature}}

    def load_state_dict(self, state_dict):
        if self._rank_key not in state_dict:
            raise ValueError(f"Missing SQuAD data state for {self._rank_key}")
        state = state_dict[self._rank_key]
        signature = state.get("signature", "")
        if not isinstance(signature, str) or ":" not in signature:
            raise ValueError("SQuAD checkpoint has no feature signature; cannot safely resume the data cursor")
        if signature != self.signature:
            raise ValueError("SQuAD data, features, tokenizer or batch layout changed; cannot resume the data cursor")
        if not 0 <= state["batch_index"] <= self.num_batches or state["epoch"] < 0:
            raise ValueError("Invalid SQuAD data cursor")
        self.epoch, self.batch_index = state["epoch"], state["batch_index"]


@dataclass
class _BertMicrobatch(TrainingMicrobatch):
    inputs: dict[str, torch.Tensor]
    labels: torch.Tensor  # pyrefly: ignore [bad-override]
    loss_token_counts: torch.Tensor  # pyrefly: ignore [bad-override]
    routing_token_counts: torch.Tensor  # pyrefly: ignore [bad-override]
    global_rows: int

    def as_input_dict(self):
        return {**self.inputs, "labels": self.labels}


class _BertMicrobatchLoaderMixin:
    def __init__(self, config, *, max_context_length, num_tokens_per_microbatch, **kwargs):
        size, remainder = divmod(num_tokens_per_microbatch, max_context_length)
        if remainder:
            raise ValueError("BERT requires whole sequences in every microbatch")
        super().__init__(
            config,  # pyrefly: ignore [bad-argument-count]
            seq_len=max_context_length,  # pyrefly: ignore [unexpected-keyword]
            local_batch_size=size,  # pyrefly: ignore [unexpected-keyword]
            **kwargs,
        )


class BertQuestionAnsweringMicrobatchLoader(_BertMicrobatchLoaderMixin, BertQuestionAnsweringDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BertQuestionAnsweringDataLoader.Config):
        pass

    def __iter__(self):  # pyrefly: ignore [bad-override]
        for indices, pad_index, global_rows in self._rank_batches():
            inputs, labels = self._batch(indices, pad_index)
            valid = (labels[:, 0] != -100).sum()
            yield _BertMicrobatch(inputs, labels, valid * 2, torch.empty(0, dtype=torch.long), global_rows)
