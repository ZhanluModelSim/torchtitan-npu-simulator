# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resumable rank-sharded batches for BERT classification and pre-training."""

import csv
import gzip
import hashlib
import io
import json
import logging
import random
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.data.types import TrainingMicrobatch

from .tokenizer import BertTokenizer

logger = logging.getLogger(__name__)


class BertClassificationDataLoader(BaseDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        dataset_path: str | None = None
        text_key: str = "text"
        text_pair_key: str | None = None
        label_key: str = "label"
        label_source_path: str | None = None
        """Training TSV defining the string label IDs for another split."""
        num_labels: int = 2
        shuffle: bool = True
        shuffle_buffer_size: int = 0
        """Positive values shuffle the repeating training stream through a bounded buffer."""
        seed: int = 42
        infinite: bool = True
        drop_last: bool = True
        """Drop an incomplete global batch in training; mask padding examples in evaluation."""

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BertTokenizer,
        seq_len: int,
        local_batch_size: int,
        **kwargs,
    ):
        if not config.dataset_path or config.num_labels < 2:
            raise ValueError("BERT needs a TSV dataset_path and num_labels >= 2")
        if not config.dataset_path.lower().endswith(".tsv"):
            raise ValueError("BERT classification dataset_path must point to a TSV file")
        if not 0 <= dp_rank < dp_world_size or local_batch_size <= 0 or seq_len < 3:
            raise ValueError("Invalid BERT rank, batch size or sequence length")
        if not isinstance(tokenizer, BertTokenizer):
            raise TypeError("BERT classification requires BertTokenizer")
        if config.shuffle_buffer_size < 0 or (
            config.shuffle_buffer_size and not (config.infinite and config.shuffle and config.drop_last)
        ):
            raise ValueError("Buffered classification shuffle requires infinite, shuffle and drop_last")
        self.config = config
        self.dp_world_size, self.dp_rank = dp_world_size, dp_rank
        self.batch_size = local_batch_size
        self._rank_key = f"dp_rank_{dp_rank}"
        self.text_key = config.text_key
        self.text_pair_key = config.text_pair_key
        self.label_key = config.label_key
        raw = Path(config.dataset_path).read_bytes()
        self.samples = self._read_samples(raw)
        global_batch = local_batch_size * dp_world_size
        if config.drop_last:
            self.num_batches = len(self.samples) // global_batch
        else:
            self.num_batches = (len(self.samples) + global_batch - 1) // global_batch
        if config.shuffle_buffer_size and self.samples:
            self.num_batches = max(1, self.num_batches)
        if self.num_batches == 0:
            raise ValueError("Dataset must contain at least one global batch (or set drop_last=False)")
        self.tokenizer = Tokenizer.from_str(tokenizer.tokenizer.to_str())
        self.tokenizer.enable_truncation(max_length=seq_len, strategy="longest_first")
        self.tokenizer.enable_padding(length=seq_len, pad_id=tokenizer.pad_id, pad_token="[PAD]", direction="right")
        self.epoch = self.batch_index = 0
        # Changes to data, tokenization, label semantics or batch layout invalidate a cursor.
        signature = (
            hashlib.sha256(raw).hexdigest(),
            self.tokenizer.to_str(),
            self.text_key,
            self.text_pair_key,
            self.label_key,
            config.num_labels,
            config.shuffle,
            config.seed,
            config.drop_last,
            config.infinite,
            dp_world_size,
            local_batch_size,
        )
        shuffle = ("repeat_shuffle", config.shuffle_buffer_size) if config.shuffle_buffer_size else ()
        mapping = tuple(sorted(self.label_map.items()))
        mapped_digest = hashlib.sha256(repr((*signature, mapping, *shuffle)).encode()).hexdigest()
        self.signature = "label_ids_v2:" + mapped_digest
        self._compatible_signatures = {self.signature}
        if self._legacy_labels_match:
            self._compatible_signatures.add(hashlib.sha256(repr(signature + shuffle).encode()).hexdigest())
        if config.label_source_path and mapping:
            # The first train-sourced implementation signed the mapping for
            # external splits, even before signatures had a version prefix.
            self._compatible_signatures.add(mapped_digest)
        logger.info(
            "BERT data: %d examples, %d global batches/epoch, rank %d/%d",
            len(self.samples),
            self.num_batches,
            dp_rank,
            dp_world_size,
        )

    def _buffered_indices(self):
        rng = random.Random(self.config.seed)
        count = len(self.samples)
        buffer = list(range(min(count, self.config.shuffle_buffer_size)))
        next_index = len(buffer) % count
        while True:
            slot = rng.randrange(len(buffer))
            index = buffer[slot]
            buffer[slot] = next_index
            next_index = (next_index + 1) % count
            yield index

    def _label_column(self, fields):
        return next((key for key in (self.label_key, "label", "gold_label", "labels") if key in fields), None)

    def _label_ids(self, values):
        names, numeric_ids = [], set()
        for value in sorted(value for value in values if value not in (None, "")):
            try:
                numeric_ids.add(int(value))
            except ValueError:
                names.append(value)
        if any(index < 0 or index >= self.config.num_labels for index in numeric_ids):
            raise ValueError("Invalid numeric classification label in training TSV")
        available = [index for index in range(self.config.num_labels) if index not in numeric_ids]
        if len(names) > len(available):
            raise ValueError("BERT classification TSV has more labels than num_labels")
        return dict(zip(names, available, strict=False))

    def _read_samples(self, raw: bytes) -> list[dict]:
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t"))
        if not rows:
            raise ValueError("BERT classification TSV dataset is empty")
        fields = set(rows[0])
        text_key = self.text_key
        pair_key = self.text_pair_key
        if text_key not in fields:
            for candidate in ("sentence", "sentence1", "premise", "text"):
                if candidate in fields:
                    text_key = candidate
                    break
        if pair_key is None:
            for candidate in ("sentence2", "hypothesis", "text_pair"):
                if candidate in fields:
                    pair_key = candidate
                    break
        label_key = self._label_column(fields)
        if text_key not in fields or label_key is None:
            raise ValueError("BERT classification TSV needs text and label columns")
        if pair_key is not None and pair_key not in fields:
            raise ValueError(
                f"BERT classification TSV is missing text-pair column {pair_key!r}: {self.config.dataset_path}"
            )
        local_values = {row[label_key] for row in rows if row.get(label_key) not in (None, "")}
        values = local_values
        if self.config.label_source_path:
            with Path(self.config.label_source_path).open(encoding="utf-8-sig", newline="") as source:
                training = csv.DictReader(source, delimiter="\t")
                source_key = self._label_column(training.fieldnames or ())
                if source_key is None:
                    raise ValueError(f"Missing label column in training TSV {self.config.label_source_path}")
                values = {row[source_key] for row in training}
        self.label_map = self._label_ids(values)
        # Old local-only signatures did not identify the label assignment.
        # Accept one only when both historical algorithms agree on every
        # observed string. Numeric labels have always been literal IDs.
        local_map = self._label_ids(local_values) if self.config.label_source_path else self.label_map
        self._legacy_labels_match = all(
            self.label_map.get(value) == index == local_map[value]
            for index, value in enumerate(sorted(local_values))
            if value in local_map
        )
        self.text_key, self.text_pair_key, self.label_key = text_key, pair_key, label_key
        samples = []
        for line_number, row in enumerate(rows, start=2):
            raw_label = row.get(label_key, "")
            if raw_label in ("", None):
                continue
            try:
                label = int(raw_label)
            except ValueError:
                if raw_label not in self.label_map:
                    raise ValueError(f"Unknown classification label at TSV line {line_number}: {raw_label!r}") from None
                label = self.label_map[raw_label]
            sample = {self.text_key: row.get(text_key, ""), self.label_key: label}
            if pair_key is not None:
                sample[pair_key] = row[pair_key]
            samples.append(sample)
        return self._validate_samples(samples, "TSV")

    def _validate_samples(self, samples: list[dict], format_name: str) -> list[dict]:
        for sample in samples:
            label = sample.get(self.label_key)
            if type(label) is not int or not 0 <= label < self.config.num_labels:
                raise ValueError(f"Invalid classification label in {format_name}: {label!r}")
            for key in (self.text_key, self.text_pair_key):
                if key is not None and not isinstance(sample.get(key), str):
                    raise ValueError(f"Expected text field {key!r} in {format_name}")
        return samples

    def _rank_batches(self):
        global_batch = self.batch_size * self.dp_world_size
        offset = self.dp_rank * self.batch_size
        if self.config.shuffle_buffer_size:
            stream = self._buffered_indices()
            # Replay only integer draws when restoring the saved cursor.
            consumed = (self.epoch * self.num_batches + self.batch_index) * global_batch
            stream = islice(stream, consumed, None)
            while True:
                indices = list(islice(stream, global_batch))
                if self.batch_index == self.num_batches:
                    self.epoch += 1
                    self.batch_index = 0
                self.batch_index += 1
                yield indices[offset:offset + self.batch_size], 0  # fmt: skip

        while True:
            order = list(range(len(self.samples)))
            if self.config.shuffle:
                random.Random(self.config.seed + self.epoch).shuffle(order)
            while self.batch_index < self.num_batches:
                start = self.batch_index * global_batch + offset
                self.batch_index += 1
                yield order[start:start + self.batch_size], order[0]  # fmt: skip
            if not self.config.infinite:
                return
            self.epoch += 1
            self.batch_index = 0

    def __iter__(self):  # pyrefly: ignore [bad-override]
        for indices, pad_index in self._rank_batches():
            texts, labels = [], []
            for offset in range(self.batch_size):
                is_padding = offset >= len(indices)
                sample = self.samples[pad_index if is_padding else indices[offset]]
                text = sample[self.text_key]
                if self.text_pair_key is not None:
                    text = (text, sample[self.text_pair_key])
                texts.append(text)
                labels.append(-100 if is_padding else sample[self.label_key])
            encoded = self.tokenizer.encode_batch(texts, add_special_tokens=True)
            inputs = {
                "input": torch.tensor([item.ids for item in encoded], dtype=torch.long),
                "attention_mask": torch.tensor([item.attention_mask for item in encoded], dtype=torch.long),
                "token_type_ids": torch.tensor([item.type_ids for item in encoded], dtype=torch.long),
            }
            yield inputs, torch.tensor(labels, dtype=torch.long)

    def state_dict(self):
        return {self._rank_key: {"epoch": self.epoch, "batch_index": self.batch_index, "signature": self.signature}}

    def load_state_dict(self, state_dict):
        if self._rank_key not in state_dict:
            raise ValueError(f"Missing BERT dataloader state for {self._rank_key}")
        state = state_dict[self._rank_key]
        if state["signature"] not in self._compatible_signatures:
            raise ValueError(
                "BERT data, tokenizer, batch layout or label mapping changed, or the old label mapping is ambiguous; "
                "cannot resume the data cursor"
            )
        if not 0 <= state["batch_index"] <= self.num_batches or state["epoch"] < 0:
            raise ValueError("Invalid BERT data cursor")
        self.epoch, self.batch_index = state["epoch"], state["batch_index"]


class BertPretrainingDataLoader(BaseDataLoader):
    """Streaming, rank-sharded JSONL batches with BERT MLM masking and NSP labels.

    ``dataset_path`` accepts one JSONL/JSONL.GZ shard, a directory of shards, or
    a manifest JSON file containing ``{"shards": ["relative/or/absolute/path"]}``.
    Each rank reads a disjoint epoch interval. Declared shard counts are checked
    on first use. Bounded shuffle blocks can be reconstructed from the seed and
    the batch cursor without saving examples in distributed checkpoints.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        dataset_path: str | None = None
        mlm_projection_slots: int = 0
        """Fixed supervised positions per sequence for the MLM projection. Zero projects every token."""
        text_key: str = "text"
        text_pair_key: str | None = "text_pair"
        next_sentence_label_key: str = "next_sentence_label"
        is_next_key: str = "is_next"
        mlm_probability: float = 0.15
        mask_replace_probability: float = 0.8
        random_replace_probability: float = 0.1
        shuffle: bool = True
        shuffle_buffer_size: int = 4096
        seed: int = 42
        infinite: bool = True
        drop_last: bool = True

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BertTokenizer,
        seq_len: int,
        local_batch_size: int,
        **kwargs,
    ):
        if not 0 <= config.mlm_projection_slots <= seq_len:
            raise ValueError("mlm_projection_slots must be between zero and the sequence length")
        if not config.dataset_path:
            raise ValueError("BERT pre-training needs a JSONL shard or manifest dataset_path")
        if not 0 < config.mlm_probability <= 1:
            raise ValueError("mlm_probability must be in (0, 1]")
        if config.mask_replace_probability < 0 or config.random_replace_probability < 0:
            raise ValueError("masking replacement probabilities must be non-negative")
        if config.mask_replace_probability + config.random_replace_probability > 1:
            raise ValueError("masking replacement probabilities must sum to at most one")
        if config.shuffle_buffer_size < 0:
            raise ValueError("shuffle_buffer_size must be non-negative")
        if not 0 <= dp_rank < dp_world_size or local_batch_size <= 0 or seq_len < 3:
            raise ValueError("Invalid BERT rank, batch size or sequence length")
        if not isinstance(tokenizer, BertTokenizer):
            raise TypeError("BERT pre-training requires BertTokenizer")
        if tokenizer.mask_id is None:
            raise ValueError("BERT pre-training requires a [MASK] token")
        if config.text_pair_key is None:
            raise ValueError("BERT pre-training requires text_pair_key for NSP")
        self.config = config
        self.dp_world_size, self.dp_rank = dp_world_size, dp_rank
        self.batch_size = local_batch_size
        self._rank_key = f"dp_rank_{dp_rank}"
        self._manifest_counts: dict[Path, int] = {}
        self.shards = self._resolve_shards(config.dataset_path, tokenizer)
        self._offsets: dict[Path, list[tuple[int, int]]] = {}
        self.shard_counts = [
            (path, self._manifest_counts[path] if path in self._manifest_counts else self._index_shard(path))
            for path in self.shards
        ]
        self.total_samples = sum(count for _, count in self.shard_counts)
        global_batch = local_batch_size * dp_world_size
        self.num_batches = (
            self.total_samples // global_batch
            if config.drop_last
            else (self.total_samples + global_batch - 1) // global_batch
        )
        if self.num_batches == 0:
            for path in self._manifest_counts:
                self._index_shard(path)
            raise ValueError("Dataset must contain at least one global batch (or set drop_last=False)")
        self.tokenizer = Tokenizer.from_str(tokenizer.tokenizer.to_str())
        self.tokenizer.enable_truncation(max_length=seq_len, strategy="longest_first")
        self.tokenizer.enable_padding(length=seq_len, pad_id=tokenizer.pad_id, pad_token="[PAD]", direction="right")
        self.seq_len = seq_len
        self.vocab_size = tokenizer.get_vocab_size()
        self.mask_id = tokenizer.mask_id
        self.special_token_ids = {tokenizer.pad_id, tokenizer.cls_id, tokenizer.sep_id, tokenizer.mask_id}
        self.epoch = self.batch_index = 0
        self._sample_offset = 0
        self._cursor_shard = 0
        self._cursor_line = 0
        signature = (
            self.tokenizer.to_str(),
            config.text_key,
            config.text_pair_key,
            config.next_sentence_label_key,
            config.is_next_key,
            config.mlm_probability,
            config.mask_replace_probability,
            config.random_replace_probability,
            config.shuffle,
            config.shuffle_buffer_size,
            config.seed,
            config.drop_last,
            config.infinite,
            dp_world_size,
            local_batch_size,
            seq_len,
            tuple(
                (str(path), count, path.stat().st_size, path.stat().st_mtime_ns) for path, count in self.shard_counts
            ),
        )
        self._legacy_signature = hashlib.sha256(repr(signature).encode()).hexdigest()
        self.signature = hashlib.sha256(repr(("rank_blocks_v1", signature)).encode()).hexdigest()
        logger.info(
            "BERT pre-training data: %d examples, %d global batches/epoch, rank %d/%d",
            self.total_samples,
            self.num_batches,
            dp_rank,
            dp_world_size,
        )

    def _resolve_shards(self, dataset_path: str, tokenizer: BertTokenizer) -> list[Path]:
        path = Path(dataset_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"BERT pre-training dataset does not exist: {path}")
        if path.is_dir() and (path / "manifest.json").is_file():
            path = path / "manifest.json"
        if path.is_dir():
            paths = sorted(
                item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in {".jsonl", ".gz"}
            )
        elif path.suffix.lower() == ".json":
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid BERT pre-training manifest: {path}") from exc
            entries = manifest.get("shards") if isinstance(manifest, dict) else None
            if not isinstance(entries, list) or not entries:
                raise ValueError("BERT pre-training manifest must contain a non-empty 'shards' list")
            preprocessing = manifest.get("preprocessing", {})
            if not isinstance(preprocessing, dict):
                raise ValueError(f"Invalid BERT preprocessing metadata in {path}")
            if "tokenizer_sha256" in preprocessing and preprocessing["tokenizer_sha256"] != tokenizer.asset_sha256:
                raise ValueError(
                    f"BERT tokenizer fingerprint mismatch in {path}: use the tokenizer that built this corpus"
                )
            paths = []
            for entry in entries:
                value = entry.get("path") if isinstance(entry, dict) else entry
                if not isinstance(value, str):
                    raise ValueError("Each BERT manifest shard must be a path string or an object with 'path'")
                shard = Path(value)
                shard = shard if shard.is_absolute() else path.parent / shard
                if isinstance(entry, dict) and "records" in entry:
                    if type(entry["records"]) is not int or entry["records"] < 1:
                        raise ValueError(f"Invalid BERT manifest record count for {shard}: {entry['records']!r}")
                    self._manifest_counts[shard] = entry["records"]
                if shard in paths:
                    raise ValueError(f"Duplicate BERT manifest shard: {shard}")
                paths.append(shard)
        else:
            paths = [path]
        if not paths:
            raise ValueError(f"No JSONL or JSONL.GZ shards found under {path}")
        for shard in paths:
            if not shard.is_file() or shard.suffix.lower() not in {".jsonl", ".gz"}:
                raise ValueError(f"Unsupported BERT pre-training shard: {shard}")
        return paths

    @staticmethod
    def _open_shard(path: Path):
        return gzip.open(path, "rb") if path.suffix.lower() == ".gz" else path.open("rb")

    _INDEX_STRIDE = 256

    def _index_shard(self, path: Path) -> int:
        # Binary offsets are uncompressed positions for gzip. Seeking one may
        # inflate the current shard's prefix, but never reopens earlier shards.
        offsets, count, offset = [], 0, 0
        with self._open_shard(path) as handle:
            for line_number, line in enumerate(handle, start=1):
                if line.strip():
                    if count % self._INDEX_STRIDE == 0:
                        offsets.append((offset, line_number))
                    count += 1
                offset += len(line)
        declared = self._manifest_counts.get(path)
        if declared is not None and declared != count:
            raise ValueError(f"BERT shard {path}: manifest declares {declared} records, found {count}")
        if not count:
            raise ValueError(f"BERT pre-training shard is empty: {path}")
        self._offsets[path] = offsets
        return count

    def _shard_rows(self, shard_index, start, stop):
        path = self.shards[shard_index]
        if path not in self._offsets:
            self._index_shard(path)
        block, skip = divmod(start, self._INDEX_STRIDE)
        offset, first_line = self._offsets[path][block]
        with self._open_shard(path) as handle:
            handle.seek(offset)
            lines = ((number, line) for number, line in enumerate(handle, start=first_line) if line.strip())
            for line_number, line in islice(lines, skip, skip + stop - start):
                sample, label = self._parse_row(line, path, line_number)
                yield sample, label, shard_index, line_number

    def _parse_row(self, line: bytes, path: Path, line_number: int) -> tuple[dict, int]:
        try:
            sample = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in BERT pre-training shard {path} at line {line_number}") from exc
        if not isinstance(sample, dict):
            raise ValueError(f"Expected a JSON object in BERT pre-training shard {path} at line {line_number}")
        if "input_ids" in sample:
            required = ("input_ids", "input_mask", "segment_ids", "masked_lm_positions", "masked_lm_ids")
            if any(not isinstance(sample.get(key), list) for key in required):
                raise ValueError(f"Static BERT features need list fields in {path} at line {line_number}")
            if not all(isinstance(value, int) for key in required for value in sample[key]):
                raise ValueError(f"Static BERT feature lists must contain integers in {path} at line {line_number}")
            lengths = {len(sample[key]) for key in ("input_ids", "input_mask", "segment_ids")}
            if lengths != {self.seq_len}:
                raise ValueError(
                    f"Static BERT input_ids, input_mask and segment_ids must have length {self.seq_len} "
                    f"in {path} at line {line_number}"
                )
            if any(value not in (0, 1) for value in sample["input_mask"] + sample["segment_ids"]):
                raise ValueError(
                    f"Static BERT masks and segment IDs must contain only 0 or 1 in {path} at line {line_number}"
                )
            if any(value < 0 or value >= self.vocab_size for value in sample["input_ids"]):
                raise ValueError(
                    f"Static BERT input IDs exceed the tokenizer vocabulary in {path} at line {line_number}"
                )
            positions = sample["masked_lm_positions"]
            targets = sample["masked_lm_ids"]
            weights = sample.get("masked_lm_weights", [1] * len(positions))
            context = f"in {path} at line {line_number}"
            if not isinstance(weights, list) or len(positions) != len(targets) or len(weights) != len(positions):
                raise ValueError(f"Static BERT masked LM fields must have equal lengths {context}")
            if any(weight not in (0, 1) for weight in weights):
                raise ValueError(f"Static BERT masked_lm_weights must contain only 0 or 1 {context}")
            active = set()
            for position, target, weight in zip(positions, targets, weights, strict=True):
                if not weight:
                    continue
                if not 0 <= position < self.seq_len or not sample["input_mask"][position] or position in active:
                    raise ValueError(f"Invalid or repeated supervised MLM position {position} {context}")
                if not 0 <= target < self.vocab_size:
                    raise ValueError(f"Supervised MLM target {target} exceeds the tokenizer vocabulary {context}")
                active.add(position)
        else:
            for key in (self.config.text_key, self.config.text_pair_key):
                if key is not None and not isinstance(sample.get(key), str):
                    raise ValueError(f"Expected text field {key!r} in {path} at line {line_number}")
        label, _ = self._read_nsp_label(sample, self.config)
        if label is None:
            raise ValueError(
                f"Missing {self.config.next_sentence_label_key!r} or {self.config.is_next_key!r} "
                f"in {path} at line {line_number}"
            )
        return sample, label

    def _rows_in_range(self, order, start, stop):
        for shard_index in order:
            if stop <= 0:
                return
            _, count = self.shard_counts[shard_index]
            if start < min(stop, count):
                yield from self._shard_rows(shard_index, max(start, 0), min(stop, count))
            start -= count
            stop -= count

    def _rank_rows(self):
        rng = random.Random(self.config.seed + self.epoch)
        order = list(range(len(self.shards)))
        if self.config.shuffle:
            rng.shuffle(order)
        global_batch = self.batch_size * self.dp_world_size
        # A short last shard can fall entirely beyond the last complete batch.
        # Verify its count too: a short declaration could hide a full batch.
        full_batches, tail = divmod(self.total_samples, global_batch)
        if self.config.drop_last and self.dp_rank == self.dp_world_size - 1:
            skipped = tail
            for shard_index in reversed(order):
                path, count = self.shard_counts[shard_index]
                if count > skipped:
                    break
                if path not in self._offsets:
                    self._index_shard(path)
                skipped -= count
        if self.signature == self._legacy_signature:
            # Existing checkpoints used a single global sliding shuffle buffer.
            rows = self._rows_in_range(order, 0, self.total_samples)
            if self.config.shuffle and self.config.shuffle_buffer_size:
                rows = self._legacy_shuffle(rows, rng)
            for index, entry in enumerate(islice(rows, self.batch_index * global_batch, None)):
                if index % global_batch // self.batch_size == self.dp_rank:
                    yield entry
            return

        tail = 0 if self.config.drop_last else tail
        per_rank = full_batches * self.batch_size
        rank_offset = self.dp_rank * self.batch_size
        start = self.dp_rank * per_rank + min(tail, rank_offset)
        size = per_rank + min(self.batch_size, max(0, tail - rank_offset))
        consumed = min(self.batch_index * self.batch_size, size)
        block_size = self.config.shuffle_buffer_size if self.config.shuffle else 0
        if block_size <= 1:
            yield from self._rows_in_range(order, start + consumed, start + size)
            return
        block, skip = divmod(consumed, block_size)
        rows = self._rows_in_range(order, start + block * block_size, start + size)
        for chunk in iter(lambda: list(islice(rows, block_size)), []):
            random.Random(f"{self.config.seed}/{self.epoch}/{self.dp_rank}/{block}").shuffle(chunk)
            yield from islice(chunk, skip, None)
            block += 1
            skip = 0

    def _legacy_shuffle(self, rows, rng):
        buffer = []
        for item in rows:
            buffer.append(item)
            if len(buffer) >= self.config.shuffle_buffer_size:
                yield buffer.pop(rng.randrange(len(buffer)))
        while buffer:
            yield buffer.pop(rng.randrange(len(buffer)))

    @staticmethod
    def _read_nsp_label(sample: dict, config: Config) -> tuple[int | None, str | None]:
        value = sample.get(config.next_sentence_label_key)
        label_key = config.next_sentence_label_key
        if value is None:
            value = sample.get(config.is_next_key)
            label_key = config.is_next_key
            if isinstance(value, bool):
                value = 0 if value else 1
        if type(value) is not int or value not in (0, 1):
            return None, label_key
        return value, label_key

    def _mask_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, seed: int):
        rng = random.Random(seed)
        labels = torch.full_like(input_ids, -100)
        for row in range(input_ids.shape[0]):
            candidates = [
                index
                for index, token_id in enumerate(input_ids[row].tolist())
                if attention_mask[row, index].item() and token_id not in self.special_token_ids
            ]
            if not candidates:
                continue
            num_masked = max(1, round(len(candidates) * self.config.mlm_probability))
            rng.shuffle(candidates)
            for index in candidates[:num_masked]:
                labels[row, index] = input_ids[row, index]
                probability = rng.random()
                if probability < self.config.mask_replace_probability:
                    input_ids[row, index] = self.mask_id
                elif probability < self.config.mask_replace_probability + self.config.random_replace_probability:
                    input_ids[row, index] = rng.randrange(self.vocab_size)
        return input_ids, labels

    def __iter__(self):  # pyrefly: ignore [bad-override]
        while True:
            rows = self._rank_rows()
            global_batch = self.dp_world_size * self.batch_size
            while self.batch_index < self.num_batches:
                batch_index = self.batch_index
                remaining = self.total_samples - batch_index * global_batch - self.dp_rank * self.batch_size
                real_size = min(self.batch_size, max(0, remaining))
                local_entries = []
                for sample, nsp_label, shard_index, line_number in islice(rows, real_size):
                    local_entries.append((sample, nsp_label))
                    self._cursor_shard, self._cursor_line = shard_index, line_number
                if len(local_entries) != real_size:
                    raise ValueError("BERT pre-training corpus ended before the declared rank batch")
                local_entries.extend([(None, -100)] * (self.batch_size - real_size))
                static_features = []
                for sample, _ in local_entries:
                    if sample is not None and "input_ids" in sample:
                        static_features.append(sample)
                is_static = bool(static_features)
                if is_static and len(static_features) != real_size:
                    raise ValueError("A BERT batch cannot mix official static features and raw text rows")
                texts, nsp_labels, static_rows = [], [], []
                if is_static:
                    template = static_features[0]
                    for sample, nsp_label in local_entries:
                        static_rows.append(sample if sample is not None else template)
                        nsp_labels.append(nsp_label)
                else:
                    for sample, nsp_label in local_entries:
                        source = (
                            sample
                            if sample is not None
                            else {
                                self.config.text_key: "",
                                self.config.text_pair_key: "",
                            }
                        )
                        texts.append((source[self.config.text_key], source[self.config.text_pair_key]))
                        nsp_labels.append(nsp_label)
                if static_rows:
                    input_ids = torch.tensor([row["input_ids"] for row in static_rows], dtype=torch.long)
                    attention_mask = torch.tensor([row["input_mask"] for row in static_rows], dtype=torch.long)
                    token_type_ids = torch.tensor([row["segment_ids"] for row in static_rows], dtype=torch.long)
                    mlm_labels = torch.full_like(input_ids, -100)
                    for row, feature in enumerate(static_rows):
                        positions = feature["masked_lm_positions"]
                        ids = feature["masked_lm_ids"]
                        weights = feature.get("masked_lm_weights", [1] * len(positions))
                        active = [index for index, weight in enumerate(weights) if weight]
                        active_positions = [positions[index] for index in active]
                        if active_positions:
                            mlm_labels[row, torch.tensor(active_positions, dtype=torch.long)] = torch.tensor(
                                [ids[index] for index in active], dtype=torch.long
                            )
                else:
                    encoded = self.tokenizer.encode_batch(texts, add_special_tokens=True)
                    input_ids = torch.tensor([item.ids for item in encoded], dtype=torch.long)
                    attention_mask = torch.tensor([item.attention_mask for item in encoded], dtype=torch.long)
                    token_type_ids = torch.tensor([item.type_ids for item in encoded], dtype=torch.long)
                    input_ids, mlm_labels = self._mask_batch(
                        input_ids,
                        attention_mask,
                        seed=self.config.seed + self.epoch * self.num_batches + batch_index + self.dp_rank * 1000003,
                    )
                for row, nsp_label in enumerate(nsp_labels):
                    if nsp_label == -100:
                        mlm_labels[row].fill_(-100)
                inputs = {"input": input_ids, "attention_mask": attention_mask, "token_type_ids": token_type_ids}
                if slots := self.config.mlm_projection_slots:
                    supervised = mlm_labels != -100
                    required = supervised.sum(1).max().item()
                    if required > slots:
                        raise ValueError(f"mlm_projection_slots={slots} cannot fit {required} supervised positions")
                    # Sort active positions first, then map unused slots to a safe gather index.
                    positions = torch.arange(self.seq_len).expand_as(mlm_labels).masked_fill(~supervised, self.seq_len)
                    positions = positions.topk(slots, largest=False, sorted=True).values
                    padding = positions == self.seq_len
                    positions.masked_fill_(padding, 0)
                    inputs["masked_lm_positions"] = positions
                    mlm_labels = mlm_labels.gather(1, positions).masked_fill_(padding, -100)
                labels = torch.cat((mlm_labels, torch.tensor(nsp_labels, dtype=torch.long).unsqueeze(1)), dim=1)
                self.batch_index += 1
                self._sample_offset = self.batch_index * self.batch_size * self.dp_world_size
                yield inputs, labels
            if not self.config.infinite:
                return
            self.epoch += 1
            self.batch_index = 0
            self._sample_offset = 0

    def state_dict(self):
        return {
            self._rank_key: {
                "epoch": self.epoch,
                "batch_index": self.batch_index,
                "sample_offset": self._sample_offset,
                "shard_index": self._cursor_shard,
                "line_offset": self._cursor_line,
                "signature": self.signature,
            }
        }

    def load_state_dict(self, state_dict):
        if self._rank_key not in state_dict:
            raise ValueError(f"Missing BERT data state for {self._rank_key}")
        state = state_dict[self._rank_key]
        if state["signature"] not in (self.signature, self._legacy_signature):
            raise ValueError("BERT data, tokenizer, masking or batch layout changed; cannot resume the data cursor")
        self.signature = state["signature"]
        if not 0 <= state["batch_index"] <= self.num_batches or state["epoch"] < 0:
            raise ValueError("Invalid BERT data cursor")
        self.epoch, self.batch_index = state["epoch"], state["batch_index"]
        self._sample_offset = state.get("sample_offset", self.batch_index * self.batch_size * self.dp_world_size)
        self._cursor_shard = state.get("shard_index", 0)
        self._cursor_line = state.get("line_offset", 0)


@dataclass
class _BertMicrobatch(TrainingMicrobatch):
    inputs: dict[str, torch.Tensor]
    labels: torch.Tensor  # pyrefly: ignore [bad-override]
    loss_token_counts: torch.Tensor  # pyrefly: ignore [bad-override]
    routing_token_counts: torch.Tensor  # pyrefly: ignore [bad-override]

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


class BertClassificationMicrobatchLoader(_BertMicrobatchLoaderMixin, BertClassificationDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BertClassificationDataLoader.Config):
        pass

    def __iter__(self):  # pyrefly: ignore [bad-override]
        for inputs, labels in super().__iter__():
            yield _BertMicrobatch(inputs, labels, (labels != -100).sum(), torch.empty(0, dtype=torch.long))


class BertPretrainingMicrobatchLoader(_BertMicrobatchLoaderMixin, BertPretrainingDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BertPretrainingDataLoader.Config):
        pass

    def __iter__(self):  # pyrefly: ignore [bad-override]
        for inputs, labels in super().__iter__():
            counts = torch.stack(((labels[:, :-1] != -100).sum(), (labels[:, -1] != -100).sum()))
            yield _BertMicrobatch(inputs, labels, counts, torch.empty(0, dtype=torch.long))
