# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import json
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed.checkpoint as dcp
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from torchtitan_npu.models.bert.dataloader import (
    BertQuestionAnsweringDataLoader,
)
from torchtitan_npu.models.bert.loss import _question_answering_loss
from torchtitan_npu.models.bert.tokenizer import BertTokenizer
from torchtitan_npu.models.bert.validate import BertQuestionAnsweringValidator


def _tokenizer() -> BertTokenizer:
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4}
    vocab.update({word: index for index, word in enumerate(("one", "two", "three", "four", "five"), start=5)})
    tokenizer = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    result = object.__new__(BertTokenizer)
    result.tokenizer = tokenizer
    result.pad_id, result.cls_id, result.sep_id, result.mask_id = 0, 2, 3, 4
    return result


def _write_squad(path: Path):
    context = "one two three"
    path.write_text(
        json.dumps(
            {
                "version": "1.1",
                "data": [
                    {
                        "title": "fixture",
                        "paragraphs": [
                            {
                                "context": context,
                                "qas": [
                                    {
                                        "id": "q1",
                                        "question": "what is two",
                                        "answers": [{"text": "two", "answer_start": context.index("two")}],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_squad_metadata_batches_keep_gold_labels_for_validation_loss(tmp_path):
    path = tmp_path / "squad.json"
    _write_squad(path)
    loader = BertQuestionAnsweringDataLoader(
        BertQuestionAnsweringDataLoader.Config(
            dataset_path=str(path), shuffle=False, infinite=False, drop_last=False, include_metadata=True
        ),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=_tokenizer(),
        seq_len=12,
        local_batch_size=1,
    )
    _, labels = next(iter(loader))
    assert tuple(labels[0].tolist()) != (-100, -100)
    assert labels[0, 0] > 0
    assert labels[0, 1] >= labels[0, 0]


@pytest.mark.parametrize(
    ("version", "impossible", "expected_v2", "error"),
    [
        ("v2.0", False, False, "contains SQuAD v2 data, expected v1"),
        (None, True, False, "contains SQuAD v2 data, expected v1"),
        ("1.1", False, True, "contains SQuAD v1 data, expected v2"),
        ("1.1", True, False, "declares SQuAD v1 but contains unanswerable questions"),
        ("v2.0", False, None, None),
        (None, False, True, None),
        ("2.0", True, True, None),
    ],
)
def test_squad_loader_selects_compatible_scoring_mode(tmp_path, version, impossible, expected_v2, error):
    path = tmp_path / "questions.json"
    _write_squad(path)
    payload = json.loads(path.read_text())
    if version is None:
        del payload["version"]
    else:
        payload["version"] = version
    if impossible:
        payload["data"][0]["paragraphs"][0]["qas"][0].update(is_impossible=True, answers=[])
    path.write_text(json.dumps(payload))
    config = BertQuestionAnsweringDataLoader.Config(dataset_path=str(path), version_2_with_negative=expected_v2)
    kwargs = dict(dp_world_size=1, dp_rank=0, tokenizer=_tokenizer(), seq_len=12, local_batch_size=1)
    if error:
        with pytest.raises(ValueError, match=error):
            config.build(**kwargs)
    else:
        assert config.build(**kwargs).version_2_with_negative is True


def test_squad_training_keeps_features_in_partial_global_batch(tmp_path):
    path = tmp_path / "squad_partial.json"
    context = " ".join(["one"] * 5)
    answer = {"text": "one", "answer_start": 0}
    path.write_text(
        json.dumps(
            {
                "version": "1.1",
                "data": [
                    {
                        "title": "fixture",
                        "paragraphs": [
                            {
                                "context": context,
                                "qas": [
                                    {
                                        "id": "q1",
                                        "question": "what is one",
                                        "answers": [answer],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    config = BertQuestionAnsweringDataLoader.Config(
        dataset_path=str(path),
        max_query_length=2,
        doc_stride=2,
        shuffle=False,
        infinite=False,
        drop_last=False,
        include_metadata=True,
    )
    feature_ids = []
    for rank in range(2):
        loader = BertQuestionAnsweringDataLoader(
            config,
            dp_world_size=2,
            dp_rank=rank,
            tokenizer=_tokenizer(),
            seq_len=8,
            local_batch_size=2,
        )
        inputs, labels = next(iter(loader))
        feature_ids.extend(index for index in inputs["qa_feature_id"].tolist() if index >= 0)
        if rank == 1:
            assert inputs["qa_feature_id"].tolist()[-1] == -1
            assert labels[-1].tolist() == [-100, -100]

    assert len(feature_ids) == len(set(feature_ids)) == 2


def _write_windowed_dev(path):
    context = " ".join(["one"] * 9 + ["five"])
    questions = [
        {"id": "long", "question": "what", "answers": [{"text": "five", "answer_start": context.index("five")}]},
        {"id": "unseen", "question": "why", "answers": [], "is_impossible": True},
    ]
    path.write_text(json.dumps({"version": "2.0", "data": [{"paragraphs": [{"context": context, "qas": questions}]}]}))


def test_squad_resume_rejects_unverified_or_changed_feature_sequence(tmp_path):
    context = "one two three-three"
    questions = [
        {"id": qid, "question": "what", "answers": [{"text": text, "answer_start": start}]}
        for qid, text, start in [("q1", "one", 0), ("bad", "three", 9), ("q3", "two", 4), ("q4", "one", 0)]
    ]
    path = tmp_path / "questions.json"
    path.write_text(json.dumps({"data": [{"paragraphs": [{"context": context, "qas": questions}]}]}))
    config = BertQuestionAnsweringDataLoader.Config(dataset_path=str(path), shuffle=False)
    kwargs = dict(dp_world_size=1, dp_rank=0, tokenizer=_tokenizer(), seq_len=16, local_batch_size=1)
    unfiltered = config.build(**kwargs, training=False)
    training = config.build(**kwargs)
    assert [item.example_id for item in unfiltered.examples] == ["q1", "bad", "q3", "q4"]
    assert [item.example_id for item in training.examples] == ["q1", "q3", "q4"]

    next(iter(unfiltered))
    state = unfiltered.state_dict()
    with pytest.raises(ValueError, match=r"features.*cannot resume"):
        training.load_state_dict(state)
    # c1861441 stored only the input digest in this same DCP field.
    state["dp_rank_0"]["signature"] = state["dp_rank_0"]["signature"].partition(":")[0]
    with pytest.raises(ValueError, match="no feature signature"):
        training.load_state_dict(state)
    assert training.batch_index == 0


def test_squad_dcp_resume_yields_next_shuffled_window(tmp_path):
    path = tmp_path / "windows.json"
    _write_windowed_dev(path)
    config = BertQuestionAnsweringDataLoader.Config(dataset_path=str(path), doc_stride=3, include_metadata=True)
    kwargs = dict(dp_world_size=1, dp_rank=0, tokenizer=_tokenizer(), seq_len=8, local_batch_size=1)
    original = config.build(**kwargs)
    batches = iter(original)
    next(batches)
    checkpoint = tmp_path / "checkpoint"
    dcp.save({"dataloader": original}, checkpoint_id=checkpoint, no_dist=True)

    restored = config.build(**kwargs)
    dcp.load({"dataloader": restored}, checkpoint_id=checkpoint, no_dist=True)
    resumed_batches = iter(restored)
    # Include the first batch of the next epoch, where the shuffle seed changes.
    for _ in range(original.num_batches):
        expected_inputs, expected_labels = next(batches)
        inputs, labels = next(resumed_batches)
        torch.testing.assert_close(inputs, expected_inputs)
        torch.testing.assert_close(labels, expected_labels)


def test_validation_pads_idle_rank_and_finishes_cutoff_question(tmp_path):
    path = tmp_path / "dev.json"
    _write_windowed_dev(path)
    config = BertQuestionAnsweringDataLoader.Config(dataset_path=str(path), include_metadata=True, doc_stride=3)
    rank_ids = []
    for rank in range(2):
        loader = config.build(
            dp_world_size=2, dp_rank=rank, tokenizer=_tokenizer(), seq_len=8, local_batch_size=1, training=False
        )
        rank_ids.append([inputs["qa_feature_id"].item() for inputs, labels in loader.validation_batches(steps=1)])

    assert rank_ids == [[0, 1, 2], [-1, -1, -1]]


@pytest.mark.parametrize("misaligned", [False, True])
def test_validator_reuses_all_windows_of_selected_questions(tmp_path, misaligned):
    path = tmp_path / "dev.json"
    _write_windowed_dev(path)
    if misaligned:
        payload = json.loads(path.read_text())
        payload["data"][0]["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = 0
        path.write_text(json.dumps(payload))
    tokenizer = _tokenizer()
    metrics = Mock(ntokens_since_last_log=0)
    validator = BertQuestionAnsweringValidator.Config(
        dataloader=BertQuestionAnsweringDataLoader.Config(dataset_path=str(path), doc_stride=3),
        steps=1,
    ).build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=tokenizer,
        seq_len=8,
        num_tokens_per_microbatch=8,
        parallelism_context=SimpleNamespace(activate_spmd=nullcontext, dp_enabled=False),
        loss_fn=lambda logits, labels: (_question_answering_loss(logits, labels), None),
        metrics_processor=metrics,
    )

    class PredictFive(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.score = torch.nn.Parameter(torch.tensor(10.0))

        def forward(self, ids, **kwargs):
            logits = (ids == tokenizer.tokenizer.token_to_id("five")) * self.score
            return logits, logits

    model = PredictFive()
    validator.validate([model], 1)
    assert model.training
    path.unlink()  # Repeated validation must reuse features and restart its iterator.
    validator.validate([model], 2)

    assert [call.kwargs["step"] for call in metrics.log_validation.call_args_list] == [1, 2]
    for call in metrics.log_validation.call_args_list:
        assert call.kwargs["extra_metrics"] == {
            "validation_metrics/examples": 1,
            "validation_metrics/features": 3,
            "validation_metrics/labeled_features": 0 if misaligned else 3,
            "validation_metrics/exact_match": 100,
            "validation_metrics/f1": 100,
        }
        assert math.isnan(call.kwargs["loss"]) == misaligned
    assert model.training
