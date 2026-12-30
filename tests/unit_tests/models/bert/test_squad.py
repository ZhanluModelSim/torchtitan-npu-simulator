# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import json
import logging
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace

from torchtitan_npu.models.bert.loss import _question_answering_loss
from torchtitan_npu.models.bert.squad import build_features, squad_metrics


def _tokenizer():
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    vocab.update({word: index for index, word in enumerate(("what", "is", "alpha", "beta", "gamma"), start=4)})
    tokenizer = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    return SimpleNamespace(tokenizer=tokenizer, cls_id=2, sep_id=3, pad_id=0)


def _write(path, *, impossible=False):
    context = "alpha beta gamma"
    answer = {"text": "beta", "answer_start": context.index("beta")}
    payload = {
        "version": "2.0" if impossible else "1.1",
        "data": [
            {
                "title": "fixture",
                "paragraphs": [
                    {
                        "context": context,
                        "qas": [
                            {
                                "id": "q1",
                                "question": "what is beta",
                                "is_impossible": impossible,
                                "answers": [] if impossible else [answer],
                            }
                        ],
                    }
                ],
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_squad_v1_features_align_answer_and_metrics(tmp_path):
    path = tmp_path / "train.json"
    _write(path)
    examples, features, version_2 = build_features(
        path,
        _tokenizer(),
        max_seq_length=16,
        doc_stride=4,
        max_query_length=8,
        training=True,
    )
    assert not version_2
    feature = next(feature for feature in features if feature.start_position > 0)
    start = torch.full((len(features), 16), -10.0)
    end = torch.full((len(features), 16), -10.0)
    for index, item in enumerate(features):
        start[index, item.start_position] = 10.0
        end[index, item.end_position] = 10.0
    metrics = squad_metrics(examples, features, start, end, version_2=False)
    assert metrics == pytest.approx({"exact_match": 100.0, "f1": 100.0})
    assert feature.input_ids[feature.start_position] != 0


def test_squad_skips_training_example_with_misaligned_answer(tmp_path, caplog):
    path = tmp_path / "misaligned.json"
    path.write_text(
        json.dumps(
            {
                "version": "1.1",
                "data": [
                    {
                        "paragraphs": [
                            {
                                "context": "red blue",
                                "qas": [
                                    {
                                        "id": "bad-offset",
                                        "question": "what is red",
                                        "answers": [{"text": "red", "answer_start": 4}],
                                    }
                                ],
                            }
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        examples, features, _ = build_features(
            path,
            _tokenizer(),
            max_seq_length=16,
            doc_stride=4,
            max_query_length=8,
            training=True,
        )

    assert examples == []
    assert features == []
    assert "answer does not match its offset" in caplog.text


@pytest.mark.parametrize("start", [1, 6])
def test_squad_offsets_within_repeated_word(tmp_path, start):
    path = tmp_path / "repeated.json"
    _write(path)
    payload = json.loads(path.read_text())
    paragraph = payload["data"][0]["paragraphs"][0]
    paragraph["context"] = "alpha-alpha"
    paragraph["qas"][0]["answers"] = [{"text": "alpha", "answer_start": start}]
    path.write_text(json.dumps(payload))
    kwargs = dict(max_seq_length=16, doc_stride=4, max_query_length=8, training=True)

    examples, features, _ = build_features(path, _tokenizer(), **kwargs)

    if start == 1:
        assert not examples and not features
        examples, features, _ = build_features(path, _tokenizer(), **{**kwargs, "training": False})
        assert examples[0].answers == (("alpha", 1),)
        assert (features[0].start_position, features[0].end_position) == (-100, -100)
    else:
        feature = features[0]
        assert feature.context_offsets[feature.start_position] == (6, 11)
        assert feature.start_position == feature.end_position


def test_squad_doc_stride_is_window_start_distance(tmp_path):
    path = tmp_path / "long_context.json"
    context = "alpha beta gamma alpha beta gamma alpha beta gamma"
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
                                        "question": "what is beta",
                                        "answers": [{"text": "beta", "answer_start": context.index("beta")}],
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
    _, features, _ = build_features(
        path,
        _tokenizer(),
        max_seq_length=10,
        doc_stride=4,
        max_query_length=3,
        training=True,
    )
    context_start = 3 + 2
    first_context_start = features[0].context_offsets[context_start]
    second_context_start = features[1].context_offsets[context_start]
    assert first_context_start == (0, 5)
    assert second_context_start == (23, 27)


def test_squad_features_mark_maximum_context_window(tmp_path):
    path = tmp_path / "max_context.json"
    context = "alpha beta gamma alpha beta gamma alpha beta gamma"
    path.write_text(
        json.dumps(
            {
                "version": "1.1",
                "data": [
                    {
                        "paragraphs": [
                            {
                                "context": context,
                                "qas": [
                                    {
                                        "id": "q1",
                                        "question": "what",
                                        "answers": [{"text": "beta", "answer_start": context.index("beta")}],
                                    }
                                ],
                            }
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _, features, _ = build_features(
        path,
        _tokenizer(),
        max_seq_length=10,
        doc_stride=4,
        max_query_length=1,
        training=True,
    )
    assert len(features) == 2
    # The overlapping token at character offset 23 is scored only in its
    # maximum-context window, matching Google's run_squad.py.
    assert features[0].token_is_max_context[7]
    assert not features[1].token_is_max_context[3]


def test_squad_v2_impossible_uses_null_prediction(tmp_path):
    path = tmp_path / "dev.json"
    _write(path, impossible=True)
    examples, features, version_2 = build_features(
        path,
        _tokenizer(),
        max_seq_length=16,
        doc_stride=4,
        max_query_length=8,
        training=False,
    )
    assert version_2
    start = torch.zeros((len(features), 16))
    end = torch.zeros((len(features), 16))
    start[:, 0] = 10
    end[:, 0] = 10
    assert squad_metrics(examples, features, start, end, version_2=True) == pytest.approx(
        {"exact_match": 100.0, "f1": 100.0}
    )


@pytest.mark.parametrize(
    ("golds", "predict_null", "expected"),
    [
        (["interventionism", "."], True, 0.0),
        ([".", "interventionism"], False, 100.0),
        (["the", "interventionism"], True, 0.0),
        ([".", "the"], True, 100.0),
        ([".", "the"], False, 0.0),
    ],
)
def test_squad_v2_scores_only_nonempty_normalized_golds(tmp_path, golds, predict_null, expected):
    context = "interventionism in the US."
    answers = [{"text": text, "answer_start": context.index(text)} for text in golds]
    paragraph = {"context": context, "qas": [{"id": "q1", "question": "what", "answers": answers}]}
    path = tmp_path / "dev.json"
    path.write_text(json.dumps({"version": "2.0", "data": [{"paragraphs": [paragraph]}]}))
    examples, features, version_2 = build_features(
        path, _tokenizer(), max_seq_length=16, doc_stride=4, max_query_length=8, training=False
    )
    (feature,) = features
    logits = torch.zeros(1, 16)
    position = 0 if predict_null else feature.context_offsets.index((0, len("interventionism")))
    logits[0, position] = 10

    metrics = squad_metrics(examples, features, logits, logits, version_2=version_2)
    assert metrics == {"exact_match": expected, "f1": expected}


def test_question_answering_loss_validates_and_sums_start_end_ce():
    logits = (torch.tensor([[2.0, 0.0]]), torch.tensor([[0.0, 2.0]]))
    labels = torch.tensor([[0, 1]])
    expected = torch.nn.functional.cross_entropy(logits[0], labels[:, 0]) + torch.nn.functional.cross_entropy(
        logits[1], labels[:, 1]
    )
    assert _question_answering_loss(logits, labels) == pytest.approx(expected)
    with pytest.raises(ValueError, match="SQuAD expects"):
        _question_answering_loss(logits, torch.tensor([0]))


@pytest.mark.parametrize(
    ("context", "answer", "candidate_offsets", "expected"),
    [
        ("alpha beta", "alpha", [(0, 5), (6, 10)], {"exact_match": 100.0, "f1": 100.0}),
        ("alpha .", ".", [(6, 7)], {"exact_match": 100.0, "f1": 0.0}),
    ],
)
def test_squad_v1_scores_tied_spans_and_punctuation(tmp_path, context, answer, candidate_offsets, expected):
    answers = [{"text": answer, "answer_start": context.index(answer)}]
    paragraph = {"context": context, "qas": [{"id": "q", "question": "what", "answers": answers}]}
    path = tmp_path / "dev.json"
    path.write_text(json.dumps({"version": "1.1", "data": [{"paragraphs": [paragraph]}]}))
    examples, features, version_2 = build_features(
        path, _tokenizer(), max_seq_length=16, doc_stride=4, max_query_length=8, training=False
    )
    logits = torch.zeros(1, 16)
    for offset in candidate_offsets:
        logits[0, features[0].context_offsets.index(offset)] = 10
    assert squad_metrics(examples, features, logits, logits, version_2=version_2, max_answer_length=1) == expected
