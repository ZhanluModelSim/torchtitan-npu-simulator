# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""SQuAD feature conversion and official-style evaluation helpers."""

from __future__ import annotations

import collections
import json
import logging
import math
import re
import string
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SquadExample:
    example_id: str
    question: str
    context: str
    answers: tuple[tuple[str, int], ...]
    is_impossible: bool


@dataclass(frozen=True, slots=True)
class SquadFeature:
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    token_type_ids: tuple[int, ...]
    start_position: int
    end_position: int
    example_index: int
    context_offsets: tuple[tuple[int, int] | None, ...]
    token_is_max_context: tuple[bool, ...]


def _read_json(path: str | Path, *, expected_v2: bool | None) -> tuple[list[SquadExample], bool]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    examples = []
    seen_ids = set()
    for article in payload.get("data", []):
        for paragraph in article.get("paragraphs", []):
            context = paragraph.get("context", "")
            if not isinstance(context, str) or not context:
                raise ValueError("SQuAD paragraph context must be a non-empty string")
            for qa in paragraph.get("qas", []):
                example_id = str(qa.get("id", ""))
                question = " ".join(str(qa.get("question", "")).split())
                if not example_id or not question:
                    raise ValueError("SQuAD examples require non-empty id and question")
                if example_id in seen_ids:
                    raise ValueError(f"Duplicate SQuAD example id: {example_id}")
                seen_ids.add(example_id)
                impossible = bool(qa.get("is_impossible", False))
                answers = []
                for answer in qa.get("answers", []) or []:
                    text = str(answer.get("text", ""))
                    if not text:
                        raise ValueError(f"Missing SQuAD answer text for {example_id}")
                    start = answer.get("answer_start")
                    answers.append((text, start if type(start) is int else -1))
                if not impossible and not answers:
                    raise ValueError(f"SQuAD v1.1 example {example_id} has no answer")
                examples.append(SquadExample(example_id, question, context, tuple(answers), impossible))
    if not examples:
        raise ValueError(f"SQuAD dataset is empty: {path}")
    major = str(payload.get("version", "")).strip().lower().removeprefix("v").split(".", 1)[0]
    has_impossible = any(example.is_impossible for example in examples)
    if major == "1" and has_impossible:
        raise ValueError(f"{path} declares SQuAD v1 but contains unanswerable questions")
    # An unversioned, all-answerable subset is valid for either recipe.
    if major not in {"1", "2"} and not has_impossible:
        return examples, bool(expected_v2)
    detected_v2 = has_impossible or major == "2"
    if expected_v2 is not None and expected_v2 != detected_v2:
        raise ValueError(f"{path} contains SQuAD v{2 if detected_v2 else 1} data, expected v{2 if expected_v2 else 1}")
    return examples, detected_v2


def _find_answer_tokens(offsets: list[tuple[int, int]], answer_start: int, answer_end: int) -> tuple[int, int] | None:
    starts = [index for index, (start, end) in enumerate(offsets) if end > answer_start and start < answer_end]
    if not starts:
        return None
    first, last = starts[0], starts[-1]
    if offsets[first][0] > answer_start or offsets[last][1] < answer_end:
        return None
    return first, last


def _check_is_max_context(doc_spans: list[tuple[int, int]], current: int, position: int) -> bool:
    best_score: float | None = None
    best_span: int | None = None
    for span_index, (start, length) in enumerate(doc_spans):
        end = start + length - 1
        if position < start or position > end:
            continue
        left_context = position - start
        right_context = end - position
        score = min(left_context, right_context) + 0.01 * length
        if best_score is None or score > best_score:
            best_score = score
            best_span = span_index
    return current == best_span


def build_features(
    path: str | Path,
    tokenizer,
    *,
    max_seq_length: int,
    doc_stride: int,
    max_query_length: int,
    training: bool,
    version_2_with_negative: bool | None = None,
) -> tuple[list[SquadExample], list[SquadFeature], bool]:
    if max_seq_length < 8 or doc_stride <= 0 or max_query_length <= 0:
        raise ValueError("SQuAD requires max_seq_length >= 8, positive doc_stride and max_query_length")
    examples, version_2 = _read_json(path, expected_v2=version_2_with_negative)
    raw_tokenizer = tokenizer.tokenizer
    cls_id, sep_id, pad_id = tokenizer.cls_id, tokenizer.sep_id, tokenizer.pad_id

    @lru_cache(maxsize=1)
    def encode_context(context):
        return raw_tokenizer.encode(context, add_special_tokens=False)

    features = []
    aligned_examples = []
    for example in examples:
        answer_token_span: tuple[int, int] | None = None
        context_encoding = encode_context(example.context)
        context_ids = context_encoding.ids
        context_offsets = context_encoding.offsets
        if not example.is_impossible:
            valid_answers = []
            for text, start in example.answers:
                end = start + len(text)
                if start < 0 or example.context[start:end] != text:
                    logger.warning("SQuAD answer does not match its offset: id=%s start=%d", example.example_id, start)
                    continue
                # Ignore whitespace outside the annotated token span when building CE labels.
                span = _find_answer_tokens(
                    context_offsets, start + len(text) - len(text.lstrip()), start + len(text.rstrip())
                )
                if span is not None:
                    valid_answers.append((text, start))
                    if answer_token_span is None:
                        answer_token_span = span
            if training:
                if not valid_answers:
                    logger.warning("Skipping SQuAD training question with no aligned answer: id=%s", example.example_id)
                    continue
                example = replace(example, answers=tuple(valid_answers))
        example_index = len(aligned_examples)
        aligned_examples.append(example)
        question_ids = raw_tokenizer.encode(example.question, add_special_tokens=False).ids[:max_query_length]
        if not context_ids:
            raise ValueError(f"SQuAD context tokenization is empty: {example.example_id}")
        max_context_tokens = max_seq_length - len(question_ids) - 3
        if max_context_tokens <= 0:
            raise ValueError(f"Question is too long for max_seq_length: {example.example_id}")
        # Google BERT defines ``doc_stride`` as the distance between the
        # starts of adjacent context windows.  The preceding window therefore
        # overlaps the next one by ``max_context_tokens - doc_stride`` tokens.
        doc_spans = []
        doc_start = 0
        while doc_start < len(context_ids):
            length = min(max_context_tokens, len(context_ids) - doc_start)
            doc_spans.append((doc_start, length))
            if doc_start + length == len(context_ids):
                break
            doc_start += min(length, doc_stride)
        for span_index, (doc_start, doc_length) in enumerate(doc_spans):
            doc_end = doc_start + doc_length
            chunk_ids = context_ids[doc_start:doc_end]
            chunk_offsets = context_offsets[doc_start:doc_end]
            input_ids = [cls_id, *question_ids, sep_id, *chunk_ids, sep_id]
            token_type_ids = [0] * (len(question_ids) + 2) + [1] * (len(chunk_ids) + 1)
            offsets: list[tuple[int, int] | None] = [None] * (len(question_ids) + 2)
            offsets.extend(chunk_offsets)
            offsets.append(None)
            token_is_max_context = [False] * (len(question_ids) + 2)
            token_is_max_context.extend(
                _check_is_max_context(doc_spans, span_index, doc_start + index) for index in range(doc_length)
            )
            token_is_max_context.append(False)
            attention_mask = [1] * len(input_ids)
            padding = max_seq_length - len(input_ids)
            input_ids.extend([pad_id] * padding)
            token_type_ids.extend([0] * padding)
            attention_mask.extend([0] * padding)
            offsets.extend([None] * padding)
            token_is_max_context.extend([False] * padding)
            # Use [CLS] for no answer in this window. Only unaligned evaluation
            # annotations have ignored labels; their questions still count toward EM/F1.
            start_position = end_position = 0 if example.is_impossible or answer_token_span is not None else -100
            if answer_token_span is not None:
                answer_start_token, answer_end_token = answer_token_span
                if doc_start <= answer_start_token and answer_end_token < doc_end:
                    offset = len(question_ids) + 2
                    start_position = answer_start_token - doc_start + offset
                    end_position = answer_end_token - doc_start + offset
            features.append(
                SquadFeature(
                    tuple(input_ids),
                    tuple(attention_mask),
                    tuple(token_type_ids),
                    start_position,
                    end_position,
                    example_index,
                    tuple(offsets),
                    tuple(token_is_max_context),
                )
            )
    return aligned_examples, features, version_2


def _normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        return "".join(char for char in value if char not in string.punctuation)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def _exact_match(prediction: str, ground_truth: str) -> float:
    return float(_normalize_answer(prediction) == _normalize_answer(ground_truth))


def _f1_score(prediction: str, ground_truth: str, *, version_2: bool) -> float:
    prediction_tokens = _normalize_answer(prediction).split()
    ground_truth_tokens = _normalize_answer(ground_truth).split()
    common = collections.Counter(prediction_tokens) & collections.Counter(ground_truth_tokens)
    overlap = sum(common.values())
    if version_2 and (not prediction_tokens or not ground_truth_tokens):
        return float(prediction_tokens == ground_truth_tokens)
    if not overlap:
        return 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)


def _best_span_candidates(feature: SquadFeature, start_logits, end_logits, *, n_best_size: int, max_answer_length: int):
    start_indexes = sorted(range(len(start_logits)), key=lambda index: float(start_logits[index]), reverse=True)[
        :n_best_size
    ]
    end_indexes = sorted(range(len(end_logits)), key=lambda index: float(end_logits[index]), reverse=True)[:n_best_size]
    candidates = []
    for start in start_indexes:
        for end in end_indexes:
            if start > end or end - start + 1 > max_answer_length:
                continue
            if not feature.token_is_max_context[start]:
                continue
            start_context_offset = feature.context_offsets[start]
            end_context_offset = feature.context_offsets[end]
            if start_context_offset is None or end_context_offset is None:
                continue
            start_offset = start_context_offset[0]
            end_offset = end_context_offset[1]
            if end_offset <= start_offset:
                continue
            candidates.append((float(start_logits[start]) + float(end_logits[end]), start_offset, end_offset))
    return candidates


def squad_score_totals(
    examples,
    predictions,
    *,
    version_2: bool,
    n_best_size: int = 20,
    max_answer_length: int = 30,
    null_score_diff_threshold: float = 0.0,
) -> tuple[float, float, int, int]:
    """Score complete questions owned by this rank as their window logits arrive."""
    best_spans: dict[int, tuple[float, str]] = {}
    null_scores: dict[int, float] = {}
    feature_count = 0
    for feature, starts, ends in predictions:
        feature_count += 1
        index = feature.example_index
        null_scores[index] = min(null_scores.get(index, math.inf), float(starts[0]) + float(ends[0]))
        best = best_spans.get(index, (-math.inf, ""))
        for score, start, end in _best_span_candidates(
            feature, starts, ends, n_best_size=n_best_size, max_answer_length=max_answer_length
        ):
            if score > best[0]:
                best = score, examples[index].context[start:end]
        best_spans[index] = best

    exact = f1 = 0.0
    for index, (score, text) in best_spans.items():
        if version_2 and null_scores[index] - score > null_score_diff_threshold:
            text = ""
        golds = [answer for answer, _ in examples[index].answers if not version_2 or _normalize_answer(answer)] or [""]
        exact += max(_exact_match(text, gold) for gold in golds)
        f1 += max(_f1_score(text, gold, version_2=version_2) for gold in golds)
    return exact, f1, len(best_spans), feature_count


def squad_metrics(examples, features, start_logits, end_logits, **kwargs) -> dict[str, float]:
    predictions = zip(features, start_logits, end_logits, strict=True)
    exact, f1, count, _ = squad_score_totals(examples, predictions, **kwargs)
    if not count:
        raise ValueError("SQuAD scoring requires at least one evaluated question")
    return {"exact_match": 100 * exact / count, "f1": 100 * f1 / count}
