# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run Qwen recipe datasets through the real stateful chat loader."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config import ParallelismConfig
from torchtitan.models.common.attention import VarlenMetadata
from torchtitan.trainer import Trainer

from torchtitan_npu.models.qwen3_5 import config_registry as recipes
from torchtitan_npu.models.qwen3_5 import model_registry

pytestmark = pytest.mark.cpu


class _TokenizedChat:
    """Deterministic role and content tokens for checking label positions."""

    eos_id = 1
    pad_id = 1
    bos_id = 2
    paragraph_separator_id = 6
    role_ids = {"user": 3, "assistant": 4, "system": 5}

    def __init__(self, *, append_eos=True):
        self.append_eos = append_eos
        self.user_prompts = []

    def apply_chat_template(self, messages, add_generation_prompt=False):
        tokens = []
        for message in messages:
            tokens.append(str(self.role_ids[message["role"]]))
            content = message["content"]
            if message["role"] == "user":
                self.user_prompts.append(content)
            tokens.extend(content.replace("\n\n", f" {self.paragraph_separator_id} ").split())
        if add_generation_prompt:
            tokens.append(str(self.role_ids["assistant"]))
        elif self.append_eos:
            tokens.append(str(self.eos_id))
        return " ".join(tokens) + "\n"

    def encode(self, text, *, add_bos=False, add_eos=False):
        tokens = [int(token) for token in text.split()]
        if add_bos:
            tokens.insert(0, self.bos_id)
        if add_eos:
            tokens.append(self.eos_id)
        return tokens


def _messages(question, answer):
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _loader(
    monkeypatch,
    files,
    *,
    seq_len,
    recipe=recipes.qwen35_27b_long_text_sft,
    infinite=False,
    rank=0,
    world=1,
    batch=1,
    tokenizer=None,
):
    monkeypatch.setenv("DATA_FILES", ",".join(str(path) for path in files))
    config = recipe().dataloader
    config.num_workers = 0
    config.persistent_workers = False
    config.pin_memory = False
    config.prefetch_factor = None
    config.infinite = infinite
    config.load_dataset_kwargs["cache_dir"] = str(files[0].parent / "hf-cache")
    return config.build(
        dp_world_size=world,
        dp_rank=rank,
        tokenizer=tokenizer if tokenizer is not None else _TokenizedChat(),
        seq_len=seq_len,
        local_batch_size=batch,
    )


def _compare_batch(actual, expected):
    inputs, labels = actual
    expected_inputs, expected_labels = expected
    assert inputs.keys() == expected_inputs.keys()
    for key in inputs:
        torch.testing.assert_close(inputs[key], expected_inputs[key])
    torch.testing.assert_close(labels, expected_labels)


def _supervised(labels):
    return labels[labels != IGNORE_INDEX].tolist()


def _packed_segments(inputs, labels):
    """Read the positions contract supplied to the decoder, including padding."""
    for tokens, targets, positions in zip(inputs["input"], labels, inputs["positions"], strict=True):
        starts = (positions == 0).nonzero(as_tuple=True)[0].tolist()
        assert starts[0] == 0
        for start, end in zip(starts, starts[1:] + [tokens.numel()], strict=True):
            torch.testing.assert_close(positions[start:end], torch.arange(end - start))
            yield tokens[start:end].tolist(), targets[start:end].tolist()


@pytest.mark.parametrize(
    ("row", "question", "answer", "prompt_text"),
    [
        pytest.param(_messages("10", "51"), [10], [51], "10", id="messages"),
        pytest.param({"prompt": "11", "response": "52 53"}, [11], [52, 53], "11", id="prompt-response"),
        pytest.param({"instruction": "12", "output": "54"}, [12], [54], "12", id="instruction"),
        pytest.param(
            {"instruction": "13", "input": "14 15", "output": "55"},
            [13, 6, 14, 15],
            [55],
            "13\n\n14 15",
            id="instruction-with-input",
        ),
        pytest.param(
            {"instruction": "16", "input": "", "output": "56"},
            [16],
            [56],
            "16",
            id="empty-optional-input",
        ),
    ],
)
@pytest.mark.parametrize("template_has_eos", [False, True])
def test_long_recipe_keeps_first_assistant_token_and_single_eos(
    tmp_path, monkeypatch, row, question, answer, prompt_text, template_has_eos
):
    dataset = _write(tmp_path / "chat.jsonl", [row])
    tokenizer = _TokenizedChat(append_eos=template_has_eos)
    loader = _loader(monkeypatch, [dataset], seq_len=16, tokenizer=tokenizer)

    [batch] = list(loader)
    inputs, labels = batch

    expected_tokens = [2, 3, *question, 4, *answer]
    expected_labels = [IGNORE_INDEX] * (2 + len(question)) + [*answer, 1]
    segments = list(_packed_segments(inputs, labels))
    assert segments == [
        (expected_tokens, expected_labels),
        ([1] * (16 - len(expected_tokens)), [IGNORE_INDEX] * (16 - len(expected_tokens))),
    ]
    assert _supervised(labels) == [*answer, 1]
    assert tokenizer.user_prompts == [prompt_text, prompt_text]
    assert (tmp_path / "hf-cache").is_dir()
    assert labels.numel() == 16 and labels.dtype == torch.long


@pytest.mark.parametrize("recipe", [recipes.qwen35_27b_4k_sft, recipes.qwen35_27b_long_text_sft])
def test_sft_full_row_has_two_separately_supervised_documents(tmp_path, monkeypatch, recipe):
    rows = [_messages("10", "50"), _messages("11", "51")]
    dataset = _write(tmp_path / "chat.jsonl", rows)
    loader = _loader(monkeypatch, [dataset], seq_len=10, recipe=recipe)

    [(inputs, labels)] = list(loader)

    segments = list(_packed_segments(inputs, labels))
    assert len(segments) == 2
    assert {tokens[2] for tokens, _ in segments} == {10, 11}
    for tokens, targets in segments:
        assert tokens == [2, 3, tokens[2], 4, tokens[2] + 40]
        assert targets == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, tokens[2] + 40, 1]
    assert inputs["positions"].tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]]
    assert (labels != IGNORE_INDEX).sum().item() == 4


@pytest.fixture
def trainer():
    spec = model_registry("debugmodel", attn_backend="varlen")
    with torch.device("meta"):
        model = spec.model.build()
    model.vision_encoder = None
    return SimpleNamespace(
        model_parts=[model],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        device=torch.device("cpu"),
        config=SimpleNamespace(parallelism=ParallelismConfig(spmd_backend="partial_dtensor")),
        ntokens_seen=0,
    )


def _assert_decoder_sees_packed_row(trainer, batch):
    inputs, labels = batch
    tokens, targets, extra = Trainer.post_dataloading_process(trainer, inputs, labels)

    torch.testing.assert_close(tokens, inputs["input"], atol=0, rtol=0)
    torch.testing.assert_close(targets, labels, atol=0, rtol=0)
    torch.testing.assert_close(extra["positions"], inputs["positions"], atol=0, rtol=0)
    masks = extra["attention_masks"]
    assert set(masks) == {"quadratic_attention", "deltanet"}
    assert isinstance(masks["deltanet"], VarlenMetadata)
    assert masks["quadratic_attention"] is masks["deltanet"]
    return masks["deltanet"]


def test_long_sft_sources_and_trailing_padding_reach_both_qwen_attention_consumers(tmp_path, monkeypatch, trainer):
    first = _write(tmp_path / "first.jsonl", [{"instruction": "11", "input": "12 13", "output": "61 62"}])
    second = _write(tmp_path / "second.jsonl", [{"instruction": "21", "input": "", "output": "71"}])
    tokenizer = _TokenizedChat(append_eos=False)
    loader = _loader(monkeypatch, [first, second], seq_len=20, tokenizer=tokenizer)

    [batch] = list(loader)
    inputs, labels = batch
    metadata = _assert_decoder_sees_packed_row(trainer, batch)
    segments = list(_packed_segments(inputs, labels))

    expected = [
        ([2, 3, 11, 6, 12, 13, 4, 61, 62], [IGNORE_INDEX] * 6 + [61, 62, 1]),
        ([2, 3, 21, 4, 71], [IGNORE_INDEX] * 3 + [71, 1]),
    ]
    assert len(segments) == 3 and sorted(segments[:2]) == expected
    assert segments[-1] == ([1] * 6, [IGNORE_INDEX] * 6)
    first_length = len(segments[0][0])
    offsets = [0, first_length, 14, 20]
    assert metadata.cu_seq_q.tolist() == metadata.cu_seq_k.tolist() == offsets
    assert metadata.max_q == metadata.max_k == 9
    assert sorted(_supervised(labels)) == [1, 1, 61, 62, 71]
    assert trainer.ntokens_seen == 20
    assert "11\n\n12 13" in tokenizer.user_prompts


@pytest.mark.parametrize("stop_after", [1, 3])
def test_multisource_instruction_recipe_resumes_the_same_qwen_batches(tmp_path, monkeypatch, trainer, stop_after):
    rows = [
        {"instruction": str(i), "input": str(i + 30) if i % 2 else "", "output": f"{i + 50} {i + 80}"}
        for i in range(10, 18)
    ]
    files = [
        _write(tmp_path / "one.jsonl", rows[:4]),
        _write(tmp_path / "two.jsonl", rows[4:]),
    ]
    original = _loader(monkeypatch, files, seq_len=10)
    iterator = iter(original)
    prefix = [next(iterator) for _ in range(stop_after)]
    checkpoint = tmp_path / "loader-state"
    dcp.save({"loader": original}, checkpoint_id=checkpoint)
    remainder = list(iterator)

    fresh = _loader(monkeypatch, files, seq_len=10)
    dcp.load({"loader": fresh}, checkpoint_id=checkpoint)
    resumed = list(fresh)

    assert len(resumed) == len(rows) - stop_after
    for actual, expected in zip(resumed, remainder, strict=True):
        _compare_batch(actual, expected)

    # Each sample crosses recipe normalization, the stateful loader, and
    # Qwen's varlen mask construction as the same labeled document.
    seen = []
    for batch in prefix + resumed:
        metadata = _assert_decoder_sees_packed_row(trainer, batch)
        document, pad = list(_packed_segments(*batch))
        tokens, labels = document
        question = tokens[2]
        prompt = [question, 6, question + 30] if question % 2 else [question]
        assert tokens == [2, 3, *prompt, 4, question + 50, question + 80]
        assert labels == [IGNORE_INDEX] * (2 + len(prompt)) + [question + 50, question + 80, 1]
        assert pad == ([1] * (10 - len(tokens)), [IGNORE_INDEX] * (10 - len(tokens)))
        assert metadata.cu_seq_q.tolist() == [0, len(tokens), 10]
        seen.append(question)
    assert sorted(seen) == list(range(10, 18))
    assert trainer.ntokens_seen == len(rows) * 10


@pytest.mark.parametrize(
    ("row", "expected_user", "expected_assistant"),
    [
        pytest.param(
            {"prompt": "  user\nrequest  ", "response": "answer\n", "instruction": "other", "output": "other"},
            "  user\nrequest  ",
            "answer\n",
            id="prompt-pair-takes-precedence-over-instruction",
        ),
        pytest.param(
            {"instruction": "请处理", "input": "输入\n保留", "output": "完成"},
            "请处理\n\n输入\n保留",
            "完成",
            id="paragraph-separator-keeps-content",
        ),
        pytest.param(
            {"instruction": "question", "input": None, "output": "answer"},
            "question",
            "answer",
            id="null-input-does-not-add-a-paragraph",
        ),
    ],
)
def test_long_recipe_normalizes_supported_sample_fields(monkeypatch, row, expected_user, expected_assistant):
    monkeypatch.setenv("DATA_FILES", "first.jsonl,second.jsonl")
    config = recipes.qwen35_27b_long_text_sft().dataloader
    before = copy.deepcopy(row)

    messages = config.sample_processor(row)

    assert messages == [
        {"role": "user", "content": expected_user},
        {"role": "assistant", "content": expected_assistant},
    ]
    assert row == before


@pytest.mark.parametrize("recipe", [recipes.qwen35_27b_4k_sft, recipes.qwen35_27b_long_text_sft])
def test_explicit_messages_keep_text_and_role_order_on_both_launchers(monkeypatch, recipe):
    monkeypatch.setenv("DATA_FILES", "chat.jsonl")
    row = _messages("first\n\nsecond", "assistant\nanswer")
    row.update({"prompt": "unused question", "response": "unused answer"})
    messages = recipe().dataloader.sample_processor(row)

    assert messages == [
        {"role": "user", "content": "first\n\nsecond"},
        {"role": "assistant", "content": "assistant\nanswer"},
    ]
