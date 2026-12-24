# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contracts for the V4.1 aligned text SFT path."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import Configurable
from torchtitan.config.override import OverrideConfig, apply_overrides

from torchtitan_npu.models.deepseek_v4_1 import chat_dataset
from torchtitan_npu.models.deepseek_v4_1.vision.language_encoder import DeepSeekV41VisionLanguageEncoder
from torchtitan_npu.patches.torchtitan.hf_datasets.text_datasets import PAD_ID, AlignedHuggingfaceDataloader

pytestmark = pytest.mark.cpu
ASSETS = Path(__file__).resolve().parents[3] / "assets"


@pytest.fixture(scope="module")
def tokenizer():
    return HuggingFaceTokenizer(tokenizer_path=str(ASSETS / "deepseek_v3"))


@dataclass(kw_only=True, slots=True)
class _RootConfig(Configurable.Config):
    dataloader: AlignedHuggingfaceDataloader.Config


class _StubEncoder:
    def encode_messages_with_assistant_mask(self, messages, tokenizer, **kwargs):
        self.messages = messages
        answer = messages[-1]["content"]
        if answer == "long":
            return "", [10] * 66, [True] * 66, [], []
        if answer == "empty":
            return "", [10, 11], [False, False], [], []
        return "", [10, 11, 12, tokenizer.eos_id], [False, False, True, True], [], []


def _row(answer):
    return {"messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": answer}]}


def _loader(tmp_path, tokenizer, monkeypatch, rows, *, infinite=False):
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(chat_dataset, "DeepSeekV41VisionLanguageEncoder", lambda *_args, **_kwargs: _StubEncoder())
    root = _RootConfig(
        dataloader=AlignedHuggingfaceDataloader.Config(
            dataset_path=str(path), per_doc_alignment=16, infinite=infinite, num_workers=0
        )
    )
    applied = apply_overrides(
        OverrideConfig(imports=["torchtitan_npu.override.deepseek_v4_1.chat_dataloader.sft"]), root
    )
    assert applied and isinstance(root.dataloader, chat_dataset.DeepSeekV41ChatDataLoader.Config)
    assert root.dataloader.per_doc_alignment == 16
    assert root.dataloader.sample_processor is chat_dataset.sft_messages
    return root.dataloader.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, seq_len=64, local_batch_size=1)


def test_text_sft_roles_and_tools(tmp_path, tokenizer, monkeypatch):
    loader = _loader(tmp_path, tokenizer, monkeypatch, [_row("answer")])
    messages = [
        {"role": "developer", "content": "Policy"},
        {"role": "user", "content": "Question"},
        {"role": "last_reminder", "content": "Reminder"},
        {"role": "assistant", "content": "answer"},
    ]
    assert [msg["role"] for msg in chat_dataset.sft_messages({"messages": messages})] == [
        "system",
        "user",
        "latest_reminder",
        "assistant",
    ]
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    loader.dataset._tokenize_sample({"messages": messages, "tools": tools})
    assert loader.dataset._encoder.messages[0]["tools"] == tools
    messages[1]["content"] = [{"type": "image", "path": "image.png"}]
    with pytest.raises(ValueError, match="text-only"):
        chat_dataset.sft_messages({"messages": messages})


def test_text_sft_packing_and_invalid_shards(tmp_path, tokenizer, monkeypatch):
    loader = _loader(tmp_path, tokenizer, monkeypatch, [_row("answer"), _row("long"), _row("empty"), _row("answer")])
    inputs, labels = next(iter(loader))
    assert inputs["input"].shape == labels.shape == (1, 64)
    assert int(labels.ne(IGNORE_INDEX).sum()) == 4
    for start in (0, 16):
        padded_input = inputs["input"][0].narrow(0, start, 16)
        padded_labels = labels[0].narrow(0, start, 16)
        positions = inputs["positions"][0].narrow(0, start, 16)
        assert padded_input[:3].tolist() == [10, 11, 12]
        assert padded_labels[:3].tolist() == [IGNORE_INDEX, 12, tokenizer.eos_id]
        assert (padded_input[3:] == PAD_ID).all()
        assert (padded_labels[3:] == IGNORE_INDEX).all()
        assert torch.equal(positions, torch.arange(16))
    empty = _loader(tmp_path, tokenizer, monkeypatch, [_row("long"), _row("empty")], infinite=True)
    with pytest.raises(ValueError, match="no valid samples"):
        next(iter(empty))


def test_text_sft_masks_zero_width_eos_and_tool_call(tokenizer):
    # The stub reproduces the official suffix-only context API and drops historical thinking.
    eos = tokenizer.tokenizer.id_to_token(tokenizer.eos_id)

    def encode(messages, *, context=None, return_multi_modal_data=False, **kwargs):
        context = context or []
        last_user = max((i for i, msg in enumerate(context + messages) if msg["role"] == "user"), default=-1)
        prompt = ""
        for index, message in enumerate(messages, start=len(context)):
            if message["role"] == "assistant":
                if index > last_user:
                    prompt += message.get("reasoning_content", "")
                prompt += message["content"]
                if message.get("tool_calls"):
                    prompt += "<tool>lookup</tool>"
                if not message.get("wo_eos"):
                    prompt += eos
            else:
                prompt += f"[{message['role']}]{message['content']}"
        return (prompt, {"images": []}) if return_multi_modal_data else prompt

    class ZeroWidthEosTokenizer:
        def encode(self, prompt):
            result = tokenizer.tokenizer.encode(prompt)
            offsets = [
                (0, 0) if token == tokenizer.eos_id else offset
                for token, offset in zip(result.ids, result.offsets, strict=True)
            ]
            return SimpleNamespace(ids=result.ids, offsets=offsets)

        def id_to_token(self, token):
            return tokenizer.tokenizer.id_to_token(token)

    encoder = DeepSeekV41VisionLanguageEncoder.__new__(DeepSeekV41VisionLanguageEncoder)
    encoder._encode_messages = encode
    encoder._image_placeholder = "<image>"
    encoder.thinking_mode, encoder.drop_thinking = "thinking", True
    encoder.add_default_bos_token, encoder.reasoning_effort = True, None
    messages = [
        {"role": "user", "content": "First"},
        {"role": "assistant", "content": "Calling", "reasoning_content": "Hidden", "tool_calls": [{}]},
        {"role": "tool", "content": "Tool result"},
        {"role": "user", "content": "Second"},
        {"role": "assistant", "content": "Answer", "wo_eos": True},
        {"role": "user", "content": "Third"},
        {"role": "assistant", "content": "Final"},
    ]
    _, ids, mask, _, _ = encoder.encode_messages_with_assistant_mask(
        messages, SimpleNamespace(tokenizer=ZeroWidthEosTokenizer(), eos_id=tokenizer.eos_id)
    )
    assert [keep for token, keep in zip(ids, mask, strict=True) if token == tokenizer.eos_id] == [True, True]
    supervised = tokenizer.tokenizer.decode([token for token, keep in zip(ids, mask, strict=True) if keep])
    assert "lookup" in supervised and "Final" in supervised
    assert "Hidden" not in supervised and "Tool result" not in supervised
