# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for DSV4ChatEncoder context_len accounting."""

from pathlib import Path

import pytest

from torchtitan_npu.models.deepseek_v4.chat_encoder import DSV4ChatEncoder

pytestmark = pytest.mark.cpu


_STUB_ENCODING = """
def merge_tool_messages(messages):
    return list(messages)


def sort_tool_results_by_call_order(messages):
    return list(messages)


def render_message(index, messages, *, thinking_mode, drop_thinking, reasoning_effort):
    msg = messages[index]
    return f"<{msg['role']}:{msg['content']}>"
"""


class _CharTokenizer:
    def encode(self, text: str, *, add_bos: bool, add_eos: bool) -> list[int]:
        tokens = [1] if add_bos else []
        tokens.extend(ord(ch) for ch in text)
        if add_eos:
            tokens.append(2)
        return tokens


def _make_encoder(tmp_path: Path, context: list[dict[str, str]]) -> DSV4ChatEncoder:
    encoding_path = tmp_path / "encoding_dsv4.py"
    encoding_path.write_text(_STUB_ENCODING, encoding="utf-8")
    return DSV4ChatEncoder(
        encoding_module_path=str(encoding_path),
        thinking_mode="thinking",
        drop_thinking=True,
        context=context,
    )


def test_context_ending_with_developer_does_not_drop_sample_user_turn(tmp_path: Path):
    encoder = _make_encoder(
        tmp_path,
        context=[{"role": "developer", "content": "dev-ctx"}],
    )
    sample = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    full_text, full_tokens, assistant_mask = encoder.encode_messages_with_assistant_mask(
        sample, _CharTokenizer(), eos_id=2
    )

    assert full_text == "<user:hi><assistant:hello>"
    user_len = len("<user:hi>")
    assistant_end = user_len + len("<assistant:hello>")
    assert full_tokens[-1] == 2
    assert assistant_mask[:user_len] == [False] * user_len
    assert assistant_mask[user_len:assistant_end] == [True] * len("<assistant:hello>")


def test_context_user_then_developer_keeps_leading_sample_turn(tmp_path: Path):
    encoder = _make_encoder(
        tmp_path,
        context=[
            {"role": "user", "content": "prev"},
            {"role": "developer", "content": "dev-tail"},
        ],
    )
    sample = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]

    full_text, _, assistant_mask = encoder.encode_messages_with_assistant_mask(sample, _CharTokenizer(), eos_id=2)

    assert full_text == "<user:q><assistant:a>"
    user_len = len("<user:q>")
    assistant_end = user_len + len("<assistant:a>")
    assert assistant_mask[:user_len] == [False] * user_len
    assert all(assistant_mask[user_len:assistant_end])


def test_context_developer_preserved_when_sample_has_no_user_turn(tmp_path: Path):
    encoding_path = tmp_path / "encoding_dsv4.py"
    encoding_path.write_text(
        _STUB_ENCODING
        + """
def render_message(index, messages, *, thinking_mode, drop_thinking, reasoning_effort):
    msg = messages[index]
    prefix_roles = ",".join(m["role"] for m in messages[:index])
    return f"<{msg['role']}:{msg['content']}|ctx={prefix_roles}>"
""",
        encoding="utf-8",
    )
    encoder = DSV4ChatEncoder(
        encoding_module_path=str(encoding_path),
        thinking_mode="thinking",
        drop_thinking=True,
        context=[{"role": "developer", "content": "dev-ctx"}],
    )
    sample = [{"role": "assistant", "content": "reply"}]

    full_text, full_tokens, assistant_mask = encoder.encode_messages_with_assistant_mask(
        sample, _CharTokenizer(), eos_id=2
    )

    assert full_text == "<assistant:reply|ctx=developer>"
    assistant_len = len(full_text)
    assert full_tokens[-1] == 2
    assert assistant_mask[:assistant_len] == [True] * assistant_len
    assert assistant_mask[assistant_len:] == [False]
