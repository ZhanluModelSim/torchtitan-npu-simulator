# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import runpy
from base64 import b64decode
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal, overload

from torchtitan.components.tokenizer import HuggingFaceTokenizer


class _Qwen4ChatTokens:
    """Implement the released encoder's special-token policy over the local BPE ranks."""

    def __init__(self, path, tokenizer_config):
        from tiktoken import Encoding

        ranks = {}
        with path.open("rb") as vocab:
            for line in vocab:
                if line.strip():
                    token, rank = line.split()
                    ranks[b64decode(token)] = int(rank)

        first_special = len(ranks)
        known_tokens = tokenizer_config["added_tokens_decoder"]
        # The published vocabulary reserves 276 IDs after the mergeable ranks.
        special_tokens = {
            known_tokens.get(str(token_id), {}).get("content", f"<|reserved_token_{token_id}|>"): token_id
            for token_id in range(first_special, first_special + 276)
        }
        self.encoding = Encoding(
            name=path.name,
            pat_str=tokenizer_config["pretokenize_regex"],
            mergeable_ranks=ranks,
            special_tokens=special_tokens,
        )

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.encoding.encode(text, allowed_special="all")
        return self.encoding.encode_ordinary(text)


@cache
def _load_chat_encoder(checkpoint_path):
    config_path = checkpoint_path / "tokenizer_config.json"
    if not config_path.is_file():
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    auto_map = config.get("auto_map") or {}
    if auto_map.get("AutoTokenizer") != ["tokenization_qwen4.Qwen4Tokenizer", None]:
        return None
    # The official encoder is standalone Python. Keep the same local checkpoint
    # trust boundary while avoiding Transformers' remote-code loader.
    encoder = runpy.run_path(str(checkpoint_path / "encoding_qwen4.py"))["Qwen4ChatEncoder"]
    return encoder(_Qwen4ChatTokens(checkpoint_path / "tiktoken.model", config))


class CheckpointTokenizer(HuggingFaceTokenizer):
    """Use the local fast tokenizer for text and the published Qwen4 encoder for chat."""

    @dataclass(kw_only=True, slots=True)
    class Config(HuggingFaceTokenizer.Config):
        pass

    def __init__(self, config: Config | None = None, *, tokenizer_path: str):
        root = Path(tokenizer_path)
        self.checkpoint_path = root
        compatibility = root / "tokenizer-compat"
        if (compatibility / "tokenizer.json").is_file() and not any(
            (root / name).is_file() for name in ("tokenizer.json", "vocab.json", "vocab.txt")
        ):
            root = compatibility
        super().__init__(config, tokenizer_path=str(root))

    def set_chat_template(self, template: str) -> None:
        # The compatibility template uses Transformers' generation blocks.
        # Qwen4 chat rendering is handled by the checkpoint's native encoder.
        if Path(self.tokenizer_path).name != "tokenizer-compat":
            super().set_chat_template(template)

    @property
    def _chat_encoder(self):
        return _load_chat_encoder(self.checkpoint_path)

    @overload
    def apply_chat_template(self, messages, *, tokenize: Literal[False] = False, **kwargs) -> str:
        raise NotImplementedError

    @overload
    def apply_chat_template(self, messages, *, tokenize: Literal[True], **kwargs) -> list[int]:
        raise NotImplementedError

    @overload
    def apply_chat_template(self, messages, *, tokenize: bool, **kwargs) -> str | list[int]:
        raise NotImplementedError

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False, **kwargs):
        encoder = self._chat_encoder
        if encoder is not None:
            render = encoder.render_tokens if tokenize else encoder.render_string
            return render(messages, add_generation_prompt=add_generation_prompt, **kwargs)
        rendered = super().apply_chat_template(messages, add_generation_prompt=add_generation_prompt, **kwargs)
        return self.encode(rendered) if tokenize else rendered

    def encode_chat_with_labels(self, messages, *, tools=None):
        encoder = self._chat_encoder
        if encoder is None:
            raise ValueError("Qwen4 chat training requires the published local native tokenizer assets")
        return encoder.render_tokens_and_labels(messages, tools=tools)
