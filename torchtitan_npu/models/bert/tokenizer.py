# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""BERT WordPiece tokenization with sentence-pair special tokens."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from tokenizers import BertWordPieceTokenizer, Tokenizer  # pyrefly: ignore [missing-module-attribute]
from tokenizers.models import WordPiece
from torchtitan.components.tokenizer import BaseTokenizer

from .pretrained import read_bert_config


class BertTokenizer(BaseTokenizer):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        pass

    def __init__(self, config: Config, *, tokenizer_path: str):
        super().__init__()
        root = Path(tokenizer_path)
        if (root / "tokenizer.json").is_file():
            self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        else:
            with (root / "tokenizer_config.json").open(encoding="utf-8") as stream:
                settings = json.load(stream)
            if "do_lower_case" not in settings or (root / "added_tokens.json").exists():
                raise ValueError(
                    "Provide tokenizer.json, or vocab.txt plus an explicit do_lower_case without added tokens"
                )
            self.tokenizer = BertWordPieceTokenizer(
                str(root / "vocab.txt"),
                lowercase=settings["do_lower_case"],
                strip_accents=settings.get("strip_accents"),
                handle_chinese_chars=settings.get("tokenize_chinese_chars", True),
                clean_text=settings.get("clean_text", True),
            )._tokenizer
            for index, token in settings.get("added_tokens_decoder", {}).items():
                if self.tokenizer.token_to_id(token["content"]) != int(index):
                    raise ValueError("Custom added tokens require tokenizer.json")
        if not isinstance(self.tokenizer.model, WordPiece):
            raise ValueError("BERT requires a WordPiece tokenizer")
        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        self.cls_id = self.tokenizer.token_to_id("[CLS]")
        self.sep_id = self.tokenizer.token_to_id("[SEP]")
        self.mask_id = self.tokenizer.token_to_id("[MASK]")
        if any(value is None for value in (self.pad_id, self.cls_id, self.sep_id)):
            raise ValueError("BERT tokenizer must define [PAD], [CLS] and [SEP]")
        hf_config = read_bert_config(tokenizer_path)
        if self.pad_id != hf_config.get("pad_token_id", 0):
            raise ValueError("Tokenizer [PAD] ID does not match the BERT config")
        if max(self.tokenizer.get_vocab().values()) >= hf_config["vocab_size"]:
            raise ValueError("Tokenizer IDs exceed the pretrained BERT vocabulary")
        # Offline preparation hashes the serialized asset before any runtime
        # padding or truncation overrides.
        self.asset_sha256 = hashlib.sha256(self.tokenizer.to_str().encode()).hexdigest()
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        probe = self.tokenizer.encode("", "", add_special_tokens=True)
        if probe.ids != [self.cls_id, self.sep_id, self.sep_id] or probe.type_ids != [0, 0, 1]:
            raise ValueError("Tokenizer must implement BERT [CLS] A [SEP] B [SEP] post-processing")

    # pyrefly: ignore [bad-override]
    def encode(self, text: str, text_pair: str | None = None, *, add_special_tokens: bool = True) -> list[int]:
        return self.tokenizer.encode(text, text_pair, add_special_tokens=add_special_tokens).ids

    def decode(self, token_ids: list[int], **kwargs) -> str:  # pyrefly: ignore [bad-override]
        return self.tokenizer.decode(token_ids, **kwargs)

    def get_vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size(with_added_tokens=True)
