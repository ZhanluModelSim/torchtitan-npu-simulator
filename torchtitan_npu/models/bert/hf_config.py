# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Read the supported, floating-point HF BERT architecture contract."""

import json
import math
import os
from pathlib import Path

GELU_APPROXIMATION = {
    "gelu": "none",
    "gelu_new": "tanh",
    "gelu_fast": "tanh",
    "gelu_pytorch_tanh": "tanh",
}


def read_bert_config(path: str) -> dict:
    with (Path(path) / "config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("model_type") != "bert":
        raise ValueError("The pretrained directory must contain a BERT config.json")
    hidden_act = config.setdefault("hidden_act", "gelu")
    if not isinstance(hidden_act, str) or hidden_act not in GELU_APPROXIMATION:
        raise ValueError(f"Unsupported HF BERT hidden_act: {hidden_act!r}")
    if config.get("position_embedding_type", "absolute") != "absolute":
        raise ValueError("Expected a BERT config with absolute position embeddings")
    if any(config.get(key) for key in ("is_decoder", "add_cross_attention", "pruned_heads", "quantization_config")):
        raise ValueError("Expected an unpruned, floating-point BERT encoder checkpoint")
    for key in (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
        "type_vocab_size",
    ):
        if not isinstance(config.get(key), int) or config[key] <= 0:
            raise ValueError(f"Invalid BERT config field: {key}")
    if (
        not isinstance(config.get("pad_token_id", 0), int)
        or not 0 <= config.get("pad_token_id", 0) < config["vocab_size"]
    ):
        raise ValueError("pad_token_id must be an index in the BERT vocabulary")
    std = config.get("initializer_range", 0.02)
    if not math.isfinite(std) or std <= 0:
        raise ValueError("BERT initializer_range must be finite and positive")
    return config


def hf_forward_settings(config: dict) -> dict:
    hidden = config.get("hidden_dropout_prob", 0.1)
    attention = config.get("attention_probs_dropout_prob", 0.1)
    eps = config.get("layer_norm_eps", 1e-12)
    if any(not 0 <= p < 1 for p in (hidden, attention)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid BERT dropout or layer_norm_eps")
    gelu = os.environ.get("BERT_GELU_APPROXIMATE", GELU_APPROXIMATION[config["hidden_act"]])
    if gelu not in {"none", "tanh"}:
        raise ValueError("BERT_GELU_APPROXIMATE must be 'none' or 'tanh'")
    return {"hidden_dropout": hidden, "attention_dropout": attention, "layer_norm_eps": eps, "gelu_approximate": gelu}


def validate_architecture(model_config, hf_config: dict) -> None:
    embeddings = model_config.bert.embeddings
    layers = model_config.bert.encoder.layer
    expected = {
        "hidden_size": embeddings.word_embeddings.embedding_dim,
        "num_hidden_layers": len(layers),
        "num_attention_heads": layers[0].attention.self_attention.num_attention_heads,
        "intermediate_size": layers[0].intermediate.dense.out_features,
    }
    for key, value in expected.items():
        if hf_config[key] != value:
            raise ValueError(f"BERT architecture mismatch: {key}={hf_config[key]} in HF, {value} in selected flavor")
