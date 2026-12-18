# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Standard BERT model configurations for pre-training and fine-tuning."""

from __future__ import annotations

__all__ = ["BertForPreTraining", "BertForSequenceClassification", "BertModel", "model_registry"]

from functools import partial

from torch import nn
from torchtitan.config.transform import ModelConfigConverter, validate_converter_compatibility
from torchtitan.models.common import Embedding, LayerNorm, Linear

from .model import (
    BertAttention,
    BertEmbeddings,
    BertEncoder,
    BertForPreTraining,
    BertForSequenceClassification,
    BertIntermediate,
    BertLayer,
    BertLMPredictionHead,
    BertModel,
    BertOutput,
    BertPooler,
    BertPredictionHeadTransform,
    BertPreTrainingHeads,
    BertSelfAttention,
    BertWordEmbedding,
    _init_word_embeddings,
)


def _model_config(
    *,
    hidden_size: int,
    num_hidden_layers: int,
    num_attention_heads: int,
    intermediate_size: int,
    vocab_size: int,
    num_labels: int,
    max_position_embeddings: int,
    type_vocab_size: int,
    pad_token_id: int,
    hidden_dropout_prob: float,
    attention_probs_dropout_prob: float,
    classifier_dropout: float | None,
    layer_norm_eps: float,
    initializer_range: float,
) -> BertForSequenceClassification.Config:
    if hidden_size % num_attention_heads != 0:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    if not 0 <= pad_token_id < vocab_size:
        raise ValueError("pad_token_id must be within the vocabulary")
    dropout_probs = (hidden_dropout_prob, attention_probs_dropout_prob, classifier_dropout)
    if any(p is not None and not 0 <= p < 1 for p in dropout_probs):
        raise ValueError("dropout probabilities must be in [0, 1)")
    if num_labels < 2:
        raise ValueError("BERT sequence classification requires num_labels >= 2")

    def linear(in_features: int, out_features: int) -> Linear.Config:
        return Linear.Config(
            in_features=in_features,
            out_features=out_features,
            bias=True,
            param_init={"weight": partial(nn.init.normal_, std=initializer_range), "bias": nn.init.zeros_},
        )

    def norm() -> LayerNorm.Config:
        return LayerNorm.Config(
            normalized_shape=hidden_size,
            eps=layer_norm_eps,
            param_init={"weight": nn.init.ones_, "bias": nn.init.zeros_},
        )

    def output(in_features: int) -> BertOutput.Config:
        return BertOutput.Config(
            dense=linear(in_features, hidden_size), layer_norm=norm(), dropout_prob=hidden_dropout_prob
        )

    layers = [
        BertLayer.Config(
            attention=BertAttention.Config(
                self_attention=BertSelfAttention.Config(
                    num_attention_heads=num_attention_heads,
                    query=linear(hidden_size, hidden_size),
                    key=linear(hidden_size, hidden_size),
                    value=linear(hidden_size, hidden_size),
                    dropout_prob=attention_probs_dropout_prob,
                ),
                output=output(hidden_size),
            ),
            intermediate=BertIntermediate.Config(dense=linear(hidden_size, intermediate_size)),
            output=output(intermediate_size),
        )
        for _ in range(num_hidden_layers)
    ]
    return BertForSequenceClassification.Config(
        bert=BertModel.Config(
            embeddings=BertEmbeddings.Config(
                word_embeddings=BertWordEmbedding.Config(
                    num_embeddings=vocab_size,
                    embedding_dim=hidden_size,
                    padding_idx=pad_token_id,
                    param_init={
                        "weight": partial(_init_word_embeddings, std=initializer_range, padding_idx=pad_token_id)
                    },
                ),
                position_embeddings=Embedding.Config(
                    num_embeddings=max_position_embeddings,
                    embedding_dim=hidden_size,
                    param_init={"weight": partial(nn.init.normal_, std=initializer_range)},
                ),
                token_type_embeddings=Embedding.Config(
                    num_embeddings=type_vocab_size,
                    embedding_dim=hidden_size,
                    param_init={"weight": partial(nn.init.normal_, std=initializer_range)},
                ),
                layer_norm=norm(),
                dropout_prob=hidden_dropout_prob,
            ),
            encoder=BertEncoder.Config(layer=layers),
            pooler=BertPooler.Config(dense=linear(hidden_size, hidden_size)),
        ),
        classifier=linear(hidden_size, num_labels),
        dropout_prob=hidden_dropout_prob if classifier_dropout is None else classifier_dropout,
    )


def model_registry(
    flavor: str,
    *,
    num_labels: int = 2,
    vocab_size: int = 30522,
    max_position_embeddings: int = 512,
    type_vocab_size: int = 2,
    pad_token_id: int = 0,
    hidden_dropout_prob: float = 0.1,
    attention_probs_dropout_prob: float = 0.1,
    classifier_dropout: float | None = None,
    layer_norm_eps: float = 1e-12,
    initializer_range: float = 0.02,
    converters: list[ModelConfigConverter.Config] | None = None,
    task: str = "classification",
) -> BertForPreTraining.Config | BertForSequenceClassification.Config:
    """Build the BERT model config for the requested task."""

    if task not in ("classification", "pretraining"):
        raise ValueError(f"Unknown BERT task {task!r}; expected 'classification' or 'pretraining'")
    dimensions = {"base": (768, 12, 12, 3072), "large": (1024, 24, 16, 4096), "debugmodel": (32, 2, 4, 64)}
    if flavor not in dimensions:
        raise ValueError(f"Unknown BERT flavor {flavor!r}; expected one of {tuple(dimensions)}")
    hidden_size, num_layers, num_heads, intermediate_size = dimensions[flavor]
    config = _model_config(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        num_labels=num_labels if task == "classification" else 2,
        max_position_embeddings=max_position_embeddings,
        type_vocab_size=type_vocab_size,
        pad_token_id=pad_token_id,
        hidden_dropout_prob=hidden_dropout_prob,
        attention_probs_dropout_prob=attention_probs_dropout_prob,
        classifier_dropout=classifier_dropout,
        layer_norm_eps=layer_norm_eps,
        initializer_range=initializer_range,
    )
    if task == "pretraining":
        hidden_size = config.bert.embeddings.word_embeddings.embedding_dim
        head_dense = Linear.Config(
            in_features=hidden_size,
            out_features=hidden_size,
            bias=True,
            param_init={"weight": partial(nn.init.normal_, std=initializer_range), "bias": nn.init.zeros_},
        )
        head_norm = LayerNorm.Config(
            normalized_shape=hidden_size,
            eps=layer_norm_eps,
            param_init={"weight": nn.init.ones_, "bias": nn.init.zeros_},
        )
        config = BertForPreTraining.Config(
            bert=config.bert,
            cls=BertPreTrainingHeads.Config(
                predictions=BertLMPredictionHead.Config(
                    transform=BertPredictionHeadTransform.Config(dense=head_dense, layer_norm=head_norm),
                    decoder=Linear.Config(
                        in_features=hidden_size,
                        out_features=vocab_size,
                        bias=True,
                        param_init={
                            "weight": partial(nn.init.normal_, std=initializer_range),
                            "bias": nn.init.zeros_,
                        },
                    ),
                ),
                seq_relationship=Linear.Config(
                    in_features=hidden_size,
                    out_features=2,
                    bias=True,
                    param_init={"weight": partial(nn.init.normal_, std=initializer_range), "bias": nn.init.zeros_},
                ),
            ),
        )
    if converters:
        validate_converter_compatibility(converters)
        for converter in converters:
            config = converter.build().convert(config)
    return config
