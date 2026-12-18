# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bidirectional, post-LayerNorm BERT with configurable linear projections."""

import math
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torchtitan.distributed.local_compile import local_compile
from torchtitan.models.base.model import BaseModel
from torchtitan.models.base.module import Module, ModuleList
from torchtitan.models.common import Embedding, LayerNorm, Linear
from torchtitan.models.common.param_init import skip_param_init

from .pretrained import read_bert_config, validate_architecture
from .state_dict_adapter import BertStateDictAdapter

# Google's modeling.py uses the tanh approximation in both the encoder and the MLM transform.
_BERT_GELU_APPROXIMATION = "tanh"


def _init_word_embeddings(weight: torch.Tensor, *, std: float, padding_idx: int) -> None:
    nn.init.normal_(weight, std=std)
    with torch.no_grad():
        if isinstance(weight, DTensor):
            # Selecting a global row can redistribute and mutate a copy of the shard.
            _, offsets = compute_local_shape_and_global_offset(weight.shape, weight.device_mesh, weight.placements)
            local_weight = weight.to_local()
            local_padding_idx = padding_idx - offsets[0]
            if 0 <= local_padding_idx < local_weight.shape[0]:
                local_weight[local_padding_idx].zero_()
        else:
            weight[padding_idx].zero_()


class BertWordEmbedding(Embedding):
    """TorchTitan embedding with BERT's frozen padding row."""

    @dataclass(kw_only=True, slots=True)
    class Config(Embedding.Config):
        padding_idx: int | None = 0

    def __init__(self, config: Config):
        super().__init__(config)
        self.padding_idx = config.padding_idx


class BertEmbeddings(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        word_embeddings: BertWordEmbedding.Config
        position_embeddings: Embedding.Config
        token_type_embeddings: Embedding.Config
        layer_norm: LayerNorm.Config
        dropout_prob: float = 0.1

    def __init__(self, config: Config):
        super().__init__()
        self.word_embeddings = config.word_embeddings.build()
        self.position_embeddings = config.position_embeddings.build()
        self.token_type_embeddings = config.token_type_embeddings.build()
        self.layer_norm = config.layer_norm.build()
        self.dropout_prob = config.dropout_prob

    def forward(
        self, input_ids: torch.Tensor, token_type_ids: torch.Tensor, position_ids: torch.Tensor
    ) -> torch.Tensor:
        x = self.word_embeddings(input_ids) + self.token_type_embeddings(token_type_ids)
        x = x + self.position_embeddings(position_ids)
        return F.dropout(self.layer_norm(x), p=self.dropout_prob, training=self.training)


class BertSelfAttention(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_attention_heads: int
        query: Linear.Config
        key: Linear.Config
        value: Linear.Config
        dropout_prob: float = 0.1

    def __init__(self, config: Config):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = config.query.out_features // config.num_attention_heads
        self.query = config.query.build()
        self.key = config.key.build()
        self.value = config.value.build()
        self.dropout_prob = config.dropout_prob

    def forward(self, hidden_states: torch.Tensor, attention_bias: torch.Tensor) -> torch.Tensor:
        query = self.query(hidden_states)
        key = self.key(hidden_states)
        value = self.value(hidden_states)
        return self._attend(query, key, value, attention_bias)

    @staticmethod
    def prepare_attention_bias(attention_bias: torch.Tensor, seq_len: int) -> torch.Tensor:
        return attention_bias

    def _attend(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_bias: torch.Tensor
    ) -> torch.Tensor:
        batch, seq_len, hidden_size = query.shape
        head_shape = (batch, seq_len, self.num_attention_heads, self.head_dim)
        query = query.view(head_shape).transpose(1, 2)
        key = key.view(head_shape).transpose(1, 2)
        value = value.view(head_shape).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        probabilities = F.softmax((scores + attention_bias).float(), dim=-1)
        probabilities = F.dropout(probabilities, p=self.dropout_prob, training=self.training)
        context = torch.matmul(probabilities.to(value.dtype), value)
        return context.transpose(1, 2).contiguous().view(batch, seq_len, hidden_size)


class BertOutput(Module):
    """Projection, dropout, residual addition and post-LayerNorm."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dense: Linear.Config
        layer_norm: LayerNorm.Config
        dropout_prob: float = 0.1

    def __init__(self, config: Config):
        super().__init__()
        self.dense = config.dense.build()
        self.layer_norm = config.layer_norm.build()
        self.dropout_prob = config.dropout_prob

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        x = F.dropout(self.dense(hidden_states), p=self.dropout_prob, training=self.training)
        return self.layer_norm(x + residual)


class BertAttention(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        self_attention: BertSelfAttention.Config
        output: BertOutput.Config

    def __init__(self, config: Config):
        super().__init__()
        self.self_attention = config.self_attention.build()
        self.output = config.output.build()

    def forward(self, hidden_states: torch.Tensor, attention_bias: torch.Tensor) -> torch.Tensor:
        return self.output(self.self_attention(hidden_states, attention_bias), hidden_states)


class BertIntermediate(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dense: Linear.Config
        gelu_approximate: str = _BERT_GELU_APPROXIMATION

    def __init__(self, config: Config):
        super().__init__()
        self.dense = config.dense.build()
        self.gelu_approximate = config.gelu_approximate

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.dense(hidden_states), approximate=self.gelu_approximate)


class BertLayer(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        attention: BertAttention.Config
        intermediate: BertIntermediate.Config
        output: BertOutput.Config

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.intermediate = config.intermediate.build()
        self.output = config.output.build()

    @local_compile("bert_encoder_layer", batch_invariant=False)
    def forward(self, hidden_states: torch.Tensor, attention_bias: torch.Tensor) -> torch.Tensor:
        x = self.attention(hidden_states, attention_bias)
        return self.output(self.intermediate(x), x)


class BertEncoder(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layer: list[BertLayer.Config]

    def __init__(self, config: Config):
        super().__init__()
        self.layer = ModuleList(layer.build() for layer in config.layer)
        preparers = {layer.attention.self_attention.prepare_attention_bias for layer in self.layer}
        # Mixed attention backends receive the original bias and prepare it locally.
        self._prepare_attention_bias = (
            preparers.pop() if len(preparers) == 1 else BertSelfAttention.prepare_attention_bias
        )

    def forward(self, hidden_states: torch.Tensor, attention_bias: torch.Tensor) -> torch.Tensor:
        attention_bias = self._prepare_attention_bias(attention_bias, hidden_states.size(1))
        for layer in self.layer:
            hidden_states = layer(hidden_states, attention_bias)
        return hidden_states


class BertPooler(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dense: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.dense = config.dense.build()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.dense(hidden_states[:, 0]))


class BertPredictionHeadTransform(Module):
    """The transform used by BERT's masked-token prediction head."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dense: Linear.Config
        layer_norm: LayerNorm.Config

    def __init__(self, config: Config):
        super().__init__()
        self.dense = config.dense.build()
        self.layer_norm = config.layer_norm.build()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(F.gelu(self.dense(hidden_states), approximate=_BERT_GELU_APPROXIMATION))


class BertLMPredictionHead(Module):
    """Project encoder states to vocabulary logits for MLM."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        transform: BertPredictionHeadTransform.Config
        decoder: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.transform = config.transform.build()
        self.decoder = config.decoder.build()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.transform(hidden_states))


class BertPreTrainingHeads(Module):
    """MLM and NSP heads used by the original BERT pre-training objective."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        predictions: BertLMPredictionHead.Config
        seq_relationship: Linear.Config

    def __init__(self, config: Config):
        super().__init__()
        self.predictions = config.predictions.build()
        self.seq_relationship = config.seq_relationship.build()

    def forward(self, sequence_output: torch.Tensor, pooled_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.predictions(sequence_output), self.seq_relationship(pooled_output)


def _configure_bert_from_hf(model_config, config, *, pretraining: bool = False) -> dict:
    """Apply the shared HF architecture and initialization settings."""
    hf_config = read_bert_config(config.hf_assets_path)
    validate_architecture(model_config, hf_config)
    checkpoint = config.checkpointer
    if checkpoint and checkpoint.initial_load_in_hf and checkpoint.initial_load_path:
        weight_config = read_bert_config(checkpoint.initial_load_path)
        for key in ("vocab_size", "max_position_embeddings", "type_vocab_size", "pad_token_id"):
            if hf_config.get(key, 0) != weight_config.get(key, 0):
                raise ValueError(f"HF tokenizer assets and pretrained weights disagree on {key}")
        validate_architecture(model_config, weight_config)
        hf_config = weight_config

    embeddings = model_config.bert.embeddings
    embeddings.word_embeddings.num_embeddings = hf_config["vocab_size"]
    embeddings.word_embeddings.padding_idx = hf_config.get("pad_token_id", 0)
    embeddings.position_embeddings.num_embeddings = hf_config["max_position_embeddings"]
    embeddings.token_type_embeddings.num_embeddings = hf_config["type_vocab_size"]
    hidden_dropout = hf_config.get("hidden_dropout_prob", 0.1)
    attention_dropout = hf_config.get("attention_probs_dropout_prob", 0.1)
    classifier_dropout = hf_config.get("classifier_dropout")
    std = hf_config.get("initializer_range", 0.02)
    eps = hf_config.get("layer_norm_eps", 1e-12)
    if (
        any(not 0 <= p < 1 for p in (hidden_dropout, attention_dropout))
        or (classifier_dropout is not None and not 0 <= classifier_dropout < 1)
        or std <= 0
        or eps <= 0
    ):
        raise ValueError("Invalid BERT dropout, initializer_range or layer_norm_eps")
    embeddings.dropout_prob = hidden_dropout
    for _, node, _, _ in model_config.traverse(LayerNorm.Config):
        node.eps = eps
    weight_init = partial(nn.init.normal_, std=std)
    if pretraining:
        weight_init = partial(nn.init.trunc_normal_, std=std, a=-2 * std, b=2 * std)
        embeddings.word_embeddings.padding_idx = None
    for cls in (Linear.Config, Embedding.Config):
        for _, node, _, _ in model_config.traverse(cls):
            node.param_init = {"weight": weight_init}
            if isinstance(node, Linear.Config) and node.bias:
                node.param_init["bias"] = nn.init.zeros_  # pyrefly: ignore [bad-typed-dict-key]
    if not pretraining:
        embeddings.word_embeddings.param_init = {
            "weight": partial(_init_word_embeddings, std=std, padding_idx=embeddings.word_embeddings.padding_idx)
        }
    for layer in model_config.bert.encoder.layer:
        layer.attention.self_attention.dropout_prob = attention_dropout
        layer.attention.output.dropout_prob = layer.output.dropout_prob = hidden_dropout
    return hf_config


def _validate_bert_training_config(model_config, config) -> None:
    if not config.dataloader.drop_last:
        raise ValueError("BERT training requires drop_last=True so every rank has labeled examples")
    max_positions = model_config.bert.embeddings.position_embeddings.num_embeddings
    length = config.training.max_context_length
    if not 3 <= length <= max_positions:
        raise ValueError(f"BERT sequence length must be between 3 and {max_positions}")
    parallelism = config.parallelism
    if any(
        getattr(parallelism, name) != 1
        for name in (
            "tensor_parallel_degree",
            "pipeline_parallel_degree",
            "context_parallel_degree",
            "expert_parallel_degree",
        )
    ):
        raise ValueError("BERT does not yet support TP, PP, CP or EP")


class BertModel(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        embeddings: BertEmbeddings.Config
        encoder: BertEncoder.Config
        pooler: BertPooler.Config

    def __init__(self, config: Config):
        super().__init__()
        self.embeddings = config.embeddings.build()
        self.encoder = config.encoder.build()
        self.pooler = config.pooler.build()
        self.max_position_embeddings = config.embeddings.position_embeddings.num_embeddings

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if input_ids.ndim != 2 or not 0 < input_ids.shape[1] <= self.max_position_embeddings:
            raise ValueError("input_ids must have shape [batch, sequence] within max_position_embeddings")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        elif attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have shape [batch, sequence] (1=visible, 0=padding)")
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        elif token_type_ids.shape != input_ids.shape:
            raise ValueError("token_type_ids must have the same shape as input_ids")
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        elif position_ids.shape not in ((1, input_ids.shape[1]), input_ids.shape):
            raise ValueError("position_ids must have shape [1, sequence] or [batch, sequence]")

        hidden_states = self.embeddings(input_ids, token_type_ids, position_ids)
        attention_bias = (1.0 - attention_mask[:, None, None, :].to(hidden_states.dtype)) * torch.finfo(
            hidden_states.dtype
        ).min
        hidden_states = self.encoder(hidden_states, attention_bias)
        return hidden_states, self.pooler(hidden_states)


class _BertTaskModel(BaseModel):
    def _apply_fsdp(self, *, parallelism_context, training, parallelism):
        from .parallelize import apply_bert_fsdp

        axes = ["dp_replicate", "dp_shard"] if parallelism_context.dp_replicate_enabled else "dp_shard"
        apply_bert_fsdp(self, parallelism_context.get_mesh(axes), training, parallelism)

    def preprocess_inputs(self, input_dict, **kwargs):
        return (
            input_dict["input"],
            input_dict["labels"],
            {
                "attention_mask": input_dict["attention_mask"],
                "token_type_ids": input_dict["token_type_ids"],
            },
            {},
        )


class BertForSequenceClassification(_BertTaskModel):
    state_dict_adapter_cls = BertStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        bert: BertModel.Config
        classifier: Linear.Config
        dropout_prob: float = 0.1
        truncate_classifier_init: bool = False

        def update_from_config(self, *, config, **kwargs) -> None:
            hf_config = _configure_bert_from_hf(self, config)
            embeddings = self.bert.embeddings
            classifier_dropout = hf_config.get("classifier_dropout")
            self.dropout_prob = embeddings.dropout_prob if classifier_dropout is None else classifier_dropout
            if self.truncate_classifier_init:
                # pyrefly: ignore [unsupported-operation]
                self.classifier.param_init["weight"] = partial(
                    nn.init.trunc_normal_,
                    std=0.02,
                    a=-0.04,
                    b=0.04,
                )
            self.classifier.out_features = config.dataloader.num_labels
            if self.classifier.out_features < 2:
                raise ValueError("BERT classification requires at least two labels")
            has_sentence_pair = config.dataloader.text_pair_key is not None
            validator = config.validator
            if validator is not None:
                validation_data = validator.dataloader
                validation_data.label_source_path = config.dataloader.dataset_path
                if validation_data.num_labels != self.classifier.out_features:
                    raise ValueError("Training and validation num_labels must match")
                has_sentence_pair = has_sentence_pair or validation_data.text_pair_key is not None
            if embeddings.token_type_embeddings.num_embeddings < 2 and has_sentence_pair:
                raise ValueError("BERT sentence pairs require type_vocab_size >= 2")
            _validate_bert_training_config(self, config)

        def get_nparams_and_flops(self, model: Module, seq_len: int) -> tuple[int, int]:
            # Training FLOPs/token: forward GEMMs * 3, including dense bidirectional QK/PV.
            if seq_len <= 0:
                raise ValueError("seq_len must be positive")
            nparams = sum(param.numel() for param in model.parameters())
            dim = self.bert.embeddings.word_embeddings.embedding_dim
            ffn_dim = self.bert.encoder.layer[0].intermediate.dense.out_features
            num_layers = len(self.bert.encoder.layer)
            per_token = num_layers * (24 * dim * dim + 12 * dim * ffn_dim + 12 * seq_len * dim)
            per_token += 6 * (dim * dim + dim * self.classifier.out_features) // seq_len
            return nparams, per_token

    def __init__(self, config: Config):
        super().__init__()
        self.bert = config.bert.build()
        self.classifier = config.classifier.build()
        self.dropout_prob = config.dropout_prob

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, pooled = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
        )
        return self.classifier(F.dropout(pooled, p=self.dropout_prob, training=self.training))


class BertForPreTraining(_BertTaskModel):
    """BERT encoder with the original masked-LM and NSP objectives."""

    state_dict_adapter_cls = BertStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        bert: BertModel.Config
        cls: BertPreTrainingHeads.Config
        mlm_projection_slots: int = 0

        def update_from_config(self, *, config, **kwargs) -> None:
            hf_config = _configure_bert_from_hf(self, config, pretraining=True)
            self.mlm_projection_slots = getattr(config.dataloader, "mlm_projection_slots", 0)
            self.cls.predictions.decoder.out_features = hf_config["vocab_size"]
            # The shared table is initialized by the embedding module.
            decoder_param_init = self.cls.predictions.decoder.param_init
            decoder_param_init["weight"] = skip_param_init  # pyrefly: ignore [unsupported-operation]
            self.cls.seq_relationship.out_features = 2
            if config.dataloader.text_pair_key is None:
                raise ValueError("BERT pre-training requires text pairs for the NSP objective")
            if config.dataloader.mlm_probability <= 0 or config.dataloader.mlm_probability > 1:
                raise ValueError("BERT mlm_probability must be in (0, 1]")
            if config.dataloader.mask_replace_probability < 0 or config.dataloader.random_replace_probability < 0:
                raise ValueError("BERT masking replacement probabilities must be non-negative")
            if config.dataloader.mask_replace_probability + config.dataloader.random_replace_probability > 1:
                raise ValueError("BERT masking replacement probabilities must sum to at most one")
            if self.bert.embeddings.token_type_embeddings.num_embeddings < 2:
                raise ValueError("BERT pre-training requires type_vocab_size >= 2 for NSP")
            _validate_bert_training_config(self, config)

        def get_nparams_and_flops(self, model: Module, seq_len: int) -> tuple[int, int]:
            if seq_len <= 0:
                raise ValueError("seq_len must be positive")
            nparams = sum(param.numel() for param in model.parameters())
            dim = self.bert.embeddings.word_embeddings.embedding_dim
            ffn_dim = self.bert.encoder.layer[0].intermediate.dense.out_features
            num_layers = len(self.bert.encoder.layer)
            vocab_size = self.cls.predictions.decoder.out_features
            per_token = num_layers * (24 * dim * dim + 12 * dim * ffn_dim + 12 * seq_len * dim)
            projected = self.mlm_projection_slots or seq_len
            per_token += 6 * (dim * dim + dim * vocab_size) * projected // seq_len
            per_token += 6 * (dim * dim + 2 * dim) // seq_len  # Pooler and NSP run once per sequence.
            return nparams, per_token

    def __init__(self, config: Config):
        super().__init__()
        self.bert = config.bert.build()
        self.cls = config.cls.build()
        # Google BERT uses the input embedding table as the MLM decoder
        # matrix.  Assigning the existing Parameter preserves one optimizer
        # update and keeps the two model paths tied during training.
        self.cls.predictions.decoder.weight = self.bert.embeddings.word_embeddings.weight

    def init_states(self, *, buffer_device: torch.device | None = None) -> None:  # pyrefly: ignore [bad-override]
        # Materializing a meta model can replace the two parameter references separately.
        self.cls.predictions.decoder.weight = self.bert.embeddings.word_embeddings.weight
        super().init_states(buffer_device=buffer_device)  # pyrefly: ignore [bad-argument-type]

    def preprocess_inputs(self, input_dict, **kwargs):
        tokens, labels, forward_args, extras = super().preprocess_inputs(input_dict, **kwargs)
        if "masked_lm_positions" in input_dict:
            forward_args["masked_lm_positions"] = input_dict["masked_lm_positions"]
        return tokens, labels, forward_args, extras

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        masked_lm_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sequence_output, pooled_output = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
        )
        if masked_lm_positions is not None:
            indices = masked_lm_positions.unsqueeze(-1).expand(-1, -1, sequence_output.size(-1))
            sequence_output = sequence_output.gather(1, indices)
        return self.cls(sequence_output, pooled_output)
