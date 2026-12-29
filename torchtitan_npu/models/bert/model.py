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

from .hf_config import hf_forward_settings, read_bert_config, validate_architecture
from .state_dict_adapter import BertStateDictAdapter

# Google's original implementation uses the tanh approximation. HF BERT configs
# can request the exact PyTorch GELU instead.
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


def _configure_bert_from_hf(model_config, config) -> dict:
    """Apply the shared HF architecture and initialization settings."""
    hf_config = read_bert_config(config.hf_assets_path)
    validate_architecture(model_config, hf_config)
    embeddings = model_config.bert.embeddings
    embeddings.word_embeddings.num_embeddings = hf_config["vocab_size"]
    embeddings.word_embeddings.padding_idx = hf_config.get("pad_token_id", 0)
    embeddings.position_embeddings.num_embeddings = hf_config["max_position_embeddings"]
    embeddings.token_type_embeddings.num_embeddings = hf_config["type_vocab_size"]
    forward = hf_forward_settings(hf_config)
    std = model_config.initializer_range = hf_config.get("initializer_range", 0.02)
    embeddings.dropout_prob = forward["hidden_dropout"]
    for _, node, _, _ in model_config.traverse(LayerNorm.Config):
        node.eps = forward["layer_norm_eps"]
    weight_init = partial(nn.init.normal_, std=std)
    for cls in (Linear.Config, Embedding.Config):
        for _, node, _, _ in model_config.traverse(cls):
            node.param_init = {"weight": weight_init}
            if isinstance(node, Linear.Config) and node.bias:
                node.param_init["bias"] = nn.init.zeros_  # pyrefly: ignore [bad-typed-dict-key]
    embeddings.word_embeddings.param_init = {
        "weight": partial(_init_word_embeddings, std=std, padding_idx=embeddings.word_embeddings.padding_idx)
    }
    for layer in model_config.bert.encoder.layer:
        layer.intermediate.gelu_approximate = forward["gelu_approximate"]
        layer.attention.self_attention.dropout_prob = forward["attention_dropout"]
        layer.attention.output.dropout_prob = layer.output.dropout_prob = forward["hidden_dropout"]
    return hf_config


def _validate_bert_training_config(model_config, config) -> None:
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
        return_pooled_output: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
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
        return hidden_states, self.pooler(hidden_states) if return_pooled_output else None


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


class BertForQuestionAnswering(_BertTaskModel):
    """BERT extractive question-answering head used by SQuAD."""

    state_dict_adapter_cls = BertStateDictAdapter

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        bert: BertModel.Config
        qa_outputs: Linear.Config
        initializer_range: float = 0.02
        # Hugging Face's BertForQuestionAnswering applies no extra dropout
        # between the encoder and the start/end projection.
        dropout_prob: float = 0.0

        def update_from_config(self, *, config, **kwargs) -> None:
            _configure_bert_from_hf(self, config)
            self.dropout_prob = 0.0
            self.qa_outputs.out_features = 2
            _validate_bert_training_config(self, config)

        def get_nparams_and_flops(self, model: Module, seq_len: int) -> tuple[int, int]:
            if seq_len <= 0:
                raise ValueError("seq_len must be positive")
            nparams = sum(param.numel() for param in model.parameters())
            dim = self.bert.embeddings.word_embeddings.embedding_dim
            ffn_dim = self.bert.encoder.layer[0].intermediate.dense.out_features
            num_layers = len(self.bert.encoder.layer)
            per_token = num_layers * (24 * dim * dim + 12 * dim * ffn_dim + 12 * seq_len * dim)
            per_token += 6 * dim * self.qa_outputs.out_features
            return nparams, per_token

    def __init__(self, config: Config):
        super().__init__()
        self.bert = config.bert.build()
        self.qa_outputs = config.qa_outputs.build()
        self.dropout_prob = config.dropout_prob

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sequence_output, _ = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            return_pooled_output=False,
        )
        logits = self.qa_outputs(F.dropout(sequence_output, p=self.dropout_prob, training=self.training))
        # FSDP registers a pre-backward hook on model outputs.  Returning a
        # narrow view of the final projection can make that hook disappear
        # when a later in-place operation touches the view, so materialize the
        # two loss inputs as independent tensors.
        return logits[..., 0].clone(), logits[..., 1].clone()
