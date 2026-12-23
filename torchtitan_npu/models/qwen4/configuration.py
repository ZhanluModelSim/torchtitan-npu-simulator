# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from dataclasses import asdict, dataclass, field, fields


@dataclass(kw_only=True)
class Qwen4TextConfig:
    """The Qwen4 checkpoint fields consumed by the text trainer."""

    model_type: str = "qwen4_moe_text"
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    layer_types: list[str] | None = None
    full_attention_interval: int = 4
    max_position_embeddings: int = 1048576
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    pad_token_id: int | None = None
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    attention_dropout: float = 0.0
    hidden_act: str = "silu"
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    rope_parameters: dict = field(default_factory=dict)
    partial_rotary_factor: float = 1.0
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    output_gate_type: str | None = None
    hc_count: int = 4
    hc_lowrank: int = 320
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 256
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    intermediate_size: int = 0
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    norm_topk_prob: bool = True
    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001
    ple_layer_ids: list[int] = field(default_factory=list)
    ple_embed_dim: int | None = None
    ple_conv_kernel_size: int = 4
    split_ngram_parts: int = 512

    # N-gram hash geometry and vocabulary sizing use the HF checkpoint field names.
    ngram_size: int = 3
    heads_per_ngram: int = 8
    seed: int = 1234
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128

    def __post_init__(self):
        is_moe = self.model_type == "qwen4_moe_text"
        if self.layer_types is None:
            layer_types = ["linear_attention"] * self.num_hidden_layers
            if layer_types:
                interval = abs(self.full_attention_interval)
                first_attention_layer = interval - 1
                attention_type = "indexed_attention" if is_moe else "full_attention"
                attention_count = len(layer_types) // interval
                layer_types[first_attention_layer::interval] = [attention_type] * attention_count
            self.layer_types = layer_types
        elif is_moe:
            # The MoE checkpoint may label its indexed layers as full attention.
            aliases = {"full_attention": "indexed_attention"}
            self.layer_types = [aliases.get(layer, layer) for layer in self.layer_types]
        allowed = {"linear_attention", "full_attention", "indexed_attention"}
        if len(self.layer_types) != self.num_hidden_layers or set(self.layer_types) - allowed:
            raise ValueError("Qwen4 layer_types must describe every decoder layer")
        if (
            min(self.num_attention_heads, self.num_key_value_heads) <= 0
            or self.num_attention_heads % self.num_key_value_heads
        ):
            raise ValueError("Qwen4 query heads must be a positive multiple of KV heads")
        if (
            min(self.linear_num_value_heads, self.linear_num_key_heads) <= 0
            or self.linear_num_value_heads % self.linear_num_key_heads
        ):
            raise ValueError("Qwen4 value heads must be a positive multiple of GDN key heads")
        if self.hc_count < 2 or self.hc_lowrank < 1:
            raise ValueError("Qwen4 requires at least two residual streams and a positive mixer rank")
        if self.hidden_act not in {"silu", "swish"} or (self.output_gate_type or self.hidden_act) not in {
            "sigmoid",
            "silu",
            "swish",
        }:
            raise ValueError("Unsupported Qwen4 activation")
        if self.num_experts:
            if (
                not 0 < self.num_experts_per_tok <= self.num_experts
                or min(self.moe_intermediate_size, self.shared_expert_intermediate_size) <= 0
            ):
                raise ValueError("Invalid Qwen4 expert dimensions")
        elif self.intermediate_size <= 0:
            raise ValueError("Qwen4 without routed experts requires a positive intermediate_size")
        self.rope_parameters = {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": self.partial_rotary_factor,
            **self.rope_parameters,
        }
        rotary_dim = int(self.head_dim * self.rope_parameters["partial_rotary_factor"])
        if self.rope_parameters["rope_type"] != "default" or not 0 < rotary_dim <= self.head_dim or rotary_dim % 2:
            raise ValueError("Qwen4 text training requires default RoPE with an even rotary dimension")
        if "indexed_attention" in self.layer_types and (
            self.indexer_kv_heads != 1
            or self.indexer_n_heads <= 0
            or self.indexer_head_dim < rotary_dim
            or self.indexer_compress_ratio <= 0
            or self.indexer_budget <= 0
            or self.indexer_budget % self.indexer_compress_ratio
        ):
            raise ValueError("Invalid Qwen4 indexed-attention dimensions")
        self.ple_layer_ids = sorted(set(self.ple_layer_ids or ()))
        self.ple_embed_dim = self.hidden_size if self.ple_embed_dim is None else self.ple_embed_dim
        if self.ple_layer_ids:
            total_heads = (self.ngram_size - 1) * self.heads_per_ngram
            if (
                total_heads <= 0
                or self.ple_embed_dim <= 0
                or self.ple_embed_dim % total_heads
                or self.eos_token_id is None
                or self.eos_token_id == []
            ):
                raise ValueError("Invalid Qwen4 n-gram embedding dimensions")
            if any(
                not 1 <= i <= self.num_hidden_layers or self.layer_types[i - 1] != "linear_attention"
                for i in self.ple_layer_ids
            ):
                raise ValueError("Qwen4 PLE layer IDs must identify GDN decoder layers")

    def to_dict(self):
        return asdict(self)

    def to_json_string(self, *, use_diff=False):
        return json.dumps(self.to_dict())


def parse_text_config(data: dict) -> Qwen4TextConfig:
    # The same HF file describes inference features such as MTP and a cache.
    return Qwen4TextConfig(**{item.name: data[item.name] for item in fields(Qwen4TextConfig) if item.name in data})
