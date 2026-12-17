# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen4 text training in TorchTitan."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from torch.nn import functional as F
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.protocols.model import BaseModel

from .attention import Qwen4Attention, attention_spans
from .configuration import Qwen4TextConfig, parse_text_config
from .context_parallel import exchange_sequence_heads, head_to_sequence_shard, shard_local_heads
from .experts import Qwen4Experts, Qwen4MLP, Qwen4RoutedMLP
from .layers import Qwen4GatedNorm, Qwen4GatedResidual, Qwen4PLE, Qwen4RMSNorm, Qwen4RotaryEmbedding
from .sequence import SequenceMetadata, gather_sequence

if TYPE_CHECKING:
    from torchtitan.components.loss import CrossEntropyLoss


def _fla_ops():
    from . import fla_ops

    return fla_ops


class Qwen4TrainingDeltaNet(nn.Module):
    """Use the checkpoint layout with the official FLA convolution and GDN."""

    def __init__(self, config):
        super().__init__()
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        channels = 2 * self.key_dim + self.value_dim
        width = config.hidden_size
        self.activation = config.hidden_act
        self.in_proj_qkv = nn.Linear(width, channels, bias=False)
        self.in_proj_z = nn.Linear(width, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(width, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(width, self.num_v_heads, bias=False)
        self.out_proj = nn.Linear(self.value_dim, width, bias=False)
        self.conv1d = nn.Conv1d(channels, channels, config.linear_conv_kernel_dim, groups=channels, bias=False)
        # Preserve the HF and DCP parameter name.
        self.register_parameter("A_log", nn.Parameter(torch.empty(self.num_v_heads)))
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.norm = Qwen4GatedNorm(self.head_v_dim, config.rms_norm_eps, config.output_gate_type or self.activation)

    def forward(self, hidden_states, *, sequence):
        batch, local_length, _ = hidden_states.shape
        projection_sizes = (self.key_dim, self.key_dim, self.value_dim)
        mixed = self.in_proj_qkv(hidden_states)
        decay, beta = self.in_proj_a(hidden_states), self.in_proj_b(hidden_states)
        weight, a_log, dt_bias = self.conv1d.weight, self.get_parameter("A_log"), self.dt_bias
        mesh = sequence.mesh
        if mesh is not None:
            # Exchange token shards for full sequences with disjoint groups of GDN heads.
            q, k, v, decay, beta = exchange_sequence_heads((*mixed.split(projection_sizes, -1), decay, beta), mesh, 2)
            mixed = torch.cat((q, k, v), dim=-1)
            weight = torch.cat([shard_local_heads(tensor, mesh) for tensor in weight.split(projection_sizes, 0)])
            a_log = shard_local_heads(a_log, mesh)
            dt_bias = shard_local_heads(dt_bias, mesh)
            projection_sizes = (q.size(-1), k.size(-1), v.size(-1))

        length = mixed.size(1)
        fla = _fla_ops()
        conv_input = mixed.flatten(0, 1).unsqueeze(0) if sequence.cu_seqlens is not None else mixed
        mixed = fla.convolution(conv_input, weight, sequence.cu_seqlens, sequence.cu_seqlens_cpu).reshape_as(mixed)
        q, k, v = mixed.split(projection_sizes, dim=-1)
        q = q.reshape(batch, length, -1, self.head_k_dim)
        k = k.reshape_as(q)
        v = v.reshape(batch, length, -1, self.head_v_dim)
        decay = -a_log.float().exp() * F.softplus(decay.float() + dt_bias)
        output = fla.gated_delta(q, k, v, decay, beta.sigmoid(), sequence.cu_seqlens, sequence.cu_seqlens_cpu)
        if mesh is not None:
            output = head_to_sequence_shard(output, mesh, 2)
        gate = self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim)
        output = self.norm(output.reshape_as(gate), gate)
        return self.out_proj(output.reshape(batch, local_length, self.value_dim))


class DecoderLayers(nn.ModuleList):
    """Provide the named layer iterator used by TorchTitan's decoder FSDP policy."""

    def items(self):
        return self.named_children()


def debug_config():
    return Qwen4TextConfig(
        vocab_size=2048,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        hc_count=2,
        hc_lowrank=8,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=48,
        shared_expert_intermediate_size=32,
        ple_layer_ids=[],
        layer_types=["linear_attention", "indexed_attention"],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=2,
        max_position_embeddings=4096,
        pad_token_id=None,
        bos_token_id=2002,
        eos_token_id=2003,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [3, 3, 2],
        },
    )


def read_text_config(path):
    data = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    composite_types = {"qwen4": "qwen4_text", "qwen4_moe": "qwen4_moe_text"}
    expected_type = composite_types.get(data.get("model_type"))
    composite = expected_type is not None
    text = data.get("text_config") if composite else data
    text_types = (expected_type,) if expected_type is not None else tuple(composite_types.values())
    if not isinstance(text, dict) or text.get("model_type") not in text_types:
        raise ValueError(f"Expected a text checkpoint or text_config with model_type in {text_types}")
    if data.get("quantization_config") or text.get("quantization_config"):
        raise ValueError("Qwen4 training requires unquantized HF weights")
    return parse_text_config(text), composite


def packed_ple(ple, hidden, tokens, sequence, start):
    batch, length, channels = hidden.shape
    segments, gaps = sequence.document_window(start, length)
    if segments is None:
        return ple(hidden, tokens)
    # Keep a single table lookup per layer on every rank, regardless of the
    # number of local documents. EOS gaps reset the n-gram hash; masking the
    # gap before the dilated convolution reproduces independent zero padding.
    gap = max(ple.ple_embedding.context_len, ple.short_conv_state_len)
    padded_length = length + gap * gaps
    indices = torch.arange(length, device=tokens.device) + gap * (segments - segments[:, :1])
    channel_indices = indices.unsqueeze(-1).expand(-1, -1, channels)
    padded_hidden = hidden.new_zeros((batch, padded_length, channels)).scatter(1, channel_indices, hidden)
    padded_tokens = tokens.new_full((batch, padded_length), ple.ple_embedding.eos_token_id).scatter(1, indices, tokens)
    valid = torch.zeros_like(padded_tokens, dtype=torch.bool).scatter_(1, indices, True)
    return ple(padded_hidden, padded_tokens, conv_mask=valid).gather(1, channel_indices)


def context_parallel_ple(ple, hidden, tokens, sequence):
    # PLE needs the n-gram history for the input to its dilated convolution.
    # Exchange only that left halo and keep the PLE table's lookup sharding.
    history = ple.ple_embedding.context_len + ple.short_conv_state_len
    if history == 0:
        return ple(hidden, tokens)
    length = sequence.local_length
    tail = min(history, length)
    end = sequence.mesh.get_local_rank() * tail
    start = max(0, end - history)
    hidden_halo = gather_sequence(hidden[:, -tail:], sequence.mesh)[:, start:end]
    token_halo = gather_sequence(tokens[:, -tail:], sequence.mesh)[:, start:end]
    # Retain the empty gather slice on rank zero for the backward collective.
    hidden = torch.cat((hidden_halo, hidden), dim=1)
    tokens = torch.cat((token_halo, tokens), dim=1)
    window_start = sequence.start - (end - start)
    return packed_ple(ple, hidden, tokens, sequence, window_start)[:, -length:]


class TrainingLayer(nn.Module):
    """Apply the published hyper-connection equations at TorchTitan document boundaries."""

    def __init__(self, cfg, layer_idx, fused_experts):
        super().__init__()
        self.layer_type = cfg.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4TrainingDeltaNet(cfg)
        else:
            self.self_attn = Qwen4Attention(cfg, indexed=self.layer_type == "indexed_attention")
        self.mlp = (
            Qwen4RoutedMLP(cfg, fused_experts) if cfg.num_experts else Qwen4MLP(cfg.hidden_size, cfg.intermediate_size)
        )
        self.ple: Qwen4PLE | None = None
        if layer_idx + 1 in cfg.ple_layer_ids:
            self.ple = Qwen4PLE(cfg, cfg.ple_layer_ids.index(layer_idx + 1))
        self.attn_hyper_connection = Qwen4GatedResidual(cfg)
        self.mlp_hyper_connection = Qwen4GatedResidual(cfg)

    def forward(self, hidden, *, rotary, tokens, sequence, spans, needs_index):
        if self.ple is not None:
            if sequence.mesh is None:
                hidden = hidden + packed_ple(self.ple, hidden, tokens, sequence, start=0)
            else:
                hidden = hidden + context_parallel_ple(self.ple, hidden, tokens, sequence)
        x, residual, injection = self.attn_hyper_connection(hidden)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, sequence=sequence)
        else:
            x = self.self_attn(x, rotary, sequence, spans, needs_index)
        hidden = residual + (x.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)
        x, residual, injection = self.mlp_hyper_connection(hidden)
        return residual + (self.mlp(x).unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)


class TextBackbone(nn.Module):
    def __init__(self, config, fused_experts):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = DecoderLayers(TrainingLayer(config, i, fused_experts) for i in range(config.num_hidden_layers))
        self.rotary_emb = Qwen4RotaryEmbedding(config)
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)


class Qwen4Model(BaseModel):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        from_checkpoint: bool = True
        text_config_json: str = ""
        composite_checkpoint: bool = False
        weight_path: str = ""
        fused_experts: bool = False
        train_ple_table: bool = True

        def text_config(self):
            if self.text_config_json:
                return parse_text_config(json.loads(self.text_config_json))
            if self.from_checkpoint:
                raise ValueError("Qwen4 requires a local --hf-assets-path with config.json")
            return debug_config()

        def update_from_config(self, *, config, **kwargs):
            _fla_ops()
            if self.from_checkpoint:
                text, self.composite_checkpoint = read_text_config(config.hf_assets_path)
                self.text_config_json = text.to_json_string(use_diff=False)
                checkpoint = config.checkpoint
                if getattr(checkpoint, "initial_load_in_hf_quantized", False):
                    raise ValueError("Qwen4 training requires unquantized HF weights")
                if checkpoint.initial_load_in_hf and checkpoint.initial_load_path:
                    self.weight_path = checkpoint.initial_load_path
                if self.composite_checkpoint and checkpoint.last_save_in_hf:
                    raise ValueError(
                        "Export composite checkpoint training results as DCP to preserve the text-only scope"
                    )
            text = self.text_config()
            if text.output_router_logits and text.router_aux_loss_coef:
                raise ValueError("Qwen4 training currently supports token cross entropy without router auxiliary loss")
            if config.training.seq_len > text.max_position_embeddings:
                raise ValueError("training.seq_len exceeds max_position_embeddings")
            loss = config.loss.loss_fn if isinstance(config.loss, ChunkedLossWrapper.Config) else config.loss
            cast("CrossEntropyLoss.Config", loss).global_vocab_size = text.vocab_size

        def get_nparams_and_flops(self, model, seq_len):
            cfg = self.text_config()
            layer_types = cfg.layer_types
            assert layer_types is not None
            nparams = sum(p.numel() for p in model.parameters())
            # Exclude lookup-only tables and deactivated experts from the dense matmul estimate.
            active = nparams
            for module in model.modules():
                if isinstance(module, nn.Embedding) and module.weight is not model.lm_head.weight:
                    active -= module.weight.numel()
            if cfg.num_experts:
                expert_size = sum(
                    layer.mlp.experts.gate_up_proj.numel() + layer.mlp.experts.down_proj.numel()
                    for layer in model.layers
                )
                active -= expert_size * (cfg.num_experts - cfg.num_experts_per_tok) // cfg.num_experts
            attention = (
                12
                * (cfg.num_hidden_layers - layer_types.count("linear_attention"))
                * cfg.num_attention_heads
                * cfg.head_dim
                * seq_len
            )
            return nparams, 6 * active + attention

    def __init__(self, config: Config):
        super().__init__()
        cfg = config.text_config()
        layer_types = cfg.layer_types
        assert layer_types is not None
        self.model = TextBackbone(cfg, config.fused_experts)
        if not config.train_ple_table:
            for module in self.layers:
                ple = cast("TrainingLayer", module).ple
                if ple is not None:
                    ple.ple_embedding.ngram_embedding.requires_grad_(False)
        self.context_parallel_mesh = None
        self.needs_document_starts = bool(cfg.ple_layer_ids) or any(
            layer_type != "linear_attention" for layer_type in layer_types
        )
        self.needs_packed_offsets = "linear_attention" in layer_types
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.enable_weight_tying = cfg.tie_word_embeddings
        if self.enable_weight_tying:
            self.lm_head.weight = self.tok_embeddings.weight

    @property
    def layers(self):
        return self.model.layers

    @property
    def tok_embeddings(self):
        return self.model.embed_tokens

    @property
    def norm(self):
        return self.model.hyper_connection_mixer

    def verify_module_protocol(self):
        if len(self.layers) != self.model.config.num_hidden_layers:
            raise RuntimeError("Qwen4 decoder layer count differs from the configuration")

    @torch.no_grad()
    def init_states(self, *, buffer_device=None):
        initializer_range = self.model.config.initializer_range
        device = buffer_device or self.tok_embeddings.weight.device
        self.model.rotary_emb.reset_buffer(device)
        for module in reversed(list(self.modules())):
            if isinstance(module, Qwen4TrainingDeltaNet):
                nn.init.ones_(module.dt_bias)
                a_log = module.get_parameter("A_log")
                a_log.copy_(torch.empty_like(a_log).uniform_(0.01, 16).log_())
            elif isinstance(module, Qwen4PLE):
                nn.init.zeros_(module.conv1d.weight)
                module.ple_embedding.reset_buffers(device)
            elif isinstance(module, Qwen4Experts):
                nn.init.normal_(module.gate_up_proj, std=initializer_range)
                nn.init.normal_(module.down_proj, std=initializer_range)
            elif isinstance(module, Qwen4GatedNorm):
                nn.init.ones_(module.weight)
            elif isinstance(module, Qwen4RMSNorm):
                nn.init.zeros_(module.weight)
            elif isinstance(module, (nn.Linear, nn.Conv1d, nn.Embedding)):
                nn.init.normal_(module.weight, std=initializer_range)
                bias = getattr(module, "bias", None)
                if isinstance(bias, torch.Tensor):
                    nn.init.zeros_(bias)
                if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                    module.weight[module.padding_idx].zero_()
        if self.enable_weight_tying:
            self.lm_head.weight = self.tok_embeddings.weight

    def forward(self, tokens, *, positions=None):
        sequence = SequenceMetadata.build(
            tokens,
            positions,
            self.context_parallel_mesh,
            need_starts=self.needs_document_starts,
            need_offsets=self.needs_packed_offsets,
        )
        config = self.model.config
        dense_limit = config.indexer_budget + config.indexer_compress_ratio - 1
        spans, needs_index = attention_spans(sequence, dense_limit)
        hidden = self.tok_embeddings(tokens)
        rotary = self.model.rotary_emb(sequence.local_positions, hidden.dtype)
        hidden = hidden.repeat(1, 1, self.model.config.hc_count)
        for block in self.layers:
            hidden = block(
                hidden, rotary=rotary, tokens=tokens, sequence=sequence, spans=spans, needs_index=needs_index
            )
        hidden = self.norm(hidden)
        return hidden if getattr(self, "_skip_lm_head", False) else self.lm_head(hidden)
