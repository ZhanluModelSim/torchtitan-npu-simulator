# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan text protocol shared by the two A8 architectures."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torchtitan.components.loss import IGNORE_INDEX, BaseLoss
from torchtitan.protocols.model import BaseModel
from torchtitan.protocols.module import Module

from torchtitan_npu.models.omni100t.host_engram import OmniHostTable
from torchtitan_npu.models.omni100t.layers import Linear, RowShardedEmbedding
from torchtitan_npu.models.omni100t.vocabulary import sharded_cross_entropy

from . import etd, model_a
from .parallel import sequence_slice


class A8TrainingModel(BaseModel):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        geometry: model_a.ModelAGeometry | etd.ETDGeometry
        fsdp_capture_layout: bool = False
        mxfp8: bool = False

        @property
        def dim(self) -> int:
            return self.geometry.dim

        @property
        def vocab_size(self) -> int:
            return self.geometry.vocab_size

        @property
        def n_layers(self) -> int:
            return self.geometry.n_layers

        def update_from_config(self, *, config, **kwargs) -> None:
            training, parallel = config.training, config.parallelism
            if not 2 <= training.seq_len <= self.geometry.max_seq_len:
                raise ValueError(f"A8 requires 2 <= seq_len <= {self.geometry.max_seq_len}")
            if training.dtype != "float32" or training.mixed_precision_param not in {"float32", "bfloat16"}:
                raise ValueError("A8 requires FP32 master parameters and FP32 or BF16 matrix compute")
            tp, cp = parallel.tensor_parallel_degree, parallel.context_parallel_degree
            if training.seq_len % (tp * cp):
                raise ValueError("A8 seq_len must be divisible by TP * CP for contiguous sequence shards")
            g = self.geometry
            if isinstance(g, model_a.ModelAGeometry):
                widths = (
                    g.num_query_heads,
                    g.kda_num_heads,
                    g.dsa_o_groups,
                    g.dsa_indexer_heads,
                    g.dsa_q_lora_rank,
                    g.kda_gate_rank,
                )
            else:
                widths = (g.flash.heads, g.flash.gdn2_heads)
            if any(width % tp for width in widths):
                raise ValueError(f"A8 TP={tp} must divide all attention head counts, groups and ranks {widths}")
            if self.geometry.num_experts % parallel.expert_parallel_degree:
                raise ValueError("A8 expert parallel degree must divide the expert count")

        def get_nparams_and_flops(self, model: Module, seq_len: int) -> tuple[int, int]:
            # The graph accounts for sparse selection and recurrent layer invocations.
            return sum(p.numel() for p in model.parameters()), 0

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        cfg = config.geometry
        self.tok_embeddings = RowShardedEmbedding(cfg.vocab_size, cfg.dim)
        if isinstance(cfg, etd.ETDGeometry):
            nn.init.trunc_normal_(self.tok_embeddings.weight, std=0.02, a=-0.04, b=0.04)
            self.layers = etd.build_layers(cfg)
            etd.register_modules(self, cfg)
            self._forward_layers = etd.forward_layers
        else:
            nn.init.normal_(self.tok_embeddings.weight, std=0.02)
            self.layers = model_a.build_layers(cfg)
            model_a.register_modules(self, cfg)
            self._forward_layers = model_a.forward_layers
        self.lm_head = Linear(cfg.dim, cfg.vocab_size)
        self.lm_head.weight = self.tok_embeddings.weight
        for name, table in self.named_modules():
            if isinstance(table, OmniHostTable):
                table.lookup_fqn = name
                if name.startswith("layers."):
                    table.layer_idx = int(name.split(".")[1])

    @torch.no_grad()
    def init_states(self, *, buffer_device: torch.device | None = None) -> None:
        # Restore reference constructors and nonpersistent buffers after to_empty.
        device = self.tok_embeddings.weight.device
        if device.type == "meta":
            return
        with torch.device(device):
            initialized = type(self)(self.config)
        self.lm_head.weight = self.tok_embeddings.weight
        self.load_state_dict(initialized.state_dict())
        for (_, target), (_, source) in zip(self.named_buffers(), initialized.named_buffers(), strict=True):
            target.copy_(source)

    def build_attention_masks(self, tokens, labels, extra_kwargs, *, cp_mesh=None, load_balancer_type=None):
        if load_balancer_type is not None:
            raise ValueError("A8 uses contiguous, unpadded text documents")
        tp_mesh = getattr(self, "tp_mesh", None)
        if cp_mesh is None and tp_mesh is None:
            return tokens, labels, extra_kwargs
        # Shift labels on the complete document before slicing. N-gram lookup
        # alone needs the previous three token IDs, including across CP/TP edges.
        return sequence_slice(tokens, labels, extra_kwargs, cp_mesh=cp_mesh, tp_mesh=tp_mesh)

    def forward(
        self, tokens: torch.Tensor, *, positions: torch.Tensor | None = None, engram_prefix: torch.Tensor | None = None
    ):
        lookup_tokens = tokens if engram_prefix is None else torch.cat((engram_prefix, tokens), dim=1)
        hidden, aux = self._forward_layers(self, lookup_tokens, self.tok_embeddings(tokens))
        return (hidden if self.config.fsdp_capture_layout else self.lm_head(hidden)), aux


class A8Loss(BaseLoss):
    """Consume next-token labels shifted by the caller, with an ignored document end."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        closed_document: bool = True

    def __init__(self, config: Config, *, compile_config=None):
        self.sharded_head = None

    def set_lm_head(self, head):
        self.sharded_head = head if hasattr(head, "vocab_reduce_dtype") else None

    def __call__(self, pred, labels, global_valid_tokens=None, **kwargs):
        degree = getattr(self.sharded_head, "sequence_degree", 1)
        partitioned = degree > 1
        if not partitioned and not labels.is_meta and (labels[:, -1] != IGNORE_INDEX).any():
            raise ValueError("A8 expects an ignored final label for each closed document")
        states, aux = pred
        # Internal shard boundaries have real targets. Leave the terminal
        # IGNORE_INDEX to the vocabulary loss to keep all ranks shape-aligned.
        targets = labels
        if not partitioned:
            states, targets = states[:, :-1], labels[:, :-1]
        if self.sharded_head is None:
            loss = F.cross_entropy(states.flatten(0, 1).float(), targets.flatten(), reduction="sum")
        else:
            loss = sharded_cross_entropy(self.sharded_head, [states], [targets])[0].sum()
        local = (targets != IGNORE_INDEX).sum()
        if global_valid_tokens is None:
            return loss / local.clamp_min(1) + aux, {}
        # Each rank contributes a local auxiliary mean. FSDP sums these gradients.
        # The auxiliary objective uses every token, including the unlabeled
        # document end. All equal sequence shards contribute the same weight.
        weight = targets.numel() - targets.size(0) / degree if partitioned else local
        return (loss + aux * weight) / global_valid_tokens, {}
