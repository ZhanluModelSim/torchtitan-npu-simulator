# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Omni text training for the legacy looped and 2030 static DSA references."""

from dataclasses import dataclass, field

import torch
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.nn import functional as F
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.protocols.model import BaseModel
from torchtitan.protocols.module import Module, ModuleList

from .layers import (
    DecoderLayer,
    Embed,
    GlobalAttention,
    LayerReplay,
    Linear,
    MTPModule,
    Omni20TTinyGeometry,
    Omni100TDsaGeometry,
    RMSNorm,
    SequenceState,
    StepCtx,
    TinyGeometry,
)


class TextBackbone(Module):
    def __init__(self, geometry: TinyGeometry, core_loops: int) -> None:
        super().__init__()
        self.cfg = geometry
        self.core_loops = core_loops
        self.run_all_core_loops = False
        self.checkpoint_layers = False
        self.cp_mesh = None
        d = geometry.d_model
        self.embed = Embed(geometry, geometry.vocab_size, d)
        self.ple = Embed(geometry, geometry.vocab_size, geometry.n_layers * geometry.ple_dim)
        self.layers = ModuleList(DecoderLayer(geometry, layer) for layer in range(geometry.n_layers))
        if not isinstance(geometry, Omni100TDsaGeometry):
            self.loop_inject = Linear(d, d)
            self.halt = Linear(d, 1).requires_grad_(False)
        self.final_mix = torch.nn.Parameter(torch.zeros(geometry.n_streams))
        self.norm = RMSNorm(geometry, d)

    def forward(self, tokens: torch.Tensor, embeddings: torch.Tensor, pos: torch.Tensor, history=None) -> torch.Tensor:
        c = self.cfg
        batch, seq_len = tokens.shape
        pad = tokens.new_full((batch, c.max_order - 1), -1) if history is None else history
        ple = self.ple(tokens.clamp(min=0)).view(batch, seq_len, c.n_layers, c.ple_dim)
        ple = ple * (tokens >= 0)[..., None, None].to(ple.dtype)
        ctx = StepCtx(pos, SequenceState(), torch.cat((pad, tokens), dim=1), ple, self.cp_mesh)
        x = embeddings[:, :, None].expand(batch, seq_len, c.n_streams, c.d_model).contiguous()
        if isinstance(c, Omni100TDsaGeometry):
            shared = {}
            # Unbind once so backward assembles the PLE gradient in a single stack.
            ple_by_layer = ple.unbind(dim=2) if self.checkpoint_layers else ()
            for index, layer in enumerate(self.layers):
                if not self.checkpoint_layers:
                    x = layer(x, ctx, True)
                    continue
                # Checkpoint must see the actual tensor inputs. A shared mutable
                # cache here would retain the writer's own autograd graph.
                writer = c.kv_writer(index)
                args = shared[writer] if writer != index else ()
                # Each checkpoint owns only its slice, even for a single token
                # where a contiguous view would still alias the full lookup.
                layer_ple = ple_by_layer[index].clone(memory_format=torch.contiguous_format)
                x, *outputs = layer(x, LayerReplay(self.cp_mesh), True, True, pos, ctx.ids_ctx, layer_ple, *args)
                if outputs:
                    shared[index] = outputs
            return self._mix_streams(x)
        for layer in self.layers[: c.core_start]:
            x = layer(x, ctx, True)

        injection = self.loop_inject(x.mean(2))
        still = torch.ones_like(tokens, dtype=torch.bool)
        for loop in range(self.core_loops):
            first = loop == 0
            next_x = x if first else x + injection[:, :, None]
            for index in range(c.core_start, c.core_end):
                next_x = self.layers[index](next_x, ctx, first, c.run_core_ffn(index, loop))
            x = next_x if first else torch.where(still[..., None, None], next_x, x)
            if loop < self.core_loops - 1:
                probability = torch.sigmoid(self.halt(x.mean(2)).squeeze(-1).float())
                still = still & (probability < c.halt_threshold)
                if not self.run_all_core_loops and not x.is_meta and not bool(still.any()):
                    break

        for layer in self.layers[c.core_end :]:
            x = layer(x, ctx, True)
        return self._mix_streams(x)

    def _mix_streams(self, x: torch.Tensor) -> torch.Tensor:
        mix = torch.softmax(self.final_mix, 0).to(x.dtype)
        return self.norm(torch.einsum("n,btnd->btd", mix, x))


class Omni100TTrainingModel(BaseModel):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        geometry: TinyGeometry = field(default_factory=TinyGeometry)
        core_loops: int = 2
        fsdp_capture_layout: bool = False
        mtp_layers: tuple[int, ...] = (1, 2)

        @property
        def dim(self) -> int:
            return self.geometry.d_model

        @property
        def vocab_size(self) -> int:
            return self.geometry.vocab_size

        @property
        def n_layers(self) -> int:
            return self.geometry.n_layers

        def update_from_config(self, *, config, **kwargs) -> None:
            if config.training.seq_len < 2:
                raise ValueError("Omni100T Tiny requires at least two tokens")
            if isinstance(self.geometry, Omni100TDsaGeometry) and config.training.seq_len > self.geometry.max_ctx:
                raise ValueError("Sequence length exceeds Omni100T DSA max_ctx")
            if isinstance(self.geometry, Omni100TDsaGeometry) and config.training.mixed_precision_param not in {
                "float32",
                "bfloat16",
            }:
                raise ValueError("Omni100T DSA supports FP32 or BF16 matrix compute")
            if config.training.dtype != "float32":
                raise ValueError("Omni100T Tiny currently uses FP32 parameters")

        def get_nparams_and_flops(self, model: Module, seq_len: int) -> tuple[int, int]:
            # Data-dependent route widths and halting are accounted in the captured graph.
            return sum(parameter.numel() for parameter in model.parameters()), 0

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        geometry = config.geometry
        self.model = TextBackbone(geometry, config.core_loops)
        self.lm_head = Linear(geometry.d_model, geometry.vocab_size)
        self.mtp_layers = ModuleList(MTPModule(geometry) for _ in config.mtp_layers)

    @property
    def tok_embeddings(self) -> Embed:
        return self.model.embed

    @property
    def layers(self) -> ModuleList:
        return self.model.layers

    def inactive_gradient_parameters(self, seq_len: int) -> set[str]:
        """Parameters that do not contribute to the loss at this sequence length."""
        inactive = {
            f"model.layers.{index}.attn.pool_w"
            for index, layer in enumerate(self.layers)
            if seq_len <= self.config.geometry.dense_ctx_limit
            and isinstance(layer.attn, GlobalAttention)
            and layer.attn.writer == index
        }
        # MTP needs at least one target after shifting by its prediction offset.
        for index, head in enumerate(self.mtp_layers):
            if seq_len <= index + 2:
                inactive.update(f"mtp_layers.{index}.{name}" for name, _ in head.named_parameters())
        return inactive

    @torch.no_grad()
    def init_states(self, *, buffer_device: torch.device | None = None) -> None:
        # The Tiny reference defines its own initialization, including the
        # asymmetric stream biases and seeded, nonpersistent memory hashes.
        # Rebuild it on the parameter device after TorchTitan's to_empty.
        device = self.tok_embeddings.weight.device
        if device.type == "meta":
            return
        with torch.device(device):
            initialized = Omni100TTrainingModel(self.config)
        state = initialized.state_dict()
        for name, target in self.named_parameters():
            if isinstance(target, DTensor):
                state[name] = distribute_tensor(state[name], target.device_mesh, target.placements)
        self.load_state_dict(state)
        for (_, target), (_, source) in zip(self.named_buffers(), initialized.named_buffers(), strict=True):
            target.copy_(source)

    def build_attention_masks(self, tokens, labels, extra_kwargs, *, cp_mesh=None, load_balancer_type=None):
        if load_balancer_type is not None:
            raise ValueError("Omni100T Tiny supports unpacked text batches")
        self.model.cp_mesh = cp_mesh
        if cp_mesh is None:
            return tokens, labels, extra_kwargs
        cfg = self.config.geometry
        if not isinstance(cfg, Omni100TDsaGeometry) or cp_mesh.size() != 2 or tokens.size(1) % 2:
            raise ValueError("Omni CP requires DSA, CP=2 and an even sequence length")
        # The input planner owns a full document. Slice with the n-gram
        # prefix and the next MTP input IDs before moving tensors to the device.
        width = tokens.size(1) // 2
        start = cp_mesh.get_local_rank() * width
        end = start + width
        depth = min(len(self.mtp_layers), tokens.size(1) - 2)
        targets = F.pad(labels, (0, depth), value=IGNORE_INDEX)
        targets = torch.stack([targets[:, start + i : end + i] for i in range(depth + 1)], dim=-1)
        history = F.pad(tokens, (cfg.max_order - 1, 0), value=-1)[:, start : start + cfg.max_order - 1]
        future = F.pad(tokens, (0, depth))[:, end : end + depth]
        local = dict(extra_kwargs, history=history.contiguous(), future=future.contiguous())
        local["positions"] = extra_kwargs["positions"][:, start:end].contiguous()
        return tokens[:, start:end].contiguous(), targets, local

    def forward(
        self, tokens: torch.Tensor, *, positions: torch.Tensor | None = None, history=None, future=None
    ) -> tuple[torch.Tensor, ...]:
        seq_len = tokens.shape[1]
        # The Tiny workload uses one continuous document and shared positions within a batch.
        pos = torch.arange(seq_len, device=tokens.device) if positions is None else positions[0]
        hidden = self.model(tokens, self.tok_embeddings(tokens), pos, history)
        # Sharded heads evaluate the projection together with the loss.
        sharded = self.config.fsdp_capture_layout
        heads = [hidden if sharded else self.lm_head(hidden)]
        if future is not None:
            # Keep a uniform local shape for collectives. Right padding cannot
            # affect earlier causal queries and its loss targets are ignored.
            if future.size(1):
                shifted = self.tok_embeddings(torch.cat((tokens[:, 1:], future), dim=1))
                for i, mtp in enumerate(self.mtp_layers[: future.size(1)]):
                    hidden = mtp(hidden, shifted[:, i : i + seq_len], cp_mesh=self.model.cp_mesh)
                    heads.append(hidden if sharded else self.lm_head(hidden))
            return tuple(heads)
        if seq_len <= 2 or not self.mtp_layers:
            return tuple(heads)
        # Match the reference's separate embedding lookup for MTP inputs.
        sliced_lookup = isinstance(self.config.geometry, Omni20TTinyGeometry)
        mtp_embeddings = None if sliced_lookup else self.tok_embeddings(tokens)
        for offset, mtp in enumerate(self.mtp_layers, start=1):
            if seq_len - offset - 1 <= 0:
                break
            next_tokens = (
                self.tok_embeddings(tokens[:, offset:]) if mtp_embeddings is None else mtp_embeddings[:, offset:]
            )
            hidden = mtp(hidden[:, : seq_len - offset], next_tokens)
            states = hidden[:, :-1]
            heads.append(states if sharded else self.lm_head(states))
        return tuple(heads)
