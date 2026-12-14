# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Omni text training for the legacy looped and 2030 static DSA references."""

from dataclasses import dataclass, field

import torch
from torch.distributed.tensor import DTensor, distribute_tensor
from torchtitan.protocols.model import BaseModel
from torchtitan.protocols.module import Module, ModuleList

from .layers import (
    DecoderLayer,
    Embed,
    GlobalAttention,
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
        d = geometry.d_model
        self.embed = Embed(geometry, geometry.vocab_size, d)
        self.ple = Embed(geometry, geometry.vocab_size, geometry.n_layers * geometry.ple_dim)
        self.layers = ModuleList(DecoderLayer(geometry, layer) for layer in range(geometry.n_layers))
        if not isinstance(geometry, Omni100TDsaGeometry):
            self.loop_inject = Linear(d, d)
            self.halt = Linear(d, 1).requires_grad_(False)
        self.final_mix = torch.nn.Parameter(torch.zeros(geometry.n_streams))
        self.norm = RMSNorm(geometry, d)

    def forward(self, tokens: torch.Tensor, embeddings: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        batch, seq_len = tokens.shape
        pad = tokens.new_full((batch, c.max_order - 1), -1)
        ple = self.ple(tokens.clamp(min=0)).view(batch, seq_len, c.n_layers, c.ple_dim)
        ple = ple * (tokens >= 0)[..., None, None].to(ple.dtype)
        ctx = StepCtx(pos, SequenceState(), torch.cat((pad, tokens), dim=1), ple)
        x = embeddings[:, :, None].expand(batch, seq_len, c.n_streams, c.d_model).contiguous()
        if isinstance(c, Omni100TDsaGeometry):
            for layer in self.layers:
                x = layer(x, ctx, True)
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
            if isinstance(self.geometry, Omni100TDsaGeometry) and config.training.mixed_precision_param != "float32":
                raise ValueError("Omni100T DSA requires FP32 model compute")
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
        if cp_mesh is not None or load_balancer_type is not None:
            raise ValueError("Omni100T Tiny supports unpacked text batches")
        return tokens, labels, extra_kwargs

    def forward(self, tokens: torch.Tensor, *, positions: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        seq_len = tokens.shape[1]
        # The Tiny workload uses one continuous document and shared positions within a batch.
        pos = torch.arange(seq_len, device=tokens.device) if positions is None else positions[0]
        hidden = self.model(tokens, self.tok_embeddings(tokens), pos)
        heads = [self.lm_head(hidden)]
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
            heads.append(self.lm_head(hidden[:, :-1]))
        return tuple(heads)
