# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""MotVLA input, objective, parallelism, and simulator preset configuration."""

from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torchtitan.components.optimizer import LRSchedulersContainer, default_adamw
from torchtitan.config import TORCH_DTYPE_MAP, ParallelismConfig, TrainingConfig
from torchtitan.protocols.model import BaseModel
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from torchtitan_npu.models.motvla.model import VLA, Backbone, Config, Distiller, get_config


class MotVLATraining(BaseModel):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        geometry: Config = field(default_factory=lambda: get_config("tiny"))
        views: int = 3
        distillation: bool = True

        @property
        def dim(self):
            return self.geometry.width

        @property
        def vocab_size(self):
            return self.geometry.vocab_size

        @property
        def n_layers(self):
            return self.geometry.layers

        def get_nparams_and_flops(self, model, seq_len):
            raise NotImplementedError("MotVLA FLOPs are obtained from the captured multimodal graph")

        def update_from_config(self, *, config, **kwargs):
            p = config.parallelism
            if (p.tensor_parallel_degree, p.context_parallel_degree, p.expert_parallel_degree) != (1, 1, 1):
                raise ValueError("MotVLA supports data parallelism only")
            if p.data_parallel_replicate_degree > 1 and p.data_parallel_shard_degree == 1:
                raise ValueError("MotVLA supports replication only alongside FSDP sharding")
            if config.activation_checkpoint is not None:
                raise ValueError("MotVLA capture does not support activation checkpointing")
            if not 100 <= config.training.seq_len <= self.geometry.max_text:
                raise ValueError("MotVLA seq_len is the text length and must be in [100, 200]")
            if not 3 <= self.views <= self.geometry.max_views:
                raise ValueError("MotVLA requires 3 to 16 views")
            if self.distillation and self.geometry.name != "tiny":
                raise ValueError("Full MotVLA distillation requires a compatible teacher checkpoint and geometry")
            if config.training.dtype != "float32":
                raise ValueError("MotVLA requires FP32 original parameters")

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.student = VLA(config.geometry)
        if config.distillation:
            teacher_cfg = get_config("tiny_teacher")
            self.teacher = Backbone(teacher_cfg).eval().requires_grad_(False)
            self.distiller = Distiller(config.dim, teacher_cfg.width)
        else:
            self.teacher = None
            self.distiller = None

    @property
    def tok_embeddings(self):
        return self.student.backbone.embedding

    @property
    def layers(self):
        return self.student.backbone.layers

    def init_states(self, *, buffer_device=None):
        # Native constructors initialize all parameters and buffers on the
        # selected build device, including the persistent MoE bias buffers.
        pass

    def prepare_simulation_inputs(self, tokens, labels):
        b, t = tokens.shape
        cfg = self.config.geometry
        device = self.tok_embeddings.weight.device
        dtype = self.tok_embeddings.weight.dtype
        action_shape = (b, cfg.horizon, cfg.action_dim)
        text = tokens.to(device)
        # MotVLA shifts these full-length text tokens inside the loss.
        text_mask = torch.ones(b, t, dtype=torch.bool, device=device)
        # Match the reference dummy trace (seven padded tokens in row zero).
        text_mask[0, -7:] = False
        images = torch.rand(b, self.config.views, 3, cfg.image_size, cfg.image_size, dtype=dtype, device=device)
        images = images * 2 - 1
        state = torch.randn(b, cfg.action_dim, dtype=dtype, device=device)
        target = torch.randn(action_shape, dtype=dtype, device=device)
        noise = torch.randn_like(target)
        timestep = (torch.distributions.Beta(1.5, 1.0).sample((b,)) * 0.999 + 0.001).to(device)
        noisy = timestep[:, None, None] * noise + (1 - timestep[:, None, None]) * target
        teacher_features = None
        if self.teacher is not None:
            # The source performs teacher prefill once before the training
            # loop. Cached outputs, rather than fictitious per-step teacher
            # operations, are inputs to the measured steady-state step.
            with torch.no_grad():
                result = self.teacher(images, text, text_mask=text_mask, compute_logits=True)
                teacher_features = {key: result[key] for key in ("logits", "text_hidden")}
        return (
            {
                "images": images,
                "text": text,
                "state": state,
                "noisy_actions": noisy,
                "timestep": timestep,
                "text_mask": text_mask,
                "velocity_target": noise - target,
                "teacher_features": teacher_features,
            },
            labels.to(device),
            b * t - 7,
        )

    def simulation_input_description(self):
        cfg = self.config
        return (
            f"synthetic MotVLA: {cfg.views} views, {cfg.geometry.image_tokens} tokens per image, "
            "seven padded text tokens in the first row, 51 action-stream tokens; "
            + ("cached frozen teacher logits and text hidden states" if cfg.distillation else "student objective only")
        )

    def forward(self, images, text, state, noisy_actions, timestep, text_mask, velocity_target, teacher_features):
        # Preserve FP32 timestep/loss targets while matching image and action
        # inputs to the active student parameter dtype.
        dtype = self.tok_embeddings.weight.dtype
        velocity, features = self.student(
            images.to(dtype),
            text,
            state.to(dtype),
            noisy_actions.to(dtype),
            timestep,
            text_mask=text_mask,
            compute_logits=True,
        )
        flow = F.mse_loss(velocity.float(), velocity_target.float())
        logits, labels = features["logits"][:, :-1], text[:, 1:]
        ce_per = F.cross_entropy(logits.reshape(-1, self.config.vocab_size), labels.reshape(-1), reduction="none")
        ce_mask = text_mask[:, 1:] & text_mask[:, :-1]
        ce = (ce_per.view_as(labels) * ce_mask).sum() / ce_mask.sum().clamp_min(1)
        if self.distiller is not None:
            kd, hidden = self.distiller(features, teacher_features, text_mask)
            return flow + 0.5 * kd + 0.1 * hidden + 0.1 * ce
        return flow + 0.1 * ce


def parallelize_motvla(model, *, parallel_dims, training, parallelism, compile_config, ac_config, dump_folder):
    """Shard independently invoked Transformer blocks, then their owning training module."""
    if not parallel_dims.dp_enabled:
        return model
    if parallel_dims.dp_replicate_enabled and parallel_dims.dp_shard_enabled:
        dp_mesh = parallel_dims.get_mesh(["dp_replicate", "dp_shard"])
    else:
        dp_mesh = parallel_dims.get_mesh("dp_shard")
    policy = MixedPrecisionPolicy(
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        cast_forward_inputs=False,
    )
    for block in (*model.student.backbone.layers, *model.student.action.blocks, *model.student.backbone.vision.blocks):
        fully_shard(block, mesh=dp_mesh, mp_policy=policy).set_force_sum_reduction_for_comms(True)
    ignored_params = set(model.teacher.parameters()) if model.teacher is not None else None
    fully_shard(model, mesh=dp_mesh, mp_policy=policy, ignored_params=ignored_params).set_force_sum_reduction_for_comms(
        True
    )
    return model


def _trainer(geometry, *, distillation, views, num_mtp_layers):
    if num_mtp_layers:
        raise ValueError("MotVLA has no MTP modules")
    model = MotVLATraining.Config(geometry=get_config(geometry), distillation=distillation, views=views)
    optimizer = default_adamw(lr=3e-4, betas=(0.9, 0.999), weight_decay=0.01)
    if not distillation:
        # Bound DTensor metadata propagation per native fused AdamW call.
        # The groups share all hyperparameters and update disjoint parameters.
        (default_group,) = optimizer.param_groups
        optimizer.param_groups = [
            *(
                replace(default_group, pattern=rf"^student\.backbone\.layers\.{layer}\.")
                for layer in range(model.n_layers)
            ),
            default_group,
        ]
    return Trainer.Config(
        model_spec=ModelSpec(
            name="motvla",
            flavor=geometry,
            model=model,
            parallelize_fn=parallelize_motvla,
            pipelining_fn=None,
            post_optimizer_build_fn=None,
            state_dict_adapter=None,
        ),
        optimizer=optimizer,
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0, decay_ratio=0.0),
        training=TrainingConfig(dtype="float32", seq_len=100, steps=5, local_batch_size=1, max_norm=1.0),
        parallelism=ParallelismConfig(context_parallel_load_balancer=None),
    )


def motvla_tiny(*, num_mtp_layers=0):
    return _trainer("tiny", distillation=True, views=3, num_mtp_layers=num_mtp_layers)


def motvla_student30b(*, num_mtp_layers=0):
    return _trainer("student30b", distillation=False, views=3, num_mtp_layers=num_mtp_layers)


def motvla_student300b(*, num_mtp_layers=0):
    return _trainer("student300b", distillation=False, views=3, num_mtp_layers=num_mtp_layers)
