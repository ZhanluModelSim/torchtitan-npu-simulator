# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""MotVLA input, objective, parallelism, and simulator preset configuration."""

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import pairwise

import torch
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torchtitan.components.optimizer import LRSchedulersContainer, default_adamw
from torchtitan.config import TORCH_DTYPE_MAP, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned
from torchtitan.distributed.parallel_dims import MeshAxisName
from torchtitan.protocols.model import BaseModel
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from torchtitan_npu.config.configs import MuonOptimizerProfile, OptimizerConfig
from torchtitan_npu.models.motvla.model import VLA, Backbone, Config, Distiller, MoE, get_config


class MotVLATraining(BaseModel):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        geometry: Config = field(default_factory=lambda: get_config("tiny"))
        views: int = 3
        distillation: bool = True
        grouped_experts: bool = False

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
            if (p.tensor_parallel_degree, p.context_parallel_degree) != (1, 1):
                raise ValueError("MotVLA does not support TP or CP")
            if p.expert_parallel_degree > 1:
                if not self.grouped_experts:
                    raise ValueError("MotVLA EP requires a grouped-experts preset")
                if self.geometry.experts % p.expert_parallel_degree:
                    raise ValueError("MotVLA expert count must be divisible by EP")
                if p.spmd_backend != "partial_dtensor":
                    raise ValueError("MotVLA EP requires the partial_dtensor backend")
            if p.data_parallel_replicate_degree > 1 and p.data_parallel_shard_degree == 1:
                raise ValueError("MotVLA supports replication only alongside FSDP sharding")
            if config.activation_checkpoint is not None and not isinstance(config.activation_checkpoint, FullAC.Config):
                raise ValueError("MotVLA supports full activation checkpointing only")
            if isinstance(config.activation_checkpoint, FullAC.Config) and config.activation_checkpoint.debug:
                raise ValueError("MotVLA full activation checkpointing uses a replay context and cannot enable debug")
            if not 100 <= config.training.seq_len <= self.geometry.max_text:
                raise ValueError("MotVLA seq_len is the text length and must be in [100, 200]")
            if not 3 <= self.views <= self.geometry.max_views:
                raise ValueError("MotVLA requires 3 to 16 views")
            if self.distillation and self.geometry.name != "tiny":
                raise ValueError("Full MotVLA distillation requires a compatible teacher checkpoint and geometry")
            if config.training.dtype != "float32":
                raise ValueError("MotVLA requires FP32 original parameters")
            if self.grouped_experts and config.training.mixed_precision_param != "bfloat16":
                raise ValueError("MotVLA grouped experts require BF16 compute weights")

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.student = VLA(config.geometry)
        if config.grouped_experts:
            for block in self.student.backbone.layers:
                assert isinstance(block.ffn, MoE)
                block.ffn.enable_grouped()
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

    def build_attention_masks(self, tokens, labels, extra_inputs, *, cp_mesh=None, load_balancer_type=None):
        """Runner input-prep seam; the MotVLA override supplies real inputs.

        The runner calls this before ``prepare_simulation_inputs``, whose
        synthesized VLA batch replaces the returned tokens wholesale. CP is
        rejected: the joint vision/action/text attention spans the full
        sequence and the reference has no CP recipe.
        """
        if cp_mesh is not None:
            raise NotImplementedError("MotVLA does not support context parallel")
        return tokens, labels, dict(extra_inputs)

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


class _RoutingBiasReplay(AbstractContextManager):
    """Keep live forward updates separate from non-reentrant recomputation."""

    def __init__(self, moe: MoE) -> None:
        self.moe = moe
        self.image = moe.bias_image.clone()
        self.text = moe.bias_text.clone()
        self.live: tuple[torch.Tensor, torch.Tensor] | None = None

    def __enter__(self) -> None:
        assert self.live is None, "A routing-bias replay cannot be re-entered while active"
        image, text = self.image.clone(), self.text.clone()
        self.live = self.moe.bias_image, self.moe.bias_text
        self.moe.bias_image, self.moe.bias_text = image, text

    def __exit__(self, *exc_info) -> None:
        assert self.live is not None
        self.moe.bias_image, self.moe.bias_text = self.live
        self.live = None


def _routing_checkpoint_context(moe: MoE):
    return nullcontext(), _RoutingBiasReplay(moe)


def apply_motvla_full_activation_checkpoint(student: VLA, config: FullAC.Config) -> None:
    wrap = partial(
        checkpoint_wrapper,
        preserve_rng_state=config.preserve_rng_state,
        determinism_check=config.determinism_check,
        early_stop=False,
        debug=config.debug,
    )
    for i, block in enumerate(student.backbone.layers):
        student.backbone.layers[i] = wrap(block, context_fn=partial(_routing_checkpoint_context, block.ffn))
    for blocks in (student.action.blocks, student.backbone.vision.blocks):
        for i, block in enumerate(blocks):
            blocks[i] = wrap(block)


def _nested_prefetch_targets(module: torch.nn.Module) -> list[torch.nn.Module]:
    """Return a block and any independently sharded expert child it consumes."""
    targets = [module]
    candidates = [module]
    seen: set[int] = set()
    experts = None
    while candidates:
        candidate = candidates.pop()
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        grouped = getattr(getattr(candidate, "ffn", None), "grouped", None)
        experts = getattr(grouped, "experts", None)
        if experts is not None:
            break
        wrapped = getattr(candidate, "_checkpoint_wrapped_module", None)
        if isinstance(wrapped, torch.nn.Module):
            candidates.append(wrapped)
    if experts is not None and hasattr(experts, "_get_fsdp_state"):
        targets.append(experts)
    return targets


def _set_motvla_prefetch_chain(root: torch.nn.Module, modules: tuple[torch.nn.Module, ...]) -> None:
    """Connect the native forward order and its reverse FSDP prefetch order."""
    if not modules:
        return
    root.set_modules_to_forward_prefetch([modules[0]])
    root.set_modules_to_backward_prefetch([modules[-1]])
    for current, following in pairwise(modules):
        current.set_modules_to_forward_prefetch(_nested_prefetch_targets(following))
    reverse_modules = tuple(reversed(modules))
    for index, (current, previous) in enumerate(pairwise(reverse_modules)):
        targets = _nested_prefetch_targets(previous)
        if index + 2 < len(reverse_modules):
            targets.extend(_nested_prefetch_targets(reverse_modules[index + 2]))
        current.set_modules_to_backward_prefetch(targets)


def parallelize_motvla(model, *, parallel_dims, training, parallelism, compile_config, ac_config, dump_folder):
    """Shard independently invoked Transformer blocks, then their owning training module."""
    if ac_config is not None:
        apply_motvla_full_activation_checkpoint(model.student, ac_config)
    if not parallel_dims.dp_enabled:
        return model
    ep_mesh = parallel_dims.get_optional_mesh("ep")
    dp_axis = "fsdp" if parallelism.spmd_backend == "partial_dtensor" else "dp_shard"
    dp_mesh = parallel_dims.get_mesh(["dp_replicate", dp_axis] if parallel_dims.dp_replicate_enabled else dp_axis)
    policy = MixedPrecisionPolicy(
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        cast_forward_inputs=False,
    )
    if ep_mesh is not None:
        edp_mesh = parallel_dims.get_mesh(["dp_replicate", "efsdp"] if parallel_dims.dp_replicate_enabled else "efsdp")
        for block in model.student.backbone.layers:
            assert isinstance(block.ffn, MoE)
            routing = block.ffn.grouped
            assert routing is not None
            routing.apply_expert_parallel(ep_mesh)
            sharded = fully_shard(routing.experts, mesh=edp_mesh, mp_policy=policy)
            sharded.set_force_sum_reduction_for_comms(True)
            sharded.set_gradient_divide_factor(dp_mesh.size())
    for block in (*model.student.backbone.layers, *model.student.action.blocks, *model.student.backbone.vision.blocks):
        fully_shard(block, mesh=dp_mesh, mp_policy=policy).set_force_sum_reduction_for_comms(True)
    ignored_params = set(model.teacher.parameters()) if model.teacher is not None else None
    root = fully_shard(model, mesh=dp_mesh, mp_policy=policy, ignored_params=ignored_params)
    root.set_force_sum_reduction_for_comms(True)
    # FSDP's default single reduce-scatter input buffer forces the compute
    # stream to wait for the previous collective before copying the next
    # gradient bucket. Two buffers remove that recycle stall while bounding
    # the extra resident staging memory.
    root.set_reduce_scatter_max_input_buffers(2)
    sequence = tuple(model.student.backbone.vision.blocks) + tuple(
        module
        for pair in zip(model.student.backbone.layers, model.student.action.blocks, strict=True)
        for module in pair
    )
    _set_motvla_prefetch_chain(root, sequence)
    return model


def _trainer(geometry, *, distillation, views, num_mtp_layers, grouped_experts=False):
    if num_mtp_layers:
        raise ValueError("MotVLA has no MTP modules")
    model = MotVLATraining.Config(
        geometry=get_config(geometry), distillation=distillation, views=views, grouped_experts=grouped_experts
    )
    param_groups = default_adamw(lr=3e-4).param_groups
    if not distillation:
        # Bound DTensor metadata propagation per native fused AdamW call.
        # The groups share all hyperparameters and update disjoint parameters.
        (default_group,) = param_groups
        param_groups = [
            *(
                replace(default_group, pattern=rf"^student\.backbone\.layers\.{layer}\.")
                for layer in range(model.n_layers)
            ),
            default_group,
        ]
    optimizer = OptimizerConfig(
        lr=3e-4,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.01,
        _muon_profile=_mot_muon_profile(model),
        param_groups=param_groups,
    )
    parallelism = ParallelismConfig(context_parallel_load_balancer=None)
    if grouped_experts:
        parallelism.spmd_backend = "partial_dtensor"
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
        parallelism=parallelism,
    )


def _adamw_param_groups(model, *, lr: float):
    optimizer = default_adamw(lr=lr)
    (default_group,) = optimizer.param_groups
    if distillation_flag(model):
        return optimizer.param_groups
    # Bound DTensor metadata propagation per native fused AdamW call.
    # The groups share all hyperparameters and update disjoint parameters.
    return [
        *(
            replace(default_group, pattern=rf"^student\.backbone\.layers\.{layer}\.")
            for layer in range(model.n_layers)
        ),
        default_group,
    ]


def distillation_flag(model) -> bool:
    return bool(getattr(model, "distillation", False))


def _mot_muon_profile(model) -> MuonOptimizerProfile:
    """Muon owns the 2D hidden-matrix weights of the student's transformer
    paths (backbone layers and action blocks). Per-head ``oa``/``sink``
    vectors, norms, embeddings, the lm_head and the vision encoder keep the
    AdamW fallback; stacked/expert 3D tensors are excluded until a routed
    FlexShard layout is designed for them.
    """
    dense_dp_axes = (
        MeshAxisName.DP_SHARD.value,
        f"{MeshAxisName.DP_SHARD.value}_{MeshAxisName.CP.value}",
        MeshAxisName.FSDP.value,
    )
    owned = ComputeLayout(shardings_by_mesh_axis={axis: Owned() for axis in dense_dp_axes})

    compute_sharding_by_fqn: dict[str, ComputeLayout] = {}
    for layer in range(model.n_layers):
        for name in ("qa", "qb", "ob", "k", "v"):
            compute_sharding_by_fqn[f"student.backbone.layers.{layer}.attention.{name}.weight"] = owned
        for name in ("gate", "up", "down"):
            compute_sharding_by_fqn[f"student.backbone.layers.{layer}.ffn.shared.{name}.weight"] = owned
        compute_sharding_by_fqn[f"student.backbone.layers.{layer}.ffn.router.weight"] = owned
        for expert in range(model.geometry.experts):
            for name in ("gate", "up", "down"):
                compute_sharding_by_fqn[
                    f"student.backbone.layers.{layer}.ffn.experts.{expert}.{name}.weight"
                ] = owned
    for block in range(model.geometry.action_layers):
        for name in ("qa", "qb", "ob", "k", "v", "modulation"):
            compute_sharding_by_fqn[f"student.action.blocks.{block}.{name}.weight"] = owned
        for name in ("gate", "up", "down"):
            compute_sharding_by_fqn[f"student.action.blocks.{block}.ffn.{name}.weight"] = owned

    return MuonOptimizerProfile(
        muon_pattern=(
            r"backbone\.layers\.\d+\.(?:_checkpoint_wrapped_module\.)?attention\.(?:qa|qb|ob|k|v)\.weight|"
            r"backbone\.layers\.\d+\.(?:_checkpoint_wrapped_module\.)?ffn\.(?:(?:experts\.\d+|shared)\.)?(?:gate|up|down|router)\.weight|"
            r"action\.blocks\.\d+\.(?:_checkpoint_wrapped_module\.)?(?:(?:qa|qb|k|v|modulation)\.weight|ob\.weight|ffn\.(?:gate|up|down)\.weight)"
        ),
        optimizer_factory_kwargs={
            "DistMuon": {
                "compute_sharding_by_fqn": compute_sharding_by_fqn,
                "bucket_configs": (BucketConfig(name="mot-dense", patterns=("*",)),),
            }
        },
    )


def motvla_tiny(*, num_mtp_layers=0):
    return _trainer("tiny", distillation=True, views=3, num_mtp_layers=num_mtp_layers)


def motvla_student30b(*, num_mtp_layers=0):
    return _trainer("student30b", distillation=False, views=3, num_mtp_layers=num_mtp_layers)


def motvla_student300b(*, num_mtp_layers=0):
    return _trainer("student300b", distillation=False, views=3, num_mtp_layers=num_mtp_layers)


def motvla_tiny_grouped(*, num_mtp_layers=0):
    return _trainer("tiny", distillation=True, views=3, num_mtp_layers=num_mtp_layers, grouped_experts=True)


def motvla_student300b_grouped(*, num_mtp_layers=0):
    return _trainer("student300b", distillation=False, views=3, num_mtp_layers=num_mtp_layers, grouped_experts=True)
