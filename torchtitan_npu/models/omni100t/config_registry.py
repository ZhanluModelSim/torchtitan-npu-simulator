# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan configuration for the Omni100T v3 Tiny text workload."""

from dataclasses import dataclass
from itertools import pairwise
from typing import Any, cast

import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torch.nn import functional as F
from torchtitan.components.loss import IGNORE_INDEX, BaseLoss
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import TORCH_DTYPE_MAP, ParallelismConfig, TrainingConfig
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    get_fsdp_reshard_after_forward_policy,
)
from torchtitan.distributed.utils import dist_sum_tensor
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from .layers import Linear, MoE, Omni20TTinyGeometry, Omni100TDsaGeometry, TinyGeometry
from .model import Omni100TTrainingModel
from .vocabulary import sharded_cross_entropy


class Omni100TLoss(BaseLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        mtp_weight: float
        closed_document: bool = False

    def __init__(self, config: Config, *, compile_config=None) -> None:
        self.mtp_weight = config.mtp_weight
        self.closed_document = config.closed_document
        self.sharded_head = None

    def set_lm_head(self, head):
        self.sharded_head = head if hasattr(head, "vocab_reduce_dtype") else None

    def __call__(
        self,
        pred: tuple[torch.Tensor, ...],
        labels: torch.Tensor,
        global_valid_tokens: torch.Tensor | float | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        main, *auxiliary = pred
        # TorchTitan supplies next-token labels. Each MTP head predicts
        # further ahead and therefore has its own number of valid targets.
        cp_targets = self.closed_document and labels.ndim == 3
        if cp_targets:
            # CP shifts targets before splitting, including across rank boundaries.
            labels, *targets = labels.unbind(-1)
        else:
            targets = [labels[:, offset : offset + logits.shape[1]] for offset, logits in enumerate(auxiliary, start=1)]
        if self.closed_document and not cp_targets:
            # The 2030 reference supervises T-1 positions. The runner has
            # already excluded the terminal label from global_valid_tokens.
            main, labels = main[:, :-1], labels[:, :-1]
        reduction = "mean" if global_valid_tokens is None else "sum"
        if self.sharded_head is not None:
            parts = sharded_cross_entropy(self.sharded_head, [main, *auxiliary], [labels, *targets])
            losses = [
                part.sum() / (target != IGNORE_INDEX).sum() if reduction == "mean" else part.sum()
                for part, target in zip(parts, [labels, *targets], strict=True)
            ]
        else:
            losses = [
                F.cross_entropy(state.flatten(0, 1).float(), target.flatten(), reduction=reduction)
                for state, target in zip([main, *auxiliary], [labels, *targets], strict=True)
            ]
        loss = losses[0]
        if global_valid_tokens is not None:
            loss = loss / global_valid_tokens

        if not auxiliary:
            return loss, {}
        if global_valid_tokens is None:
            counts = (1,) * len(auxiliary)
        else:
            counts_tensor = torch.stack([(target != IGNORE_INDEX).sum() for target in targets])
            # Each valid target belongs to one data/context rank. EP does not
            # duplicate targets. Combine all MTP counts in one sum.
            if dist.is_initialized() and dist.get_world_size() > 1:
                if labels.numel() * dist.get_world_size() <= torch.iinfo(torch.int32).max:
                    counts_tensor = counts_tensor.int()
                counts_tensor = dist_sum_tensor(counts_tensor, extra_pg=dist.group.WORLD)
            counts = counts_tensor.clamp_min(1).unbind()
        for head_loss, count in zip(losses[1:], counts, strict=True):
            loss = loss + self.mtp_weight * (head_loss / count)
        return loss, {}


def _pack_uneven_linears(layer, degree: int) -> None:
    # FSDP pads every rank to a full row. Preserve the logical projection
    # but split its contiguous elements when rows do not divide evenly.
    for module in layer.modules():
        if isinstance(module, Linear) and module.out_features % degree:
            weight = module.weight
            module.weight = torch.nn.Parameter(weight.detach().flatten(), requires_grad=weight.requires_grad)


def _dp_mesh(dims, axis):
    return dims.get_mesh(["dp_replicate", axis] if dims.dp_replicate_enabled else axis)


def _shard_moe_layer(layer, dims, options):
    from torch.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo, ShardPlacementResult
    from torch.distributed.fsdp._fully_shard._fsdp_init import _get_mesh_info

    layer.ffn.shard_experts(dims.get_mesh("ep"))
    experts = {layer.ffn.w_gate, layer.ffn.w_up, layer.ffn.w_down}
    expert_mesh = cast("FSDPMeshInfo", _get_mesh_info(_dp_mesh(dims, "efsdp"), None))
    dense_mesh = cast("FSDPMeshInfo", _get_mesh_info(options["mesh"], None))

    def placement(param):
        return ShardPlacementResult(placement=Shard(0), mesh_info=expert_mesh if param in experts else dense_mesh)

    fully_shard(layer, **options, shard_placement_fn=placement)


def _parallelize_omni(
    model,
    *,
    parallel_dims,
    training,
    parallelism,
    compile_config,
    ac_config,
    dump_folder,
):
    is_dsa = isinstance(model.config.geometry, Omni100TDsaGeometry)
    if compile_config.enable or (ac_config is not None and not is_dsa):
        raise ValueError("Omni requires eager execution and only DSA supports activation checkpointing")
    if training.global_batch_size not in {
        -1,
        training.local_batch_size * (parallel_dims.world_size // parallel_dims.cp),
    }:
        raise ValueError("Omni Tiny currently supports one microbatch per step")
    bf16_mm = is_dsa and training.mixed_precision_param == "bfloat16"
    if bf16_mm:
        for module in model.modules():
            if isinstance(module, (Linear, MoE)):
                module.mm_dtype = torch.bfloat16
    if ac_config is not None:
        model.model.checkpoint_layers = True
        ac_config.build(dump_folder=dump_folder).apply(model)
    if parallel_dims.world_size == 1:
        return model
    if is_dsa and not model.tok_embeddings.weight.is_meta:
        raise ValueError("Omni100T distributed capture requires Meta parameters")
    if is_dsa and not parallel_dims.ep_enabled:
        raise ValueError("Omni100T distributed capture requires EP")
    if not is_dsa and (not isinstance(model.config.geometry, Omni20TTinyGeometry) or parallel_dims.ep_enabled):
        raise ValueError("Omni20T Tiny multi-rank supports only pure FSDP")
    if not is_dsa and (parallel_dims.dp_replicate_enabled or parallel_dims.cp != 1):
        raise ValueError("Omni20T Tiny multi-rank supports only pure FSDP")
    if parallel_dims.tp != 1 or parallel_dims.pp != 1 or parallel_dims.cp not in (1, 2):
        raise ValueError("Omni distributed capture requires TP=PP=1 and CP=1 or 2")

    if parallel_dims.spmd_backend != "partial_dtensor":
        raise ValueError("Omni FSDP requires partial_dtensor")
    mesh = _dp_mesh(parallel_dims, "fsdp")
    # Every rank must enter the same core-layer collectives, even when all
    # its local tokens have halted. The existing token mask preserves outputs.
    model.model.run_all_core_loops = True
    if not bf16_mm and training.mixed_precision_param != "float32":
        raise ValueError("Omni FSDP requires FP32 model compute outside DSA")
    policy = MixedPrecisionPolicy(
        # Materialize the BF16 compute weights through FSDP so a per-op cast
        # cannot retain an extra unsharded weight for every layer until backward.
        param_dtype=torch.bfloat16 if bf16_mm else None,
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        cast_forward_inputs=False,
    )
    reshard = get_fsdp_reshard_after_forward_policy(parallelism.fsdp_reshard_after_forward, False)
    options: dict[str, Any] = dict(mesh=mesh, mp_policy=policy, reshard_after_forward=reshard)
    if is_dsa and model.config.geometry.host_engram:
        from .host_engram import OmniHostTable

        tables = [module for module in model.modules() if isinstance(module, OmniHostTable)]
        for table in tables:
            table.shard_meta_rows(parallel_dims)
        options["ignored_params"] = {table.weight for table in tables}
    capture_layout = is_dsa and model.config.fsdp_capture_layout
    if capture_layout:
        # Keep contiguous vocabulary shards in the very same FSDP mesh.
        # The lookup and the tiled loss issue their own collectives.
        axes = tuple(m for m in (parallel_dims.get_mesh("ep"), parallel_dims.get_mesh("efsdp")) if m.size() > 1)
        for table in (model.tok_embeddings, model.model.ple):
            table.routing_meshes = axes
        placements = [Replicate(), Shard(0)] if parallel_dims.dp_replicate_enabled else [Shard(0)]
        for module in (model.tok_embeddings, model.model.ple, model.lm_head):
            module.vocab_reduce_dtype = policy.reduce_dtype
            module.weight = torch.nn.Parameter(distribute_tensor(module.weight.detach(), mesh, placements))
            options.setdefault("ignored_params", set()).add(module.weight)
    else:
        fully_shard(model.tok_embeddings, **options)
        fully_shard(model.lm_head, **options)
        if is_dsa:
            fully_shard(model.model.ple, **options)
    for module in (*model.layers, *model.mtp_layers):
        if capture_layout:
            _pack_uneven_linears(module, parallel_dims.get_mesh("fsdp").size())
        if is_dsa and isinstance(getattr(module, "ffn", None), MoE):
            _shard_moe_layer(module, parallel_dims, options)
        else:
            fully_shard(module, **options)
    fully_shard(model, **options)
    if is_dsa:
        if capture_layout:
            model.set_modules_to_forward_prefetch([model.layers[0]])
        else:
            model.set_modules_to_forward_prefetch([model.tok_embeddings, model.model.ple])
            model.model.ple.set_modules_to_forward_prefetch([model.layers[0]])
            model.layers[-1].set_modules_to_forward_prefetch([model.lm_head])
        for current, following in pairwise(model.layers):
            current.set_modules_to_forward_prefetch([following])
            following.set_modules_to_backward_prefetch([current])
    disable_fsdp_gradient_division(model)
    return model


def omni100t_v3_tiny(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _tiny_trainer(TinyGeometry(), flavor="v3_tiny", num_mtp_layers=num_mtp_layers)


def omni20t_tiny(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _tiny_trainer(Omni20TTinyGeometry(), flavor="20t_tiny", num_mtp_layers=num_mtp_layers)


def omni100t_dsa_tiny(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _tiny_trainer(Omni100TDsaGeometry(), flavor="dsa_tiny", num_mtp_layers=num_mtp_layers)


def omni100t_dsa(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _tiny_trainer(Omni100TDsaGeometry.reference(), flavor="dsa", num_mtp_layers=num_mtp_layers)


def omni100t_modelb(*, num_mtp_layers: int = 0) -> Trainer.Config:
    """A8 ModelB config using the accepted Omni100T DSA block tree.

    ModelB differs at the workload/config boundary only.  Keeping a named
    factory gives it a stable config entry while all block, Engram, DSA and
    FP8 adaptation code remains the already reviewed Omni implementation.
    """
    return _tiny_trainer(Omni100TDsaGeometry.reference(), flavor="dsa", num_mtp_layers=num_mtp_layers)


def _tiny_trainer(geometry: TinyGeometry, *, flavor: str, num_mtp_layers: int) -> Trainer.Config:
    if num_mtp_layers not in (0, 2):
        raise ValueError("Omni Tiny includes the reference model's two MTP heads")
    model = Omni100TTrainingModel.Config(geometry=geometry)
    return Trainer.Config(
        model_spec=ModelSpec(
            name="omni100t",
            flavor=flavor,
            model=model,
            parallelize_fn=_parallelize_omni,
            pipelining_fn=None,
            post_optimizer_build_fn=None,
            state_dict_adapter=None,
        ),
        loss=Omni100TLoss.Config(
            mtp_weight=model.geometry.mtp_loss_weight, closed_document=isinstance(geometry, Omni100TDsaGeometry)
        ),
        optimizer=default_adamw(lr=8e-4),
        parallelism=ParallelismConfig(context_parallel_load_balancer=None, spmd_backend="partial_dtensor"),
        training=TrainingConfig(
            local_batch_size=1,
            seq_len=32,
            steps=1,
            dtype="float32",
            mixed_precision_param="float32",
            mixed_precision_reduce="float32",
        ),
    )
