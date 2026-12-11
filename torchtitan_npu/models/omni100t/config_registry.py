# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan configuration for the Omni100T v3 Tiny text workload."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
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

from .layers import Omni20TTinyGeometry, Omni100TDsaGeometry, TinyGeometry
from .model import Omni100TTrainingModel


class Omni100TLoss(BaseLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        mtp_weight: float

    def __init__(self, config: Config, *, compile_config=None) -> None:
        self.mtp_weight = config.mtp_weight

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
        targets = [labels[:, offset : offset + logits.shape[1]] for offset, logits in enumerate(auxiliary, start=1)]
        reduction = "mean" if global_valid_tokens is None else "sum"
        loss = F.cross_entropy(main.flatten(0, 1).float(), labels.flatten(), reduction=reduction)
        if global_valid_tokens is not None:
            loss = loss / global_valid_tokens

        if not auxiliary:
            return loss, {}
        if global_valid_tokens is None:
            counts = (1,) * len(auxiliary)
        else:
            counts_tensor = torch.stack([(target != IGNORE_INDEX).sum() for target in targets])
            # The only supported distributed layout is pure FSDP, so WORLD
            # is the data-parallel group. Combine all MTP counts in one sum.
            if dist.is_initialized() and dist.get_world_size() > 1:
                counts_tensor = dist_sum_tensor(counts_tensor, extra_pg=dist.group.WORLD)
            counts = counts_tensor.clamp_min(1).unbind()
        for logits, target, count in zip(auxiliary, targets, counts, strict=True):
            head_loss = F.cross_entropy(logits.flatten(0, 1).float(), target.flatten(), reduction=reduction)
            loss = loss + self.mtp_weight * (head_loss / count)
        return loss, {}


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
    if ac_config is not None or compile_config.enable:
        raise ValueError("Omni Tiny supports eager execution without activation checkpointing")
    if training.global_batch_size not in {-1, training.local_batch_size * parallel_dims.world_size}:
        raise ValueError("Omni Tiny currently supports one microbatch per step")
    if parallel_dims.world_size == 1:
        return model
    if not isinstance(model.config.geometry, Omni20TTinyGeometry) or parallel_dims.dp_shard != parallel_dims.world_size:
        raise ValueError("Omni20T Tiny multi-rank supports only pure FSDP")
    if any(degree != 1 for degree in (parallel_dims.tp, parallel_dims.cp, parallel_dims.ep, parallel_dims.pp)):
        raise ValueError("Omni20T Tiny multi-rank supports only pure FSDP")

    if parallel_dims.spmd_backend != "partial_dtensor":
        raise ValueError("Omni20T Tiny FSDP requires partial_dtensor")
    mesh = parallel_dims.get_mesh("fsdp")
    # Every rank must enter the same core-layer collectives, even when all
    # its local tokens have halted. The existing token mask preserves outputs.
    model.model.run_all_core_loops = True
    if training.mixed_precision_param != "float32":
        raise ValueError("Omni20T Tiny FSDP requires FP32 model compute")
    policy = MixedPrecisionPolicy(
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        cast_forward_inputs=False,
    )
    reshard = get_fsdp_reshard_after_forward_policy(parallelism.fsdp_reshard_after_forward, False)
    options = dict(mesh=mesh, mp_policy=policy, reshard_after_forward=reshard)
    # Independent units keep the reused embedding, head and core layers from
    # gathering all of the model's weights in a single operation.
    for module in (model.tok_embeddings, *model.layers, *model.mtp_layers, model.lm_head):
        fully_shard(module, **options)
    fully_shard(model, **options)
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
        loss=Omni100TLoss.Config(mtp_weight=model.geometry.mtp_loss_weight),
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
