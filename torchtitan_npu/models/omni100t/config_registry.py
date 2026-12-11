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
from torchtitan.components.loss import BaseLoss
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import TORCH_DTYPE_MAP, ParallelismConfig, TrainingConfig
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    get_fsdp_reshard_after_forward_policy,
)
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from .layers import Omni20TTinyGeometry, TinyGeometry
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
        global_valid_tokens=None,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        main, *auxiliary = pred
        loss = F.cross_entropy(main.flatten(0, 1).float(), labels.flatten())
        # TorchTitan supplies next-token labels. An MTP head at depth k
        # predicts k positions further ahead, without crossing the sequence end.
        for offset, logits in enumerate(auxiliary, start=1):
            target = labels[:, offset : offset + logits.shape[1]]
            loss = loss + self.mtp_weight * F.cross_entropy(logits.flatten(0, 1).float(), target.flatten())
        # Each rank sees the same number of valid targets per head in the
        # unpacked Tiny workload. Trainer sums these local contributions.
        if dist.is_initialized() and dist.get_world_size() > 1:
            loss = loss / dist.get_world_size()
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
