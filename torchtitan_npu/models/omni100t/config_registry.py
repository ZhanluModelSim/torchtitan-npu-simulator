# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTitan configuration for the Omni100T v3 Tiny text workload."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torchtitan.components.loss import BaseLoss
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import ParallelismConfig, TrainingConfig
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
        return loss, {}


def _single_rank(
    model,
    *,
    parallel_dims,
    training,
    parallelism,
    compile_config,
    ac_config,
    dump_folder,
):
    if parallel_dims.world_size != 1 or ac_config is not None or compile_config.enable:
        raise ValueError("Omni Tiny supports one rank with eager execution and no activation checkpointing")
    if training.global_batch_size not in {-1, training.local_batch_size}:
        raise ValueError("Omni Tiny currently supports one microbatch per step")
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
            parallelize_fn=_single_rank,
            pipelining_fn=None,
            post_optimizer_build_fn=None,
            state_dict_adapter=None,
        ),
        loss=Omni100TLoss.Config(mtp_weight=model.geometry.mtp_loss_weight),
        optimizer=default_adamw(lr=8e-4),
        parallelism=ParallelismConfig(context_parallel_load_balancer=None),
        training=TrainingConfig(local_batch_size=1, seq_len=32, steps=1, dtype="float32"),
    )
