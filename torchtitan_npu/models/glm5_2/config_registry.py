# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from torchtitan_npu.models.deepseek_v3_2.mtp import DsaMTPLoss

from . import model_registry


def _training_loss(model: ModelSpec, *, num_mtp_layers: int) -> ChunkedLossWrapper.Config | DsaMTPLoss.Config:
    vocab_size = decoder_vocab_size(model)
    if num_mtp_layers:
        return DsaMTPLoss.Config(global_vocab_size=vocab_size)
    return ChunkedLossWrapper.Config(loss_fn=CrossEntropyLoss.Config(global_vocab_size=vocab_size))


def glm5_2_smoke(*, num_mtp_layers: int = 0) -> Trainer.Config:
    model = model_registry("smoke", num_mtp_layers=num_mtp_layers)
    return Trainer.Config(
        model_spec=model,
        parallelism=ParallelismConfig(context_parallel_load_balancer=None),
        loss=_training_loss(model, num_mtp_layers=num_mtp_layers),
        hf_assets_path="./tests/assets/deepseek_v3",
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4_test"),
        optimizer=default_adamw(lr=8e-4),
        training=TrainingConfig(local_batch_size=1, seq_len=64, steps=1, disable_cuda_graphs=True),
    )


def glm5_2_full(*, num_mtp_layers: int = 0) -> Trainer.Config:
    model = model_registry("full", num_mtp_layers=num_mtp_layers)
    return Trainer.Config(
        model_spec=model,
        parallelism=ParallelismConfig(context_parallel_load_balancer=None),
        loss=_training_loss(model, num_mtp_layers=num_mtp_layers),
        hf_assets_path="./assets/hf/GLM-5.2",
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4"),
        optimizer=default_adamw(lr=2.2e-4),
        activation_checkpoint=FullAC.Config(),
        training=TrainingConfig(local_batch_size=1, seq_len=4096, steps=10000, disable_cuda_graphs=True),
    )
