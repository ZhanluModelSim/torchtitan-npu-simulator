# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import LRSchedulersContainer, default_adamw
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from . import model_registry
from .mtp import DsaMTPLoss


def deepseek_v3_2_debugmodel() -> Trainer.Config:
    model_spec = model_registry("debugmodel")
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/deepseek_v3",
        metrics=MetricsProcessor.Config(log_freq=1),
        model_spec=model_spec,
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4_test"),
        optimizer=default_adamw(lr=8e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            local_batch_size=4,
            seq_len=2048,
            steps=10,
        ),
        parallelism=ParallelismConfig(
            expert_parallel_degree=1,
            context_parallel_load_balancer=None,
        ),
        checkpoint=CheckpointManager.Config(
            interval=10,
            last_save_model_only=False,
        ),
        activation_checkpoint=FullAC.Config(),
    )


def _training_loss(model_spec: ModelSpec, *, num_mtp_layers: int) -> ChunkedLossWrapper.Config | DsaMTPLoss.Config:
    vocab_size = decoder_vocab_size(model_spec)
    if num_mtp_layers:
        return DsaMTPLoss.Config(global_vocab_size=vocab_size)
    return ChunkedLossWrapper.Config(loss_fn=CrossEntropyLoss.Config(global_vocab_size=vocab_size))


def deepseek_v3_2_671b(*, num_mtp_layers: int = 0) -> Trainer.Config:
    model_spec = model_registry("671b", num_mtp_layers=num_mtp_layers)
    return Trainer.Config(
        loss=_training_loss(model_spec, num_mtp_layers=num_mtp_layers),
        hf_assets_path="./assets/hf/DeepSeek-V3.2",
        model_spec=model_spec,
        parallelism=ParallelismConfig(context_parallel_load_balancer=None),
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4"),
        optimizer=default_adamw(lr=2.2e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2000,
            decay_ratio=0.8,
            decay_type="cosine",
            min_lr_factor=0.1,
        ),
        training=TrainingConfig(
            local_batch_size=1,
            seq_len=4096,
            steps=10000,
            disable_cuda_graphs=True,
        ),
        checkpoint=CheckpointManager.Config(interval=500),
        activation_checkpoint=FullAC.Config(),
    )


def deepseek_v3_2_smoke(*, num_mtp_layers: int = 0) -> Trainer.Config:
    model_spec = model_registry("smoke", num_mtp_layers=num_mtp_layers)
    return Trainer.Config(
        loss=_training_loss(model_spec, num_mtp_layers=num_mtp_layers),
        hf_assets_path="./tests/assets/deepseek_v3",
        metrics=MetricsProcessor.Config(log_freq=1),
        model_spec=model_spec,
        parallelism=ParallelismConfig(context_parallel_load_balancer=None),
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4_test"),
        optimizer=default_adamw(lr=8e-4),
        training=TrainingConfig(
            local_batch_size=1,
            seq_len=64,
            steps=1,
            disable_cuda_graphs=True,
        ),
    )
