# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
from operator import itemgetter
from typing import TYPE_CHECKING, cast

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import LRSchedulersContainer, default_adamw
from torchtitan.config import CompileConfig, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.trainer import Trainer

from . import model_registry
from .chat_dataset import Qwen4ChatDataLoader
from .loss import SupervisedChunkedLoss
from .tokenizer import CheckpointTokenizer

if TYPE_CHECKING:
    from .model import Qwen4Model


def qwen4_35b_a3b() -> Trainer.Config:
    model = model_registry("checkpoint")
    model_config = cast("Qwen4Model.Config", model.model)
    model_config.fused_experts = True

    files = os.environ.get("DATA_FILES")
    # Continue training the table for text pretraining and freeze it for chat SFT.
    model_config.train_ple_table = not files
    dataloader = (
        Qwen4ChatDataLoader.Config(
            dataset_path="json",
            load_dataset_kwargs={"data_files": files.split(","), "split": "train"},
            sample_processor=itemgetter("messages"),
        )
        if files
        else HuggingFaceTextDataLoader.Config(dataset="c4")
    )

    return Trainer.Config(
        model_spec=model,
        hf_assets_path="./assets/hf/Qwen4",
        tokenizer=CheckpointTokenizer.Config(),
        loss=SupervisedChunkedLoss.Config(num_chunks=8) if files else ChunkedLossWrapper.Config(num_chunks=32),
        optimizer=default_adamw(lr=1e-4, fused=True),
        lr_scheduler=LRSchedulersContainer.Config(),
        metrics=MetricsProcessor.Config(log_freq=1),
        training=TrainingConfig(local_batch_size=1, seq_len=2048, dtype="bfloat16", disable_cuda_graphs=True),
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=-1,
            context_parallel_load_balancer=None,
            spmd_backend="partial_dtensor",
        ),
        dataloader=dataloader,
        compile=CompileConfig(enable=False),
        activation_checkpoint=FullAC.Config(),
        checkpoint=CheckpointManager.Config(enable=True, initial_load_in_hf=True, interval=100),
    )
