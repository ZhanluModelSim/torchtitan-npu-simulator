# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""BERT validation with identical iteration counts on all ranks."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from itertools import islice

import torch
import torch.distributed as dist
from torchtitan.components.validator import BaseValidator, Validator

from .dataloader import BertClassificationDataLoader, BertPretrainingDataLoader
from .loss import MLM_DENOMINATOR_EPS, bert_pretraining_loss_components

logger = logging.getLogger(__name__)


class BertValidator(BaseValidator):
    @dataclass(kw_only=True, slots=True)
    class Config(Validator.Config):
        dataloader: BertClassificationDataLoader.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=lambda: BertClassificationDataLoader.Config(
                infinite=False,
                shuffle=False,
                drop_last=False,
            )
        )

    config: BertValidator.Config  # pyrefly: ignore [bad-override]

    def __init__(
        self,
        config,
        *,
        dp_world_size,
        dp_rank,
        tokenizer,
        seq_len,
        num_tokens_per_microbatch,
        parallelism_context,
        loss_fn,
        metrics_processor,
        **kwargs,
    ):
        super().__init__(config)
        self.dp_world_size = dp_world_size
        self.dp_rank = dp_rank
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.local_batch_size = num_tokens_per_microbatch // seq_len
        self.parallelism_context = parallelism_context
        self.loss_fn = loss_fn
        self.metrics_processor = metrics_processor

    def should_validate(self, step):
        return step % self.config.freq == 0

    @torch.no_grad()
    def validate(self, model_parts, step: int) -> None:
        (model,) = model_parts
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        try:
            metrics = self.metrics_processor
            metrics.reset()
            loader = replace(self.config.dataloader, infinite=False, shuffle=False, drop_last=False).build(
                dp_world_size=self.dp_world_size,
                dp_rank=self.dp_rank,
                tokenizer=self.tokenizer,
                seq_len=self.seq_len,
                local_batch_size=self.local_batch_size,
            )
            pretraining = isinstance(self.config.dataloader, BertPretrainingDataLoader.Config)
            loss_sums = torch.zeros(2 if pretraining else 1, dtype=torch.float32, device=device)
            counts = torch.zeros(2, dtype=torch.int64, device=device)
            batches = loader if self.config.steps == -1 else islice(loader, self.config.steps)
            for inputs, labels in batches:
                metrics.ntokens_since_last_log += inputs["input"].numel()
                inputs = {key: value.to(device) for key, value in inputs.items()}
                labels = labels.to(device)
                with self.parallelism_context.activate_spmd():
                    logits = model(inputs.pop("input"), **inputs)
                    if pretraining:
                        mlm_sum, nsp_sum, mlm_count, nsp_count = bert_pretraining_loss_components(logits, labels)
                        loss_sums += torch.stack((mlm_sum, nsp_sum))
                        counts += torch.stack((mlm_count, nsp_count))
                    else:
                        loss_sum, _ = self.loss_fn(logits, labels)
                        valid = labels != -100
                        correct = ((logits.argmax(-1) == labels) & valid).sum()
                        loss_sums[0] += loss_sum
                        counts += torch.stack((correct, valid.sum()))
            if self.parallelism_context.dp_enabled:
                group = self.parallelism_context.get_mesh("dp").get_group()
                dist.all_reduce(loss_sums, group=group)
                dist.all_reduce(counts, group=group)
            if pretraining:
                mlm_sum, nsp_sum = loss_sums.tolist()
                mlm_count, nsp_count = counts.tolist()
                if nsp_count == 0:
                    raise ValueError("BERT pre-training validation requires labeled sentence pairs")
                loss = mlm_sum / (mlm_count + MLM_DENOMINATOR_EPS) + nsp_sum / nsp_count
                extra_metrics = {
                    "validation_metrics/examples": nsp_count,
                    "validation_metrics/masked_tokens": mlm_count,
                    "validation_metrics/mlm_loss": mlm_sum / (mlm_count + MLM_DENOMINATOR_EPS),
                    "validation_metrics/nsp_loss": nsp_sum / nsp_count,
                }
                self.metrics_processor.log_validation(loss=loss, step=step, extra_metrics=extra_metrics)
                logger.info(
                    "BERT pre-training validation: loss=%.6f mlm_loss=%.6f nsp_loss=%.6f labels=%d",
                    loss,
                    mlm_sum / (mlm_count + MLM_DENOMINATOR_EPS),
                    nsp_sum / nsp_count,
                    int(mlm_count + nsp_count),
                )
            else:
                (loss_sum,) = loss_sums.tolist()
                correct, count = counts.tolist()
                if count == 0:
                    raise ValueError("BERT validation contains no labeled examples")
                extra_metrics = {
                    "validation_metrics/examples": count,
                    "validation_metrics/accuracy": correct / count,
                }
                self.metrics_processor.log_validation(loss=loss_sum / count, step=step, extra_metrics=extra_metrics)
                logger.info(
                    "BERT validation: step=%d accuracy=%.6f correct=%d examples=%d loss=%.6f",
                    step,
                    correct / count,
                    int(correct),
                    int(count),
                    loss_sum / count,
                )
        finally:
            model.train(was_training)


class BertPretrainingValidator(BertValidator):
    """Validation config for MLM+NSP batches."""

    @dataclass(kw_only=True, slots=True)
    class Config(BertValidator.Config):
        dataloader: BertPretrainingDataLoader.Config = field(  # pyrefly: ignore [bad-override]
            default_factory=lambda: BertPretrainingDataLoader.Config(
                infinite=False,
                shuffle=False,
                drop_last=False,
            )
        )
