# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SQuAD validation with Exact Match and token-level F1 metrics."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from functools import cached_property

import torch
import torch.distributed as dist
from torchtitan.components.validator import BaseValidator, Validator

from .dataloader import BertQuestionAnsweringDataLoader
from .squad import squad_score_totals

logger = logging.getLogger(__name__)


class BertValidator(BaseValidator):
    @dataclass(kw_only=True, slots=True)
    class Config(Validator.Config):
        dataloader: BertQuestionAnsweringDataLoader.Config = field(  # pyrefly: ignore[bad-override]
            default_factory=lambda: BertQuestionAnsweringDataLoader.Config(
                infinite=False, shuffle=False, drop_last=False, include_metadata=True
            )
        )

    config: Config  # pyrefly: ignore[bad-override]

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


class BertQuestionAnsweringValidator(BertValidator):
    """Official-style SQuAD EM/F1 validation over all context windows."""

    @dataclass(kw_only=True, slots=True)
    class Config(BertValidator.Config):
        dataloader: BertQuestionAnsweringDataLoader.Config = field(  # pyrefly: ignore[bad-override]
            default_factory=lambda: BertQuestionAnsweringDataLoader.Config(
                infinite=False,
                shuffle=False,
                drop_last=False,
                include_metadata=True,
            )
        )
        n_best_size: int = 20
        null_score_diff_threshold: float = 0.0

        def __post_init__(self):
            BertValidator.Config.__post_init__(self)
            if self.n_best_size <= 0:
                raise ValueError("SQuAD n_best_size must be positive")

    config: Config  # pyrefly: ignore[bad-override]

    @cached_property
    def loader(self):
        return replace(
            self.config.dataloader,
            infinite=False,
            shuffle=False,
            drop_last=False,
            include_metadata=True,
        ).build(
            dp_world_size=self.dp_world_size,
            dp_rank=self.dp_rank,
            tokenizer=self.tokenizer,
            seq_len=self.seq_len,
            local_batch_size=self.local_batch_size,
            training=False,
        )

    def _predictions(self, model, device, loss_stats):
        for inputs, labels in self.loader.validation_batches(self.config.steps):
            self.metrics_processor.ntokens_since_last_log += inputs["input"].numel()
            feature_ids = inputs.pop("qa_feature_id").tolist()
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = labels.to(device)
            with self.parallelism_context.activate_spmd():
                logits = model(inputs.pop("input"), **inputs)
                batch_loss, _ = self.loss_fn(logits, labels)
            loss_stats[0].add_(batch_loss)
            loss_stats[1].add_((labels[:, 0] != -100).sum())
            starts, ends = (values.float().cpu().tolist() for values in logits)
            for index, start, end in zip(feature_ids, starts, ends, strict=True):
                if index >= 0:
                    yield self.loader.features[index], start, end

    @torch.no_grad()
    def validate(self, model_parts, step: int) -> None:
        (model,) = model_parts
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        try:
            metrics = self.metrics_processor
            metrics.reset()
            loader = self.loader
            loss_stats = torch.zeros(2, dtype=torch.float32, device=device)
            exact, f1, example_count, feature_count = squad_score_totals(
                loader.examples,
                self._predictions(model, device, loss_stats),
                version_2=loader.version_2_with_negative,
                n_best_size=self.config.n_best_size,
                max_answer_length=self.config.dataloader.max_answer_length,
                null_score_diff_threshold=self.config.null_score_diff_threshold,
            )
            totals = torch.tensor([exact, f1, example_count, feature_count], dtype=torch.float32, device=device)
            totals = torch.cat((loss_stats, totals))
            if self.parallelism_context.dp_enabled:
                group = self.parallelism_context.get_mesh("dp").get_group()
                dist.all_reduce(totals, group=group)
            loss_total, labeled_features, exact, f1, n_examples, n_features = totals.tolist()
            example_count, feature_count = int(n_examples), int(n_features)
            if not example_count or not feature_count:
                raise ValueError("SQuAD validation contains no features")
            exact_match = 100 * exact / example_count
            f1 = 100 * f1 / example_count
            loss = loss_total / (2 * labeled_features) if labeled_features else float("nan")
            extra_metrics = {
                "validation_metrics/examples": example_count,
                "validation_metrics/features": feature_count,
                "validation_metrics/labeled_features": int(labeled_features),
                "validation_metrics/exact_match": exact_match,
                "validation_metrics/f1": f1,
            }
            self.metrics_processor.log_validation(loss=loss, step=step, extra_metrics=extra_metrics)
            logger.info(
                "SQuAD validation: step=%d exact_match=%.4f f1=%.4f examples=%d loss=%.6f",
                step,
                exact_match,
                f1,
                example_count,
                loss,
            )
        finally:
            model.train(was_training)
