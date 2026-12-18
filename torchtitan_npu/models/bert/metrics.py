# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Per-rank pretraining loss for TorchTitan's global maximum metric."""

from dataclasses import dataclass

import torch
from torchtitan.distributed.utils import dist_max
from torchtitan.observability.metrics import MetricsProcessor

from .loss import MLM_DENOMINATOR_EPS, BertPreTrainingLoss


class BertPretrainingMetrics(MetricsProcessor):
    @dataclass(kw_only=True, slots=True)
    class Config(MetricsProcessor.Config):
        pass

    loss_fn: BertPreTrainingLoss
    _local_totals: tuple[torch.Tensor, torch.Tensor] | None = None

    def should_log(self, step: int) -> bool:
        should_log = super().should_log(step)
        self._local_totals = None
        self.loss_fn.record_local_losses = self._record if should_log and self.parallelism_context.dp_enabled else None
        return should_log

    def _record(self, mlm_sum: torch.Tensor, nsp_sum: torch.Tensor, labels: torch.Tensor) -> None:
        sums = torch.stack((mlm_sum, nsp_sum))
        counts = torch.stack(((labels[:, :-1] != -100).sum(), (labels[:, -1] != -100).sum()))
        if self._local_totals is None:
            self._local_totals = sums, counts
        else:
            local_sums, local_counts = self._local_totals
            local_sums.add_(sums)
            local_counts.add_(counts)

    def log(self, step, global_avg_loss, global_max_loss, grad_norm, extra_metrics=None):
        self.loss_fn.record_local_losses = None
        if self._local_totals is not None:
            sums, counts = self._local_totals
            mlm_sum, nsp_sum = sums.unbind()
            mlm_count, nsp_count = counts.unbind()
            # BERT has separate MLM and NSP denominators. The upstream trainer
            # rescales the joint objective using only the MLM token count.
            local_mean = mlm_sum / (mlm_count + MLM_DENOMINATOR_EPS) + nsp_sum / nsp_count.clamp_min(1)
            global_max_loss = dist_max(
                local_mean,  # pyrefly: ignore [bad-argument-type]
                self.parallelism_context.get_optional_mesh("loss"),
            )
        return super().log(step, global_avg_loss, global_max_loss, grad_norm, extra_metrics=extra_metrics)
