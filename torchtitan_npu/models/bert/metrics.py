# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""SQuAD training metrics for partially padded data-parallel batches."""

import math
from dataclasses import dataclass

from torchtitan.distributed import utils as dist_utils
from torchtitan.observability.metrics import MetricsProcessor


class BertQAMetricsProcessor(MetricsProcessor):
    @dataclass(kw_only=True, slots=True)
    class Config(MetricsProcessor.Config):
        pass

    def track_training_batches(self, engine, batches):
        self.engine = engine
        self.local_positions = 0
        self.global_positions = 0
        self.has_padding = False
        dp_size = self.parallelism_context.get_mesh("dp").size()
        for batch in batches:
            self.local_positions += int(batch.loss_token_counts)
            # Each real training row has two labels, including [CLS] pairs. global_rows excludes padding.
            self.global_positions += 2 * batch.global_rows
            self.has_padding |= batch.global_rows < dp_size * batch.labels.shape[0]
            yield batch

    def log(self, step, global_avg_loss, global_max_loss, grad_norm, extra_metrics=None):
        # TorchTitan 0.4 divides by the local label count before its MAX
        # reduction. All ranks see the same global batch size, so they take
        # the same collective even on backends with different MAX/NaN rules.
        if self.parallelism_context.dp_enabled and self.has_padding and math.isfinite(global_avg_loss):
            mesh = self.parallelism_context.get_mesh("dp")
            loss = self.engine.loss.detach()
            local_mean = (
                loss * self.global_positions / self.local_positions
                if self.local_positions
                else loss.new_tensor(-math.inf)
            )
            global_max_loss = dist_utils.dist_max(local_mean, mesh)
        super().log(step, global_avg_loss, global_max_loss, grad_norm, extra_metrics)
