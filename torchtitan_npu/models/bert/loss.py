# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SQuAD extractive question-answering loss for BERT."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torchtitan.components.loss import BaseLoss


def _question_answering_loss(logits: tuple[torch.Tensor, torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
    if (
        not isinstance(logits, tuple)
        or len(logits) != 2
        or logits[0].ndim != 2
        or logits[1].shape != logits[0].shape
        or labels.ndim != 2
        or labels.shape != (logits[0].shape[0], 2)
    ):
        raise ValueError("SQuAD expects start/end logits [batch, sequence] and labels [batch, 2]")
    start_loss = F.cross_entropy(logits[0].float(), labels[:, 0], reduction="sum", ignore_index=-100)
    end_loss = F.cross_entropy(logits[1].float(), labels[:, 1], reduction="sum", ignore_index=-100)
    return start_loss + end_loss


class BertQuestionAnsweringLoss(BaseLoss):
    """Sum start and end cross-entropies for one SQuAD feature per row."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        pass

    def __init__(self, config: Config):
        self.fn = _question_answering_loss  # pyrefly: ignore [bad-assignment]
