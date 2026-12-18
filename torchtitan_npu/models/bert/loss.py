# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""BERT pre-training and sequence-classification losses."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torchtitan.components.loss import BaseLoss


def _sequence_classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.shape[0]:
        raise ValueError("Sequence classification expects logits [batch, classes] and labels [batch]")
    return F.cross_entropy(logits.float(), labels, reduction="sum", ignore_index=-100)


def _masked_language_model_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute summed cross entropy over masked token targets."""
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("MLM expects logits [batch, sequence, vocab] and labels [batch, sequence]")
    return F.cross_entropy(
        logits.float().flatten(0, 1),
        labels.flatten(),
        reduction="sum",
        ignore_index=-100,
    )


def _next_sentence_prediction_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute summed cross entropy over the binary NSP targets."""
    if logits.ndim != 2 or logits.shape[1] != 2 or labels.ndim != 1 or logits.shape[0] != labels.shape[0]:
        raise ValueError("NSP expects logits [batch, 2] and labels [batch]")
    return F.cross_entropy(logits.float(), labels, reduction="sum", ignore_index=-100)


def bert_pretraining_loss_components(
    predictions: tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
    labels: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *separate_labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return local MLM/NSP sums and counts for packed or separate labels."""
    if isinstance(predictions, tuple):
        if len(predictions) != 2 or separate_labels:
            raise ValueError("BERT pre-training expects (mlm_logits, nsp_logits)")
        mlm_logits, nsp_logits = predictions
        if mlm_logits.ndim != 3 or nsp_logits.ndim != 2:
            raise ValueError("BERT pre-training expects MLM [batch, sequence, vocab] and NSP [batch, 2] logits")
        if isinstance(labels, tuple):
            if len(labels) != 2:
                raise ValueError("BERT pre-training labels must contain MLM and NSP targets")
            mlm_labels, nsp_labels = labels
        else:
            if labels.ndim != 2:
                raise ValueError("Packed BERT pre-training labels must have shape [batch, sequence+1]")
            if mlm_logits.shape[0] != labels.shape[0] or labels.shape[1] != mlm_logits.shape[1] + 1:
                raise ValueError("BERT pre-training labels must contain one NSP target after the MLM sequence")
            mlm_labels = labels[:, :-1]
            nsp_labels = labels[:, -1]
    else:
        if len(separate_labels) != 2:
            raise ValueError("Separate BERT pre-training calls require MLM and NSP labels")
        mlm_logits, nsp_logits = predictions, labels
        mlm_labels, nsp_labels = separate_labels
    return (
        _masked_language_model_loss(mlm_logits, mlm_labels),
        _next_sentence_prediction_loss(nsp_logits, nsp_labels),  # pyrefly: ignore [bad-argument-type]
        (mlm_labels != -100).sum(),
        (nsp_labels != -100).sum(),
    )


# Matches Google's get_masked_lm_output denominator, including an empty mask.
MLM_DENOMINATOR_EPS = 1e-5


def bert_pretraining_loss(
    predictions: tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
    labels: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *separate_labels: torch.Tensor,
) -> torch.Tensor:
    """Compute the reference BERT objective for a standalone batch."""
    mlm_sum, nsp_sum, mlm_count, nsp_count = bert_pretraining_loss_components(predictions, labels, *separate_labels)
    return mlm_sum / (mlm_count + MLM_DENOMINATOR_EPS) + nsp_sum / nsp_count.clamp_min(1)


class BertClassificationLoss(BaseLoss):
    """Normalize by the Trainer's valid-label count, rather than sequence length."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        pass

    def __init__(self, config: Config):
        self.fn = _sequence_classification_loss  # pyrefly: ignore [bad-assignment]


class BertPreTrainingLoss(BaseLoss):
    """Scale each microbatch by the target counts for the full optimizer step."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        pass

    def __init__(self, config: Config):
        self.record_local_losses = None
        self.fn = bert_pretraining_loss  # pyrefly: ignore [bad-assignment]

    def __call__(self, predictions, labels, global_loss_token_counts=None, **kwargs):
        if global_loss_token_counts is None:
            return self.fn(predictions, labels), {}

        mlm_count, nsp_count = global_loss_token_counts.unbind()
        mlm_sum = _masked_language_model_loss(predictions[0], labels[:, :-1])
        nsp_sum = _next_sentence_prediction_loss(predictions[1], labels[:, -1])
        if self.record_local_losses is not None:
            self.record_local_losses(mlm_sum.detach(), nsp_sum.detach(), labels)
        return mlm_sum / (mlm_count + MLM_DENOMINATOR_EPS) + nsp_sum / nsp_count.clamp_min(1), {}
