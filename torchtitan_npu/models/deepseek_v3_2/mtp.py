# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-step MTP labels that have already been shifted and sharded for CP."""

from dataclasses import dataclass
from typing import NamedTuple

import spmd_types as spmd
import torch
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.models.deepseek_v3.mtp import MTPLoss, roll_mtp_sequence


class DsaMTPBatch(NamedTuple):
    tokens: torch.Tensor
    valid: torch.Tensor
    labels: torch.Tensor


def prepare_mtp_batch(tokens: torch.Tensor, labels: torch.Tensor, positions: torch.Tensor) -> DsaMTPBatch:
    shifted_tokens = roll_mtp_sequence(tokens, shift=1, fill_value=0, positions=positions, return_valid_mask=True)
    shifted_labels = roll_mtp_sequence(labels, shift=1, fill_value=IGNORE_INDEX, positions=positions)
    assert isinstance(shifted_tokens, tuple) and isinstance(shifted_labels, torch.Tensor)
    return DsaMTPBatch(*shifted_tokens, shifted_labels)


class DsaMTPOutput(list[torch.Tensor]):
    def __init__(self, main: torch.Tensor, mtp: torch.Tensor, labels: torch.Tensor) -> None:
        super().__init__((main, mtp))
        self.mtp_labels = labels


class DsaMTPLoss(MTPLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(MTPLoss.Config):
        pass

    def __call__(self, pred, labels, global_valid_tokens=None, **kwargs):
        if not isinstance(pred, DsaMTPOutput):
            return super().__call__(pred, labels, global_valid_tokens, **kwargs)
        main_loss = self.fn(pred[0], labels, global_vocab_size=self.global_vocab_size)
        mtp_loss = self.fn(pred[1], pred.mtp_labels, global_vocab_size=self.global_vocab_size)
        with spmd.no_typecheck():
            loss = main_loss + self.mtp_scale * mtp_loss
            if global_valid_tokens is not None:
                loss = loss / global_valid_tokens
        return loss, {}
