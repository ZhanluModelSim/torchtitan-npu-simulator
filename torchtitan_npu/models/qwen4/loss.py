# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

from torch.distributed.tensor import DTensor
from torch.nn import functional as F
from torchtitan.components.loss import IGNORE_INDEX, ChunkedLossWrapper, CrossEntropyLoss


class SupervisedChunkedLoss(ChunkedLossWrapper):
    """Project only supervised chat tokens before computing chunked cross entropy."""

    @dataclass(kw_only=True, slots=True)
    class Config(ChunkedLossWrapper.Config):
        pass

    def __call__(self, pred, labels, global_valid_tokens=None, **loss_inputs):
        if type(self.loss_fn) is not CrossEntropyLoss or any(
            isinstance(tensor, DTensor) for tensor in (pred, labels, global_valid_tokens)
        ):
            return super().__call__(pred, labels, global_valid_tokens, **loss_inputs)

        flat_labels = labels.flatten()
        supervised = flat_labels.ne(IGNORE_INDEX).nonzero(as_tuple=True)[0]
        count = supervised.numel()
        if count == flat_labels.numel() and labels.size(1) % self.num_chunks == 0:
            return super().__call__(pred, labels, global_valid_tokens, **loss_inputs)

        # Every FSDP rank runs the same number of head chunks, including ranks
        # without supervised tokens. Padding contributes zero loss and gradient.
        padded_size = max(1, (count + self.num_chunks - 1) // self.num_chunks) * self.num_chunks
        pad = padded_size - count
        hidden = pred.flatten(0, 1).index_select(0, supervised)
        targets = flat_labels.index_select(0, supervised)
        hidden = F.pad(hidden, (0, 0, 0, pad)).unsqueeze(0)
        targets = F.pad(targets, (0, pad), value=IGNORE_INDEX).unsqueeze(0)
        # CrossEntropyLoss consumes the labels and global count only.
        return super().__call__(hidden, targets, global_valid_tokens)
