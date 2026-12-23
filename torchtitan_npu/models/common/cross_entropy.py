# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-entropy with a local fusion limit for the NPU compiler."""

from dataclasses import dataclass
from inspect import unwrap

from torchtitan.components.loss import CrossEntropyLoss, cross_entropy_loss
from torchtitan.distributed.local_compile import local_compile

# Bind the underlying function so the upstream "loss" switch cannot compile this path a second time.
_fusion_limited_ce = local_compile(
    "fusion_limited_cross_entropy", batch_invariant=False, options={"max_fusion_size": 1}
)(unwrap(cross_entropy_loss))


class FusionLimitedCrossEntropyLoss(CrossEntropyLoss):
    """Compile only the chunk's cross-entropy without changing the upstream loss region."""

    @dataclass(kw_only=True, slots=True)
    class Config(CrossEntropyLoss.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        self.fn = _fusion_limited_ce
