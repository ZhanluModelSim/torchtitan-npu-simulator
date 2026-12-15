# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Pending upstream PR: none yet (FSDP2 forward/backward prefetch registration
# is ineffective without asynchronous unshards).

import functools
import logging

from torch.distributed.fsdp._fully_shard import FSDPModule
from torchtitan.distributed.fsdp import (
    apply_fsdp_to_decoder as original_apply_fsdp_to_decoder,
)

logger = logging.getLogger(__name__)


@functools.wraps(original_apply_fsdp_to_decoder)
def patched_apply_fsdp_to_decoder(model, dp_mesh, *args, ep_degree: int = 1, **kwargs):
    result = original_apply_fsdp_to_decoder(
        model, dp_mesh, *args, ep_degree=ep_degree, **kwargs
    )
    if ep_degree > 1:
        # The EP>1 branch registers explicit forward/backward prefetching, but
        # FSDP2 defaults to synchronous unshards (unshard_async_op=False). A
        # synchronous unshard pins the prefetched all-gather to the compute
        # stream's current event, so the forward runs with every all-gather
        # serialized against the previous block's compute and the prefetch
        # never overlaps anything. Turn on asynchronous unshards so the
        # prefetched all-gathers can actually overlap.
        enabled = 0
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module._set_unshard_async_op(True)
                enabled += 1
        logger.info("Enabled async FSDP unshards on %d modules (EP=%d)", enabled, ep_degree)
    return result


def apply():
    try:
        import torchtitan.distributed.fsdp as fsdp_root

        fsdp_root.apply_fsdp_to_decoder = (
            patched_apply_fsdp_to_decoder  # pyrefly: ignore [bad-assignment]
        )
    except ImportError:
        pass


apply()
