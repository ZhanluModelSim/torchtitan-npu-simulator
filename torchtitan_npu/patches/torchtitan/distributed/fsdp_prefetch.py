# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Pending upstream PR: none yet (FSDP2 forward/backward prefetch registration
# is ineffective without asynchronous unshards).

import functools
import logging

from torch.distributed.fsdp._fully_shard import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
    FSDPParamGroup,
    TrainingState,
)
from torchtitan.distributed.fsdp import (
    apply_fsdp_to_decoder as original_apply_fsdp_to_decoder,
)

logger = logging.getLogger(__name__)


@functools.wraps(FSDPParamGroup.unshard)
def forward_only_async_unshard(self, async_op: bool = False):
    # Asynchronous unshards are only sound for the forward pass: with EP>1
    # the forward relies on prefetched all-gathers overlapping the next
    # block's compute. The backward pass already overlaps reduce-scatter and
    # all-gather at 91-100% through its synchronous unshard event structure;
    # turning the backward asynchronous pins its collectives behind the
    # copy-out/reshard event frontiers instead (measured +1.93s backward span
    # at 10T scale), so the backward keeps synchronous unshards.
    if async_op and self._training_state is not TrainingState.FORWARD:
        async_op = False
    return self._unshard_impl(async_op)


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
        # forward prefetched all-gathers can actually overlap.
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

        if not hasattr(FSDPParamGroup, "_unshard_impl"):
            FSDPParamGroup._unshard_impl = FSDPParamGroup.unshard
            FSDPParamGroup.unshard = forward_only_async_unshard
        fsdp_root.apply_fsdp_to_decoder = (
            patched_apply_fsdp_to_decoder  # pyrefly: ignore [bad-assignment]
        )
    except ImportError:
        pass


apply()
