# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Upstream-PR: https://github.com/pytorch/torchtitan/pull/6248

"""Backport the MTP gather schedule to TorchTitan 0.4.0's shared V3/V4 helper.

Remove once the pinned MTP decoder owns this schedule.
"""

from functools import wraps
from inspect import signature

import torchtitan.models.deepseek_v3.mtp
import torchtitan.models.deepseek_v4.model
from torchtitan.distributed.fsdp import get_fsdp_reshard_after_forward_policy

_original = torchtitan.models.deepseek_v3.mtp.apply_fsdp_to_mtp_decoder
_signature = signature(_original)


@wraps(_original)
def _apply_fsdp_to_mtp_decoder(*args, **kwargs) -> None:
    _original(*args, **kwargs)
    bound = _signature.bind(*args, **kwargs)
    bound.apply_defaults()
    options = bound.arguments
    model = options["model"]
    if not model.mtp_layers or model.tok_embeddings is None:
        return

    embedding = model.tok_embeddings
    layers = list(model.layers.values())
    explicit_prefetch = options["ep_degree"] > 1
    if explicit_prefetch:
        layers[-1].set_modules_to_forward_prefetch([embedding, model.mtp_layers[0]])
        if isinstance(model, torchtitan.models.deepseek_v3.mtp.MTPDecoder):
            # V3 runs norm before MTP. The head group is either already live
            # or complete for chunked loss, so the last MTP block must not gather it.
            model.mtp_layers[-1].set_modules_to_forward_prefetch([])
        if model.enable_weight_tying:
            # The shared embedding/norm/head state can re-enter forward for
            # each auxiliary head. Only the model root should prefetch layer 0.
            embedding.set_modules_to_forward_prefetch([])
            model.set_modules_to_forward_prefetch([embedding, layers[0]])

    def complete_head_forward(module, _, output):
        # Chunked loss runs lm_head outside forward. Finish the grouped unit
        # on norm's output so MTP gradients cannot trigger another gather.
        if model._skip_lm_head:
            state = module._get_fsdp_state()
            if state._modules_to_run_forward:
                output = state._post_forward(module, None, output)
                state._modules_to_run_forward.clear()
        return output

    if model.norm is not None and model.lm_head is not None:
        model.norm.register_forward_hook(complete_head_forward)
    if model.enable_weight_tying or not get_fsdp_reshard_after_forward_policy(
        options["reshard_after_forward_policy"], options["pp_enabled"]
    ):
        return

    # All MTP depths share one gather and must not prefetch layer 0 again.
    forward_prefetch = [layers[0]] if explicit_prefetch else []

    def keep_unsharded(*_) -> None:
        embedding.set_reshard_after_forward(False)
        embedding.set_modules_to_forward_prefetch([])

    def reshard(*_) -> None:
        embedding.reshard()
        embedding.set_reshard_after_forward(True)
        embedding.set_modules_to_forward_prefetch(forward_prefetch)

    layers[-1].register_forward_hook(keep_unsharded)
    model.mtp_layers[-1].register_forward_hook(reshard)


def apply() -> None:
    torchtitan.models.deepseek_v3.mtp.apply_fsdp_to_mtp_decoder = _apply_fsdp_to_mtp_decoder
    # V4 captures the helper at import time.
    torchtitan.models.deepseek_v4.model.apply_fsdp_to_mtp_decoder = _apply_fsdp_to_mtp_decoder


apply()
