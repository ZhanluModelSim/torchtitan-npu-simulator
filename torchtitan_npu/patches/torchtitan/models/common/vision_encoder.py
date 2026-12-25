# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Upstream PR: pending publication of the NPU-safe common vision mask fix.

"""Build shared vision block masks eagerly on the NPU stack.

The pinned upstream revision wraps ``create_block_mask`` in ``torch.compile``.
On CANN that compiled mask builder fails in eager runs while the eager builder
works. Keep only mask creation eager; model-body compilation is unaffected.
"""

from __future__ import annotations

import torchtitan.models.common.vision_encoder
from torch.nn.attention.flex_attention import create_block_mask

_ORIGINAL_MASK_BUILDER = torchtitan.models.common.vision_encoder.compiled_create_block_mask
# Canonical attribute names that opt a mask closure into the bounded dense-SDPA
# fallback. ``extensions/torchtitan/eager_flex.py`` imports these names, so the
# patch layer is their single definition.
DENSE_SDPA_OPT_IN_ATTR = "_torchtitan_npu_dense_sdpa"
DENSE_SDPA_CACHE_ATTR = "_torchtitan_npu_dense_mask_cache"


def _mark_dense_sdpa_mask_mod(mask_mod):
    """Opt one mask closure into the extension's bounded dense-SDPA fallback."""
    setattr(mask_mod, DENSE_SDPA_OPT_IN_ATTR, True)
    setattr(mask_mod, DENSE_SDPA_CACHE_ATTR, {})
    return mask_mod


def eager_create_block_mask(mask_mod, *args, **kwargs):
    """Use the upstream block-mask implementation without Inductor workers."""
    _mark_dense_sdpa_mask_mod(mask_mod)
    kwargs["_compile"] = False
    return create_block_mask(mask_mod, *args, **kwargs)


def apply() -> None:
    """Install the eager mask builder once, rejecting an unknown upstream API."""
    mask_builder = torchtitan.models.common.vision_encoder.compiled_create_block_mask
    if mask_builder not in (eager_create_block_mask, _ORIGINAL_MASK_BUILDER):
        raise RuntimeError("Unsupported upstream vision mask builder")
    if mask_builder is _ORIGINAL_MASK_BUILDER:
        torchtitan.models.common.vision_encoder.compiled_create_block_mask = eager_create_block_mask


apply()

__all__ = [
    "DENSE_SDPA_CACHE_ATTR",
    "DENSE_SDPA_OPT_IN_ATTR",
    "apply",
    "eager_create_block_mask",
]
