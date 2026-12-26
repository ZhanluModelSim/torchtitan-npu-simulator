# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Upstream-PR: https://github.com/pytorch/torchtitan/pull/6992

"""Add the vision attention metadata builder hook to the inner attention configs.

``InnerAttention.Config.build_vision_attention_metadata`` is the vision
counterpart of ``build_attention_metadata``: the vision encoder asks the
configured inner attention for the metadata it consumes, so an override of
``inner_attention`` can supply its own layout (e.g. per-image cu_seqlens for a
vendor kernel). The base config raises: vision always needs the segment
boundaries. The FlexInnerAttention implementation builds the block-diagonal
mask.

Upstream #6992 implements the hook on
``DeterministicVarlenInnerAttention.Config``; the pinned TorchTitan 0.4.0 uses
``FlexInnerAttention`` for vision attention, so the implementation is
registered there instead. Remove this patch and its import in
``patches/torchtitan/__init__.py`` once the pinned dependency contains the
upstream hook.
"""

from __future__ import annotations

import spmd_types as spmd
import torchtitan.models.common.attention.attention
import torchtitan.models.common.vision_encoder


def _build_vision_attention_metadata(self, segment_lengths, *, max_segment_length):
    raise ValueError(
        f"{type(self).__qualname__} cannot be used as a vision inner "
        "attention: it does not implement build_vision_attention_metadata."
    )


def _flex_build_vision_attention_metadata(self, segment_lengths, *, max_segment_length):
    del max_segment_length
    with spmd.no_typecheck():
        total_tokens = int(segment_lengths.sum())
        return torchtitan.models.common.vision_encoder.create_block_diagonal_mask(
            segment_lengths, total_tokens, segment_lengths.device
        )


def apply() -> None:
    """Install the vision metadata builder on the pinned TorchTitan 0.4.0 configs."""
    if (
        "build_vision_attention_metadata"
        in torchtitan.models.common.attention.attention.FlexInnerAttention.Config.__dict__
    ):
        return
    if (
        "build_vision_attention_metadata"
        not in torchtitan.models.common.attention.attention.InnerAttention.Config.__dict__
    ):
        (
            torchtitan.models.common.attention.attention.InnerAttention.Config
        ).build_vision_attention_metadata = _build_vision_attention_metadata  # pyrefly: ignore [read-only]
    (
        torchtitan.models.common.attention.attention.FlexInnerAttention.Config
    ).build_vision_attention_metadata = _flex_build_vision_attention_metadata  # pyrefly: ignore [read-only]


apply()

__all__ = ["apply"]
