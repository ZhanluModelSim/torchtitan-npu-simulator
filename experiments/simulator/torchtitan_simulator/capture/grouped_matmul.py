# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Preserve known group sizes from the native offsets operand."""

from torch import Tensor


def retain_group_sizes(offsets: Tensor, sizes: tuple[int, ...]) -> None:
    if offsets.shape != (len(sizes),) or any(size < 0 for size in sizes):
        raise ValueError("Grouped matmul sizes disagree with the offsets")
    offsets._torchtitan_simulator_group_sizes = sizes  # type: ignore[attr-defined]


def grouped_matmul_attributes(args, kwargs):
    offsets = kwargs.get("offs", args[2] if len(args) > 2 else None)
    sizes = getattr(offsets, "_torchtitan_simulator_group_sizes", None)
    return {"group_sizes": sizes} if sizes is not None else {}
