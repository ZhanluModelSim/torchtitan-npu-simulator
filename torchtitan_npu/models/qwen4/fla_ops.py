# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen4 calls to the official FLA operators."""

from typing import Any, cast

try:
    from fla.modules.causal_conv1d import causal_conv1d  # pyrefly: ignore [missing-import]
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # pyrefly: ignore [missing-import]
except ImportError as error:
    raise ImportError(
        "Failed to import Flash Linear Attention (FLA) for Qwen4. "
        "Install the supported flash-linear-attention and fla-core packages as documented in "
        "torchtitan_npu/models/qwen4/README.md."
    ) from error


def gated_delta(q, k, v, g, beta, cu_seqlens=None, cu_seqlens_cpu=None):
    shape = v.shape
    inputs = (q, k, v, g, beta)
    if cu_seqlens is not None:
        inputs = tuple(tensor.flatten(0, 1).unsqueeze(0) for tensor in inputs)
    output, _ = cast("Any", chunk_gated_delta_rule)(
        *inputs,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_size=64,
    )
    return output.to(v.dtype).reshape(shape)


def convolution(tensor, weight, cu_seqlens=None, cu_seqlens_cpu=None):
    output, _ = cast("Any", causal_conv1d)(
        x=tensor,
        weight=weight.reshape(weight.shape[0], -1),
        bias=None,
        activation="silu",
        backend="triton",
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    return output.to(tensor.dtype)
