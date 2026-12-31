# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from importlib import import_module
from typing import cast

import torch
import torch.nn.functional as F

_BLOCK_SIZE = 64


def quantize_hifloat4(
    tensor: torch.Tensor, scale_alg: int, *, offsets: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return packed HiF4 values and scales. For grouped dW, offsets delimit each expert's token blocks."""
    if tensor.dtype == torch.float32:
        tensor = tensor.bfloat16()
    if tensor.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"Unsupported HiF4 input dtype: {tensor.dtype}")

    padding = -tensor.size(-1) % _BLOCK_SIZE
    if padding:
        tensor = F.pad(tensor, (0, padding))
    tensor = tensor.contiguous()
    cann_ops_nn = import_module("cann_ops_nn")
    if offsets is None:
        result = cann_ops_nn.dynamic_hi_f4_quant(tensor, axis=-1, scale_alg=scale_alg)
    else:
        result = cann_ops_nn.grouped_dynamic_hi_f4_quant(tensor, offsets, scale_alg=scale_alg)
    return cast("tuple[torch.Tensor, torch.Tensor]", result)
