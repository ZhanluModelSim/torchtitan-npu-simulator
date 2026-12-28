# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DSV4.1 C2 pooling with CANN compressor_v2 forward and autograd."""

import torch
from torch.distributed.tensor import DTensor


def _validate(hidden, weight_kv, weight_gate):
    for name, tensor in (("hidden", hidden), ("weight_kv", weight_kv), ("weight_gate", weight_gate)):
        if isinstance(tensor, DTensor):
            raise ValueError(
                f"DS41 compressor requires local tensors, got DTensor for {name}. "
                "Use spmd_types with TP=1 or disable the compressor.asc override."
            )
    if hidden.ndim != 3 or weight_kv.ndim != 2 or weight_gate.shape != weight_kv.shape:
        raise ValueError("DS41 compressor expects [B, L, H] and two matching [D, H] weights")
    if hidden.shape[0] == 0 or hidden.shape[1] == 0 or hidden.shape[1] % 2:
        raise ValueError("DS41 training compressor requires a nonempty batch and positive even sequence length")
    if hidden.shape[-1] != weight_kv.shape[1]:
        raise ValueError("DS41 compressor input and projection widths differ")
    if weight_kv.shape[0] not in (128, 512):
        raise ValueError("DS41 compressor supports head dimensions 128 and 512")
    if not 1024 <= hidden.shape[-1] <= 10240 or hidden.shape[-1] % 512:
        raise ValueError("DS41 compressor requires hidden width 1024..10240, aligned to 512")
    if any(tensor.dtype != torch.bfloat16 for tensor in (hidden, weight_kv, weight_gate)):
        raise ValueError("DS41 training compressor requires BF16 inputs and projection weights")
    if hidden.device != weight_kv.device or hidden.device != weight_gate.device:
        raise ValueError("DS41 compressor inputs must be on the same device")


def compressor(
    hidden: torch.Tensor, weight_kv: torch.Tensor, weight_gate: torch.Tensor, *, compressor_v2
) -> torch.Tensor:
    """Pool complete C2 groups with fresh ring storage on each checkpoint replay."""
    _validate(hidden, weight_kv, weight_gate)

    batch, _, _ = hidden.shape
    width = weight_kv.shape[0]
    # RING_BUFFER uses one unique block per sequence. Reserve block 0 for padding.
    # Use 32 slots per block for the interleaved KV and gate state.
    state = torch.zeros((batch + 1, 32, 2 * width), dtype=torch.float32, device=hidden.device)
    blocks = torch.arange(1, batch + 1, dtype=torch.int32, device=hidden.device)
    starts = torch.zeros(batch, dtype=torch.int32, device=hidden.device)
    return compressor_v2(
        hidden.contiguous(),
        weight_kv.contiguous(),
        weight_gate.contiguous(),
        state,
        cmp_ratio=2,
        cache_mode=compressor_v2.CacheMode.RING_BUFFER,
        state_block_table=blocks,
        start_pos=starts,
    )
