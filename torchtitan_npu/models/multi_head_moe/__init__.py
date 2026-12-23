# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""BSAAttention + Multi-Head-MoE decoder (Magi-Extend style)."""

from .model import (
    BSAAttention,
    InnerBlockBSA,
    MultiHeadGate,
    MultiHeadMoE,
    MultiHeadMoEModel,
    TransformerBlock,
    run_bsa_attention,
)
from .context_parallel import ContextParallelBSAAttention, ContextParallelConverter, CPInnerBlockBSA
from .parallelize import parallelize_multi_head_moe

__all__ = [
    "BSAAttention",
    "CPInnerBlockBSA",
    "ContextParallelBSAAttention",
    "ContextParallelConverter",
    "InnerBlockBSA",
    "MultiHeadGate",
    "MultiHeadMoE",
    "MultiHeadMoEModel",
    "TransformerBlock",
    "parallelize_multi_head_moe",
    "run_bsa_attention",
]
