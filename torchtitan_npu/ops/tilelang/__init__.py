# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TileLang fused DeepSeek-V4 kernels exposed as torch custom operators.

The kernels are registered via ``torch.library.custom_op``. Their fake
implementations keep ``torch.compile``/AOT eager graph capture independent of
the optional TileLang runtime package.  The tilelang entries also need
``tile_kernels`` (open source, not in ``requirements.txt``).
"""

__all__ = [
    "can_use_tilelang_rms_norm",
    "mhc_head_compute_mix_tilelang",
    "tilelang_expand_to_mhc",
    "tilelang_mhc_head_compute_mix_a5",
    "tilelang_mhc_post",
    "tilelang_mhc_pre",
    "tilelang_mhc_pre_v41",
    "tilelang_moe_topk_gate",
    "tilelang_rms_norm",
    "tilelang_swiglu",
    "tilelang_topk_gate",
]

from .expand import tilelang_expand_to_mhc
from .head_compute_mix import mhc_head_compute_mix_tilelang
from .head_compute_mix_a5 import tilelang_mhc_head_compute_mix_a5
from .mhc_post import tilelang_mhc_post
from .mhc_pre import tilelang_mhc_pre
from .mhc_pre_v41 import tilelang_mhc_pre_v41
from .moe_topk_gate import tilelang_moe_topk_gate
from .rms_norm import can_use_tilelang_rms_norm, tilelang_rms_norm
from .swiglu import tilelang_swiglu
from .topk_gate import tilelang_topk_gate
