# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Context-parallel capture entry for DeepSeek V4."""


def observe_deepseek_v4_cp_exchange(scope) -> list[list[int]]:
    """Require a capture observer for the new per-document exchange."""
    raise NotImplementedError(
        "DeepSeek V4 simulation with CP > 1 requires capture support for the TorchTitan-NPU 0.3.0 exchanges"
    )
