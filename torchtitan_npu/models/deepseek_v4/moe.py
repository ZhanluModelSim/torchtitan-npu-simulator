# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 MoE routing helpers."""

from dataclasses import dataclass

from torchtitan.models.common.moe import RoundRobinTokenChoiceTopKRouter
from torchtitan.models.deepseek_v4.moe import DeepSeekV4Router


class RoundRobinDeepSeekV4Router(DeepSeekV4Router):
    """Use fixed round-robin expert assignments while preserving V4 router state."""

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV4Router.Config):
        pass

    _select_experts = RoundRobinTokenChoiceTopKRouter._select_experts
