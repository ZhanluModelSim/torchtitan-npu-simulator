# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch

from torchtitan_npu.models.multi_head_moe.config_registry import model_registry
from torchtitan_npu.models.multi_head_moe.model import RMSNorm
from torchtitan_npu.override.multi_head_moe.rms_norm import AscMHMRMSNorm, asc


def test_root_norm_keeps_model_owner_and_override_target():
    config = model_registry("debugmodel").model
    assert isinstance(config.norm, RMSNorm.Config)
    assert isinstance(asc(config.norm), AscMHMRMSNorm.Config)

    module = RMSNorm(config.norm)
    inputs = torch.arange(512, dtype=torch.float32).reshape(2, 256) / 128
    expected = inputs * torch.rsqrt(inputs.pow(2).mean(-1, keepdim=True) + config.norm.eps)
    torch.testing.assert_close(module(inputs), expected)
