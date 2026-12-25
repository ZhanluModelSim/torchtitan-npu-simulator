# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.config import OverrideConfig
from torchtitan.config.override import apply_overrides
from torchtitan.models.common.nn_modules import RMSNorm

from torchtitan_npu.models.deepseek_v4_1 import build_model_config
from torchtitan_npu.override.common.rms_norm import AscRMSNorm

PLAIN_OVERRIDE = "torchtitan_npu.override.common.rms_norm.asc"


def test_model_config_uses_common_rms_norm():
    cfg = build_model_config("deepseek_v4_1_debugmodel")
    assert type(cfg.layers[0].attention.q_norm) is RMSNorm.Config
    assert type(cfg.layers[2].attention.compressor.norm) is RMSNorm.Config
    assert type(cfg.layers[2].attention.indexer.k_norm) is RMSNorm.Config
    assert type(cfg.layers[20].attention.compressor.norm) is RMSNorm.Config

    apply_overrides(OverrideConfig(imports=[PLAIN_OVERRIDE]), cfg)
    assert type(cfg.layers[0].attention.q_norm) is AscRMSNorm.Config
    assert type(cfg.layers[2].attention.compressor.norm) is AscRMSNorm.Config
    assert type(cfg.layers[2].attention.indexer.k_norm) is AscRMSNorm.Config
    assert type(cfg.layers[20].attention.compressor.norm) is AscRMSNorm.Config
