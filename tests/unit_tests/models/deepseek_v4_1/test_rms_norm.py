# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy

import pytest
import torch
from torchtitan.config import OverrideConfig
from torchtitan.config.override import apply_overrides
from torchtitan.models.common.nn_modules import RMSNorm

from torchtitan_npu.models.deepseek_v4_1 import model_registry
from torchtitan_npu.models.deepseek_v4_1.vision import DeepSeekV41VisionEncoder
from torchtitan_npu.override.common import rms_norm as rms_norm_override
from torchtitan_npu.override.common.rms_norm import AscRMSNorm, TilelangRMSNorm

PLAIN_OVERRIDE = "torchtitan_npu.override.common.rms_norm.asc"
TILELANG_OVERRIDE = "torchtitan_npu.override.common.rms_norm.tilelang"


@pytest.mark.parametrize(
    ("override_path", "expected_type"),
    [
        pytest.param(PLAIN_OVERRIDE, AscRMSNorm, id="asc"),
        pytest.param(TILELANG_OVERRIDE, TilelangRMSNorm, id="tilelang"),
    ],
)
def test_override_reaches_vision_and_preserves_parameter_names(override_path, expected_type):
    cfg = DeepSeekV41VisionEncoder.Config(dim=8, num_layers=2, num_heads=2, inter_dim=16, text_dim=8)
    ref = cfg.build()
    fused_cfg = copy.deepcopy(cfg)
    apply_overrides(OverrideConfig(imports=[override_path]), fused_cfg)
    fused = fused_cfg.build()
    norms = [m for m in fused.modules() if isinstance(m, RMSNorm)]
    assert len(norms) == 5
    assert all(isinstance(m, expected_type) for m in norms)
    assert ref.state_dict().keys() == fused.state_dict().keys()
    fused.load_state_dict(ref.state_dict(), strict=True)


@pytest.mark.parametrize(
    ("override_path", "expected_type"),
    [
        pytest.param(PLAIN_OVERRIDE, AscRMSNorm, id="asc"),
        pytest.param(TILELANG_OVERRIDE, TilelangRMSNorm, id="tilelang"),
    ],
)
def test_model_config_uses_common_rms_norm(override_path, expected_type):
    cfg = model_registry("deepseek_v4_1_debugmodel").model
    assert type(cfg.layers[0].attention.q_norm) is RMSNorm.Config
    assert type(cfg.layers[2].attention.compressor.norm) is RMSNorm.Config
    assert type(cfg.layers[2].attention.indexer.k_norm) is RMSNorm.Config
    assert type(cfg.layers[20].attention.compressor.norm) is RMSNorm.Config

    apply_overrides(OverrideConfig(imports=[override_path]), cfg)
    assert type(cfg.layers[0].attention.q_norm) is expected_type.Config
    assert type(cfg.layers[2].attention.compressor.norm) is expected_type.Config
    assert type(cfg.layers[2].attention.indexer.k_norm) is expected_type.Config
    assert type(cfg.layers[20].attention.compressor.norm) is expected_type.Config


def test_tilelang_override_dispatches_supported_input_and_falls_back(monkeypatch, caplog):
    norm = TilelangRMSNorm.Config(normalized_shape=128, eps=1e-5).build()
    x = torch.empty(2, 3, 128, dtype=torch.bfloat16)
    calls = []

    def fake_tilelang(tensor, weight, eps):
        calls.append((tensor, weight, eps))
        return tensor

    monkeypatch.setattr(rms_norm_override, "_warned_fallback_reasons", set())
    monkeypatch.setattr(rms_norm_override, "tilelang_rms_norm_unavailable_reason", lambda tensor: None)
    monkeypatch.setattr(rms_norm_override, "tilelang_rms_norm", fake_tilelang)
    assert norm(x) is x
    assert len(calls) == 1
    assert calls[0][0] is x and calls[0][1] is norm.weight and calls[0][2] == 1e-5
    assert "falling back to AscendC RMSNorm" not in caplog.text

    fallback = object()
    monkeypatch.setattr(AscRMSNorm, "forward", lambda self, tensor: fallback)
    for reason in ("unsupported dtype", "missing TileKernels"):
        monkeypatch.setattr(rms_norm_override, "tilelang_rms_norm_unavailable_reason", lambda tensor, r=reason: r)
        assert norm(x) is fallback
        assert norm(x) is fallback
        assert caplog.text.count(reason) == 1
