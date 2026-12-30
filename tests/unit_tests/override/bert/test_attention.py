# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch
from torchtitan.config import OverrideConfig, apply_overrides
from torchtitan.models.common import Linear

from torchtitan_npu.models.bert import model_registry
from torchtitan_npu.override.bert.attention import AscBertSelfAttention


def test_fused_attention_preserves_checkpoint_and_qkv_projections():
    config = model_registry("debugmodel", task="question_answering", vocab_size=64)
    reference = config.build().eval()
    reference.init_states()
    apply_overrides(OverrideConfig(imports=["torchtitan_npu.override.bert.attention.fused_attention"]), config)
    model = config.build().eval()
    state = reference.state_dict()
    model.load_state_dict(state, strict=True)
    torch.testing.assert_close(model.state_dict(), state, atol=0, rtol=0)
    for layer in model.bert.encoder.layer:
        attention = layer.attention.self_attention
        assert isinstance(attention, AscBertSelfAttention)
        assert all(type(projection) is Linear for projection in (attention.query, attention.key, attention.value))
