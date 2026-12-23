# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check the 27B text adapter against the official safetensors headers."""

import pytest
import torch

from torchtitan_npu.models.qwen3_5 import model_registry

pytestmark = pytest.mark.cpu

# Independent Qwen3.6-27B tensor geometry from the released checkpoint.
# All 64 layers share the dense projections. Every fourth layer has full
# attention; the other 48 use gated delta. Do not derive these names, shapes,
# or the dispatch schedule from the adapter or model under test.
_LAYER_COMMON = {
    "input_layernorm.weight": (5120,),
    "mlp.down_proj.weight": (5120, 17408),
    "mlp.gate_proj.weight": (17408, 5120),
    "mlp.up_proj.weight": (17408, 5120),
    "post_attention_layernorm.weight": (5120,),
}
_LAYER_GDN = {
    "linear_attn.A_log": (48,),
    "linear_attn.conv1d.weight": (10240, 1, 4),
    "linear_attn.dt_bias": (48,),
    "linear_attn.in_proj_a.weight": (48, 5120),
    "linear_attn.in_proj_b.weight": (48, 5120),
    "linear_attn.in_proj_qkv.weight": (10240, 5120),
    "linear_attn.in_proj_z.weight": (6144, 5120),
    "linear_attn.norm.weight": (128,),
    "linear_attn.out_proj.weight": (5120, 6144),
}
_LAYER_ATTENTION = {
    "self_attn.k_norm.weight": (256,),
    "self_attn.k_proj.weight": (1024, 5120),
    "self_attn.o_proj.weight": (5120, 6144),
    "self_attn.q_norm.weight": (256,),
    "self_attn.q_proj.weight": (12288, 5120),
    "self_attn.v_proj.weight": (1024, 5120),
}


@pytest.fixture(scope="module")
def official_text_shapes():
    shapes = {
        "model.language_model.embed_tokens.weight": (248320, 5120),
        "model.language_model.norm.weight": (5120,),
        "lm_head.weight": (248320, 5120),
    }
    for index in range(64):
        attention = _LAYER_ATTENTION if index % 4 == 3 else _LAYER_GDN
        for name, shape in (_LAYER_COMMON | attention).items():
            shapes[f"model.language_model.layers.{index}.{name}"] = shape
    return shapes


@pytest.fixture(scope="module")
def text_checkpoint():
    spec = model_registry("27B", attn_backend="varlen")
    with torch.device("meta"):
        model = spec.model.build()
    model.vision_encoder = None
    return spec.state_dict_adapter(spec.model, None), model.state_dict()


def test_current_model_exports_official_text_tensor_schema(text_checkpoint, official_text_shapes):
    adapter, original = text_checkpoint
    converted = adapter.to_hf(original)

    assert {key: tuple(tensor.shape) for key, tensor in converted.items()} == official_text_shapes


def test_official_text_schema_loads_into_current_model(text_checkpoint, official_text_shapes):
    adapter, original = text_checkpoint
    official = {key: torch.empty(shape, device="meta") for key, shape in official_text_shapes.items()}

    restored = adapter.from_hf(official)

    assert {key: tuple(tensor.shape) for key, tensor in restored.items()} == {
        key: tuple(tensor.shape) for key, tensor in original.items()
    }
