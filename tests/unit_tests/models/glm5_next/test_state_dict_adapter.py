# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GLM-5.3-Flash state-dict adapter round trips for the MoE expert weights."""

import pytest
import torch

from torchtitan_npu.models.glm5_next import Glm5NextModel, model_registry
from torchtitan_npu.models.glm5_next.state_dict_adapter import Glm5NextStateDictAdapter


def _text_model() -> Glm5NextModel:
    model = Glm5NextModel(model_registry("debugmodel_text"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model.init_states()
    return model


def _expert_entries(state_dict: dict) -> dict:
    return {key: value for key, value in state_dict.items() if ".moe.routed_experts.inner_experts." in key}


def test_from_hf_maps_expert_keys_onto_the_model_registry() -> None:
    model = _text_model()
    registered = set(model.state_dict())
    # layers.2 is the first MoE layer in the debugmodel_text geometry
    # (layers.0/1 are dense FFN).
    hf_sd = {
        # One MoE layer's expert weights in the official MindSpeed layout.
        "model.language_model.layers.2.mlp.experts.gate_up_proj": torch.randn(8, 128, 64),
        "model.language_model.layers.2.mlp.experts.down_proj": torch.randn(8, 64, 128),
    }
    titan = Glm5NextStateDictAdapter.from_hf(hf_sd)
    assert set(titan) == {
        "layers.2.moe.routed_experts.inner_experts.w1_EFD",
        "layers.2.moe.routed_experts.inner_experts.w3_EFD",
        "layers.2.moe.routed_experts.inner_experts.w2_EDF",
    }
    # The adapter output must be loadable into the model it was derived from:
    # every key has to exist in model.state_dict() (strict loading contract).
    assert set(titan) <= registered
    fused = hf_sd["model.language_model.layers.2.mlp.experts.gate_up_proj"]
    assert torch.equal(titan["layers.2.moe.routed_experts.inner_experts.w1_EFD"], fused[:, :64, :])
    assert torch.equal(titan["layers.2.moe.routed_experts.inner_experts.w3_EFD"], fused[:, 64:, :])


def test_to_hf_fuses_gate_up_and_round_trips() -> None:
    model = _text_model()
    entries = _expert_entries(model.state_dict())
    assert entries, "debugmodel_text must expose routed-expert weights"
    hf_sd = Glm5NextStateDictAdapter.to_hf(dict(model.state_dict()))
    round_tripped = Glm5NextStateDictAdapter.from_hf(hf_sd)
    # The full expert set survives the round trip bit-for-bit.
    for key, value in entries.items():
        assert key in round_tripped, key
        assert torch.equal(round_tripped[key], value), key
    # The exported gate_up_proj keeps both halves: [E, 2I, H].
    layer0 = {
        key: value for key, value in hf_sd.items() if key.startswith("model.language_model.layers.2.mlp.experts.")
    }
    gate_up = layer0["model.language_model.layers.2.mlp.experts.gate_up_proj"]
    w1 = entries["layers.2.moe.routed_experts.inner_experts.w1_EFD"]
    w3 = entries["layers.2.moe.routed_experts.inner_experts.w3_EFD"]
    assert gate_up.shape == (w1.shape[0], w1.shape[1] + w3.shape[1], w1.shape[2])
    assert torch.equal(gate_up[:, : w1.shape[1], :], w1)
    assert torch.equal(gate_up[:, w1.shape[1] :, :], w3)


def test_from_hf_accepts_base_and_legacy_keyword_names() -> None:
    assert Glm5NextStateDictAdapter.from_hf(hf_state_dict={}) == {}
    assert Glm5NextStateDictAdapter.from_hf(state_dict={}) == {}
    with pytest.raises(TypeError):
        Glm5NextStateDictAdapter.from_hf()
