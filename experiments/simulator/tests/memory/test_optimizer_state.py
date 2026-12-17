# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Closed-form lifetime oracles for optimizer state residency."""

from dataclasses import replace

import pytest
import torch
from torchtitan_simulator.capture.dispatch_capture import OpDispatchCapture
from torchtitan_simulator.capture.optimizer import collect_optimizer_state_refs_and_layers
from torchtitan_simulator.memory.estimator import estimate_static_memory
from torchtitan_simulator.memory.optimizer_offload import apply_optimizer_offload_budget
from torchtitan_simulator.memory.records import RawMemoryEvent, TensorRef


def _ref(tensor_id, num_bytes, *, key, device="meta"):
    return TensorRef(
        tensor_id, "value", (num_bytes // 4,), "float32", device, num_bytes, storage_key=key, storage_bytes=num_bytes
    )


def _event(seq, phase, *, inputs=(), outputs=()):
    return RawMemoryEvent(seq, seq + 1, seq, "aten.add.Tensor", "elementwise", phase, "", inputs, outputs, phase)


def _capture(*, preinitialized=False):
    activation = _ref(1, 100, key="activation:0")
    gradient = _ref(2, 20, key="gradient:0")
    state = _ref(3, 80, key="state:0")
    view = replace(state, tensor_id=4, shape=(4,), num_bytes=16, alias_of=3)
    host_state = _ref(5, 4000, key="host:0", device="cpu")
    events = [
        _event(0, "forward", outputs=(activation,)),
        _event(2, "backward", inputs=(activation,), outputs=(gradient,)),
        _event(3, "optimizer", outputs=() if preinitialized else (state, view)),
        _event(4, "optimizer", inputs=(gradient, state, view)),
    ]
    return events, (state, view, host_state)


def test_cold_state_projection_deduplicates_storage_and_can_change_peak_phase():
    events, states = _capture()
    plan = estimate_static_memory(events, optimizer_state_tensors=states, counted_device_type="meta")
    assert (plan.forward_peak_active_bytes, plan.backward_peak_active_bytes, plan.optimizer_peak_active_bytes) == (
        100,
        120,
        100,
    )
    assert plan.peak_active_bytes == 120
    assert plan.optimizer_state_bytes == 80
    assert plan.optimizer_state_storage_count == 1
    assert (
        plan.steady_state_forward_peak_active_bytes,
        plan.steady_state_backward_peak_active_bytes,
        plan.steady_state_optimizer_peak_active_bytes,
    ) == (180, 200, 100)
    assert plan.steady_state_peak_active_bytes == 200
    assert sum(item.resident_num_bytes for item in plan.tensor_lifetimes if item.kind == "optimizer_state") == 80
    summary = plan.to_summary_dict()
    assert summary == {
        "steady_state_active_bytes_peak": 200,
        "steady_state_forward_active_bytes_peak": 180,
        "steady_state_backward_active_bytes_peak": 200,
        "steady_state_optimizer_active_bytes_peak": 100,
        "persistent_param_bytes": 0,
        "persistent_param_bytes_by_layer": {},
        "optimizer_state_bytes": 80,
        "optimizer_state_bytes_by_layer": {"unattributed": 80},
        "host_param_bytes": 0,
        "host_optimizer_state_bytes": 0,
        "activation_offload_by_layer": [],
    }


def test_preinitialized_state_is_already_resident_and_never_added_twice():
    events, states = _capture(preinitialized=True)
    plan = estimate_static_memory(
        events, initial_tensors=states, optimizer_state_tensors=states, counted_device_type="meta"
    )
    assert plan.optimizer_state_bytes == 80
    assert plan.peak_active_bytes == plan.steady_state_peak_active_bytes == 200
    assert plan.forward_peak_active_bytes == plan.steady_state_forward_peak_active_bytes == 180
    assert plan.backward_peak_active_bytes == plan.steady_state_backward_peak_active_bytes == 200
    assert plan.optimizer_peak_active_bytes == plan.steady_state_optimizer_peak_active_bytes == 100


def test_unknown_owner_is_distinct_from_optimizer_with_no_state():
    events, _ = _capture()
    unknown = estimate_static_memory(events)
    stateless = estimate_static_memory(events, optimizer_state_tensors=[])
    assert unknown.optimizer_state_bytes is None
    assert unknown.optimizer_state_bytes_by_layer is None
    assert unknown.steady_state_peak_active_bytes is None
    assert unknown.to_summary_dict()["optimizer_state_bytes"] is None
    assert unknown.to_summary_dict()["optimizer_state_bytes_by_layer"] is None
    assert stateless.optimizer_state_bytes == 0
    assert stateless.optimizer_state_bytes_by_layer == {}
    assert stateless.steady_state_peak_active_bytes == stateless.peak_active_bytes == 120


def test_unwitnessed_optimizer_state_is_rejected_instead_of_fabricated():
    events, _ = _capture()
    with pytest.raises(ValueError, match="absent from the captured memory inventory"):
        estimate_static_memory(events, optimizer_state_tensors=[_ref(9, 8, key="missing:0")])


def test_initial_state_without_phase_events_still_has_a_total_residency_peak():
    state = _ref(1, 80, key="initial_state:0")
    plan = estimate_static_memory([], initial_tensors=[state], optimizer_state_tensors=[state])
    assert plan.optimizer_state_bytes == 80
    assert plan.peak_active_bytes == plan.steady_state_peak_active_bytes == 80
    assert plan.steady_state_forward_peak_active_bytes == 0
    assert plan.steady_state_backward_peak_active_bytes == 0
    assert plan.steady_state_optimizer_peak_active_bytes == 0


def test_workspace_aliases_remain_resident_in_all_phases_after_state_offload():
    events, states = _capture(preinitialized=True)
    workspace = _ref(6, 32, key="workspace:0")
    view = replace(workspace, tensor_id=7, shape=(2,), num_bytes=8, alias_of=6)
    plan = estimate_static_memory(
        events,
        initial_tensors=(*states, workspace, view),
        optimizer_state_tensors=states,
        optimizer_workspace_tensors=(workspace, view),
        counted_device_type="meta",
    )
    allocated = [item for item in plan.tensor_lifetimes if item.kind == "optimizer_workspace"]
    assert len(allocated) == 1
    assert allocated[0].resident_num_bytes == 32
    assert allocated[0].birth_seq == -1 and allocated[0].death_seq >= 4
    assert plan.optimizer_state_bytes == 80
    assert (
        plan.steady_state_forward_peak_active_bytes,
        plan.steady_state_backward_peak_active_bytes,
        plan.steady_state_optimizer_peak_active_bytes,
    ) == (212, 232, 132)

    offloaded = apply_optimizer_offload_budget(plan)

    assert offloaded.optimizer_state_bytes == 80
    assert (
        offloaded.steady_state_forward_peak_active_bytes,
        offloaded.steady_state_backward_peak_active_bytes,
        offloaded.steady_state_optimizer_peak_active_bytes,
    ) == (132, 152, 52)
    assert (
        sum(
            item.resident_num_bytes
            for item in offloaded.device_budget_lifetimes()
            if item.kind == "optimizer_workspace"
        )
        == 32
    )


def test_workspace_requires_initial_registration_and_disjoint_state_storage():
    events, states = _capture(preinitialized=True)
    workspace = _ref(6, 32, key="workspace:0")
    with pytest.raises(ValueError, match="initial memory inventory"):
        estimate_static_memory(events, initial_tensors=states, optimizer_workspace_tensors=[workspace])
    with pytest.raises(ValueError, match="alias offloadable state"):
        estimate_static_memory(
            events,
            initial_tensors=states,
            optimizer_state_tensors=states,
            optimizer_workspace_tensors=[states[0]],
        )


def test_per_layer_static_memory_attributes_layers_and_top_level_modules():
    import torch.nn as nn
    from torchtitan_simulator.memory.layer_scope import parameter_layer_scope

    assert parameter_layer_scope("layers.0._checkpoint_wrapped_module.attention.wq.weight") == "layers.0"
    assert parameter_layer_scope("mtp_layers.1.transformer_block.norm.weight") == "mtp_layers.1"
    assert parameter_layer_scope("tok_embeddings.weight") == "tok_embeddings"
    assert parameter_layer_scope("vision_encoder.blocks.0.attn.weight") == "vision_encoder"

    class ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_embeddings = nn.Linear(4, 4, bias=False, device="meta")
            self.layers = nn.ModuleList(
                [nn.Linear(4, 2, bias=False, device="meta"), nn.Linear(4, 3, bias=False, device="meta")]
            )
            self.mtp_layers = nn.ModuleList([nn.Linear(2, 2, bias=False, device="meta")])
            self.output = nn.Linear(4, 5, bias=False, device="meta")

    model = ToyModel()
    state_layer0 = _ref(10, 64, key="opt:layer0:0")
    state_emb = _ref(11, 128, key="opt:emb:0")
    events = [_event(0, "optimizer", inputs=(state_layer0, state_emb))]
    plan = estimate_static_memory(
        events,
        model_parts=[model],
        initial_tensors=(state_layer0, state_emb),
        optimizer_state_tensors=(state_layer0, state_emb),
        optimizer_state_layers={"opt:layer0:0": "layers.0", "opt:emb:0": "tok_embeddings"},
        counted_device_type="meta",
    )
    assert plan.persistent_param_bytes_by_layer == {
        "layers.0": 32,
        "layers.1": 48,
        "mtp_layers.0": 16,
        "output": 80,
        "tok_embeddings": 64,
    }
    assert sum(plan.persistent_param_bytes_by_layer.values()) == plan.persistent_param_bytes
    assert plan.optimizer_state_bytes_by_layer == {
        "layers.0": 64,
        "tok_embeddings": 128,
    }
    assert sum(plan.optimizer_state_bytes_by_layer.values()) == plan.optimizer_state_bytes
    offloaded = apply_optimizer_offload_budget(plan)
    assert offloaded.optimizer_state_bytes_by_layer == plan.optimizer_state_bytes_by_layer

    # Host-offload parameter stays out of device per-layer breakdown, and
    # parameter_storage_dtype scales param_bytes_by_layer without touching optimizer states.
    host_param = nn.Parameter(nn.Linear(4, 4, bias=False, device="meta").weight)
    host_param._engram_host_offload = True  # type: ignore[attr-defined]
    model.engram_table = host_param  # type: ignore[assignment]
    bf16_plan = estimate_static_memory(
        events,
        model_parts=[model],
        initial_tensors=(state_layer0, state_emb),
        optimizer_state_tensors=(state_layer0, state_emb),
        optimizer_state_layers={"opt:layer0:0": "layers.0", "opt:emb:0": "tok_embeddings"},
        counted_device_type="meta",
        parameter_storage_dtype="bfloat16",
    )
    assert bf16_plan.persistent_param_bytes_by_layer == {
        "layers.0": 16,
        "layers.1": 24,
        "mtp_layers.0": 8,
        "output": 40,
        "tok_embeddings": 32,
    }
    assert bf16_plan.host_param_bytes == 64
    assert bf16_plan.optimizer_state_bytes_by_layer == plan.optimizer_state_bytes_by_layer


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_optimizer_storage_has_one_owner_across_parameter_order(reverse):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False, device="meta") for _ in range(2)])
    state = torch.empty(8, device="meta", dtype=torch.float32)
    first, second = state.chunk(2)
    entries = [(model.layers[0].weight, {"momentum": first}), (model.layers[1].weight, {"momentum": second})]
    if reverse:
        entries.reverse()

    refs, layers = collect_optimizer_state_refs_and_layers(
        [dict(entries)], capture=OpDispatchCapture(), model_parts=(model,)
    )

    (ref,) = refs
    assert layers == {ref.storage_key: "layers.0"}
    assert ref.storage_bytes == 32
    plan = estimate_static_memory(
        [],
        initial_tensors=refs,
        optimizer_state_tensors=refs,
        optimizer_state_layers=layers,
        counted_device_type="meta",
    )
    assert plan.optimizer_state_bytes == 32
    assert plan.optimizer_state_bytes_by_layer == {"layers.0": 32}
