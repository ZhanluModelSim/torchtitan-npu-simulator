# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Local fast-weight capture and state contracts, without running a decoder."""

import pytest
import torch
from torchtitan_simulator.capture.dispatch_capture import OpDispatchCapture
from torchtitan_simulator.compat.omni100t import install_omni_fusions
from torchtitan_simulator.compat.patches import PatchScope

from torchtitan_npu.models.omni100t.layers import MemoryLayer, Omni100TDsaGeometry

_FORWARD = "virt.omni_fast_weights.default"
_BACKWARD = "virt.omni_fast_weights_backward.default"
_SOLVE = "aten.linalg_solve_triangular.default"


@pytest.mark.parametrize(
    "cfg,length,width,chunk",
    [(Omni100TDsaGeometry(), 8, 16, 4), (Omni100TDsaGeometry.reference(), 2048, 2048, 64)],
    ids=["tiny", "reference"],
)
def test_omni_fast_weights_capture_single_head_and_saved_inputs(cfg, length, width, chunk):
    with torch.device("meta"):
        layer = MemoryLayer(cfg, cfg.mem_every - 1)
        x = torch.empty(1, length, cfg.d_model, requires_grad=True)
        dy = torch.empty(1, length, width)
    state = {}
    capture = OpDispatchCapture()
    original = MemoryLayer._fast_weight_recurrence
    with PatchScope() as scope:
        install_omni_fusions(scope)
        with capture:
            y = layer._fast_weights(x, state, True)
            y.backward(dy)
    assert MemoryLayer._fast_weight_recurrence is original
    assert y.shape == (1, length, width)
    assert state["S"].shape == (1, width, width)
    assert state["pk"].shape == state["pu"].shape == (1, 0, width)
    assert x.grad.shape == x.shape
    for proj in (layer.fw_q, layer.fw_k, layer.fw_v, layer.fw_b):
        assert proj.weight.grad.shape == proj.weight.shape

    nodes = list(capture.build_nodes().values())
    names = [node.annotations["raw_op_type"] for node in nodes]
    assert names.count(_FORWARD) == names.count(_BACKWARD) == 1
    assert _SOLVE not in names and "aten.tril.default" not in names
    forward, backward = (nodes[names.index(name)] for name in (_FORWARD, _BACKWARD))
    assert forward.attrs["chunk_size"] == backward.attrs["chunk_size"] == chunk
    assert forward.attrs["output_final_state"] is True
    assert forward.attrs["use_qk_l2norm_in_kernel"] is False
    assert forward.attrs["tensor_semantics"]["outputs"][1]["axes"] == (
        "batch",
        "head",
        "key_head_dim",
        "value_head_dim",
    )
    assert backward.attrs["tensor_semantics"]["inputs"][-1]["role"] == "output_gradient"

    events = {e.raw_op_type: e for e in capture.memory_events()}
    fwd, bwd = events[_FORWARD], events[_BACKWARD]
    vector = (1, length, 1, width)
    gate = (1, length, 1)
    assert [tuple(t.shape) for t in fwd.inputs] == [vector] * 3 + [gate] * 2
    assert all(t.dtype == "float32" for t in fwd.inputs)
    assert [tuple(t.shape) for t in fwd.outputs] == [vector, (1, 1, width, width)]
    assert [tuple(t.shape) for t in bwd.outputs] == [vector] * 3 + [gate] * 2
    assert [t.alias_of if t.alias_of is not None else t.tensor_id for t in bwd.inputs[:5]] == [
        t.tensor_id for t in fwd.inputs
    ]


def test_omni_fast_weights_chunk_continuation_and_read_only_keep_native_path():
    cfg = Omni100TDsaGeometry()
    with torch.device("meta"):
        layer = MemoryLayer(cfg, 3)
        x = torch.empty(1, 8, cfg.d_model)
    capture = OpDispatchCapture()
    state = {}
    with PatchScope() as scope:
        install_omni_fusions(scope)
        with capture:
            layer._fast_weights(x[:, :3], state, True)
            assert state["pk"].shape[1] == 3
            layer._fast_weights(x[:, 3:7], state, True)
            assert state["pu"].shape[1] == 3
            previous = dict(state)
            layer._fast_weights(x, state, False)
            assert all(state[key] is value for key, value in previous.items())
            layer._fast_weights(x, {}, False)
    names = [node.annotations["raw_op_type"] for node in capture.build_nodes().values()]
    assert _SOLVE in names and _FORWARD not in names


def test_omni_fast_weights_cpu_still_updates_native_cache():
    cfg = Omni100TDsaGeometry()
    layer = MemoryLayer(cfg, 3)
    x = torch.randn(1, 8, cfg.d_model)
    state = {}
    with PatchScope() as scope:
        install_omni_fusions(scope)
        actual = layer._fast_weights(x, state, True)
    keys = torch.nn.functional.normalize(layer.fw_k(x), dim=-1)
    queries, values, beta = layer.fw_q(x), layer.fw_v(x), layer.fw_b(x).sigmoid()
    expected_state = x.new_zeros(1, cfg.fw_dim, cfg.fw_dim)
    outputs = []
    for i in range(x.shape[1]):
        k = keys[:, i, :, None]
        residual = values[:, i] - (expected_state @ k).squeeze(-1)
        expected_state = expected_state + (residual * beta[:, i]).unsqueeze(-1) @ k.transpose(1, 2)
        outputs.append((expected_state @ queries[:, i, :, None]).squeeze(-1))
    torch.testing.assert_close(actual, torch.stack(outputs, 1))
    torch.testing.assert_close(state["S"], expected_state)


def test_omni_fast_weights_checkpoint_replays_with_fresh_state():
    from torch.utils.checkpoint import checkpoint

    cfg = Omni100TDsaGeometry()
    with torch.device("meta"):
        layer = MemoryLayer(cfg, 3)
        x = torch.empty(1, 8, cfg.d_model, requires_grad=True)
    capture = OpDispatchCapture()
    with PatchScope() as scope:
        install_omni_fusions(scope)
        with capture:
            y = checkpoint(lambda t: layer._fast_weights(t, {}, True), x, use_reentrant=False)
            y.sum().backward()
    names = [node.annotations["raw_op_type"] for node in capture.build_nodes().values()]
    assert names.count(_FORWARD) == 2
    assert names.count(_BACKWARD) == 1
    assert _SOLVE not in names
    assert x.grad.shape == x.shape
