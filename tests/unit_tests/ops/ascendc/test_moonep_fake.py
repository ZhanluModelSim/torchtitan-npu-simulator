# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contracts for the MoonEP custom-op boundary on the CANN ``Buffer`` API.

FakeTensor and CPU kernel overrides exercise the custom-op schema, the
autograd wiring and the SAC save-op registration only; they do not validate
CANN kernels or communication between ranks.
"""

import importlib
import sys
import types
from typing import NamedTuple

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv


class _FakeMoonepPlan(NamedTuple):
    dst_n: torch.Tensor
    cu_seqlens: torch.Tensor
    experts_to_copy: torch.Tensor
    src_n: torch.Tensor
    vtopk: torch.Tensor


@pytest.fixture(scope="module")
def moonep_ops():
    # PyTorch has moved these private opaque-object symbols between releases.
    # Adapt the test import surface before loading production ``moonep.py``.
    opaque_object = importlib.import_module("torch._library.opaque_object")
    if not hasattr(opaque_object, "CustomClassBase"):
        try:
            custom_class_base = importlib.import_module("torch._custom_class_base").CustomClassBase
        except (ImportError, AttributeError):
            pytest.skip("PyTorch build lacks the opaque-object custom-op API")
        opaque_object.CustomClassBase = custom_class_base
    if not hasattr(opaque_object, "register_opaque_type"):
        register_custom_class = getattr(opaque_object, "register_custom_class", None)
        if register_custom_class is None:
            pytest.skip("PyTorch build lacks the opaque-object registration API")
        opaque_object.register_opaque_type = register_custom_class

    # The shared conftest installs a call-recorder fake in place of the real
    # ``cann_ops_transformer`` package, but it has no ``ops.mc2`` submodule.
    # Production imports ``EPHandle`` and ``ops.mc2.moonep.Buffer/MoonepPlan``
    # at module scope, so provide that surface before loading it.
    cann = sys.modules["cann_ops_transformer"]
    if not hasattr(cann, "ElasticBuffer"):
        cann.ElasticBuffer = type("ElasticBuffer", (), {})
    if not hasattr(cann, "EPHandle"):
        cann.EPHandle = type("EPHandle", (), {})
    ops_module = sys.modules["cann_ops_transformer.ops"]
    if not hasattr(ops_module, "mc2"):
        mc2 = types.ModuleType("cann_ops_transformer.ops.mc2")
        mc2.__path__ = []
        moonep_module = types.ModuleType("cann_ops_transformer.ops.mc2.moonep")
        moonep_module.Buffer = type("Buffer", (), {})
        moonep_module.MoonepPlan = _FakeMoonepPlan
        mc2.moonep = moonep_module
        ops_module.mc2 = mc2
        sys.modules["cann_ops_transformer.ops.mc2"] = mc2
        sys.modules["cann_ops_transformer.ops.mc2.moonep"] = moonep_module

    return importlib.import_module("torchtitan_npu.ops.ascendc.moonep")


@pytest.fixture
def cpu_moonep_kernels(moonep_ops):
    """Install deterministic CPU kernels for the MoonEP custom ops."""
    calls = []
    handle = moonep_ops.MoonEPDispatchHandle(object())

    def dispatch(x, route_weights, cu_seqlens, experts_to_copy, vtopk, buffer):
        calls.append(("dispatch", x, route_weights, handle))
        rows = torch.tensor([0, 1, 0, 1])
        return x.index_select(0, rows), route_weights.flatten().index_select(0, rows), handle

    def combine(
        hidden_nvsh,
        cu_seqlens,
        experts_to_copy,
        vtopk,
        dispatch_handle,
        buffer,
        num_tokens,
        num_permuted_tokens_src,
    ):
        calls.append(("combine", hidden_nvsh, dispatch_handle, num_permuted_tokens_src))
        return hidden_nvsh[:num_tokens]

    def dispatch_backward(
        grad_hidden,
        grad_weights,
        cu_seqlens,
        experts_to_copy,
        vtopk,
        handle,
        buffer,
        has_grad_weights,
    ):
        calls.append(("dispatch_backward", grad_hidden, grad_weights, handle))
        plan = moonep_ops.make_plan(cu_seqlens, experts_to_copy, vtopk)
        grad_x, grad_w, _ = buffer.value._combine_cached(
            plan=plan,
            hidden_nvsh=grad_hidden,
            route_weights_nvs=(grad_weights.reshape(-1).float().contiguous() if has_grad_weights else None),
            handle=handle.value,
        )
        if not has_grad_weights:
            grad_w = grad_hidden.new_empty(tuple(vtopk.shape), dtype=torch.float32)
        return grad_x, grad_w

    def combine_backward(grad_combined, cu_seqlens, experts_to_copy, vtopk, handle, buffer, num_recv):
        calls.append(("combine_backward", grad_combined, handle, num_recv))
        plan = moonep_ops.make_plan(cu_seqlens, experts_to_copy, vtopk)
        grad_hidden, _, _, _ = buffer.value._dispatch_cached(
            grad_combined,
            plan=plan,
            handle=handle.value,
            do_cpu_sync=False,
        )
        return grad_hidden

    def prefetch(gate, up, down, plan_handle, buffer):
        calls.append(("prefetch", gate, up, down))
        return tuple(
            torch.cat((weight, weight), dim=0) for weight in (gate, up, down)
        )

    def reduce(gate_grad, up_grad, down_grad, plan_handle, buffer):
        calls.append(("reduce", gate_grad, up_grad, down_grad))
        return tuple(grad[: grad.shape[0] // 2].clone() for grad in (gate_grad, up_grad, down_grad))

    library = torch.library.Library("torchtitan_npu", "IMPL", "CPU")
    try:
        library.impl("moonep_dispatch", dispatch)
        library.impl("moonep_dispatch_backward", dispatch_backward)
        library.impl("moonep_combine", combine)
        library.impl("moonep_combine_backward", combine_backward)
        library.impl("moonep_prefetch_weight", prefetch)
        library.impl("moonep_reduce_grad", reduce)
        yield calls, handle
    finally:
        library._destroy()


class _FakeBuffer:
    """Minimal Buffer surface used by the backward formulas."""

    def __init__(self):
        self.combine_call = None
        self.dispatch_call = None

    def _combine_cached(self, *, plan, hidden_nvsh, route_weights_nvs, handle):
        self.combine_call = (plan, hidden_nvsh, route_weights_nvs, handle)
        # Reverse of dispatch: recv rows -> token rows, and per-row weights ->
        # the token x top-k weight layout.
        rows, top_k = plan.vtopk.shape
        grad_x = hidden_nvsh[:rows] * 2.0
        grad_weights = (
            None
            if route_weights_nvs is None
            else route_weights_nvs[: rows * top_k].reshape(rows, top_k) + 1.0
        )
        return grad_x, grad_weights, None

    def _dispatch_cached(self, hidden_sh, *, plan, handle, route_weights_sk=None, do_cpu_sync=True):
        self.dispatch_call = (plan, hidden_sh, handle)
        # Forward of combine: token rows -> recv rows.
        return hidden_sh.repeat_interleave(2, dim=0) * 3.0, None, plan.cu_seqlens, plan


def test_moonep_ops_register(moonep_ops):
    for name in (
        "moonep_plan",
        "moonep_dispatch",
        "moonep_dispatch_backward",
        "moonep_combine",
        "moonep_combine_backward",
        "moonep_prefetch_weight",
        "moonep_reduce_grad",
    ):
        assert getattr(torch.ops.torchtitan_npu, name).default is not None


@pytest.mark.parametrize(
    ("cu_seqlens", "expected"),
    [([2, 5, 5, 9], [2, 3, 0, 4]), ([0], [0])],
    ids=["four-slots", "single-empty-slot"],
)
def test_counts_from_cu_seqlens(moonep_ops, cu_seqlens, expected):
    counts = moonep_ops.counts_from_cu_seqlens(torch.tensor(cu_seqlens, dtype=torch.int32))
    assert counts.dtype == torch.int32
    assert counts.tolist() == expected


def test_plan_fake_shapes_and_dtypes(moonep_ops):
    buffer = moonep_ops.MoonEPBufferHandle(object())
    with FakeTensorMode():
        counts = torch.empty(16, dtype=torch.int32)
        ids = torch.empty(32, 6, dtype=torch.int64)
        vtopk, cu_seqlens, experts_to_copy, plan_handle = torch.ops.torchtitan_npu.moonep_plan(
            counts, ids, 8, buffer
        )
    assert vtopk.shape == (32, 6) and vtopk.dtype == torch.int32
    assert cu_seqlens.shape == (4,) and cu_seqlens.dtype == torch.int32
    assert experts_to_copy.shape == (8, 2) and experts_to_copy.dtype == torch.int32
    assert isinstance(plan_handle, moonep_ops.MoonEPPlanHandle)


def test_combine_prefetch_reduce_fake_shapes(moonep_ops):
    buffer = moonep_ops.MoonEPBufferHandle(object())
    handle = moonep_ops.MoonEPDispatchHandle()
    plan_handle = moonep_ops.MoonEPPlanHandle()
    with FakeTensorMode():
        hidden = torch.empty(17, 64, dtype=torch.bfloat16)
        cu_seqlens = torch.empty(4, dtype=torch.int32)
        experts_to_copy = torch.empty(8, 2, dtype=torch.int32)
        vtopk = torch.empty(32, 6, dtype=torch.int32)
        combined = torch.ops.torchtitan_npu.moonep_combine(
            hidden,
            cu_seqlens,
            experts_to_copy,
            vtopk,
            handle,
            buffer,
            32,
            torch.empty(17, dtype=torch.float32),
        )
        assert combined.shape == (32, 64) and combined.dtype == torch.bfloat16

        gate = torch.empty(2, 64, 32, dtype=torch.bfloat16)
        up = torch.empty(2, 64, 32, dtype=torch.bfloat16)
        down = torch.empty(2, 32, 64, dtype=torch.bfloat16)
        staged = torch.ops.torchtitan_npu.moonep_prefetch_weight(gate, up, down, plan_handle, buffer)
        assert [tuple(t.shape) for t in staged] == [(4, 64, 32), (4, 64, 32), (4, 32, 64)]

        home = torch.ops.torchtitan_npu.moonep_reduce_grad(*staged, plan_handle, buffer)
        assert [tuple(t.shape) for t in home] == [(2, 64, 32), (2, 64, 32), (2, 32, 64)]


def test_dispatch_fake_keeps_receive_rows_dynamic(moonep_ops):
    env = ShapeEnv()
    buffer = moonep_ops.MoonEPBufferHandle(object())

    def run(x, route_weights, cu_seqlens, experts_to_copy, vtopk, buffer):
        return torch.ops.torchtitan_npu.moonep_dispatch(x, route_weights, cu_seqlens, experts_to_copy, vtopk, buffer)

    with FakeTensorMode(shape_env=env):
        tokens = env.create_unbacked_symint()
        torch._constrain_as_size(tokens, min=1)
        x = torch.empty((tokens, 64), dtype=torch.bfloat16)
        route_weights = torch.empty((tokens, 6), dtype=torch.float32)
        cu_seqlens = torch.tensor([1, 3, 3, 4], dtype=torch.int32)
        experts_to_copy = torch.empty((8, 2), dtype=torch.int32)
        vtopk = torch.empty((tokens, 6), dtype=torch.int32)
        graph = make_fx(run, tracing_mode="symbolic")(x, route_weights, cu_seqlens, experts_to_copy, vtopk, buffer)

    node = next(n for n in graph.graph.nodes if n.target is torch.ops.torchtitan_npu.moonep_dispatch.default)
    recv_x, recv_weights, handle = node.meta["val"]
    assert isinstance(recv_x.shape[0], torch.SymInt)
    assert recv_x.shape[1] == 64 and recv_x.dtype == torch.bfloat16
    assert isinstance(recv_weights.shape[0], torch.SymInt)
    assert recv_weights.shape[0] == recv_x.shape[0]
    assert recv_weights.dtype == torch.float32
    assert isinstance(handle, moonep_ops.MoonEPDispatchHandle)


def test_dispatch_autograd_routes_activation_and_score_gradients(moonep_ops, cpu_moonep_kernels):
    calls, expected_handle = cpu_moonep_kernels
    buffer = moonep_ops.MoonEPBufferHandle(_FakeBuffer())
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    scores = torch.tensor([[0.2, 0.8], [0.3, 0.7]], requires_grad=True)
    cu_seqlens = torch.tensor([2, 4], dtype=torch.int32)
    experts_to_copy = torch.zeros((2, 1), dtype=torch.int32)
    vtopk = torch.zeros((2, 2), dtype=torch.int32)

    recv_x, recv_weights, handle = torch.ops.torchtitan_npu.moonep_dispatch(
        x, scores, cu_seqlens, experts_to_copy, vtopk, buffer
    )
    assert handle.value is expected_handle.value
    (recv_x.sum() + recv_weights.sum()).backward()

    torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))
    torch.testing.assert_close(scores.grad, torch.full_like(scores, 2.0))
    plan, hidden, weight_grad, backward_handle = buffer.value.combine_call
    assert plan.cu_seqlens is cu_seqlens
    assert hidden.shape == (4, 2)
    assert weight_grad.shape == (4,)
    assert backward_handle is handle.value
    assert calls[0][0] == "dispatch"


def test_combine_autograd_uses_cached_dispatch(moonep_ops, cpu_moonep_kernels):
    calls, expected_handle = cpu_moonep_kernels
    buffer = moonep_ops.MoonEPBufferHandle(_FakeBuffer())
    hidden = torch.randn(4, 3, requires_grad=True)
    cu_seqlens = torch.tensor([2, 4], dtype=torch.int32)
    experts_to_copy = torch.zeros((2, 1), dtype=torch.int32)
    vtopk = torch.zeros((2, 2), dtype=torch.int32)
    recv_scores = torch.zeros(4, dtype=torch.float32)

    output = torch.ops.torchtitan_npu.moonep_combine(
        hidden, cu_seqlens, experts_to_copy, vtopk, expected_handle, buffer, 2, recv_scores
    )
    assert output.shape == (2, 3) and output.dtype == hidden.dtype
    assert calls[0][3] is recv_scores
    output.sum().backward()

    torch.testing.assert_close(hidden.grad, torch.full_like(hidden, 3.0))
    plan, grad_hidden, backward_handle = buffer.value.dispatch_call
    assert plan.cu_seqlens is cu_seqlens
    assert grad_hidden.shape == (2, 3)
    assert backward_handle is expected_handle.value
    assert calls[0][0] == "combine"


def test_prefetch_autograd_reduces_into_home_rows(moonep_ops, cpu_moonep_kernels):
    calls, _handle = cpu_moonep_kernels
    buffer = moonep_ops.MoonEPBufferHandle(_FakeBuffer())
    gate = torch.randn(2, 4, 3, requires_grad=True)
    up = torch.randn(2, 4, 3, requires_grad=True)
    down = torch.randn(2, 3, 4, requires_grad=True)
    plan_handle = moonep_ops.MoonEPPlanHandle()

    staged = torch.ops.torchtitan_npu.moonep_prefetch_weight(gate, up, down, plan_handle, buffer)
    assert [tuple(t.shape) for t in staged] == [(4, 4, 3), (4, 4, 3), (4, 3, 4)]
    sum(t.sum() for t in staged).backward()

    # The CPU reduce kernel returns the first half of each full-dW gradient.
    torch.testing.assert_close(gate.grad, torch.ones_like(gate))
    torch.testing.assert_close(up.grad, torch.ones_like(up))
    torch.testing.assert_close(down.grad, torch.ones_like(down))
    assert [call[0] for call in calls] == ["prefetch", "reduce"]
    reduce_call = calls[1]
    assert reduce_call[1].shape == (4, 4, 3)
    assert reduce_call[2].shape == (4, 4, 3)
    assert reduce_call[3].shape == (4, 3, 4)


def test_moonep_save_op_edits_resolve(moonep_ops):
    del moonep_ops
    from torchtitan.distributed.activation_checkpoint import SelectiveAC

    from torchtitan_npu.override.common.activation_checkpoint import update_save_ops

    edits = [
        "+torch.ops.torchtitan_npu.moonep_plan.default",
        "+torch.ops.torchtitan_npu.moonep_dispatch.default",
        "+torch.ops.torchtitan_npu.moonep_combine.default",
    ]
    save_ops = update_save_ops(SelectiveAC.Config(), edits=edits).build().get_save_ops()
    assert torch.ops.torchtitan_npu.moonep_plan.default in save_ops
    assert torch.ops.torchtitan_npu.moonep_dispatch.default in save_ops
    assert torch.ops.torchtitan_npu.moonep_combine.default in save_ops
