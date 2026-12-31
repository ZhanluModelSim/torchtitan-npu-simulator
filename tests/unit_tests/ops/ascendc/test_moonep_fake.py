# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Contracts for the MoonEP custom-op boundary on the CANN ``Buffer`` API.

FakeTensor and CPU kernel overrides exercise custom-op registration,
output metadata and autograd wiring. These tests do not cover
CANN kernels or communication between ranks.
"""

import importlib
import types
from typing import NamedTuple

import pytest
import torch
import torch_remat as remat
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils.checkpoint import DefaultDeviceType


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
    if not hasattr(opaque_object, "register_custom_class"):
        pytest.skip("PyTorch build lacks the opaque-object registration API")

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
        return hidden_nvsh[:num_tokens].clone()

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

    library = torch.library.Library("torchtitan_npu", "IMPL", "CPU")
    try:
        library.impl("moonep_dispatch", dispatch)
        library.impl("moonep_dispatch_backward", dispatch_backward)
        library.impl("moonep_combine", combine)
        library.impl("moonep_combine_backward", combine_backward)
        # Exercise the production weight wrappers with only the CANN Buffer stubbed.
        library.impl("moonep_prefetch_weight", moonep_ops.prefetch_weight._init_fn)
        library.impl("moonep_reduce_grad", moonep_ops.reduce_grad._init_fn)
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
            None if route_weights_nvs is None else route_weights_nvs[: rows * top_k].reshape(rows, top_k) + 1.0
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
        "moonep_dispatch_quantized",
        "moonep_dispatch_backward",
        "moonep_combine",
        "moonep_combine_backward",
        "moonep_combine_backward_quantized",
        "moonep_prefetch_weight",
        "moonep_prefetch_weight_quantized",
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
        vtopk, cu_seqlens, experts_to_copy, plan_handle = torch.ops.torchtitan_npu.moonep_plan(counts, ids, 8, buffer)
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

        w13 = torch.empty(2, 2, 64, 32, dtype=torch.bfloat16)
        w2 = torch.empty(2, 32, 64, dtype=torch.bfloat16)
        staged = torch.ops.torchtitan_npu.moonep_prefetch_weight(w13, w2, plan_handle, buffer)
        assert [tuple(t.shape) for t in staged] == [(4, 2, 64, 32), (4, 32, 64)]

        home = torch.ops.torchtitan_npu.moonep_reduce_grad(*staged, plan_handle, buffer)
        assert [tuple(t.shape) for t in home] == [w13.shape, w2.shape]
        assert all(t.dtype == torch.bfloat16 for t in (*staged, *home))


def test_quantized_fake_preserves_fused_axes_and_one_receive_size(moonep_ops):
    buffer = moonep_ops.MoonEPBufferHandle(object())
    plan = moonep_ops.MoonEPPlanHandle()
    with FakeTensorMode(shape_env=ShapeEnv()):
        qdata = torch.empty(16, 128, dtype=torch.float8_e4m3fn)
        scale = torch.empty(16, 4, dtype=torch.uint8)
        cu = torch.empty(4, dtype=torch.int32)
        copies = torch.empty(2, 2, dtype=torch.int32)
        ids = torch.empty(16, 2, dtype=torch.int32)
        data, scales, scores, handle = moonep_ops.dispatch_quantized(
            qdata, scale, torch.empty(16, 2), cu, copies, ids, buffer
        )
        assert isinstance(handle, moonep_ops.MoonEPDispatchHandle)
        assert isinstance(data.shape[0], torch.SymInt)
        assert data.shape[0] == scales.shape[0] == scores.shape[0]
        assert (data.dtype, scales.dtype, scores.dtype) == (qdata.dtype, scale.dtype, torch.float32)
        grads = moonep_ops.combine_backward_quantized(qdata, scale, cu, copies, ids, buffer, 7)
        assert [g.shape for g in grads] == [(7, 128), (7, 4)]
        payload = (
            qdata.new_empty(2, 2, 64, 128),
            scale.new_empty(2, 512),
            qdata.new_empty(2, 128, 64),
            scale.new_empty(2, 256),
        )
        staged = moonep_ops.prefetch_weight_quantized(*payload, plan, buffer)
        for source, snapshot in zip(payload, staged, strict=True):
            assert snapshot.shape == (4, *source.shape[1:]) and snapshot.dtype == source.dtype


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


class _WeightBuffer:
    """Two home experts with replica slots in reverse order, like a remote peer."""

    def __init__(self):
        self.plan = None
        self.window = None

    def _dispatch_cached(self, hidden_sh, *, plan, handle, do_cpu_sync):
        # Rows are already in replica order, so combine backward is an identity.
        return hidden_sh.clone(), None, None, None

    def prefetch_weight(self, *, plan, local_gate_up_weight, local_down_weight):
        self.plan = plan
        self.window = tuple(
            torch.cat((weight, weight.flip(0))).flatten(1) for weight in (local_gate_up_weight, local_down_weight)
        )
        return self.window, ()

    def reduce_grad(self, *, plan, local_gate_up_grad, local_down_grad):
        assert plan is self.plan
        home = []
        for grad in (local_gate_up_grad, local_down_grad):
            assert grad.is_contiguous()
            rows = grad.flatten(1)
            rows[:2].add_(rows[2:].flip(0))
            home.append(rows[:2])
        return tuple(home)


@pytest.mark.parametrize("use_w2", [True, False], ids=["both", "unused-w2"])
def test_prefetch_autograd_reduces_into_home_rows(moonep_ops, cpu_moonep_kernels, use_w2):
    backend = _WeightBuffer()
    buffer = moonep_ops.MoonEPBufferHandle(backend)
    plan = _FakeMoonepPlan(*(torch.empty(0, dtype=torch.int32) for _ in range(5)))
    plan_handle = moonep_ops.MoonEPPlanHandle(plan)
    w13 = torch.arange(48.0).reshape(2, 2, 4, 3).requires_grad_()
    w2 = torch.arange(24.0).reshape(2, 3, 4).requires_grad_()

    gate_up, down = torch.ops.torchtitan_npu.moonep_prefetch_weight(w13, w2, plan_handle, buffer)
    assert backend.plan is plan
    for view in backend.window:
        view.zero_()
    torch.testing.assert_close(gate_up, w13[[0, 1, 1, 0]])
    torch.testing.assert_close(down, w2[[0, 1, 1, 0]])

    # Distinguish both projections and the two replica slots. The backend
    # updates its copies in place, so caller-owned gradients must survive.
    dw13 = torch.arange(96.0).reshape_as(gate_up)
    dw2 = torch.arange(48.0).reshape_as(down)
    expected_w13 = torch.stack((dw13[0] + dw13[3], dw13[1] + dw13[2]))
    expected_w2 = torch.stack((dw2[0] + dw2[3], dw2[1] + dw2[2])) if use_w2 else torch.zeros_like(w2)
    if use_w2:
        torch.autograd.backward((gate_up, down), (dw13, dw2))
    else:
        gate_up.backward(dw13)
    torch.testing.assert_close(w13.grad, expected_w13)
    torch.testing.assert_close(w2.grad, expected_w2)
    torch.testing.assert_close(dw13.flatten(), torch.arange(96.0))
    torch.testing.assert_close(dw2.flatten(), torch.arange(48.0))


def test_moonep_requires_paired_expert_transform_and_dispatcher():
    from torchtitan.models.common.linear import GroupedLinear
    from torchtitan.models.common.moe.token_dispatcher import DeepEPTokenDispatcher

    from torchtitan_npu.override.common.moonep import MoonEPRoutedExperts
    from torchtitan_npu.override.common.token_dispatcher import AscMoonEPTokenDispatcher

    config = MoonEPRoutedExperts.Config(
        w13=GroupedLinear.Config(group_size=2, in_features=4, out_features=8, num_linears=2),
        w2=GroupedLinear.Config(group_size=2, in_features=8, out_features=4),
        token_dispatcher=DeepEPTokenDispatcher.Config(num_experts=2, top_k=1, num_max_tokens_per_rank=2),
    )
    with pytest.raises(ValueError, match="asc_moonep"):
        config.build()
    with pytest.raises(ValueError, match="MoonEPExpertsTransform"):
        AscMoonEPTokenDispatcher.Config(num_experts=2, top_k=1, num_max_tokens_per_rank=2).build()


@pytest.mark.parametrize("absorb", [False, True])
def test_routed_experts_use_fused_replica_weights(moonep_ops, cpu_moonep_kernels, monkeypatch, absorb):
    from torchtitan.models.common.linear import GroupedLinear

    from torchtitan_npu.override.common.moonep import MoonEPRoutedExperts
    from torchtitan_npu.override.common.token_dispatcher import AscMoonEPTokenDispatcher

    experts = (
        MoonEPRoutedExperts.Config(
            w13=GroupedLinear.Config(group_size=2, in_features=1, out_features=1, num_linears=2),
            w2=GroupedLinear.Config(group_size=2, in_features=1, out_features=1),
            token_dispatcher=AscMoonEPTokenDispatcher.Config(
                num_experts=2, top_k=1, num_max_tokens_per_rank=2, absorb_router_scores=absorb
            ),
        )
        .build()
        .bfloat16()
    )
    with torch.no_grad():
        experts.w13.weight.flatten().copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        experts.w2.weight.flatten().copy_(torch.tensor([5.0, 6.0]))
    dispatcher = experts.token_dispatcher
    assert (dispatcher.hidden_dim, dispatcher.expert_hidden_dim) == (1, 1)
    handle = moonep_ops.MoonEPBufferHandle(_WeightBuffer())
    monkeypatch.setattr(AscMoonEPTokenDispatcher, "_moonep_buffer_cache", handle)
    mesh = types.SimpleNamespace(size=lambda: 2)
    monkeypatch.setattr("torchtitan_npu.override.common.token_dispatcher.get_deepep_group", lambda ep_mesh: mesh)
    with monkeypatch.context() as init:
        init.setattr(AscMoonEPTokenDispatcher, "ep_mesh", property(lambda self: mesh))
        dispatcher.init_buffer()

    def unexpected_mesh_access(self):
        pytest.fail("dispatch must reuse the EP size cached during init_buffer")

    monkeypatch.setattr(AscMoonEPTokenDispatcher, "ep_mesh", property(unexpected_mesh_access))

    # Tokens are already ordered by replica slot. Only the two replicas receive rows.
    expert_ids = torch.tensor([[1], [0]])
    cu = torch.tensor([0, 0, 1, 2], dtype=torch.int32)
    copies = torch.tensor([[1, 0], [-1, -1]], dtype=torch.int32)
    state = _FakeMoonepPlan(expert_ids, cu, copies, expert_ids, expert_ids)

    def plan(counts, ids, num_ranks, buffer):
        assert num_ranks == 2 and buffer is handle
        torch.testing.assert_close(ids, expert_ids)
        return ids, cu, copies, moonep_ops.MoonEPPlanHandle(state)

    def grouped_mm(self, *, input_RI, weight_EOI, offsets_E):
        assert offsets_E.tolist() == [0, 0, 1, 2]
        return torch.bmm(weight_EOI[2:], input_RI.unsqueeze(-1)).squeeze(-1)

    def dispatch(x, scores, *_):
        return x, scores.flatten(), moonep_ops.MoonEPDispatchHandle(object())

    calls, _ = cpu_moonep_kernels
    monkeypatch.setattr(moonep_ops, "plan", plan)
    monkeypatch.setattr(moonep_ops, "dispatch", dispatch)
    monkeypatch.setattr(GroupedLinear, "_grouped_mm", grouped_mm)
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")

    x = torch.tensor([[0.5], [1.0]], dtype=torch.bfloat16)
    experts.configure_remat_regions(["w2.grouped_mm"])
    scores = torch.tensor([[0.5], [0.25]], requires_grad=True)
    routing = {t.data_ptr() for t in (cu, copies, expert_ids, scores)}

    def pack(tensor):
        if remat.current_saved_tensor_info().kind is remat.SavedTensorKind.BACKWARD:
            assert tensor.data_ptr() not in routing
        return tensor.detach()

    actual = remat.checkpoint(saved_tensors_hooks=(pack, lambda t: t))(experts)(
        x, scores, expert_ids, torch.tensor([1, 1])
    )
    w13, w2 = experts.w13.weight, experts.w2.weight
    gate, up = w13[[1, 0], :, 0, :].unbind(1)
    hidden = torch.nn.functional.silu(x * gate) * (x * up)
    down = w2[[1, 0], 0, :]
    expected = (hidden.float() * scores).bfloat16() * down if absorb else (hidden * down) * scores.bfloat16()
    inputs = (scores, w13, w2)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs))
    assert sum(call[0] == "combine" for call in calls) == (1 if absorb else 2)
    backward_handles = [call[2] for call in calls if call[0] == "combine_backward"]
    assert backward_handles == [calls[0][2]]


def test_combine_backward_accepts_none_grad(moonep_ops):
    assert moonep_ops._combine_backward(None, None) == (None,) * 8


def test_moonep_prefetch_rejects_non_bf16_and_quantized_weights(moonep_ops):
    from torchtitan.models.common.linear import GroupedLinear

    from torchtitan_npu.override.common.moonep import MoonEPRoutedExperts
    from torchtitan_npu.override.common.token_dispatcher import AscMoonEPTokenDispatcher

    experts = (
        MoonEPRoutedExperts.Config(
            w13=GroupedLinear.Config(group_size=2, in_features=1, out_features=1, num_linears=2),
            w2=GroupedLinear.Config(group_size=2, in_features=1, out_features=1),
            token_dispatcher=AscMoonEPTokenDispatcher.Config(num_experts=2, top_k=1, num_max_tokens_per_rank=2),
        )
        .build()
        .bfloat16()
    )
    dispatcher = experts.token_dispatcher
    dispatcher._moonep_buffer = moonep_ops.MoonEPBufferHandle(_WeightBuffer())
    plan_handle = moonep_ops.MoonEPPlanHandle()

    with pytest.raises(ValueError, match="plain BF16 tensors"):
        dispatcher.prefetch_expert_weights((experts.w13.weight.float(), experts.w2.weight), plan_handle)

    class FakeQuantizedTensor(torch.Tensor):
        pass

    FakeQuantizedTensor.__module__ = "torchao_npu.quantized_tensors.fake"
    quantized_w13 = torch.Tensor._make_subclass(FakeQuantizedTensor, experts.w13.weight.detach(), False)
    with pytest.raises(ValueError, match="raw quantized tensor"):
        dispatcher.prefetch_expert_weights((quantized_w13, experts.w2.weight), plan_handle)
