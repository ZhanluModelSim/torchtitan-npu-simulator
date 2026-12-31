# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU unit tests for asynchronous remat activation offloading."""

from __future__ import annotations

import contextlib
import copy
import types
from dataclasses import dataclass, field
from typing import Any, cast

import pytest
import torch
import torch_remat as remat
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.base.module import Module

from torchtitan_npu.extensions.cpu_offload.activation_offload import (
    _NPU_BASE_FORMATS,
    ActivationOffloader,
    ActivationOffloadManager,
    BlockRematOverride,
    BlockRematPolicy,
    OffloadedActivationRemat,
    OffloadedDefaultRemat,
    OffloadedFullRemat,
    _NpuBackend,
    _parameter_storages,
    _PinnedBufferPool,
    configure_offload,
)
from torchtitan_npu.extensions.novaswap.storage.pinned_cpu_memory_pool import (
    CpuMemoryPool,
    PinnedCpuStorage,
)

pytestmark = pytest.mark.cpu


@pytest.fixture(autouse=True)
def _cpu_checkpoint_default_device(monkeypatch: pytest.MonkeyPatch) -> None:
    # CPU-only checkpoint inputs otherwise inherit the registered NPU backend and
    # trigger torch_npu aclInit during autocast setup on CPU-only CI runners.
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")


@dataclass
class _FakeEvent:
    stream_name: str
    event_id: int
    completed: bool = True

    def query(self) -> bool:
        return self.completed

    def synchronize(self) -> None:
        self.completed = True


@dataclass
class _FakeStream:
    name: str
    trace: list[str]
    next_event_id: list[int] = field(default_factory=lambda: [0])

    def wait_stream(self, other: _FakeStream) -> None:
        self.trace.append(f"{self.name}.wait_stream({other.name})")

    def record_event(self) -> _FakeEvent:
        self.next_event_id[0] += 1
        ev = _FakeEvent(self.name, self.next_event_id[0])
        self.trace.append(f"{self.name}.record_event({ev.event_id})")
        return ev

    def wait_event(self, event: _FakeEvent) -> None:
        self.trace.append(f"{self.name}.wait_event({event.stream_name}:{event.event_id})")

    def synchronize(self) -> None:
        self.trace.append(f"{self.name}.synchronize()")


class _FakeCpuBackend:
    supports_pin_memory = False

    def __init__(self) -> None:
        self.trace: list[str] = []
        self._event_counter = [0]
        self._stream_idx = 0
        self.compute_stream = _FakeStream("compute", self.trace, self._event_counter)
        self.active_stream = self.compute_stream

    def new_stream(self, device: torch.device | None = None) -> _FakeStream:
        name = "offload" if self._stream_idx == 0 else f"reload{self._stream_idx - 1}"
        self._stream_idx += 1
        return _FakeStream(name, self.trace, self._event_counter)

    def current_stream(self, device: torch.device | None = None) -> _FakeStream:
        return self.active_stream

    @contextlib.contextmanager
    def stream_ctx(self, stream: _FakeStream):
        prev, self.active_stream = self.active_stream, stream
        try:
            yield
        finally:
            self.active_stream = prev

    def record_stream(self, _tensor: torch.Tensor, stream: _FakeStream) -> None:
        self.trace.append(f"record_stream({stream.name})")

    def is_supported_tensor(self, tensor: torch.Tensor) -> tuple[bool, str]:
        if type(tensor) is not torch.Tensor or tensor.device.type != "cpu":
            return False, "not a plain CPU tensor"
        return True, ""

    def resolve_device(self, model_part: nn.Module) -> torch.device:
        return torch.device("cpu")


class _ToyBlock(Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.attn_proj = nn.Linear(dim, dim * 3, bias=False)
        self.ffn_w13 = nn.Linear(dim, dim * 2, bias=False)
        self.ffn_w2 = nn.Linear(dim, dim, bias=False)

    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.attn_proj(x).chunk(3, dim=-1)
        return (q * k).tanh() + v

    def _w13(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.ffn_w13(x).chunk(2, dim=-1)
        return torch.nn.functional.silu(a) * b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = remat.region(
            self._attention,
            self.remat_region_name("attention.inner_attention"),
            recompute=self.remat_should_recompute("attention.inner_attention"),
        )(x)
        remat.recompute_needs_tensor(attn_out)
        h = x + attn_out
        mid = remat.region(
            self._w13,
            self.remat_region_name("feed_forward.w13"),
            recompute=self.remat_should_recompute("feed_forward.w13"),
        )(h)
        ffn_out = remat.region(
            self.ffn_w2,
            self.remat_region_name("feed_forward.w2"),
            recompute=self.remat_should_recompute("feed_forward.w2"),
        )(mid)
        return remat.region(torch.add, self.remat_region_name("residual"), recompute=False)(h, ffn_out)


class _ToyModel(Module):
    def __init__(self, num_layers: int = 4, dim: int = 8, *, with_head: bool = False) -> None:
        super().__init__()
        self.layers = nn.ModuleDict({str(i): _ToyBlock(dim) for i in range(num_layers)})
        self.lm_head = nn.Linear(dim, dim, bias=False) if with_head else None
        self.extra_leaf = nn.Parameter(torch.randn(dim)) if with_head else None
        self.return_leaf = False

    def forward(self, x: torch.Tensor) -> Any:
        for block in self.layers.values():
            x = block(x)
        if self.lm_head is not None:
            x = self.lm_head(x)
        return (x, self.extra_leaf) if self.return_leaf else x


def _make_config(
    *,
    remat_cfg: Any = None,
    compile_cfg: Any = None,
    local_compile_regions: Any = None,
    block_compile: Any = None,
    pipeline_parallel_degree: int = 1,
    **training_kwargs: Any,
) -> Any:
    defaults: dict[str, Any] = {
        "enable_activation_offload": True,
        "activation_offload_min_bytes": 1,
        "activation_offload_block_input": True,
        "activation_offload_regions": [],
        "activation_offload_keep_last_n_blocks": 1,
        "activation_offload_block_overrides": [],
    }
    defaults.update(training_kwargs)
    return types.SimpleNamespace(
        activation_remat=FullActivationRematConfig() if remat_cfg is None else remat_cfg,
        compile=compile_cfg,
        model=types.SimpleNamespace(local_compile_regions=local_compile_regions, block_compile=block_compile),
        parallelism=types.SimpleNamespace(pipeline_parallel_degree=pipeline_parallel_degree),
        training=types.SimpleNamespace(**defaults),
    )


def _attach_offload(
    model: Module,
    policy: OffloadedFullRemat | OffloadedDefaultRemat | OffloadedActivationRemat | None = None,
    **manager_kwargs: Any,
) -> tuple[OffloadedFullRemat | OffloadedDefaultRemat | OffloadedActivationRemat, _FakeCpuBackend]:
    backend = manager_kwargs.pop("backend", None) or _FakeCpuBackend()
    pol = OffloadedFullRemat() if policy is None else policy
    pol.manager = ActivationOffloadManager(min_tensor_bytes=1, backend=backend, **manager_kwargs)
    pol.apply(model)
    return pol, backend


def _run_parity(
    ref: nn.Module,
    off: nn.Module,
    x: torch.Tensor,
    *,
    manager: ActivationOffloadManager,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_ref = x.detach().clone().requires_grad_(True)
    x_off = x.detach().clone().requires_grad_(True)
    ref_loss = ref(x_ref).pow(2).sum()
    ref_loss.backward()
    with manager.microbatch():
        off_loss = off(x_off).pow(2).sum()
        off_loss.backward()
    torch.testing.assert_close(off_loss, ref_loss, rtol=rtol, atol=atol)
    assert x_off.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x_off.grad, x_ref.grad, rtol=rtol, atol=atol)
    for p_off, p_ref in zip(off.parameters(), ref.parameters(), strict=True):
        assert p_off.grad is not None and p_ref.grad is not None
        torch.testing.assert_close(p_off.grad, p_ref.grad, rtol=rtol, atol=atol)
    return off_loss, ref_loss


def test_fullac_parity_prefetch_last_block_residency_and_steady_state() -> None:
    torch.manual_seed(0)
    ref = _ToyModel(num_layers=4, dim=8)
    off = copy.deepcopy(ref)
    policy, backend = _attach_offload(off, offload_block_input=True, keep_last_n_blocks=1)
    offloader = policy.manager.offloaders[0]

    packed_fqns: list[str] = []
    orig_pack = offloader._pack

    def _spy_pack(group: Any, block: nn.Module | None, tensor: torch.Tensor) -> Any:
        packed_fqns.append(group.module_fqn)
        return orig_pack(group, block, tensor)

    offloader._pack = _spy_pack  # type: ignore[method-assign]

    x = torch.randn(4, 8)
    x_ref, x_off = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    ref_loss = ref(x_ref).pow(2).sum()
    ref_loss.backward()

    with policy.manager.microbatch():
        off_loss = off(x_off).pow(2).sum()
        assert offloader._resident_tail_fqns == {"layers.3"} and "layers.3" in packed_fqns
        assert offloader.forward_stats.d2h_count == 2 and offloader.forward_stats.offloaded_bytes == 2 * x.nbytes
        assert offloader.forward_stats.skipped_bytes.get("model-part input") == x.nbytes
        assert offloader.forward_stats.skipped_bytes.get("block input not selected") == x.nbytes
        fwd_len = len(backend.trace)
        off_loss.backward()
    bwd_trace = backend.trace[fwd_len:]
    assert offloader.forward_stats.h2d_count == 2 and not offloader.forward_stats.still_resident_bytes
    assert next(i for i, e in enumerate(bwd_trace) if e.startswith("reload0.record_event(")) < next(
        i for i, e in enumerate(bwd_trace) if e.startswith("compute.wait_event(reload0:")
    )
    torch.testing.assert_close(off_loss, ref_loss)
    assert x_off.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x_off.grad, x_ref.grad)

    # Step 2: steady-state skips saved_tensors_hooks on resident tail and keeps peak_bytes flat.
    assert offloader._host_buffers is not None
    peak_step1 = offloader._host_buffers.peak_bytes
    packed_fqns.clear()
    ref.zero_grad(set_to_none=True)
    off.zero_grad(set_to_none=True)
    _run_parity(ref, off, torch.randn(4, 8), manager=policy.manager)
    assert "layers.3" not in packed_fqns and "layers.1" in packed_fqns
    assert offloader._host_buffers.peak_bytes == peak_step1
    policy.manager.close()


def test_offload_last_block_prefetch_record_stream_and_mixed_leaf_output() -> None:
    torch.manual_seed(7)
    ref = _ToyModel(num_layers=3, dim=8, with_head=True)
    off = copy.deepcopy(ref)
    policy, backend = _attach_offload(off, offload_block_input=True, keep_last_n_blocks=0)
    offloader = policy.manager.offloaders[0]

    x_ref = torch.randn(4, 8, requires_grad=True)
    x_off = x_ref.detach().clone().requires_grad_(True)
    ref_loss = ref(x_ref).pow(2).sum()
    ref_loss.backward()

    with policy.manager.microbatch():
        off_loss = off(x_off).pow(2).sum()
        assert offloader._resident_tail_fqns == set() and offloader.forward_stats.d2h_count == 2
        assert "record_stream(offload)" in backend.trace
        fwd_len = len(backend.trace)
        off_loss.backward()
    bwd_trace = backend.trace[fwd_len:]
    assert offloader.forward_stats.h2d_count == 2 and "record_stream(reload0)" in bwd_trace
    assert next(i for i, e in enumerate(bwd_trace) if e.startswith("reload0.record_event(")) < next(
        i for i, e in enumerate(bwd_trace) if e.startswith("compute.wait_event(reload0:")
    )
    torch.testing.assert_close(off_loss, ref_loss)
    assert x_off.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x_off.grad, x_ref.grad)

    # Mixed tuple output with a leaf parameter still registers prefetch on the non-leaf grad_fn.
    off.return_leaf = True
    with policy.manager.microbatch():
        out, leaf = off(torch.randn(4, 8, requires_grad=True))
        (out.pow(2).sum() + leaf.sum()).backward()
    assert offloader.forward_stats.d2h_count == 2 and offloader.forward_stats.h2d_count == 2
    policy.manager.close()


def test_keep_last_n_blocks_and_wildcard_region_overrides() -> None:
    tail_model = _ToyModel(num_layers=4, dim=8)
    pol_tail, _ = _attach_offload(
        tail_model,
        keep_last_n_blocks=2,
        block_overrides=[BlockRematOverride(blocks=["layers.3"], offload_block_input=True)],
    )
    tail_model(torch.randn(4, 8, requires_grad=True)).sum().backward()
    off_tail = pol_tail.manager.offloaders[0]
    assert off_tail._resident_tail_fqns == {"layers.2"} and off_tail.forward_stats.d2h_count == 2
    pol_tail.manager.close()

    torch.manual_seed(1)
    ref = _ToyModel(num_layers=3, dim=8)
    off = copy.deepcopy(ref)
    pol_wc, _ = _attach_offload(
        off,
        OffloadedActivationRemat(save_regions=["*attention*"]),
        offload_regions=["*"],
        block_overrides=[BlockRematOverride(blocks=["layers.1"], offload_regions=[])],
    )
    _run_parity(ref, off, torch.randn(4, 8), manager=pol_wc.manager)
    off_wc = pol_wc.manager.offloaders[0]
    assert off_wc.forward_stats.d2h_count == 2 and off_wc.forward_stats.h2d_count == 2
    pol_wc.manager.close()


def test_pinned_buffer_pool_shared_storage_reuse_drain_and_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    shared_pool = CpuMemoryPool(max_cached_bytes=0, slab_default_bytes=4096, alignment_bytes=512, pin_memory=False)
    monkeypatch.setattr(PinnedCpuStorage, "_pool", shared_pool)
    monkeypatch.setattr(PinnedCpuStorage, "_use_pool", True)
    monkeypatch.setattr(PinnedCpuStorage, "_owners", {})

    backend = _FakeCpuBackend()
    backend.supports_pin_memory = True
    pool = _PinnedBufferPool(backend)
    s_off, s_rel = backend.new_stream(), backend.new_stream()

    b1 = pool.acquire(640, s_off)
    pool.release(b1, s_rel.record_event())
    b2 = pool.acquire(640, s_off)
    assert b2 is b1 and b2.shape == (640,) and shared_pool.stats()["alloc_requests"] == 1
    assert any(e.startswith("offload.wait_event(reload0:") for e in backend.trace)

    ev_pending = s_rel.record_event()
    ev_pending.completed = False
    pool.release(pool.acquire(700, s_off), ev_pending)
    assert pool.drain_free() == 1 and ev_pending.completed
    assert shared_pool.stats()["frees"] == 1 and pool.allocated_bytes == 640

    pool.clear()
    assert pool.allocated_bytes == 0 and shared_pool.stats()["active_bytes"] == 0 and not PinnedCpuStorage._owners

    cpu_backend = _FakeCpuBackend()
    cpu_pool = _PinnedBufferPool(cpu_backend)
    c_off, c_rel = cpu_backend.new_stream(), cpu_backend.new_stream()
    c1 = cpu_pool.acquire(256, c_off)
    cpu_pool.release(c1, c_rel.record_event())
    assert cpu_pool.acquire(256, c_off) is c1 and shared_pool.stats()["active_bytes"] == 0
    cpu_pool.clear()


def test_inplace_modification_raises_version_error() -> None:
    model = _ToyModel(num_layers=3, dim=8)
    policy, _ = _attach_offload(model)
    captured: list[torch.Tensor] = []
    model.layers["1"].register_forward_pre_hook(lambda _m, args: captured.append(args[0]))

    loss = model(torch.randn(4, 8, requires_grad=True)).sum()
    captured[0].detach().add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()
    policy.manager.close()


def test_block_compile_offload_parity_and_parameter_filtering() -> None:
    torch.manual_seed(123)
    ref = _ToyModel(num_layers=3, dim=16)
    off = copy.deepcopy(ref)
    ActivationRematConfig(save_regions=["*attention*"]).apply(ref)
    policy = configure_offload(
        _make_config(
            remat_cfg=ActivationRematConfig(save_regions=["*attention*"]),
            block_compile=object(),
            activation_offload_regions=["*"],
        )
    )
    policy.manager.backend = _FakeCpuBackend()
    policy.apply(off)
    for model in (ref, off):
        for block in model.layers.values():
            block.compile(backend="aot_eager", fullgraph=True, dynamic=False)

    _run_parity(ref, off, torch.randn(8, 16), manager=policy.manager)
    offloader = policy.manager.offloaders[0]
    assert offloader._resident_tail_fqns == {"layers.2"}
    assert {"block input", "compiled save region"} <= set(offloader.forward_stats.offloaded_bytes_by_region)
    assert offloader.forward_stats.h2d_count == offloader.forward_stats.d2h_count
    policy.manager.close()

    # Under block_compile with offload_regions=[], parameters must not be counted in skipped_bytes.
    param_model = _ToyModel(num_layers=3, dim=16)
    pol_p = configure_offload(
        _make_config(remat_cfg=FullActivationRematConfig(), block_compile=object(), activation_offload_regions=[])
    )
    pol_p.manager.backend = _FakeCpuBackend()
    pol_p.apply(param_model)
    for block in param_model.layers.values():
        block.compile(backend="aot_eager", fullgraph=True, dynamic=False)
    param_model(torch.randn(8, 16, requires_grad=True)).square().sum().backward()
    off_p = pol_p.manager.offloaders[0]
    param_ptrs = {p.untyped_storage().data_ptr() for p in param_model.parameters()}
    assert off_p.forward_stats._skipped_storages.isdisjoint(param_ptrs)
    assert "compiled save region not selected" not in off_p.forward_stats.skipped_bytes
    pol_p.manager.close()


def test_configure_offload_validation_and_policy_mapping() -> None:
    assert isinstance(configure_offload(_make_config(remat_cfg=FullActivationRematConfig())), OffloadedFullRemat)
    assert isinstance(configure_offload(_make_config(remat_cfg=DefaultActivationRematConfig())), OffloadedDefaultRemat)
    p_custom = configure_offload(_make_config(remat_cfg=ActivationRematConfig(save_regions=["*attn*"])))
    assert isinstance(p_custom, OffloadedActivationRemat) and p_custom.save_regions == ["*attn*"]
    assert isinstance(
        configure_offload(_make_config(block_compile=object(), activation_offload_regions=["*"])), OffloadedFullRemat
    )

    @dataclass(kw_only=True, slots=True)
    class _CustomFullRemat(FullActivationRematConfig):
        def apply(self, model: Module, *, saved_tensors_hooks: Any = None) -> None:
            raise AssertionError("custom apply must not be silently replaced")

    invalid_cases: list[tuple[str, dict[str, Any]]] = [
        ("block_compile", {"block_compile": object(), "activation_offload_regions": ["attention.*"]}),
        ("ActivationRematConfig", {"remat_cfg": object()}),
        ("custom subclass '_CustomFullRemat' is not supported", {"remat_cfg": _CustomFullRemat()}),
        ("compile must be None", {"compile_cfg": object()}),
        ("local_compile_regions", {"local_compile_regions": ["attn"]}),
        ("pipeline parallelism", {"pipeline_parallel_degree": 2}),
        ("nothing is selected", {"activation_offload_block_input": False, "activation_offload_regions": []}),
    ]
    for pattern, kwargs in invalid_cases:
        with pytest.raises(ValueError, match=pattern):
            configure_offload(_make_config(**kwargs))

    with pytest.raises(TypeError, match="BlockRematOverride"):
        ActivationOffloadManager(block_overrides=[{"blocks": ["layers.0"]}])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="BlockRematOverride"):
        configure_offload(
            _make_config(block_compile=object(), activation_offload_block_overrides=[{"blocks": ["layers.0"]}])
        )

    for pattern, remat_cfg, override in [
        (
            "fixed remat policy",
            FullActivationRematConfig(),
            BlockRematOverride(blocks=["layers.0"], save_regions=["*"]),
        ),
        (
            "Unknown block FQN",
            ActivationRematConfig(save_regions=[]),
            BlockRematOverride(blocks=["layers.99"], offload_block_input=False),
        ),
    ]:
        pol = configure_offload(_make_config(remat_cfg=remat_cfg, activation_offload_block_overrides=[override]))
        with pytest.raises(ValueError, match=pattern):
            pol.apply(_ToyModel(num_layers=2, dim=4))

    if not hasattr(remat.SavedTensorInfo, "region"):
        pol_reg = configure_offload(
            _make_config(remat_cfg=DefaultActivationRematConfig(), activation_offload_regions=["attention.*"])
        )
        with pytest.raises(RuntimeError, match=r"SavedTensorInfo\.region"):
            pol_reg.apply(_ToyModel(num_layers=2, dim=4))

    plain = nn.Sequential(nn.Linear(4, 4))
    offloader = ActivationOffloader(
        plain, block_policy_fn=lambda _fqn: BlockRematPolicy([], []), backend=_FakeCpuBackend()
    )
    with pytest.raises(RuntimeError, match="no checkpointed blocks"):
        plain(torch.randn(2, 4, requires_grad=True))
    offloader.close()


def test_fsdp_copy_in_stream_ordering_and_close_idempotency(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _ToyModel(num_layers=3, dim=8)
    backend = _FakeCpuBackend()
    fsdp_stream = _FakeStream("fsdp_copy_in", backend.trace, backend._event_counter)
    monkeypatch.setattr(
        "torchtitan_npu.extensions.cpu_offload.activation_offload._get_fsdp_copy_in_stream",
        lambda _m: fsdp_stream,
    )
    policy, _ = _attach_offload(model, backend=backend)
    model(torch.randn(4, 8, requires_grad=True)).sum().backward()
    assert "reload0.wait_stream(fsdp_copy_in)" in backend.trace

    policy.manager.close()
    policy.manager.close()
    with pytest.raises(RuntimeError, match="closed"), policy.manager.microbatch():
        pass


def test_five_replica_recipe_rejects_empty_placement_before_model(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchtitan_npu_recipes.models import deepseek_v4_1_packed_64k as recipe

    placement = tmp_path / "placement.json"
    placement.write_text("[[], [[-1,-1,-1,-1,-1]]]")
    monkeypatch.setenv("EXPERT_PLACEMENT_PATH", str(placement))
    monkeypatch.setattr(recipe, "owner", lambda **kwargs: pytest.fail("constructed model for an empty placement"))
    with pytest.raises(ValueError, match="replica"):
        recipe.five_replicas()


def test_tensor_filters_npu_formats_params_and_conj_neg_views() -> None:
    assert all(fmt in _NPU_BASE_FORMATS for fmt in (0, 1, 2, 16, 27, 30, 35, 47))
    assert all(fmt not in _NPU_BASE_FORMATS for fmt in (3, 4, 29, 32))

    lin = nn.Linear(8, 8)
    assert {lin.weight.untyped_storage().data_ptr(), lin.bias.untyped_storage().data_ptr()} <= _parameter_storages(lin)

    npu_backend = _NpuBackend()
    for view in (torch.randn(4, 4, dtype=torch.complex64).conj(), torch._neg_view(torch.randn(4, 4))):
        supported, reason = npu_backend.is_supported_tensor(view)
        assert not supported and "conjugated or negated" in reason

    torch.manual_seed(17)
    ref = _ToyModel(num_layers=3, dim=8)
    off = copy.deepcopy(ref)
    for model in (ref, off):
        model.layers["1"].register_forward_pre_hook(lambda _m, args: (torch._neg_view(args[0]),))
    FullActivationRematConfig().apply(ref)
    policy, _ = _attach_offload(off)
    _run_parity(ref, off, torch.randn(4, 8), manager=policy.manager, rtol=0, atol=0)
    offloader = policy.manager.offloaders[0]
    assert offloader.forward_stats.d2h_count == 0
    assert "conjugated or negated view" in offloader.forward_stats.skipped_bytes
    policy.manager.close()


def test_exceptions_and_skipped_backward_reclaim_host_buffers() -> None:
    torch.manual_seed(11)
    model = _ToyModel(num_layers=4, dim=8)
    policy, _ = _attach_offload(model)
    offloader = policy.manager.offloaders[0]

    # 1. Forward exception releases layer.1 buffer and preserves _first_forward_logged=False.
    armed = [True]
    orig_l2 = model.layers["2"].forward
    model.layers["2"].forward = lambda *a, **kw: (  # type: ignore[method-assign]
        (_ for _ in ()).throw(RuntimeError("injected forward failure"))
        if armed[0] and not armed.__setitem__(0, False)
        else orig_l2(*a, **kw)
    )
    x = torch.randn(4, 8, requires_grad=True)
    with pytest.raises(RuntimeError, match="injected forward failure"):
        model(x)
    assert not offloader._first_forward_logged and offloader._previous_group is None
    assert offloader._pending_trigger is None and offloader._active_groups == []
    assert offloader._host_buffers is not None and sum(len(q) for q in offloader._host_buffers._free.values()) == 1

    with policy.manager.microbatch():
        model(x).pow(2).sum().backward()
    assert offloader._first_forward_logged and offloader._host_buffers.peak_bytes == 2 * x.nbytes

    # 2. Skipped backward & 3. midway backward exception inside microbatch() both reclaim host buffers.
    with policy.manager.microbatch():
        _ = model(torch.randn(2, 4, 8, requires_grad=True))
    assert offloader.forward_stats.d2h_count == 2 and offloader.forward_stats.h2d_count == 0
    assert offloader._host_buffers.allocated_bytes == 0 and not offloader._pending_groups

    handle = model.layers["2"].register_full_backward_pre_hook(
        lambda _m, _go: (_ for _ in ()).throw(RuntimeError("boom during backward"))
    )
    try:
        with pytest.raises(RuntimeError, match="boom during backward"), policy.manager.microbatch():
            model(torch.randn(2, 4, 8, requires_grad=True)).square().mean().backward()
    finally:
        handle.remove()
    assert offloader._host_buffers.allocated_bytes == 0 and not offloader._pending_groups

    with policy.manager.microbatch():
        model(torch.randn(2, 4, 8, requires_grad=True)).square().mean().backward()
    assert offloader.forward_stats.d2h_count == 2 and offloader.forward_stats.h2d_count == 2
    policy.manager.close()


def test_checkpoint_fsdp_views_and_saved_alias_preserve_values_and_gradients() -> None:
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import RegisterPostBackwardFunction

    class _FsdpRematBlock(Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(8, 8)
            self.backward_count = 0

        def post_backward(self) -> None:
            self.backward_count += 1

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return self.linear(value).tanh()

    class _FsdpRematStack(Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleDict({str(i): _FsdpRematBlock() for i in range(4)})

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            for block in self.layers.values():
                value = block(cast("tuple[torch.Tensor, ...]", RegisterPostBackwardFunction.apply(block, value))[0])
            return value

    torch.manual_seed(41)
    ref_fsdp = _FsdpRematStack()
    cand_fsdp = copy.deepcopy(ref_fsdp)
    FullActivationRematConfig().apply(ref_fsdp)
    pol_fsdp, _ = _attach_offload(cand_fsdp)
    _run_parity(
        ref_fsdp, cand_fsdp, torch.linspace(-0.9, 0.8, 32).reshape(4, 8), manager=pol_fsdp.manager, rtol=0, atol=0
    )
    off_fsdp = pol_fsdp.manager.offloaders[0]
    assert off_fsdp.forward_stats.d2h_count == 2 and off_fsdp.forward_stats.h2d_count == 2
    assert not off_fsdp.forward_stats.still_resident_bytes
    assert [cast("_FsdpRematBlock", b).backward_count for b in cand_fsdp.layers.values()] == [1, 1, 1, 1]
    pol_fsdp.manager.close()

    # Cross-block saved slice alias stays intact across forward and backward offload/reload.
    torch.manual_seed(23)
    ref_al = _ToyModel(num_layers=4, dim=8)
    off_al = copy.deepcopy(ref_al)
    FullActivationRematConfig().apply(ref_al)
    pol_al, _ = _attach_offload(off_al)
    saved: list[tuple[torch.Tensor, torch.Tensor]] = []
    off_al.layers["1"].register_forward_pre_hook(
        lambda _m, args: saved.append((args[0].detach()[:, 1:3, :], args[0].detach()[:, 1:3, :].clone()))
    )
    _run_parity(ref_al, off_al, torch.randn(2, 4, 8), manager=pol_al.manager, rtol=0, atol=0)
    assert len(saved) >= 1 and all(torch.equal(v, snap) for v, snap in saved)
    off_a = pol_al.manager.offloaders[0]
    assert off_a.forward_stats.d2h_count == 2 and off_a.forward_stats.h2d_count == 2
    pol_al.manager.close()


def test_variable_input_sizes_reclaim_stale_and_reuse_bounded_slack(monkeypatch: pytest.MonkeyPatch) -> None:
    shared_pool = CpuMemoryPool(max_cached_bytes=0, slab_default_bytes=16384, alignment_bytes=512, pin_memory=False)
    monkeypatch.setattr(PinnedCpuStorage, "_pool", shared_pool)
    monkeypatch.setattr(PinnedCpuStorage, "_use_pool", True)
    monkeypatch.setattr(PinnedCpuStorage, "_owners", {})

    # 1. Pool-level: bounded-slack reuse (<= 25%), oversized non-hoarding, and non-blocking stale reclamation.
    pool_backend = _FakeCpuBackend()
    pool_backend.supports_pin_memory = True
    pool = _PinnedBufferPool(pool_backend)
    s_off, s_rel = pool_backend.new_stream(), pool_backend.new_stream()

    pool.begin_epoch()
    b_big = pool.acquire(1024, s_off)
    pool.release(b_big, s_rel.record_event())

    pool.begin_epoch()
    b_view = pool.acquire(900, s_off)
    assert b_view.shape == (900,) and shared_pool.stats()["alloc_requests"] == 1
    assert any(e.startswith("offload.wait_event(reload0:") for e in pool_backend.trace)
    ev_inflight = s_rel.record_event()
    ev_inflight.completed = False
    pool.release(b_view, ev_inflight)

    # Shrinking beyond 25% slack allocates a right-sized buffer; in-flight older buffer is not reclaimed early.
    pool.begin_epoch()
    b_small = pool.acquire(512, s_off)
    assert b_small.shape == (512,) and shared_pool.stats()["alloc_requests"] == 2
    assert pool.reclaim_stale() == 0 and pool.allocated_bytes == 1024 + 512
    ev_inflight.completed = True
    assert pool.reclaim_stale() == 1 and pool.allocated_bytes == 512
    pool.release(b_small, s_rel.record_event())
    pool.clear()
    assert not any("synchronize" in entry for entry in pool_backend.trace)
    assert shared_pool.stats()["active_bytes"] == 0

    # 2. End-to-end: continuously changing input sizes with normal backward must not accumulate old sizes.
    torch.manual_seed(31)
    ref = _ToyModel(num_layers=4, dim=16)
    off = copy.deepcopy(ref)
    FullActivationRematConfig().apply(ref)
    backend = _FakeCpuBackend()
    backend.supports_pin_memory = True
    policy, _ = _attach_offload(off, backend=backend, offload_block_input=True, keep_last_n_blocks=1)
    offloader = policy.manager.offloaders[0]

    step_rows = (4, 6, 8, 10, 12, 14)
    step_offload_bytes: list[int] = []
    for rows in step_rows:
        x = torch.randn(rows, 16)
        step_offload_bytes.append(2 * x.nbytes)
        ref.zero_grad(set_to_none=True)
        off.zero_grad(set_to_none=True)
        _run_parity(ref, off, x, manager=policy.manager)
        assert offloader.forward_stats.d2h_count == 2 and offloader.forward_stats.h2d_count == 2

    assert offloader._host_buffers is not None
    # Only the latest step sizes remain cached; historical sizes were returned to PinnedCpuStorage.
    assert offloader._host_buffers.allocated_bytes == step_offload_bytes[-1]
    assert offloader._host_buffers.peak_bytes <= step_offload_bytes[-2] + step_offload_bytes[-1]
    assert offloader._host_buffers.peak_bytes < sum(step_offload_bytes)
    assert shared_pool.stats()["active_bytes"] == step_offload_bytes[-1]
    assert not any("synchronize" in entry for entry in backend.trace)

    # Oscillating slightly smaller size reuses the cached buffer without growing pinned memory.
    allocs_before = shared_pool.stats()["alloc_requests"]
    ref.zero_grad(set_to_none=True)
    off.zero_grad(set_to_none=True)
    _run_parity(ref, off, torch.randn(12, 16), manager=policy.manager)
    assert shared_pool.stats()["alloc_requests"] == allocs_before
    assert offloader._host_buffers.allocated_bytes == step_offload_bytes[-1]
    policy.manager.close()
    assert shared_pool.stats()["active_bytes"] == 0


def test_storage_scan_skips_lazy_host_grad_and_protects_ordinary_buffers():
    from torchtitan_npu.models.deepseek_v4_1.engram.host import HostEngramTable

    block = nn.Module()
    block.table = HostEngramTable.Config(
        vocab_size=16,
        layer_id=0,
        ngram_orders=(2,),
        num_heads=1,
        head_vocab_sizes=(11,),
        embedding_dim=4,
        num_embeddings=12,
        require_token_id_map=False,
    ).build()
    block.register_buffer("_pending_sparse_grad", torch.ones(1))
    block.table.register_buffer("metadata_buffer", torch.ones(2), persistent=False)
    for row in (1, 3):
        block.table.accumulate_sparse_gradient(torch.tensor([row]), torch.ones(1, 4))
    storages = _parameter_storages(block)
    assert block.table.weight.data_ptr() in storages
    assert block._pending_sparse_grad.data_ptr() in storages
    assert block.table.metadata_buffer.data_ptr() in storages
    assert block.table._host_buffers()._raw_get("_pending_sparse_grad") is None
    torch.testing.assert_close(block.table.pending_sparse_grad().indices(), torch.tensor([[1, 3]]))
