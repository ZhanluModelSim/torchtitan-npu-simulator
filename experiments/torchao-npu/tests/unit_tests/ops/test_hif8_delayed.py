# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for HiF8 delayed tensor scaling (DTS).

Everything here is schedule logic and tensor-subclass plumbing -- no NPU
kernel and no device is exercised, so this file belongs to the ``cpu`` layer
and runs with the rest of ``tests/unit_tests``:

    bash experiments/torchao-npu/scripts/run_tests.sh cpu -k hif8_delayed

Like that whole layer it still imports ``torch_npu`` (the package, not a
device). The two quantize kernels and the ``torch.npu`` stream APIs are
monkeypatched per test with the CPU references below, the way the Lightning
Indexer's MX tests patch ``npu_dynamic_mx_quant``.

What this does NOT cover, and what an NPU session is still needed for: the
compiled graph (one variant, no recompiles, in-place ``state`` mutation
surviving functionalization), FSDP2's real all-gather, the auxiliary stream
and event lifetime, the cross-rank all-reduce, and every numeric claim about
``npu_quantize`` against ``npu_dynamic_quant``. Green here does not mean
correct.
"""

import contextlib
import types

import pytest
import torch
import torch_npu
from torchao_npu.ops import hif8_delayed
from torchao_npu.quantization.quant_configs import HiF8QuantizeConfig
from torchao_npu.quantization.quant_primitives.hif8 import quantize_hifloat8
from torchao_npu.wrapper_tensors.hif8_wrapper_tensor import HiF8TrainingWeightWrapperTensor

_HIFLOAT8 = torch_npu.hifloat8

# hifloat8's largest representable value, which is what npu_dynamic_quant maps
# an amax to when it is given no dst_type_max. Not what delayed scaling divides
# by -- that is per role, see hif8_delayed._TARGET_MAX.
_DYNAMIC_QUANT_TARGET = 32768.0


def _reference_npu_dynamic_quant(t, dst_type=None, dst_type_max=0.0, quant_mode="pertensor"):
    """CPU reference per-tensor dynamic quantize: scale = amax / dst_type_max."""
    assert quant_mode == "pertensor", quant_mode
    target = dst_type_max or _DYNAMIC_QUANT_TARGET
    amax = torch.linalg.vector_norm(t.float(), float("inf"))
    scale = torch.clamp(amax / target, min=torch.finfo(torch.float32).tiny).reshape(1)
    return torch.round(t.float() / scale).to(torch.int8), scale


def _reference_npu_quantize(x, scale, zero_point, dst_type):
    """CPU reference static quantize against an externally supplied scale."""
    return torch.round(x.float() / scale).to(torch.int8)


class _FakeStream:
    """Stands in for ``torch.npu.Stream`` and for the current stream.

    The real one rejects the CPU device these tensors live on, and the amax
    observation is unconditionally asynchronous, so one has to exist for the
    scheduler to run at all. Ordering is not modelled: on CPU every op has
    already completed by the time it returns, which is exactly what
    :meth:`_FakeEvent.query` reports.
    """

    def wait_stream(self, other) -> None:
        pass


class _FakeEvent:
    def record(self, stream=None) -> None:
        pass

    def query(self) -> bool:
        return True


def _patch_cpu_streams(monkeypatch) -> None:
    """Point ``torch.npu``'s stream APIs at the fakes above for one test.

    Keeps the tests on the same code path production takes -- one auxiliary
    stream, an event per observation, and the in-flight FIFO that keeps the
    observed tensor alive -- rather than a synchronous variant that exists only
    for tests.
    """
    monkeypatch.setattr(torch.npu, "Stream", lambda device=None: _FakeStream())
    monkeypatch.setattr(torch.npu, "Event", _FakeEvent)
    monkeypatch.setattr(torch.npu, "current_stream", lambda device=None: _FakeStream())
    monkeypatch.setattr(torch.npu, "stream", lambda stream: contextlib.nullcontext())


# How many times each quantize kernel ran in the current test -- the way a test
# tells the current- and delayed-scaling paths apart.
_calls = {"npu_dynamic_quant": 0, "npu_quantize": 0}


def _counting(name, reference):
    def kernel(*args, **kwargs):
        _calls[name] += 1
        return reference(*args, **kwargs)

    return kernel


# DTS maps each role's amax to its own target rather than to the format's max,
# so every expected scale below is amax / the target of the role under test.
# Read from the module rather than copied, so a change to the targets moves
# these expectations with it -- what is pinned here is the *mapping*, not the
# numbers.
_A_TARGET = hif8_delayed.role_target(hif8_delayed.ROLE_ACTIVATION)
_W_TARGET = hif8_delayed.role_target(hif8_delayed.ROLE_WEIGHT)
_G_TARGET = hif8_delayed.role_target(hif8_delayed.ROLE_GRAD)


@pytest.fixture(autouse=True)
def _fresh_scaler(monkeypatch):
    """Reset the module-global scaler and swap in counting CPU kernels.

    ``hif8_delayed.enable`` is idempotent by design and refuses a second,
    different interval, so each test has to start from no scaler at all. The
    process-wide optimizer post-step hook cannot be unregistered, which is
    why ``_on_optimizer_step`` tolerates ``_SCALER is None``.

    The quantize kernels and the ``torch.npu`` stream APIs are patched per
    test, like the Lightning Indexer's MX tests do, so the CPU references
    (with a call counter) and the CPU streams are what runs.
    """
    hif8_delayed._SCALER = None
    _patch_cpu_streams(monkeypatch)
    for key in _calls:
        _calls[key] = 0
    monkeypatch.setattr(torch_npu, "npu_dynamic_quant", _counting("npu_dynamic_quant", _reference_npu_dynamic_quant))
    monkeypatch.setattr(torch_npu, "npu_quantize", _counting("npu_quantize", _reference_npu_quantize))
    yield
    hif8_delayed._SCALER = None


def _enable(interval, **kwargs):
    hif8_delayed.enable(interval, **kwargs)
    return hif8_delayed._SCALER


def _state(slots):
    return torch.zeros(slots, dtype=torch.float32)


# ---------------------------------------------------------------------------
# enable() contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interval", [0, 1, -1])
def test_enable_rejects_interval_below_two(interval):
    """Interval 1 is current scaling, i.e. not enabling this at all.

    Installed at interval 1 the scaler would never observe (``observing_now``
    short-circuits on ``interval <= 1``), so the scale would cold-start once
    and then never update -- silently worse than either real mode.
    """
    with pytest.raises(ValueError, match="interval >= 2"):
        hif8_delayed.enable(interval)
    assert not hif8_delayed.enabled()


def test_enable_is_idempotent_and_refuses_a_different_interval():
    scaler = _enable(4)
    hif8_delayed.enable(4)
    assert hif8_delayed._SCALER is scaler
    with pytest.raises(ValueError, match="already enabled"):
        hif8_delayed.enable(8)


def test_amax_history_len_defaults_to_16():
    assert _enable(10).history_len == 16
    hif8_delayed._SCALER = None
    assert _enable(10, amax_history_len=4).history_len == 4


def test_enable_rejects_an_empty_history():
    with pytest.raises(ValueError, match="amax_history_len >= 1"):
        hif8_delayed.enable(4, amax_history_len=0)
    assert not hif8_delayed.enabled()


def test_enable_refuses_a_different_history_len():
    """A second caller must not silently inherit the first caller's window.

    Same reason the interval is pinned.
    """
    _enable(4, amax_history_len=8)
    with pytest.raises(ValueError, match="amax_history_len 8"):
        hif8_delayed.enable(4, amax_history_len=16)


def test_optimizer_hook_is_inert_without_a_scaler():
    """The global hook outlives any scaler, so it must not crash."""
    hif8_delayed._on_optimizer_step(object(), (), {})


# ---------------------------------------------------------------------------
# the interval schedule
# ---------------------------------------------------------------------------


def test_only_the_last_step_of_a_window_observes():
    """One observation per window, on its last step -- no longer a knob.

    Window position 0 is the update step itself, which consumes the history
    rather than adding to it; the positions before the last one are plain
    static-quantize steps.
    """
    scaler = _enable(4)
    observed = []
    for step in range(12):
        scaler.step = step
        observed.append(scaler.observing_now())
    assert observed == [False, False, False, True] * 3


def test_amax_is_observed_on_an_auxiliary_stream():
    """Observation is unconditionally asynchronous, with one aux stream.

    No longer a knob, so this pins the three things that follow from it: the
    stream is created lazily on the first observation rather than at enable();
    there is exactly one of them however many points observe; and each
    observation parks an event plus the observed tensor on the in-flight FIFO,
    which is what keeps that tensor alive until the aux kernel has read it.
    """
    scaler = _enable(4)
    assert scaler._aux is None, "no stream until something is actually observed"

    act_state, weight_state = _state(2), _state(1)
    hif8_delayed.quantize(torch.full((4, 4), 1.0), weight_state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    hif8_delayed.quantize(torch.full((4, 4), 1.0), act_state, hif8_delayed.ROLE_ACTIVATION, _HIFLOAT8)
    assert scaler._aux is None, "the cold start measures inline, it does not observe"

    scaler.step = 3  # the window's last step, the one that observes
    hif8_delayed.quantize(torch.full((4, 4), 2.0), weight_state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    assert scaler._aux is not None
    first = scaler._aux
    hif8_delayed.quantize(torch.full((4, 4), 2.0), act_state, hif8_delayed.ROLE_ACTIVATION, _HIFLOAT8)
    assert scaler._aux is first, "both points share the one stream"
    assert scaler.observations == 2


def test_cold_start_scale_maps_the_amax_to_the_roles_target():
    """Step 0 lands on amax / the role's target, and so differs from CTS.

    It used to be exactly CTS's scale, which made ``interval > 1`` a
    continuation of the CTS run at step 0. The per-role targets end that:
    ``npu_dynamic_quant`` maps the amax to the format's max, DTS maps it to
    the role's target, so the two differ by that ratio from the first step on.
    Pinned here because it is the premise a DTS-vs-CTS loss comparison rests
    on, and it is no longer true.
    """
    _enable(4)
    x = torch.randn(64, 32) * 7.0
    state = _state(1)

    _, dts_scale = hif8_delayed.quantize(x, state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    _, cts_scale = torch_npu.npu_dynamic_quant(x, dst_type=_HIFLOAT8, quant_mode="pertensor")

    amax = torch.linalg.vector_norm(x.float(), float("inf"))
    assert dts_scale.item() == pytest.approx(amax.item() / _W_TARGET, rel=1e-6)
    assert torch.equal(state[0:1], dts_scale), "the stored scale is the one it quantized with"
    assert dts_scale.item() > cts_scale.item(), (
        "a target below the format's max makes the scale larger than CTS's; equal would mean "
        "the per-role targets stopped being applied"
    )


def test_reuse_steps_do_not_recompute_the_scale():
    """Between updates the stored scale is applied verbatim, whatever x does."""
    scaler = _enable(4)
    state = _state(1)
    small = torch.full((16, 16), 0.5)

    _, cold = hif8_delayed.quantize(small, state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    scaler.step = 1  # a reuse step in the middle of the window: no observation
    huge = torch.full((16, 16), 5000.0)
    _, reused = hif8_delayed.quantize(huge, state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)

    assert torch.equal(reused, cold), "a reuse step must not re-derive the scale"
    # ...and the outlier only reaches the history if it is still there on the
    # window's last step, which is the one step that observes.
    scaler.step = 3
    hif8_delayed.quantize(huge, state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    scaler.on_optimizer_step(_LeadOptimizer())  # step -> 4, an update step
    assert state[0].item() == pytest.approx(5000.0 / _W_TARGET, rel=1e-6)


class _LeadOptimizer:
    """Stand-in for the optimizer whose ``step()`` drives the schedule.

    The scaler elects the first optimizer it sees as the lead and never
    re-elects, so one instance reused across calls is what a single real
    optimizer looks like to it.
    """


def test_the_update_reads_the_history_without_clearing_it():
    """An update consumes nothing: the history outlives the window.

    The cold start is the first entry and the window's last step the second,
    so both are in the buffer when the update takes its max.
    """
    scaler = _enable(2)
    state = _state(1)
    lead = _LeadOptimizer()

    hif8_delayed.quantize(torch.full((8, 8), 1.0), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    point = next(iter(scaler.points.values()))
    assert point.hist_pos == 1, "the cold start seeds the history"
    scaler.step = 1
    hif8_delayed.quantize(torch.full((8, 8), 64.0), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    assert point.hist_pos == 2

    scaler.on_optimizer_step(lead)  # -> step 2, an update step
    assert state[0].item() == pytest.approx(64.0 / _W_TARGET, rel=1e-6)
    assert point.hist_pos == 2, "the update must not write to the history"
    assert point.history.tolist()[:2] == [1.0, 64.0], "nor clear what is in it"


def test_the_scale_is_the_max_over_the_whole_history():
    """The reason the history replaced a per-window running max.

    A window whose last step saw a small amax cannot pull the scale down
    while a larger observation is still in the buffer -- which is exactly
    what clipped before, since there is no headroom margin on an updated
    scale.
    """
    scaler = _enable(2, amax_history_len=4)
    state = _state(1)
    lead = _LeadOptimizer()

    # Cold start plus two windows: 100.0, then 1.0 twice.
    hif8_delayed.quantize(torch.full((8, 8), 100.0), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    for _ in range(2):
        scaler.step += 1  # the window's last step
        hif8_delayed.quantize(torch.full((8, 8), 1.0), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
        scaler.on_optimizer_step(lead)  # an update step
        assert state[0].item() == pytest.approx(100.0 / _W_TARGET, rel=1e-6)


def test_an_old_peak_leaves_the_scale_when_it_rolls_out_of_the_buffer():
    """The ring is a ring: the history forgets, it does not latch.

    With room for two observations the cold-start peak survives one window
    and is overwritten by the next, and the scale follows it down.
    """
    scaler = _enable(2, amax_history_len=2)
    state = _state(1)
    lead = _LeadOptimizer()

    hif8_delayed.quantize(torch.full((8, 8), 100.0), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    scaler.step = 1
    hif8_delayed.quantize(torch.full((8, 8), 1.0), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    scaler.on_optimizer_step(lead)  # -> step 2: [100, 1], the peak still counts
    assert state[0].item() == pytest.approx(100.0 / _W_TARGET, rel=1e-6)

    scaler.step = 3
    hif8_delayed.quantize(torch.full((8, 8), 1.0), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    scaler.on_optimizer_step(lead)  # -> step 4: [1, 1], the peak is gone
    assert state[0].item() == pytest.approx(1.0 / _W_TARGET, rel=1e-6)


def test_a_point_that_never_observed_keeps_its_scale():
    """An update a point took no part in must be a no-op for that point.

    Its history holds only the cold-start amax, which re-derives the same
    scale.
    """
    scaler = _enable(2)
    state = _state(1)
    hif8_delayed.quantize(torch.full((8, 8), 3.0), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    before = state[0].clone()

    scaler.step = 1
    scaler.on_optimizer_step(_LeadOptimizer())  # update step, nothing observed
    assert torch.equal(state[0], before)


# ---------------------------------------------------------------------------
# point identity
# ---------------------------------------------------------------------------


def test_roles_map_to_distinct_slots_of_one_state_tensor():
    """Activation and gradient share a parameter but must not share a scale."""
    assert hif8_delayed.role_slot(hif8_delayed.ROLE_ACTIVATION) == 0
    assert hif8_delayed.role_slot(hif8_delayed.ROLE_WEIGHT) == 0
    assert hif8_delayed.role_slot(hif8_delayed.ROLE_GRAD) == 1

    scaler = _enable(4)
    act_state = _state(2)
    hif8_delayed.quantize(torch.full((4, 4), 2.0), act_state, hif8_delayed.ROLE_ACTIVATION, _HIFLOAT8)
    hif8_delayed.quantize(torch.full((4, 4), 800.0), act_state, hif8_delayed.ROLE_GRAD, _HIFLOAT8)

    assert len(scaler.points) == 2, "two slots of one tensor are two points"
    assert act_state[0].item() == pytest.approx(2.0 / _A_TARGET, rel=1e-6)
    assert act_state[1].item() == pytest.approx(800.0 / _G_TARGET, rel=1e-6)


def test_the_same_slot_is_the_same_point_across_calls():
    scaler = _enable(4)
    state = _state(1)
    for _ in range(3):
        hif8_delayed.quantize(torch.randn(4, 4), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    assert len(scaler.points) == 1


def test_unmaterialized_state_is_refused_rather_than_written_into():
    """A meta state tensor would swallow every copy_ and leave the scale at 0.

    Reachable whenever a parameter is not FSDP-wrapped, since the base
    wrapper's all-gather hook is the only thing that materializes these.
    """
    _enable(4)
    # The tensor being quantized is real -- FSDP2 placed it -- and only the
    # scale state was left behind on meta, which is the shape this takes in
    # production.
    with pytest.raises(RuntimeError, match="never materialized"):
        hif8_delayed.quantize(
            torch.randn(4, 4),
            torch.zeros(1, dtype=torch.float32, device="meta"),
            hif8_delayed.ROLE_WEIGHT,
            _HIFLOAT8,
        )


# ---------------------------------------------------------------------------
# activation-checkpoint recompute
# ---------------------------------------------------------------------------


def test_recompute_reuses_the_forward_scale_without_observing_again(monkeypatch):
    """AC re-runs the forward during backward; it must not double-observe.

    Without this the window's turnover rate would silently double, and the
    second observation would see the recomputed activation rather than the
    one the forward quantized.
    """
    scaler = _enable(4)
    scaler.step = 3  # the window's last step, the one that observes
    state = _state(1)
    hif8_delayed.quantize(torch.full((4, 4), 1.0), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)
    observations_after_forward = scaler.observations

    monkeypatch.setattr(torch._C, "_current_graph_task_id", lambda: 7)
    _, scale = hif8_delayed.quantize(torch.full((4, 4), 9000.0), state, hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)

    assert scaler.observations == observations_after_forward
    assert scaler.skipped_recompute == 1
    assert torch.equal(scale, state[0:1])


def test_the_gradient_is_not_treated_as_a_recompute(monkeypatch):
    """dY's quantize always runs under a live graph task, so ROLE_GRAD is exempt."""
    scaler = _enable(4)
    scaler.step = 3  # an observation step
    state = _state(2)
    hif8_delayed.quantize(torch.full((4, 4), 1.0), state, hif8_delayed.ROLE_GRAD, _HIFLOAT8)

    monkeypatch.setattr(torch._C, "_current_graph_task_id", lambda: 7)
    hif8_delayed.quantize(torch.full((4, 4), 2.0), state, hif8_delayed.ROLE_GRAD, _HIFLOAT8)

    assert scaler.skipped_recompute == 0
    assert scaler.observations == 1


def test_recompute_before_any_forward_observation_is_an_error(monkeypatch):
    _enable(4)
    monkeypatch.setattr(torch._C, "_current_graph_task_id", lambda: 7)
    with pytest.raises(RuntimeError, match="recompute before first forward"):
        hif8_delayed.quantize(torch.randn(4, 4), _state(1), hif8_delayed.ROLE_WEIGHT, _HIFLOAT8)


# ---------------------------------------------------------------------------
# the quantize seam
# ---------------------------------------------------------------------------


def test_seam_without_state_is_current_scaling():
    """``state=None`` is CTS unconditionally -- even with DTS enabled.

    The Lightning Indexer's module swap depends on this: it calls the seam
    with no scale state and must keep recomputing.
    """
    _enable(4)
    quantize_hifloat8(torch.randn(8, 16, dtype=torch.bfloat16), HiF8QuantizeConfig())
    assert _calls == {"npu_dynamic_quant": 1, "npu_quantize": 0}


def test_seam_with_state_is_delayed_scaling():
    _enable(4)
    state = _state(1)
    # Cold start still measures the tensor, but through the scaler, not
    # npu_dynamic_quant, and applies the result with npu_quantize.
    quantize_hifloat8(torch.randn(8, 16, dtype=torch.bfloat16), HiF8QuantizeConfig(), state, hif8_delayed.ROLE_WEIGHT)
    assert _calls == {"npu_dynamic_quant": 0, "npu_quantize": 1}


def test_current_scaling_never_calls_static_quantize():
    """The CPU analogue of the suite's CTS guard, at the default interval.

    With no scaler installed every call must recompute, so a run that did not
    ask for DTS cannot accidentally get a stale scale.
    """
    assert not hif8_delayed.enabled()
    config = HiF8QuantizeConfig()
    for _ in range(3):
        quantize_hifloat8(torch.randn(8, 16, dtype=torch.bfloat16), config)
        quantize_hifloat8(torch.randn(16, 4, dtype=torch.bfloat16), config)
    assert _calls == {"npu_dynamic_quant": 6, "npu_quantize": 0}


def test_seam_restores_the_original_layout_on_the_delayed_path():
    """The stride-descending permute sandwich wraps npu_quantize too."""
    _enable(4)
    weight = torch.randn(32, 8, dtype=torch.bfloat16).t()  # non-dense view
    codes, _ = quantize_hifloat8(weight, HiF8QuantizeConfig(), _state(1), hif8_delayed.ROLE_WEIGHT)
    assert codes.shape == weight.shape


@pytest.mark.parametrize("dst_type_max", [15.0, 56.0, 224.0, 32768.0])
def test_seam_ignores_dst_type_max_on_the_delayed_path(dst_type_max):
    """DTS takes the target from the role, so the config's value is inert.

    One config object serves several roles (``hif8_ops`` hands the same one
    to the activation and to the gradient, whose targets are 15 and 224), so
    it cannot carry a per-role target. A torchtitan run that sets the value
    anyway is rejected by the quantization config; this layer stays inert.
    """
    x = torch.randn(8, 16, dtype=torch.bfloat16)
    _enable(4)
    codes, scale = quantize_hifloat8(
        x, HiF8QuantizeConfig(dst_type_max=dst_type_max), _state(1), hif8_delayed.ROLE_WEIGHT
    )
    _enable(4)
    ref_codes, ref_scale = quantize_hifloat8(x, HiF8QuantizeConfig(), _state(1), hif8_delayed.ROLE_WEIGHT)
    assert torch.equal(codes, ref_codes)
    assert torch.equal(scale, ref_scale)


# ---------------------------------------------------------------------------
# wrapper-tensor plumbing: where losing the scale tensors would be silent
# ---------------------------------------------------------------------------


def _dts_wrapper(data=None):
    config = HiF8QuantizeConfig()
    return HiF8TrainingWeightWrapperTensor(
        torch.randn(8, 16) if data is None else data,
        weight_config=config,
        activation_config=config,
        hif8_weight_scale=torch.full((1,), 0.25),
        hif8_activation_scale=torch.full((2,), 0.5),
    )


def test_wrapper_requires_both_scale_tensors_or_neither():
    config = HiF8QuantizeConfig()
    with pytest.raises(ValueError, match="both HiF8 scale tensors or neither"):
        HiF8TrainingWeightWrapperTensor(
            torch.randn(4, 4),
            weight_config=config,
            activation_config=config,
            hif8_weight_scale=torch.zeros(1),
        )


def test_current_scaling_wrapper_flattens_to_data_alone():
    """A CTS wrapper must be indistinguishable from the pre-DTS one."""
    config = HiF8QuantizeConfig()
    wrapper = HiF8TrainingWeightWrapperTensor(torch.randn(4, 4), weight_config=config, activation_config=config)
    names, metadata = wrapper.__tensor_flatten__()
    assert names == ["_data"]
    assert "scale" not in str(metadata), "scale state must never ride in the metadata dict"
    assert wrapper._hif8_scales() == (None, None)


def test_delayed_scaling_wrapper_flattens_its_scales_as_tensors_not_metadata():
    """Both tensors go in the tensor-name list.

    Not the metadata dict: Dynamo's TENSOR_SUBCLASS_METADATA_MATCH guard
    deepcopy()s that dict, which crashes on a live FunctionalTensor.
    """
    wrapper = _dts_wrapper()
    names, metadata = wrapper.__tensor_flatten__()
    assert names == ["_data", "_hif8_weight_scale", "_hif8_activation_scale"]
    assert not any(isinstance(v, torch.Tensor) for v in metadata.values())


def test_flatten_unflatten_round_trips_the_scale_tensors():
    wrapper = _dts_wrapper()
    names, metadata = wrapper.__tensor_flatten__()
    rebuilt = type(wrapper).__tensor_unflatten__({name: getattr(wrapper, name) for name in names}, metadata, None, None)
    assert rebuilt._hif8_weight_scale is wrapper._hif8_weight_scale
    assert rebuilt._hif8_activation_scale is wrapper._hif8_activation_scale


def test_detach_carries_the_scale_tensors():
    """The failure mode this guards is silent, and detach fires constantly.

    ``detach`` rebuilds the wrapper, and it runs on nn.Parameter construction,
    ``param.data``, DTensor plumbing and FSDP. Dropping the tensors there
    would leave the ops seeing ``state=None`` -- a run that looks like DTS and
    is quietly CTS.
    """
    wrapper = _dts_wrapper()
    detached = wrapper.detach()
    assert detached._hif8_weight_scale is wrapper._hif8_weight_scale
    assert detached._hif8_activation_scale is wrapper._hif8_activation_scale


@pytest.mark.parametrize(
    "op",
    [
        torch.clone,
        lambda t: t.view(4, 32),
        lambda t: t[0],
        # The two the MoE expert forward actually performs on each weight:
        # `w1_EFD.bfloat16().transpose(-2, -1)`. The matmul reads the scales
        # off *that* result, so an op that dropped them would leave the expert
        # quietly on current scaling.
        lambda t: t.bfloat16(),
        lambda t: t.transpose(-2, -1),
    ],
)
def test_subclass_preserving_ops_carry_the_scale_tensors(op):
    wrapper = _dts_wrapper()
    result = op(wrapper)
    assert isinstance(result, HiF8TrainingWeightWrapperTensor)
    assert result._hif8_weight_scale is wrapper._hif8_weight_scale
    assert result._hif8_activation_scale is wrapper._hif8_activation_scale


def test_deepcopy_clones_the_scale_tensors_rather_than_sharing_them():
    """A snapshot or EMA copy must not write through to the live scale."""
    import copy

    wrapper = _dts_wrapper()
    clone = copy.deepcopy(wrapper)
    assert clone._hif8_weight_scale is not wrapper._hif8_weight_scale
    assert torch.equal(clone._hif8_weight_scale, wrapper._hif8_weight_scale)
    clone._hif8_weight_scale.fill_(99.0)
    assert wrapper._hif8_weight_scale.item() == 0.25


def test_fsdp_hooks_pass_the_scales_as_metadata_not_as_gathered_inputs():
    """Every rank already holds a correct replica, so no collective is wanted.

    FSDP2 would try to shard and gather anything placed in
    ``all_gather_inputs``.
    """
    wrapper = _dts_wrapper(torch.randn(8, 16))
    mesh = types.SimpleNamespace(size=lambda: 1)
    policy = types.SimpleNamespace(param_dtype=torch.float32)

    inputs, metadata = wrapper.fsdp_pre_all_gather(mesh, torch.Size([8, 16]), (16, 1), None, policy)

    assert len(inputs) == 1
    assert metadata == (wrapper._hif8_weight_scale, wrapper._hif8_activation_scale)

    rebuilt, _ = wrapper.fsdp_post_all_gather(inputs, metadata, torch.float32)
    # By reference, so a refresh during this step is still visible next step.
    assert rebuilt._hif8_weight_scale is wrapper._hif8_weight_scale
    assert rebuilt._hif8_activation_scale is wrapper._hif8_activation_scale


def test_meta_scale_tensors_are_materialized_at_the_first_all_gather():
    """The handler allocates under torchtitan's meta device; this is the fix-up."""
    config = HiF8QuantizeConfig()
    wrapper = HiF8TrainingWeightWrapperTensor(
        torch.randn(8, 16),
        weight_config=config,
        activation_config=config,
        hif8_weight_scale=torch.zeros(1, dtype=torch.float32, device="meta"),
        hif8_activation_scale=torch.zeros(2, dtype=torch.float32, device="meta"),
    )
    mesh = types.SimpleNamespace(size=lambda: 1)
    policy = types.SimpleNamespace(param_dtype=torch.float32)

    _, metadata = wrapper.fsdp_pre_all_gather(mesh, torch.Size([8, 16]), (16, 1), None, policy)

    assert not any(t.is_meta for t in metadata)
    # Re-pointed on the wrapper too, not just handed to FSDP.
    assert not wrapper._hif8_weight_scale.is_meta
    assert wrapper._hif8_weight_scale.shape == (1,)
    assert wrapper._hif8_activation_scale.shape == (2,)
