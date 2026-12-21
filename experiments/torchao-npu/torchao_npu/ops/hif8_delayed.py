# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compile-safe delayed (DTS) per-tensor scaling for HiF8.

Algorithm (interval ``T``, per quantization point = parameter x role, role in
{activation, weight, grad}):

* optimizer step 0 (cold start): scale = amax(x) / the role's target,
  computed from the tensor itself.
  Each rank computes its own, so step 1 all-reduces(MAX) them once to make
  every rank's scale identical before any of them is reused.
* steps with ``k % T != 0``: static ``npu_quantize`` with the stored scale.
  The last step of each window (``k % T == T - 1``) also observes amax(x) on
  an auxiliary NPU stream and writes it into that point's device-side amax
  history, a ring buffer of the last ``H`` observations. The main stream
  never waits for it.
* steps with ``k % T == 0`` (k > 0): before the step starts (optimizer
  post-step hook), wait for the aux streams once, all-reduce(MAX) the
  per-point history maxima in one collective, and write
  scale = max / the role's target. No ``npu_dynamic_quant`` call.

Scale slot layout, matching what the parameter-swap handler allocates in
``torchao_npu.wrapper_tensors.hif8_wrapper_tensor``:

* weight state, shape ``(1,)``: ``[weight scale]``
* activation state, shape ``(2,)``: ``[activation scale, grad scale]``
"""

from __future__ import annotations

import collections
import logging

import torch
import torch_npu
from torch.optim.optimizer import register_optimizer_step_post_hook

logger = logging.getLogger(__name__)

ROLE_ACTIVATION = 0
ROLE_WEIGHT = 1
ROLE_GRAD = 2

# Which slot of its state tensor each role occupies. The weight state has one
# slot; the activation state carries the activation and the gradient, which
# share a parameter but must not share a scale.
_ROLE_SLOT = {ROLE_ACTIVATION: 0, ROLE_WEIGHT: 0, ROLE_GRAD: 1}


# What each role's amax maps to: scale = amax / target. Well below hifloat8's
# own maximum, which is where npu_dynamic_quant puts it, so the values land in
# HiF8's finer-grained region and the amax has room to grow inside a window;
# the cost is that small magnitudes sit closer to underflow.
_TARGET_MAX = {ROLE_ACTIVATION: 15.0, ROLE_WEIGHT: 15.0, ROLE_GRAD: 224.0}


def role_slot(role: int) -> int:
    """Index into the state tensor for ``role``.

    Callers pass a role, never a raw index: the three legal (state, index)
    pairs are determined by the role, and getting them out of step -- most
    easily by quantizing the gradient against slot 0 -- would silently share
    the activation's scale instead of failing.
    """
    return _ROLE_SLOT[role]


def role_target(role: int) -> float:
    """What ``role``'s amax maps to, i.e. the divisor that makes its scale."""
    return _TARGET_MAX[role]


class _Point:
    """One quantization point: a (state tensor, slot) pair and its amax history."""

    __slots__ = ("hist_pos", "history", "idx", "initialized", "order", "scale", "target")

    def __init__(self, scale: torch.Tensor, idx: int, order: int, role: int):
        self.scale = scale  # persistent (n,) float32 device tensor, mutated in place
        self.idx = idx
        # This point's divisor, resolved from the role once at registration.
        # It cannot be recovered from (state, idx) later: ROLE_ACTIVATION and
        # ROLE_WEIGHT share slot 0. And _update_scales divides a batch of
        # mixed-role maxima at once, so it has to read the target per point.
        self.target = role_target(role)
        # Ring buffer of the last H observed amaxes: device (H,) float32,
        # allocated on the first observation (the device is not known here),
        # written on the aux stream, read when a window closes. Zero-filled,
        # so the slots not written yet cannot affect the max -- an amax is
        # never negative.
        self.history: torch.Tensor | None = None
        self.hist_pos = 0  # host-side write cursor into history
        self.initialized = False
        self.order = order


def _probe_device(points) -> torch.device:
    """Where to build the point-count probe.

    A point's own tensor when this rank has one, this rank's current NPU
    otherwise: the probe is a collective, so a rank with no quantization point
    of its own still has to be able to build it.
    """
    if points:
        return points[0].scale.device
    return torch.device("npu", torch.npu.current_device())  # pyrefly: ignore [missing-attribute]


class _DelayedScaler:
    def __init__(self, interval: int, *, amax_history_len: int):
        self.interval = interval
        self.step = 0
        # How many past observations each point's scale is derived from.
        self.history_len = amax_history_len
        # Not a knob: identical scales across ranks are the entire point of
        # delayed scaling. It exists only so the point-count disagreement
        # check below can degrade to per-rank scales instead of hanging.
        self.allreduce = True
        self.points: dict[tuple[int, int], _Point] = {}
        self._aux: torch.npu.Stream | None = None  # pyrefly: ignore [missing-attribute]
        self.observations = 0
        self.skipped_recompute = 0
        self.lead_optimizer: int | None = None
        # FIFO of (event, keep-alive input) for amax kernels still running on
        # the aux stream; completed entries are released eagerly so observed
        # activations are not kept alive past their aux kernel.
        self._inflight: collections.deque = collections.deque()

    # ---- schedule --------------------------------------------------------
    def observing_now(self) -> bool:
        """True on the last step of a window -- the one step that observes."""
        if self.interval <= 1:
            return False
        return self.step % self.interval == self.interval - 1

    def _aux_stream(self, device) -> torch.npu.Stream:  # pyrefly: ignore [missing-attribute]
        """The single auxiliary stream amax is observed on, created on first use."""
        if self._aux is None:
            self._aux = torch.npu.Stream(device=device)  # pyrefly: ignore [missing-attribute]
        return self._aux

    # ---- run time, called from the custom op -----------------------------
    def scale_for(self, state: torch.Tensor, idx: int, x: torch.Tensor, role: int) -> torch.Tensor:
        if self._inflight:
            self._release_finished()
        key = (state.data_ptr(), idx)
        point = self.points.get(key)
        if point is None:
            point = _Point(state, idx, len(self.points), role)
            self.points[key] = point
        in_recompute = role != ROLE_GRAD and torch._C._current_graph_task_id() != -1
        if not point.initialized:
            if in_recompute:
                raise RuntimeError("HiF8 delayed scale: recompute before first forward observation")
            amax = torch.linalg.vector_norm(x, float("inf")).float()
            state[idx].copy_(torch.clamp(amax / point.target, min=torch.finfo(torch.float32).tiny))
            self._record(point, amax)
            point.initialized = True
        elif in_recompute:
            self.skipped_recompute += 1
        elif self.observing_now():
            self._observe(point, x)
        return state[idx : idx + 1].clone()

    def _observe(self, point: _Point, x: torch.Tensor) -> None:
        """Append amax(x) to this point's history, off the main stream.

        The main stream never waits for this: the result is not read until the
        window closes, in the optimizer post-step hook, which waits for the
        aux stream once.
        """
        self.observations += 1
        stream = self._aux_stream(x.device)
        self._release_finished()
        cur = torch.npu.current_stream(x.device)  # pyrefly: ignore [missing-attribute]
        with torch.npu.stream(stream):  # pyrefly: ignore [missing-attribute]
            stream.wait_stream(cur)
            self._record(point, torch.linalg.vector_norm(x, float("inf")).float())
            ev = torch.npu.Event()  # pyrefly: ignore [missing-attribute]
            ev.record(stream)
        # Keep x alive until the aux kernel finished reading it.
        self._inflight.append((ev, x))

    def _release_finished(self) -> None:
        q = self._inflight
        while q and q[0][0].query():
            q.popleft()

    def _record(self, point: _Point, amax: torch.Tensor) -> None:
        """Write one observed amax into ``point``'s ring buffer.

        In place into a persistent buffer rather than a fresh tensor per
        observation: the buffer is a graph-external device allocation read
        once per window, and keeping it at a fixed address is what lets
        ``_update_scales`` stack every point's history into one matrix.
        """
        if point.history is None:
            point.history = torch.zeros(self.history_len, dtype=torch.float32, device=amax.device)
        point.history[point.hist_pos].copy_(amax.reshape(()))
        point.hist_pos = (point.hist_pos + 1) % self.history_len

    # ---- cross-rank agreement --------------------------------------------
    def _should_all_reduce(self, points) -> bool:
        """True when the batched collective is both wanted and safe to enter.

        False when the process is not distributed, or when the ranks disagree
        on how many points they are about to reduce. The point count is
        data dependent (``_update_scales`` keeps only points with a history),
        so it can differ across ranks, and a mismatched HCCL all_reduce hangs
        instead of raising. MAX over ``[n, -n]`` yields ``[max(n), -min(n)]``,
        so one int64 probe per window turns that hang into an error.
        """
        if not (self.allreduce and torch.distributed.is_initialized()):
            return False
        n = len(points)
        # A rank with no point of its own still has to build the probe, so the
        # device comes from this rank's NPU when there is no tensor to take it
        # from.
        probe = torch.tensor([n, -n], dtype=torch.int64, device=_probe_device(points))
        torch.distributed.all_reduce(probe, op=torch.distributed.ReduceOp.MAX)
        highest, lowest = int(probe[0]), -int(probe[1])
        if highest == lowest:
            return True
        detail = (
            f"HiF8 DTS: ranks disagree on the observed point count at step {self.step} "
            f"(min={lowest} max={highest}, this rank={n}). Pipeline parallelism and "
            "rank-dependent quantized matmuls are the usual causes."
        )
        logger.warning(
            "%s Falling back to per-rank scales for the rest of the run: scales will no "
            "longer be identical across ranks, which is the premise of 1-byte collectives.",
            detail,
        )
        self.allreduce = False
        return False

    # ---- optimizer post-step hook ----------------------------------------
    def on_optimizer_step(self, optimizer) -> None:
        if self.lead_optimizer is None:
            self.lead_optimizer = id(optimizer)
        if id(optimizer) != self.lead_optimizer:
            return
        self.step += 1
        self._release_finished()
        if self.step == 1:
            self._sync_cold_start()
        if self.step % self.interval != 0:
            return
        # No ``self.points`` guard: a rank with no quantization point still has
        # to enter the probe below, or the ranks that do have points hang on a
        # collective it never joins.
        self._update_scales()

    def _sync_cold_start(self) -> None:
        """Make step 0's per-rank cold-start scales identical across ranks.

        Cold-start scales come from each rank's own step-0 tensors, so without
        this they differ until the first window update. Scale agreement across
        ranks is what lets collectives carry 1-byte codes with no scale, so it
        has to hold from the first reuse, not from step T.
        """
        if not (self.allreduce and torch.distributed.is_initialized()):
            return
        pts = sorted(self.points.values(), key=lambda p: p.order)
        if not self._should_all_reduce(pts):
            return
        if not pts:
            return
        cold = torch.stack([p.scale[p.idx] for p in pts]).float()
        torch.distributed.all_reduce(cold, op=torch.distributed.ReduceOp.MAX)
        for p, v in zip(pts, cold, strict=True):
            p.scale[p.idx].copy_(v)

    def _update_scales(self) -> None:
        """Close the window: scale = max(amax history) / target, per point."""
        if self._aux is not None:
            torch.npu.current_stream().wait_stream(self._aux)  # pyrefly: ignore [missing-attribute]
        points = [p for p in sorted(self.points.values(), key=lambda p: p.order) if p.history is not None]
        self._inflight.clear()
        logger.info(
            "HiF8 DTS update at step %d: points=%d points_with_history=%d observations=%d "
            "skipped_recompute=%d allreduce=%s",
            self.step,
            len(self.points),
            len(points),
            self.observations,
            self.skipped_recompute,
            self.allreduce,
        )
        self.observations = 0
        self.skipped_recompute = 0
        # The probe runs before the empty early-out, on every rank: a rank with
        # nothing to reduce still has to join it, or the ranks that do have
        # points hang. Disagreement turns the whole run to per-rank scales,
        # which every rank decides from the same probe result.
        reduce_now = self._should_all_reduce(points)
        if not points:
            return
        # (P, H) -> (P,): one kernel for every point's history max. Reducing
        # the buffer max rather than each observation is what keeps this at one
        # collective per window, and it loses nothing:
        # max_rank(max_t a) == max_t(max_rank a).
        maxima = torch.stack([p.history for p in points if p.history is not None]).amax(dim=1)
        if reduce_now:
            torch.distributed.all_reduce(maxima, op=torch.distributed.ReduceOp.MAX)
        targets = torch.tensor([p.target for p in points], dtype=maxima.dtype, device=maxima.device)
        new_scales = torch.clamp(maxima / targets, min=torch.finfo(torch.float32).tiny)
        for p, s in zip(points, new_scales, strict=True):
            p.scale[p.idx].copy_(s)


_SCALER: _DelayedScaler | None = None


def _on_optimizer_step(optimizer, args, kwargs) -> None:
    """Global optimizer post-step hook: the scaler's only clock."""
    if _SCALER is not None:
        _SCALER.on_optimizer_step(optimizer)


def enable(interval: int, *, amax_history_len: int = 16) -> None:
    """Enable delayed scaling with the given interval (idempotent).

    ``amax_history_len`` is how many past observations -- one per window --
    each scale is the max of. 1 reduces this to "the last observation wins".

    ``interval`` must be at least 2. Interval 1 is current/constant scaling,
    which is what *not* calling this function gives you: with the scaler
    installed at interval 1 nothing would ever be observed, so the scale would
    cold-start once and then never update again. Refusing it here keeps this
    from drifting apart from the caller's ``interval > 1`` test.
    """
    global _SCALER
    if interval < 2:
        raise ValueError(
            f"HiF8 delayed scaling needs interval >= 2, got {interval}; "
            "interval 1 is current scaling, which means not enabling this at all"
        )
    if amax_history_len < 1:
        raise ValueError(f"HiF8 delayed scaling needs amax_history_len >= 1, got {amax_history_len}")
    if _SCALER is not None:
        if _SCALER.interval != interval:
            raise ValueError(f"HiF8 delayed scaling already enabled with interval {_SCALER.interval}")
        if _SCALER.history_len != amax_history_len:
            raise ValueError(f"HiF8 delayed scaling already enabled with amax_history_len {_SCALER.history_len}")
        return
    _SCALER = _DelayedScaler(interval, amax_history_len=amax_history_len)
    register_optimizer_step_post_hook(_on_optimizer_step)
    _save_scale_op_under_selective_ac()
    logger.info(
        "HiF8 delayed scaling: interval=%d amax_history_len=%d",
        interval,
        _SCALER.history_len,
    )


def enabled() -> bool:
    return _SCALER is not None


def _save_scale_op_under_selective_ac() -> None:
    """Add ``hif8::delayed_scale`` to torchtitan's selective-AC save list,
    so an activation-checkpoint recompute reuses the forward's scale output
    instead of calling back into Python.

    Performance only. Without it the recompute re-enters ``scale_for``, which
    detects the live graph task and returns the same stored value without
    observing again -- bit-identical, just one eager callback per point per
    step more expensive.

    Chains onto whatever is already installed rather than replacing it: the
    converter's own save-list patches wrap ``orig`` the same way and each
    guards with its own flag.
    """
    try:
        from torchtitan.distributed import activation_checkpoint as ac
    except ImportError:
        return
    if getattr(ac, "_hif8_patched", False):
        return
    orig = ac._get_default_save_ops

    def _get_default_save_ops():
        ops = orig()
        ops.add(torch.ops.hif8.delayed_scale.default)
        return ops

    ac._get_default_save_ops = _get_default_save_ops
    ac._hif8_patched = True  # pyrefly: ignore [missing-attribute]


@torch.library.custom_op("hif8::delayed_scale", mutates_args=())
def delayed_scale(state: torch.Tensor, idx: int, x: torch.Tensor, role: int) -> torch.Tensor:
    """Return this step's (1,) float32 scale for quantization point (state, idx).

    ``state`` is mutated in place at run time on cold start (declared as
    non-mutating on purpose: the functionalized write-back of mutated
    subclass inner tensors is what silently dropped updates before).
    """
    assert _SCALER is not None
    return _SCALER.scale_for(state, idx, x, role)


@delayed_scale.register_fake
def _(state, idx, x, role):
    return state.new_empty((1,))


def quantize(x: torch.Tensor, state: torch.Tensor, role: int, dst_type) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x`` with the stored scale for ``role``'s slot of ``state``."""
    if state.is_meta:
        # The state is allocated on meta and materialized by the wrapper's
        # fsdp_pre_all_gather, which a parameter FSDP2 never wraps never
        # reaches. Checked here rather than in delayed_scale: custom_op
        # validates argument devices before the eager body runs.
        raise RuntimeError(
            "HiF8 delayed scale state was never materialized (still on the meta device). "
            "Delayed scaling currently requires the parameter to be wrapped by FSDP2; pass "
            "--extension.quantization.hif8-scale-interval 1 for current scaling."
        )
    scale = delayed_scale(state, role_slot(role), x, role)
    return torch_npu.npu_quantize(x, scale, None, dst_type), scale
