# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Project optimizer state out of device memory, retaining its transfer inventory."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from torchtitan_simulator.memory.estimator import _build_timeline, _model_peak_active_bytes, _phase_peak_active_bytes

if TYPE_CHECKING:
    from torchtitan_simulator.memory.records import MemoryPlan


def apply_optimizer_offload_budget(memory: MemoryPlan, keys: frozenset[str] | None = None) -> MemoryPlan:
    """Ignore transient state buffers by policy; captured lifetimes remain untouched."""
    if memory.optimizer_state_bytes is None:
        raise ValueError("Optimizer offload requires an observed optimizer state inventory")
    if memory.offload_optimizer_states:
        raise ValueError("Optimizer offload budget has already been applied")
    result = replace(memory, offload_optimizer_states=True, host_state_keys=keys, notes=[*memory.notes])
    result.notes.append(
        "Selected optimizer states are host-resident. State staging buffers are omitted under "
        "the ideal pipeline approximation. optimizer_state_bytes is the total observed inventory."
    )
    return refresh_budget(result)


def refresh_budget(result: MemoryPlan) -> MemoryPlan:
    """Rebuild measured and steady peaks from the same projected storage inventory."""
    memory = result
    phase_at = {event.seq_idx: event.phase for event in memory.raw_events}
    timeline = _build_timeline(result.device_budget_lifetimes(), phase_at)
    peaks = _phase_peak_active_bytes(timeline, memory.raw_events)
    peak = max(timeline, key=lambda item: item.active_bytes_after, default=None)
    result.timeline_events = timeline
    result.peak_active_bytes = peak.active_bytes_after if peak else 0
    result.peak_seq_idx = peak.seq_idx if peak else 0
    result.peak_phase = peak.phase if peak else ""
    result.model_active_bytes_peak = _model_peak_active_bytes(timeline, memory.raw_events)
    result.forward_peak_active_bytes = peaks["forward"]
    result.backward_peak_active_bytes = peaks["backward"]
    result.optimizer_peak_active_bytes = peaks["optimizer"]
    lifetimes = result.device_budget_lifetimes()
    end = max((item.death_seq for item in lifetimes), default=0)
    steady = [
        replace(item, birth_seq=-1, death_seq=end) if item.kind == "optimizer_state" else item for item in lifetimes
    ]
    peaks = _phase_peak_active_bytes(_build_timeline(steady, phase_at), memory.raw_events)
    result.steady_state_forward_peak_active_bytes = peaks["forward"]
    result.steady_state_backward_peak_active_bytes = peaks["backward"]
    result.steady_state_optimizer_peak_active_bytes = peaks["optimizer"]
    result.steady_state_peak_active_bytes = max(peaks.values())
    return result
