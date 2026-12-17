# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Correlate observed device gaps with explicit Ascend runtime dispatch flows."""

from __future__ import annotations

import bisect
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

# Chrome timestamps are microseconds, often stored at Unix-epoch magnitude.
# Allow serialization/float rounding only, not a proximity-based flow match.
TIME_TOLERANCE_US = 1.0
MAX_GAP_EXAMPLES = 30
# A single gap above the serialization tolerance is not dispatch evidence on its own:
# late launch gaps must reach this share of the evaluated step windows and this total.
HOST_BOUND_MIN_LATE_LAUNCH_FRACTION = 0.01
HOST_BOUND_MIN_LATE_LAUNCH_US = 100.0


@dataclass(slots=True)
class HostEvent:
    start: float
    end: float
    process: str
    thread: str
    name: str

    def evidence(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "process": self.process,
            "thread": self.thread,
            "start_us": self.start,
            "end_us": self.end,
        }


def _merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _overlap(intervals: list[tuple[float, float]], ends: list[float], start: float, end: float) -> float:
    total = 0.0
    index = bisect.bisect_right(ends, start)
    while index < len(intervals) and intervals[index][0] < end:
        left, right = intervals[index]
        total += max(0.0, min(end, right) - max(start, left))
        index += 1
    return total


def _link_evidence(link: dict) -> dict:
    return {
        "flow_id": link["flow_id"],
        "launch": link["launch"].evidence(),
        "device_process": link["lane"][0],
        "device_stream": link["lane"][1],
        "device_start_us": link["device_start"],
    }


class HostTimeline:
    """Retain dispatch/step evidence; reuse the caller's device lane intervals.

    Process names, not numeric PIDs, identify the Ascend trace domains. Only
    explicit HostToDevice flows are used: framework async_npu arrows alone do
    not establish when the CANN runtime actually submitted work.
    """

    def __init__(self, trace: str, rank: str):
        self.trace = trace
        self.rank = rank
        self.process_names: dict[str, str] = {}
        self.steps: list[HostEvent] = []
        self.launches: list[HostEvent] = []
        self.syncs: list[HostEvent] = []
        self.flows: dict[str, dict[str, HostEvent]] = defaultdict(dict)
        self.ambiguous_flows: set[str] = set()
        self.event_ranks: set[str] = set()
        self.lane_threads: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.invalid_events = 0

    def add(self, event: Any) -> None:
        if not isinstance(event, dict):
            self.invalid_events += 1
            return
        args = event.get("args") or {}
        if not isinstance(args, dict):
            self.invalid_events += 1
            return
        process = str(event.get("pid", "unknown"))
        thread = str(event.get("tid", "unknown"))
        name = str(event.get("name", ""))
        phase = event.get("ph")
        if phase == "M" and name == "process_name":
            previous = self.process_names.get(process)
            current = str(args.get("name", ""))
            if previous is not None and previous != current:
                self.invalid_events += 1
            self.process_names[process] = current
            return
        if phase not in ("X", "s", "f"):
            return
        try:
            start = float(event["ts"])
            duration = float(event["dur"]) if phase == "X" else 0.0
            end = start + duration
            if not all(math.isfinite(x) for x in (start, duration, end)) or duration < 0:
                raise ValueError("invalid interval")
        except (KeyError, TypeError, ValueError):
            self.invalid_events += 1
            return
        rank = args.get("rank", args.get("Rank"))
        if rank is not None:
            self.event_ranks.add(str(rank))
        if phase == "X":
            stream = str(args.get("stream", args.get("Stream Id", thread)))
            self.lane_threads[(process, stream)].add(thread)
        if phase in ("s", "f"):
            if event.get("cat") != "HostToDevice":
                return
            identity = event.get("id", event.get("id2"))
            if isinstance(identity, dict):
                identity = identity.get("global")  # Local IDs cannot link different processes.
            if not isinstance(identity, (str, int)):
                return
            key = f"{event.get('scope', '')}:{identity}"
            if phase in self.flows[key]:
                self.ambiguous_flows.add(key)
            self.flows[key][str(phase)] = HostEvent(start, end, process, thread, name)
        elif name.startswith("ProfilerStep#"):
            self.steps.append(HostEvent(start, end, process, thread, name))
        elif "launch" in name.lower():
            self.launches.append(HostEvent(start, end, process, thread, name))
        elif "synchronize" in name.lower():
            self.syncs.append(HostEvent(start, end, process, thread, name))

    def _links(self, lanes: dict[tuple[str, str], list[tuple[float, float]]]) -> tuple[list[dict], dict]:
        runtime: dict[tuple[str, str], list[HostEvent]] = defaultdict(list)
        for event in self.launches:
            if self.process_names.get(event.process) == "CANN":
                runtime[(event.process, event.thread)].append(event)
        # Reject overlapping launch wrappers rather than choosing one by name.
        host_indexes = {}
        for lane, events in runtime.items():
            events.sort(key=lambda event: event.start)
            max_ends = []
            end = -math.inf
            for event in events:
                end = max(end, event.end)
                max_ends.append(end)
            host_indexes[lane] = ([event.start for event in events], max_ends, events)
        device_indexes = {lane: sorted(set(intervals)) for lane, intervals in lanes.items()}
        device_starts = {lane: [a for a, _ in intervals] for lane, intervals in device_indexes.items()}
        links = []
        rejected: dict[str, int] = defaultdict(int)
        source_after_device_us: list[float] = []
        for key, pair in self.flows.items():
            if key in self.ambiguous_flows:
                rejected["ambiguous_flow_id"] += 1
                continue
            if set(pair) != {"s", "f"}:
                rejected["missing_flow_endpoint"] += 1
                continue
            source, target = pair["s"], pair["f"]
            host = host_indexes.get((source.process, source.thread))
            lane = (target.process, target.thread)
            if host is None:
                rejected["missing_runtime_lane"] += 1
                continue
            if lane not in device_indexes:
                rejected["missing_device_lane"] += 1
                continue
            if source.start > target.start:
                rejected["source_after_device"] += 1
                source_after_device_us.append(source.start - target.start)
                continue
            starts, max_ends, events = host
            i = bisect.bisect_right(starts, source.start) - 1
            candidates = []
            while i >= 0 and max_ends[i] >= source.start:
                if events[i].start <= source.start <= events[i].end:
                    candidates.append(events[i])
                i -= 1
            if len(candidates) != 1:
                rejected["ambiguous_launch_interval" if candidates else "missing_launch_interval"] += 1
                continue
            low = bisect.bisect_left(device_starts[lane], target.start - TIME_TOLERANCE_US)
            high = bisect.bisect_right(device_starts[lane], target.start + TIME_TOLERANCE_US)
            matches = device_indexes[lane][low:high]
            if len(matches) != 1:
                rejected["ambiguous_device_start" if matches else "missing_device_start"] += 1
                continue
            if candidates[0].end > matches[0][0] + TIME_TOLERANCE_US:
                rejected["launch_end_after_device"] += 1
                continue
            links.append({"flow_id": key, "launch": candidates[0], "device_start": matches[0][0], "lane": lane})
        return sorted(links, key=lambda link: link["device_start"]), {
            "flow_ids": len(self.flows),
            "ambiguous_flow_ids": len(self.ambiguous_flows),
            "matched_launch_flows": len(links),
            "unmatched_flow_ids": len(self.flows) - len(links),
            "rejection_counts": dict(rejected),
            "rejection_scope": "First failed matching condition per flow ID; counts sum to unmatched_flow_ids.",
            "source_after_device_us": (
                {
                    "count": len(source_after_device_us),
                    "min": min(source_after_device_us),
                    "median": statistics.median(source_after_device_us),
                    "max": max(source_after_device_us),
                }
                if source_after_device_us
                else None
            ),
        }

    def finish(self, lanes: dict[tuple[str, str], list[tuple[float, float]]], *, complete: bool) -> dict[str, Any]:
        result: dict[str, Any] = {
            "trace": self.trace,
            "rank": self.rank,
            "unit": "us",
            "evaluated": False,
            "host_bound": None,
            "classification": "insufficient_evidence",
            "gain_upper_bound_fraction": None,
            "warnings": [],
            "limitations": [
                "Observed trace gaps and explicit dispatch association are not a causal proof or recoverable gain.",
                "Unrecorded dependencies and unmatched queued tasks require further inspection.",
                "Preparation and tail gaps are reported separately and never establish host dispatch limitation.",
            ],
        }
        ranks = self.event_ranks | ({self.rank} if self.rank != "unknown" else set())
        hardware = [pid for pid, name in self.process_names.items() if name == "Ascend Hardware"]
        if not complete or self.invalid_events or len(ranks) > 1 or len(hardware) != 1:
            result["reason"] = "Need a complete valid single-device trace with unambiguous rank/process metadata"
            return result
        result["rank"] = next(iter(ranks), "unknown")
        device_lanes: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
        for key, values in lanes.items():
            if self.process_names.get(key[0]) not in ("Ascend Hardware", "Communication"):
                continue
            threads = self.lane_threads.get(key, set())
            if len(threads) != 1:
                result["reason"] = "Ambiguous device stream to Chrome thread mapping"
                return result
            device_lanes[(key[0], next(iter(threads)))].extend((a, b) for a, b in values if b > a)
        device_intervals = []
        for values in device_lanes.values():
            device_intervals.extend(values)
        occupied = _merge(device_intervals)
        steps = sorted(self.steps, key=lambda event: event.start)
        if not occupied or not steps or any(step.end <= step.start for step in steps):
            result["reason"] = "Missing positive-duration device activities or ProfilerStep windows"
            return result
        if len({step.name for step in steps}) != len(steps) or any(
            left.end > right.start for left, right in pairwise(steps)
        ):
            result["reason"] = "Ambiguous, duplicate or overlapping ProfilerStep windows"
            return result
        links, flow_stats = self._links(device_lanes)
        ordering_conflicts = sum(
            flow_stats["rejection_counts"].get(reason, 0)
            for reason in ("source_after_device", "launch_end_after_device")
        )
        if ordering_conflicts:
            result["warnings"].append(
                f"{ordering_conflicts}/{flow_stats['flow_ids']} HostToDevice flows violate the assumed "
                "host-before-device dispatch ordering. Cross-clock alignment or flow-marker semantics "
                "remain unverified; rejected flows cannot support host dispatch classification. "
                "No clock adjustment or matching-tolerance expansion was applied."
            )
        link_starts = [link["device_start"] for link in links]
        # A completed submission for ANY later observed task may explain a gap
        # through device dependencies. This is evidence against a dispatch-only cause.
        suffix_issued = [math.inf] * (len(links) + 1)
        suffix_indices = [-1] * (len(links) + 1)
        for index in range(len(links) - 1, -1, -1):
            if links[index]["launch"].end <= suffix_issued[index + 1]:
                suffix_issued[index] = links[index]["launch"].end
                suffix_indices[index] = index
            else:
                suffix_issued[index] = suffix_issued[index + 1]
                suffix_indices[index] = suffix_indices[index + 1]
        syncs = _merge(
            [(event.start, event.end) for event in self.syncs if self.process_names.get(event.process) == "CANN"]
        )
        sync_ends = [end for _, end in syncs]
        ends = [end for _, end in occupied]
        examples: list[dict] = []
        late_examples: list[dict] = []
        totals: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        summaries = []
        for step in steps:
            index = bisect.bisect_right(ends, step.start)
            activities = []
            while index < len(occupied) and occupied[index][0] < step.end:
                a, b = occupied[index]
                activities.append((max(a, step.start), min(b, step.end)))
                index += 1
            if not activities:
                summaries.append({"step": step.name, "classification": "no_device_events"})
                continue
            durations: dict[str, float] = defaultdict(float)
            for (_, left), (right, _) in pairwise(activities):
                if right - left <= TIME_TOLERANCE_US:
                    continue
                low = bisect.bisect_left(link_starts, right - TIME_TOLERANCE_US)
                high = bisect.bisect_right(link_starts, right + TIME_TOLERANCE_US)
                next_links = links[low:high]
                sync_overlap = _overlap(syncs, sync_ends, left, right)
                classification = "unlinked_gap"
                if suffix_issued[low] <= left:
                    classification = "queued_work_or_dependency"
                elif sync_overlap > TIME_TOLERANCE_US:
                    classification = "synchronization_overlap"
                elif next_links and all(link["launch"].start > left + TIME_TOLERANCE_US for link in next_links):
                    classification = "late_host_launch"
                elif next_links:
                    classification = "launch_already_started"
                duration = right - left
                durations[classification] += duration
                counts[classification] += 1
                example = {
                    "step": step.name,
                    "start_us": left,
                    "end_us": right,
                    "duration_us": duration,
                    "classification": classification,
                    "synchronize_overlap_us": sync_overlap,
                    "dispatch_links": [_link_evidence(link) for link in next_links[:3]],
                    "already_submitted_task": (
                        _link_evidence(links[suffix_indices[low]])
                        if classification == "queued_work_or_dependency"
                        else None
                    ),
                }
                examples.append(example)
                if classification == "late_host_launch":
                    late_examples.append(example)
                    late_examples = sorted(late_examples, key=lambda row: row["duration_us"], reverse=True)[:10]
                if len(examples) > MAX_GAP_EXAMPLES * 2:
                    examples = sorted(examples, key=lambda row: row["duration_us"], reverse=True)[:MAX_GAP_EXAMPLES]
            for key, value in durations.items():
                totals[key] += value
            summaries.append(
                {
                    "step": step.name,
                    "start_us": step.start,
                    "end_us": step.end,
                    "window_us": step.end - step.start,
                    "preparation_us": activities[0][0] - step.start,
                    "tail_us": step.end - activities[-1][1],
                    "in_step_gap_us": sum(durations.values()),
                    "gap_us_by_evidence": dict(durations),
                    "late_launch_gap_fraction": durations.get("late_host_launch", 0.0) / (step.end - step.start),
                }
            )
        window_total = sum(step.get("window_us", 0.0) for step in summaries)
        late_launch = totals.get("late_host_launch", 0.0)
        late_fraction = late_launch / window_total if window_total > 0 else None
        supported = (
            late_fraction is not None
            and late_fraction >= HOST_BOUND_MIN_LATE_LAUNCH_FRACTION
            and late_launch >= HOST_BOUND_MIN_LATE_LAUNCH_US
        )
        if late_launch > 0 and not supported:
            result["reason"] = "Late host launch gaps are below the support threshold"
        result.update(
            {
                "evaluated": True,
                "host_bound": True if supported else None,
                "classification": "host_dispatch_supported" if supported else "inconclusive",
                "scope": "In-step gaps across all observed device streams inside host ProfilerStep windows",
                "flow_matching": flow_stats,
                "steps": summaries,
                "gap_us_by_evidence": dict(totals),
                "gap_counts_by_evidence": dict(counts),
                "gap_examples": sorted(examples, key=lambda row: row["duration_us"], reverse=True)[:MAX_GAP_EXAMPLES],
                "late_launch_examples": late_examples,
                "late_launch_gap_fraction": round(late_fraction, 6) if late_fraction is not None else None,
                "support_thresholds": {
                    "min_late_launch_gap_fraction": HOST_BOUND_MIN_LATE_LAUNCH_FRACTION,
                    "min_late_launch_gap_us": HOST_BOUND_MIN_LATE_LAUNCH_US,
                },
                "timestamp_tolerance_us": TIME_TOLERANCE_US,
            }
        )
        return result
