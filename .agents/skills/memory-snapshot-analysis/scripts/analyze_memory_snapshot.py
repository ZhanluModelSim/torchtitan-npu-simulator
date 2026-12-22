#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Analyze a PyTorch allocator memory snapshot.

The snapshot format is intentionally treated as a small, version-tolerant
dictionary rather than importing torch.  This makes the tool usable on a
workstation that does not have the training image installed.

Allocation frames describe the allocation site; free-event frames may instead
describe its release site. Missing allocation frames are recovered only from
a matching final live segment block. ``free_requested`` only marks an allocation
as pending; bytes leave the active set at ``free_completed``.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from interactive_report import write_html

GIB = 1024**3
ALLOCATION_ACTIONS = {"alloc", "free_requested", "free_completed"}
RESERVED_DELTAS = {"segment_alloc": 1, "segment_free": -1, "segment_map": 1, "segment_unmap": -1}
REPLAY_ACTIONS = ALLOCATION_ACTIONS | RESERVED_DELTAS.keys() | {"oom"}
PENDING_FREE_STATES = {"active_awaiting_free", "active_pending_free"}
# Keep built-in categories and fixed chart/curve keys out of custom rule names
# so interactive_report.html and _curve_analysis never collide with them.
RESERVED_CATEGORY_NAMES = frozenset(
    {
        "weight_baseline",
        "workspace_unknown",
        "other",
        "active",
        "reserved",
        "baseline",
        "active_estimate",
    }
)


@dataclass(frozen=True)
class CategoryRule:
    """One ordered call-stack matching rule."""

    name: str
    label: str
    color: str
    names: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    exact_names: tuple[str, ...] = ()
    required_files: tuple[str, ...] = ()
    stop_names: tuple[str, ...] = ()
    plot_label: str = ""

    def matches(self, frames: Sequence[Mapping[str, Any]]) -> bool:
        if not frames:
            return False
        names: list[str] = []
        files: list[str] = []
        for frame in frames:
            name = str(frame.get("name", "")).lower()
            filename = str(frame.get("filename", "")).replace("\\", "/").lower()
            # Allocator stacks run from the allocation site to outer callers.
            # A callback boundary prevents an optimizer wrapper from claiming
            # allocations made by the forward/backward closure it invoked.
            if name in self.stop_names:
                break
            if self.required_files and not any(value.lower() in filename for value in self.required_files):
                continue
            names.append(name)
            files.append(filename)
        return (
            any(keyword.lower() in value for keyword in self.names for value in names)
            or any(keyword.lower() in value for keyword in self.files for value in files)
            or any(keyword.lower() in names for keyword in self.exact_names)
        )


# Specific communication/checkpoint rules precede broad autograd rules.
DEFAULT_RULES: tuple[CategoryRule, ...] = (
    CategoryRule(
        "optimizer_state",
        "优化器状态和工作区",
        "#E18A32",
        plot_label="Optimizer (state + workspace)",
        names=(
            "exp_avg",
            "exp_avg_sq",
            "adamw",
            "_fused_adam",
            "momentum_buffer",
            "swap_state",
            "swap_optimizer",
        ),
        files=("/optim/", "/optimizer.py", "/dist_muon.py", "/_optimizer_reshard_runtime.py", "swap_optimizer"),
        stop_names=(
            "forward",
            "backward",
            "_engine_run_backward",
            "closure",
            "recompute_fn",
            "cross_entropy",
            "cross_entropy_loss",
        ),
    ),
    CategoryRule(
        "gradient",
        "梯度及 FSDP 归约缓冲区",
        "#3977CC",
        plot_label="Gradients",
        names=(
            "foreach_reduce",
            "reduce_scatter",
            "accumulategrad",
            "accumulate_grad",
            "grad_buffer",
            "grad_accum",
            "zero_grad",
        ),
        files=("reduce_scatter",),
        exact_names=("post_backward", "_post_backward"),
        required_files=(
            "torch/distributed/fsdp/",
            "torch/distributed/_composable/fsdp/",
            "torch/csrc/autograd/",
            "torch/distributed/algorithms/ddp_comm_hooks/",
        ),
    ),
    CategoryRule(
        "moe_communication",
        "Token 路由和通信",
        "#A466C2",
        plot_label="Token dispatch buffer",
        names=(
            "all_to_all",
            "alltoall",
            "token_exchange",
            "token_dispatch",
            "token_combine",
        ),
        files=("token_dispatcher", "all_to_all"),
    ),
    CategoryRule(
        "fsdp_communication",
        "FSDP 参数聚合及相关缓冲区",
        "#27966B",
        plot_label="FSDP buffer",
        names=("all_gather", "allgather", "unshard", "reshard", "prefetch"),
        required_files=("torch/distributed/fsdp/", "torch/distributed/_composable/fsdp/"),
    ),
    CategoryRule(
        "activation_recompute",
        "激活重计算",
        "#A93271",
        plot_label="Activation recompute",
        names=("recompute_fn", "recomputation_hook", "checkpoint_replay"),
        exact_names=("backward",),
        required_files=("torch/utils/checkpoint.py", "torch/distributed/algorithms/_checkpoint/"),
        stop_names=("_engine_run_backward",),
    ),
    CategoryRule(
        "activation_checkpoint",
        "激活检查点和前向工作区",
        "#E261A4",
        plot_label="Activation ckpt",
        files=("torch/utils/checkpoint.py", "torch/distributed/algorithms/_checkpoint/checkpoint_wrapper.py"),
        stop_names=("_engine_run_backward", "backward"),
    ),
    CategoryRule(
        "backward_intermediate",
        "反向中间结果",
        "#695BC1",
        plot_label="Backward intermediates",
        names=("_engine_run_backward", "backward0", "backward1", "grad_fn"),
        exact_names=("backward",),
    ),
    CategoryRule(
        "forward_working_set",
        "前向计算内存",
        "#27A4BB",
        plot_label="Forward compute memory",
        exact_names=("forward", "cross_entropy", "cross_entropy_loss"),
    ),
)


def _rule_terms(raw: Mapping[str, Any], field: str, rule_name: str, *, lowercase: bool = False) -> tuple[str, ...]:
    if field not in raw:
        return ()
    value = raw[field]
    if isinstance(value, str):
        items: Sequence[Any] = (value,)
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        raise ValueError(f"规则 {rule_name} 的 {field} 必须是字符串或字符串列表")
    terms: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise ValueError(f"规则 {rule_name} 的 {field} 元素必须是字符串")
        terms.append(item.lower() if lowercase else item)
    return tuple(terms)


def _rules_from_json(path: Path) -> tuple[CategoryRule, ...]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_rules = payload.get("rules", payload) if isinstance(payload, Mapping) else payload
    if not isinstance(raw_rules, list):
        raise ValueError("规则文件必须是 {'rules': [...]} 或规则数组")
    rules: list[CategoryRule] = []
    seen: set[str] = set()
    for raw in raw_rules:
        if not isinstance(raw, Mapping) or not raw.get("name"):
            raise ValueError("每条规则需要非空 name")
        name = str(raw["name"])
        if name in seen or name in RESERVED_CATEGORY_NAMES:
            raise ValueError(f"规则类别重复或保留: {name}")
        seen.add(name)
        rules.append(
            CategoryRule(
                name=name,
                label=str(raw.get("label", name)),
                plot_label=str(raw.get("plot_label", "")),
                color=str(raw.get("color", "#3977CC")),
                names=_rule_terms(raw, "names", name),
                files=_rule_terms(raw, "files", name),
                exact_names=_rule_terms(raw, "exact_names", name),
                required_files=_rule_terms(raw, "required_files", name),
                stop_names=_rule_terms(raw, "stop_names", name, lowercase=True),
            )
        )
    return tuple(rules)


def _fmt_bytes(value: int | float) -> str:
    value = float(value)
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= GIB:
        return f"{sign}{value / GIB:.3f} GiB"
    if value >= 1024**2:
        return f"{sign}{value / 1024**2:.3f} MiB"
    if value >= 1024:
        return f"{sign}{value / 1024:.3f} KiB"
    return f"{sign}{value:.0f} B"


def _gib(value: int | float) -> float:
    return float(value) / GIB


def _as_frames(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    frames: list[dict[str, Any]] = []
    for frame in value:
        if isinstance(frame, Mapping):
            frames.append(
                {
                    "name": str(frame.get("name", "")),
                    "filename": str(frame.get("filename", "")),
                    "line": frame.get("line", ""),
                }
            )
    return frames


def _stack_text(frames: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(
        f"{frame.get('name', '?')} ({frame.get('filename', '?')}:{frame.get('line', '?')})" for frame in frames
    )


def _action_events(snapshot: Mapping[str, Any], trace_index: int | None) -> tuple[list[dict[str, Any]], int | None]:
    traces = snapshot.get("device_traces", [])
    if isinstance(traces, Mapping):
        trace_items = [(int(key), value) for key, value in traces.items()]
    elif isinstance(traces, (list, tuple)):
        trace_items = list(enumerate(traces))
    else:
        return [], None
    candidates: list[tuple[int, Sequence[Any]]] = []
    for index, trace in trace_items:
        if isinstance(trace, (list, tuple)):
            candidates.append((index, trace))
    nonempty = [(index, trace) for index, trace in candidates if trace]
    selected_index: int | None
    selected: Sequence[Any]
    if trace_index is None:
        selected_index, selected = nonempty[0] if nonempty else (candidates[0] if candidates else (None, []))
    else:
        # ``trace_index`` addresses non-empty traces, which is convenient for
        # snapshots containing one trace per rank with empty placeholders.
        if trace_index < 0 or trace_index >= len(nonempty):
            raise ValueError(f"--trace-index {trace_index} 超出非空 device trace 数量 {len(nonempty)}")
        selected_index, selected = nonempty[trace_index]
    events: list[dict[str, Any]] = []
    for trace_event_index, raw in enumerate(selected):
        if isinstance(raw, Mapping) and raw.get("action") in REPLAY_ACTIONS:
            event = dict(raw)
            # Keep the pickle's frame objects by reference.  A large trace can
            # contain hundreds of thousands of events but only a few hundred
            # distinct frame dictionaries; copying every stack is needlessly
            # expensive.  Consumers below tolerate an absent/malformed value.
            event["frames"] = event.get("frames") if isinstance(event.get("frames"), (list, tuple)) else []
            event["trace_event_index"] = trace_event_index
            event["addr"] = event.get("addr")
            if event["action"] == "oom":
                event["addr"] = None
            try:
                event["size"] = int(event.get("size", 0) or 0)
            except (TypeError, ValueError):
                event["size"] = 0
            events.append(event)
    return events, selected_index


def _segment_info(
    snapshot: Mapping[str, Any], trace_index: int | None, events: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    segments = snapshot.get("segments")
    if not isinstance(segments, (list, tuple)):
        raise ValueError("snapshot 缺少有效 segments，无法核对最终 active 和 reserved")
    traced_addresses = {event.get("addr") for event in events if event.get("action") in ALLOCATION_ACTIONS}
    devices = {segment.get("device", 0) for segment in segments if isinstance(segment, Mapping)}
    if trace_index is None and len(devices) > 1:
        raise ValueError("多个 device 的 segments 没有对应 trace，无法选择单设备分析")
    totals = Counter({"reserved_bytes": 0, "allocated_bytes": 0, "active_bytes": 0})
    segment_rows: list[dict[str, Any]] = []
    baseline_addresses: set[Any] = set()
    segment_frames: dict[Any, list[dict[str, Any]]] = {}
    top_blocks: list[dict[str, Any]] = []
    block_counts = Counter()
    for index, segment in enumerate(segments):
        if not isinstance(segment, Mapping):
            raise ValueError(f"segment {index} 不是有效的字典")
        if trace_index is not None and segment.get("device", trace_index) != trace_index:
            continue
        required = ("total_size", "allocated_size", "active_size", "blocks")
        missing = [key for key in required if segment.get(key) is None]
        if missing:
            raise ValueError(f"segment {index} 缺少必需字段：{', '.join(missing)}")
        if not isinstance(segment["blocks"], (list, tuple)):
            raise ValueError(f"segment {index} 的 blocks 必须是列表")
        total_size = int(segment.get("total_size", 0) or 0)
        allocated_size = int(segment.get("allocated_size", 0) or 0)
        active_size = int(segment.get("active_size", 0) or 0)
        device = segment.get("device", "?")
        segment_type = str(segment.get("segment_type", "unknown"))
        totals["reserved_bytes"] += total_size
        totals["allocated_bytes"] += allocated_size
        totals["active_bytes"] += active_size
        segment_rows.append(
            {
                "index": index,
                "device": device,
                "type": segment_type,
                "reserved_bytes": total_size,
                "allocated_bytes": allocated_size,
                "active_bytes": active_size,
                "inactive_bytes": max(0, total_size - active_size),
                "pending_free_bytes": max(0, active_size - allocated_size),
                "blocks": len(segment.get("blocks", ()) or ()),
            }
        )
        for block in segment.get("blocks", ()) or ():
            if not isinstance(block, Mapping):
                continue
            state = str(block.get("state", ""))
            size = int(block.get("size", 0) or 0)
            block_counts[state] += 1
            frames = _as_frames(block.get("frames"))
            addr = block.get("address")
            if state == "active_allocated" or state in PENDING_FREE_STATES:
                if frames:
                    # Classification is completed by the caller because the
                    # rule set is configurable.
                    segment_frames[addr] = frames
                elif state == "active_allocated" and addr not in traced_addresses:
                    baseline_addresses.add(addr)
                top_blocks.append(
                    {
                        "address": addr,
                        "size_bytes": size,
                        "frames": frames,
                        "segment_index": index,
                        "state": state,
                        "baseline": addr in baseline_addresses,
                    }
                )
            elif state == "inactive":
                top_blocks.append(
                    {
                        "address": addr,
                        "size_bytes": size,
                        "frames": frames,
                        "segment_index": index,
                        "inactive": True,
                    }
                )
    return {
        "totals": dict(totals),
        "segments": segment_rows,
        "baseline_addresses": baseline_addresses,
        "segment_frames": segment_frames,
        "top_blocks": top_blocks,
        "block_counts": dict(block_counts),
        "no_matching_segments_for_selected_device": bool(segments) and trace_index is not None and not segment_rows,
    }


def _classify(frames: Sequence[Mapping[str, Any]], rules: Sequence[CategoryRule]) -> str:
    if not frames:
        return "workspace_unknown"
    for rule in rules:
        if rule.matches(frames):
            return rule.name
    return "other"


def _category_order(rules: Sequence[CategoryRule]) -> list[str]:
    return [rule.name for rule in rules] + ["workspace_unknown", "other"]


def _allocation_frames(
    events: Sequence[Mapping[str, Any]],
    segment_frames: Mapping[Any, Sequence[Mapping[str, Any]]],
) -> dict[int, Sequence[Mapping[str, Any]]]:
    """Use allocation sites, recovering only the final live address lifetime."""
    live: dict[Any, int] = {}
    result: dict[int, Sequence[Mapping[str, Any]]] = {}
    for index, event in enumerate(events):
        addr = event.get("addr")
        if event.get("action") == "alloc":
            live[addr] = index
            if event.get("frames"):
                result[index] = event["frames"]
        elif event.get("action") == "free_completed":
            live.pop(addr, None)
    for addr, index in live.items():
        if index not in result and segment_frames.get(addr):
            result[index] = segment_frames[addr]
    return result


def _empty_categories(order: Sequence[str]) -> dict[str, int]:
    return dict.fromkeys(order, 0)


def _state_tuple(categories: Mapping[str, int], order: Sequence[str]) -> tuple[int, ...]:
    return tuple(int(categories.get(category, 0)) for category in order)


def _state_dict(values: Sequence[int], order: Sequence[str]) -> dict[str, int]:
    return {category: int(value) for category, value in zip(order, values, strict=True) if value}


def _replay(
    events: Sequence[Mapping[str, Any]],
    rules: Sequence[CategoryRule],
    baseline_addresses: set[Any],
    segment_frames: Mapping[Any, Sequence[Mapping[str, Any]]],
    baseline_bytes: int,
    max_points: int,
    *,
    final_reserved_bytes: int,
) -> dict[str, Any]:
    order = _category_order(rules)
    associated_frames = _allocation_frames(events, segment_frames)
    classification_cache: dict[tuple[tuple[str, str], ...], str] = {}

    def classify_cached(frames: Sequence[Mapping[str, Any]]) -> str:
        if not frames:
            return "workspace_unknown"
        key = tuple(
            (str(frame.get("name", "")), str(frame.get("filename", "")))
            for frame in frames
            if isinstance(frame, Mapping)
        )
        if key not in classification_cache:
            classification_cache[key] = _classify(frames, rules)
        return classification_cache[key]

    active: dict[Any, dict[str, Any]] = {}
    dynamic = _empty_categories(order)
    pending: set[Any] = set()
    points: dict[int, dict[str, Any]] = {}
    oom_points: dict[int, dict[str, Any]] = {}
    oom_events: list[dict[str, Any]] = []
    category_peak_points: dict[str, dict[str, Any]] = {}
    category_peaks = {category: {"bytes": 0, "event_index": -1, "trace_event_index": -1} for category in order}
    category_dynamics = {
        category: {
            "initial_bytes": 0,
            "final_replay_bytes": 0,
            "first_nonzero_event": None,
            "last_change_event": None,
            "increase_count": 0,
            "decrease_count": 0,
            "active_interval_count": 0,
            "zero_return_count": 0,
            "post_peak_min_bytes": None,
            "post_peak_min_event": None,
        }
        for category in order
    }
    peak_dynamic = -1
    peak_event_index = -1
    peak_trace_event_index = -1
    peak_values: tuple[int, ...] = tuple(0 for _ in order)
    peak_action = ""
    alloc_count = free_requested_count = free_completed_count = 0
    unmatched_free_completed = 0
    duplicate_alloc = 0
    segment_events = [event for event in events if event.get("action") in RESERVED_DELTAS]
    initial_reserved = final_reserved_bytes - sum(
        RESERVED_DELTAS[event["action"]] * event["size"] for event in segment_events
    )
    reserved_bytes = initial_reserved
    min_reserved = initial_reserved
    reserved_peak = {"bytes": 0, "event_index": -1, "trace_event_index": -1}
    peak_reserved_bytes = None

    def snapshot_point(index: int, event: Mapping[str, Any]) -> tuple[int, ...]:
        values = _state_tuple(dynamic, order)
        total = sum(values)
        item = {
            "event_index": index,
            "trace_event_index": event.get("trace_event_index", index),
            "action": str(event.get("action", "")),
            "addr": event.get("addr"),
            "size_bytes": int(event.get("size", 0) or 0),
            "values": values,
            "dynamic_total_bytes": total,
            "reserved_bytes": reserved_bytes if segment_events else None,
        }
        for category, size in zip(order, values, strict=True):
            stats = category_dynamics[category]
            previous = stats["final_replay_bytes"]
            if index == 0:
                stats["initial_bytes"] = size
            if size != previous:
                stats["last_change_event"] = index
                stats["increase_count" if size > previous else "decrease_count"] += 1
            if size and not previous:
                stats["active_interval_count"] += 1
                if stats["first_nonzero_event"] is None:
                    stats["first_nonzero_event"] = index
            elif previous and not size:
                stats["zero_return_count"] += 1
            stats["final_replay_bytes"] = size
            if size > category_peaks[category]["bytes"]:
                category_peaks[category] = {
                    "bytes": size,
                    "event_index": index,
                    "trace_event_index": int(event.get("trace_event_index", index)),
                }
                category_peak_points[category] = item
                stats["post_peak_min_bytes"] = size
                stats["post_peak_min_event"] = index
            elif stats["post_peak_min_bytes"] is not None and size < stats["post_peak_min_bytes"]:
                stats["post_peak_min_bytes"] = size
                stats["post_peak_min_event"] = index
        if len(events) <= max_points:
            points[index] = {**item, "point_kind": "event"}
        else:
            bucket_count = max(1, max_points)
            bucket = min(bucket_count - 1, index * bucket_count // max(1, len(events)))
            current = points.get(bucket)
            if current is None:
                points[bucket] = dict.fromkeys(("first", "last", "min", "max", "reserved_min", "reserved_max"), item)
            else:
                current["last"] = item
                if total < current["min"]["dynamic_total_bytes"]:
                    current["min"] = item
                if total > current["max"]["dynamic_total_bytes"]:
                    current["max"] = item
                if segment_events:
                    if reserved_bytes < current["reserved_min"]["reserved_bytes"]:
                        current["reserved_min"] = item
                    if reserved_bytes > current["reserved_max"]["reserved_bytes"]:
                        current["reserved_max"] = item
        return values

    for index, event in enumerate(events):
        action = event.get("action")
        addr = event.get("addr")
        size = max(0, int(event.get("size", 0) or 0))
        reserved_bytes += RESERVED_DELTAS.get(action, 0) * size
        min_reserved = min(min_reserved, reserved_bytes)
        if reserved_bytes > reserved_peak["bytes"] or reserved_peak["event_index"] < 0:
            reserved_peak = {
                "bytes": reserved_bytes,
                "event_index": index,
                "trace_event_index": int(event.get("trace_event_index", index)),
            }
        if action == "alloc":
            alloc_count += 1
            previous = active.pop(addr, None)
            if previous is not None:
                duplicate_alloc += 1
                if not previous["baseline"]:
                    dynamic[previous["category"]] -= previous["size"]
                pending.discard(addr)
            frames = associated_frames.get(index) or []
            is_baseline = addr in baseline_addresses
            category = "weight_baseline" if is_baseline else classify_cached(frames)
            active[addr] = {
                "size": size,
                "category": category,
                "frames": list(frames),
                "alloc_event": index,
                "pending": False,
                "baseline": is_baseline,
                "stream": event.get("stream"),
            }
            if not is_baseline:
                dynamic[category] = dynamic.get(category, 0) + size
        elif action == "free_requested":
            free_requested_count += 1
            if addr in active:
                active[addr]["pending"] = True
                pending.add(addr)
        elif action == "free_completed":
            free_completed_count += 1
            record = active.pop(addr, None)
            pending.discard(addr)
            if record is None:
                unmatched_free_completed += 1
            elif not record["baseline"]:
                dynamic[record["category"]] -= record["size"]
        values = snapshot_point(index, event)
        total = sum(values)
        if action == "oom":
            # A failed request has no allocation address and must never enter
            # the live map. device_free is a separate optional event field.
            device_free = event.get("device_free")
            try:
                device_free = int(device_free) if device_free is not None else None
            except (TypeError, ValueError):
                device_free = None
            if device_free is not None and device_free < 0:
                device_free = None
            frames = _as_frames(event.get("frames"))
            oom_events.append(
                {
                    "event_index": index,
                    "trace_event_index": event.get("trace_event_index", index),
                    "requested_bytes": size,
                    "device_free_bytes": device_free,
                    "stream": event.get("stream"),
                    "frames": frames,
                    "callstack": _stack_text(frames),
                    "state_before": {
                        "dynamic_bytes": total,
                        "by_category": _state_dict(values, order),
                        "estimated_active_bytes": baseline_bytes + total,
                        "reserved_bytes": reserved_bytes if segment_events else None,
                        "observed_pending_free_bytes": sum(active[addr]["size"] for addr in pending),
                        "observed_active_allocation_count": len(active),
                        "top_allocations": [
                            {
                                "address": address,
                                "size_bytes": record["size"],
                                "category": record["category"],
                                "alloc_event_index": record["alloc_event"],
                                "stream": record["stream"],
                                "pending_free": record["pending"],
                                "frames": record["frames"],
                                "callstack": _stack_text(record["frames"]),
                            }
                            for address, record in sorted(active.items(), key=lambda item: -item[1]["size"])[:20]
                        ],
                    },
                }
            )
            oom_points[index] = {
                "event_index": index,
                "trace_event_index": event.get("trace_event_index", index),
                "action": "oom",
                "addr": None,
                "size_bytes": size,
                "values": values,
                "dynamic_total_bytes": total,
                "reserved_bytes": reserved_bytes if segment_events else None,
            }
        if action in ALLOCATION_ACTIONS and total > peak_dynamic:
            peak_dynamic = total
            peak_event_index = index
            peak_trace_event_index = int(event.get("trace_event_index", index))
            peak_values = values
            peak_action = str(action)
            peak_reserved_bytes = reserved_bytes if segment_events else None

    if peak_dynamic < 0:
        peak_dynamic = 0
    final_values = _state_tuple(dynamic, order)
    final_dynamic = sum(final_values)
    # Convert bucket envelope to a compact, ordered list.  The exact peak is
    # inserted even if it was not one of the bucket extrema.
    if len(events) <= max_points:
        timeline = [points[index] for index in sorted(points)]
    else:
        selected: dict[int, dict[str, Any]] = {}
        for bucket in sorted(points):
            envelope = points[bucket]
            for key in ("first", "min", "max", "reserved_min", "reserved_max", "last"):
                item = envelope[key]
                selected[item["event_index"]] = {**item, "point_kind": key}
        if peak_event_index >= 0:
            selected[peak_event_index] = {
                "event_index": peak_event_index,
                "trace_event_index": events[peak_event_index].get("trace_event_index", peak_event_index),
                "action": peak_action,
                "addr": events[peak_event_index].get("addr"),
                "size_bytes": int(events[peak_event_index].get("size", 0) or 0),
                "values": peak_values,
                "dynamic_total_bytes": peak_dynamic,
                "reserved_bytes": peak_reserved_bytes,
                "point_kind": "peak",
            }
        for item in category_peak_points.values():
            selected.setdefault(item["event_index"], {**item, "point_kind": "category_peak"})
        for index, item in oom_points.items():
            selected[index] = {**item, "point_kind": "oom"}
        timeline = [selected[index] for index in sorted(selected)]
    reserved_available = (
        bool(segment_events) and min_reserved >= 0 and all(event["size"] > 0 for event in segment_events)
    )
    reserved_reason = ""
    if not segment_events:
        reserved_reason = "记录中没有 segment 事件，无法还原 PTA reserved 的历史变化；图中仅标出快照结束时的值。"
    elif not reserved_available:
        reserved_reason = "segment 事件大小无效或 reserved 回放出现负值；图中仅标出快照结束时的值。"
    if not reserved_available:
        for oom in oom_events:
            oom["state_before"]["reserved_bytes"] = None
    for item in timeline:
        if not reserved_available:
            item["reserved_bytes"] = None
        item["categories"] = _state_dict(item.pop("values"), order)
        item["weight_baseline_bytes"] = baseline_bytes
        item["estimated_total_bytes"] = baseline_bytes + item["dynamic_total_bytes"]
    peak_records = sorted(
        (record for record in active.values() if not record["baseline"]),
        key=lambda record: record["size"],
        reverse=True,
    )

    # Reconstruct the active set at the exact peak.  This second pass avoids
    # retaining a copy of a potentially very large active map at every new
    # high-water mark.
    peak_active: dict[Any, dict[str, Any]] = {}
    for index, event in enumerate(events):
        if index > peak_event_index:
            break
        action = event.get("action")
        addr = event.get("addr")
        if action == "alloc":
            frames = associated_frames.get(index) or []
            is_baseline = addr in baseline_addresses
            peak_active[addr] = {
                "size": max(0, int(event.get("size", 0) or 0)),
                "category": "weight_baseline" if is_baseline else classify_cached(frames),
                "frames": list(frames),
                "baseline": is_baseline,
            }
        elif action == "free_completed":
            peak_active.pop(addr, None)
    peak_category = Counter()
    for record in peak_active.values():
        if not record["baseline"]:
            peak_category[record["category"]] += record["size"]
    peak_top = sorted(
        (record for record in peak_active.values() if not record["baseline"]),
        key=lambda record: record["size"],
        reverse=True,
    )[:20]
    top_payload = [
        {
            "size_bytes": record["size"],
            "category": record["category"],
            "frames": record["frames"],
            "callstack": _stack_text(record["frames"]),
        }
        for record in peak_top
    ]
    return {
        "timeline": timeline,
        "oom_events": oom_events,
        "reserved_history": {
            "available": reserved_available,
            "source": "final segments minus net segment alloc/free/map/unmap changes",
            "initial_bytes": initial_reserved if reserved_available else None,
            "final_bytes": final_reserved_bytes,
            "peak": reserved_peak if reserved_available else None,
            "segment_event_count": len(segment_events),
            "reason": reserved_reason,
        },
        "category_order": order,
        "category_peaks": category_peaks,
        "category_dynamics": category_dynamics,
        "final_categories": {category: value for category, value in zip(order, final_values, strict=True) if value},
        "final_dynamic_bytes": final_dynamic,
        "peak_dynamic_bytes": max(0, peak_dynamic),
        "peak_event_index": peak_event_index,
        "peak_trace_event_index": peak_trace_event_index,
        "peak_action": peak_action,
        "peak_categories": dict(peak_category),
        "peak_top_allocations": top_payload,
        "alloc_count": alloc_count,
        "free_requested_count": free_requested_count,
        "free_completed_count": free_completed_count,
        "unmatched_free_completed": unmatched_free_completed,
        "duplicate_alloc": duplicate_alloc,
        "allocations_with_frames": len(associated_frames),
        "pending_free_requested": len(pending),
        "final_active_allocation_count": len(active),
        "event_count": len(events),
        "final_top_allocations": [
            {
                "size_bytes": record["size"],
                "category": record["category"],
                "frames": record["frames"],
                "callstack": _stack_text(record["frames"]),
            }
            for record in peak_records[:20]
        ],
    }


def _classify_static_blocks(info: Mapping[str, Any], rules: Sequence[CategoryRule]) -> Counter:
    categories = Counter()
    for block in info.get("top_blocks", ()):
        if block.get("inactive"):
            continue
        category = "weight_baseline" if block.get("baseline") else _classify(block["frames"], rules)
        categories[category] += int(block.get("size_bytes", 0) or 0)
    return categories


def _phases(
    timeline: Sequence[Mapping[str, Any]],
    category_order: Sequence[str],
    phase_count: int = 10,
) -> list[dict[str, Any]]:
    if not timeline:
        return []
    phase_count = min(phase_count, len(timeline))
    phases: list[dict[str, Any]] = []
    for phase in range(phase_count):
        start = phase * len(timeline) // phase_count
        end = max(start + 1, (phase + 1) * len(timeline) // phase_count)
        points = timeline[start:end]
        totals = [int(point["dynamic_total_bytes"]) for point in points]
        first = totals[0]
        last = totals[-1]
        dominant = Counter()
        for point in points:
            dominant.update(point.get("categories", {}))
        phases.append(
            {
                "index": phase,
                "start_event": points[0]["event_index"],
                "end_event": points[-1]["event_index"],
                "min_dynamic_bytes": min(totals),
                "max_dynamic_bytes": max(totals),
                "net_change_bytes": last - first,
                "dominant_category": dominant.most_common(1)[0][0] if dominant else "",
            }
        )
    return phases


def _write_csv(path: Path, timeline: Sequence[Mapping[str, Any]], category_order: Sequence[str]) -> None:
    used: set[str] = set()
    fields: list[tuple[str, str]] = []
    for category in category_order:
        slug = re.sub(r"[^a-zA-Z0-9_]+", "_", category).strip("_").lower() or "category"
        original = slug
        suffix = 2
        while slug in used:
            slug = f"{original}_{suffix}"
            suffix += 1
        used.add(slug)
        fields.append((category, slug))
    header = [
        "event_index",
        "trace_event_index",
        "point_kind",
        "action",
        "addr",
        "size_bytes",
        "weight_baseline_bytes",
    ]
    header += [slug for _, slug in fields]
    header += [
        "dynamic_total_bytes",
        "dynamic_total_gib",
        "estimated_total_bytes",
        "estimated_total_gib",
        "reserved_bytes",
        "reserved_gib",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for point in timeline:
            row = [
                point["event_index"],
                point.get("trace_event_index", point["event_index"]),
                point.get("point_kind", "event"),
                point.get("action", ""),
                point.get("addr", ""),
                point.get("size_bytes", 0),
                point.get("weight_baseline_bytes", 0),
            ]
            categories = point.get("categories", {})
            row.extend(categories.get(category, 0) for category, _ in fields)
            dynamic_total = int(point.get("dynamic_total_bytes", 0))
            estimated_total = int(point.get("estimated_total_bytes", 0))
            reserved = point.get("reserved_bytes")
            row += [
                dynamic_total,
                _gib(dynamic_total),
                estimated_total,
                _gib(estimated_total),
                reserved,
                _gib(reserved) if reserved is not None else None,
            ]
            writer.writerow(row)


def _plot(
    path: Path,
    timeline: Sequence[Mapping[str, Any]],
    rules: Sequence[CategoryRule],
    peak_event: int,
    baseline_bytes: int,
    baseline_overridden: bool = False,
    replay_delta_bytes: int = 0,
    reserved_final_bytes: int | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    # DejaVu Sans ships with Matplotlib. Keep chart text ASCII so rendering
    # works without system CJK fonts; report labels retain their own language.
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    if not timeline:
        raise ValueError("trace 没有 alloc/free 事件，无法绘图")
    order = _category_order(rules)
    labels = {}
    for rule in rules:
        label = rule.plot_label or rule.label
        labels[rule.name] = label if label.isascii() else rule.name.encode("ascii", "backslashreplace").decode()
    colors = {rule.name: rule.color for rule in rules}
    labels.update({"workspace_unknown": "No allocation stack", "other": "Other (unclassified)"})
    colors.update({"workspace_unknown": "#B19A38", "other": "#A85838"})
    ink, grid, baseline_color = "#20395B", "#E2EBF5", "#2B466F"
    reserved_color = "#B33C32"
    x = [point["event_index"] for point in timeline]
    values = {category: [point.get("categories", {}).get(category, 0) for point in timeline] for category in order}
    maxima = {category: max(values[category]) for category in order}
    visible = [category for category in order if maxima[category] > 0]
    # Both panels and the legend share exactly the same semantic colors.
    # Lower panels use MiB so small allocations do not round to zero GiB.
    fig = plt.figure(figsize=(17, 10.5), facecolor="white")
    overview = fig.add_axes((0.065, 0.555, 0.665, 0.285))
    dynamic = fig.add_axes((0.065, 0.145, 0.665, 0.305), sharex=overview)
    legend = fig.add_axes((0.765, 0.48, 0.22, 0.36))
    legend.set_axis_off()

    def style_axis(axis: Any, ylabel: str) -> None:
        axis.set_facecolor("white")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=grid, linewidth=0.8, linestyle="-")
        axis.spines[["top", "right"]].set_visible(False)
        for spine in ("left", "bottom"):
            axis.spines[spine].set_color(grid)
        axis.tick_params(colors=ink, labelsize=10, length=0, pad=7)
        axis.set_ylabel(ylabel, color=ink, fontsize=10, labelpad=10)
        axis.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
        axis.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        axis.set_xlim(x[0], max(x[-1], x[0] + 1))

    style_axis(overview, "Allocator memory (GiB)")
    style_axis(dynamic, "Dynamic active (MiB)")
    overview.tick_params(labelbottom=False)
    dynamic.set_xlabel("Allocator event index (zero-based, not elapsed time)", color=ink, fontsize=10, labelpad=12)
    overview.set_title("Overview / Active estimate + PTA reserved", loc="left", color=ink, fontsize=13, pad=18)
    dynamic.set_title("Category curves / Live allocations", loc="left", color=ink, fontsize=13, pad=18)

    bottom = [baseline_bytes / GIB] * len(x)
    overview.fill_between(x, 0, bottom, step="post", color=baseline_color, linewidth=0)
    for category in visible:
        upper = [a + b / GIB for a, b in zip(bottom, values[category], strict=True)]
        overview.fill_between(x, bottom, upper, step="post", color=colors[category], linewidth=0, alpha=0.82)
        bottom = upper
        dynamic.step(
            x,
            [value / 1024**2 for value in values[category]],
            where="post",
            color=colors[category],
            linewidth=1.45,
            linestyle="-",
        )
    overview.step(x, bottom, where="post", color=ink, linewidth=0.8, linestyle="-")
    reserved = [point.get("reserved_bytes") for point in timeline]
    overview_max = max(max(bottom), 1e-9)
    if all(value is not None for value in reserved):
        overview.step(
            x,
            [value / GIB for value in reserved],
            where="post",
            color=reserved_color,
            linewidth=1.45,
            linestyle="-",
            zorder=4,
        )
        overview_max = max(overview_max, max(reserved) / GIB)
        reserved_label = "PTA reserved"
        reserved_value = f"peak {_fmt_bytes(max(reserved))}"
    elif reserved_final_bytes is not None:
        overview.plot(x[-1], reserved_final_bytes / GIB, "o", color=reserved_color, markersize=4, clip_on=False)
        overview_max = max(overview_max, reserved_final_bytes / GIB)
        reserved_label = "PTA reserved (final)"
        reserved_value = _fmt_bytes(reserved_final_bytes)
    else:
        reserved_label = ""
    if reserved_label:
        legend.plot(
            [0, 0.07],
            [1.13, 1.13],
            color=reserved_color,
            linewidth=1.45,
            linestyle="-" if reserved_label == "PTA reserved" else "None",
            marker=None if reserved_label == "PTA reserved" else "o",
            transform=legend.transAxes,
            clip_on=False,
        )
        legend.text(
            0.10, 1.13, reserved_label, va="center", color=reserved_color, fontsize=9.5, transform=legend.transAxes
        )
        legend.text(
            1,
            1.13,
            reserved_value,
            va="center",
            ha="right",
            color=reserved_color,
            fontsize=9.5,
            transform=legend.transAxes,
        )
    overview.set_ylim(0, overview_max * 1.18)
    largest = max(maxima.values(), default=0)
    dynamic.set_ylim(0, max(largest / 1024**2, 1e-9) * 1.1)

    # Use line handles, not filled patches, for the category curves. Numeric
    # maxima also make tiny nonzero series distinguishable from absent ones.
    legend.text(0, 1.02, "Category", color=ink, fontsize=11, weight="bold")
    legend.text(1, 1.02, "High-water mark", color=ink, fontsize=10, ha="right")
    legend_items = [("weight_baseline", baseline_bytes)] + [(category, maxima[category]) for category in visible]
    labels["weight_baseline"] = "Weight"
    colors["weight_baseline"] = baseline_color
    spacing = min(0.085, 0.88 / max(len(legend_items), 1))
    for index, (category, size) in enumerate(legend_items):
        y = 0.93 - index * spacing
        legend.plot([0, 0.07], [y, y], color=colors[category], linewidth=2.4, linestyle="-", transform=legend.transAxes)
        # Wrap compound descriptions without shrinking the type.
        label = labels[category].replace(" / ", " /\n")
        if len(label) > 25:
            label = label.replace(" (", "\n(", 1)
        legend.text(0.10, y, label, va="center", color=ink, fontsize=9.5, transform=legend.transAxes)
        legend.text(
            1, y, _fmt_bytes(size), va="center", ha="right", color=ink, fontsize=9.5, transform=legend.transAxes
        )
    legend.text(
        0,
        -0.02,
        "Peaks may occur at different events; do not sum.",
        color=ink,
        fontsize=8.5,
        transform=legend.transAxes,
    )
    legend.set_xlim(0, 1)
    legend.set_ylim(0, 1)

    small = [category for category in visible if maxima[category] < largest * 0.04]
    if small:
        detail = fig.add_axes((0.795, 0.145, 0.19, 0.21), sharex=dynamic)
        style_axis(detail, "MiB")
        detail.set_title("Small categories / Separate scale", loc="left", color=ink, fontsize=11, pad=14)
        for category in small:
            detail.step(
                x,
                [value / 1024**2 for value in values[category]],
                where="post",
                color=colors[category],
                linewidth=1.3,
                linestyle="-",
            )
        detail.set_ylim(0, max(maxima[category] for category in small) / 1024**2 * 1.15)
        # Do not change the shared x locator just to reduce this panel's ticks.
        detail.tick_params(axis="x", labelsize=8)
        detail.text(
            0, -0.26, "Same colors as the curves and legend", color=ink, fontsize=8.5, transform=detail.transAxes
        )

    if peak_event in x:
        peak = bottom[x.index(peak_event)]
        overview.plot(peak_event, peak, "o", color=ink, markersize=4)
        overview.annotate(
            f"Estimated peak {peak:.3f} GiB / event {peak_event:,}",
            xy=(peak_event, peak),
            xytext=(6 if peak_event < x[-1] * 0.6 else -6, 12),
            textcoords="offset points",
            color=ink,
            fontsize=10,
            zorder=5,
            ha="left" if peak_event < x[-1] * 0.6 else "right",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2},
        )
        for axis in (overview, dynamic):
            axis.axvline(peak_event, color=ink, linestyle="-", linewidth=0.8, alpha=0.6)

    source_name = path.stem.removesuffix("_timeline").encode("ascii", "backslashreplace").decode()
    fig.text(0.065, 0.945, "Memory snapshot", color=ink, fontsize=23, weight="bold")
    fig.text(
        0.065, 0.905, f"{source_name} / Single-file history / {x[-1] + 1:,} allocator events", color=ink, fontsize=11
    )
    baseline_note = "Weight: external baseline override. " if baseline_overridden else "Weight: inferred baseline. "
    fig.text(
        0.065,
        0.058,
        baseline_note + "Allocation-stack attribution. Checkpoint includes forward workspace; "
        "optimizer includes states and buffers.",
        color=ink,
        fontsize=9,
    )
    note = "Active = trace replay + weight baseline. Reserved = allocator segments; excludes external allocations."
    if replay_delta_bytes:
        note += f"  Replay - final segments (dynamic): {_fmt_bytes(replay_delta_bytes)}."
    fig.text(0.065, 0.03, note, color=ink, fontsize=9)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def _analysis_payload(
    input_path: Path,
    trace_index: int | None,
    info: Mapping[str, Any],
    replay: Mapping[str, Any],
    rules: Sequence[CategoryRule],
    baseline_bytes: int,
    inferred_baseline: int,
    top_n: int,
) -> dict[str, Any]:
    totals = info["totals"]
    static_categories = _classify_static_blocks(info, rules)
    # ``segments`` is the authoritative state at the instant the snapshot was
    # taken.  A trace can end before a workspace allocation receives a
    # free_completed event (for example, a 322 MiB block may already be
    # inactive in segments), so do not use the replay map as the final active
    # total.  Use segment active blocks for the final breakdown and replay only
    # for the dynamic high-water mark.
    final_dynamic_categories: dict[str, int] = {}
    for category, value in static_categories.items():
        if category != "weight_baseline" and value:
            final_dynamic_categories[category] = value
    final_dynamic_bytes = sum(final_dynamic_categories.values())
    static_top = []
    for block in sorted(
        (item for item in info.get("top_blocks", ()) if not item.get("inactive")),
        key=lambda item: int(item.get("size_bytes", 0) or 0),
        reverse=True,
    )[:top_n]:
        frames = block.get("frames", ())
        category = "weight_baseline" if block.get("baseline") else _classify(frames, rules)
        static_top.append(
            {
                "address": block.get("address"),
                "size_bytes": int(block.get("size_bytes", 0) or 0),
                "category": category,
                "segment_index": block.get("segment_index"),
                "state": block.get("state"),
                "frames": list(frames),
                "callstack": _stack_text(frames),
            }
        )
    inactive = max(0, totals.get("reserved_bytes", 0) - totals.get("active_bytes", 0))
    peak_event = replay.get("peak_event_index", -1)
    payload = {
        "input": str(input_path),
        "trace_index": trace_index,
        "snapshot": {
            **totals,
            "no_matching_segments_for_selected_device": info["no_matching_segments_for_selected_device"],
            "inactive_bytes": inactive,
            "pending_free_bytes": max(0, totals.get("active_bytes", 0) - totals.get("allocated_bytes", 0)),
            "fragmentation_percent": (inactive / totals["reserved_bytes"] * 100)
            if totals.get("reserved_bytes")
            else 0.0,
            "inactive_cache_percent": (inactive / totals["reserved_bytes"] * 100)
            if totals.get("reserved_bytes")
            else 0.0,
            "fragmentation_percent_note": "兼容别名，等于 inactive_cache_percent，不表示碎片率",
            "device_total_memory_bytes": None,
            "device_total_memory_note": "snapshot 未记录设备总容量；需要设备工具/profiler 独立测量",
        },
        "static": {
            "inferred_weight_baseline_bytes": inferred_baseline,
            "weight_baseline_bytes": baseline_bytes,
            "weight_baseline_overridden": baseline_bytes != inferred_baseline,
            "active_by_category": dict(static_categories),
            "segment_count": len(info.get("segments", [])),
            "block_counts": info.get("block_counts", {}),
            "segments": info.get("segments", []),
        },
        "final_active": {
            "dynamic_bytes": final_dynamic_bytes,
            "by_category": final_dynamic_categories,
            "estimated_active_bytes": baseline_bytes + final_dynamic_bytes,
            "snapshot_active_bytes": totals.get("active_bytes", 0),
            "replay_dynamic_bytes_before_segment_reconciliation": replay.get("final_dynamic_bytes", 0),
        },
        "dynamic_peak": {
            "bytes": replay.get("peak_dynamic_bytes", 0),
            "estimated_absolute_active_bytes": baseline_bytes + replay.get("peak_dynamic_bytes", 0),
            "event_index": peak_event,
            "trace_event_index": replay.get("peak_trace_event_index", peak_event),
            "action": replay.get("peak_action", ""),
            "by_category": replay.get("peak_categories", {}),
            "top_allocations": replay.get("peak_top_allocations", [])[:top_n],
        },
        "replay": {
            key: replay.get(key, 0)
            for key in (
                "alloc_count",
                "free_requested_count",
                "free_completed_count",
                "unmatched_free_completed",
                "duplicate_alloc",
                "allocations_with_frames",
                "pending_free_requested",
                "final_active_allocation_count",
                "event_count",
            )
        },
        "timeline": {
            "event_count": replay.get("event_count", 0),
            "point_count": len(replay.get("timeline", [])),
            "category_order": replay.get("category_order", []),
            "category_peaks": replay.get("category_peaks", {}),
            "category_dynamics": replay.get("category_dynamics", {}),
            "phases": _phases(replay.get("timeline", []), replay.get("category_order", [])),
        },
        "reserved_history": replay["reserved_history"],
        "oom_events": replay["oom_events"],
        "top_final_allocations": static_top,
        "top_final_allocations_source": "segments active blocks",
        "top_replay_final_allocations": replay.get("final_top_allocations", [])[:top_n],
        "top_static_allocations": static_top,
        "rules": [
            {
                "name": rule.name,
                "label": rule.label,
                "plot_label": rule.plot_label,
                "color": rule.color,
                "names": list(rule.names),
                "files": list(rule.files),
                "exact_names": list(rule.exact_names),
                "required_files": list(rule.required_files),
                "stop_names": list(rule.stop_names),
            }
            for rule in rules
        ],
        "limitations": [
            "未在事件记录中出现、且没有调用栈的 active_allocated 内存块仅用于推断权重基线，可能混入其他持久分配。",
            "释放事件的栈可能指向释放位置，不用于判断分配来源；缺少分配栈时保留为未知。",
            "事件中的分配大小和 segment 中的内存块大小可能分别是请求值和对齐值，因此回放总量是估计值。",
            "优化器类别包括该调用路径的状态和临时工作区；未使用的缓存的比例不能单独证明碎片问题。",
            "激活内存类别由调用栈推断；快照不提供张量名称和形状，无法仅凭快照精确拆出每一层激活。",
            "PyTorch allocator 快照无法完整覆盖设备驱动、通信库内部及主机或卸载内存。",
            "单个快照不能证明跨步骤泄漏；需要对比同一 rank 的多个步骤。",
        ],
    }
    return payload


def _default_semantics(rules: Sequence[Mapping[str, Any]]) -> set[str]:
    """Only reuse built-in explanations when the matching criteria are intact."""
    defaults = {rule.name: rule for rule in DEFAULT_RULES}
    return {"workspace_unknown", "other"} | {
        rule["name"]
        for rule in rules
        if rule["name"] in defaults
        and all(
            tuple(rule.get(key, ())) == getattr(defaults[rule["name"]], key)
            for key in ("names", "files", "exact_names", "required_files", "stop_names")
        )
    }


def _diagnostics(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Turn observed allocator quantities into bounded, model-independent checks."""
    peak, replay, final = payload["dynamic_peak"], payload["replay"], payload["final_active"]
    categories = peak["by_category"]
    unknown = sum(categories.get(name, 0) for name in ("workspace_unknown", "other"))
    peak_bytes = peak["bytes"]
    gap = final.get("replay_minus_segment_dynamic_bytes", 0)
    available = peak["event_index"] >= 0
    labels = {rule["name"]: rule["label"] for rule in payload["rules"]}
    labels.update({"workspace_unknown": "无调用栈的激活内存", "other": "有调用栈但未归类的分配"})
    default_semantics = _default_semantics(payload["rules"])
    checks = []
    if not available or gap or replay["unmatched_free_completed"] or replay["duplicate_alloc"]:
        checks.append(
            {
                "category": None,
                "priority": "先核对采集",
                "evidence": (
                    f"回放结束时的分类激活内存比快照中{'多' if gap >= 0 else '少'} {_fmt_bytes(abs(gap))}；"
                    f"未配对释放 {replay['unmatched_free_completed']} 次，重复分配 {replay['duplicate_alloc']} 次。"
                    if available
                    else "没有可回放的分配或释放事件，只能分析快照结束时的 segments。"
                ),
                "action": "在目标区间开始前开启 history，确认事件容量未截断；另采短区间，对照同一采集点的 segments。",
                "validation": "记录差值是否缩小；区分请求大小与 allocator 对齐，未核清前不把峰值作为精确设备占用。",
            }
        )
    actions = {
        "optimizer_state": (
            "检查状态初始化、更新算子和 bucket 的分配栈；分别采首步与稳态。确认是持久状态后再评估分片或卸载。",
            "比较更新阶段峰值、快照结束时的状态量及吞吐；临时 buffer 的峰值不能当作持久状态大小。",
        ),
        "gradient": (
            "检查梯度 dtype、梯度累积和归约 buffer 的重叠存活；固定有效 batch，仅改变一个累积或分片配置。",
            "比较峰值梯度量和总峰值，同时检查梯度数值与通信开销。",
        ),
        "fsdp_communication": (
            "核对 all-gather/unshard 的参数组大小和预取重叠；在框架支持时比较更细分组或更少预取。",
            "比较聚合 buffer 峰值、总峰值和通信等待；分组调整可能降低吞吐。",
        ),
        "moe_communication": (
            "定位 token dispatch/gather/combine 栈，结合 profiler 核对路由 buffer 大小及是否实际通信。",
            "固定 token 数与并行策略比较 buffer 峰值；不能从此类别推断跨卡通信量。",
        ),
        "activation_checkpoint": (
            "区分 checkpoint 输入与该区域的前向临时量；对照 microbatch、序列长度或 checkpoint 粒度。",
            "一次只改一个变量，比较总峰值与吞吐；该类别不等于全部保留到反向的激活。",
        ),
        "activation_recompute": (
            "定位重计算栈中的大临时量；对照 checkpoint 范围，必要时比较选择性保存与重算。",
            "同时比较前向驻留量、重算峰值和吞吐；增加保存可能降低重算峰值，但增加前后向期间的驻留量。",
        ),
        "forward_working_set": (
            "检查峰值大分配对应的前向或 loss 算子与 shape；对照 microbatch/序列长度，临时大张量可评估分块。",
            "固定有效 batch 或注明 token 数变化，比较总峰值与吞吐；确认保存激活后再评估 checkpoint。",
        ),
        "backward_intermediate": (
            "从峰值分配栈定位反向算子，结合 profiler 补齐 shape/dtype，核对其临时 buffer 和相邻算子的存活重叠。",
            "对同一输入比较实现或计算粒度，检查峰值、数值及吞吐；不凭栈名把全部字节视为参数梯度。",
        ),
        "workspace_unknown": (
            "优先补采 allocation Python/C++ 栈，检查后端 history 支持；预热后采短区间，核对未释放工作区。",
            "比较未知字节占比和回放差值；没有栈证据时不强行命名为激活、权重或驱动占用。",
        ),
        "other": (
            "检查有栈未归类的大分配，按操作和框架证据补充 --rules；不要按模型名或张量大小猜类别。",
            "核对新规则命中的真实栈，并检查总量守恒；归类变化本身不代表节省内存。",
        ),
    }
    custom_action = (
        "检查该自定义类别的峰值分配栈，确认规则边界，再对单个配置变量做对照实验。",
        "比较相同记录范围、设备和配置下的总峰值，保留数值与吞吐检查。",
    )
    for category, size in sorted(categories.items(), key=lambda item: -item[1])[:3]:
        if not size:
            continue
        action, validation = actions[category] if category in default_semantics else custom_action
        checks.append(
            {
                "category": category,
                "priority": "峰值贡献",
                "evidence": (
                    f"{labels.get(category, category)}：{_fmt_bytes(size)}，"
                    f"占分类激活内存峰值 {size / peak_bytes:.1%}。"
                ),
                "action": action,
                "validation": validation,
            }
        )
    # An optimizer's own high-water mark can occur well away from the total
    # peak; distinguish this transient pressure from persistent state.
    optimizer_peak = payload["timeline"]["category_peaks"].get("optimizer_state", {})
    optimizer_max = optimizer_peak.get("bytes", 0)
    if (
        "optimizer_state" in default_semantics
        and optimizer_max > categories.get("optimizer_state", 0)
        and optimizer_max > final["by_category"].get("optimizer_state", 0)
        and not any(check["category"] == "optimizer_state" for check in checks)
    ):
        action, validation = actions["optimizer_state"]
        checks.append(
            {
                "category": "optimizer_state",
                "priority": "其他时刻的峰值",
                "evidence": (
                    f"优化器自身峰值为 {_fmt_bytes(optimizer_max)}，出现在事件 {optimizer_peak['event_index']}；"
                    f"快照结束时为 {_fmt_bytes(final['by_category'].get('optimizer_state', 0))}。"
                ),
                "action": action,
                "validation": validation,
            }
        )
    return {
        "peak_available": available,
        "peak_unclassified_bytes": unknown,
        "peak_classified_percent": (peak_bytes - unknown) / peak_bytes * 100 if peak_bytes else None,
        "allocation_stack_coverage_percent": replay["allocations_with_frames"] / replay["alloc_count"] * 100
        if replay["alloc_count"]
        else None,
        "replay_segment_gap_bytes": gap,
        "replay_gap_percent_of_dynamic_peak": abs(gap) / peak_bytes * 100 if peak_bytes else None,
        "checks": checks,
    }


def _curve_analysis(payload: Mapping[str, Any]) -> list[dict[str, str]]:
    """Explain measured changes without assigning training phases from shape."""
    meanings = {
        "optimizer_state": "优化器调用路径的状态、更新中间量和 bucket。"
        "峰值不等于持久状态大小；卸载到 host 的状态不在图中。",
        "gradient": "可识别的参数梯度、累积梯度与梯度归约 buffer，可能同时存活；不能直接按一个参数副本估算。",
        "moe_communication": "Token 分发、选择、合并与通信路径的 buffer；"
        "可含 attention、本地路由，不等同于 MoE 跨卡通信量。",
        "fsdp_communication": "FSDP 参数 gather、unshard、reshard 和预取路径的 buffer；"
        "预取或不同 dtype 可造成多个副本重叠。",
        "activation_recompute": "激活检查点重计算路径中仍在使用的内存，包括重算临时结果；"
        "更省前向驻留量也可能带来重算峰值。",
        "activation_checkpoint": "激活检查点前向路径的分配，既有保留的输入，也有当场释放的工作区，"
        "不等于保存激活的精确大小。",
        "backward_intermediate": "反向执行路径的中间结果和临时量，也可能包含未被更具体规则识别的参数梯度。",
        "forward_working_set": "前向与 loss 路径的激活、输出和临时量；只有其中一部分需要保留到反向。",
        "workspace_unknown": "缺少分配栈的激活内存，用途未知；不能将其命名为固定驱动占用或直接判为泄漏。",
        "other": "有分配栈但未命中当前规则的激活内存；需查看实际操作后补充分类，用途并未由脚本确定。",
    }
    labels = {rule["name"]: rule.get("plot_label") or rule["label"] for rule in payload["rules"]}
    labels.update({"workspace_unknown": "No allocation stack", "other": "Other (unclassified)"})
    default_semantics = _default_semantics(payload["rules"])
    for rule in payload["rules"]:
        if rule["name"] not in default_semantics:
            meanings[rule["name"]] = "按本次自定义分配栈规则归类；具体用途与生命周期需要结合规则和源码核验。"
    peak, static, final = payload["dynamic_peak"], payload["static"], payload["final_active"]
    baseline = static["weight_baseline_bytes"]
    curves = [
        {
            "category": "weight_baseline",
            "label": "Weight",
            "meaning": "叠加在激活内存类别下方的持久占用估计值；水平线来自分析方法，不能反映权重的实际生命周期。",
            "observation": (
                f"整段记录使用的基线为 {_fmt_bytes(baseline)}。"
                + (
                    "该数值由外部提供。"
                    if static["weight_baseline_overridden"]
                    else "该数值根据快照结束时没有调用栈、且未出现在事件记录中的激活内存推断，可能混入其他持久占用。"
                )
            ),
        }
    ]
    curves.insert(
        0,
        {
            "category": "active_estimate",
            "label": "Active estimate（Overview 堆叠总高度）",
            "meaning": "回放得到的分类激活内存与 Weight 基线之和；收到释放请求后仍计入，直到释放完成才扣除。",
            "observation": (
                f"记录期间的峰值为 {_fmt_bytes(peak['estimated_absolute_active_bytes'])}，"
                f"出现在事件 {peak['event_index']:,}；回放结束时为 "
                f"{_fmt_bytes(baseline + final['replay_dynamic_bytes_before_segment_reconciliation'])}，"
                f"快照结束时按 segments 统计的激活内存为 {_fmt_bytes(payload['snapshot'].get('active_bytes', 0))}。"
                "两者存在差异时，不能把回放结束值当作实际残留量。"
                if payload["diagnostics"]["peak_available"]
                else "没有可回放的分配或释放记录，无法描述激活内存的变化。"
            ),
        },
    )
    reserved = payload["reserved_history"]
    reserved_observation = f"仅有快照结束时的数值 {_fmt_bytes(reserved['final_bytes'])}，无法推断此前的变化。"
    if reserved["available"]:
        reserved_observation = (
            f"回放开始前保留 {_fmt_bytes(reserved['initial_bytes'])}；记录期间的峰值为 "
            f"{_fmt_bytes(reserved['peak']['bytes'])}，出现在事件 {reserved['peak']['event_index']:,}；"
            f"快照结束时为 {_fmt_bytes(reserved['final_bytes'])}。"
        )
    curves.insert(
        1,
        {
            "category": "reserved",
            "label": "PTA reserved",
            "meaning": "内存分配器持有的 segment 总量，包含激活内存与缓存；不与堆叠类别相加，也不代表设备总占用。",
            "observation": reserved_observation
            + f"快照结束时，未使用的缓存为 {_fmt_bytes(payload['snapshot']['inactive_bytes'])}。"
            "激活内存回落后，保留内存仍处于高位可能是为了复用缓存，不能据此判定泄漏或碎片。",
        },
    )
    for category in payload["timeline"]["category_order"]:
        maximum = payload["timeline"]["category_peaks"].get(category, {})
        final_size = final["by_category"].get(category, 0)
        if not maximum.get("bytes") and not final_size:
            continue
        stats = payload["timeline"]["category_dynamics"].get(category, {})
        if maximum.get("bytes") and stats:
            observation = (
                f"首次出现于事件 {stats['first_nonzero_event']:,}；"
                f"在事件 {maximum['event_index']:,} 达到峰值 {_fmt_bytes(maximum['bytes'])}；"
                f"从峰值到记录结束期间的最低值为 {_fmt_bytes(stats['post_peak_min_bytes'])}"
                f"，出现在事件 {stats['post_peak_min_event']:,}。"
                f"整段记录包含 {stats['active_interval_count']:,} 个非零区间，"
                f"期间 {stats['zero_return_count']:,} 次降至零；"
                f"回放结束时为 {_fmt_bytes(stats['final_replay_bytes'])}，快照结束时为 {_fmt_bytes(final_size)}。"
            )
            if not stats["decrease_count"]:
                observation += "记录期间未观察到下降；需核对采集结束时所处的阶段和预期保留的对象，不能仅凭此判定泄漏。"
            elif not final_size:
                observation += "快照结束时该类激活内存已释放；记录期间的峰值不能当作持久残留。"
            else:
                observation += "快照结束时仍有激活内存；应结合采集位置确认是否属于预期保留的状态、梯度或 buffer。"
        else:
            observation = f"回放未记录该类的非零占用；快照结束时为 {_fmt_bytes(final_size)}，无法还原此前的变化。"
        curves.append(
            {
                "category": category,
                "label": labels.get(category, category),
                "meaning": meanings.get(category, "按本次规则归类，需结合分配操作核验其实际用途。"),
                "observation": observation,
            }
        )
    return curves


def _markdown(payload: Mapping[str, Any], timeline_csv: Path, plot_path: Path | None) -> str:
    snapshot, static = payload["snapshot"], payload["static"]
    peak, final, replay = payload["dynamic_peak"], payload["final_active"], payload["replay"]
    diagnosis = payload["diagnostics"]
    labels = {item["name"]: item["label"] for item in payload["rules"]}
    labels.update(
        {
            "workspace_unknown": "无调用栈的激活内存",
            "other": "其他（有调用栈但未归类）",
            "weight_baseline": "无调用栈的持久基线（推断）",
        }
    )
    baseline_source = "外部提供" if static["weight_baseline_overridden"] else "根据缺少调用栈的持久分配推断"
    available = diagnosis["peak_available"]

    def cell(value: Any) -> str:
        return str(value).replace("|", "&#124;").replace("\n", "<br>")

    def share(size: int, total: int) -> str:
        return f"{size / total:.1%}" if total else "—"

    def location(allocation: Mapping[str, Any]) -> str:
        frames = allocation.get("frames", [])
        if not frames:
            return "无分配栈"
        return " ← ".join(
            f"{frame.get('name', '?')} ({Path(str(frame.get('filename', '?'))).name}:{frame.get('line', '?')})"
            for frame in frames[:2]
        )

    input_name = Path(payload["input"]).name
    top = sorted(peak["by_category"].items(), key=lambda item: -item[1])[:3]
    contributors = "；".join(f"{labels.get(name, name)} {_fmt_bytes(size)}" for name, size in top)
    trace_desc = (
        f"设备记录 `{payload['trace_index']}`"
        if payload["trace_index"] is not None
        else "未选择设备记录（仅分析快照末态）"
    )
    lines = [
        f"# 内存占用分析 · {input_name}",
        "",
        f"{trace_desc}，包含 {replay['event_count']:,} 个内存分配器事件。"
        "若采集过程没有重置历史记录，文件可能包含多个训练步骤，峰值不一定属于文件名中的步骤。",
        "",
        "## 先看结论",
        "",
        "| 关注点 | 结果 |",
        "| --- | --- |",
        f"| 记录期间的激活内存峰值（估计） | **{_fmt_bytes(peak['estimated_absolute_active_bytes'])}**，"
        f"出现在事件 **{peak['event_index']:,}**；其中分类激活内存为 {_fmt_bytes(peak['bytes'])} |"
        if available
        else "| 记录期间的激活内存峰值 | 无法计算：没有分配或释放事件 |",
        f"| 总峰值时的主要激活内存 | {contributors or '没有可归因的激活内存占用'} |",
        f"| 快照结束时（按 segments 统计） | 激活内存 **{_fmt_bytes(snapshot.get('active_bytes', 0))}**，"
        f"保留内存 **{_fmt_bytes(snapshot.get('reserved_bytes', 0))}** |",
        f"| 快照结束时未使用的缓存 | {_fmt_bytes(snapshot['inactive_bytes'])}，"
        f"占保留内存的 {snapshot['inactive_cache_percent']:.1f}%；**不能据此判定碎片** |",
        f"| 曲线基线 | {_fmt_bytes(static['weight_baseline_bytes'])}（{baseline_source}）；不保证全是权重 |",
        "",
    ]
    lines.insert(
        -1,
        "| 源码分析 | 已合入核验文档；证据、结论与适用范围见下文 |"
        if payload.get("source_review")
        else "| 源码分析 | **未核验**；当前是自动量化报告，合理性与泄漏结论仍需源码及同阶段对照 |",
    )
    if payload["oom_events"]:
        lines.insert(
            -1,
            f"| OOM 现场 | 记录到 **{len(payload['oom_events'])}** 次失败申请；"
            "下节列出请求大小与失败前状态，失败请求未计入成功分配 |",
        )
    lines += [
        "激活内存（active）包括已分配和等待释放的内存，涵盖权重、梯度、优化器状态、激活张量及临时缓冲区；"
        "它不等同于模型的激活张量，也不代表设备总占用。分类激活内存不包含单列的权重基线。",
        "",
    ]
    if diagnosis["peak_classified_percent"] is not None:
        lines.append(
            f"总峰值时，分类激活内存中有 **{diagnosis['peak_classified_percent']:.1f}%** 的字节匹配了分类规则；"
            f"未归类 {_fmt_bytes(diagnosis['peak_unclassified_bytes'])}。匹配率不代表分类准确率。"
        )
    for warning in payload.get("warnings", []):
        lines += ["", f"> **数据限制：{warning}**"]
    gap_percent = diagnosis["replay_gap_percent_of_dynamic_peak"]
    if diagnosis["replay_segment_gap_bytes"]:
        gap = diagnosis["replay_segment_gap_bytes"]
        difference = "多" if gap > 0 else "少"
        lines += [
            "",
            f"回放结束时的分类激活内存比快照中{difference} **{_fmt_bytes(abs(gap))}**"
            + (f"（差值绝对量为分类激活内存峰值的 {gap_percent:.1f}%）" if gap_percent is not None else "")
            + "。快照结束时的状态以 segments 为准；历史曲线与峰值仍为估计值，不能用这个差值修补整条曲线。",
        ]
    if payload["oom_events"]:
        lines += [
            "",
            "## OOM 现场",
            "",
            "以下状态来自失败申请前的事件回放，失败请求不增加 active、reserved 或成功分配次数。"
            "快照末态可能已经过清理，不能代替 OOM 现场；"
            "未记录的初始分配、事件截断或大小对齐差异仍会影响回放。",
            "",
            "| 事件 / 原始 trace | 失败请求 | 设备空闲（事件字段）"
            " | 激活内存估计 | Reserved 回放 | 已观测等待释放 | 申请位置 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for oom in payload["oom_events"]:
            before = oom["state_before"]
            free = oom["device_free_bytes"]
            reserved = before["reserved_bytes"]
            lines.append(
                f"| {oom['event_index']} / {oom['trace_event_index']} | {_fmt_bytes(oom['requested_bytes'])} | "
                f"{_fmt_bytes(free) if free is not None else '未记录'} | "
                f"{_fmt_bytes(before['estimated_active_bytes'])} | "
                f"{_fmt_bytes(reserved) if reserved is not None else '无法还原'} | "
                f"{_fmt_bytes(before['observed_pending_free_bytes'])} | {cell(location(oom))} |"
            )
        for oom in payload["oom_events"]:
            before = oom["state_before"]
            composition = "；".join(
                f"{labels.get(name, name)} {_fmt_bytes(size)}"
                for name, size in sorted(before["by_category"].items(), key=lambda item: -item[1])
            )
            lines += [
                "",
                f"### 事件 {oom['event_index']} 的存活分配",
                "",
                f"分类激活内存：{composition or '没有可回放的存活分配'}。"
                f"单列基线为 {_fmt_bytes(static['weight_baseline_bytes'])}（{baseline_source}）。",
                "",
                "| 大小 | 类别 | 等待释放 | 分配事件 / 流 | 分配位置 |",
                "| ---: | --- | --- | --- | --- |",
            ]
            for allocation in before["top_allocations"][:5]:
                lines.append(
                    f"| {_fmt_bytes(allocation['size_bytes'])} | "
                    f"{cell(labels.get(allocation['category'], allocation['category']))} | "
                    f"{'是' if allocation['pending_free'] else '否'} | "
                    f"{allocation['alloc_event_index']} / {cell(allocation['stream'])} | {cell(location(allocation))} |"
                )
            if not before["top_allocations"]:
                lines.append("| — | — | — | — | 无已观测的存活分配；不能据此认定失败前没有占用 |")
        lines += [
            "",
            "等待释放量仅包含已观测到 alloc 和 free_requested、尚无 free_completed 的分配；"
            "缺少前序历史时不能作为全部等待释放量。设备空闲量只读取 OOM 事件的 device_free 字段，缺失时不推算。"
            "当前不重建失败时的 segment/block 布局；不能据缓存差值、失败请求或设备空闲量直接判定碎片或泄漏。",
            "",
        ]
    lines += ["", "## 内存曲线", ""]
    lines += [f"![内存占用与类别曲线]({plot_path.name})"] if plot_path else ["未生成 PNG；可查看下方类别表和 CSV。"]
    reserved_history = payload.get("reserved_history", {})
    if reserved_history.get("available"):
        lines += [
            "",
            "Overview 中的深红色 PTA reserved 线表示分配器保留的总内存，包含激活内存与缓存；"
            "该曲线根据快照结束时的 segments 和内存段分配、释放、映射等事件还原，不与类别堆叠相加。"
            "曲线准确性取决于内存段事件记录是否完整。",
        ]
    lines += [
        "",
        "横轴是内存分配器的事件序号，不表示经过的时间。各类别峰值可能出现在不同事件，不能相加。",
        "",
        "## 逐条曲线：含义与本次变化",
        "",
        "以下变化统计来自完整事件回放，不受绘图降采样影响。每个非零区间从占用变为非零时开始，"
        "到回零或记录结束时为止；区间数量不能当作训练步数、层数或重计算次数。训练阶段需结合实现和日志确认。",
        "",
    ]
    for curve in payload.get("curve_analysis", []):
        lines += [f"### {curve['label']}", "", curve["meaning"], "", curve["observation"], ""]
    lines += ["## 结合实现判断合理性、泄漏与优化空间", ""]
    source_review = payload.get("source_review")
    if source_review:
        lines += [source_review["markdown"].strip(), ""]
    else:
        lines += [
            "**源码未核验，泄漏证据不足。** 当前自动分析没有确认训练 step 边界、采集阶段或预热状态；"
            "不能凭重复峰值、持续上升或快照结束时仍有仍在使用的分配就断定是否存在泄漏。",
            "",
            f"根据快照中的 segments，结束时的激活内存为 {_fmt_bytes(snapshot.get('active_bytes', 0))}，"
            f"其中等待释放的内存为 {_fmt_bytes(snapshot['pending_free_bytes'])}；"
            f"另有 {_fmt_bytes(snapshot['inactive_bytes'])} 未使用的缓存。"
            "等待释放的内存可能尚未完成异步释放，未使用的缓存可能用于后续复用。",
            "",
            "完成分析时，应读取实际采集版本的模型、优化器、分片与 checkpoint 实现，"
            "将大分配与 shape、dtype、状态初始化及释放位置对应起来；"
            "在相同 rank、输入规模和阶段下，比较预热后多个训练步骤的激活内存及各类别占用。"
            "只有持续增长且无法由预期状态解释的残留才构成进一步追查泄漏的线索。",
            "",
            "源码核验结果可通过 `--source-review` 合入本节；下列自动建议仅用于选择核验与对照实验方向。",
            "",
        ]
    if source_review:
        lines += [
            "<details>",
            "<summary>自动筛查依据（辅助复查）</summary>",
            "",
            "以下按通用类别提出检查方向；实际配置、已启用措施与优化优先级以上述源码分析为准。",
            "",
        ]
    else:
        lines += ["## 哪些占用值得优先检查", "", "以下是基于本次观测的排查与对照实验，不是已证实的根因或节省量。", ""]
    if diagnosis["checks"]:
        lines += ["| 顺序 / 证据 | 下一步 | 验证指标与代价 |", "| --- | --- | --- |"]
        for index, check in enumerate(diagnosis["checks"], 1):
            lines.append(
                f"| {index}. **{check['priority']}**：{cell(check['evidence'])} | "
                f"{cell(check['action'])} | {cell(check['validation'])} |"
            )
    else:
        lines.append("当前记录未提供可定位的分类激活内存。先在目标计算区间开启 history，再比较同一阶段的 snapshot。")
    if source_review:
        lines += ["", "</details>"]
    lines += [
        "",
        "## 比较总峰值、各类别峰值与快照结束时的占用",
        "",
        "总峰值列取自同一个事件；各类别峰值则在完整记录中分别计算，并列出对应的事件序号。"
        "快照结束时的占用来自 segments，包含等待释放的内存。请求大小与分配器对齐可能造成字节口径差异。",
        "",
        "| 类别 | 总峰值时的分类激活内存 / 占分类激活内存峰值比例 | 类别自身峰值及事件 | 快照结束时的激活内存 |",
        "| --- | ---: | ---: | ---: |",
    ]
    highwater = payload["timeline"]["category_peaks"]
    names = set(peak["by_category"]) | set(final["by_category"]) | {k for k, v in highwater.items() if v["bytes"]}
    for name in sorted(names, key=lambda name: -highwater.get(name, {}).get("bytes", 0)):
        size, maximum = peak["by_category"].get(name, 0), highwater.get(name, {})
        max_text = f"{_fmt_bytes(maximum['bytes'])}（事件 {maximum['event_index']:,}）" if maximum.get("bytes") else "—"
        peak_text = f"{_fmt_bytes(size)} / {share(size, peak['bytes'])}" if available else "—"
        lines.append(
            f"| {cell(labels.get(name, name))} | {peak_text} | {max_text} | "
            f"{_fmt_bytes(final['by_category'].get(name, 0))} |"
        )
    lines += [
        f"| 基线（{baseline_source}，单列） | {_fmt_bytes(static['weight_baseline_bytes'])}，不计入该占比 | "
        f"— | 无调用栈的持久分配 {_fmt_bytes(static['inferred_weight_baseline_bytes'])} |",
        "",
        "优化器类别包含状态及工作区；checkpoint 类别包含前向临时量；反向中间结果可能包含参数梯度。"
        "类别由调用栈推断；单个快照不能证明泄漏，也不能推断设备剩余容量。",
        "",
        "## 从大分配定位到代码",
        "",
        "下表列出总峰值时最大的 5 个单独分配；算子形状、张量名称及精确用途需结合源码或 profiler 确认。",
        "",
        "| 大小 | 类别 | 分配位置与上下文 |",
        "| ---: | --- | --- |",
    ]
    for allocation in peak.get("top_allocations", [])[:5]:
        category = labels.get(allocation["category"], allocation["category"])
        lines.append(f"| {_fmt_bytes(allocation['size_bytes'])} | {cell(category)} | {cell(location(allocation))} |")
    if not peak.get("top_allocations"):
        lines.append("| — | — | 无分类激活内存峰值分配记录 |")
    lines += [
        "",
        "## 证据与口径",
        "",
        f"[时间线 CSV]({timeline_csv.name}) · "
        f"[结构化 JSON]({timeline_csv.name.removesuffix('_timeline.csv')}_analysis.json)",
        "",
        "<details>",
        "<summary>展开快照结束时的统计和事件区间</summary>",
        "",
        f"输入：`{payload['input']}`。峰值在原始记录中的事件序号：`{peak['trace_event_index']}`。",
        "",
        "### 核对快照与回放结束时的占用",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
    ]
    for label, key in (
        ("Reserved", "reserved_bytes"),
        ("Allocated", "allocated_bytes"),
        ("Active", "active_bytes"),
        ("Pending free", "pending_free_bytes"),
        ("Inactive", "inactive_bytes"),
    ):
        lines.append(f"| {label} | {_fmt_bytes(snapshot.get(key, 0))} |")
    replay_final_size = _fmt_bytes(final["replay_dynamic_bytes_before_segment_reconciliation"])
    lines += [
        f"| 回放结束时的分类激活内存（未修补） | {replay_final_size} |",
        f"| 快照结束时的分类激活内存（按 segments 统计） | {_fmt_bytes(final['dynamic_bytes'])} |",
        "",
        f"alloc {replay['alloc_count']:,}；有分配栈 {replay['allocations_with_frames']:,}；"
        f"free_requested {replay['free_requested_count']:,}；free_completed {replay['free_completed_count']:,}；"
        f"未配对释放 {replay['unmatched_free_completed']}；重复 alloc {replay['duplicate_alloc']}。",
        "",
        "free_requested 仍算 active，直到 free_completed 才扣除。没有未配对释放不等于记录完整。",
        "",
        f"使用外部基线：{'是' if static['weight_baseline_overridden'] else '否'}；"
        f"根据 segments 中无调用栈的持久分配推断的基线为 {_fmt_bytes(static['inferred_weight_baseline_bytes'])}。"
        "外部基线只改变曲线估计，不改写 segments 的直接测量。",
        "",
    ]
    lines += [
        "### 内存段及缓存",
        "",
        "| Segment | 保留内存 | 激活内存 | 未使用的缓存 | 内存块数 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for segment in static.get("segments", []):
        lines.append(
            f"| {segment['index']} | {_fmt_bytes(segment['reserved_bytes'])} | "
            f"{_fmt_bytes(segment['active_bytes'])} | {_fmt_bytes(segment['inactive_bytes'])} | "
            f"{segment['blocks']} |"
        )
    lines += [
        "",
        "未使用的缓存是分配器当前可复用的内存，不能单凭其占比判定碎片。",
        "",
        "### 事件区间摘要",
        "",
        "以下按采样点分段，不代表前向、反向、训练步骤或时间边界。",
        "",
        "| 事件序号范围 | 分类激活内存最小值 | 分类激活内存最大值 | 区间净变化 |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for phase in payload["timeline"].get("phases", []):
        lines.append(
            f"| {phase['start_event']}–{phase['end_event']} | {_fmt_bytes(phase['min_dynamic_bytes'])} | "
            f"{_fmt_bytes(phase['max_dynamic_bytes'])} | {_fmt_bytes(phase['net_change_bytes'])} |"
        )
    lines += ["", "### 归因边界", ""]
    lines.extend(f"- {item}" for item in payload.get("limitations", []))
    lines += [
        "- 自定义算子或框架可通过 `--rules` 提供有证据的分类；规则文件替换默认规则，不按模型名猜测。",
        "- 实验前后固定设备、记录区间和有效 batch，比较同一口径；记录峰值下降不自动证明设备峰值下降。",
        "",
        "</details>",
        "",
    ]
    return "\n".join(lines)


def analyze(args: argparse.Namespace) -> tuple[Path, Path, Path | None, dict[str, Any]]:
    input_path = Path(args.snapshot).expanduser().resolve()
    source_review = None
    if getattr(args, "source_review", None):
        review_path = Path(args.source_review).expanduser().resolve()
        review_markdown = review_path.read_text(encoding="utf-8").strip()
        if not review_markdown:
            raise ValueError(f"源码核验文档为空：{review_path}")
        source_review = {"path": str(review_path), "markdown": review_markdown}
    with input_path.open("rb") as handle:
        snapshot = pickle.load(handle)
    if not isinstance(snapshot, Mapping):
        raise ValueError("snapshot 顶层必须是 dict-like 对象")
    rules = _rules_from_json(Path(args.rules)) if args.rules else DEFAULT_RULES
    events, selected_trace = _action_events(snapshot, args.trace_index)
    info = _segment_info(snapshot, selected_trace, events)
    # Recover static attribution only from the final live allocation lifetime.
    live_frames: dict[Any, Any] = {}
    for event in events:
        if event["action"] == "alloc":
            live_frames[event["addr"]] = event.get("frames", [])
        elif event["action"] == "free_completed":
            live_frames.pop(event["addr"], None)
    for block in info["top_blocks"]:
        if not block.get("inactive") and not block["frames"]:
            block["frames"] = _as_frames(live_frames.get(block["address"]))
    inferred_baseline = sum(
        int(block.get("size_bytes", 0) or 0) for block in info["top_blocks"] if block.get("baseline")
    )
    baseline_bytes = args.weight_baseline_bytes if args.weight_baseline_bytes is not None else inferred_baseline
    replay = _replay(
        events,
        rules,
        info["baseline_addresses"],
        info["segment_frames"],
        baseline_bytes,
        args.max_points,
        final_reserved_bytes=info["totals"].get("reserved_bytes", 0),
    )
    payload = _analysis_payload(
        input_path,
        selected_trace,
        info,
        replay,
        rules,
        baseline_bytes,
        inferred_baseline,
        args.top_n,
    )
    payload["static"]["weight_baseline_overridden"] = args.weight_baseline_bytes is not None
    warnings = []
    if info["no_matching_segments_for_selected_device"]:
        warnings.append(
            f"快照中没有与所选设备 {selected_trace} 匹配的 segment；"
            "该设备可能已释放所有内存段，也可能是设备选择或记录不一致，不能仅凭零值判断快照结束时的占用。"
        )
    if not any(event["action"] in ALLOCATION_ACTIONS for event in events):
        warnings.append("所选记录没有分配或释放事件，只能分析快照结束时的 segments，无法计算分类激活内存峰值。")
    elif not replay["allocations_with_frames"]:
        warnings.append("分类激活内存没有可用的调用栈，无法判断哪些占用来自梯度、激活或优化器。")
    if replay["unmatched_free_completed"] or replay["duplicate_alloc"]:
        warnings.append("记录中存在未配对释放或重复分配，可能有事件被截断或丢失；峰值仅代表可回放部分。")
    delta = replay["final_dynamic_bytes"] - payload["final_active"]["dynamic_bytes"]
    payload["final_active"]["replay_minus_segment_dynamic_bytes"] = delta
    if delta:
        warnings.append(
            f"回放结束时的分类激活内存比快照中{'多' if delta > 0 else '少'} {_fmt_bytes(abs(delta))}；"
            "可能存在对齐差异或缺失事件，快照结束时的状态以 segments 为准。"
        )
    payload["warnings"] = warnings
    if events and replay["reserved_history"]["reason"]:
        warnings.append(replay["reserved_history"]["reason"])
    payload["diagnostics"] = _diagnostics(payload)
    payload["source_review"] = source_review
    payload["curve_analysis"] = _curve_analysis(payload)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or input_path.stem
    json_path = output_dir / f"{prefix}_analysis.json"
    csv_path = output_dir / f"{prefix}_timeline.csv"
    md_path = output_dir / f"{prefix}_analysis.md"
    plot_path = None if args.no_plot or not events else output_dir / f"{prefix}_timeline.png"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    _write_csv(csv_path, replay["timeline"], replay["category_order"])
    plot_error = None
    if plot_path is not None:
        try:
            _plot(
                plot_path,
                replay["timeline"],
                rules,
                replay["peak_event_index"],
                baseline_bytes,
                args.weight_baseline_bytes is not None,
                replay_delta_bytes=delta,
                reserved_final_bytes=info["totals"].get("reserved_bytes", 0),
            )
        except Exception as exc:  # matplotlib/font availability must not hide JSON/CSV output
            plot_error = str(exc)
            plot_path = None
    if plot_error:
        payload.setdefault("warnings", []).append(f"PNG 未生成：{plot_error}")
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    markdown = _markdown(payload, csv_path, plot_path)
    md_path.write_text(markdown, encoding="utf-8")
    write_html(
        output_dir / f"{prefix}_analysis.html",
        markdown,
        replay["timeline"],
        rules,
        baseline_bytes,
        plot_path,
        events,
        info["baseline_addresses"],
        payload["oom_events"],
    )
    return md_path, json_path, plot_path, payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="分析 PyTorch/torchtitan/torchtitan-npu memory snapshot")
    parser.add_argument("snapshot", help="可信来源的 .pickle memory snapshot；加载 pickle 可能执行代码")
    parser.add_argument("--output-dir", required=True, help="输出目录")
    parser.add_argument("--prefix", help="输出文件前缀，默认使用 snapshot 文件名")
    parser.add_argument("--trace-index", type=int, help="选择第几个非空 device trace，默认 0")
    parser.add_argument("--rules", help="自定义有序分类规则 JSON；提供后替换默认规则")
    parser.add_argument(
        "--source-review", help="合入已经核验源码与运行配置的 UTF-8 Markdown 分析；脚本不自动验证其结论"
    )
    parser.add_argument("--weight-baseline-bytes", type=int, help="覆盖无栈 active 推断的权重基线（bytes）")
    parser.add_argument("--max-points", type=int, default=20000, help="CSV/曲线的降采样 bucket 数，默认 20000")
    parser.add_argument("--top-n", type=int, default=20, help="报告中保留的 Top allocation 数")
    parser.add_argument("--no-plot", action="store_true", help="不生成 PNG 曲线")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.weight_baseline_bytes is not None and args.weight_baseline_bytes < 0:
        parser.error("--weight-baseline-bytes 不能为负数")
    if args.max_points <= 0 or args.top_n <= 0:
        parser.error("--max-points 和 --top-n 必须大于 0")
    try:
        md_path, json_path, plot_path, payload = analyze(args)
    except (OSError, ValueError, pickle.PickleError, EOFError) as exc:
        print(f"memory snapshot 分析失败：{exc}", file=sys.stderr)
        return 2
    print(f"已生成 Markdown: {md_path}")
    print(f"已生成 JSON: {json_path}")
    print(f"已生成 HTML: {md_path.with_suffix('.html')}")
    if plot_path:
        print(f"已生成 PNG: {plot_path}")
    else:
        print("PNG: 未生成")
    for warning in payload.get("warnings", []):
        print(f"提示：{warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
