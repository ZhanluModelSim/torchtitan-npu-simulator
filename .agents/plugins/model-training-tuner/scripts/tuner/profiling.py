# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Offline Chrome trace analysis without importing a device runtime."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .deep_profiling import deep_analysis, format_excluded_steps
from .host_profiling import HostTimeline


def discover_profiles(path: Path) -> list[Path]:
    """Discover only actual Ascend profiler directories, including nested output."""
    if not path.is_dir():
        return []
    if path.name.endswith("_ascend_pt"):
        return [path]
    return sorted(item for item in path.rglob("*_ascend_pt") if item.is_dir())


def _category(name: str) -> str:
    name = name.lower()
    rules = (
        ("recompute", ("recompute", "recomputation", "checkpoint_function")),
        ("checkpoint", ("checkpoint_save", "checkpoint_load", "save_checkpoint", "load_checkpoint")),
        (
            "communication",
            (
                "hccl",
                "nccl",
                "allreduce",
                "all_reduce",
                "allgather",
                "all_gather",
                "alltoall",
                "all_to_all",
                "reduce_scatter",
                "send",
                "recv",
            ),
        ),
        ("optimizer", ("optimizer", "adam", "muon", "zero_grad")),
        ("data", ("dataloader", "data_loader", "get_batch", "next_batch", "h2d", "memcpyh2d")),
        ("backward", ("backward", "autograd", "grad_fn")),
        ("forward", ("forward",)),
        ("host", ("python", "runtime", "launch", "synchronize", "memcpyd2h", "d2h")),
    )
    for category, labels in rules:
        if any(label in name for label in labels):
            return category
    return "unknown"


def _rglob_all(roots: list[Path], name: str) -> list[Path]:
    files: set[Path] = set()
    for root in roots:
        files.update(root.rglob(name))
    return sorted(files)


def _union(intervals: list[tuple[float, float]]) -> float:
    end = -math.inf
    covered = 0.0
    for start, stop in sorted(intervals):
        covered += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return covered


def _trace_events(path: Path, *, chunk_size: int = 64 * 1024):
    """Stream events while validating separators and the complete JSON envelope."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as handle:
        buffer = ""
        offset = 0
        eof = False

        def read_more() -> None:
            nonlocal buffer, offset, eof
            chunk = handle.read(chunk_size)
            buffer, offset = buffer[offset:] + chunk, 0
            eof = not chunk

        def peek() -> str:
            nonlocal offset
            while True:
                while offset < len(buffer) and buffer[offset].isspace():
                    offset += 1
                if offset < len(buffer):
                    return buffer[offset]
                if eof:
                    return ""
                read_more()

        def consume(expected: str) -> None:
            nonlocal offset
            if peek() != expected:
                raise ValueError(f"Truncated or invalid trace JSON: expected {expected!r}")
            offset += 1

        def value() -> Any:
            nonlocal offset
            peek()
            while True:
                try:
                    item, end = decoder.raw_decode(buffer, offset)
                    # A scalar number may continue across a chunk boundary.
                    if end == len(buffer) and not eof:
                        read_more()
                        continue
                    if isinstance(item, (int, float)) and end < len(buffer) and buffer[end] not in " \r\n\t,]}":
                        if eof:
                            raise ValueError("Invalid numeric trace JSON value")
                        read_more()
                        continue
                    offset = end
                    return item
                except json.JSONDecodeError:
                    if eof:
                        raise ValueError("Truncated or invalid trace JSON value") from None
                    read_more()

        def events():
            consume("[")
            if peek() != "]":
                while True:
                    yield value()
                    if peek() == "]":
                        break
                    consume(",")
            consume("]")

        if peek() == "[":
            yield from events()
        else:
            consume("{")
            found = False
            if peek() != "}":
                while True:
                    key = value()
                    if not isinstance(key, str):
                        raise ValueError("Trace object key must be a string")
                    consume(":")
                    if key == "traceEvents":
                        if found:
                            raise ValueError("Duplicate traceEvents arrays")
                        found = True
                        yield from events()
                    else:
                        value()
                    if peek() == "}":
                        break
                    consume(",")
            consume("}")
            if not found:
                raise ValueError("Missing traceEvents array")
        if peek():
            raise ValueError("Unexpected data after trace JSON")


def _kernel_summary(file: Path) -> dict[str, Any]:
    """Summarize actual kernel geometries, without treating sums as step time."""
    groups: dict[tuple[str, ...], dict[str, Any]] = {}
    num_rows = invalid_rows = overflow_rows = 0
    devices: set[str] = set()
    steps: set[str] = set()
    with file.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        required = {"Name", "Duration(us)"}
        if not required.issubset(columns):
            raise ValueError(f"Missing kernel CSV columns: {sorted(required - set(columns))}")
        for row in reader:
            num_rows += 1
            try:
                duration = float(row["Duration(us)"])
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError("Invalid kernel duration")
            except (TypeError, ValueError):
                invalid_rows += 1
                continue
            keys = ("Name", "Type", "Device_id", "Input Shapes", "Input Data Types")
            key = tuple(row.get(name, "") or "" for name in keys)
            devices.add(key[2])
            if row.get("Step Id"):
                steps.add(row["Step Id"])
            if key not in groups:
                if len(groups) >= 10000:
                    overflow_rows += 1
                    continue
                groups[key] = {
                    "name": key[0],
                    "type": key[1],
                    "device": key[2],
                    "input_shapes": key[3],
                    "input_dtypes": key[4],
                    "count": 0,
                    "duration_sum_us": 0.0,
                    "duration_max_us": 0.0,
                }
            group = groups[key]
            group["count"] += 1
            group["duration_sum_us"] += duration
            group["duration_max_us"] = max(group["duration_max_us"], duration)
    top = sorted(groups.values(), key=lambda row: row["duration_sum_us"], reverse=True)[:30]
    for row in top:
        row["duration_mean_us"] = row["duration_sum_us"] / row["count"]
    return {
        "path": str(file),
        "num_rows": num_rows,
        "columns": columns,
        "invalid_duration_rows": invalid_rows,
        "overflow_rows": overflow_rows,
        "devices": sorted(devices),
        "observed_step_ids": sorted(steps),
        "top_kernel_shapes": top,
        "scope": "Duration sums rank diagnostic candidates; they are not critical-path or step durations.",
    }


def _read_trace(path: Path, errors: list[str]):
    """Preserve partial diagnostics, but never certify a truncated trace."""
    try:
        yield from _trace_events(path)
    except (ValueError, OSError) as exc:
        errors.append(f"{path}: {exc}")


def _step_trace_summary(file: Path) -> dict[str, Any]:
    """Read native TorchNPU device-step intervals in microseconds.

    A device-step that appears more than once is excluded as a whole, matching the deep
    timeline, so both layers report the same set of steps.
    """
    duration_columns = ("Computing", "Communication(Not Overlapped)", "Communication", "Free", "Stage")
    steps: dict[tuple[str, str], dict[str, Any]] = {}
    seen: set[tuple[str, str]] = set()
    duplicates: dict[str, set[str]] = defaultdict(set)
    invalid_rows = duplicate_rows = 0
    with file.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        required = {"Device_id", "Step", *duration_columns}
        if not required.issubset(columns):
            raise ValueError(f"Missing step-trace CSV columns: {sorted(required - set(columns))}")
        for row in reader:
            key = (row["Device_id"], row["Step"])
            if key in seen:
                duplicate_rows += 1
                duplicates[key[0]].add(key[1])
                continue
            seen.add(key)
            try:
                values = {name: float(row[name]) for name in duration_columns}
                if any(not math.isfinite(value) or value < 0 for value in values.values()) or values["Stage"] <= 0:
                    raise ValueError("Invalid step duration")
            except (TypeError, ValueError):
                invalid_rows += 1
                continue
            steps[key] = {"device": key[0], "step": key[1], "duration_us": values}
    for device, step_ids in duplicates.items():
        for step in step_ids:
            steps.pop((device, step), None)
    return {
        "path": str(file),
        "unit": "us",
        "unit_source": "TorchNPU TraceStepTimeParser uses Chrome trace ts/dur and convert_ns2us_float.",
        "steps": list(steps.values()),
        "invalid_rows": invalid_rows,
        "duplicate_rows": duplicate_rows,
        "excluded_duplicate_steps": sorted(
            ({"device": device, "steps": sorted(step_ids)} for device, step_ids in duplicates.items()),
            key=lambda item: item["device"],
        ),
        "scope": (
            "Native device-step diagnostics. Computing includes overlap; columns are not additive or trainer step time."
        ),
    }


def analyze_profile(path: Path) -> dict[str, Any]:
    """Report occupied intervals; category overlaps are intentionally not additive."""
    # A relative input such as "." must still carry the profiler directory name.
    path = Path(path).resolve()
    profiles = discover_profiles(path)
    roots = profiles or ([path] if path.is_dir() else [])
    traces = [path] if path.is_file() and path.suffix == ".json" else _rglob_all(roots, "trace_view.json")
    lanes: dict[tuple[str, str, str, str], dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    process_names: dict[tuple[str, str], str] = {}
    thread_names: dict[tuple[str, str, str], str] = {}
    warnings: list[str] = []
    host_diagnostics = []
    trace_validation = []
    num_events = 0
    for trace in traces:
        trace_event_start = num_events
        trace_warning_start = len(warnings)
        profile_root = next((parent for parent in trace.parents if parent.name.endswith("_ascend_pt")), None)
        profile_rank = "unknown"
        if profile_root is not None:
            ranks: set[str] = set()
            for info in profile_root.glob("profiler_info*.json"):
                try:
                    rank = json.loads(info.read_text(encoding="utf-8-sig")).get("rank_id")
                    if rank is not None and str(rank).isdigit():
                        ranks.add(str(rank))
                except (OSError, ValueError, AttributeError) as exc:
                    warnings.append(f"{info}: invalid profiler rank metadata: {exc}")
            if len(ranks) == 1:
                profile_rank = ranks.pop()
            elif len(ranks) > 1:
                warnings.append(f"{profile_root}: conflicting profiler ranks {sorted(ranks)}")
        host_timeline = HostTimeline(str(trace), profile_rank)
        parse_errors: list[str] = []
        for event in _read_trace(trace, parse_errors):
            host_timeline.add(event)
            if not isinstance(event, dict):
                warnings.append(f"{trace}: ignored non-object trace event")
                continue
            if isinstance(event, dict) and event.get("ph") == "M":
                metadata = event.get("args") or {}
                if not isinstance(metadata, dict):
                    warnings.append(f"{trace}: ignored non-object metadata args")
                    continue
                name = metadata.get("name", "")
                process = str(event.get("pid", "unknown"))
                if event.get("name") == "process_name":
                    process_names[(str(trace), process)] = str(name)
                elif event.get("name") == "thread_name":
                    thread_names[(str(trace), process, str(event.get("tid", "unknown")))] = str(name)
            if not isinstance(event, dict) or event.get("ph") != "X":
                continue
            try:
                start, duration = float(event["ts"]), float(event["dur"])
                if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
                    raise ValueError("non-finite or negative interval")
            except (KeyError, ValueError, TypeError):
                warnings.append(f"{trace}: ignored invalid complete event")
                continue
            args = event.get("args") or {}
            if not isinstance(args, dict):
                warnings.append(f"{trace}: ignored non-object event args")
                args = {}
            rank = str(args.get("rank", args.get("Rank", profile_rank)))
            process = str(event.get("pid", "unknown"))
            stream = str(args.get("stream", args.get("Stream Id", event.get("tid", "unknown"))))
            label = f"{event.get('name', '')} {event.get('cat', '')}"
            lanes[(str(trace), rank, process, stream)][_category(label)].append((start, start + duration))
            num_events += 1
        discarded_events = 0
        if parse_errors:
            # A readable prefix does not establish a complete measurement window.
            # Keep the error evidence, but exclude its intervals from conclusions.
            discarded_events = num_events - trace_event_start
            num_events = trace_event_start
            for key in [key for key in lanes if key[0] == str(trace)]:
                del lanes[key]
        trace_validation.append(
            {
                "trace": str(trace),
                "complete_json": not parse_errors,
                "discarded_events": discarded_events,
                "errors": list(parse_errors),
            }
        )
        device_lanes: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
        for (source, _rank, process, stream), categories in lanes.items():
            if source == str(trace) and host_timeline.process_names.get(process) in (
                "Ascend Hardware",
                "Communication",
            ):
                for intervals in categories.values():
                    device_lanes[(process, stream)].extend(intervals)
        host_diagnostic = host_timeline.finish(
            device_lanes, complete=not parse_errors and len(warnings) == trace_warning_start
        )
        host_diagnostics.append(host_diagnostic)
        warnings.extend(f"{trace}: {warning}" for warning in host_diagnostic["warnings"])
        warnings.extend(parse_errors)
    summaries = []
    for (trace, rank, process, stream), categories in sorted(lanes.items()):
        intervals = []
        known_intervals = []
        for name, values in categories.items():
            intervals.extend(values)
            if name != "unknown":
                known_intervals.extend(values)
        occupied = _union(intervals)
        known = _union(known_intervals)
        span = max(stop for _, stop in intervals) - min(start for start, _ in intervals)
        summaries.append(
            {
                "trace": trace,
                "rank": rank,
                "process": process,
                "process_name": process_names.get((trace, process), "unknown"),
                "stream": stream,
                "stream_name": thread_names.get((trace, process, stream), "unknown"),
                "span_us": span,
                "occupied_us": occupied,
                "uncovered_us": span - occupied,
                "unknown_only_us": max(0.0, occupied - known),
                "category_union_us": {name: _union(values) for name, values in sorted(categories.items())},
            }
        )
    diagnostics = []
    direct_csv = path.is_file() and path.suffix.lower() == ".csv"
    direct_step_csv = False
    if direct_csv:
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                columns = next(csv.reader(handle), [])
            direct_step_csv = {"Device_id", "Step", "Communication(Not Overlapped)", "Stage"}.issubset(columns)
        except (OSError, csv.Error) as exc:
            warnings.append(f"{path}: {exc}")
    csvs = [path] if direct_csv and not direct_step_csv else _rglob_all(roots, "kernel_details.csv")
    for file in csvs:
        try:
            diagnostics.append(_kernel_summary(file))
        except (OSError, ValueError, csv.Error) as exc:
            warnings.append(f"{file}: {exc}")
    step_diagnostics = []
    step_csvs = [path] if direct_step_csv else _rglob_all(roots, "step_trace_time.csv")
    for file in step_csvs:
        try:
            diagnostic = _step_trace_summary(file)
            step_diagnostics.append(diagnostic)
            if diagnostic["invalid_rows"]:
                warnings.append(f"{file}: {diagnostic['invalid_rows']} invalid device-step rows skipped")
            if diagnostic["duplicate_rows"]:
                excluded = format_excluded_steps(diagnostic["excluded_duplicate_steps"])
                warnings.append(f"{file}: duplicate device-step rows excluded: {excluded}")
        except (OSError, ValueError, csv.Error) as exc:
            warnings.append(f"{file}: {exc}")
    if not path.exists():
        warnings.append(f"{path}: profiling path does not exist")
    elif not traces and not csvs and not step_csvs:
        # Files that exist but fail to parse already carry their own warning.
        warnings.append(f"{path}: no trace, kernel details or step time file was found")
    result: dict[str, Any] = {
        "status": "analyzed" if summaries else "diagnostic_only" if diagnostics or step_diagnostics else "unavailable",
        "profiles": [str(root) for root in profiles],
        "num_events": num_events,
        "trace_validation": trace_validation,
        "lanes": summaries,
        "kernel_diagnostics": diagnostics,
        "step_diagnostics": step_diagnostics,
        "host_timeline_diagnostics": host_diagnostics,
        "warnings": warnings,
        "limitations": [
            "Labels are heuristic; unknown coverage is preserved.",
            "Rank comes from event args or unambiguous profiler_info rank_id; absent metadata stays unknown.",
            "Intervals are unions within each trace/rank/stream; lanes and categories must not be summed as step time.",
            "Kernel CSVs are diagnostic only. This analysis cannot prove an end-to-end performance gain.",
        ],
        "raw_parse_command": "python scripts/parse_profiling_data.py <profile-directory>",
    }
    # Root-cause layer: critical-path/timeline decomposition, per-collective detail,
    # per-rank skew, host dispatch and fusion candidates. Gain remains unknown
    # without matching interval evidence; missing artifacts degrade this block.
    try:
        result["deep_analysis"] = deep_analysis(path, result)
    except (OSError, ValueError, KeyError, TypeError) as exc:  # pragma: no cover - defensive
        result["deep_analysis"] = {"status": "error", "reason": str(exc)}
    return result
