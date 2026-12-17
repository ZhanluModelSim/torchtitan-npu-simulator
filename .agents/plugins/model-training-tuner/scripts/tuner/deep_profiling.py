# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Deep, root-cause oriented analysis layer over profiler artifacts.

This module is intentionally hardware/framework-generic: the core reasoning
works on abstract "step-trace", "communication" and "kernel-statistics"
records. Vendor-specific field names live only in the clearly separated
``VENDOR_PROFILES`` table. Explicit host dispatch evidence is supplied by the
Ascend trace adapter in ``host_profiling``; other trace formats remain unknown.
Every finding carries:

* ``gain_upper_bound_fraction`` -- a source-scoped diagnostic ceiling when
  matching interval evidence exists, otherwise ``None``; and
* ``derived_from`` -- the concrete profiler artifact fields the finding was
  computed from, so a reviewer can audit the number.

The analysis never claims a gain; upper bounds are diagnostic ceilings.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Vendor field mapping (pluggable). The reasoning below only ever reads the
# normalized names on the left; add a new dict here for another profiler.
# ---------------------------------------------------------------------------
VENDOR_PROFILES: dict[str, dict[str, Any]] = {
    "ascend_msprof": {
        "step_trace_file": "step_trace_time.csv",
        "communication_file": "communication.json",
        "kernel_file": "kernel_details.csv",
        # normalized step-trace column -> source CSV column
        "step_columns": {
            "computing_us": "Computing",
            "exposed_comm_us": "Communication(Not Overlapped)",
            "comm_us": "Communication",
            "free_us": "Free",
            "stage_us": "Stage",
        },
        # substrings used to pull numbers out of a "...Time Info" dict (ms)
        "comm_time_fields": {
            "elapse_ms": "Elapse Time",
            "wait_ms": "Wait Time",
            "transit_ms": "Transit Time",
            "sync_ms": "Synchronization Time",
            "idle_ms": "Idle Time",
        },
        "comm_time_info_marker": "Time Info",
        "comm_bandwidth_info_marker": "Bandwidth Info",
        "comm_size_field": "Transit Size(MB)",
        "comm_bandwidth_field": "Bandwidth(GB/s)",
        # Entries that report the traffic of other entries added together; msprof's SDMA
        # sums HCCS, PCIE and SIO, so counting it as a link doubles the traffic.
        "comm_link_totals": ("SDMA",),
    }
}

# Collective-type classification is vendor independent: match the op name.
_COLLECTIVE_RULES = (
    ("reduce_scatter", ("reducescatter", "reduce_scatter")),
    ("all_gather", ("allgather", "all_gather")),
    ("all_to_all", ("alltoallv", "alltoall", "all_to_all")),
    ("all_reduce", ("allreduce", "all_reduce")),
    ("broadcast", ("broadcast",)),
    ("send_recv", ("send", "recv", "receive", "isend", "irecv", "batchsendrecv")),
)

# Evidence thresholds (documented so findings are reproducible, not magic).
WAIT_DOMINATED_RATIO = 0.5  # reported wait share only; not a causal bound
STRAGGLER_SKEW_FRACTION = 0.05  # max-min step time across ranks above this => skew
SMALL_OP_MIN_COUNT = 5000  # op launched at least this often is a fusion candidate
SMALL_OP_MAX_MEAN_US = 50.0  # ... and cheaper than this per call on average


def format_excluded_steps(excluded: list[dict[str, Any]]) -> str:
    """Name the device-step identities a reader dropped, for warnings."""
    return "; ".join(f"device={item['device']} steps={','.join(item['steps'])}" for item in excluded)


def _collective_type(name: str) -> str:
    lowered = name.lower()
    for label, needles in _COLLECTIVE_RULES:
        if any(needle in lowered for needle in needles):
            return label
    return "other"


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _extract_numbers(info: dict, fields: dict[str, str]) -> dict[str, float]:
    """Pull the first matching numeric value for each normalized field."""
    result: dict[str, float] = {}
    for normalized, marker in fields.items():
        expected = "".join(marker.split()).lower()
        for key, value in info.items():
            if "".join(str(key).split()).lower() in (expected, f"{expected}(ms)"):
                number = _finite(value)
                if number is not None and number >= 0:
                    result[normalized] = number
                    break
    return result


def _step_timeline(step_csv: Path, columns: dict[str, str], source_index: int) -> dict[str, Any]:
    """Keep source/device/step identities and compute shares within each step."""
    per_device: dict[str, dict[str, dict[str, float]]] = {}
    seen: set[tuple[str, str]] = set()
    duplicates: dict[str, set[str]] = defaultdict(set)
    invalid = duplicate_rows = 0
    with step_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        if not {"Device_id", "Step", *columns.values()}.issubset(header):
            raise ValueError("step-trace CSV missing required columns for timeline decomposition")
        for row in reader:
            device, step = str(row.get("Device_id") or "").strip(), str(row.get("Step") or "").strip()
            if not device or not step.isdigit():
                invalid += 1
                continue
            step = str(int(step))
            key = (device, step)
            if key in seen:
                duplicate_rows += 1
                duplicates[device].add(step)
            seen.add(key)
            raw = {name: _finite(row.get(src)) for name, src in columns.items()}
            if any(value is None or value < 0 for value in raw.values()) or not raw.get("stage_us"):
                invalid += 1
                continue
            values: dict[str, float] = {name: float(value) for name, value in raw.items() if value is not None}
            if any(value > values["stage_us"] + 1.0 for value in values.values()):
                invalid += 1
                continue
            per_device.setdefault(device, {})[step] = values
    for device, step_ids in duplicates.items():
        for step in step_ids:
            per_device.get(device, {}).pop(step, None)
    profile = next((parent for parent in step_csv.parents if parent.name.endswith("_ascend_pt")), None)
    ranks: set[str] = set()
    metadata_valid = True
    if profile is not None:
        for info in profile.glob("profiler_info*.json"):
            try:
                rank = json.loads(info.read_text(encoding="utf-8-sig")).get("rank_id")
                if rank is not None and str(rank).isdigit():
                    ranks.add(str(int(rank)))
                else:
                    metadata_valid = False
            except (OSError, ValueError, AttributeError):
                metadata_valid = False
    rank = next(iter(ranks)) if metadata_valid and len(ranks) == 1 and len(per_device) == 1 else "unknown"
    devices: dict[str, Any] = {}
    for device, rows in per_device.items():
        if not rows:
            continue
        stage = statistics.median(r["stage_us"] for r in rows.values())
        shares = {}
        for name in ("computing_us", "exposed_comm_us", "comm_us", "free_us"):
            series = [r[name] / r["stage_us"] for r in rows.values() if name in r]
            if series:
                shares[name.replace("_us", "_fraction")] = statistics.median(series)
        devices[f"{step_csv}::device={device}"] = {
            "path": str(step_csv),
            "source_index": source_index,
            "device": device,
            "rank": rank,
            "capture_group": str(profile.parent) if profile is not None else None,
            "steps_observed": len(rows),
            "steps": rows,
            "stage_us_median": stage,
            "shares": shares,
            "share_aggregation": "median of per-step component/Stage ratios",
        }
    return {
        "devices": devices,
        "invalid_rows": invalid,
        "duplicate_rows": duplicate_rows,
        "excluded_duplicate_steps": sorted(
            ({"device": device, "steps": sorted(step_ids, key=int)} for device, step_ids in duplicates.items()),
            key=lambda item: item["device"],
        ),
    }


def _communication_detail(comm_json: Path, vendor: dict[str, Any]) -> dict[str, Any]:
    """Summarize reported fields without inferring an unverified causal bound."""
    raw = json.loads(comm_json.read_text(encoding="utf-8"))
    time_fields = vendor["comm_time_fields"]
    time_marker = vendor["comm_time_info_marker"]
    bw_marker = vendor["comm_bandwidth_info_marker"]
    size_field = vendor["comm_size_field"]
    bw_field = vendor["comm_bandwidth_field"]

    buckets: dict[str, dict[str, Any]] = {}
    fields_missing: set[str] = set()

    def visit_operator(name: str, body: dict) -> None:
        if not isinstance(body, dict):
            return
        time_info = next((v for k, v in body.items() if time_marker in str(k) and isinstance(v, dict)), None)
        bw_info = next((v for k, v in body.items() if bw_marker in str(k) and isinstance(v, dict)), None)
        if time_info is None and bw_info is None:
            return
        collective = _collective_type(name)
        bucket = buckets.setdefault(
            collective,
            {
                "count": 0,
                "elapse_ms": 0.0,
                "wait_ms": 0.0,
                "transit_ms": 0.0,
                "sync_ms": 0.0,
                "size_mb": 0.0,
                "max_elapse_ms": 0.0,
                "bandwidth_samples": [],
                "has_time": False,
                "has_size": False,
                "has_bandwidth": False,
                "field_coverage": dict.fromkeys(
                    (*time_fields, "valid_wait_pairs", "transit_size_ops", "bandwidth_ops"), 0
                ),
            },
        )
        bucket["count"] += 1
        if isinstance(time_info, dict):
            numbers = _extract_numbers(time_info, time_fields)
            for key in time_fields:
                if key in numbers:
                    bucket["field_coverage"][key] += 1
                else:
                    fields_missing.add(key)
            if "elapse_ms" in numbers and "wait_ms" in numbers and numbers["wait_ms"] <= numbers["elapse_ms"]:
                bucket["field_coverage"]["valid_wait_pairs"] += 1
            if "elapse_ms" in numbers:
                bucket["has_time"] = True
                bucket["elapse_ms"] += numbers["elapse_ms"]
                bucket["max_elapse_ms"] = max(bucket["max_elapse_ms"], numbers["elapse_ms"])
            for key in ("wait_ms", "transit_ms", "sync_ms"):
                if key in numbers:
                    bucket[key] += numbers[key]
                else:
                    fields_missing.add(key)
        else:
            fields_missing.update(time_fields)
        if isinstance(bw_info, dict):
            links = {str(name).strip(): link for name, link in bw_info.items()}
            # A total entry repeats the traffic of the links it sums, and a link without
            # traffic has no rate; neither contributes to volume or bandwidth. Totals are
            # only used when no individual link is reported.
            totals = set(vendor["comm_link_totals"])
            counted = {name: link for name, link in links.items() if name not in totals} or links
            sizes_complete = bandwidth_complete = bool(counted)
            for link in counted.values():
                if not isinstance(link, dict):
                    sizes_complete = bandwidth_complete = False
                    continue
                size = _finite(link.get(size_field))
                bw = _finite(link.get(bw_field))
                if size is None or size < 0:
                    sizes_complete = False
                    fields_missing.add("transit_size")
                if bw is None or bw < 0:
                    bandwidth_complete = False
                    fields_missing.add("bandwidth")
                if size is None or size == 0:
                    continue
                bucket["has_size"] = True
                bucket["size_mb"] += size
                if bw is not None:
                    bucket["has_bandwidth"] = True
                    bucket["bandwidth_samples"].append(bw)
            bucket["field_coverage"]["transit_size_ops"] += int(sizes_complete)
            bucket["field_coverage"]["bandwidth_ops"] += int(bandwidth_complete)
        else:
            fields_missing.update(("transit_size", "bandwidth"))

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            if isinstance(value, dict):
                markers = [str(k) for k in value]
                if any(time_marker in m for m in markers) or any(bw_marker in m for m in markers):
                    if "total op info" not in str(key).lower():
                        visit_operator(str(key), value)
                else:
                    walk(value)

    walk(raw)

    collectives = []
    for collective, bucket in sorted(buckets.items(), key=lambda kv: kv[1]["elapse_ms"], reverse=True):
        count = bucket["count"] or 1
        coverage = bucket["field_coverage"]
        mean_size = bucket["size_mb"] / count if coverage["transit_size_ops"] == count else None
        wait_ratio = (
            bucket["wait_ms"] / bucket["elapse_ms"]
            if bucket["elapse_ms"] > 0 and coverage["valid_wait_pairs"] == count
            else None
        )
        bandwidth = statistics.mean(bucket["bandwidth_samples"]) if bucket["bandwidth_samples"] else None
        observation, reason = _describe_collective(bucket, wait_ratio, bandwidth)
        collectives.append(
            {
                "collective": collective,
                "count": bucket["count"],
                "elapse_ms": round(bucket["elapse_ms"], 3),
                "wait_ms": round(bucket["wait_ms"], 3),
                "transit_ms": round(bucket["transit_ms"], 3),
                "max_single_ms": round(bucket["max_elapse_ms"], 3),
                "wait_ratio": round(wait_ratio, 3) if wait_ratio is not None else None,
                "observed_link_transit_mb": round(bucket["size_mb"], 4),
                "mean_link_transit_mb_per_op": round(mean_size, 4) if mean_size is not None else None,
                "mean_reported_link_bandwidth_gbps": round(bandwidth, 2) if bandwidth is not None else None,
                "bandwidth_samples": len(bucket["bandwidth_samples"]),
                "field_coverage": coverage,
                "observation": observation,
                "observation_reason": reason,
                "bound": "indeterminate",
                "bound_reason": "Reported fields alone do not establish latency, arrival skew or bandwidth limitation; "
                "operation identities and intervals have not been matched to device events.",
            }
        )
    return {
        "path": str(comm_json),
        "collectives": collectives,
        "total_elapse_ms": round(sum(b["elapse_ms"] for b in buckets.values()), 3),
        "total_wait_ms": round(sum(b["wait_ms"] for b in buckets.values()), 3),
        "missing_fields": sorted(fields_missing),
        "event_reconciliation": {
            "status": "unverified",
            "scope": "JSON fields only; no operation identity/count/timestamp comparison with device events",
        },
        "note": (
            "Times are sums of observed valid fields, not critical-path time; inspect field_coverage before "
            "comparison. Wait ratios require complete elapse/wait coverage. Transit size sums traffic on links "
            "that carried data and is not logical message size; unused links and total entries are excluded. "
            "Bandwidth is an unweighted mean of the reported rates of those links, not algorithmic or bus "
            "bandwidth. Complete field coverage does not validate event identity or exclude stale/misaligned "
            "entries; neither wait share nor bandwidth presence establishes a cause."
        ),
    }


def _describe_collective(bucket: dict, wait_ratio, bandwidth) -> tuple[str, str]:
    if wait_ratio is not None and wait_ratio >= WAIT_DOMINATED_RATIO:
        return (
            "reported_wait_dominated",
            f"observed wait/elapse={wait_ratio:.2f} >= {WAIT_DOMINATED_RATIO}; inspect synchronization, "
            "collective arrival skew and transit intervals before identifying the cause",
        )
    if not bucket["has_size"] and not bucket["has_bandwidth"]:
        # Transit sizes reported as zero describe unused links, not missing fields.
        if bucket["field_coverage"]["transit_size_ops"] == bucket["count"]:
            return ("insufficient_fields", "all reported links carried no traffic; no volume or rate to compare")
        return (
            "missing_bandwidth",
            "transit size and bandwidth fields are empty; cannot compute volume or utilization. "
            "Check collection level and device support before requesting communication details; "
            "unsupported metrics cannot be recovered by repeated collection",
        )
    if bandwidth is not None and bandwidth > 0 and bucket["field_coverage"]["bandwidth_ops"] == bucket["count"]:
        return (
            "reported_bandwidth",
            f"mean reported link bandwidth {bandwidth:.1f} GB/s; compare matching collective/group, message "
            "size, topology and measurement definition before inferring a bandwidth bottleneck",
        )
    return ("insufficient_fields", "insufficient fields for a complete observation")


def _rank_skew(step_timeline: dict[str, Any]) -> dict[str, Any]:
    devices = step_timeline.get("devices", {})
    result: dict[str, Any] = {
        "ranks_compared": 0,
        "devices_observed": len(devices),
        "skew_detected": None,
        "gain_upper_bound_fraction": None,
    }
    if len(devices) < 2:
        return {**result, "note": "Need >=2 comparable ranks/devices; a single device cannot exclude skew"}
    paths = {info["path"] for info in devices.values()}
    groups = {info["capture_group"] for info in devices.values()}
    ranks = [info["rank"] for info in devices.values()]
    if len(paths) > 1 and (len(groups) != 1 or None in groups or "unknown" in ranks or len(set(ranks)) != len(ranks)):
        return {
            **result,
            "note": "Multiple files require unique known ranks in one capture directory; repeated captures "
            "or ambiguous rank mapping must be selected/aligned before comparison",
        }
    shared_steps = set.intersection(*(set(info["steps"]) for info in devices.values()))
    if not shared_steps:
        return {
            **result,
            "note": "No common valid Step IDs across all participants; aggregate medians are not comparable",
        }
    samples = []
    for step in sorted(shared_steps, key=int):
        stages = {key: info["steps"][step]["stage_us"] for key, info in devices.items()}
        fastest, slowest = min(stages.values()), max(stages.values())
        samples.append(
            {
                "step": step,
                "fastest_stage_us": fastest,
                "slowest_stage_us": slowest,
                "straggler_device": max(stages, key=lambda key: stages[key]),
                "skew_fraction": (slowest - fastest) / slowest,
            }
        )
    skew_fraction = statistics.median(sample["skew_fraction"] for sample in samples)
    worst = max(samples, key=lambda sample: sample["skew_fraction"])
    return {
        **result,
        "ranks_compared": len(set(ranks)) if "unknown" not in ranks else 0,
        "devices_compared": len(devices),
        "matched_steps": len(samples),
        "steps": samples,
        "straggler_device": worst["straggler_device"],
        "skew_fraction": round(skew_fraction, 4),
        "max_skew_fraction": round(worst["skew_fraction"], 4),
        "skew_detected": skew_fraction >= STRAGGLER_SKEW_FRACTION,
        "derived_from": ["step_trace_time.csv: median of (max Stage - min Stage)/max Stage for common Step IDs"],
        "note": "Comparison is scoped to one source or unique ranks in sibling captures; confirm captures belong "
        "to the same run. Unmatched steps are excluded. Stage skew is not recoverable gain; equal stages do not "
        "exclude different collective arrival times.",
    }


def _host_bound(step_timeline: dict[str, Any], traces: list[dict[str, Any]]) -> dict[str, Any]:
    free_fractions = [
        info["shares"].get("free_fraction")
        for info in step_timeline.get("devices", {}).values()
        if info["shares"].get("free_fraction") is not None
    ]
    supported = [trace for trace in traces if trace.get("host_bound") is True]
    return {
        "evaluated": any(trace.get("evaluated") for trace in traces),
        "max_free_fraction": round(max(free_fractions), 4) if free_fractions else None,
        "host_bound": True if supported else None,
        "classification": "host_dispatch_supported" if supported else "inconclusive",
        "gain_upper_bound_fraction": None,
        "evidence": [
            {
                "trace": trace["trace"],
                "rank": trace["rank"],
                "late_launch_gap_fraction": trace.get("late_launch_gap_fraction"),
                "gap_us_by_evidence": trace["gap_us_by_evidence"],
            }
            for trace in supported
        ],
        "note": (
            "Free/Stage is context only. True means late runtime launch flows meet the support threshold "
            "of the trace adapter and support a local dispatch hypothesis, not a proven whole-step "
            "bottleneck. Missing, conflicting or below-threshold evidence is null, not false. Inspect "
            "per-trace step windows, sync overlaps and queued work; no gain is inferred."
        ),
        "derived_from": [
            "trace_view.json: ProfilerStep ts/dur, device process/stream intervals, HostToDevice s/f IDs, "
            "CANN launch and synchronize ts/dur"
        ]
        if traces
        else [],
    }


def _fusion_opportunity(kernel_diagnostics: list[dict]) -> dict[str, Any]:
    """Quantify many-small-operator dispatch pressure from kernel statistics."""
    candidates = []
    small_sum_us = 0.0
    total_calls = 0
    for diag in kernel_diagnostics:
        for row in diag.get("top_kernel_shapes", []):
            count = row.get("count", 0)
            mean = row.get("duration_mean_us")
            if mean is None and count:
                mean = row.get("duration_sum_us", 0.0) / count
            if count >= SMALL_OP_MIN_COUNT and mean is not None and mean <= SMALL_OP_MAX_MEAN_US:
                small_sum_us += row.get("duration_sum_us", 0.0)
                total_calls += count
                candidates.append(
                    {
                        "path": diag.get("path"),
                        "device": row.get("device"),
                        "observed_step_ids": diag.get("observed_step_ids", []),
                        "name": row.get("name"),
                        "type": row.get("type"),
                        "input_shapes": row.get("input_shapes"),
                        "input_dtypes": row.get("input_dtypes"),
                        "count": count,
                        "mean_us": round(mean, 3),
                        "sum_us": round(row.get("duration_sum_us", 0.0), 1),
                    }
                )
    result: dict[str, Any] = {
        "small_operator_calls": total_calls,
        "small_operator_cumulative_us": round(small_sum_us, 1),
        "gain_upper_bound_fraction_of_step": None,
        "candidates": sorted(candidates, key=lambda c: c["sum_us"], reverse=True)[:15],
        "threshold": {"min_count": SMALL_OP_MIN_COUNT, "max_mean_us": SMALL_OP_MAX_MEAN_US},
        "derived_from": ["kernel_details.csv: Name/Type/count/Duration(us) (top-30 only)"],
        "note": (
            "Counts and cumulative duration cover each entire source capture and may overlap across streams. "
            "They identify candidates only; match source/rank/step and inspect dispatch/critical-path evidence "
            "before estimating a fusion or graph-capture gain. An empty list does not exclude fusion patterns "
            "below the count threshold or outside the top-30; inspect module forward/backward sequences."
        ),
    }
    return result


def deep_analysis(path: Path, base: dict[str, Any], *, vendor_name: str = "ascend_msprof") -> dict[str, Any]:
    """Build the deep-analysis block from already-discovered artifacts + raw files.

    ``base`` is the output of ``profiling.analyze_profile`` so we reuse its
    kernel/step diagnostics and only add root-cause layers. Missing artifacts
    degrade to explicit ``status`` notes rather than raising.
    """
    vendor = VENDOR_PROFILES.get(vendor_name) or VENDOR_PROFILES["ascend_msprof"]
    warnings: list[str] = []
    roots: list[Path] = [Path(p) for p in base.get("profiles", [])]
    if not roots and path.is_dir():
        roots = [path]

    def find(name: str) -> list[Path]:
        if path.is_file() and path.name == name:
            return [path]
        files: set[Path] = set()
        for root in roots:
            files.update(root.rglob(name))
        return sorted(files)

    # --- step timeline decomposition -------------------------------------
    timeline: dict[str, Any] = {"devices": {}}
    for source_index, step_csv in enumerate(find(vendor["step_trace_file"])):
        try:
            partial = _step_timeline(step_csv, vendor["step_columns"], source_index)
            timeline["devices"].update(partial["devices"])
            if partial["invalid_rows"]:
                warnings.append(f"{step_csv}: {partial['invalid_rows']} invalid step rows skipped")
            if partial["duplicate_rows"]:
                excluded = format_excluded_steps(partial["excluded_duplicate_steps"])
                warnings.append(f"{step_csv}: duplicate device-step rows excluded from timeline/skew: {excluded}")
        except (OSError, ValueError, csv.Error) as exc:
            warnings.append(f"{step_csv}: {exc}")

    # --- communication detail --------------------------------------------
    communication_details = []
    for comm_json in find(vendor["communication_file"]):
        try:
            communication_details.append(_communication_detail(comm_json, vendor))
        except (OSError, ValueError) as exc:
            warnings.append(f"{comm_json}: {exc}")
    communication = communication_details[0] if len(communication_details) == 1 else None

    # --- derived findings with gain upper bounds -------------------------
    findings: list[dict[str, Any]] = []

    for device, info in timeline["devices"].items():
        exposed = info["shares"].get("exposed_comm_fraction")
        if exposed:
            findings.append(
                {
                    # The source index keeps the ID stable when the artifacts move.
                    "id": f"exposed-communication-{info['source_index']}-device-{info['device']}",
                    "category": "communication",
                    "device": info["device"],
                    "rank": info["rank"],
                    "path": info["path"],
                    "step_ids": sorted(info["steps"], key=int),
                    "statement": "Exposed (non-overlapped) communication on the device step timeline",
                    "gain_upper_bound_fraction": round(exposed, 4),
                    "derived_from": ["step_trace_time.csv: Communication(Not Overlapped)/Stage"],
                    "next": (
                        "Reconcile source/rank/step/group operation identities and timestamps with device events "
                        "before attributing this interval to JSON collectives; then inspect dependencies and "
                        "validate any prefetch/bucketing or message-size change."
                    ),
                }
            )

    skew = _rank_skew(timeline)
    if skew.get("skew_detected"):
        findings.append(
            {
                "id": "per-rank-skew",
                "category": "load_imbalance",
                "statement": "Matched device-step durations differ; inspect collective arrival and preceding work",
                "gain_upper_bound_fraction": skew["gain_upper_bound_fraction"],
                "derived_from": skew["derived_from"],
                "straggler_device": skew.get("straggler_device"),
                "next": "Check routing imbalance, data skew, clock/thermal drift and slow links on the straggler rank.",
            }
        )

    host = _host_bound(timeline, base.get("host_timeline_diagnostics", []))
    if host.get("host_bound"):
        findings.append(
            {
                "id": "host-launch-bound",
                "category": "host",
                "statement": "Device gaps have explicit late host launch associations; inspect causal dependencies",
                "gain_upper_bound_fraction": host["gain_upper_bound_fraction"],
                "derived_from": host["derived_from"],
                "evidence": host["evidence"],
                "next": "Inspect host_timeline_diagnostics for linked launches, unmatched flows and step/rank scope; "
                "validate the cause with a targeted intervention before estimating gain.",
            }
        )

    fusion = _fusion_opportunity(base.get("kernel_diagnostics", []))
    if fusion.get("candidates"):
        findings.append(
            {
                "id": "small-operator-fusion",
                "category": "kernel",
                "statement": "Frequent small kernels are candidates for source/dispatch analysis",
                "gain_upper_bound_fraction": fusion["gain_upper_bound_fraction_of_step"],
                "derived_from": fusion["derived_from"],
                "caveat": fusion["note"],
                "next": "Confirm these ops sit on the critical stream, then pursue fusion/graph capture.",
            }
        )

    for source_index, communication_source in enumerate(communication_details):
        for col in communication_source["collectives"]:
            if col["observation"] == "reported_wait_dominated" and col["elapse_ms"] > 0:
                findings.append(
                    {
                        "id": f"collective-{source_index}-{col['collective']}",
                        "category": "communication",
                        "path": communication_source["path"],
                        "statement": (
                            f"{col['collective']} has a high reported wait share; cause is unverified "
                            f"({col['count']} calls, wait_ratio={col['wait_ratio']})"
                        ),
                        "gain_upper_bound_fraction": None,
                        "event_reconciliation": communication_source["event_reconciliation"],
                        "next": "Match source/rank/step/group operation counts, identities and intervals against "
                        "device events before interpreting wait/transfer fields or proposing an intervention.",
                        "derived_from": [f"{vendor['communication_file']}: {col['collective']} time/size/bandwidth"],
                        "bound_reason": col["bound_reason"],
                    }
                )

    has_usable_data = (
        bool(timeline["devices"])
        or any(diag.get("top_kernel_shapes") for diag in base.get("kernel_diagnostics", []))
        or any(
            trace.get("evaluated") and any(step.get("window_us", 0) > 0 for step in trace.get("steps", []))
            for trace in base.get("host_timeline_diagnostics", [])
        )
        or any(
            any(col["field_coverage"].values()) or col["observed_link_transit_mb"] > 0 or col["bandwidth_samples"] > 0
            for source in communication_details
            for col in source["collectives"]
        )
    )
    return {
        "status": "deep" if findings else "no_findings" if has_usable_data else "insufficient_artifacts",
        "status_note": "deep means heuristic findings; no_findings means usable diagnostics without a rule hit; "
        "insufficient_artifacts means no usable diagnostics. No status certifies capture completeness "
        "or the absence of bottlenecks; inspect source scope and warnings.",
        "vendor_profile": vendor_name,
        "step_timeline": timeline,
        "communication_detail": communication,
        "communication_details": communication_details,
        "communication_detail_scope": "Legacy singular summary is populated only for exactly one source. "
        "Each list entry retains one file; collectives within it may span steps/groups and must be scoped "
        "before matching to exposed communication. Sources are never summed across ranks or captures.",
        "rank_skew": skew,
        "host_bound": host,
        "fusion_opportunity": fusion,
        "findings": sorted(findings, key=lambda f: (f.get("gain_upper_bound_fraction") or 0.0), reverse=True),
        "coverage": {
            "explained_step_fraction_upper_bound": None,
            "unexplained_step_fraction": None,
            "note": (
                "No matched end-to-end critical-path coverage is computed. Device-step shares are "
                "source-local diagnostics, not explained coverage. Findings may overlap and do not sum."
            ),
        },
        "warnings": warnings,
        "limitations": [
            "Gain upper bounds are diagnostic ceilings assuming full removal on the critical path; "
            "they are not promised gains and must be confirmed by no-profiler measurement.",
            "Stream-local collective sums and cumulative kernel durations are not step time.",
            "Communication field coverage and link-rate definitions must be checked before bound classification.",
        ],
    }
