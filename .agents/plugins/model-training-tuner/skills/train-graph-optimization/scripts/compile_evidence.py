#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Summarize compile evidence from tuner run artifacts and training logs; never import torch."""

import argparse
import itertools
import json
import re
import statistics
from pathlib import Path
from typing import Any

# Text signatures only; they locate lines to read and do not prove which backend ran.
LOG_PATTERNS = {
    "compiling_block": re.compile(r"Compiling each .* with torch\.compile", re.IGNORECASE),
    "regional_inductor_enabled": re.compile(r"regional_inductor is enabled", re.IGNORECASE),
    "recompile_limit_hit": re.compile(r"hit config\.recompile_limit", re.IGNORECASE),
    "recompiling": re.compile(r"Recompiling function", re.IGNORECASE),
    "graph_break": re.compile(r"graph break", re.IGNORECASE),
    "backend_failed": re.compile(
        r"BackendCompilerFailed|InductorError|LoweringException|CompileError",
        re.IGNORECASE,
    ),
}
MAX_EXAMPLE_LINES = 3


def _non_negative_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _positive_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def read_json(path: Path, errors: list[str]) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        errors.append(f"{path.name}: {error}")
        return None
    if not isinstance(data, dict):
        errors.append(f"{path.name}: expected JSON object")
        return None
    return data


def rank_of(path: Path) -> int:
    digits = re.search(r"(\d+)$", path.stem)
    return int(digits.group(1)) if digits else 0


def compile_settings(config: dict[str, Any] | None) -> dict[str, Any]:
    if not config:
        return {}
    return {key: value for key, value in sorted(config.items()) if key.startswith("compile.")}


def counter_pairs(counts: object) -> list[tuple[int, int]]:
    pairs = []
    for sample in counts if isinstance(counts, list) else []:
        if isinstance(sample, list) and len(sample) == 2 and isinstance(sample[0], int) and isinstance(sample[1], int):
            pairs.append((sample[0], sample[1]))
    return pairs


def graph_additions(pairs: list[tuple[int, int]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for (_, previous), (step, graphs) in itertools.pairwise(pairs):
        if graphs > previous:
            events.append(
                {
                    "step": step,
                    "graphs_added": graphs - previous,
                    "initial_capture": previous == 0,
                }
            )
    return events


def step_times(metrics: dict[str, Any]) -> list[tuple[int, float]]:
    rows = []
    for row in metrics.get("steps") or []:
        if isinstance(row, dict) and isinstance(row.get("step"), int) and isinstance(row.get("seconds"), int | float):
            rows.append((row["step"], float(row["seconds"])))
    return rows


def timing(rows: list[tuple[int, float]], warmup_steps: int, checkpoint_step: int) -> dict[str, Any]:
    warmup_end = checkpoint_step + warmup_steps
    measured = [seconds for step, seconds in rows if step > warmup_end]
    complete = len(measured) >= 3
    if not complete:
        measured = [seconds for _, seconds in rows[-5:]]
    steady = statistics.median(measured) if measured else None
    warm = [seconds for step, seconds in rows if checkpoint_step < step <= warmup_end]
    overhead = None
    if steady is not None and len(warm) == warmup_steps:
        # Diagnostic only: warmup steps minus the same number of steady steps.
        overhead = round(sum(warm) - warmup_steps * steady, 3)
    return {
        "first_step_seconds": rows[0][1] if rows else None,
        "steady_median_seconds": round(steady, 3) if steady is not None else None,
        "steady_window_complete": complete,
        "warmup_overhead_seconds": overhead,
    }


def rank_summary(
    metrics: dict[str, Any],
    rank: int,
    warmup_steps: int,
    checkpoint_step: int,
) -> dict[str, Any]:
    warmup_end = checkpoint_step + warmup_steps
    pairs = counter_pairs(metrics.get("compile_counts"))
    events = graph_additions(pairs)
    rows = step_times(metrics)
    return {
        "rank": rank,
        "unique_graphs_first": pairs[0][1] if pairs else None,
        "unique_graphs_last": pairs[-1][1] if pairs else None,
        "graph_additions": events,
        "graph_additions_after_warmup": sum(event["step"] > warmup_end for event in events),
        "compile_stable": metrics.get("compile_stable"),
        "steps_recorded": len(rows),
        **timing(rows, warmup_steps, checkpoint_step),
    }


def resolve_window(
    run_dir: Path,
    sample_metrics: dict[str, Any] | None = None,
) -> tuple[int, str, int, str, int | None]:
    contract = read_json(run_dir / "contract.json", [])
    spec = contract.get("spec") if contract and isinstance(contract.get("spec"), dict) else {}
    measurement = spec.get("measurement") if isinstance(spec.get("measurement"), dict) else {}
    workload = spec.get("workload") if isinstance(spec.get("workload"), dict) else {}
    target = spec.get("target") if isinstance(spec.get("target"), dict) else {}

    warmup_value = _non_negative_int(measurement.get("warmup_steps"))
    if warmup_value is not None:
        warmup_steps = warmup_value
        warmup_source = "contract.json:spec.measurement.warmup_steps"
    else:
        warmup_steps = 10
        warmup_source = "default (contract.json has no warmup_steps)"

    checkpoint_value = _non_negative_int(workload.get("checkpoint_step"))
    if checkpoint_value is not None:
        checkpoint_step = checkpoint_value
        checkpoint_source = "contract.json:spec.workload.checkpoint_step"
    else:
        metrics_workload = sample_metrics.get("workload") if isinstance(sample_metrics, dict) else None
        fallback = None
        if isinstance(metrics_workload, dict):
            fallback = _non_negative_int(metrics_workload.get("checkpoint_step"))
        if fallback is not None:
            checkpoint_step = fallback
            checkpoint_source = "metrics:workload.checkpoint_step"
        else:
            checkpoint_step = 0
            checkpoint_source = "default (no checkpoint_step)"

    devices = target.get("devices")
    contract_world_size = len(devices) if isinstance(devices, list) and devices else None
    return warmup_steps, warmup_source, checkpoint_step, checkpoint_source, contract_world_size


def load_compile_config(
    run_dir: Path,
    rank: int,
    errors: list[str],
) -> tuple[dict[str, Any] | None, str | None, dict[str, Any] | None]:
    runtime_path = run_dir / f"runtime_config-rank{rank}.json"
    effective_path = run_dir / f"effective_config-rank{rank}.json"
    if runtime_path.exists():
        runtime_config = read_json(runtime_path, errors)
        parsed_compile = None
        if effective_path.exists():
            effective_config = read_json(effective_path, [])
            if effective_config is not None:
                parsed_compile = compile_settings(effective_config)
        if runtime_config is None:
            return None, "runtime_config", parsed_compile
        runtime_compile = compile_settings(runtime_config)
        diff_parsed = parsed_compile if parsed_compile is not None and parsed_compile != runtime_compile else None
        return runtime_compile, "runtime_config", diff_parsed
    if effective_path.exists():
        effective_config = read_json(effective_path, errors)
        if effective_config is None:
            return None, "effective_config_fallback", None
        return compile_settings(effective_config), "effective_config_fallback", None
    errors.append(f"runtime_config-rank{rank}.json: missing (effective_config-rank{rank}.json also missing)")
    return None, None, None


def scan_log(path: Path, max_bytes: int) -> dict[str, Any]:
    matches: dict[str, dict[str, Any]] = {}
    for name in LOG_PATTERNS:
        matches[name] = {"count": 0, "first_lines": [], "example": None}
    scanned = 0
    truncated = False
    try:
        with path.open("rb") as handle:
            for number, raw in enumerate(handle, start=1):
                scanned += len(raw)
                if scanned > max_bytes:
                    truncated = True
                    break
                text = raw.decode("utf-8", errors="replace")
                for name, pattern in LOG_PATTERNS.items():
                    if pattern.search(text):
                        entry = matches[name]
                        entry["count"] += 1
                        if len(entry["first_lines"]) < MAX_EXAMPLE_LINES:
                            entry["first_lines"].append(number)
                            if entry["example"] is None:
                                entry["example"] = text.strip()[:240]
    except OSError as error:
        return {"path": str(path), "error": str(error)}
    return {"path": str(path), "bytes_scanned": scanned, "truncated": truncated, "matches": matches}


def log_paths(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(child for child in path.rglob("*") if child.is_file()))
        else:
            files.append(path)
    return files


def collect_run_artifacts(run_dir: Path) -> dict[str, Any]:
    metrics_paths = sorted(run_dir.glob("metrics-rank*.json"), key=rank_of) if run_dir.is_dir() else []
    if not metrics_paths:
        return {
            "run_artifacts": {"status": "unavailable", "reason": f"No metrics-rank*.json under {run_dir}"},
            "warmup_steps": 10,
            "warmup_source": "not applicable without run artifacts",
            "checkpoint_step": 0,
            "checkpoint_step_source": "not applicable without run artifacts",
            "contract_world_size": None,
            "ranks": [],
            "settings": [],
            "config_sources": set(),
            "world_sizes": set(),
        }

    parsed_ranks: list[tuple[int, dict[str, Any] | None, list[str]]] = []
    first_valid_metrics: dict[str, Any] | None = None
    for metrics_path in metrics_paths:
        rank = rank_of(metrics_path)
        errors: list[str] = []
        metrics = read_json(metrics_path, errors)
        if metrics is not None and first_valid_metrics is None:
            first_valid_metrics = metrics
        parsed_ranks.append((rank, metrics, errors))

    warmup_steps, warmup_source, checkpoint_step, checkpoint_source, contract_world_size = resolve_window(
        run_dir,
        first_valid_metrics,
    )

    ranks: list[dict[str, Any]] = []
    settings: list[dict[str, Any]] = []
    config_sources: set[str] = set()
    world_sizes: set[int] = set()
    for rank, metrics, errors in parsed_ranks:
        compile_cfg, cfg_source, parsed_diff = load_compile_config(run_dir, rank, errors)
        if cfg_source is not None:
            config_sources.add(cfg_source)
        if metrics is None:
            ranks.append({"rank": rank, "config_source": cfg_source, "errors": errors})
            continue
        reported_rank = _non_negative_int(metrics.get("rank"))
        if reported_rank is not None and reported_rank != rank:
            errors.append(f"metrics-rank{rank}.json: reported rank {reported_rank} differs from filename")
        reported_world = _positive_int(metrics.get("world_size"))
        if reported_world is not None:
            world_sizes.add(reported_world)
        if compile_cfg is not None:
            settings.append(compile_cfg)
        entry: dict[str, Any] = {
            "rank": rank,
            **rank_summary(metrics, rank, warmup_steps, checkpoint_step),
            "config_source": cfg_source,
            "errors": errors,
        }
        if parsed_diff is not None:
            entry["parsed_compile_settings"] = parsed_diff
        ranks.append(entry)

    return {
        "run_artifacts": None,
        "warmup_steps": warmup_steps,
        "warmup_source": warmup_source,
        "checkpoint_step": checkpoint_step,
        "checkpoint_step_source": checkpoint_source,
        "contract_world_size": contract_world_size,
        "ranks": ranks,
        "settings": settings,
        "config_sources": config_sources,
        "world_sizes": world_sizes,
    }


def aggregate_rank_status(collected: dict[str, Any]) -> dict[str, Any]:
    ranks = collected["ranks"]
    settings = collected["settings"]
    config_sources = collected["config_sources"]
    world_sizes = collected["world_sizes"]
    contract_world_size = collected["contract_world_size"]

    world_size_consistent = len(world_sizes) <= 1
    expected_world_size: int | None = None
    if len(world_sizes) == 1:
        expected_world_size = next(iter(world_sizes))
    elif not world_sizes:
        expected_world_size = contract_world_size

    present_ranks = [rank["rank"] for rank in ranks]
    present_rank_set = set(present_ranks)
    missing_ranks: list[int] = []
    if expected_world_size is not None:
        missing_ranks = sorted(set(range(expected_world_size)) - present_rank_set)

    ranks_with_errors = [rank["rank"] for rank in ranks if rank["errors"]]
    has_corrupt_metrics = any("compile_stable" not in rank for rank in ranks)
    if not ranks:
        all_ranks_observed: bool | None = None
    elif expected_world_size is not None:
        all_ranks_observed = (
            world_size_consistent
            and len(present_ranks) == len(present_rank_set) == expected_world_size
            and present_rank_set == set(range(expected_world_size))
            and not has_corrupt_metrics
        )
    else:
        all_ranks_observed = world_size_consistent and not has_corrupt_metrics

    if not ranks:
        all_compile_stable: bool | None = None
        settings_identical: bool | None = None
    else:
        all_compile_stable = (
            bool(all_ranks_observed)
            and not ranks_with_errors
            and all(rank.get("compile_stable") is True for rank in ranks)
        )
        settings_identical = (
            bool(all_ranks_observed)
            and len(settings) == len(ranks)
            and all(setting == settings[0] for setting in settings)
        )

    if not config_sources:
        compile_settings_source: str | None = None
    elif len(config_sources) == 1:
        compile_settings_source = next(iter(config_sources))
    else:
        compile_settings_source = "mixed"

    return {
        "expected_world_size": expected_world_size,
        "rank_count": len(ranks),
        "missing_ranks": missing_ranks,
        "all_ranks_observed": all_ranks_observed,
        "ranks_with_errors": ranks_with_errors,
        "compile_settings_source": compile_settings_source,
        "compile_settings": settings[0] if settings else {},
        "settings_identical_across_ranks": settings_identical,
        "all_compile_stable": all_compile_stable,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Tuner run directory holding metrics-rank*.json")
    parser.add_argument("--log", action="append", type=Path, default=[], help="Log file or directory; repeatable")
    parser.add_argument("--max-log-bytes", type=int, default=1 << 30, help="Bytes scanned per log file")
    args = parser.parse_args()
    if args.run_dir is None and not args.log:
        parser.error("provide --run-dir and/or --log")

    if args.run_dir is not None:
        collected = collect_run_artifacts(args.run_dir.expanduser().resolve())
    else:
        collected = {
            "run_artifacts": None,
            "warmup_steps": 10,
            "warmup_source": "not applicable without run artifacts",
            "checkpoint_step": 0,
            "checkpoint_step_source": "not applicable without run artifacts",
            "contract_world_size": None,
            "ranks": [],
            "settings": [],
            "config_sources": set(),
            "world_sizes": set(),
        }

    logs = [scan_log(path, args.max_log_bytes) for path in log_paths(args.log)]
    has_artifacts = args.run_dir is not None and collected["run_artifacts"] is None
    if not has_artifacts and all("error" in log for log in logs):
        print(
            json.dumps(
                {
                    "status": "unavailable",
                    "runtime_verified": False,
                    "run_artifacts": collected["run_artifacts"],
                    "log_scan": logs,
                },
                ensure_ascii=False,
            )
        )
        return 2

    warmup_steps = collected["warmup_steps"]
    checkpoint_step = collected["checkpoint_step"]
    summary = aggregate_rank_status(collected)
    result = {
        "status": "artifact_summary",
        "runtime_verified": False,
        "note": (
            "Summarizes files written by the tuner wrapper and text in logs; it does not rerun or remeasure "
            "training. unique_graphs covers Dynamo only (including initial capture and new paths); "
            "external kernel/JIT compilation needs separate evidence."
        ),
        "run_dir": str(args.run_dir.expanduser().resolve()) if args.run_dir is not None else None,
        "run_artifacts": collected["run_artifacts"],
        "checkpoint_step": checkpoint_step,
        "checkpoint_step_source": collected["checkpoint_step_source"],
        "warmup_steps": warmup_steps,
        "warmup_source": collected["warmup_source"],
        "first_measured_step": checkpoint_step + warmup_steps + 1,
        **summary,
        "ranks": collected["ranks"],
        "log_scan": logs,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
