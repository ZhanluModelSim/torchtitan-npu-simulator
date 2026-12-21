# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Read full-precision evidence and evaluate repeatable training improvements."""

from __future__ import annotations

import math
import statistics
import struct
from pathlib import Path
from typing import Any

from .contracts import MANAGED_CONFIG, check_effective, fingerprint, read_json, required_repeats


def input_schema(evidence: dict) -> str | None:
    """Keep legacy schemas unknown and reject malformed version metadata."""
    schema = evidence.get("input_fingerprint_schema")
    if schema is not None and (not isinstance(schema, str) or not schema or len(schema) > 128):
        raise ValueError("Invalid input fingerprint schema")
    return schema


def runtime_modules(evidence: dict) -> dict | None:
    """Keep historical provenance unknown; validate explicit module facts."""
    modules = evidence.get("imported_runtime_modules")
    if modules is not None:
        if not isinstance(modules, dict) or not modules:
            raise ValueError("Invalid imported runtime module provenance")
        for name, facts in modules.items():
            if not isinstance(name, str) or not name or not isinstance(facts, dict):
                raise ValueError("Invalid imported runtime module provenance")
            if not {"version", "origin"} <= set(facts) <= {"version", "origin", "file_sha256"} or any(
                value is not None and not isinstance(value, str) for value in facts.values()
            ):
                raise ValueError("Invalid imported runtime module version/origin")
            digest = facts.get("file_sha256")
            if digest is not None and (len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError("Invalid imported runtime module file digest")
    return modules


def read_tensorboard(path: Path, tags: dict[str, str] | None = None) -> list[dict]:
    """Keep all events, rejecting duplicate or non-finite scalars as the ST reader does."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tags = tags or {
        "loss": "loss_metrics/global_avg_loss",
        "grad_norm": "grad_norm",
        "seconds": "time_metrics/end_to_end(s)",
        "tps": "throughput(tps)",
    }
    if not path.exists():
        raise ValueError(f"Missing TensorBoard evidence: {path}")
    accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0})
    accumulator.Reload()
    scalar_tags = accumulator.Tags().get("scalars", [])
    if not isinstance(scalar_tags, list):
        raise ValueError("TensorBoard scalar tag inventory must be a list")
    columns: dict[str, dict[int, float]] = {}
    for field, tag in tags.items():
        if tag not in scalar_tags:
            raise ValueError(f"Missing TensorBoard tag: {tag}")
        values = {}
        for event in accumulator.Scalars(tag):
            if event.step in values or not math.isfinite(event.value):
                raise ValueError(f"Duplicate/non-finite {tag} at step {event.step}")
            values[event.step] = event.value
        columns[field] = values
    steps = set(columns["loss"])
    if any(set(values) != steps for values in columns.values()):
        raise ValueError("TensorBoard tags have different step coverage")
    result = []
    for step in sorted(steps):
        row = {field: values[step] for field, values in columns.items()}
        row.update(step=step, tokens=row["tps"] * row["seconds"])
        result.append(row)
    return result


def validate_steps(rows: list[dict]) -> dict[int, dict]:
    result = {}
    for row in rows:
        step = row.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0 or step in result:
            raise ValueError(f"Invalid/duplicate metric step: {step}")
        for key in ("tokens", "seconds", "loss", "grad_norm"):
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Missing/non-finite {key} at step {step}")
        if row["seconds"] <= 0 or row["tokens"] <= 0 or row["grad_norm"] < 0:
            raise ValueError(f"Invalid time/token/gradient at step {step}")
        result[step] = row
    if not result:
        raise ValueError("Empty training metrics")
    return result


def measurement_steps(spec: dict) -> list[int]:
    start = spec["workload"]["checkpoint_step"] + spec["measurement"]["warmup_steps"] + 1
    return list(range(start, start + spec["measurement"]["measure_steps"]))


def console_tps_mean(spec: dict, evidence: dict) -> float:
    capture = evidence.get("log_tps", {})
    if capture.get("source") != "console" or capture.get("rank") != spec["measurement"].get("log_tps_rank", 0):
        raise ValueError("Missing console TPS evidence from the configured rank")
    world_size = capture.get("world_size")
    if type(world_size) is not int or world_size <= capture["rank"]:
        raise ValueError("Invalid console TPS world size/rank")
    values = {}
    for row in capture.get("rows", []):
        step = row.get("step")
        if type(step) is not int or step in values or step < 0:
            raise ValueError("Invalid/duplicate console TPS step")
        raw = row.get("tps")
        if not isinstance(raw, str):
            raise ValueError("Console TPS must retain its displayed text")
        value = float(raw.replace(",", ""))
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Console TPS must be positive and finite")
        if not isinstance(row.get("line"), str) or not row["line"]:
            raise ValueError("Missing original console TPS line")
        values[step] = value
    window = measurement_steps(spec)
    if any(step not in values for step in window):
        raise ValueError("Console TPS measurement window has missing steps")
    return statistics.mean(values[step] for step in window)


def summarize(spec: dict, evidence: dict) -> dict:
    if evidence.get("effective_config", {}).get("profiler.enable_profiling") is True:
        raise ValueError("Actual profiler execution invalidates performance measurement")
    if evidence.get("source") not in ("full_precision_json", "tensorboard"):
        raise ValueError("Training scalar equality requires full_precision_json or tensorboard evidence")
    if evidence.get("workload") != spec["workload"]:
        raise ValueError("Evidence workload differs from the session contract")
    if evidence.get("compile_stable") is not True:
        raise ValueError("Compilation/JIT stability has not been demonstrated")
    rows = validate_steps(evidence.get("steps", []))
    window = measurement_steps(spec)
    if any(step not in rows for step in window):
        raise ValueError(f"Measurement window has missing steps: {set(window) - rows.keys()}")
    tokens = sum(rows[step]["tokens"] for step in window)
    seconds = sum(rows[step]["seconds"] for step in window)
    score = tokens / seconds
    metric = spec["measurement"].get("metric", "effective_tokens_per_second")
    logged_tps = console_tps_mean(spec, evidence) if metric == "log_tps_mean" else None
    if logged_tps is not None:
        score = logged_tps
    lifecycle = evidence.get("lifecycle", {})
    if spec["measurement"]["mode"] == "end_to_end":
        if lifecycle.get("checkpoint_complete") is not True:
            raise ValueError("End-to-end measurement requires confirmed checkpoint completion")
        if lifecycle.get("cache_condition") not in ("cold", "warm"):
            raise ValueError("End-to-end measurement requires explicit cache_condition")
        for key in ("tokens", "seconds"):
            value = lifecycle.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("Missing/non-finite lifecycle tokens/time")
        score = lifecycle["tokens"] / lifecycle["seconds"]
    return {
        "score": score,
        "score_metric": "lifecycle_tokens_per_second" if spec["measurement"]["mode"] == "end_to_end" else metric,
        "log_tps_mean": logged_tps,
        "steady_tokens_per_second": tokens / seconds,
        "tokens": tokens,
        "seconds": seconds,
        "step_seconds_median": statistics.median(rows[s]["seconds"] for s in window),
        "memory_gib_peak": max((row.get("memory_gib", 0) for row in rows.values()), default=0),
        "lifecycle": lifecycle,
    }


# Numeric-approximation limits that the repository alignment guide sets for ``loss`` and
# ``grad_norm``. ``rho`` bounds the denominator of the relative errors so that a
# reference value close to zero does not inflate them.
_APPROX_RHO = 1e-4
_APPROX_LIMITS = {"mean_ae": 0.02, "max_re": 0.005, "mean_re": 0.005}


def _approximation(reference: list[float], candidate: list[float]) -> dict[str, float | bool]:
    errors = [abs(a - r) for a, r in zip(candidate, reference, strict=True)]
    relative = [error / max(abs(r), _APPROX_RHO) for error, r in zip(errors, reference, strict=True)]
    values = {"mean_ae": sum(errors) / len(errors), "max_re": max(relative), "mean_re": sum(relative) / len(relative)}
    return {**values, "passed": all(values[name] <= limit for name, limit in _APPROX_LIMITS.items())}


def precision_compare(spec: dict, reference: dict, candidate: dict, *, numerical_change: bool = False) -> dict:
    """Compare per-step scalars with the criteria of the repository alignment guide.

    ``exact`` mode, and every candidate that keeps the computation, must match bitwise.
    In ``tolerance`` mode a candidate that changes the numerical path is judged by the
    guide's numeric-approximation limits instead.
    """
    precision = spec["precision"]
    if any(e.get("deterministic") is not True for e in (reference, candidate)):
        return {"passed": False, "level": "unverified", "reason": "Deterministic execution not evidenced"}
    baseline = validate_steps(reference["steps"])
    target = validate_steps(candidate["steps"])
    expected = precision.get("steps") or measurement_steps(spec)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Precision steps must be nonempty and unique")
    if any(step not in baseline or step not in target for step in expected):
        return {"passed": False, "level": "unverified", "reason": "Missing precision steps"}
    exact = precision["mode"] == "exact" or not numerical_change
    differences = []
    metrics = {}
    for key in ("loss", "grad_norm"):
        pairs = [(baseline[step][key], target[step][key]) for step in expected]
        if exact:
            differences += [
                {"step": step, "metric": key, "reference": a, "candidate": b}
                for step, (a, b) in zip(expected, pairs, strict=True)
                if struct.pack("!d", a) != struct.pack("!d", b)
            ]
        else:
            metrics[key] = _approximation([a for a, _ in pairs], [b for _, b in pairs])
    return {
        "passed": not differences if exact else all(item["passed"] for item in metrics.values()),
        "level": "exact_scalars" if exact else "tolerance_scalars",
        "differences": differences,
        "metrics": metrics,
        "note": "Scalar equality does not prove every tensor is bitwise equal",
    }


def repeat_stats(scores: list[float]) -> dict:
    mean = statistics.mean(scores)
    cv = statistics.stdev(scores) / mean if len(scores) > 1 else 0.0
    return {"mean": mean, "cv": cv, "repeats": len(scores)}


def minimum_detectable_effect(stats_a: dict, stats_b: dict, *, z: float = 2.0) -> float:
    """Relative MDE for the ratio of means via the delta method.

    MDE shrinks as repeats grow, so a noisy machine becomes judgeable by adding
    repeats instead of being permanently blocked by a fixed CV cap. ``z=2`` is a
    ~95% two-sided factor; it is an approximation, not an exact t-test.
    """
    na, nb = max(stats_a["repeats"], 1), max(stats_b["repeats"], 1)
    rel_var = stats_a["cv"] ** 2 / na + stats_b["cv"] ** 2 / nb
    return z * math.sqrt(rel_var)


def step_distribution(summaries: list[dict]) -> dict:
    """Pool per-step seconds across repeats for a distribution-level comparison."""
    values = [s["step_seconds_median"] for s in summaries if "step_seconds_median" in s]
    if not values:
        return {}
    pooled = {
        "median": statistics.median(values),
        "repeats": len(values),
    }
    if len(values) > 1:
        pooled["stdev"] = statistics.stdev(values)
    return pooled


def compare_groups(
    spec: dict,
    reference: list[dict],
    candidate: list[dict],
    *,
    stage: str = "legacy",
    reference_repeats: int | None = None,
    baseline_cv: float | None = None,
) -> dict:
    failed = [run for run in reference + candidate if run.get("status") == "precision_failed"]
    if failed:
        return {
            "accepted": False,
            "status": "precision_failed",
            "precision": [run.get("precision_check") for run in failed],
        }
    needed = required_repeats(spec, stage)
    reference_needed = reference_repeats if reference_repeats is not None else spec["measurement"]["repeats"]
    if len(reference) < reference_needed or len(candidate) < needed:
        return {"accepted": False, "status": "inconclusive", "reason": "Insufficient independent repeats"}
    try:
        for run in reference + candidate:
            if run["status"] != "completed" or run.get("kind") == "profile":
                raise ValueError("Only successful unprofiled trials are comparable")
            if run.get("pending_worker_identities"):
                raise ValueError("Worker completion remains unknown; reconcile the run before comparing")
            if run.get("profiled"):
                raise ValueError("Profiling runs cannot determine performance acceptance")
            check_effective(
                spec, run["config"], run["evidence"]["effective_config"], reference[0]["evidence"]["effective_config"]
            )
        env_fingerprints = {run["environment_fingerprint"] for run in reference + candidate}
        if len(env_fingerprints) != 1:
            raise ValueError("Hardware/software/measurement environment changed; establish another baseline")
        module_fingerprints = {fingerprint(runtime_modules(run["evidence"])) for run in reference + candidate}
        if len(module_fingerprints) != 1:
            raise ValueError("Imported runtime modules changed; rebaseline with the same runtime and capture")
        for name, group in (("reference", reference), ("candidate", candidate)):
            actual_configs = [
                {key: value for key, value in run["evidence"]["effective_config"].items() if key not in MANAGED_CONFIG}
                for run in group
            ]
            if len({fingerprint(value) for value in actual_configs}) != 1:
                raise ValueError(f"Effective configuration changed within {name} repeats")
            if len({fingerprint(run.get("run_spec")) for run in group}) != 1:
                raise ValueError(f"Run command/configuration/environment changed within {name} repeats")
            provenance = [run.get("provenance") for run in group]
            if any(
                not isinstance(value, dict) or not {"sha", "diff_sha256", "untracked"}.issubset(value)
                for value in provenance
            ):
                raise ValueError(f"Missing code provenance in {name} repeats")
            if len({fingerprint(value) for value in provenance}) != 1:
                raise ValueError(f"Code changed within {name} repeats; collect a stable repeat group")
        reference_summaries = [summarize(spec, run["evidence"]) for run in reference]
        candidate_summaries = [summarize(spec, run["evidence"]) for run in candidate]
        if spec["measurement"].get("metric") == "log_tps_mean":
            scopes = {
                (run["evidence"]["log_tps"]["rank"], run["evidence"]["log_tps"]["world_size"])
                for run in reference + candidate
            }
            if len(scopes) != 1:
                raise ValueError("Console TPS rank/world size changed")
        stats_a = repeat_stats([r["score"] for r in reference_summaries])
        stats_b = repeat_stats([r["score"] for r in candidate_summaries])
        max_cv = max(stats_a["cv"], stats_b["cv"])
        unstable = max_cv > spec["measurement"]["max_cv"]
        token_counts = {r["tokens"] for r in reference_summaries + candidate_summaries}
        if len(token_counts) != 1:
            raise ValueError("Measured effective token workload changed")
        sample_fingerprints = [run["evidence"].get("sample_fingerprints") for run in reference + candidate]
        if any(value is not None for value in sample_fingerprints) and any(
            value != sample_fingerprints[0] for value in sample_fingerprints
        ):
            raise ValueError("Observed training samples differ between experiments")
        schemas = {input_schema(run["evidence"]) for run in reference + candidate}
        if len(schemas) != 1:
            raise ValueError("Input fingerprint schema changed; rebaseline with the same capture")
        input_fingerprints = [run["evidence"].get("input_fingerprints") for run in reference + candidate]
        if any(value is not None for value in input_fingerprints) and any(
            value != input_fingerprints[0] for value in input_fingerprints
        ):
            raise ValueError("Observed inputs or microbatch layout differ between experiments")
        if spec["measurement"]["mode"] == "end_to_end":
            lifecycle_conditions = {
                (r["lifecycle"]["tokens"], r["lifecycle"]["cache_condition"])
                for r in reference_summaries + candidate_summaries
            }
            if len(lifecycle_conditions) != 1:
                raise ValueError("End-to-end workload or cold/warm cache conditions differ")
        checks = [
            precision_compare(
                spec,
                reference[0]["evidence"],
                run["evidence"],
                numerical_change=run.get("run_spec", {}).get("numerical_change", False),
            )
            for run in reference[1:] + candidate
        ]
        if any(not check["passed"] for check in checks):
            return {"accepted": False, "status": "precision_failed", "precision": checks}
        gain = stats_b["mean"] / stats_a["mean"] - 1
        if stage == "screen":
            noise = 2 * max(stats_a["cv"], baseline_cv if baseline_cv is not None else stats_a["cv"])
            threshold = max(spec["measurement"]["min_gain"], noise)
            screened = gain > threshold
            return {
                "accepted": False,
                "screened": screened,
                "status": "screened" if screened else "inconclusive",
                "measurement_stage": stage,
                "score_metric": candidate_summaries[0]["score_metric"],
                "reference": stats_a,
                "candidate": stats_b,
                "gain": gain,
                "threshold": threshold,
                "screening_noise_floor": noise,
                "candidate_variance_estimated": len(candidate) > 1,
                "repeats": {"reference": len(reference), "candidate": len(candidate)},
                "precision": checks,
                "final_end_to_end": False,
                "note": "Preliminary screening only; final integration requires a separate repeated group.",
            }
        # Adaptive, noise-aware gate: require the measured gain to clear both the
        # configured floor and the minimum effect the current repeat count can
        # resolve (MDE). High CV no longer hard-blocks; it enlarges the MDE and is
        # reported so the agent can add repeats / use paired runs instead of giving up.
        mde = minimum_detectable_effect(stats_a, stats_b)
        threshold = max(spec["measurement"]["min_gain"], mde)
        resolvable = gain > mde
        accepted = gain > threshold
        status = "accepted" if accepted else ("inconclusive" if resolvable else "unresolvable_noise")
        result = {
            "accepted": accepted,
            "measurement_stage": stage,
            "score_metric": candidate_summaries[0]["score_metric"],
            "status": status,
            "reference": stats_a,
            "candidate": stats_b,
            "gain": gain,
            "threshold": threshold,
            "min_detectable_effect": mde,
            "noise_floor_2cv": 2 * stats_a["cv"],
            "max_cv": max_cv,
            "unstable": unstable,
            "resolvable": resolvable,
            "repeats": {"reference": stats_a["repeats"], "candidate": stats_b["repeats"]},
            "reference_step_distribution": step_distribution(reference_summaries),
            "candidate_step_distribution": step_distribution(candidate_summaries),
            "precision": checks,
            "final_end_to_end": accepted and spec["measurement"]["mode"] == "end_to_end",
        }
        if not resolvable:
            result["reason"] = (
                f"Measured gain {gain:.2%} is below the minimum detectable effect {mde:.2%} at "
                f"{stats_a['repeats']}/{stats_b['repeats']} repeats (CV {max_cv:.2%}). "
                "Cannot resolve effects this small: add repeats, use paired/interleaved runs, "
                "re-baseline for drift, or target a larger-gain candidate."
            )
        elif unstable:
            result["note"] = (
                f"CV {max_cv:.2%} exceeds the advisory max_cv {spec['measurement']['max_cv']:.2%}; "
                "the MDE already accounts for this. Prefer paired/interleaved runs and drift control."
            )
        return result
    except (KeyError, ValueError, TypeError) as error:
        return {"accepted": False, "status": "unverified", "reason": str(error)}


def evidence_path(run_dir: Path, run_spec: dict) -> Path:
    """Keep every newly collected scalar artifact inside its exclusive run directory."""
    field = (
        "tensorboard_dir" if run_spec.get("tensorboard_dir") and not run_spec.get("metrics_file") else "metrics_file"
    )
    configured = run_spec.get(field) or "metrics.json"
    if not isinstance(configured, str) or not configured.strip():
        raise ValueError(f"{field} must be a nonempty path")
    root = run_dir.resolve()
    path = Path(configured.replace("{run_dir}", str(root)))
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(
            f"{field} must stay inside this run's unique output directory; use a relative path or {{run_dir}}"
        )
    return path


def load_evidence(run_dir: Path, run_spec: dict, spec: dict) -> dict:
    evidence: dict[str, Any]
    path = evidence_path(run_dir, run_spec)
    if run_spec.get("metrics_file"):
        evidence = read_json(path)
    elif run_spec.get("tensorboard_dir"):
        metadata = read_json(run_dir / "effective_config.json")
        evidence = {**metadata, "source": "tensorboard", "steps": read_tensorboard(path)}
    else:
        evidence = read_json(path)
    check_effective(spec, run_spec["config"], evidence["effective_config"])
    summarize(spec, evidence)
    return evidence
