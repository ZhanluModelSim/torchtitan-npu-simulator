# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Persistent, budgeted sessions with independent trial directories."""

from __future__ import annotations

import copy
import fcntl
import json
import math
import os
import re
import shlex
import signal
import subprocess
import time
from collections import Counter
from contextlib import contextmanager, suppress
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .contracts import (
    ID_PATTERN,
    check_effective,
    effective_budget,
    fingerprint,
    measurement_stage,
    normalize_spec,
    read_json,
    required_repeats,
    resolve_candidate,
    run_reason,
)
from .evidence import (
    compare_groups,
    evidence_path,
    input_schema,
    load_evidence,
    precision_compare,
    runtime_modules,
    summarize,
    validate_steps,
)
from .execution import _archive_code, _staging_root, fetch_remote, inspect_target, run_command, stage_remote, stop_owned

if TYPE_CHECKING:
    from collections.abc import Callable


def load_profile_analyzer() -> Callable[[Path], dict]:
    module_name = f"{__package__}.profiling"
    try:
        return import_module(module_name).analyze_profile
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        raise ValueError("Profiling requires the train-profile-analysis skill") from error


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


@contextmanager
def session_lock(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Session already has an active coordinator; use resume or stop") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def create_session(directory: Path, spec: dict) -> dict:
    if (directory / "session.json").exists():
        raise ValueError("Session exists; use resume instead of replacing its baseline")
    spec = normalize_spec(spec)
    repo = Path(spec["repo"])
    if directory.resolve().is_relative_to(repo):
        ignored = subprocess.run(
            ["git", "-C", str(repo), "check-ignore", "--quiet", str(directory.resolve())], check=False
        )
        if ignored.returncode != 0:
            raise ValueError("Session output must be outside the repository or in a Git-ignored directory")
    state = {
        "schema_version": 1,
        "spec": spec,
        "created_at": time.time(),
        "runs": [],
        "comparisons": [],
        "candidates": {},
    }
    write_json(directory / "session.json", state)
    return state


def read_session(directory: Path) -> dict:
    state = read_json(directory / "session.json")
    normalize_spec(state["spec"])
    effective_budget(state)
    return state


def persist(directory: Path, state: dict) -> None:
    write_json(directory / "session.json", state)


def substitutions(argv: list[str], *, run_dir: str, repo: str) -> list[str]:
    return [arg.replace("{run_dir}", run_dir).replace("{repo}", repo) for arg in argv]


def _git_output(repo: Path, *args: str) -> bytes:
    """Run a read-only git command in ``repo``; a failing git becomes a ValueError carrying its stderr."""
    try:
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode(errors="replace").strip()[:300]
        raise ValueError(
            f"git {' '.join(args)} failed in {repo}: {detail or f'exit code {error.returncode}'}"
        ) from error


def code_provenance(repo: Path) -> dict:
    def git(*args):
        return _git_output(repo, *args)

    untracked = git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
    paths = {}
    for name in untracked:
        path = repo / name
        if name and path.is_file() and not path.is_symlink() and path.stat().st_size < 10_000_000:
            paths[name] = fingerprint(path.read_bytes().hex())
    return {
        "sha": git("rev-parse", "HEAD").decode().strip(),
        "diff_sha256": fingerprint(git("diff", "HEAD", "--binary").hex()),
        "untracked": paths,
    }


def _environment(facts: dict, spec: dict) -> str:
    components = {}
    for key in ("software", "hardware", "runtime", "topology"):
        fact = facts.get(key, {})
        if fact.get("returncode") != 0:
            raise ValueError(f"Cannot establish {key} execution conditions")
        components[key] = json.loads(fact["stdout"])
    if spec["target"].get("require_npu"):
        accelerators = components["hardware"].get("accelerators", {})
        if any(str(device) not in accelerators for device in spec["target"].get("devices", [])):
            raise ValueError("Cannot establish selected NPU model and memory capacity")
    target = {key: spec["target"].get(key) for key in ("kind", "host", "container", "devices")}
    environment = facts.get("environment", {})
    if environment.get("returncode") != 0:
        raise ValueError("Cannot establish target process environment")
    ambient = json.loads(environment["stdout"])
    return fingerprint({**components, "target": target, "measurement": spec["measurement"], "ambient": ambient})


def bind_devices(target: dict, env: dict, argv: list[str]) -> dict:
    """Bind the actual launcher to the physical allocation that was inspected."""
    devices = target.get("devices")
    if not devices:
        return env
    result = dict(env)
    visible = ",".join(map(str, devices))
    actual = result.get("ASCEND_RT_VISIBLE_DEVICES", os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
    if actual is not None and actual != visible:
        raise ValueError("ASCEND_RT_VISIBLE_DEVICES differs from target.devices")
    result["ASCEND_RT_VISIBLE_DEVICES"] = visible
    for key in ("NGPU", "LOCAL_WORLD_SIZE", "WORLD_SIZE"):
        value = result.get(key, os.environ.get(key))
        if value is not None and value != str(len(devices)):
            raise ValueError(f"{key} differs from the single-node device allocation")
    result.setdefault("NGPU", str(len(devices)))
    for key in ("NNODES", "GROUP_WORLD_SIZE"):
        if result.get(key, os.environ.get(key, "1")) != "1":
            raise ValueError("Multi-node execution requires a dedicated allocation adapter")
    for index, arg in enumerate(argv):
        match = re.fullmatch(r"--(nproc[-_]per[-_]node|nnodes)(?:=(.*))?", arg)
        if match:
            value = match[2] if match[2] is not None else argv[index + 1] if index + 1 < len(argv) else ""
            expected = "1" if match[1] == "nnodes" else str(len(devices))
            if value != expected:
                raise ValueError(f"Launcher {match[1]} differs from the allocated single-node devices")
    return result


def remaining_budget(state: dict) -> float:
    remaining = effective_budget(state)["wall_seconds"] - (time.time() - state["created_at"])
    if remaining <= 0:
        raise ValueError("Session time budget exhausted")
    return remaining


def aggregate_capture(directory: Path, spec: dict, elapsed: float, *, expected_config: dict | None = None) -> None:
    files = sorted(directory.glob("metrics-rank*.json"))
    if not files:
        return
    ranks = [read_json(path) for path in files]
    module_fingerprints = {fingerprint(runtime_modules(rank)) for rank in ranks}
    if len(module_fingerprints) != 1:
        raise ValueError("Ranks imported different runtime modules")
    world_size = ranks[0]["world_size"]
    if len(ranks) != world_size or {rank["rank"] for rank in ranks} != set(range(world_size)):
        raise ValueError("Missing/duplicate rank evidence; rank0 alone cannot establish the critical path")
    for rank in ranks:
        if rank.get("workload") != spec["workload"] or rank.get("world_size") != world_size:
            raise ValueError("Rank workload differs from the session contract")
        check_effective(
            spec, expected_config or spec["baseline"]["config"], rank["effective_config"], ranks[0]["effective_config"]
        )
    rank_steps = [validate_steps(rank["steps"]) for rank in ranks]
    steps = set(rank_steps[0])
    if any(set(rows) != steps for rows in rank_steps):
        raise ValueError("Ranks have different optimizer-step coverage")
    combined = []
    for step in sorted(steps):
        rows = [rank[step] for rank in rank_steps]
        loss_rows = [row for row in rows if row.get("loss_valid", True)]
        if not loss_rows:
            raise ValueError("No rank supplied the final pipeline-stage loss")
        if len({row["loss"] for row in loss_rows}) > 1 or len({row["grad_norm"] for row in rows}) > 1:
            raise ValueError("Global loss/grad_norm disagree between reporting ranks")
        combined.append(
            {
                **loss_rows[0],
                "tokens": sum(row["tokens"] for row in rows),
                "seconds": max(row["seconds"] for row in rows),
                "memory_gib": max(row["memory_gib"] for row in rows),
            }
        )
    evidence = {
        "source": "full_precision_json",
        "workload": spec["workload"],
        "effective_config": ranks[0]["effective_config"],
        "compile_stable": all(rank.get("compile_stable") is True for rank in ranks),
        "deterministic": all(rank.get("deterministic") is True for rank in ranks),
        "steps": combined,
        "lifecycle": {
            "tokens": sum(row["tokens"] for row in combined),
            "seconds": elapsed,
            "checkpoint_complete": all(rank.get("checkpoint_complete") is True for rank in ranks),
            "cache_condition": spec.get("cache_condition"),
        },
        "initial_state": [rank.get("initial_state") for rank in ranks],
        "imported_runtime_modules": runtime_modules(ranks[0]),
        "compile_stability_scope": [rank.get("compile_stability_scope") for rank in ranks],
        "accounting": "Sum valid labels across ranks divided by non-data-parallel replication; max rank step time",
    }
    if spec["measurement"].get("metric") == "log_tps_mean":
        selected_rank = spec["measurement"]["log_tps_rank"]
        selected = next((rank for rank in ranks if rank["rank"] == selected_rank), None)
        if selected is None or not selected.get("console_tps"):
            raise ValueError("Selected rank has no console TPS; configure a rank that prints training steps")
        evidence["log_tps"] = {
            "source": "console",
            "rank": selected_rank,
            "world_size": world_size,
            "rows": selected["console_tps"],
        }

    def has_column(key: str) -> bool:
        for rows in rank_steps:
            for row in rows.values():
                if key in row:
                    return True
        return False

    if has_column("sample_hashes"):
        samples = {}
        for step in sorted(steps):
            counts = Counter()
            for rows in rank_steps:
                row = rows[step]
                if "sample_hashes" not in row or row.get("sample_replication", 0) <= 0:
                    raise ValueError("Incomplete sample identity accounting across ranks")
                for sample_hash in row["sample_hashes"]:
                    counts[sample_hash] += 1 / row["sample_replication"]
            if any(abs(count - round(count)) > 1e-8 for count in counts.values()):
                raise ValueError("Sample replication does not produce an integral global batch")
            samples[str(step)] = fingerprint(sorted((key, round(count)) for key, count in counts.items()))
        evidence["sample_fingerprints"] = samples
    if has_column("input_hashes"):
        schemas = {input_schema(rank) for rank in ranks}
        if len(schemas) != 1:
            raise ValueError("Ranks use different input fingerprint schemas")
        evidence["input_fingerprint_schema"] = schemas.pop()
        inputs = {}
        for step in sorted(steps):
            if any("input_hashes" not in rows[step] for rows in rank_steps):
                raise ValueError("Incomplete input identity accounting across ranks")
            inputs[str(step)] = fingerprint([rows[step]["input_hashes"] for rows in rank_steps])
        evidence["input_fingerprints"] = inputs
    write_json(directory / "metrics.json", evidence)


def _analyze_diagnostic(run: dict, directory: Path) -> dict:
    analysis = load_profile_analyzer()(directory)
    changes = run.get("diagnostic_config_changes", {})
    analysis["diagnostic_config_changes"] = changes
    if changes:
        analysis["limitations"].append(
            "Diagnostic config differs from training: "
            + ", ".join(sorted(changes))
            + ". A shorter training horizon may change the learning-rate schedule; "
            "this trace cannot prove equivalent training or performance acceptance."
        )
    return analysis


def _tracked_command(
    directory: Path,
    state: dict,
    run: dict,
    identity_name: str,
    argv: list[str],
    *,
    cwd: Path,
    env: dict,
    stdout: Path,
    timeout: float,
    target: dict,
    stderr: Path | None = None,
) -> dict:
    """Persist ownership uncertainty for preflight, training and auxiliary commands alike."""
    pending = run.setdefault("pending_worker_identities", [])
    if identity_name in pending:
        raise ValueError("Worker identity still needs reconciliation before reuse")
    pending.append(identity_name)
    persist(directory, state)
    identity_file = Path(run["artifact_dir"]) / identity_name
    result = run_command(
        argv,
        cwd=cwd,
        env=env,
        stdout=stdout,
        stderr=stderr,
        timeout=timeout,
        target=target,
        identity_file=identity_file,
    )
    run.setdefault("worker_results", {})[identity_name] = result
    unknown = (
        result.get("owned_worker_exit_confirmed") is False
        or result["status"] == "remote_failed"
        or (
            result["status"] == "blocked"
            and result.get("owned_worker_exit_confirmed") is not True
            and identity_file.is_file()
        )
    )
    if not unknown:
        pending.remove(identity_name)
    persist(directory, state)
    return result


def _pending_workers(run: dict) -> set[str]:
    pending = set(run.get("pending_worker_identities", []))
    artifact = run.get("artifact_dir")
    legacy_preflight = run.get("reason") == "Configuration resolution failed: remote_failed" or (
        run["status"] == "starting"
        and isinstance(artifact, str)
        and (Path(artifact) / "preflight-process.json").is_file()
    )
    if legacy_preflight and run.get("preflight_worker_reconciled_exited") is not True:
        pending.add("preflight-process.json")
    # Earlier sessions stored auxiliary failures only inside the validation result.
    for name in ("kernel_check", "convergence"):
        result = run.get(name, {})
        if result.get("owned_worker_exit_confirmed") is False or (
            result.get("status") == "remote_failed" and result.get("worker_reconciled_exited") is not True
        ):
            pending.add("auxiliary-process.json")
    return pending


def _unfinished_worker(run: dict) -> bool:
    """A lost transport is not evidence that the owned worker has exited."""
    return (
        bool(_pending_workers(run))
        or run.get("owned_worker_exit_confirmed") is False
        or run["status"] in ("starting", "running", "validating")
        or (run["status"] == "remote_failed" and run.get("worker_reconciled_exited") is not True)
    )


def _numerical_ancestry(state: dict, group: str) -> bool:
    """Whether a candidate or any proposal it builds on changed the numerical path."""
    seen: set[str] = set()
    while group != "baseline":
        if group in seen:
            raise ValueError("Candidate references form a cycle")
        seen.add(group)
        if any(
            run.get("run_spec", {}).get("numerical_change", False)
            for run in state["runs"]
            if run["group"] == group and run["kind"] == "trial"
        ):
            return True
        group = state["candidates"].get(group, {}).get("reference", "baseline")
    return False


def _precision_checks(
    spec: dict,
    evidence: dict,
    baseline: dict | None,
    parent: dict | None,
    *,
    numerical_change: bool,
    inherited: bool,
) -> dict:
    """Judge a run against the original baseline and, when it builds on one, against its parent.

    Against the baseline every numerical change the proposal inherits counts, so an inherited
    approximation is compared by tolerance. The increment is compared with its own change only.
    """
    checks: dict[str, Any] = {"precision_failed": False}
    if baseline is not None:
        checks["precision_check"] = precision_compare(
            spec, baseline, evidence, numerical_change=numerical_change or inherited
        )
        checks["precision_failed"] = not checks["precision_check"]["passed"]
    if parent is not None:
        checks["increment_precision_check"] = precision_compare(
            spec, parent, evidence, numerical_change=numerical_change
        )
        checks["precision_failed"] = checks["precision_failed"] or not checks["increment_precision_check"]["passed"]
    return checks


def _workers_without_identity(run: dict) -> list[int]:
    """Find live workers of a local run by the output directory carried in their environment.

    A worker's identity file is written after its launch. When the coordinator exits in
    between, the file is missing while the worker may still be running.
    """
    output = run.get("execution_env", {}).get("TUNER_RUN_DIR") or run["artifact_dir"]
    marker = f"TUNER_RUN_DIR={output}".encode()
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            if marker not in (entry / "environ").read_bytes().split(b"\0"):
                continue
            if (entry / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z":
                found.append(int(entry.name))
        except (OSError, ValueError, IndexError):
            continue
    return found


def _unidentified_worker_alive(run: dict) -> bool | None:
    """Whether a worker without an identity file is alive; ``None`` when this cannot be told.

    A remote identity file is written before the launch, so a missing one means no launch.
    """
    if run.get("target", {}).get("kind") == "ssh":
        return False
    if not Path("/proc").is_dir():
        return None
    if not _workers_without_identity(run):
        # A worker between fork and exec does not expose its environment yet.
        time.sleep(0.5)
    return bool(_workers_without_identity(run))


def _stop_unidentified_workers(run: dict) -> list[int]:
    pids = _workers_without_identity(run)
    for pid in pids:
        with suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and _workers_without_identity(run):
        time.sleep(0.1)
    for pid in _workers_without_identity(run):
        with suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
    return pids


def extend_budget(directory: Path, *, wall_seconds: float | None, max_trials: int | None, reason: str) -> dict:
    """Record an explicit increase between experiments; never alter precision gates."""
    if wall_seconds is None and max_trials is None:
        raise ValueError("Specify wall_seconds or max_trials")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Budget extension requires a reason")
    with session_lock(directory):
        state = read_session(directory)
        if any(_unfinished_worker(run) for run in state["runs"]):
            raise ValueError("Reconcile unfinished workers before extending the budget")
        previous = effective_budget(state)
        proposed = {**previous}
        if wall_seconds is not None:
            proposed["wall_seconds"] = wall_seconds
        if max_trials is not None:
            proposed["max_trials"] = max_trials
        if proposed == previous:
            raise ValueError("Budget extension must increase resources")
        extension = {"time": time.time(), "reason": reason.strip(), "previous": previous, "budget": proposed}
        state.setdefault("budget_extensions", []).append(extension)
        effective_budget(state)
        persist(directory, state)
        return {"session": str(directory), "extension": extension, "original_spec_preserved": True}


def accepted_candidates(state: dict, *, include_screened: bool = False) -> set[str]:
    """Use each proposal's declared reference, not its last arbitrary comparison."""
    latest = {}
    for comparison in state["comparisons"]:
        candidate = comparison["candidate"]
        reference = state["candidates"].get(candidate, {}).get("reference", "baseline")
        if comparison["reference"] == reference:
            latest[candidate] = comparison
    return {
        name
        for name, comparison in latest.items()
        if comparison["result"].get("accepted") or (include_screened and comparison["result"].get("screened"))
    }


def run_trials(directory: Path, *, kind: str, candidate: dict | None = None, max_new_runs: int | None = None) -> dict:
    if kind == "profile":
        load_profile_analyzer()
    if max_new_runs is not None and (type(max_new_runs) is not int or max_new_runs <= 0):
        raise ValueError("max_new_runs must be a positive integer")
    with session_lock(directory):
        state = read_session(directory)
        spec = state["spec"]
        if (directory / "cancelled").exists():
            raise ValueError("Session is stopped; use resume to reconcile and explicitly continue it")
        if any(_unfinished_worker(run) for run in state["runs"]):
            raise ValueError("Session contains an unfinished run; use resume before starting another")
        group = candidate["id"] if candidate else "baseline"
        accepted: set[str] = set()
        if candidate:
            if "trial_repeats" in spec["measurement"]:
                baseline = [
                    run
                    for run in state["runs"]
                    if run["group"] == "baseline"
                    and run["kind"] == "baseline"
                    and run["status"] in ("completed", "precision_failed")
                ]
                if "reference" not in compare_groups(spec, baseline, baseline, stage="baseline"):
                    raise ValueError("Trials require a complete valid baseline repeat group")
            existing = state["candidates"].get(group)
            if existing is not None and existing != candidate:
                raise ValueError("Candidate ID is immutable; use a new ID for revised or combined proposals")
            accepted = accepted_candidates(state, include_screened=True)
            if set(candidate.get("dependencies", [])) - accepted:
                raise ValueError("Candidate dependencies have not passed screening or acceptance")
            if set(candidate.get("conflicts", [])) & set(candidate.get("dependencies", [])):
                raise ValueError("Candidate contains mutually exclusive dependencies")
            state["candidates"][group] = candidate
        parent = None
        matching: list[dict] = []
        reference = candidate.get("reference", "baseline") if candidate else "baseline"
        if reference != "baseline":
            matching = [
                run
                for run in state["runs"]
                if run["group"] == reference and run["kind"] == "trial" and run["status"] == "completed"
            ]
            accepted_reference = reference in accepted
            if not matching or not accepted_reference:
                raise ValueError("Candidate reference group must have passed screening or acceptance")
            parent = matching[-1]["run_spec"]
        run_spec = resolve_candidate(spec, candidate, parent)
        source_path = run_spec.get("source_repo", spec["repo"])
        if not isinstance(source_path, str):
            raise ValueError("Run source_repo must be a local path")
        source_repo = Path(source_path)
        diagnostic_changes = {}
        if kind == "profile":
            run_spec = copy.deepcopy(run_spec)
            profile = spec.get("profile")
            if not profile or not profile.get("argv"):
                raise ValueError(
                    "Profile execution requires spec.profile.argv with the native profiler window and ranks"
                )
            baseline_argv = spec["baseline"]["argv"]
            baseline_len = len(baseline_argv)
            if profile["argv"][:baseline_len] == baseline_argv:
                # Keep candidate CLI changes when the profile command adds only diagnostics.
                run_spec["argv"] = run_spec["argv"] + profile["argv"][baseline_len:]
            else:
                run_spec["argv"] = profile["argv"]
            diagnostic_changes = {
                key: {"training": run_spec["config"].get(key), "diagnostic": value}
                for key, value in profile.get("config", {}).items()
                if not key.startswith("profiler.") and run_spec["config"].get(key) != value
            }
            run_spec["config"].update(profile.get("config", {}))
            run_spec["env"] = {**run_spec.get("env", {}), **profile.get("env", {})}
        stage = measurement_stage(spec, candidate)
        planned_repeats = 1 if kind == "profile" else required_repeats(spec, stage)
        repetitions = planned_repeats
        completed = [
            run
            for run in state["runs"]
            if run["group"] == group and run["kind"] == kind and run["status"] == "completed"
        ]
        repetitions -= len(completed) if kind != "profile" else 0
        if max_new_runs is not None:
            repetitions = min(repetitions, max_new_runs)
        started: list[dict] = []
        for _ in range(max(repetitions, 0)):
            budget = effective_budget(state)
            remaining = budget["wall_seconds"] - (time.time() - state["created_at"])
            if len(state["runs"]) >= budget["max_trials"] or remaining <= 0:
                state["deferred"] = {"group": group, "reason": "Trial count or session time budget exhausted"}
                break
            run_id = f"{group}-{len(state['runs']) + 1:04d}"
            artifact_dir = directory.resolve() / "runs" / run_id
            artifact_dir.mkdir(parents=True, exist_ok=False)
            run: dict[str, Any] = {
                "id": run_id,
                "group": group,
                "kind": kind,
                "measurement_stage": stage,
                "status": "starting",
                "phase": "inspecting_environment",
                "profiled": kind == "profile",
                "run_spec": run_spec,
                "config": run_spec["config"],
                "artifact_dir": str(artifact_dir),
                "started_at": time.time(),
            }
            state["runs"].append(run)
            started.append(run)
            if kind == "profile":
                run["diagnostic_config_changes"] = diagnostic_changes
            persist(directory, state)
            try:
                if kind != "profile":
                    evidence_path(artifact_dir, run_spec)
                inspection_timeout = spec["target"].get("inspection_timeout_seconds", 60)
                facts = inspect_target(
                    spec["target"], source_repo, timeout=min(inspection_timeout, remaining_budget(state))
                )
                write_json(artifact_dir / "environment.json", facts)
                run["environment_fingerprint"] = _environment(facts, spec)
                run["provenance"] = code_provenance(source_repo)
                patch = _git_output(source_repo, "diff", "HEAD", "--binary")
                (artifact_dir / "source.patch").write_bytes(patch)
                (artifact_dir / "source.tar.gz").write_bytes(_archive_code(source_repo))
                target = copy.deepcopy(spec["target"])
                command_repo, command_output = str(source_repo), str(artifact_dir)
                if target["kind"] == "ssh":
                    seeds = [
                        previous
                        for previous in state["runs"]
                        if previous is not run
                        and previous.get("provenance") == run["provenance"]
                        and (
                            previous.get("target", {}).get("staged_path")
                            or (
                                previous.get("status") == "unverified"
                                and "staging" in str(previous.get("reason", "")).lower()
                            )
                        )
                    ]
                    seed_path = (
                        seeds[-1].get("target", {}).get("staged_path")
                        or str(_staging_root(target) / spec["session_id"] / seeds[-1]["id"])
                        if seeds
                        else None
                    )
                    run["staging_seed_checked"] = seed_path
                    run["target"] = {
                        **target,
                        "staged_path": str(_staging_root(target) / spec["session_id"] / run_id),
                    }
                    run["phase"] = "staging_source"
                    persist(directory, state)
                    target["staged_path"] = stage_remote(
                        target,
                        source_repo,
                        spec["session_id"],
                        run_id,
                        timeout=min(target.get("staging_timeout_seconds", 300), remaining_budget(state)),
                        seed_path=seed_path,
                    )
                    command_repo = target["staged_path"]
                    command_output = command_repo + "/.tuner-output"
                contract = {"spec": spec, "run": run_spec}
                write_json(artifact_dir / "contract.json", contract)
                env = {
                    key: value.replace("{run_dir}", command_output).replace("{repo}", command_repo)
                    for key, value in run_spec.get("env", {}).items()
                }
                env["TUNER_RUN_DIR"] = command_output
                env["TUNER_CANCEL_FILE"] = str(directory.resolve() / "cancelled")
                if env.get("TRAIN_FILE") == "tuner.training_entry":
                    log_dir = Path(env.get("PET_LOG_DIR", "torchrun"))
                    if not log_dir.is_absolute():
                        log_dir = Path(command_output) / log_dir
                    log_dir = Path(os.path.normpath(log_dir))
                    if not log_dir.is_relative_to(command_output):
                        raise ValueError("PET_LOG_DIR must stay inside the current run output directory")
                    env["PET_LOG_DIR"] = str(log_dir)
                if target["kind"] == "local":
                    env["TUNER_CONTRACT"] = str(artifact_dir / "contract.json")
                else:
                    # Contract travels through an environment value, avoiding writes to the original checkout.
                    env["TUNER_CONTRACT_JSON"] = json.dumps(contract)
                argv = substitutions(run_spec["argv"], run_dir=command_output, repo=command_repo)
                env = bind_devices(target, env, argv)
                if run_spec.get("config_command"):
                    preflight = _tracked_command(
                        directory,
                        state,
                        run,
                        "preflight-process.json",
                        substitutions(run_spec["config_command"], run_dir=command_output, repo=command_repo),
                        cwd=Path(command_repo),
                        env=env,
                        stdout=artifact_dir / "resolved.log",
                        stderr=artifact_dir / "resolved.stderr.log",
                        timeout=min(60, remaining_budget(state), spec["budget"]["trial_seconds"]),
                        target=target,
                    )
                    if preflight["status"] != "completed":
                        raise ValueError(f"Configuration resolution failed: {preflight['status']}")
                    actual = read_json(artifact_dir / "resolved.log")
                    config = run_spec["config"]
                    parsed_expected = {key: config[key] for key in config if not key.startswith("runtime_types.")}
                    check_effective(spec, parsed_expected, actual)
                run.update(status="running", phase="training", argv=argv, target=target, execution_env=env)
                persist(directory, state)
                remaining = effective_budget(state)["wall_seconds"] - (time.time() - state["created_at"])
                if remaining <= 0:
                    raise ValueError("Session budget exhausted during environment preparation")
                if (directory / "cancelled").exists():
                    raise ValueError("Session was stopped before launch")
                result = _tracked_command(
                    directory,
                    state,
                    run,
                    "process.json",
                    argv,
                    cwd=Path(command_repo),
                    env=env,
                    stdout=artifact_dir / "stdout.log",
                    timeout=min(remaining, spec["budget"]["trial_seconds"]),
                    target=target,
                )
                run.update(result)
                completed_execution = result["status"] == "completed"
                run["execution_status"] = result.get("execution_status", result["status"])
                run["phase"] = "collecting_artifacts" if target["kind"] == "ssh" else "validating_evidence"
                if completed_execution:
                    run["status"] = "validating"
                persist(directory, state)
                if target["kind"] == "ssh":
                    try:
                        fetch_remote(
                            target,
                            command_output,
                            artifact_dir,
                            timeout=min(
                                target.get("artifact_timeout_seconds", 600 if kind == "profile" else 120),
                                remaining_budget(state),
                            ),
                        )
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                        run["artifact_fetch_error"] = str(error)
                        if completed_execution:
                            raise
                if completed_execution:
                    run["phase"] = "analyzing_profile" if kind == "profile" else "validating_evidence"
                    persist(directory, state)
                    run["status"] = "completed"
                    if kind == "profile":
                        run["profile_analysis"] = _analyze_diagnostic(run, artifact_dir)
                        write_json(artifact_dir / "profile_analysis.json", run["profile_analysis"])
                        if run["profile_analysis"]["status"] == "unavailable":
                            # Same acceptance as collect: a profile without usable artifacts did not complete.
                            raise ValueError("No usable profiler artifacts were collected")
                    else:
                        aggregate_capture(
                            artifact_dir, spec, run["elapsed_seconds"], expected_config=run_spec["config"]
                        )
                        run["evidence"] = load_evidence(artifact_dir, run_spec, spec)
                        references = [
                            previous
                            for previous in state["runs"]
                            if previous is not run
                            and previous["group"] == "baseline"
                            and previous["kind"] == "baseline"
                            and previous["status"] == "completed"
                        ]
                        if references:
                            reference_evidence = references[0]["evidence"]
                            check_effective(
                                spec,
                                run_spec["config"],
                                run["evidence"]["effective_config"],
                                reference_evidence["effective_config"],
                            )
                            if input_schema(run["evidence"]) != input_schema(reference_evidence):
                                raise ValueError("Input fingerprint schema changed; rebaseline with the same capture")
                            if runtime_modules(run["evidence"]) != runtime_modules(reference_evidence):
                                raise ValueError("Imported runtime modules changed; rebaseline with the same capture")
                            for key in ("sample_fingerprints", "input_fingerprints"):
                                if run["evidence"].get(key) != reference_evidence.get(key):
                                    raise ValueError(f"Observed {key} differ from original baseline")
                        if references or parent is not None:
                            run.update(
                                _precision_checks(
                                    spec,
                                    run["evidence"],
                                    references[0]["evidence"] if references else None,
                                    matching[-1].get("evidence") if parent is not None else None,
                                    numerical_change=run_spec.get("numerical_change", False),
                                    inherited=_numerical_ancestry(state, reference),
                                )
                            )
                            if run["precision_failed"]:
                                run.update(
                                    status="precision_failed",
                                    reason="Precision contract failed; remaining repeats stopped",
                                )
                    if target["kind"] == "local":
                        run["provenance_after"] = code_provenance(source_repo)
                        run["source_stable"] = run["provenance_after"] == run["provenance"]
                        if not run["source_stable"]:
                            raise ValueError("Local source changed during execution; collect a new unchanged run")
            except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
                run.update(status="unverified", reason=str(error))
            except BaseException:
                for name in ("process.json", "preflight-process.json", "auxiliary-process.json"):
                    stop_owned(artifact_dir / name)
                run.update(status="interrupted", reason="Coordinator interrupted")
                persist(directory, state)
                raise
            run["finished_at"] = time.time()
            run["phase"] = "finished"
            persist(directory, state)
            if run["status"] != "completed":
                break
        if kind == "profile":
            # Each profile call launches one new diagnosis; earlier ones do not stand in for it.
            complete = any(run["status"] == "completed" for run in started)
        else:
            complete = (
                sum(
                    run["status"] == "completed" and run["kind"] == kind and run["group"] == group
                    for run in state["runs"]
                )
                >= planned_repeats
            )
        return {
            "session": str(directory),
            "group": group,
            "runs": [
                {**{key: run.get(key) for key in ("id", "status", "artifact_dir")}, "reason": run_reason(run)}
                for run in state["runs"]
                if run["group"] == group
            ],
            "complete": complete,
            "profile_run": started[0]["id"] if kind == "profile" and started else None,
            "measurement_stage": stage,
            "planned_repeats": planned_repeats,
            "deferred": state.get("deferred"),
        }


def compare_session(directory: Path, candidate: str, reference: str = "baseline") -> dict:
    with session_lock(directory):
        state = read_session(directory)
        if candidate == reference:
            raise ValueError("A candidate cannot be compared with itself")
        if any(not ID_PATTERN.fullmatch(group) for group in (candidate, reference)):
            raise ValueError("Comparison requires filesystem-safe group IDs")
        if any(not any(run["group"] == group for run in state["runs"]) for group in (candidate, reference)):
            raise ValueError("Comparison group does not exist")
        groups = {
            group: [
                run
                for run in state["runs"]
                if run["group"] == group
                and run["kind"] != "profile"
                and run["status"] in ("completed", "precision_failed")
            ]
            for group in (reference, candidate)
        }
        spec = state["spec"]
        proposal = state["candidates"].get(candidate)
        stage = measurement_stage(spec, proposal)
        if stage == "final" and reference != "baseline":
            raise ValueError("Final acceptance must compare the integrated combination with baseline")
        reference_stage = measurement_stage(spec, state["candidates"].get(reference))
        baseline_cv = None
        if stage == "screen":
            baseline = [
                run
                for run in state["runs"]
                if run["group"] == "baseline"
                and run["kind"] == "baseline"
                and run["status"] in ("completed", "precision_failed")
            ]
            baseline_check = compare_groups(spec, baseline, baseline, stage="baseline")
            if "reference" not in baseline_check:
                raise ValueError("Screening requires a complete valid baseline repeat group")
            baseline_cv = baseline_check["reference"]["cv"]
        candidate_runs = groups[candidate]
        if reference == "baseline" and _numerical_ancestry(state, candidate):
            # Against the original baseline the inherited numerical path is judged by tolerance.
            candidate_runs = []
            for run in groups[candidate]:
                run_spec = {**run.get("run_spec", {}), "numerical_change": True}
                candidate_runs.append({**run, "run_spec": run_spec})
        result = compare_groups(
            spec,
            groups[reference],
            candidate_runs,
            stage=stage,
            reference_repeats=required_repeats(spec, reference_stage),
            baseline_cv=baseline_cv,
        )
        comparison = {"candidate": candidate, "reference": reference, "result": result, "created_at": time.time()}
        state["comparisons"].append(comparison)
        persist(directory, state)
        write_json(directory / "comparisons" / f"{candidate}-vs-{reference}.json", comparison)
        return comparison


def collect_profile(directory: Path, run_id: str, *, timeout: float = 600, local_only: bool = False) -> dict:
    """Recover diagnostics from a successfully exited profiler run without relaunching it."""
    from .execution import identity_alive

    load_profile_analyzer()
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Artifact timeout must be finite and positive")
    with session_lock(directory):
        state = read_session(directory)
        matching = [run for run in state["runs"] if run["id"] == run_id]
        if len(matching) != 1:
            raise ValueError("Collection requires one existing run ID")
        run = matching[0]
        if run["kind"] != "profile" or run.get("returncode") != 0:
            raise ValueError("Collection requires a successful profiler process exit")
        if run["status"] not in ("unverified", "completed"):
            raise ValueError("Profiler run has not reached a collectable state")
        artifact_dir = Path(run["artifact_dir"])
        if identity_alive(artifact_dir / "process.json", timeout=min(timeout, 60)):
            raise ValueError("Profiler worker is still alive; refusing concurrent artifact collection")
        original_status = run["status"]
        original_reason = run.get("reason")
        if not local_only and run["target"]["kind"] == "ssh":
            fetch_remote(run["target"], run["target"]["staged_path"] + "/.tuner-output", artifact_dir, timeout=timeout)
        analysis = _analyze_diagnostic(run, artifact_dir)
        if analysis["status"] == "unavailable":
            raise ValueError("No usable profiler artifacts were collected")
        write_json(artifact_dir / "profile_analysis.json", analysis)
        run["profile_analysis"] = analysis
        run.setdefault("artifact_recoveries", []).append(
            {
                "at": time.time(),
                "previous_status": original_status,
                "previous_reason": original_reason,
                "local_only": local_only,
            }
        )
        run.update(status="completed", phase="finished")
        run.pop("reason", None)
        persist(directory, state)
        return {
            "run": run_id,
            "status": "completed",
            "analysis_status": analysis["status"],
            "artifact_dir": str(artifact_dir),
            "training_relaunched": False,
        }


def resume_session(directory: Path) -> dict:
    from .execution import identity_alive

    with session_lock(directory):
        state = read_session(directory)
        for run in state["runs"]:
            if "auxiliary-process.json" not in run.get("worker_results", {}) and any(
                run.get(key, {}).get("status") == "remote_failed"
                and run.get(key, {}).get("worker_reconciled_exited") is not True
                for key in ("kernel_check", "convergence")
            ):
                raise ValueError(
                    "Historical auxiliary failure lacks an attributable identity; the shared identity file may "
                    "belong to another validation command. Manual reconciliation required"
                )
            for name in _pending_workers(run):
                if name not in ("process.json", "preflight-process.json", "auxiliary-process.json"):
                    raise ValueError("Invalid worker identity name in session")
                identity_file = Path(run["artifact_dir"]) / name
                result = run.get("worker_results", {}).get(name, {})
                if not identity_file.is_file() and (
                    result.get("status") == "remote_failed"
                    or (
                        name == "preflight-process.json"
                        and run.get("reason") == "Configuration resolution failed: remote_failed"
                    )
                    or (
                        name == "auxiliary-process.json"
                        and any(
                            run.get(key, {}).get("status") == "remote_failed" for key in ("kernel_check", "convergence")
                        )
                    )
                ):
                    raise ValueError("Remote failure without worker identity; manual reconciliation required")
                # A missing identity file shows neither that the worker never started nor that
                # it has exited; keep the run unfinished until one of them is known.
                alive = identity_alive(identity_file) if identity_file.is_file() else _unidentified_worker_alive(run)
                if alive is False and name in run.get("pending_worker_identities", []):
                    run["pending_worker_identities"].remove(name)
                if name == "preflight-process.json" and alive is not None:
                    run["preflight_worker_reconciled_exited"] = not alive
                if name == "auxiliary-process.json" and alive is not None:
                    for key in ("kernel_check", "convergence"):
                        result = run.get(key, {})
                        if result.get("owned_worker_exit_confirmed") is False:
                            result["owned_worker_exit_confirmed"] = not alive
                        if result.get("status") == "remote_failed":
                            result["worker_reconciled_exited"] = not alive
                run["worker_reconciled_at"] = time.time()
                if alive is not False:
                    run["reason"] = (
                        "Owned worker is alive without a recorded identity; stop it or wait and resume again"
                        if alive
                        else "Worker state unknown: no identity was recorded and the process table "
                        "cannot be read; reconcile manually"
                    )
            if _unfinished_worker(run):
                if _pending_workers(run):
                    continue
                collecting = run.get("phase") in (
                    "collecting_artifacts",
                    "analyzing_profile",
                    "validating_evidence",
                )
                identity_name = (
                    "auxiliary-process.json" if run["status"] == "validating" and not collecting else "process.json"
                )
                identity_file = Path(run["artifact_dir"]) / identity_name
                if run["status"] == "remote_failed" and not identity_file.is_file():
                    raise ValueError("Remote failure without worker identity; manual reconciliation required")
                alive = identity_alive(identity_file)
                if run.get("owned_worker_exit_confirmed") is False:
                    run["owned_worker_exit_confirmed"] = not alive
                    run["worker_reconciled_at"] = time.time()
                elif run["status"] == "remote_failed":
                    run["worker_reconciled_exited"] = not alive
                    run["worker_reconciled_at"] = time.time()
                    run["reason"] = (
                        "Owned worker is still alive after remote failure; stop it or wait and resume again"
                        if alive
                        else "Owned worker has exited after remote failure; training completion remains unverified"
                    )
                elif not alive:
                    if collecting and run.get("returncode") == 0 and run.get("owned_worker_exit_confirmed") is True:
                        run.update(
                            status="unverified",
                            reason=(
                                "Execution exited successfully; artifact collection or evidence validation incomplete"
                            ),
                        )
                    else:
                        run.update(
                            status="interrupted", reason="No owned live process; completion cannot be reconstructed"
                        )
        persist(directory, state)
        if not any(_unfinished_worker(run) for run in state["runs"]):
            (directory / "cancelled").unlink(missing_ok=True)
        return {
            "runs": [{key: run.get(key) for key in ("id", "group", "status", "reason")} for run in state["runs"]],
            "remaining_seconds": max(0, effective_budget(state)["wall_seconds"] - (time.time() - state["created_at"])),
            "note": "Resume reconciles state without restarting a trial; use trial to continue an immutable candidate",
        }


def stop_session(directory: Path) -> dict:
    state = read_session(directory)
    (directory / "cancelled").touch()
    stopped = {}
    for run in state["runs"]:
        if _unfinished_worker(run):
            artifact = Path(run["artifact_dir"])
            names = ("process.json", "preflight-process.json", "auxiliary-process.json")
            results = {name: stop_owned(artifact / name) for name in names}
            if any(result.get("status") == "not_running" for result in results.values()) and _unidentified_worker_alive(
                run
            ):
                # A worker launched before its identity was recorded is stopped by its run directory.
                results["unidentified_workers"] = {"status": "stopped", "pids": _stop_unidentified_workers(run)}
            stopped[run["id"]] = results
    return {"session": str(directory), "stopped": stopped}


def report_session(directory: Path) -> dict:
    state = read_session(directory)
    spec = state["spec"]
    comparisons = {}
    for comparison in state["comparisons"]:
        comparisons[(comparison["candidate"], comparison["reference"])] = comparison
    accepted = accepted_candidates(state)
    final = [
        c
        for c in comparisons.values()
        if c["candidate"] in accepted and c["reference"] == "baseline" and c["result"].get("final_end_to_end")
    ]
    best = max(final, key=lambda c: c["result"]["gain"], default=None)
    steady = [
        c
        for c in comparisons.values()
        if c["candidate"] in accepted
        and c["reference"] == "baseline"
        and c["result"].get("accepted")
        and spec["measurement"]["mode"] == "steady"
    ]
    best_steady = max(steady, key=lambda c: c["result"]["gain"], default=None)
    lines = [
        "# 模型训练性能调优报告",
        "",
        f"Session：`{spec['session_id']}`",
        "",
        f"最终端到端结果：{'已验证' if best else '未验证'}。",
        f"最终稳态结果：{'已验证' if best_steady else '未验证'}；screened 仅代表初筛通过。",
        "",
        "| 候选 | 参考 | 判定 | 收益 | 证据 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for comparison in comparisons.values():
        result = comparison["result"]
        gain = f"{result['gain']:.2%}" if "gain" in result else "未验证"
        lines.append(
            f"| {comparison['candidate']} | {comparison['reference']} | {result['status']} | {gain} | "
            f"comparisons/{comparison['candidate']}-vs-{comparison['reference']}.json |"
        )
    lines += ["", "## 测量与精度", ""]
    if spec["precision"]["mode"] == "exact":
        precision_rule = "所有候选与参考逐位一致。"
    else:
        precision_rule = "不改变数值的候选与参考逐位一致，改变数值路径的候选满足数值近似阈值。"
    lines += [
        f"测量模式：`{spec['measurement']['mode']}`；精度判定：按仓内精度对齐指南，{precision_rule}",
        f"稳态指标：`{spec['measurement'].get('metric', 'effective_tokens_per_second')}`；"
        f"打屏 rank：{spec['measurement'].get('log_tps_rank', '不适用')}。",
        f"预热 {spec['measurement']['warmup_steps']} step，测量 {spec['measurement']['measure_steps']} step，"
        f"基线 {spec['measurement']['repeats']} 次，"
        f"中间候选 {required_repeats(spec, 'screen')} 次，最终集成 {required_repeats(spec, 'final')} 次。",
        "",
        "| 候选/参考 | 平均性能得分 | CV | 重复数 | 判定阈值 | 精度等级 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for comparison in comparisons.values():
        result = comparison["result"]
        levels = sorted({check.get("level", "unverified") for check in result.get("precision", [])})
        threshold = f"{result['threshold']:.2%}" if "threshold" in result else "未验证"
        for name, key in ((comparison["reference"], "reference"), (comparison["candidate"], "candidate")):
            stats = result.get(key)
            if stats:
                cv = f"{stats['cv']:.2%}" if stats["repeats"] > 1 else "未估计（单次）"
                lines.append(
                    f"| {name} | {stats['mean']:.3f} | {cv} | {stats['repeats']} | "
                    f"{threshold} | {', '.join(levels) or '未验证'} |"
                )
    lines += [
        "",
        "## 实验记录",
        "",
        "| 运行 | 状态 | 打屏平均 tps | 有效 token/s（辅助） | 峰值保留内存 GiB "
        "| 生命周期秒 | checkpoint | 原因/产物 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in state["runs"]:
        summary = {}
        if run.get("evidence"):
            with suppress(ValueError, KeyError, TypeError):
                summary = summarize(spec, run["evidence"])
        tps = f"{summary['steady_tokens_per_second']:.3f}" if summary else "未验证"
        logged_tps = f"{summary['log_tps_mean']:.3f}" if summary.get("log_tps_mean") is not None else "未采集"
        has_memory = any("memory_gib" in row for row in run.get("evidence", {}).get("steps", []))
        memory = f"{summary['memory_gib_peak']:.3f}" if summary and has_memory else "未采集"
        lifecycle = summary.get("lifecycle", {})
        seconds = f"{lifecycle['seconds']:.3f}" if "seconds" in lifecycle else "未采集"
        saved = str(lifecycle.get("checkpoint_complete", "未验证"))
        lines.append(
            f"| {run['id']} | {run['status']} | {logged_tps} | {tps} | {memory} | {seconds} | {saved} | "
            f"{run_reason(run) or ''} [证据](runs/{run['id']}/) |"
        )
    lines += ["", "## 逐轮假设与决策", ""]
    for name, proposal in state["candidates"].items():
        lines += [
            f"### {name}",
            "",
            str(proposal.get("hypothesis", "未提供")),
            "",
            f"证据：{', '.join(proposal.get('evidence', []))}。",
            f"依赖：{proposal.get('dependencies', [])}；互斥：{proposal.get('conflicts', [])}。",
            "",
        ]
    if state.get("deferred"):
        lines += [f"延后范围：`{json.dumps(state['deferred'], ensure_ascii=False)}`。", ""]
    if state.get("budget_extensions"):
        lines += [
            "## 资源预算调整",
            "",
            f"原始预算：`{json.dumps(spec['budget'], ensure_ascii=False)}`。",
            f"当前预算：`{json.dumps(effective_budget(state), ensure_ascii=False)}`。",
            "",
        ]
        for extension in state["budget_extensions"]:
            lines.append(f"- 时间 `{extension['time']}`：{extension['reason']}。")
    lines += [
        "",
        "## 训练配置与约束",
        "",
        "```json",
        json.dumps(spec["workload"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## 复现与回退",
        "",
        "每次运行的 command、配置、代码 SHA、补丁摘要和环境保存在 session.json 与 runs/ 下。",
        "source.patch 与 source.tar.gz 保存该次源码；归档排除权重、日志、常见凭据和忽略文件。",
        "按 task.json 准备数据、权重和运行环境。先将源码解包到独立目录并核对 environment.json，再使用记录的配置运行。",
        "候选使用独立输出目录；撤销候选本地补丁或恢复已记录基线配置后重新建立基线。",
        "远程目录独立部署，原始 checkout 保持只读；清理前保留必要证据。",
        "",
        "## 验证范围",
        "",
        "稳态筛选不代表端到端收益；scalar equality 不代表所有 Tensor bitwise 相等。",
        "未完成的 kernel、收敛、checkpoint resume 和消融验证不能计为通过。",
        "当前结果只适用于记录的设备、版本、真实 routing、训练数据与 cache 条件。",
        "内置编译稳定性只观察 Dynamo unique_graphs；外部 kernel/JIT 编译仍需独立 timeline 或计数器证据。",
        "标签指纹核对全局标签集合，完整 CPU batch 指纹另行核对输入、mask 和各 rank 微批次顺序；"
        "仍不证明全部 RNG 或参数张量相同。",
    ]
    lines += ["", "### 运行命令", ""]
    for run in state["runs"]:
        if run.get("argv"):
            lines += [
                f"`{run['id']}`：`runs/{run['id']}/contract.json` 及 `session.json` 中的 execution_env。",
                "",
                "```bash",
                shlex.join(run["argv"]),
                "```",
                "",
            ]
    lines += [
        "组合与消融仅以已归档实验为证；本报告不会把未运行的单项或组合视为通过。",
        "收敛与 kernel 检查状态保存在对应运行的 validation/ 和 session.json。",
        "",
    ]
    if best:
        lines += [
            "",
            f"最佳已验证组合：`{best['candidate']}`，相对原始基线端到端吞吐提高 {best['result']['gain']:.2%}。",
        ]
    if best_steady:
        lines += [
            "",
            f"最佳已验证稳态候选：`{best_steady['candidate']}`，"
            f"相对原始基线稳态吞吐提高 {best_steady['result']['gain']:.2%}。",
        ]
    report = directory / "report.md"
    report.write_text("\n".join(lines) + "\n")
    template = Path(spec["repo"]) / ".gitcode/PULL_REQUEST_TEMPLATE/PULL_REQUEST_TEMPLATE.md"
    body = template.read_text() if template.is_file() else "## 描述\n\n## 如何测试\n"
    verified = best or best_steady
    if verified:
        result = verified["result"]
        scope = "端到端" if best else "稳态"
        description = f"\n训练性能优化。最终{scope}验收通过，吞吐提升 {result['gain']:.2%}。\n"
        validation = f"基线 {result['reference']['repeats']} 次、候选 {result['candidate']['repeats']} 次独立运行。\n"
    else:
        description = "\n训练性能优化，尚未取得通过最终验收的结果。\n"
        validation = "最终验证尚未完成。\n"
    # Keep private paths, host identities and raw commands in the internal report.
    validation += "配置、精度等级与未验证范围见 report.md；原始证据见 runs/ 和 comparisons/。\n"
    body = body.replace("## 描述", "## 描述\n" + description, 1)
    body += "\n## 自验证记录\n\n" + validation
    (directory / "pr_draft.md").write_text(body)
    return {
        "report": str(report),
        "pr_draft": str(directory / "pr_draft.md"),
        "best_verified": best["candidate"] if best else None,
        "best_verified_steady": best_steady["candidate"] if best_steady else None,
    }
