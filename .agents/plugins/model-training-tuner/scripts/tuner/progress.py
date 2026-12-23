# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bounded, read-only progress inspection while the coordinator runs."""

import inspect
import json
import time
from pathlib import Path

from .contracts import effective_budget, read_json, run_reason
from .execution import _capture_readonly, _isolated_path, _ssh


def capture_progress(directory: str, stdout: str = "", tail_lines: int = 10) -> dict:
    # This function also runs as source in the remote container; keep it self-contained.
    import json
    from pathlib import Path

    output = Path(directory)
    captures = []
    pending = []
    for path in sorted(output.glob("metrics-rank*.json")):
        try:
            captures.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            pending.append(path.name)
    result: dict[str, object] = {"rank_files": len(captures), "pending_reads": pending, "last_common_step": None}
    if captures:
        worlds = {row.get("world_size") for row in captures}
        ranks = [row.get("rank") for row in captures]
        world = captures[0].get("world_size")
        complete = len(worlds) == 1 and len(set(ranks)) == len(ranks) == world
        result.update(world_size=world, all_ranks_observed=complete)
        coverage = [{row["step"]: row for row in capture.get("steps", [])} for capture in captures]
        result["rank_steps"] = {str(rank): max(rows, default=None) for rank, rows in zip(ranks, coverage, strict=True)}
        common = set.intersection(*(set(rows) for rows in coverage)) if coverage else set()
        if complete and common:
            step = max(common)
            rows = [capture[step] for capture in coverage]
            result["last_common_step"] = {
                "step": step,
                "seconds": max(row["seconds"] for row in rows),
                "tokens": sum(row["tokens"] for row in rows),
                "memory_gib": max(row.get("memory_gib", 0) for row in rows),
                "loss": rows[0]["loss"],
                "grad_norm": rows[0]["grad_norm"],
                "scalars_agree": len({row["loss"] for row in rows if row.get("loss_valid", True)}) == 1
                and len({row["grad_norm"] for row in rows}) == 1,
            }
        config = captures[0].get("effective_config", {})
        result["effective_config"] = {
            key: config[key]
            for key in (
                "compile.enable",
                "debug.deterministic",
                "debug.moe_force_load_balance",
                "runtime_types.optimizer",
            )
            if key in config
        }
    log = Path(stdout) if stdout else None
    if log and log.is_file() and tail_lines:
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 16384))
            result["log_tail"] = handle.read().decode(errors="replace").splitlines()[-tail_lines:]
    return result


def session_status(directory: Path, *, tail_lines: int = 10, record: bool = False) -> dict:
    if not 0 <= tail_lines <= 100:
        raise ValueError("tail_lines must be between 0 and 100")
    state = read_json(directory / "session.json")
    result = {"session": str(directory), "observed_at": time.time(), "runs": []}
    for run in state["runs"]:
        row = {
            key: run.get(key)
            for key in (
                "id",
                "group",
                "kind",
                "status",
                "phase",
                "execution_status",
                "reason",
                "pending_worker_identities",
                "worker_reconciled_at",
            )
        }
        row["reason"] = run_reason(run)
        artifact = Path(run["artifact_dir"])
        target = run.get("target", state["spec"]["target"])
        if run["status"] in ("running", "validating") and target["kind"] == "ssh":
            identity = read_json(artifact / "process.json") if (artifact / "process.json").exists() else {}
            output = target.get("staged_path", "") + "/.tuner-output"
            stdout = identity.get("remote_stdout", "")
            if not target.get("staged_path") or not _isolated_path(target, output):
                row["inspection_error"] = "No isolated run directory established yet"
            else:
                source = inspect.getsource(capture_progress)
                code = (
                    "import json\n"
                    + source
                    + f"\nprint(json.dumps(capture_progress({output!r}, {stdout!r}, {tail_lines!r})))"
                )
                observed = _capture_readonly(
                    _ssh(target, [target.get("python", "python3"), "-c", code], container=True), timeout=30
                )
                if observed["returncode"] == 0:
                    row.update(json.loads(observed["stdout"]))
                else:
                    row["inspection_error"] = observed["stderr"][-2000:]
        else:
            row.update(capture_progress(str(artifact), str(artifact / "stdout.log"), tail_lines))
        result["runs"].append(row)
    result["remaining_seconds"] = max(0, effective_budget(state)["wall_seconds"] - (time.time() - state["created_at"]))
    if record:
        with (directory / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    return result
