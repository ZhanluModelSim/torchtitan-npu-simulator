#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CLI for auditable training experiments; importing it requires no torch."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from tuner.contracts import normalize_spec, read_json, resolve_candidate
from tuner.execution import inspect_target
from tuner.guidance import guidance
from tuner.progress import session_status
from tuner.session import (
    collect_profile,
    compare_session,
    create_session,
    extend_budget,
    load_profile_analyzer,
    read_session,
    report_session,
    resume_session,
    run_trials,
    session_lock,
    stop_session,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("guide", help="Read-only strategy recipes and skill routing; never starts training")
    selection = sub.add_mutually_exclusive_group()
    selection.add_argument("--topic", help="Strategy topic; use --list to discover topics")
    selection.add_argument("--recipe", help="One strategy recipe ID")
    selection.add_argument("--list", action="store_true", help="List topics and compact recipe index")
    for command in ("inspect", "resolve", "baseline"):
        sub = commands.add_parser(command)
        sub.add_argument("--spec", required=True, type=Path)
        if command == "resolve":
            sub.add_argument("--candidate", type=Path)
        if command == "baseline":
            sub.add_argument("--output", required=True, type=Path)
            sub.add_argument(
                "--max-new-runs", type=int, help="Run a preliminary subset without lowering acceptance repeats"
            )
            sub.add_argument(
                "--resume",
                action="store_true",
                help="Complete missing baseline repeats in an existing session with the identical spec",
            )
    for command in ("trial", "profile", "compare", "report", "resume", "stop", "status", "collect"):
        sub = commands.add_parser(command)
        sub.add_argument("--session", required=True, type=Path)
        if command in ("trial", "profile"):
            sub.add_argument("--candidate", type=Path, required=command == "trial")
        if command == "trial":
            sub.add_argument(
                "--max-new-runs", type=int, help="Run a preliminary subset without lowering acceptance repeats"
            )
        if command == "compare":
            sub.add_argument("--candidate", required=True, help="Immutable candidate group ID")
            sub.add_argument("--reference", default="baseline", help="Reference group ID")
        if command == "status":
            sub.add_argument("--tail-lines", type=int, default=10)
            sub.add_argument("--record", action="store_true", help="Append a bounded snapshot to progress.jsonl")
        if command == "collect":
            sub.add_argument("--run", required=True, help="Successfully exited profiler run ID")
            sub.add_argument("--timeout", type=float, default=600)
            sub.add_argument("--local-only", action="store_true", help="Analyze artifacts already fetched locally")
    sub = commands.add_parser("analyze", help="Analyze existing trace artifacts without running training")
    sub.add_argument("--path", required=True, type=Path)
    sub = commands.add_parser("extend-budget", help="Record an explicit resource increase between experiments")
    sub.add_argument("--session", required=True, type=Path)
    sub.add_argument("--wall-seconds", type=float)
    sub.add_argument("--max-trials", type=int)
    sub.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    try:
        if getattr(args, "max_new_runs", None) is not None and args.max_new_runs <= 0:
            raise ValueError("max_new_runs must be a positive integer")
        result: dict[str, Any] = {}
        if args.command == "guide":
            result = guidance(topic=args.topic, recipe=args.recipe, list_only=args.list)
        elif args.command in ("inspect", "resolve", "baseline"):
            spec = normalize_spec(read_json(args.spec))
            if args.command == "inspect":
                result = inspect_target(
                    spec["target"],
                    Path(spec["repo"]),
                    timeout=spec["target"].get("inspection_timeout_seconds", 60),
                )
            elif args.command == "resolve":
                candidate = read_json(args.candidate) if args.candidate else None
                result = {
                    "run": resolve_candidate(spec, candidate),
                    "verified_at_runtime": False,
                    "note": "Expected config only; runtime capture/config_command must prove it took effect",
                }
            else:
                with session_lock(args.output):
                    if args.resume:
                        if normalize_spec(read_session(args.output)["spec"]) != spec:
                            raise ValueError("Baseline resume requires the original session spec")
                    else:
                        create_session(args.output, spec)
                result = run_trials(args.output, kind="baseline", max_new_runs=args.max_new_runs)
        elif args.command in ("trial", "profile"):
            candidate = read_json(args.candidate) if args.candidate else None
            result = run_trials(
                args.session, kind=args.command, candidate=candidate, max_new_runs=getattr(args, "max_new_runs", None)
            )
        elif args.command == "compare":
            result = compare_session(args.session, args.candidate, args.reference)
        elif args.command == "report":
            result = report_session(args.session)
        elif args.command == "resume":
            result = resume_session(args.session)
        elif args.command == "stop":
            result = stop_session(args.session)
        elif args.command == "status":
            result = session_status(args.session, tail_lines=args.tail_lines, record=args.record)
        elif args.command == "collect":
            result = collect_profile(args.session, args.run, timeout=args.timeout, local_only=args.local_only)
        elif args.command == "analyze":
            result = load_profile_analyzer()(args.path)
        elif args.command == "extend-budget":
            result = extend_budget(
                args.session, wall_seconds=args.wall_seconds, max_trials=args.max_trials, reason=args.reason
            )
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if args.command == "compare" and not (result["result"].get("accepted") or result["result"].get("screened")):
            return 2
        if args.command in ("baseline", "trial", "profile") and not result.get("complete"):
            return 2
        return 0
    except (ValueError, OSError, KeyError, RuntimeError, TypeError, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "error", "reason": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
