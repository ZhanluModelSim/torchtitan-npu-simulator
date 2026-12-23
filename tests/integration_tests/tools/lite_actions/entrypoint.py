#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lite Actions adapter: trusted case definitions and fixed SHA selectors."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from tests.integration_tests import OverrideDefinitions  # noqa: TC001 - retain runtime annotation resolution
from tests.integration_tests.tools.lite_actions.suites import case_ids
from tests.integration_tests.training_cases import build_test_list
from tests.integration_tests.training_cases.dispatch_smoke import (
    SMOKE_DEFAULTS,
    SMOKE_PROFILES,
    build_smoke_list,
)

SAFE = re.compile(r"[a-z][a-z0-9_]{0,79}\Z")


def catalog() -> dict[str, OverrideDefinitions]:
    found = {}
    for test in [*build_test_list(), *build_smoke_list()]:
        if not SAFE.fullmatch(test.test_name) or test.test_name in found or test.disabled:
            raise ValueError("duplicate/invalid/disabled CI case")
        if test.ci_kind == "worker_probe":
            valid_topology = test.nnodes == test.ngpu == 0
        else:
            valid_topology = (
                isinstance(test.nnodes, int) and test.nnodes >= 1 and isinstance(test.ngpu, int) and test.ngpu >= 1
            )
        if not valid_topology:
            raise ValueError("invalid topology")
        found[test.test_name] = test
    if not found:
        raise ValueError("empty test catalog")
    return found


def select(catalogue: dict, *, test_id: str | None = None, suite: str | None = None):
    if (test_id is None) == (suite is None):
        raise ValueError("select exactly one ID or suite")
    if suite is not None:
        if suite in SMOKE_PROFILES:
            return [select(catalogue, test_id=name)[0] for name in SMOKE_PROFILES[suite]]
        return [select(catalogue, test_id=name)[0] for name in case_ids(suite)]
    if test_id not in catalogue:
        raise ValueError("unknown CI test")
    return [catalogue[test_id]]


def inspect_overrides(test: OverrideDefinitions) -> dict:
    if test.ci_kind == "worker_probe":
        return {"worker": SMOKE_DEFAULTS["worker"], **test.ci_overrides}
    if test.ci_kind == "npu_smoke":
        return {**SMOKE_DEFAULTS, **test.ci_overrides}
    return dict(test.ci_overrides)


def read_headers():
    """Anonymous reads cover public repositories; private forks need the run token."""
    headers = {
        "Accept": "application/json",
        "User-Agent": "lite-actions-gitcode-waiter",
    }
    token = os.environ.get("CI_GITCODE_TOKEN")
    if token:
        headers["PRIVATE-TOKEN"] = token
    return headers


def read_comments(repo, sha):
    comments = []
    for page in range(1, 21):
        url = f"https://api.gitcode.com/api/v5/repos/{repo}/commits/{sha}/comments?per_page=100&page={page}"
        request = urllib.request.Request(url, headers=read_headers())
        with urllib.request.urlopen(request, timeout=25) as response:
            rows = json.load(response)
        if not isinstance(rows, list):
            raise CommentReadError("invalid comment response")
        comments.extend(rows)
        if len(rows) < 100:
            return comments
    raise CommentReadError("too many result comments")


class CommentReadError(Exception):
    """The platform response could not be read; retry on the next poll."""


def read_run_metadata(repo, run_id):
    request = urllib.request.Request(
        f"https://api.gitcode.com/api/v8/repos/{repo}/actions/runs/{run_id}",
        headers=read_headers(),
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        return json.load(response)


GITCODE_DISPATCH_JOB_NAMES = frozenset({"Dispatcher Smoke", "Per-PR Alltest", "Nightly Alltest"})
# Named site targets keep the device -> hardware mapping in one place, mirroring
# the Yellow routing already used by the dispatcher Smoke cases. ``docker`` stays
# None so the Worker fills in each pool's own container binding and environment
# whitelist; site-owned container names and asset paths never live in this repo.
GITCODE_SITE_TARGETS = {
    "a3_yellow": {"worker": "yellow", "target_pool": "a3_shared_yellow", "docker": None},
    "a5_yellow": {"worker": "yellow", "target_pool": "a5_shared_yellow", "docker": None},
}
GITCODE_TRAINING_SITES = {
    "a3": "a3_yellow",
    "a5": "a5_yellow",
}
SITE_OWNED_ENV = frozenset({"ASCEND_SET_ENV_PATH", "HF_ASSETS_PATH"})
TARGET_TEST_ID = re.compile(r"id[0-9]{1,20}(?:a[1-9][0-9]{0,5})?\Z")


def target_test_worker(worker: str, target_test_id: str | None = None) -> str:
    raw = (os.environ.get("CI_TARGET_TEST_ID", "") if target_test_id is None else target_test_id).strip()
    if not raw:
        return worker
    if not TARGET_TEST_ID.fullmatch(raw):
        raise ValueError(f"invalid CI_TARGET_TEST_ID {raw!r}; expected id<digits> or id<digits>a<attempt>")
    if worker not in ("blue", "yellow"):
        raise ValueError(f"cannot route target test worker from {worker!r}")
    return f"{worker}-test-{raw}"


def gitcode_run_context():
    repo = os.environ["ATOMGIT_REPOSITORY"]
    run_id = os.environ["ATOMGIT_RUN_ID"]
    sha = os.environ.get("CI_SOURCE_SHA") or os.environ["ATOMGIT_SHA"]
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id)
        or not re.fullmatch(r"[0-9a-f]{40}", sha)
    ):
        raise ValueError("invalid GitCode run identity")
    metadata = read_run_metadata(repo, run_id)
    if not isinstance(metadata, dict):
        raise ValueError("invalid GitCode run metadata")
    attempt = metadata.get("attempt")
    runner_attempt = os.environ.get("ATOMGIT_RUN_ATTEMPT")
    if type(attempt) is not int or attempt < 1 or (runner_attempt and int(runner_attempt) != attempt):
        raise ValueError("missing or inconsistent GitCode run attempt")
    return repo, run_id, attempt, sha, metadata


def dispatch_identity(data):
    jobs = (
        [
            job
            for stage in data.get("stages", [])
            for job in stage.get("jobs", [])
            if job.get("name") in GITCODE_DISPATCH_JOB_NAMES
        ]
        if isinstance(data, dict)
        else []
    )
    dispatch_id = jobs[0].get("last_dispatch_id") if len(jobs) == 1 else None
    started = jobs[0].get("start_time") if len(jobs) == 1 else None
    if not isinstance(dispatch_id, str) or type(started) is not int or started <= 0:
        raise ValueError("missing GitCode dispatch identity")
    identity = f"{dispatch_id}_{started}"
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", identity):
        raise ValueError("invalid GitCode dispatch identity")
    return identity


def _validate_optional_docker(docker, *, label: str) -> str | None:
    if docker is not None and (not isinstance(docker, str) or not re.fullmatch(r"[^\s\x00-\x20]{1,256}", docker)):
        raise ValueError(f"invalid docker binding {label}")
    return docker


def gitcode_case_config(case: OverrideDefinitions) -> dict:
    if case.ci_kind == "worker_probe":
        overrides = inspect_overrides(case)
        return {**overrides, "worker": target_test_worker(overrides["worker"]), "target_pool": None, "docker": None}
    if case.ci_kind == "npu_smoke":
        overrides = inspect_overrides(case)
        docker = _validate_optional_docker(case.ci_overrides.get("docker"), label=f"for {case.test_name}")
        env_vars = {k: v for k, v in (case.env_vars or {}).items() if k not in SITE_OWNED_ENV}
        return {
            "worker": target_test_worker(overrides["worker"]),
            "target_pool": overrides["target_pool"],
            "docker": docker,
            "env_vars": env_vars,
        }
    if case.device not in GITCODE_TRAINING_SITES:
        raise ValueError(f"unsupported GitCode device {case.device} for {case.test_name}")
    config = {**GITCODE_SITE_TARGETS[GITCODE_TRAINING_SITES[case.device]], **case.ci_overrides}
    if config.get("worker") not in ("blue", "yellow"):
        raise ValueError(f"invalid GitCode worker for {case.test_name}")
    target_pool = config.get("target_pool")
    if not isinstance(target_pool, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", target_pool):
        raise ValueError(f"invalid GitCode target_pool for {case.test_name}")
    docker = _validate_optional_docker(config.get("docker"), label=f"for {case.test_name}")
    env_vars = {k: v for k, v in (case.env_vars or {}).items() if k not in SITE_OWNED_ENV}
    missing = [name for name in case.required_env if name not in SITE_OWNED_ENV and not env_vars.get(name)]
    if missing:
        raise ValueError(f"{case.test_name}: missing required env {', '.join(missing)}")
    return {
        "worker": target_test_worker(config["worker"]),
        "target_pool": target_pool,
        "docker": docker,
        "env_vars": env_vars,
    }


def gitcode_cases(selector):
    return {
        f"case_{order:03d}_{case.test_name}": (case, gitcode_case_config(case))
        for order, case in enumerate(select(catalog(), suite=selector))
    }


def gitcode_selector(suite: str | None = None) -> str:
    return suite or os.environ.get("CI_SUITE") or os.environ.get("CI_SMOKE_PROFILE") or "dispatch_smoke"


def emit_gitcode_request(output: Path, suite: str | None = None) -> Path:
    repo, run_id, attempt, sha, metadata = gitcode_run_context()
    path = metadata.get("file_path")
    if not isinstance(path, str) or not path:
        raise ValueError("missing GitCode workflow path")
    cases = []
    for order, (case_id, (case, site)) in enumerate(gitcode_cases(gitcode_selector(suite)).items()):
        item = {
            "case_id": case_id,
            "order": order,
            "test_id": case.test_name,
            "label": case.test_descr.strip(),
            "kind": case.ci_kind,
            **site,
            "resources": {"nodes": case.nnodes, "devices_per_node": case.ngpu},
            "execution_timeout_seconds": case.timeout or (90 if case.ci_kind == "worker_probe" else 7200),
        }
        cases.append(item)
    if not cases:
        raise ValueError("empty smoke profile")
    plan = {
        "schema": 3,
        "repo": repo,
        "workflow": path.rsplit("/", 1)[-1],
        "run_id": run_id,
        "attempt": attempt,
        "sha": sha,
        "defaults": {"worker": "", "target_pool": "", "docker": ""},
        "cases": cases,
    }
    plan["plan_digest"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    summary = ", ".join(f"{c['case_id']}({c['kind']})" for c in cases)
    print(f"Emitted {len(cases)} Lite Actions case(s) to {output}: {summary}", flush=True)
    return output


def result_authors(raw):
    authors = {item.strip() for item in raw.split(",") if item.strip()}
    if not authors:
        raise ValueError("missing result author")
    return authors


def acked_cases(comments, cases, *, author, run_id, attempt, dispatch_id):
    authors = result_authors(author)
    acked = set()
    prefix = "Lite-CI-PROGRESS "
    for comment in comments:
        body = comment.get("body", "")
        if (comment.get("user") or {}).get("login") not in authors or not body.startswith(prefix):
            continue
        try:
            progress = json.loads(body.removeprefix(prefix))
        except json.JSONDecodeError:
            continue
        if (
            isinstance(progress, dict)
            and progress.get("run_id") == run_id
            and progress.get("attempt") == attempt
            and progress.get("dispatch_id") == dispatch_id
            and progress.get("case_id") in cases
            and progress.get("worker") == cases[progress["case_id"]][1]["worker"]
        ):
            acked.add(progress["case_id"])
    return acked


def catalog_results(comments, cases, *, author, run_id, attempt, sha, dispatch_id):
    authors = result_authors(author)
    results = {}
    prefix = f"Lite-CI-V3 {run_id}:{attempt}:{dispatch_id}:"
    for comment in comments:
        body = comment.get("body", "")
        if (comment.get("user") or {}).get("login") not in authors or not body.startswith(prefix):
            continue
        marker, separator, payload = body.partition("\n")
        case_id = marker.removeprefix(prefix)
        try:
            result = json.loads(payload) if separator else None
        except json.JSONDecodeError as exc:
            raise ValueError("invalid case result") from exc
        if not isinstance(result, dict):
            raise ValueError("invalid case result")
        if result.get("sha") != sha:
            continue
        if case_id not in cases or any(
            result.get(key) != expected
            for key, expected in (
                ("run_id", run_id),
                ("attempt", attempt),
                ("dispatch_id", dispatch_id),
                ("case_id", case_id),
                ("test_id", cases[case_id][0].test_name),
                ("worker", cases[case_id][1]["worker"]),
            )
        ):
            raise ValueError("case result identity mismatch")
        status = result.get("status")
        if not isinstance(status, str) or status not in {
            "PASS",
            "FAIL",
            "INFRA_ERROR",
            "RESOURCE_TIMEOUT",
            "TIMED_OUT",
            "CANCELLED",
            "NOT_RUN",
        }:
            raise ValueError(f"unknown case status: {status}")
        for field in ("last_20_lines", "diagnostics"):
            if field in result and (
                not isinstance(result[field], list) or any(not isinstance(line, str) for line in result[field])
            ):
                raise ValueError("invalid case diagnostics")
        # Yellow's byte budget may remove optional diagnostic fields entirely.
        result["last_20_lines"] = result.get("last_20_lines") or result.get("diagnostics") or []
        core = (
            "run_id",
            "attempt",
            "sha",
            "dispatch_id",
            "case_id",
            "test_id",
            "status",
            "exit_code",
            "cleanup_verified",
            "last_20_lines",
            "diagnostics",
        )
        if case_id in results and any(results[case_id].get(key) != result.get(key) for key in core):
            raise ValueError("conflicting case results")
        results[case_id] = result
    return results


def wait_catalog(suite: str | None = None):
    repo, run_id, attempt, sha, metadata = gitcode_run_context()
    request_attempt = os.environ.get("CI_REQUEST_ATTEMPT")
    if request_attempt is not None and int(request_attempt) != attempt:
        raise ValueError("GitCode attempt changed after publishing the request")
    author = os.environ.get("CI_RESULT_AUTHORS", "")
    result_authors(author)
    dispatch_id = dispatch_identity(metadata)
    cases = gitcode_cases(gitcode_selector(suite))
    ack_timeout = int(os.environ.get("CI_ACK_TIMEOUT_SECONDS", "180"))
    start = time.monotonic()
    ack_deadline = start + ack_timeout
    default_wait = 16800 if any(case.ci_kind == "train" for case, _ in cases.values()) else 10800
    deadline = start + int(os.environ.get("CI_WAIT_TIMEOUT_SECONDS") or default_wait)
    displayed = set()
    acked = set()
    offline = {}
    while time.monotonic() < deadline:
        try:
            comments = read_comments(repo, sha)
        except (OSError, json.JSONDecodeError, CommentReadError) as exc:
            print(f"GitCode read retry: {type(exc).__name__}", flush=True)
        else:
            try:
                results = catalog_results(
                    comments, cases, author=author, run_id=run_id, attempt=attempt, sha=sha, dispatch_id=dispatch_id
                )
            except ValueError as exc:
                print(f"Smoke result error: {exc}", flush=True)
                return 1
            acked.update(
                acked_cases(comments, cases, author=author, run_id=run_id, attempt=attempt, dispatch_id=dispatch_id)
            )
            acked.update(results)
            for case_id, result in results.items():
                offline.pop(case_id, None)
                if case_id not in displayed:
                    print(f"CASE {case_id}: {result['status']} rc={result.get('exit_code')}", flush=True)
                    for line in result["last_20_lines"]:
                        print(line, flush=True)
                    displayed.add(case_id)
            if time.monotonic() >= ack_deadline:
                for case_id in cases:
                    if case_id not in results and case_id not in acked and case_id not in offline:
                        worker = cases[case_id][1]["worker"]
                        offline[case_id] = worker
                        print(
                            f"CASE {case_id} (worker={worker}): "
                            f"FAIL worker offline (no Lite-CI-PROGRESS ACK within {ack_timeout}s)",
                            flush=True,
                        )
            if len(results) + len(offline) == len(cases):
                passed = sum(
                    1
                    for result in results.values()
                    if result["status"] == "PASS"
                    and type(result.get("exit_code")) is int
                    and result["exit_code"] == 0
                    and result.get("cleanup_verified") is True
                )
                failed = len(results) - passed
                print(
                    f"SUMMARY: total={len(cases)} pass={passed} fail={failed} worker_offline={len(offline)}",
                    flush=True,
                )
                return 0 if passed == len(cases) and not offline else 1
        print("Waiting for Lite Actions results.", flush=True)
        time.sleep(10)
    print("Timed out waiting for Lite Actions results", flush=True)
    return 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("inspect", "launch", "verify", "wait-gitcode", "emit-gitcode-request"))
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--test-id")
    sel.add_argument("--suite")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.phase == "emit-gitcode-request":
        if a.output is None or a.test_id is not None or a.output_dir is not None:
            p.error("emit-gitcode-request requires --output (and optional --suite)")
        emit_gitcode_request(a.output, suite=a.suite)
        return 0
    if a.phase == "wait-gitcode":
        if a.test_id is not None or a.output_dir is not None or a.output is not None:
            p.error("wait-gitcode accepts only optional --suite")
        try:
            return wait_catalog(suite=a.suite)
        except (KeyError, OSError, ValueError) as exc:
            print(f"Smoke request error: {exc}", flush=True)
            return 1
    if a.test_id is None and a.suite is None:
        p.error("one of --test-id or --suite is required")
    if a.phase != "inspect" and (a.test_id is None or a.output_dir is None):
        p.error("launch/verify require an explicit test ID and output directory")
    try:
        selected = select(catalog(), test_id=a.test_id, suite=a.suite)
    except ValueError as exc:
        p.error(str(exc))
    if a.phase == "inspect":
        print(
            json.dumps(
                [
                    {
                        "test_id": t.test_name,
                        "ngpu": t.ngpu,
                        "nnodes": t.nnodes,
                        "env_vars": dict(t.env_vars or {}),
                        "kind": t.ci_kind,
                        "ci_overrides": inspect_overrides(t),
                        "label": t.test_descr,
                        "timeout": t.timeout,
                        "device": t.device,
                        "required_env": list(t.required_env),
                        "phases": len(t.override_args),
                    }
                    for t in selected
                ],
                separators=(",", ":"),
            )
        )
        return
    test = selected[0]
    if test.ci_kind == "worker_probe":
        p.error("worker probes execute only in the trusted Lite Actions worker")
    if test.ci_kind not in {"train", "npu_smoke"}:
        p.error(f"unknown CI case kind: {test.ci_kind}")
    if test.ci_kind == "npu_smoke" and a.phase == "verify":
        # The Worker requires every node's launch to exit successfully first.
        return
    # Also support direct, manual invocation of the fixed model-owned entrypoint.
    # Remote SSH has already sourced the case's toolkit before Python starts.
    if test.ci_kind == "npu_smoke":
        for name, value in (test.env_vars or {}).items():
            os.environ.setdefault(name, value)
    else:
        os.environ.update(test.env_vars or {})
    from tests.integration_tests.tools.lite_actions.runner import (
        run_distributed,
        run_single,
        verify,
    )

    if test.nnodes == 1:
        if a.phase == "launch":
            run_single(test, output_dir=a.output_dir)
        else:
            verify(test, output_dir=a.output_dir)
    else:
        run_distributed(test, phase=a.phase, output_dir=a.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
