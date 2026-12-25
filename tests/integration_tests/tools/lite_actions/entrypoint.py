#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lite Actions adapter: trusted case definitions and fixed SHA selectors."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import os
import pkgutil
import re
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from tests.integration_tests import OverrideDefinitions

SAFE = re.compile(r"[a-z][a-z0-9_]{0,79}\Z")
DEFAULT_SMOKE_OVERRIDES = {
    "worker": "yellow",
    "target_pool": "a3_shared_yellow",
    "docker": "torchtitan_ci_a3_r2",
}


def _load_smoke_module():
    try:
        return importlib.import_module("tests.integration_tests.training_cases.dispatch_smoke")
    except ImportError:
        return None


def _smoke_defaults() -> dict[str, str]:
    module = _load_smoke_module()
    return dict(getattr(module, "SMOKE_DEFAULTS", DEFAULT_SMOKE_OVERRIDES))


def _smoke_profiles() -> dict[str, list[str]]:
    module = _load_smoke_module()
    return dict(getattr(module, "SMOKE_PROFILES", {}))


def _load_smoke_cases() -> list[OverrideDefinitions]:
    module = _load_smoke_module()
    if module is None:
        return []
    return list(module.build_smoke_list())


def _load_training_cases() -> tuple[list[OverrideDefinitions], dict[str, list[str]]]:
    try:
        from tests.integration_tests.training_cases import build_test_list
    except ImportError:
        pkg = importlib.import_module("tests.integration_tests.nightly_all_models_test")
        cases: list[OverrideDefinitions] = []
        legacy_suites: dict[str, list[str]] = {}
        for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda item: item.name):
            if not info.name.endswith("_tests") or not SAFE.fullmatch(info.name):
                continue
            module = importlib.import_module(f"tests.integration_tests.nightly_all_models_test.{info.name}")
            tests = module.build_test_list()
            cases.extend(tests)
            legacy_suites[info.name] = [test.test_name for test in tests]
        return cases, legacy_suites
    return list(build_test_list()), {}


def _suite_case_ids(suite: str) -> list[str]:
    try:
        from tests.integration_tests.tools.lite_actions.suites import case_ids
    except ImportError:
        _, legacy_suites = _load_training_cases()
        if suite not in legacy_suites:
            raise ValueError(f"Unknown CI suite: {suite}") from None
        return legacy_suites[suite]
    return case_ids(suite)


def _load_runner():
    try:
        from tests.integration_tests.tools.lite_actions import runner
    except ImportError:
        from tests.integration_tests.nightly_all_models_test import runner
    return runner


def catalog() -> dict[str, OverrideDefinitions]:
    found = {}
    training_cases, _ = _load_training_cases()
    for test in [*training_cases, *_load_smoke_cases()]:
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
        smoke_profiles = _smoke_profiles()
        if suite in smoke_profiles:
            return [select(catalogue, test_id=name)[0] for name in smoke_profiles[suite]]
        return [select(catalogue, test_id=name)[0] for name in _suite_case_ids(suite)]
    if test_id not in catalogue:
        raise ValueError("unknown CI test")
    return [catalogue[test_id]]


def inspect_overrides(test: OverrideDefinitions) -> dict:
    smoke_defaults = _smoke_defaults()
    if test.ci_kind == "worker_probe":
        return {"worker": smoke_defaults["worker"], **test.ci_overrides}
    if test.ci_kind == "npu_smoke":
        return {**smoke_defaults, **test.ci_overrides}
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


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open_no_redirect(request: urllib.request.Request, *, timeout: int = 25):
    return urllib.request.build_opener(_NoRedirectHandler()).open(request, timeout=timeout)


def _unique_json_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def read_comments(repo, sha):
    comments = []
    for page in range(1, 21):
        url = f"https://api.gitcode.com/api/v5/repos/{repo}/commits/{sha}/comments?per_page=100&page={page}"
        request = urllib.request.Request(url, headers=read_headers())
        with _open_no_redirect(request, timeout=25) as response:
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
    with _open_no_redirect(request, timeout=25) as response:
        return json.load(response)


def read_pr_head_sha(repo: str, pr_number: str) -> str:
    request = urllib.request.Request(
        f"https://api.gitcode.com/api/v5/repos/{repo}/pulls/{pr_number}",
        headers=read_headers(),
    )
    with _open_no_redirect(request, timeout=25) as response:
        data = json.load(response)
    head_sha = ((data.get("head") or {}).get("sha") or "") if isinstance(data, dict) else ""
    if not isinstance(head_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", head_sha):
        raise ValueError(f"missing or invalid PR #{pr_number} head SHA")
    return head_sha


GITCODE_DISPATCH_JOB_NAMES = frozenset({"Dispatcher Smoke", "Per-PR Alltest", "Nightly Alltest"})
# Named site targets keep the device -> hardware mapping in one place:
# A3 runs on yellow ``a3_shared_yellow``, A5 runs on blue ``a5-share-blue``.
# ``docker`` stays None so agent_runtime resolves each pool's Dockerfile image.
GITCODE_SITE_TARGETS = {
    "a3_yellow": {"worker": "yellow", "target_pool": "a3_shared_yellow", "docker": None},
    "a5_blue": {"worker": "blue", "target_pool": "a5-share-blue", "docker": None},
}
GITCODE_TRAINING_SITES = {
    "a3": "a3_yellow",
    "a5": "a5_blue",
}
GITCODE_POOL_IMAGES = {
    "a3_shared_yellow": {
        "dockerfile": ".ci/lite-actions/lite-actions-a3-master.dockerfile",
        "context": ".",
        "dependencies": [],
    },
    "a5-share-blue": {
        "dockerfile": ".ci/lite-actions/lite-actions-a5-master.dockerfile",
        "context": ".",
        "dependencies": [],
    },
}
SITE_OWNED_ENV = frozenset({"ASCEND_SET_ENV_PATH", "HF_ASSETS_PATH", "DSV4_HF_ASSETS_PATH", "DSV41_HF_ASSETS_PATH"})
AGENT_RUNTIME_SITE_OWNED_ENV = frozenset({"ASCEND_SET_ENV_PATH"})
SUITE_ALLOWED_DEVICES = {
    "a3": frozenset({"a3"}),
    "a5": frozenset({"a5"}),
    "nightly": frozenset({"a3", "a5"}),
}
DEFAULT_ALLOWED_ACTORS = "xuyujun,zhaowei1936,wanghui0,zzyyjj012,lrwei0709,hitwdy"
MANUAL_GITCODE_EVENTS = frozenset({"manual", "workflow_dispatch"})
COMMENT_OR_PR_GITCODE_EVENTS = frozenset(
    {"note", "mr", "pull_request", "pull_request_comment", "pr_comment", "issue_comment", "merge_request"}
)
MAX_INSPECTED_ARTIFACT_BYTES = 262144
MAX_INSPECTED_CASES = 64
INSPECTED_ARTIFACT_FILENAME = "inspected-cases.json"
TARGET_TEST_ID = re.compile(r"id[0-9]{1,20}(?:a[1-9][0-9]{0,5})?\Z")
TRUSTED_WORKER_NAME = re.compile(r"(?:blue|yellow)(?:-id[0-9]{1,20}(?:a[1-9][0-9]{0,5})?)?\Z")
SOURCE_INSPECT_ENV_ALLOWLIST = frozenset({"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT"})
GITCODE_WEB_BASE = "https://gitcode.com"
GITCODE_API_V5 = "https://api.gitcode.com/api/v5"
MAX_PR_COMMENT_CHARS = 15000
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_RUN_REPO_PATH_RE = re.compile(r"/var/lib/lite-actions/runs/[^/\s'\"`]+/node\d+/repo/")
_RUN_NODE_PATH_RE = re.compile(r"/var/lib/lite-actions/runs/[^/\s'\"`]+/node\d+/")
_SHARE_USER_PATH_RE = re.compile(r"/mnt/share/(?:users|lite-actions/results)/[^/\s'\"`]+(?:/[^\s'\"`]*)?")
_EMP_ID_PATH_RE = re.compile(r"(?<=/)[a-zA-Z]\d{8}(?=/|\b)")
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168|7\.\d{1,3}|123\.60)\.\d{1,3}\.\d{1,3}(?::\d{1,5})?\b"
)
_EXC_LINE_RE = re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Fault)|CI_FAILURE)\b(?::|\s)")
_WRAPPER_EXC_RE = re.compile(r"\b(?:ChildFailedError|CalledProcessError|CI_FAILURE)\b")
_DECORATION_LINE_RE = re.compile(
    r"^(?:[-=~^_*]{3,}|Traceback \(most recent call last\):|Root Cause.*|File \".*\"|from user code:.*|\[?\d+\]?:?)$"
)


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


def gitcode_case_config(case: OverrideDefinitions, *, allow_overrides: bool = True) -> dict:
    if case.ci_kind == "worker_probe":
        if not allow_overrides:
            raise ValueError(f"untrusted worker_probe case is not allowed: {case.test_name}")
        overrides = inspect_overrides(case)
        return {**overrides, "worker": target_test_worker(overrides["worker"]), "target_pool": None, "docker": None}
    if case.ci_kind == "npu_smoke":
        if not allow_overrides:
            raise ValueError(f"untrusted npu_smoke case is not allowed: {case.test_name}")
        overrides = inspect_overrides(case)
        docker = _validate_optional_docker(case.ci_overrides.get("docker"), label=f"for {case.test_name}")
        target_pool = overrides["target_pool"]
        env_vars = {k: v for k, v in (case.env_vars or {}).items() if k not in SITE_OWNED_ENV}
        site_cfg = {
            "worker": target_test_worker(overrides["worker"]),
            "target_pool": target_pool,
            "docker": docker,
            "env_vars": env_vars,
        }
        if docker is None and target_pool in GITCODE_POOL_IMAGES:
            site_cfg["image"] = dict(GITCODE_POOL_IMAGES[target_pool])
        return site_cfg
    if case.device not in GITCODE_TRAINING_SITES:
        raise ValueError(f"unsupported GitCode device {case.device} for {case.test_name}")
    if not allow_overrides and case.ci_overrides:
        raise ValueError(f"untrusted ci_overrides not allowed for {case.test_name}")
    overrides = dict(case.ci_overrides) if allow_overrides else {}
    config = {**GITCODE_SITE_TARGETS[GITCODE_TRAINING_SITES[case.device]], **overrides}
    if config.get("worker") not in ("blue", "yellow"):
        raise ValueError(f"invalid GitCode worker for {case.test_name}")
    target_pool = config.get("target_pool")
    if not isinstance(target_pool, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", target_pool):
        raise ValueError(f"invalid GitCode target_pool for {case.test_name}")
    docker = _validate_optional_docker(config.get("docker"), label=f"for {case.test_name}")
    stripped_env = AGENT_RUNTIME_SITE_OWNED_ENV if target_pool in GITCODE_POOL_IMAGES else SITE_OWNED_ENV
    env_vars = {k: v for k, v in (case.env_vars or {}).items() if k not in stripped_env}
    missing = [name for name in case.required_env if name not in SITE_OWNED_ENV and not env_vars.get(name)]
    if missing:
        raise ValueError(f"{case.test_name}: missing required env {', '.join(missing)}")
    site_cfg = {
        "worker": target_test_worker(config["worker"]),
        "target_pool": target_pool,
        "docker": docker,
        "env_vars": env_vars,
    }
    if docker is None and target_pool in GITCODE_POOL_IMAGES:
        site_cfg["image"] = dict(GITCODE_POOL_IMAGES[target_pool])
    return site_cfg


def gitcode_cases(selector):
    return {
        f"case_{order:03d}_{case.test_name}": (case, gitcode_case_config(case))
        for order, case in enumerate(select(catalog(), suite=selector))
    }


def gitcode_selector(suite: str | None = None) -> str:
    return suite or os.environ.get("CI_SUITE") or os.environ.get("CI_SMOKE_PROFILE") or "dispatch_smoke"


CI_SUITES = frozenset({"a3", "a5", "nightly"})
CI_SUITE_COMMENT = re.compile(r"^\s*/lite-ci\s+(a3|a5)\s*$", re.IGNORECASE)


def _comment_body(payload, event_comment: str | None = None) -> str | None:
    if isinstance(event_comment, str) and event_comment.strip():
        return event_comment
    if not isinstance(payload, dict):
        return None
    comment = payload.get("comment")
    if isinstance(comment, dict) and isinstance(comment.get("body"), str):
        return comment["body"]
    attrs = payload.get("object_attributes")
    if isinstance(attrs, dict) and isinstance(attrs.get("note"), str):
        return attrs["note"]
    return None


def _has_pr_or_comment_payload(payload) -> bool:
    if not isinstance(payload, dict):
        return False
    return any(
        isinstance(payload.get(k), dict) for k in ("pull_request", "merge_request", "comment", "object_attributes")
    )


def resolve_gitcode_suite(manual: str | None, payload, *, comment=None, is_pr_event: bool = False) -> tuple[str, bool]:
    """Pick the suite for a run; ``(suite, enabled)``.

    PR comment runs match ``/lite-ci <a3|a5>``; non-matching comments
    are skipped cleanly. ``workflow_dispatch`` uses ``inputs.suite``.
    """
    body = _comment_body(payload, comment)
    if body is not None:
        match = CI_SUITE_COMMENT.fullmatch(body)
        if not match:
            return "", False
        return match.group(1).lower(), True
    if is_pr_event or _has_pr_or_comment_payload(payload):
        return "", False
    if manual:
        suite = manual.strip().lower()
        if suite not in CI_SUITES:
            raise ValueError(f"unsupported CI suite {suite!r}")
        return suite, True
    raise ValueError("missing CI suite selector")


def _extract_login(obj) -> str:
    if isinstance(obj, dict):
        for key in ("login", "username"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _read_event_payload() -> dict:
    path = os.environ.get("ATOMGIT_EVENT_PATH", "").strip()
    if not path:
        return {}
    try:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"Event payload unavailable: {type(exc).__name__}", flush=True)
        return {}


def resolve_gitcode_target(
    *,
    env: dict[str, str] | None = None,
    payload: dict | None = None,
    metadata: dict | None = None,
    pr_head_fetcher=None,
) -> dict[str, str]:
    """Fail-closed target and actor resolution for GitCode per-PR workflows.

    Authorization starts as False. Comment/PR triggers require a valid PR number
    and a commenter login present in ``LITE_CI_ALLOWED_ACTORS``. Runs without a
    PR number are allowed only when server-side run metadata explicitly confirms
    a manual ``workflow_dispatch`` trigger and no PR/comment payload is present.
    """
    env_map = os.environ if env is None else env
    repo = env_map.get("ATOMGIT_REPOSITORY", "").strip()
    run_id = env_map.get("ATOMGIT_RUN_ID", "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
        raise ValueError("invalid GitCode run identity")

    if payload is None:
        payload = _read_event_payload()
    if metadata is None:
        metadata = read_run_metadata(repo, run_id)
    if not isinstance(metadata, dict):
        raise ValueError("invalid GitCode run metadata")

    attempt = metadata.get("attempt")
    runner_attempt = env_map.get("ATOMGIT_RUN_ATTEMPT", "").strip()
    if type(attempt) is not int or attempt < 1 or (runner_attempt and int(runner_attempt) != attempt):
        raise ValueError("missing or inconsistent GitCode run attempt")

    api_event = str(metadata.get("event") or "").strip().lower()
    event_name = (env_map.get("EVENT_NAME") or env_map.get("ATOMGIT_EVENT_NAME") or "").strip().lower()

    pr_num_env = env_map.get("PR_NUMBER", "").strip()
    head_sha = env_map.get("PR_HEAD_SHA", "").strip()
    pr_obj = payload.get("pull_request") or payload.get("merge_request") or {}
    pr_num_payload = ""
    if isinstance(pr_obj, dict):
        if pr_obj.get("number") is not None:
            pr_num_payload = str(pr_obj["number"]).strip()
        elif pr_obj.get("iid") is not None:
            pr_num_payload = str(pr_obj["iid"]).strip()
        if not head_sha:
            head_sha = str((pr_obj.get("head") or {}).get("sha") or "").strip()
    api_pr_num = ""
    if metadata.get("pull_request_id") is not None:
        api_pr_num = str(metadata["pull_request_id"]).strip()

    distinct_pr_nums = {num for num in (pr_num_env, pr_num_payload, api_pr_num) if num}
    if len(distinct_pr_nums) > 1:
        raise ValueError(f"conflicting PR numbers across event sources: {sorted(distinct_pr_nums)}")
    pr_num = next(iter(distinct_pr_nums), "")

    comment_body = _comment_body(payload, env_map.get("EVENT_COMMENT_BODY"))
    is_comment_or_pr_event = bool(
        pr_num
        or (comment_body is not None and comment_body.strip())
        or _has_pr_or_comment_payload(payload)
        or api_event in COMMENT_OR_PR_GITCODE_EVENTS
        or event_name in COMMENT_OR_PR_GITCODE_EVENTS
    )

    authorized = False
    ref = ""
    sha = ""

    if is_comment_or_pr_event:
        if not pr_num:
            print(
                "Skipping Lite CI: comment/PR event missing PR number "
                f"(api_event={api_event!r}, event_name={event_name!r})",
                flush=True,
            )
        else:
            if not re.fullmatch(r"[1-9][0-9]{0,9}", pr_num):
                raise ValueError(f"Invalid PR number: {pr_num!r}")
            raw_allowed = env_map.get("CI_ALLOWED_ACTORS", "").strip() or DEFAULT_ALLOWED_ACTORS
            allowed = {name.strip().lower() for name in raw_allowed.split(",") if name.strip()}
            actor = env_map.get("EVENT_COMMENT_ACTOR", "").strip()
            if not actor:
                comment_obj = payload.get("comment")
                for candidate in (
                    comment_obj.get("user") if isinstance(comment_obj, dict) else None,
                    payload.get("user"),
                    payload.get("sender"),
                ):
                    actor = _extract_login(candidate)
                    if actor:
                        break
            if not actor:
                actor = env_map.get("EVENT_ACTOR", "").strip()
            if not actor:
                actor = _extract_login(metadata.get("actor"))
            if not actor or actor.lower() not in allowed:
                print(f"Skipping Lite CI: comment actor {actor!r} is not in LITE_CI_ALLOWED_ACTORS", flush=True)
            else:
                if not re.fullmatch(r"[0-9a-f]{40}", head_sha):
                    fetcher = read_pr_head_sha if pr_head_fetcher is None else pr_head_fetcher
                    head_sha = fetcher(repo, pr_num)
                if not re.fullmatch(r"[0-9a-f]{40}", head_sha):
                    raise ValueError(f"Invalid PR head SHA: {head_sha!r}")
                authorized = True
                ref = f"refs/merge-requests/{pr_num}/head"
                sha = head_sha
    elif api_event in MANUAL_GITCODE_EVENTS and (not event_name or event_name in MANUAL_GITCODE_EVENTS):
        event_sha = (env_map.get("EVENT_SHA") or env_map.get("ATOMGIT_SHA") or "").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", event_sha):
            raise ValueError(f"Invalid manual dispatch SHA: {event_sha!r}")
        meta_sha = str(metadata.get("head_sha") or "").strip()
        if re.fullmatch(r"[0-9a-f]{40}", meta_sha) and meta_sha != event_sha:
            raise ValueError("manual dispatch SHA does not match run metadata")
        authorized = True
        ref = event_sha
        sha = event_sha
    else:
        print(
            "Skipping Lite CI: non-dispatch event without PR number "
            f"(api_event={api_event!r}, event_name={event_name!r})",
            flush=True,
        )

    result = {
        "authorized": "true" if authorized else "false",
        "ref": ref,
        "sha": sha,
        "pr_number": pr_num if authorized else "",
        "attempt": str(attempt),
    }
    print(
        f"Resolved target: authorized={result['authorized']} api_event={api_event!r} "
        f"event_name={event_name!r} ref={result['ref']} sha={result['sha']} "
        f"pr_number={result['pr_number']} attempt={result['attempt']}",
        flush=True,
    )
    return result


def resolve_current_gitcode_suite() -> tuple[str, bool]:
    payload = _read_event_payload()
    path = os.environ.get("ATOMGIT_EVENT_PATH")
    comment = os.environ.get("CI_EVENT_COMMENT", "")
    pr_number = os.environ.get("CI_PR_NUMBER", "").strip()
    is_pr_event = bool(pr_number) or _has_pr_or_comment_payload(payload)
    # ``inputs.suite`` may still hold its default on comment runs, so ignore it
    # whenever a PR number, comment, or PR webhook payload is present.
    manual = None if (comment.strip() or is_pr_event) else os.environ.get("CI_MANUAL_SUITE")
    print(
        f"event_path={bool(path)} pr_number={pr_number} manual={manual or ''} comment={comment[:80]!r}",
        flush=True,
    )
    return resolve_gitcode_suite(manual, payload, comment=comment, is_pr_event=is_pr_event)


def _deserialize_inspected_case(raw: object) -> OverrideDefinitions:
    if not isinstance(raw, dict):
        raise ValueError("inspected case entry must be an object")
    test_id = raw.get("test_id")
    if not isinstance(test_id, str) or not SAFE.fullmatch(test_id):
        raise ValueError(f"invalid inspected test_id: {test_id!r}")
    kind = raw.get("kind", "train")
    if kind not in {"train", "npu_smoke", "worker_probe"}:
        raise ValueError(f"invalid inspected kind for {test_id}: {kind!r}")
    nnodes = raw.get("nnodes")
    ngpu = raw.get("ngpu")
    if type(nnodes) is not int or type(ngpu) is not int:
        raise ValueError(f"invalid inspected topology for {test_id}")
    if kind == "worker_probe":
        if nnodes != 0 or ngpu != 0:
            raise ValueError(f"invalid worker_probe topology for {test_id}")
    elif nnodes < 1 or ngpu < 1:
        raise ValueError(f"invalid topology for {test_id}")
    label = raw.get("label", test_id)
    if not isinstance(label, str):
        raise ValueError(f"invalid inspected label for {test_id}")
    device = raw.get("device")
    if device is not None and not isinstance(device, str):
        raise ValueError(f"invalid inspected device for {test_id}")
    timeout = raw.get("timeout")
    if timeout is not None and (type(timeout) is not int or timeout < 1):
        raise ValueError(f"invalid inspected timeout for {test_id}")
    env_vars = raw.get("env_vars") or {}
    if not isinstance(env_vars, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in env_vars.items()
    ):
        raise ValueError(f"invalid inspected env_vars for {test_id}")
    ci_overrides = raw.get("ci_overrides") or {}
    if not isinstance(ci_overrides, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in ci_overrides.items()
    ):
        raise ValueError(f"invalid inspected ci_overrides for {test_id}")
    required_env = raw.get("required_env") or []
    if not isinstance(required_env, list) or any(not isinstance(item, str) for item in required_env):
        raise ValueError(f"invalid inspected required_env for {test_id}")
    return OverrideDefinitions(
        test_name=test_id,
        test_descr=label,
        nnodes=nnodes,
        ngpu=ngpu,
        timeout=timeout,
        device=device,
        ci_kind=kind,
        ci_overrides=dict(ci_overrides),
        env_vars=dict(env_vars),
        required_env=tuple(required_env),
    )


def _serialize_inspected_case(case: OverrideDefinitions) -> dict:
    return {
        "test_id": case.test_name,
        "ngpu": case.ngpu,
        "nnodes": case.nnodes,
        "env_vars": dict(case.env_vars or {}),
        "kind": case.ci_kind,
        "ci_overrides": dict(case.ci_overrides or {}),
        "label": case.test_descr,
        "timeout": case.timeout,
        "device": case.device,
        "required_env": list(case.required_env),
    }


def _cases_from_inspected_rows(
    rows: object,
    *,
    selector: str,
    trusted_source: bool,
) -> dict[str, tuple[OverrideDefinitions, dict]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty case list from source inspect")
    if len(rows) > MAX_INSPECTED_CASES:
        raise ValueError(f"too many inspected cases ({len(rows)} > {MAX_INSPECTED_CASES})")
    allowed_devices = SUITE_ALLOWED_DEVICES.get(selector) if not trusted_source else None
    seen: set[str] = set()
    resolved: dict[str, tuple[OverrideDefinitions, dict]] = {}
    for order, raw in enumerate(rows):
        case = _deserialize_inspected_case(raw)
        if case.test_name in seen:
            raise ValueError(f"duplicate inspected case {case.test_name}")
        seen.add(case.test_name)
        if not trusted_source:
            if allowed_devices is None:
                raise ValueError(f"unsupported untrusted suite selector {selector!r}")
            if case.ci_kind != "train":
                raise ValueError(f"untrusted suite {selector!r} only allows train cases, got {case.ci_kind!r}")
            if case.device not in allowed_devices:
                raise ValueError(f"case {case.test_name} device {case.device!r} is not allowed in suite {selector!r}")
        resolved[f"case_{order:03d}_{case.test_name}"] = (
            case,
            gitcode_case_config(case, allow_overrides=trusted_source),
        )
    return resolved


def _run_untrusted_source_inspect(source_dir: Path, selector: str) -> list[dict]:
    """Run ``inspect`` in an untrusted source checkout with a stripped environment."""
    resolved_source = source_dir.resolve()
    safe_env = {k: v for k, v in os.environ.items() if k in SOURCE_INSPECT_ENV_ALLOWLIST}
    safe_env["PYTHONPATH"] = str(resolved_source)
    safe_env["PYTHONDONTWRITEBYTECODE"] = "1"
    safe_env["PYTHONSAFEPATH"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-P",
            "-s",
            "-m",
            "tests.integration_tests.tools.lite_actions.entrypoint",
            "inspect",
            "--suite",
            selector,
        ],
        cwd=str(resolved_source),
        env=safe_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:400]
        raise ValueError(f"failed to inspect suite {selector!r} from source checkout: {detail}")
    if len(proc.stdout.encode("utf-8")) > MAX_INSPECTED_ARTIFACT_BYTES:
        raise ValueError("source inspect output exceeds size limit")
    try:
        rows = json.loads(proc.stdout, object_pairs_hook=_unique_json_object)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError("invalid JSON from source inspect") from exc
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty case list from source inspect")
    return rows


def inspect_source_cases(source_dir: Path, selector: str) -> dict[str, tuple[OverrideDefinitions, dict]]:
    """Inspect cases from an untrusted checkout in a token-stripped subprocess."""
    rows = _run_untrusted_source_inspect(source_dir, selector)
    return _cases_from_inspected_rows(rows, selector=selector, trusted_source=False)


def inspect_gitcode_source(source_dir: Path, output: Path, suite: str | None = None) -> Path:
    """Inspect untrusted PR cases in a zero-token prepare job and write a data artifact."""
    repo = os.environ["ATOMGIT_REPOSITORY"].strip()
    run_id = os.environ["ATOMGIT_RUN_ID"].strip()
    sha = (os.environ.get("CI_SOURCE_SHA") or os.environ.get("ATOMGIT_SHA") or "").strip()
    raw_attempt = (os.environ.get("CI_ATTEMPT") or os.environ.get("ATOMGIT_RUN_ATTEMPT") or "").strip()
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id)
        or not re.fullmatch(r"[0-9a-f]{40}", sha)
        or not re.fullmatch(r"[1-9][0-9]{0,9}", raw_attempt)
    ):
        raise ValueError("invalid GitCode inspect identity")
    attempt = int(raw_attempt)
    runner_attempt = os.environ.get("ATOMGIT_RUN_ATTEMPT", "").strip()
    if runner_attempt and int(runner_attempt) != attempt:
        raise ValueError("inconsistent GitCode run attempt")
    selector = gitcode_selector(suite)
    if selector not in SUITE_ALLOWED_DEVICES:
        raise ValueError(f"unsupported PR suite selector {selector!r}")
    resolved = inspect_source_cases(source_dir, selector)
    payload = {
        "schema": 1,
        "repo": repo,
        "run_id": run_id,
        "attempt": attempt,
        "sha": sha,
        "suite": selector,
        "cases": [_serialize_inspected_case(case) for case, _ in resolved.values()],
    }
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
    if len(encoded.encode("utf-8")) > MAX_INSPECTED_ARTIFACT_BYTES:
        raise ValueError("inspected cases artifact exceeds size limit")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(encoded, encoding="utf-8")
    summary = ", ".join(case.test_name for case, _ in resolved.values())
    print(f"Inspected {len(resolved)} PR case(s) to {output}: {summary}", flush=True)
    return output


def _download_gitcode_artifact_zip(repo: str, artifact_id: str, *, limit: int = MAX_INSPECTED_ARTIFACT_BYTES) -> bytes:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(artifact_id)):
        raise ValueError("invalid GitCode artifact ID")
    request = urllib.request.Request(
        f"https://api.gitcode.com/api/v8/repos/{repo}/actions/artifacts/{artifact_id}/zip",
        headers=read_headers(),
    )
    try:
        _open_no_redirect(request, timeout=20).close()
        raise ValueError("artifact download did not redirect")
    except urllib.error.HTTPError as exc:
        if exc.code != 302:
            raise
        location = exc.headers.get("Location", "")
    parsed = urllib.parse.urlsplit(location)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("invalid artifact redirect URL")
    download = urllib.request.Request(location, headers={"User-Agent": "lite-actions-gitcode-waiter"})
    with _open_no_redirect(download, timeout=60) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("artifact zip exceeds size limit")
    return data


def load_gitcode_inspected_artifact(
    *,
    repo: str,
    run_id: str,
    attempt: int,
    sha: str,
    selector: str,
) -> dict[str, tuple[OverrideDefinitions, dict]]:
    """Fetch and strictly validate the prepare job's inspected cases artifact."""
    artifact_name = f"lite-ci-inspected-{attempt}"
    list_url = f"https://api.gitcode.com/api/v8/repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100"
    matches = []
    for retry in range(4):
        request = urllib.request.Request(list_url, headers=read_headers())
        with _open_no_redirect(request, timeout=25) as response:
            found = json.load(response)
        artifacts = found.get("artifacts", []) if isinstance(found, dict) else []
        matches = [
            item
            for item in artifacts
            if isinstance(item, dict) and item.get("name") == artifact_name and item.get("workflow_run_id") == run_id
        ]
        if matches:
            break
        if retry < 3:
            time.sleep(3)
    if len(matches) != 1:
        raise ValueError(f"expected exactly 1 {artifact_name!r} artifact, found {len(matches)}")
    size_bytes = matches[0].get("size_bytes") or 0
    if not isinstance(size_bytes, int) or size_bytes <= 0 or size_bytes > MAX_INSPECTED_ARTIFACT_BYTES:
        raise ValueError("invalid or oversized inspected cases artifact")
    raw_zip = _download_gitcode_artifact_zip(repo, str(matches[0]["id"]), limit=MAX_INSPECTED_ARTIFACT_BYTES)
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        if len(names) != 1 or names[0].split("/")[-1] != INSPECTED_ARTIFACT_FILENAME or ".." in names[0].split("/"):
            raise ValueError("unexpected inspected artifact contents")
        info = archive.getinfo(names[0])
        if info.file_size > MAX_INSPECTED_ARTIFACT_BYTES:
            raise ValueError("inspected artifact member exceeds size limit")
        raw_json = archive.read(info)
    doc = json.loads(raw_json, object_pairs_hook=_unique_json_object)
    if not isinstance(doc, dict):
        raise ValueError("invalid inspected cases artifact document")
    expected_header = {
        "schema": 1,
        "repo": repo,
        "run_id": run_id,
        "attempt": attempt,
        "sha": sha,
        "suite": selector,
    }
    for key, expected in expected_header.items():
        if doc.get(key) != expected:
            raise ValueError(f"inspected artifact {key} mismatch")
    return _cases_from_inspected_rows(doc.get("cases"), selector=selector, trusted_source=False)


def load_gitcode_request_cases(
    request_path: Path,
    *,
    repo: str,
    run_id: str,
    attempt: int,
    sha: str,
) -> dict[str, tuple[OverrideDefinitions, dict]]:
    """Load and verify emitted request cases from JSON without importing PR code."""
    doc = json.loads(request_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("invalid request plan document")
    expected_header = {
        "schema": 3,
        "repo": repo,
        "run_id": run_id,
        "attempt": attempt,
        "sha": sha,
    }
    for key, expected in expected_header.items():
        if doc.get(key) != expected:
            raise ValueError(f"request plan {key} mismatch")
    recorded_digest = doc.get("plan_digest")
    unsigned = {k: v for k, v in doc.items() if k != "plan_digest"}
    computed_digest = hashlib.sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    if not isinstance(recorded_digest, str) or recorded_digest != computed_digest:
        raise ValueError("request plan digest mismatch")
    rows = doc.get("cases")
    if not isinstance(rows, list) or not rows:
        raise ValueError("request plan has no cases")
    cases: dict[str, tuple[OverrideDefinitions, dict]] = {}
    for item in rows:
        if not isinstance(item, dict):
            raise ValueError("invalid case entry in request plan")
        case_id = item.get("case_id")
        test_id = item.get("test_id")
        kind = item.get("kind")
        worker = item.get("worker")
        label = item.get("label", test_id)
        resources = item.get("resources")
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in cases
            or not isinstance(test_id, str)
            or not SAFE.fullmatch(test_id)
            or kind not in {"train", "npu_smoke", "worker_probe"}
            or not isinstance(worker, str)
            or not TRUSTED_WORKER_NAME.fullmatch(worker)
            or not isinstance(label, str)
            or not isinstance(resources, dict)
            or type(resources.get("nodes")) is not int
            or type(resources.get("devices_per_node")) is not int
        ):
            raise ValueError(f"invalid case entry in request plan: {case_id!r}")
        case = OverrideDefinitions(
            test_name=test_id,
            test_descr=label,
            ci_kind=kind,
            nnodes=resources["nodes"],
            ngpu=resources["devices_per_node"],
        )
        site = {
            "worker": worker,
            "target_pool": item.get("target_pool"),
            "docker": item.get("docker"),
        }
        cases[case_id] = (case, site)
    return cases


def emit_gitcode_request(
    output: Path,
    suite: str | None = None,
    *,
    source_dir: Path | None = None,
    from_inspected_artifact: bool = False,
) -> Path:
    if source_dir is not None and from_inspected_artifact:
        raise ValueError("cannot combine source_dir and from_inspected_artifact")
    repo, run_id, attempt, sha, metadata = gitcode_run_context()
    path = metadata.get("file_path")
    if not isinstance(path, str) or not path:
        raise ValueError("missing GitCode workflow path")
    selector = gitcode_selector(suite)
    if from_inspected_artifact:
        selected_cases = load_gitcode_inspected_artifact(
            repo=repo,
            run_id=run_id,
            attempt=attempt,
            sha=sha,
            selector=selector,
        )
    elif source_dir is not None:
        selected_cases = inspect_source_cases(source_dir, selector)
    else:
        selected_cases = gitcode_cases(selector)
    cases = []
    for order, (case_id, (case, site)) in enumerate(selected_cases.items()):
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


def is_blue_worker(site: dict) -> bool:
    """Only explicit blue workers may surface sanitized error excerpts."""
    worker = str(site.get("worker") or "")
    return worker == "blue" or worker.startswith("blue-")


def sanitize_public_line(line: str) -> str:
    """Defense-in-depth redaction for public PR comments (paths, IDs, internal IPs)."""
    text = _ANSI_RE.sub("", line).replace("\r", "")
    text = _RUN_REPO_PATH_RE.sub("<repo>/", text)
    text = _RUN_NODE_PATH_RE.sub("<run>/", text)
    text = _SHARE_USER_PATH_RE.sub("[REDACTED]", text)
    text = _EMP_ID_PATH_RE.sub("[REDACTED_USER]", text)
    text = _PRIVATE_IP_RE.sub("[REDACTED_IP]", text)
    return text


def gitcode_run_url(repo: str, run_id: str) -> str:
    return f"{GITCODE_WEB_BASE}/{repo}/actions/runs/{run_id}"


def _resolve_pr_number() -> str | None:
    raw = os.environ.get("CI_PR_NUMBER", "").strip()
    if not raw:
        return None
    if not re.fullmatch(r"[1-9][0-9]{0,9}", raw):
        print(f"Warning: ignoring invalid CI_PR_NUMBER {raw!r}", flush=True)
        return None
    return raw


def _comment_token() -> str:
    return os.environ.get("CI_COMMENT_TOKEN", "").strip() or os.environ.get("CI_GITCODE_TOKEN", "").strip()


def post_pr_comment(repo: str, pr_number: str | None, body: str, *, token: str | None = None) -> bool:
    """Best-effort PR comment post; never raises or alters CI exit status."""
    if not pr_number:
        return False
    auth = (token if token is not None else _comment_token()).strip()
    if not auth:
        print("Skipping PR comment: neither CI_COMMENT_TOKEN nor CI_GITCODE_TOKEN is set.", flush=True)
        return False
    url = f"{GITCODE_API_V5}/repos/{repo}/pulls/{pr_number}/comments"
    payload = json.dumps({"body": body}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "lite-actions-gitcode-reporter",
            "PRIVATE-TOKEN": auth,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            response.read()
        return True
    except urllib.error.HTTPError as exc:
        print(f"Warning: failed to post PR #{pr_number} comment: HTTP {exc.code}", flush=True)
        return False
    except OSError as exc:
        print(f"Warning: failed to post PR #{pr_number} comment: {type(exc).__name__}", flush=True)
        return False


def format_start_comment(*, repo: str, run_id: str, suite: str, sha: str) -> str:
    run_url = gitcode_run_url(repo, run_id)
    return "\n".join(
        [
            f"<!-- lite-ci:start run_id={run_id} suite={suite} sha={sha} -->",
            f"| 🚀 lite-ci {suite} 流水线已启动 |",
            "| --- |",
            f"| 📋 执行详情: [点击查看流水线]({run_url}) · Commit: `{sha[:8]}` |",
        ]
    )


def notify_gitcode_start(suite: str | None = None) -> int:
    pr_number = _resolve_pr_number()
    if not pr_number:
        print("No PR number in environment; skipping start PR comment.", flush=True)
        return 0
    repo = os.environ.get("ATOMGIT_REPOSITORY", "").strip()
    run_id = os.environ.get("ATOMGIT_RUN_ID", "").strip()
    sha = (os.environ.get("CI_SOURCE_SHA") or os.environ.get("ATOMGIT_SHA") or "").strip()
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id)
        or not re.fullmatch(r"[0-9a-f]{40}", sha)
    ):
        print("Warning: invalid GitCode run identity; skipping start PR comment.", flush=True)
        return 0
    selected_suite = gitcode_selector(suite)
    body = format_start_comment(repo=repo, run_id=run_id, suite=selected_suite, sha=sha)
    post_pr_comment(repo, pr_number, body)
    return 0


def _format_duration(seconds: float) -> str:
    total = max(0, round(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m {total % 60:02d}s"
    return f"{total // 3600}h {(total % 3600) // 60:02d}m {total % 60:02d}s"


def _escape_table_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|").replace("`", "'")


def _case_passed(result: dict | None) -> bool:
    return (
        result is not None
        and result.get("status") == "PASS"
        and type(result.get("exit_code")) is int
        and result["exit_code"] == 0
        and result.get("cleanup_verified") is True
    )


def _summarize_blue_failure(
    result: dict | None,
    sanitized_lines: list[str],
    *,
    offline: bool,
    timed_out: bool,
) -> str:
    if offline:
        return "Worker 离线（未在超时时间内收到 ACK）"
    if timed_out:
        return "等待结果超时"
    if result is None:
        return "未收到执行结果"
    non_empty = [line.strip() for line in sanitized_lines if line.strip()]
    if non_empty:
        exc_matches = [line for line in non_empty if _EXC_LINE_RE.search(line)]
        preferred = [line for line in exc_matches if not _WRAPPER_EXC_RE.search(line)]
        chosen = (preferred or exc_matches)[-1] if exc_matches else None
        if chosen is None:
            for line in reversed(non_empty):
                if not _DECORATION_LINE_RE.match(line):
                    chosen = line
                    break
        chosen = chosen or non_empty[-1]
        cleaned = _escape_table_cell(chosen)
        if len(cleaned) > 120:
            cleaned = cleaned[:117] + "..."
        return f"`{cleaned}`"
    status = str(result.get("status") or "UNKNOWN")
    rc = result.get("exit_code")
    if status == "PASS" and result.get("cleanup_verified") is not True:
        return "清理校验未通过 (cleanup_verified=False)"
    if status == "TIMED_OUT":
        return "执行超时（未返回日志片段）"
    if status == "RESOURCE_TIMEOUT":
        return "等待 NPU 资源超时"
    if status == "INFRA_ERROR":
        return f"环境异常 (rc={rc}，未返回日志片段)"
    return f"执行失败 (status={status}, rc={rc}，未返回报错片段)"


def format_result_comment(
    *,
    repo: str,
    run_id: str,
    suite: str,
    sha: str,
    cases: dict,
    results: dict,
    offline: dict,
    elapsed_seconds: float,
    timed_out: bool = False,
    error_message: str | None = None,
) -> str:
    rows = []
    failure_blocks = []
    passed = 0
    all_blue = bool(cases) and all(is_blue_worker(site) for _, site in cases.values())

    for case_id, (case, site) in cases.items():
        case_name = case.test_name
        blue = is_blue_worker(site)
        result = results.get(case_id)
        is_offline = case_id in offline
        if _case_passed(result):
            passed += 1
            rows.append(f"| `{case_name}` | ✅ PASS | - |")
            continue

        if is_offline:
            status_cell = "❌ OFFLINE"
            status_label = "OFFLINE"
        elif result is None and timed_out:
            status_cell = "⏱️ TIMEOUT"
            status_label = "TIMEOUT"
        elif result is None:
            status_cell = "❌ ERROR"
            status_label = "ERROR"
        else:
            raw_status = str(result.get("status") or "FAIL")
            if raw_status in ("TIMED_OUT", "RESOURCE_TIMEOUT"):
                status_cell = f"⏱️ {raw_status}"
                status_label = raw_status
            elif raw_status == "PASS":
                status_cell = "❌ FAIL"
                status_label = "FAIL"
            else:
                status_cell = f"❌ {raw_status}"
                status_label = raw_status

        if not blue:
            # Yellow (or unknown) zone: strictly report pass/fail only, never emit log text.
            rows.append(f"| `{case_name}` | {status_cell} | 黄区用例仅反馈执行状态 |")
            continue

        raw_lines = (result or {}).get("last_20_lines") or []
        sanitized = [sanitize_public_line(line) for line in raw_lines]
        while sanitized and not sanitized[0].strip():
            sanitized.pop(0)
        while sanitized and not sanitized[-1].strip():
            sanitized.pop()
        reason_cell = _summarize_blue_failure(
            result,
            sanitized,
            offline=is_offline,
            timed_out=(result is None and timed_out),
        )
        rows.append(f"| `{case_name}` | {status_cell} | {reason_cell} |")
        if sanitized:
            rc = (result or {}).get("exit_code")
            excerpt = "\n".join(sanitized).replace("```", "` ` `")
            rc_part = f", rc={rc}" if rc is not None else ""
            summary_tag = f"🔍 报错片段：<code>{case_name}</code>（<code>{status_label}</code>{rc_part}）"
            failure_blocks.append(
                "\n".join(
                    [
                        "<details>",
                        f"<summary>{summary_tag}</summary>",
                        "",
                        "```text",
                        excerpt,
                        "```",
                        "",
                        "</details>",
                    ]
                )
            )

    total = len(cases)
    all_passed = passed == total and not offline and not timed_out and not error_message
    icon = "✅" if all_passed else "❌"
    run_url = gitcode_run_url(repo, run_id)
    marker = (
        f"<!-- lite-ci:result run_id={run_id} suite={suite} sha={sha} "
        f"passed={passed} total={total} status={'PASS' if all_passed else 'FAIL'} -->"
    )
    lines = [
        marker,
        f"### {icon} lite-ci {suite} 执行结果（{passed}/{total} 通过）",
        f"> 📋 执行详情: [点击查看流水线]({run_url}) · Commit: `{sha[:8]}` · 耗时: {_format_duration(elapsed_seconds)}",
    ]
    if error_message:
        note = sanitize_public_line(error_message) if all_blue else "结果校验异常，请查看流水线日志"
        lines.append(f"> ⚠️ {note}")
    lines.extend(["", "| Case | 状态 | 失败原因 |", "| --- | --- | --- |", *rows])

    body = "\n".join(lines)
    if failure_blocks:
        for block in failure_blocks:
            candidate = body + "\n\n" + block
            if len(candidate) <= MAX_PR_COMMENT_CHARS:
                body = candidate
            else:
                body += "\n\n> ⚠️ 报错片段过长，已省略剩余用例，请查看流水线日志。"
                break
    return body


def wait_catalog(suite: str | None = None, *, request_path: Path | None = None):
    repo, run_id, attempt, sha, metadata = gitcode_run_context()
    request_attempt = os.environ.get("CI_REQUEST_ATTEMPT")
    if request_attempt is not None and int(request_attempt) != attempt:
        raise ValueError("GitCode attempt changed after publishing the request")
    author = os.environ.get("CI_RESULT_AUTHORS", "")
    result_authors(author)
    dispatch_id = dispatch_identity(metadata)
    selected_suite = gitcode_selector(suite)
    if request_path is not None:
        cases = load_gitcode_request_cases(request_path, repo=repo, run_id=run_id, attempt=attempt, sha=sha)
    else:
        cases = gitcode_cases(selected_suite)
    pr_number = _resolve_pr_number()
    ack_timeout = int(os.environ.get("CI_ACK_TIMEOUT_SECONDS", "180"))
    start = time.monotonic()
    ack_deadline = start + ack_timeout
    default_wait = 16800 if any(case.ci_kind == "train" for case, _ in cases.values()) else 10800
    deadline = start + int(os.environ.get("CI_WAIT_TIMEOUT_SECONDS") or default_wait)
    displayed = set()
    acked = set()
    offline = {}
    latest_results = {}

    def _report(*, results_map: dict, timed_out: bool = False, error_message: str | None = None) -> None:
        report = format_result_comment(
            repo=repo,
            run_id=run_id,
            suite=selected_suite,
            sha=sha,
            cases=cases,
            results=results_map,
            offline=offline,
            elapsed_seconds=time.monotonic() - start,
            timed_out=timed_out,
            error_message=error_message,
        )
        post_pr_comment(repo, pr_number, report)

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
                _report(results_map=latest_results, error_message=str(exc))
                return 1
            latest_results = results
            acked.update(
                acked_cases(comments, cases, author=author, run_id=run_id, attempt=attempt, dispatch_id=dispatch_id)
            )
            acked.update(results)
            for case_id, result in results.items():
                offline.pop(case_id, None)
                if case_id not in displayed:
                    print(f"CASE {case_id}: {result['status']} rc={result.get('exit_code')}", flush=True)
                    if is_blue_worker(cases[case_id][1]):
                        for line in result["last_20_lines"]:
                            print(sanitize_public_line(line), flush=True)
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
                passed = sum(1 for result in results.values() if _case_passed(result))
                failed = len(results) - passed
                print(
                    f"SUMMARY: total={len(cases)} pass={passed} fail={failed} worker_offline={len(offline)}",
                    flush=True,
                )
                _report(results_map=results)
                return 0 if passed == len(cases) and not offline else 1
        print("Waiting for Lite Actions results.", flush=True)
        time.sleep(10)
    print("Timed out waiting for Lite Actions results", flush=True)
    _report(results_map=latest_results, timed_out=True)
    return 1


def compact_failure(test: OverrideDefinitions, exc: BaseException) -> str:
    """One whitespace-collapsed line that survives the Worker result budget."""
    detail = " ".join(f"{type(exc).__name__}: {exc}".split())
    line = f"CI_FAILURE {test.test_name}: {detail}"
    return line[:260]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase",
        choices=(
            "inspect",
            "launch",
            "verify",
            "wait-gitcode",
            "emit-gitcode-request",
            "inspect-gitcode-source",
            "resolve-gitcode-target",
            "resolve-gitcode-suite",
            "notify-gitcode-start",
        ),
    )
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--test-id")
    sel.add_argument("--suite")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--source-dir", type=Path)
    p.add_argument("--request", type=Path)
    p.add_argument("--from-inspected-artifact", action="store_true")
    a = p.parse_args()
    if a.phase == "resolve-gitcode-target":
        if (
            a.test_id is not None
            or a.suite is not None
            or a.output_dir is not None
            or a.output is not None
            or a.source_dir is not None
            or a.request is not None
            or a.from_inspected_artifact
        ):
            p.error("resolve-gitcode-target accepts no selector arguments")
        try:
            target = resolve_gitcode_target()
        except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Target resolve error: {exc}", flush=True)
            return 1
        for key in ("authorized", "ref", "sha", "pr_number", "attempt"):
            val = target[key]
            if "\n" in val or "\r" in val:
                print(f"Target resolve error: invalid newline in {key}", flush=True)
                return 1
            print(f"{key}={val}", flush=True)
        return 0
    if a.phase == "resolve-gitcode-suite":
        if (
            a.test_id is not None
            or a.suite is not None
            or a.output_dir is not None
            or a.output is not None
            or a.source_dir is not None
            or a.request is not None
            or a.from_inspected_artifact
        ):
            p.error("resolve-gitcode-suite accepts no selector arguments")
        try:
            suite, enabled = resolve_current_gitcode_suite()
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Suite resolve error: {exc}", flush=True)
            return 1
        print(f"suite={suite}", flush=True)
        print(f"enabled={'true' if enabled else 'false'}", flush=True)
        return 0
    if a.phase == "notify-gitcode-start":
        if (
            a.test_id is not None
            or a.output_dir is not None
            or a.output is not None
            or a.source_dir is not None
            or a.request is not None
            or a.from_inspected_artifact
        ):
            p.error("notify-gitcode-start accepts only optional --suite")
        return notify_gitcode_start(suite=a.suite)
    if a.phase == "inspect-gitcode-source":
        if (
            a.output is None
            or a.source_dir is None
            or a.test_id is not None
            or a.output_dir is not None
            or a.request is not None
            or a.from_inspected_artifact
        ):
            p.error("inspect-gitcode-source requires --source-dir and --output (and optional --suite)")
        inspect_gitcode_source(a.source_dir, a.output, suite=a.suite)
        return 0
    if a.phase == "emit-gitcode-request":
        if (
            a.output is None
            or a.test_id is not None
            or a.output_dir is not None
            or a.request is not None
            or (a.source_dir is not None and a.from_inspected_artifact)
        ):
            p.error(
                "emit-gitcode-request requires --output "
                "(and optional --suite / --source-dir / --from-inspected-artifact)"
            )
        emit_gitcode_request(
            a.output,
            suite=a.suite,
            source_dir=a.source_dir,
            from_inspected_artifact=a.from_inspected_artifact,
        )
        return 0
    if a.phase == "wait-gitcode":
        if (
            a.test_id is not None
            or a.output_dir is not None
            or a.output is not None
            or a.source_dir is not None
            or a.from_inspected_artifact
        ):
            p.error("wait-gitcode accepts only optional --suite / --request")
        try:
            return wait_catalog(suite=a.suite, request_path=a.request)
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
    for name, value in (test.env_vars or {}).items():
        os.environ.setdefault(name, value)
    runner = _load_runner()

    try:
        if test.nnodes == 1:
            if a.phase == "launch":
                runner.run_single(test, output_dir=a.output_dir)
            elif hasattr(runner, "verify"):
                runner.verify(test, output_dir=a.output_dir)
        else:
            runner.run_distributed(test, phase=a.phase, output_dir=a.output_dir)
    except Exception as exc:
        # The Yellow Worker drops an oversized result comment wholesale, which
        # is exactly what a raw multi-line traceback produces. Print one short
        # line so the bounded comment keeps the real reason, and leave the
        # complete traceback next to the case output.
        a.output_dir.mkdir(parents=True, exist_ok=True)
        (a.output_dir / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(compact_failure(test, exc), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
