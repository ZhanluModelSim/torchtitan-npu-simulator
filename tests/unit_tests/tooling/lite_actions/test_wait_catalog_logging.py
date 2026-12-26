# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for wait_catalog logging, heartbeat cadence, and timeout summary."""

from __future__ import annotations

import json

import pytest

from tests.integration_tests import OverrideDefinitions
from tests.integration_tests.tools.lite_actions import entrypoint

pytestmark = pytest.mark.tooling

_SHA = "a" * 40
_RUN = "run_1"
_DISP = "disp_1"


def _case(name: str, worker: str) -> tuple[OverrideDefinitions, dict]:
    return (OverrideDefinitions(test_name=name, ci_kind="train", nnodes=1, ngpu=8), {"worker": worker})


def _ack(case_id: str, worker: str) -> dict:
    payload = {
        "run_id": _RUN,
        "attempt": 1,
        "dispatch_id": _DISP,
        "case_id": case_id,
        "worker": worker,
        "state": "RUNNING",
    }
    return {"user": {"login": "bot"}, "body": f"Lite-CI-PROGRESS {json.dumps(payload)}"}


def _res(case_id: str, test_id: str, worker: str, status: str, rc: int, lines: list[str] | None = None) -> dict:
    payload = {
        "schema": 3,
        "run_id": _RUN,
        "attempt": 1,
        "sha": _SHA,
        "dispatch_id": _DISP,
        "case_id": case_id,
        "test_id": test_id,
        "worker": worker,
        "status": status,
        "exit_code": rc,
        "cleanup_verified": True,
        "last_20_lines": lines or [],
        "diagnostics": [],
    }
    return {"user": {"login": "bot"}, "body": f"Lite-CI-V3 {_RUN}:1:{_DISP}:{case_id}\n{json.dumps(payload)}"}


def _run_wait(monkeypatch, capsys, cases, comments_at, *, wait_timeout: int = 600):
    now = [0.0]
    monkeypatch.setenv("CI_RESULT_AUTHORS", "bot")
    monkeypatch.delenv("CI_REQUEST_ATTEMPT", raising=False)
    monkeypatch.setenv("CI_WAIT_TIMEOUT_SECONDS", str(wait_timeout))
    monkeypatch.setattr(entrypoint, "gitcode_run_context", lambda: ("cann/torchtitan-npu", _RUN, 1, _SHA, {}))
    monkeypatch.setattr(entrypoint, "dispatch_identity", lambda _meta: _DISP)
    monkeypatch.setattr(entrypoint, "gitcode_cases", lambda _suite: cases)
    monkeypatch.setattr(entrypoint, "read_comments", lambda _r, _s: comments_at(now[0]))
    monkeypatch.setattr(entrypoint.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(entrypoint.time, "sleep", lambda sec: now.__setitem__(0, now[0] + sec))
    return entrypoint.wait_catalog("nightly"), capsys.readouterr().out


def test_wait_catalog_event_driven_logging_and_3min_heartbeat(monkeypatch, capsys):
    cases = {"case_000_a3": _case("dsv4_a3", "yellow"), "case_001_a5": _case("dsv4_a5", "blue")}

    def comments_at(t: float) -> list[dict]:
        items = [_ack("case_000_a3", "yellow"), _ack("case_001_a5", "blue")] if t >= 10 else []
        if t >= 220:
            items.append(_res("case_000_a3", "dsv4_a3", "yellow", "FAIL", 1, ["SECRET_YELLOW_LINE"]))
        if t >= 240:
            items.append(_res("case_001_a5", "dsv4_a5", "blue", "PASS", 0, ["blue line 10.1.2.3"]))
        return items

    rc, out = _run_wait(monkeypatch, capsys, cases, comments_at)
    lines = out.splitlines()
    assert rc == 1
    assert lines[0] == "Waiting for Lite Actions (suite=nightly, total=2): case_000_a3, case_001_a5"
    assert "Waiting for Lite Actions results." not in out
    assert sum(line.startswith("ACK ") for line in lines) == 2
    heartbeats = [line for line in lines if line.startswith("HEARTBEAT ")]
    assert len(heartbeats) == 1
    assert "elapsed=3m10s: done=0/2 (pass=0 fail=0 offline=0) running=2 pending_ack=0" in heartbeats[0]
    assert "SECRET_YELLOW_LINE" not in out
    assert "  | blue line [REDACTED_IP]" in lines
    assert "SUMMARY: total=2 pass=1 fail=1 worker_offline=0 elapsed=4m00s" in lines


def test_wait_catalog_timeout_summary_counts_unresolved_cases(monkeypatch, capsys):
    cases = {"case_000_pass": _case("dsv4_a3", "yellow"), "case_001_stuck": _case("dsv41_a3", "yellow")}

    def comments_at(t: float) -> list[dict]:
        items = [_ack("case_000_pass", "yellow"), _ack("case_001_stuck", "yellow")] if t >= 10 else []
        if t >= 30:
            items.append(_res("case_000_pass", "dsv4_a3", "yellow", "PASS", 0))
        return items

    rc, out = _run_wait(monkeypatch, capsys, cases, comments_at, wait_timeout=120)
    lines = out.splitlines()
    assert rc == 1
    assert "Timed out waiting for Lite Actions results" in lines
    assert "  [TIMEOUT] case_001_stuck" in lines
    assert "SUMMARY: total=2 pass=1 fail=0 worker_offline=0 timeout=1 elapsed=2m00s" in lines
