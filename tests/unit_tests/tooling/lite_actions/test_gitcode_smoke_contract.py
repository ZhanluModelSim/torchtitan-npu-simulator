# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contract checks for GitCode request delivery and result collection."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.integration_tests import OverrideDefinitions
from tests.integration_tests.tools.lite_actions import entrypoint
from tests.integration_tests.tools.lite_actions.suites import case_ids

pytestmark = pytest.mark.tooling

SHA = "a" * 40
DISPATCH = "dispatch_100"


@pytest.fixture
def gitcode_run(monkeypatch):
    for key, value in {
        "ATOMGIT_REPOSITORY": "team/model",
        "ATOMGIT_RUN_ID": "run-id",
        "ATOMGIT_RUN_ATTEMPT": "",
        "CI_SOURCE_SHA": SHA,
        "CI_RESULT_AUTHORS": "blue-worker, yellow-worker",
        "CI_ACK_TIMEOUT_SECONDS": "10",
        "CI_WAIT_TIMEOUT_SECONDS": "30",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("CI_SUITE", "CI_SMOKE_PROFILE", "CI_REQUEST_ATTEMPT", "CI_TARGET_TEST_ID"):
        monkeypatch.delenv(key, raising=False)
    metadata = {
        "attempt": 2,
        "file_path": ".gitcode/workflows/dispatcher_smoke.yml",
        "stages": [{"jobs": [{"name": "Dispatcher Smoke", "last_dispatch_id": "dispatch", "start_time": 100}]}],
    }
    monkeypatch.setattr(entrypoint, "read_run_metadata", lambda repo, run_id: metadata)


@pytest.mark.parametrize("selector", ["dispatch_smoke", "pr", "nightly"])
def test_emit_schema_three_request(tmp_path, gitcode_run, selector):
    output = tmp_path / "ci-request.json"
    entrypoint.emit_gitcode_request(output, suite=selector)
    first = output.read_bytes()
    entrypoint.emit_gitcode_request(output, suite=selector)
    assert output.read_bytes() == first
    plan = json.loads(first)
    assert (plan["schema"], plan["attempt"], plan["sha"], plan["workflow"]) == (3, 2, SHA, "dispatcher_smoke.yml")
    assert plan["defaults"] == {"worker": "", "target_pool": "", "docker": ""}
    digest = plan.pop("plan_digest")
    assert (
        digest
        == hashlib.sha256(
            json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
    )

    names = entrypoint.SMOKE_PROFILES[selector] if selector == "dispatch_smoke" else case_ids(selector)
    assert [row["test_id"] for row in plan["cases"]] == list(names)
    assert [row["case_id"] for row in plan["cases"]] == [f"case_{i:03d}_{name}" for i, name in enumerate(names)]
    cases = entrypoint.catalog()
    for row in plan["cases"]:
        if row["kind"] == "worker_probe":
            assert row["docker"] is row["target_pool"] is None
            assert row["resources"] == {"nodes": 0, "devices_per_node": 0}
            assert "env_vars" not in row
        elif row["kind"] == "npu_smoke":
            expected_site = (
                ("yellow", "a3_shared_yellow", None)
                if row["test_id"] == "dispatch_smoke_yellow_a3_8p"
                else ("blue", "a3_shared_blue", None)
            )
            assert (row["worker"], row["target_pool"], row["docker"]) == expected_site
            assert "ASCEND_SET_ENV_PATH" not in row["env_vars"]
        elif row["kind"] == "train":
            case = cases[row["test_id"]]
            expected_device = {"a3": "yellow", "a5": "yellow"}[case.device]
            assert (row["worker"], row["target_pool"], row["docker"]) == (
                expected_device,
                f"{case.device}_shared_{expected_device}",
                None,
            )
            # Container bindings and asset paths belong to the Worker site, so a
            # model case must never ship them in its own env_vars.
            assert not (entrypoint.SITE_OWNED_ENV & set(row["env_vars"]))
            assert all(row["env_vars"].get(name) for name in case.required_env if name not in entrypoint.SITE_OWNED_ENV)


def test_gitcode_case_config_validates_model_env_and_docker_override():
    base_kwargs = {
        "test_name": "custom_train_case",
        "test_descr": "custom training case",
        "device": "a5",
        "nnodes": 1,
        "ngpu": 8,
        "ci_kind": "train",
        "required_env": ("ASCEND_SET_ENV_PATH", "HF_ASSETS_PATH", "DATASET_PATH"),
        "env_vars": {},
    }
    with pytest.raises(ValueError, match="missing required env DATASET_PATH"):
        entrypoint.gitcode_case_config(OverrideDefinitions(**base_kwargs))

    with_override = OverrideDefinitions(
        **{
            **base_kwargs,
            "env_vars": {"DATASET_PATH": "tests/assets/c4_test"},
            "ci_overrides": {"docker": "custom-container"},
        }
    )
    config = entrypoint.gitcode_case_config(with_override)
    assert (config["worker"], config["target_pool"], config["docker"]) == (
        "yellow",
        "a5_shared_yellow",
        "custom-container",
    )
    assert config["env_vars"] == {"DATASET_PATH": "tests/assets/c4_test"}

    bad_device = SimpleNamespace(
        test_name="bad_device_case",
        test_descr="bad device",
        device="a9",
        nnodes=1,
        ngpu=8,
        ci_kind="train",
        ci_overrides={},
        required_env=(),
        env_vars={},
    )
    with pytest.raises(ValueError, match="unsupported GitCode device a9"):
        entrypoint.gitcode_case_config(bad_device)


def result_comment(row, *, author=None, **overrides):
    result = {
        "run_id": "run-id",
        "attempt": 2,
        "dispatch_id": DISPATCH,
        "sha": SHA,
        "case_id": row["case_id"],
        "test_id": row["test_id"],
        "worker": row["worker"],
        "status": "PASS",
        "exit_code": 0,
        "cleanup_verified": True,
        "diagnostics": ["worker result details"],
        **overrides,
    }
    marker = f"Lite-CI-V3 run-id:{result['attempt']}:{result['dispatch_id']}:{row['case_id']}"
    return {
        "body": f"{marker}\n{json.dumps(result)}",
        "user": {"login": author or f"{row['worker']}-worker"},
    }


def test_read_headers_use_run_token_only_when_present(monkeypatch):
    monkeypatch.delenv("CI_GITCODE_TOKEN", raising=False)
    assert "PRIVATE-TOKEN" not in entrypoint.read_headers()
    monkeypatch.setenv("CI_GITCODE_TOKEN", "run-token")
    headers = entrypoint.read_headers()
    assert headers["PRIVATE-TOKEN"] == "run-token"
    assert headers["Accept"] == "application/json"


def test_waiter_passes_when_all_expected_cases_succeed(tmp_path, gitcode_run, monkeypatch):
    output = tmp_path / "ci-request.json"
    entrypoint.emit_gitcode_request(output, suite="dispatch_smoke")
    rows = json.loads(output.read_text())["cases"]
    comments = [result_comment(row) for row in rows]
    calls = {"count": 0}

    def read(repo, sha):
        calls["count"] += 1
        if calls["count"] == 1:
            raise entrypoint.CommentReadError("invalid comment response")
        return comments

    now = 0

    def advance(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(entrypoint, "read_comments", read)
    monkeypatch.setattr(entrypoint.time, "monotonic", lambda: now)
    monkeypatch.setattr(entrypoint.time, "sleep", advance)
    assert entrypoint.wait_catalog() == 0
    assert calls["count"] == 2


def test_train_case_env_never_ships_site_owned_keys():
    case = OverrideDefinitions(
        test_name="site_env_leak_case",
        test_descr="site-owned vars must be stripped",
        device="a3",
        nnodes=1,
        ngpu=8,
        ci_kind="train",
        required_env=("ASCEND_SET_ENV_PATH", "HF_ASSETS_PATH", "DATASET_PATH"),
        env_vars={
            "ASCEND_SET_ENV_PATH": "/data/site/set_env.sh",
            "HF_ASSETS_PATH": "/data/site/tokenizer",
            "DATASET_PATH": "tests/assets/c4_test",
        },
    )
    config = entrypoint.gitcode_case_config(case)
    assert config["docker"] is None
    assert config["env_vars"] == {"DATASET_PATH": "tests/assets/c4_test"}


def test_distributed_runner_launches_torchrun_with_cluster_env(tmp_path, monkeypatch):
    from tests.integration_tests.tools.lite_actions import runner
    from tests.integration_tests.training_cases import dispatch_smoke

    case = next(case for case in dispatch_smoke.build_smoke_list() if case.test_name == "dispatch_smoke_16p")
    environment = {
        "NNODES": "2",
        "NGPU": "8",
        "NODE_RANK": "1",
        "NODE_IPS": "10.0.0.1,10.0.0.2",
        "MASTER_PORT": "16000",
        "HCCL_IF_BASE_PORT": "20000",
        "HCCL_HOST_SOCKET_PORT_RANGE": "24000-24063",
        "HCCL_NPU_SOCKET_PORT_RANGE": "28000-28063",
        "LITE_CI_JOB_ID": "worker-job",
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    runner.run_distributed(case, phase="launch", output_dir=tmp_path / "smoke")
    command, options = calls[0]
    assert command[-2:] == ["-m", "tests.integration_tests.training_cases.dispatch_smoke"]
    assert command[command.index("--nnodes") + 1] == "2"
    assert command[command.index("--nproc-per-node") + 1] == "8"
    assert command[command.index("--node-rank") + 1] == "1"
    assert command[command.index("--master-addr") + 1] == "10.0.0.1"
    assert command[command.index("--master-port") + 1] == "16000"
    assert {key: options["env"][key] for key in environment if key.startswith("HCCL_")} == {
        key: value for key, value in environment.items() if key.startswith("HCCL_")
    }


@pytest.mark.parametrize(
    ("mode", "expected", "elapsed"),
    [
        ("pass", 0, 0),
        ("failed", 1, 0),
        ("cleanup_failed", 1, 0),
        ("wrong_worker", 1, 0),
        ("conflicting_diagnostics", 1, 0),
        ("offline", 1, 10),
        ("ack_without_result", 1, 30),
    ],
)
def test_waiter_result_and_deadline_contract(tmp_path, gitcode_run, monkeypatch, capsys, mode, expected, elapsed):
    output = tmp_path / "ci-request.json"
    entrypoint.emit_gitcode_request(output)
    rows = json.loads(output.read_text())["cases"]
    npu = next(row for row in rows if row["kind"] == "npu_smoke")
    comments = [
        result_comment(npu, author="unused-worker", status="FAIL"),
        result_comment(npu, sha="b" * 40, status="FAIL"),
        result_comment(npu, attempt=1, status="FAIL"),
        result_comment(npu, dispatch_id="old", status="FAIL"),
    ]
    if mode not in {"offline", "ack_without_result"}:
        changes = {
            "failed": {"status": "FAIL", "exit_code": 1},
            "cleanup_failed": {"cleanup_verified": False},
            "wrong_worker": {"worker": "yellow"},
        }.get(mode, {})
        comments.extend(result_comment(row, **(changes if row == npu else {})) for row in rows)
    if mode == "conflicting_diagnostics":
        comments.append(result_comment(npu, diagnostics=["different worker result"]))
    if mode == "ack_without_result":
        progress = {
            "run_id": "run-id",
            "attempt": 2,
            "dispatch_id": DISPATCH,
            "case_id": npu["case_id"],
            "worker": npu["worker"],
        }
        comments.append({"body": "Lite-CI-PROGRESS " + json.dumps(progress), "user": {"login": "blue-worker"}})

    now = 0

    def sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(entrypoint.time, "monotonic", lambda: now)
    monkeypatch.setattr(entrypoint.time, "sleep", sleep)
    monkeypatch.setattr(entrypoint, "read_comments", lambda repo, sha: comments)
    monkeypatch.setenv("CI_REQUEST_ATTEMPT", "2")
    assert entrypoint.wait_catalog() == expected
    assert now == elapsed
    if mode == "pass":
        assert "worker result details" in capsys.readouterr().out


@pytest.mark.parametrize(("suite", "expected_wait"), [("dispatch_smoke", 10800), ("pr", 16800)])
def test_waiter_defaults_timeout_by_suite_kind(gitcode_run, monkeypatch, suite, expected_wait):
    monkeypatch.delenv("CI_WAIT_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("CI_ACK_TIMEOUT_SECONDS", "20000")
    now = 0

    def advance(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(entrypoint.time, "monotonic", lambda: now)
    monkeypatch.setattr(entrypoint.time, "sleep", advance)
    monkeypatch.setattr(entrypoint, "read_comments", lambda repo, sha: [])
    assert entrypoint.wait_catalog(suite=suite) == 1
    assert now == expected_wait


def test_waiter_rejects_attempt_changed_since_publish(gitcode_run, monkeypatch):
    monkeypatch.setenv("CI_REQUEST_ATTEMPT", "1")
    with pytest.raises(ValueError, match="attempt changed"):
        entrypoint.wait_catalog()


def test_lite_actions_env_defaults(gitcode_run, monkeypatch):
    env_file = Path(__file__).resolve().parents[4] / ".ci" / "lite_actions.env"
    values = {}
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        values[key] = value
    authors = [author.strip() for author in values.get("LITE_CI_RESULT_AUTHORS", "").split(",") if author.strip()]
    assert authors

    monkeypatch.setenv("CI_RESULT_AUTHORS", "")
    monkeypatch.setenv("CI_RESULT_AUTHOR", "legacy-worker")
    with pytest.raises(ValueError, match="missing result author"):
        entrypoint.wait_catalog()


def test_target_test_id_routes_worker_without_changing_pool(tmp_path, gitcode_run, monkeypatch, capsys):
    monkeypatch.setenv("CI_TARGET_TEST_ID", "id231241244")

    dispatch_output = tmp_path / "dispatch.json"
    entrypoint.emit_gitcode_request(dispatch_output, suite="dispatch_smoke")
    dispatch_rows = json.loads(dispatch_output.read_text())["cases"]
    assert all(row["worker"] in {"blue-test-id231241244", "yellow-test-id231241244"} for row in dispatch_rows)
    npu_rows = [row for row in dispatch_rows if row["kind"] == "npu_smoke"]
    assert {(row["worker"], row["target_pool"]) for row in npu_rows} == {
        ("blue-test-id231241244", "a3_shared_blue"),
        ("yellow-test-id231241244", "a3_shared_yellow"),
    }
    npu_row = npu_rows[0]
    assert npu_row["target_pool"] == "a3_shared_blue"

    pr_output = tmp_path / "pr.json"
    entrypoint.emit_gitcode_request(pr_output, suite="pr")
    pr_rows = json.loads(pr_output.read_text())["cases"]
    assert all(row["worker"] in {"blue-test-id231241244", "yellow-test-id231241244"} for row in pr_rows)
    assert any(row["target_pool"] == "a3_shared_yellow" for row in pr_rows)
    assert any(row["target_pool"] == "a5_shared_yellow" for row in pr_rows)

    now = 0

    def advance(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(entrypoint.time, "monotonic", lambda: now)
    monkeypatch.setattr(entrypoint.time, "sleep", advance)
    monkeypatch.setenv("CI_REQUEST_ATTEMPT", "2")

    def author_for(worker):
        return "blue-worker" if worker.startswith("blue") else "yellow-worker"

    matching_comments = [result_comment(row, author=author_for(row["worker"])) for row in dispatch_rows]
    monkeypatch.setattr(entrypoint, "read_comments", lambda repo, sha: matching_comments)
    assert entrypoint.wait_catalog(suite="dispatch_smoke") == 0

    wrong_worker_comments = [
        result_comment(
            row,
            author=author_for(row["worker"]),
            worker="blue" if row == npu_row else row["worker"],
        )
        for row in dispatch_rows
    ]
    now = 0
    monkeypatch.setattr(entrypoint, "read_comments", lambda repo, sha: wrong_worker_comments)
    assert entrypoint.wait_catalog(suite="dispatch_smoke") == 1
    assert now == 0

    capsys.readouterr()
    # Production "blue" ACK must be ignored for "blue-test-id231241244"; completed siblings avoid waiting 30s.
    ack_comments = [
        result_comment(row, author=author_for(row["worker"])) for row in dispatch_rows if row != npu_row
    ] + [
        {
            "body": "Lite-CI-PROGRESS "
            + json.dumps(
                {
                    "run_id": "run-id",
                    "attempt": 2,
                    "dispatch_id": DISPATCH,
                    "case_id": npu_row["case_id"],
                    "worker": "blue",
                }
            ),
            "user": {"login": "blue-worker"},
        }
    ]
    now = 0
    monkeypatch.setattr(entrypoint, "read_comments", lambda repo, sha: ack_comments)
    assert entrypoint.wait_catalog(suite="dispatch_smoke") == 1
    assert now == 10
    assert f"{npu_row['case_id']} (worker={npu_row['worker']}): FAIL worker offline" in capsys.readouterr().out

    monkeypatch.setenv("CI_TARGET_TEST_ID", "id231241244a2")
    attempt_output = tmp_path / "dispatch_attempt.json"
    entrypoint.emit_gitcode_request(attempt_output, suite="dispatch_smoke")
    attempt_rows = json.loads(attempt_output.read_text())["cases"]
    assert all(row["worker"] in {"blue-test-id231241244a2", "yellow-test-id231241244a2"} for row in attempt_rows)


@pytest.mark.parametrize(
    "bad_target", ["231241244", "id", "id12abc", "../id1", "id231241244a0", "id231241244a", "id231241244a1b"]
)
def test_invalid_target_test_id_rejected(tmp_path, gitcode_run, monkeypatch, bad_target):
    monkeypatch.setenv("CI_TARGET_TEST_ID", bad_target)
    with pytest.raises(ValueError, match="invalid CI_TARGET_TEST_ID"):
        entrypoint.emit_gitcode_request(tmp_path / "ci-request.json", suite="dispatch_smoke")


LITE_CI_WORKFLOWS = ("dispatcher_smoke.yml", "per_pr_alltest.yml", "nightly_alltest.yml")
CHECKOUT_REF = "${{ atomgit.event.pull_request.head.sha || atomgit.sha }}"


@pytest.mark.parametrize("workflow", LITE_CI_WORKFLOWS)
def test_lite_ci_workflows_pin_the_same_sha_they_checkout(workflow):
    path = Path(__file__).resolve().parents[4] / ".gitcode" / "workflows" / workflow
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    job = next(iter(doc["jobs"].values()))
    # The request script verifies `git rev-parse HEAD` against CI_SOURCE_SHA, so
    # the job must export exactly the ref the Checkout step resolves.
    assert job["env"]["CI_SOURCE_SHA"] == CHECKOUT_REF
    checkout = next(step for step in job["steps"] if step.get("uses") == "checkout")
    assert checkout["with"]["ref"] == CHECKOUT_REF


@pytest.mark.parametrize("workflow", LITE_CI_WORKFLOWS)
def test_lite_ci_workflows_stay_manual_until_pr_trust_is_reviewed(workflow):
    path = Path(__file__).resolve().parents[4] / ".gitcode" / "workflows" / workflow
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    trigger = doc.get("on") or doc.get(True) or {}
    # Re-adding a pull_request trigger must come with an explicit checkout trust
    # decision, so fail loudly instead of silently running PR-head code.
    assert "pull_request" not in trigger
    assert "workflow_dispatch" in trigger


def test_waiter_expectation_matches_the_worker_profile():
    profile = entrypoint.SMOKE_PROFILES["dispatch_smoke"]
    cases = entrypoint.gitcode_cases("dispatch_smoke")
    assert [case.test_name for case in entrypoint.select(entrypoint.catalog(), suite="dispatch_smoke")] == profile
    assert list(cases) == [f"case_{i:03d}_{name}" for i, name in enumerate(profile)]
    # Worker probes are emitted too; filtering them out here would make the
    # waiter reject a real worker result as an identity mismatch.
    assert [case.ci_kind for case in entrypoint.select(entrypoint.catalog(), suite="dispatch_smoke")].count(
        "worker_probe"
    ) == 2


def test_dispatcher_smoke_workflow_exposes_target_test_id():
    workflow_path = Path(__file__).resolve().parents[4] / ".gitcode" / "workflows" / "dispatcher_smoke.yml"
    doc = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    trigger = doc.get("on") or doc.get(True)
    assert "target_test_id" in trigger["workflow_dispatch"]["inputs"]
    target_input = trigger["workflow_dispatch"]["inputs"]["target_test_id"]
    assert target_input["type"] == "string"
    assert target_input["default"] == ""
    assert target_input["required"] is False
    assert doc["jobs"]["smoke"]["env"]["CI_TARGET_TEST_ID"] == "${{ inputs.target_test_id }}"
