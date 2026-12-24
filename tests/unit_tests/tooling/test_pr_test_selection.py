# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression checks for PR selection and the automatic suite inventories."""

import subprocess
import sys
from argparse import ArgumentTypeError, Namespace

import pytest

from tests import pr_test_mappings as mappings
from tests.integration_tests import OverrideDefinitions, a5, deepseek_v4_1, run_tests
from tests.pr_test_selection import REGISTERED_INPUTS, REPO, is_test, parse_filelist, select_for_changes

pytestmark = pytest.mark.tooling


def test_filelist_selection(tmp_path):
    filelist = tmp_path / "changes"
    available = {"models/deepseek_v4/test_lora.py", "unmapped/test_new.py"}
    filelist.write_text("\n")
    assert select_for_changes("unit", available, parse_filelist(filelist)) == ("FULL", available)
    filelist.write_text("../outside.py")
    with pytest.raises(ArgumentTypeError, match="invalid repository path"):
        parse_filelist(filelist)
    unknown = {"unmapped/source.py"}
    assert select_for_changes("unit", available, unknown) == ("SKIP", set())
    guard = "tooling/test_pr_test_selection.py"
    assert select_for_changes("unit", {guard}, {"tests/smoke_tests/test_new.py"})[1] == {guard}
    deleted = "torchtitan_npu/models/deepseek_v4/deleted.py"
    filelist.write_text(f"\ufeff{deleted}\n{deleted}\n")
    paths = parse_filelist(filelist)
    assert paths == {deleted}
    assert select_for_changes("unit", available, paths | unknown) == ("SELECTED", {"models/deepseek_v4/test_lora.py"})


@pytest.mark.parametrize(("keyword", "code"), [("filelist", 0), ("no_matching_case", 5)])
def test_empty_pytest_exit_code(tmp_path, keyword, code):
    filelist = tmp_path / "changes"
    filelist.write_text("README.md")
    node = f"{__file__}::test_filelist_selection"
    cmd = [sys.executable, "-m", "pytest", "--noconftest", "-p", "tests.conftest", node, "-k", keyword]
    result = subprocess.run([*cmd, f"--pr-filelist={filelist}"], cwd=REPO, capture_output=True, text=True, timeout=90)
    assert result.returncode == code, result.stdout + result.stderr
    assert "1 deselected" in result.stdout


def test_excluding_last_match_skips_device_discovery(tmp_path, monkeypatch, capsys):
    filelist = tmp_path / "changes"
    filelist.write_text("torchtitan_npu/extensions/adaptor/torchao/components/deepseek_v4.py")
    args = ["run_tests", str(tmp_path / "out"), "--test_suite=a5", "--exclude=dsv4_flash_a5_4p_ep4_eager"]
    monkeypatch.setattr(sys, "argv", [*args, f"--pr-filelist={filelist}"])
    monkeypatch.setattr(run_tests, "_resolve_npu_pool_ids", lambda _: pytest.fail("unexpected device discovery"))
    run_tests.main()
    assert "No PR-selected case is runnable in a5" in capsys.readouterr().out


def test_automatic_suite_mappings(monkeypatch):
    for path in REGISTERED_INPUTS:
        assert (REPO / path).exists(), path
    for suite, folder in mappings.FILE_SUITES.items():
        root = REPO / folder
        for key in mappings.CASES[suite]:
            assert (root / key).exists(), key
        files = {p.relative_to(root).as_posix() for p in root.rglob("*.py") if is_test(p)}
        assert select_for_changes(suite, files, {"tests/pr_test_mappings.py"})[1] == files
    monkeypatch.setattr(deepseek_v4_1, "_pypto_skip_reason", lambda: "CPU inventory")
    monkeypatch.setenv("DSV41_SFT_TOKENIZER_PATH", "tokenizer")
    monkeypatch.setenv("DSV41_SFT_FIXTURE_PATH", "fixture")
    for suite in ("models", "a5"):
        actual = {case.test_name for case in run_tests._TEST_SUITES_FUNCTION[suite]()}
        assert set(mappings.CASES[suite]) == actual
    targets = set().union(*(mappings.CASES[suite] for suite in mappings.NPU_SUITES))
    for path, names in mappings.NPU_TARGETS.items():
        assert not names - targets, path


def test_a5_cold_start_timeout_and_non_overlapping_worker_cap(tmp_path, monkeypatch):
    cases = [
        OverrideDefinitions(test_name="warm_first", ngpu=4, timeout=a5.COLD_START_CASE_TIMEOUT),
        OverrideDefinitions(test_name="subset_a", ngpu=4, timeout=180),
        OverrideDefinitions(test_name="subset_b", ngpu=4, timeout=180),
    ]
    real_executor = run_tests.ThreadPoolExecutor

    def _run(selected: set[str], pool_ids: list[int], out_name: str):
        observed: list[tuple[str, int | None]] = []
        worker_caps: list[int] = []

        def _capture_executor(*args, max_workers=None, **kwargs):
            worker_caps.append(max_workers)
            return real_executor(*args, max_workers=max_workers, **kwargs)

        monkeypatch.setattr(run_tests, "ThreadPoolExecutor", _capture_executor)
        monkeypatch.setattr(run_tests, "_resolve_npu_pool_ids", lambda _: pool_ids)
        monkeypatch.setattr(
            run_tests,
            "_run_single_test_timed",
            lambda flavor, *_a, **_k: observed.append((flavor.test_name, flavor.timeout)),
        )
        args = Namespace(output_dir=str(tmp_path / out_name), test_suite="a5", test_name="all", ngpu=len(pool_ids))
        run_tests.run_tests(args, cases, parallel=True, selected_names=selected)
        return observed, worker_caps

    # Filtering out the default 540s case promotes only the first runnable case and serializes a 4-NPU pool.
    observed, caps = _run({"subset_a", "subset_b"}, [0, 1, 2, 3], "subset_4p")
    assert observed == [("subset_a", a5.COLD_START_CASE_TIMEOUT), ("subset_b", 180)]
    assert caps == [1]

    # Keeping the default 540s case leaves all timeouts untouched; an 8-NPU pool still allows 2-way overlap.
    observed, caps = _run({"warm_first", "subset_a"}, [0, 1, 2, 3, 4, 5, 6, 7], "full_8p")
    assert dict(observed) == {"warm_first": a5.COLD_START_CASE_TIMEOUT, "subset_a": 180}
    assert caps == [2]
