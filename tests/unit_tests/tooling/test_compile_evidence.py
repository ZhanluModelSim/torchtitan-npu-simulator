# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Offline CLI regression tests for train-graph-optimization compile_evidence.py."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / ".agents/plugins/model-training-tuner/skills/train-graph-optimization/scripts/compile_evidence.py"
)
pytestmark = pytest.mark.tooling


def _run_script(*args: str) -> dict:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_compile_evidence_resume_window_runtime_config_and_backend_logs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "contract.json").write_text(
        json.dumps(
            {
                "spec": {
                    "workload": {"checkpoint_step": 5},
                    "measurement": {"warmup_steps": 2},
                }
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "effective_config-rank0.json").write_text(
        json.dumps({"compile.enable": True, "compile.backend": "inductor"}),
        encoding="utf-8",
    )
    (run_dir / "runtime_config-rank0.json").write_text(
        json.dumps({"compile.enable": False, "compile.backend": "inductor"}),
        encoding="utf-8",
    )
    (run_dir / "metrics-rank0.json").write_text(
        json.dumps(
            {
                "rank": 0,
                "world_size": 1,
                "compile_stable": False,
                "compile_counts": [[5, 0], [6, 3], [7, 3], [8, 3], [9, 5], [10, 5]],
                "steps": [
                    {"step": 6, "seconds": 20.0},
                    {"step": 7, "seconds": 10.0},
                    {"step": 8, "seconds": 4.0},
                    {"step": 9, "seconds": 5.0},
                    {"step": 10, "seconds": 6.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    log_file = tmp_path / "train.log"
    log_file.write_text(
        "\n".join(
            [
                "BackendCompilerFailed: boom",
                "torch._inductor.exc.InductorError: failed",
                "LoweringException: unsupported",
                "CompileError: codegen failed",
            ]
        ),
        encoding="utf-8",
    )

    payload = _run_script("--run-dir", str(run_dir), "--log", str(log_file))

    assert payload["checkpoint_step"] == 5
    assert payload["warmup_steps"] == 2
    assert payload["first_measured_step"] == 8
    assert payload["compile_settings_source"] == "runtime_config"
    assert payload["compile_settings"] == {"compile.backend": "inductor", "compile.enable": False}
    assert payload["all_ranks_observed"] is True
    assert payload["settings_identical_across_ranks"] is True
    assert payload["all_compile_stable"] is False

    rank0 = payload["ranks"][0]
    assert rank0["steady_median_seconds"] == 5.0
    assert rank0["warmup_overhead_seconds"] == 20.0
    assert rank0["graph_additions"] == [
        {"step": 6, "graphs_added": 3, "initial_capture": True},
        {"step": 9, "graphs_added": 2, "initial_capture": False},
    ]
    assert rank0["graph_additions_after_warmup"] == 1
    assert rank0["parsed_compile_settings"] == {"compile.backend": "inductor", "compile.enable": True}
    assert payload["log_scan"][0]["matches"]["backend_failed"]["count"] == 4


def test_compile_evidence_flags_missing_and_corrupt_ranks_as_incomplete(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "runtime_config-rank0.json").write_text(json.dumps({"compile.enable": True}), encoding="utf-8")
    (run_dir / "metrics-rank0.json").write_text(
        json.dumps(
            {
                "rank": 0,
                "world_size": 2,
                "compile_stable": True,
                "compile_counts": [[0, 0], [1, 2]],
                "steps": [{"step": 1, "seconds": 1.0}],
            }
        ),
        encoding="utf-8",
    )

    missing_payload = _run_script("--run-dir", str(run_dir))

    assert missing_payload["expected_world_size"] == 2
    assert missing_payload["missing_ranks"] == [1]
    assert missing_payload["all_ranks_observed"] is False
    assert missing_payload["all_compile_stable"] is False
    assert missing_payload["settings_identical_across_ranks"] is False

    (run_dir / "runtime_config-rank1.json").write_text(json.dumps({"compile.enable": True}), encoding="utf-8")
    (run_dir / "metrics-rank1.json").write_text("{corrupt json", encoding="utf-8")

    corrupt_payload = _run_script("--run-dir", str(run_dir))

    assert corrupt_payload["missing_ranks"] == []
    assert corrupt_payload["ranks_with_errors"] == [1]
    assert corrupt_payload["all_ranks_observed"] is False
    assert corrupt_payload["all_compile_stable"] is False
    assert corrupt_payload["settings_identical_across_ranks"] is False
