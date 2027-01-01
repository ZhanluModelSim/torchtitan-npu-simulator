# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared execution adapter for single-node and multi-node training cases.

The Worker owns SSH allocation and cleanup. This module runs one pinned case on
an already-staged checkout, selects the recipe by case ID, and verifies the
TensorBoard step range. It never schedules hardware or stores site paths.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import replace
from pathlib import Path

from tests.integration_tests import OverrideDefinitions  # noqa: TC001 - retain runtime annotation resolution
from tests.integration_tests.training_cases.common import HF_ASSETS_FALLBACKS, resolve_hf_assets_env

RECIPE_MODULE = "tests.integration_tests.training_cases.recipes"
DEFAULT_TRAIN_SCRIPT = "scripts/run_train.sh"
DISTRIBUTED_TRAIN_SCRIPT = "scripts/run_train_multinodes.sh"


def dispatcher_port_env() -> dict[str, str]:
    """Apply dispatcher-issued rendezvous ports after model recipe defaults."""
    overrides = {}
    for key, target in (("LITE_CI_MASTER_PORT", "MASTER_PORT"), ("LITE_CI_HCCL_IF_BASE_PORT", "HCCL_IF_BASE_PORT")):
        raw = os.environ.get(key)
        if raw is not None:
            if not raw.isascii() or not raw.isdecimal() or not 1024 <= int(raw) <= 65535:
                raise ValueError(f"invalid dispatcher-issued {key}")
            overrides[target] = raw
    for key, target in (
        ("LITE_CI_HCCL_HOST_PORT_RANGE", "HCCL_HOST_SOCKET_PORT_RANGE"),
        ("LITE_CI_HCCL_NPU_PORT_RANGE", "HCCL_NPU_SOCKET_PORT_RANGE"),
    ):
        raw = os.environ.get(key)
        if raw is not None:
            match = re.fullmatch(r"([1-9][0-9]{3,4})-([1-9][0-9]{3,4})", raw)
            if not match or not 1024 <= int(match[1]) <= int(match[2]) <= 65535:
                raise ValueError(f"invalid dispatcher-issued {key}")
            overrides[target] = raw
    return overrides


def prepare_launch(test: OverrideDefinitions, output_dir: Path) -> tuple[OverrideDefinitions, Path]:
    """Inject the selected recipe and the site-provided assets for one case."""
    env = {**(test.env_vars or {}), **os.environ}
    for name in test.required_env:
        resolved_key, value = resolve_hf_assets_env(env, name)
        if not value or not Path(value).exists():
            fallback = HF_ASSETS_FALLBACKS.get(name)
            if resolved_key is None and fallback:
                raise ValueError(f"{test.test_name}: missing site asset {name} (or fallback {fallback})")
            target = resolved_key or name
            raise ValueError(f"{test.test_name}: missing site asset {target}")
    if test.expected_steps is not None and len(test.expected_steps) != len(test.override_args):
        raise ValueError("Expected one step sequence per training phase")
    if test.check_resume and (len(test.override_args) != 2 or test.expected_steps is None):
        raise ValueError("Resume verification requires two phases with expected steps")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("output_dir must be empty")
    run_root = output_dir.resolve() / test.test_name / "test_run"
    case_defaults = {key: value for key, value in (test.env_vars or {}).items() if key not in os.environ}
    case_env = {
        **case_defaults,
        "MODULE": RECIPE_MODULE,
        "CONFIG": test.test_name,
        **dispatcher_port_env(),
        "NGPU": str(test.ngpu),
        "LOG_RANK": ",".join(map(str, range(test.ngpu))),
    }
    if test.device is not None:
        if test.nnodes > 1:
            shared = env.get("LITE_CI_SHARED_CHECKPOINT_DIR") or env.get("CKPT_SAVE_LOAD_PATH")
            if not shared or not Path(shared).is_absolute():
                raise ValueError("multi-node training requires an existing absolute shared checkpoint directory")
            Path(shared).mkdir(parents=True, exist_ok=True)
            case_env["CKPT_SAVE_LOAD_PATH"] = shared
        else:
            case_env["CKPT_SAVE_LOAD_PATH"] = str(run_root / "checkpoint")
    return replace(test, env_vars=case_env), run_root


def record_completion(test: OverrideDefinitions, output_dir: Path) -> None:
    (output_dir / "launch-complete.json").write_text(
        json.dumps(
            {
                "test_id": test.test_name,
                "nnodes": test.nnodes,
                "ngpu": test.ngpu,
                "phases": len(test.override_args),
                "exit_code": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def verify(test: OverrideDefinitions, *, output_dir: Path) -> None:
    """Verify local launch completion and the logging rank's phase metrics."""
    from tests.integration_tests.loss_compare import TB_LOSS_TAG, extract_scalar_from_tensorboard

    completed = json.loads((output_dir / "launch-complete.json").read_text(encoding="utf-8"))
    expected = {
        "test_id": test.test_name,
        "nnodes": test.nnodes,
        "ngpu": test.ngpu,
        "phases": len(test.override_args),
        "exit_code": 0,
    }
    if completed != expected:
        raise ValueError("Launch completion identity does not match the selected case")
    if not test.expected_steps:
        raise ValueError("CI verification requires explicit expected steps")
    run_root = output_dir.resolve() / test.test_name / "test_run"
    try:
        for index, steps in enumerate(test.expected_steps):
            values = extract_scalar_from_tensorboard(run_root, f"tb_phase_{index}", TB_LOSS_TAG)
            if set(values) != set(steps):
                raise RuntimeError(f"{test.test_name}: phase {index} loss expected {list(steps)}, got {sorted(values)}")
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        # Keep the reason short enough for the Worker's bounded result comment.
        raise RuntimeError(f"{test.test_name}: verify failed: {type(exc).__name__}: {exc}"[:400]) from exc
    print(
        f"[CI_VERIFY] completion PASS test={test.test_name}; external accuracy/performance baselines not checked",
        flush=True,
    )


def _run_phases(test: OverrideDefinitions, run_root: Path) -> None:
    from tests.integration_tests.run_tests import _run_cmd

    env = {**os.environ, **(test.env_vars or {})}
    # Append in-tree experiments/torchao-npu to PYTHONPATH when not installed editable.
    torchao_npu_dir = Path(__file__).resolve().parents[4] / "experiments" / "torchao-npu"
    if (torchao_npu_dir / "torchao_npu" / "__init__.py").is_file():
        parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        if str(torchao_npu_dir) not in parts:
            env["PYTHONPATH"] = os.pathsep.join([*parts, str(torchao_npu_dir)])
    if test.nnodes > 1:
        env.setdefault("NODE_IPS", os.environ.get("NODE_IPS", ""))
        env["NNODES"] = str(test.nnodes)
        script = test.train_script if test.train_script != DEFAULT_TRAIN_SCRIPT else DISTRIBUTED_TRAIN_SCRIPT
    else:
        script = test.train_script
    for index, overrides in enumerate(test.override_args):
        env["TT_NPU_INTEGRATION_PHASE"] = str(index)
        command = ["bash", script, "--output-dir", str(run_root), *overrides]
        result = _run_cmd(command, env=env, timeout=test.timeout, prefix=f"{test.test_name}:{index}")
        if result.returncode != 0:
            # ``_run_cmd`` keeps the child's last lines; surface the first real
            # error instead of a bare rc so the Worker's bounded result comment
            # still explains the failure.
            diagnostic = _last_diagnostic(result.stdout)
            raise RuntimeError(
                f"{test.test_name}: phase {index} failed with rc={result.returncode}; diagnostic={diagnostic}"
            )


def _last_diagnostic(output: str | None) -> str:
    """Pick one short, non-empty error line from a captured child log."""
    for line in reversed((output or "").splitlines()):
        text = line.strip()
        if not text:
            continue
        lowered = text.lower()
        if any(token in lowered for token in ("error", "exception", "traceback", "failed", "assert")):
            return text[:240]
    tail = [line.strip() for line in (output or "").splitlines() if line.strip()]
    return tail[-1][:240] if tail else "no output"


def run_single(test: OverrideDefinitions, *, output_dir: Path | None = None) -> None:
    if test.ci_kind != "train":
        raise ValueError(f"unknown CI case kind: {test.ci_kind}")

    from tests.integration_tests.run_tests import _resolve_npu_pool_ids

    if output_dir is None:
        parser = argparse.ArgumentParser(description=test.test_descr)
        parser.add_argument("output_dir", type=Path)
        output_dir = parser.parse_args().output_dir
    if len(_resolve_npu_pool_ids(test.ngpu)) < test.ngpu:
        raise ValueError(f"{test.test_name}: insufficient NPU allocation")
    test, run_root = prepare_launch(test, output_dir)
    _run_phases(test, run_root)
    record_completion(test, output_dir)
    verify(test, output_dir=output_dir)


def run_distributed(test: OverrideDefinitions, *, phase: str, output_dir: Path) -> None:
    if test.ci_kind != "train":
        raise ValueError(f"unknown CI case kind: {test.ci_kind}")
    if phase == "verify":
        verify(test, output_dir=output_dir)
        return
    if phase != "launch":
        raise ValueError("phase must be launch or verify")
    ips = [x.strip() for x in os.environ.get("NODE_IPS", "").split(",")]
    if len(ips) != test.nnodes or any(not x for x in ips) or len(set(ips)) != len(ips):
        raise ValueError(f"NODE_IPS requires exactly {test.nnodes} distinct nonempty addresses")
    for key, expected in (("NGPU", test.ngpu), ("NNODES", test.nnodes)):
        if os.environ.get(key, str(expected)) != str(expected):
            raise ValueError(f"{key} must be {expected}")
    test, run_root = prepare_launch(test, output_dir)
    _run_phases(test, run_root)
    record_completion(test, output_dir)
