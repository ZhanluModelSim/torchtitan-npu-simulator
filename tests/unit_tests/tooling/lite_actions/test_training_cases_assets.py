# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for model-specific tokenizer asset env resolution and fallback."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from tests.integration_tests import OverrideDefinitions
from tests.integration_tests.tools.lite_actions import entrypoint, runner
from tests.integration_tests.training_cases.common import (
    DSV4_HF_ASSETS_ENV,
    DSV41_HF_ASSETS_ENV,
    HF_ASSETS_ENV_FALLBACK,
    resolve_hf_assets_env,
)

pytestmark = pytest.mark.tooling

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_cases_declare_model_specific_hf_assets_without_site_paths():
    """Each case declares its model-specific tokenizer env var without hardcoded site paths."""
    catalogue = entrypoint.catalog()
    for case in entrypoint.select(catalogue, suite="nightly"):
        expected_env = DSV41_HF_ASSETS_ENV if case.test_name.startswith("dsv41_") else DSV4_HF_ASSETS_ENV
        assert expected_env in case.required_env, case.test_name
        assert "ASCEND_SET_ENV_PATH" in case.required_env, case.test_name
        for key, value in (case.env_vars or {}).items():
            assert not value.startswith("/"), f"{case.test_name}: hardcoded site path in {key}={value!r}"


def test_resolve_hf_assets_env_priority_and_fallback():
    """Model-specific tokenizer env vars take precedence over HF_ASSETS_PATH."""
    env = {
        DSV4_HF_ASSETS_ENV: "/tok/v4",
        DSV41_HF_ASSETS_ENV: "/tok/v41",
        HF_ASSETS_ENV_FALLBACK: "/tok/shared",
    }
    assert resolve_hf_assets_env(env, DSV4_HF_ASSETS_ENV) == (DSV4_HF_ASSETS_ENV, "/tok/v4")
    assert resolve_hf_assets_env(env, DSV41_HF_ASSETS_ENV) == (DSV41_HF_ASSETS_ENV, "/tok/v41")
    assert resolve_hf_assets_env({HF_ASSETS_ENV_FALLBACK: "/tok/shared"}, DSV4_HF_ASSETS_ENV) == (
        HF_ASSETS_ENV_FALLBACK,
        "/tok/shared",
    )
    assert resolve_hf_assets_env({}, DSV4_HF_ASSETS_ENV) == (None, None)


def test_prepare_launch_accepts_model_specific_env_vars(tmp_path, monkeypatch):
    """Providing DSV4 and DSV4.1 env vars satisfies launch validation without HF_ASSETS_PATH."""
    set_env = tmp_path / "set_env.sh"
    set_env.write_text("#!/bin/sh\n", encoding="utf-8")
    dsv4_dir = tmp_path / "dsv4"
    dsv41_dir = tmp_path / "dsv4_1"
    dsv4_dir.mkdir()
    dsv41_dir.mkdir()

    monkeypatch.setenv("ASCEND_SET_ENV_PATH", str(set_env))
    monkeypatch.setenv(DSV4_HF_ASSETS_ENV, str(dsv4_dir))
    monkeypatch.setenv(DSV41_HF_ASSETS_ENV, str(dsv41_dir))
    monkeypatch.delenv(HF_ASSETS_ENV_FALLBACK, raising=False)
    monkeypatch.chdir(REPO_ROOT)

    catalogue = entrypoint.catalog()
    dsv4_case = catalogue["dsv4_flash_a5_8p_cp2_ep8_eager"]
    dsv41_case = catalogue["dsv41_flash_a5_8p_cp1_ep8_compile"]

    runner.prepare_launch(dsv4_case, tmp_path / "out_v4")
    runner.prepare_launch(dsv41_case, tmp_path / "out_v41")


def test_prepare_launch_falls_back_to_hf_assets_path(tmp_path, monkeypatch):
    """Manual single-case runs with only HF_ASSETS_PATH pass launch validation."""
    set_env = tmp_path / "set_env.sh"
    set_env.write_text("#!/bin/sh\n", encoding="utf-8")
    shared_dir = tmp_path / "shared_tok"
    shared_dir.mkdir()

    monkeypatch.setenv("ASCEND_SET_ENV_PATH", str(set_env))
    monkeypatch.delenv(DSV4_HF_ASSETS_ENV, raising=False)
    monkeypatch.delenv(DSV41_HF_ASSETS_ENV, raising=False)
    monkeypatch.setenv(HF_ASSETS_ENV_FALLBACK, str(shared_dir))
    monkeypatch.chdir(REPO_ROOT)

    catalogue = entrypoint.catalog()
    runner.prepare_launch(catalogue["dsv4_flash_a3_16p_cp2_ep8_eager"], tmp_path / "out_v4")
    runner.prepare_launch(catalogue["dsv41_text_a5_8p_cp2_ep8_eager"], tmp_path / "out_v41")


def test_prepare_launch_rejects_missing_or_invalid_primary_env(tmp_path, monkeypatch):
    """Missing assets or invalid explicit model-specific paths fail without silent fallback."""
    set_env = tmp_path / "set_env.sh"
    set_env.write_text("#!/bin/sh\n", encoding="utf-8")
    fallback_dir = tmp_path / "fallback_tok"
    fallback_dir.mkdir()

    monkeypatch.setenv("ASCEND_SET_ENV_PATH", str(set_env))
    monkeypatch.delenv(DSV4_HF_ASSETS_ENV, raising=False)
    monkeypatch.delenv(HF_ASSETS_ENV_FALLBACK, raising=False)

    dsv4_case = entrypoint.catalog()["dsv4_flash_a5_8p_cp2_ep8_eager"]
    with pytest.raises(ValueError, match=r"missing site asset DSV4_HF_ASSETS_PATH \(or fallback HF_ASSETS_PATH\)"):
        runner.prepare_launch(dsv4_case, tmp_path / "out_missing")

    # An explicit nonexistent primary env var must fail even when HF_ASSETS_PATH exists.
    monkeypatch.setenv(DSV4_HF_ASSETS_ENV, str(tmp_path / "nonexistent_v4"))
    monkeypatch.setenv(HF_ASSETS_ENV_FALLBACK, str(fallback_dir))
    with pytest.raises(ValueError, match=r"missing site asset DSV4_HF_ASSETS_PATH$"):
        runner.prepare_launch(dsv4_case, tmp_path / "out_invalid")


def test_recipes_prefer_model_specific_env_over_fallback(tmp_path, monkeypatch):
    """Recipe factories prefer model-specific env vars, fall back cleanly, and restore os.environ."""
    pytest.importorskip("torchtitan")
    pytest.importorskip("torchtitan_npu")
    from tests.integration_tests.training_cases import recipes

    src_tok = REPO_ROOT / "tests/assets/deepseek_v3"
    dsv4_dir = tmp_path / "dsv4"
    dsv41_dir = tmp_path / "dsv4_1"
    fallback_dir = tmp_path / "fallback"
    for target in (dsv4_dir, dsv41_dir, fallback_dir):
        target.mkdir()
        for asset in src_tok.iterdir():
            (target / asset.name).symlink_to(asset)

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.delenv("DATASET_PATH", raising=False)
    monkeypatch.setenv(DSV4_HF_ASSETS_ENV, str(dsv4_dir))
    monkeypatch.setenv(DSV41_HF_ASSETS_ENV, str(dsv41_dir))
    monkeypatch.setenv(HF_ASSETS_ENV_FALLBACK, str(fallback_dir))

    for name in (
        "dsv4_flash_a3_16p_cp2_ep8_eager",
        "dsv4_flash_a5_8p_cp2_ep8_eager",
        "dsv4_flash_a5_8p_cp1_ep8_compile",
    ):
        assert getattr(recipes, name)().hf_assets_path == str(dsv4_dir), name

    for name in (
        "dsv41_flash_a3_8p_multimodal_cpt_eager",
        "dsv41_flash_a3_8p_multimodal_cpt_compile",
        "dsv41_text_a5_8p_cp2_ep8_eager",
        "dsv41_flash_a5_8p_cp1_ep8_compile",
    ):
        assert getattr(recipes, name)().hf_assets_path == str(dsv41_dir), name
        # Ensure HF_ASSETS_PATH is restored after leaving the context manager.
        assert os.environ[HF_ASSETS_ENV_FALLBACK] == str(fallback_dir)

    # Without model-specific env vars, recipes fall back to HF_ASSETS_PATH.
    monkeypatch.delenv(DSV4_HF_ASSETS_ENV)
    monkeypatch.delenv(DSV41_HF_ASSETS_ENV)
    monkeypatch.setenv(HF_ASSETS_ENV_FALLBACK, str(fallback_dir))

    assert recipes.dsv4_flash_a5_8p_cp2_ep8_eager().hf_assets_path == str(fallback_dir)
    assert recipes.dsv41_text_a5_8p_cp2_ep8_eager().hf_assets_path == str(fallback_dir)
    assert recipes.dsv41_flash_a5_8p_cp1_ep8_compile().hf_assets_path == str(fallback_dir)


def test_run_phases_prefers_runner_and_dispatcher_env_while_keeping_site_asset_overrides(tmp_path, monkeypatch):
    """Runner/dispatcher env vars override ambient shell vars without clobbering site DATASET_PATH."""
    set_env = tmp_path / "set_env.sh"
    set_env.write_text("#!/bin/sh\n", encoding="utf-8")
    hf_dir = tmp_path / "dsv41_hf"
    hf_dir.mkdir()
    site_dataset = tmp_path / "site_cc12m"
    site_dataset.mkdir()
    shared_ckpt = tmp_path / "shared_ckpt"
    shared_ckpt.mkdir()

    captured_envs: list[dict[str, str]] = []
    fake_run_tests = types.ModuleType("tests.integration_tests.run_tests")

    def _fake_run_cmd(_cmd, *, env, timeout, prefix):
        del timeout, prefix
        captured_envs.append(dict(env))
        return types.SimpleNamespace(returncode=0, stdout="")

    fake_run_tests._run_cmd = _fake_run_cmd
    monkeypatch.setitem(sys.modules, "tests.integration_tests.run_tests", fake_run_tests)

    ambient = {
        "ASCEND_SET_ENV_PATH": str(set_env),
        DSV41_HF_ASSETS_ENV: str(hf_dir),
        "DATASET_PATH": str(site_dataset),
        "MODULE": "ambient.module",
        "CONFIG": "ambient_config",
        "NGPU": "2",
        "LOG_RANK": "0",
        "CKPT_SAVE_LOAD_PATH": str(tmp_path / "ambient_ckpt"),
        "MASTER_PORT": "29500",
        "HCCL_IF_BASE_PORT": "60000",
        "HCCL_HOST_SOCKET_PORT_RANGE": "60000-60015",
        "HCCL_NPU_SOCKET_PORT_RANGE": "61000-61015",
        "LITE_CI_MASTER_PORT": "31234",
        "LITE_CI_HCCL_IF_BASE_PORT": "62000",
        "LITE_CI_HCCL_HOST_PORT_RANGE": "62100-62115",
        "LITE_CI_HCCL_NPU_PORT_RANGE": "62200-62215",
    }
    for key, value in ambient.items():
        monkeypatch.setenv(key, value)

    single_case = OverrideDefinitions(
        test_name="dsv41_flash_a5_8p_cp1_ep8_compile",
        device="a5",
        nnodes=1,
        ngpu=8,
        env_vars={"DATASET_PATH": "tests/assets/cc12m_test"},
        required_env=("ASCEND_SET_ENV_PATH", DSV41_HF_ASSETS_ENV, "DATASET_PATH"),
        expected_steps=((1,),),
    )
    prepared, run_root = runner.prepare_launch(single_case, tmp_path / "out_single")
    runner._run_phases(prepared, run_root)

    child_env = captured_envs[-1]
    assert child_env["MODULE"] == runner.RECIPE_MODULE
    assert child_env["CONFIG"] == single_case.test_name
    assert child_env["NGPU"] == "8"
    assert child_env["LOG_RANK"] == "0,1,2,3,4,5,6,7"
    assert child_env["CKPT_SAVE_LOAD_PATH"] == str(run_root / "checkpoint")
    assert child_env["MASTER_PORT"] == "31234"
    assert child_env["HCCL_IF_BASE_PORT"] == "62000"
    assert child_env["HCCL_HOST_SOCKET_PORT_RANGE"] == "62100-62115"
    assert child_env["HCCL_NPU_SOCKET_PORT_RANGE"] == "62200-62215"
    assert child_env["DATASET_PATH"] == str(site_dataset)

    # Multi-node LITE_CI_SHARED_CHECKPOINT_DIR overrides ambient CKPT_SAVE_LOAD_PATH.
    monkeypatch.setenv("LITE_CI_SHARED_CHECKPOINT_DIR", str(shared_ckpt))
    multi_case = OverrideDefinitions(
        test_name="dsv4_multi_case",
        device="a5",
        nnodes=2,
        ngpu=8,
        required_env=("ASCEND_SET_ENV_PATH", DSV41_HF_ASSETS_ENV),
        expected_steps=((1,),),
    )
    prepared_multi, run_root_multi = runner.prepare_launch(multi_case, tmp_path / "out_multi")
    runner._run_phases(prepared_multi, run_root_multi)
    assert captured_envs[-1]["CKPT_SAVE_LOAD_PATH"] == str(shared_ckpt)

    # Case default DATASET_PATH is still applied when unset in os.environ.
    default_dataset = tmp_path / "default_cc12m"
    default_dataset.mkdir()
    monkeypatch.delenv("DATASET_PATH")
    default_case = OverrideDefinitions(
        test_name="dsv41_flash_a5_8p_cp1_ep8_compile",
        device="a5",
        nnodes=1,
        ngpu=8,
        env_vars={"DATASET_PATH": str(default_dataset)},
        required_env=("ASCEND_SET_ENV_PATH", DSV41_HF_ASSETS_ENV, "DATASET_PATH"),
        expected_steps=((1,),),
    )
    prepared_default, run_root_default = runner.prepare_launch(default_case, tmp_path / "out_default")
    runner._run_phases(prepared_default, run_root_default)
    assert captured_envs[-1]["DATASET_PATH"] == str(default_dataset)
