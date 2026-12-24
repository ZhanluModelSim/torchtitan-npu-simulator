# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for model-specific tokenizer asset env resolution and fallback."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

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
    recipes = pytest.importorskip("tests.integration_tests.training_cases.recipes")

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
