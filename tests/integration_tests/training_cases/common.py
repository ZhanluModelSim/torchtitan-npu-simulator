# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared defaults for the layered 0.4.0 training cases."""

from collections.abc import Mapping

STEPS = 10
HF_ASSETS_ENV_FALLBACK = "HF_ASSETS_PATH"
DSV4_HF_ASSETS_ENV = "DSV4_HF_ASSETS_PATH"
DSV41_HF_ASSETS_ENV = "DSV41_HF_ASSETS_PATH"
HF_ASSETS_FALLBACKS = {
    DSV4_HF_ASSETS_ENV: HF_ASSETS_ENV_FALLBACK,
    DSV41_HF_ASSETS_ENV: HF_ASSETS_ENV_FALLBACK,
}
ASSETS = ("ASCEND_SET_ENV_PATH", HF_ASSETS_ENV_FALLBACK)
DSV4_ASSETS = ("ASCEND_SET_ENV_PATH", DSV4_HF_ASSETS_ENV)
DSV41_ASSETS = ("ASCEND_SET_ENV_PATH", DSV41_HF_ASSETS_ENV)
MULTIMODAL_ASSETS = (*ASSETS, "DATASET_PATH")
DSV41_MULTIMODAL_ASSETS = (*DSV41_ASSETS, "DATASET_PATH")
CC12M_ASSETS = {"DATASET_PATH": "tests/assets/cc12m_test"}


def resolve_hf_assets_env(env: Mapping[str, str], name: str) -> tuple[str | None, str | None]:
    """Resolve an asset env var, falling back to HF_ASSETS_PATH for model-specific keys."""
    value = env.get(name)
    if value:
        return name, value
    fallback = HF_ASSETS_FALLBACKS.get(name)
    if fallback:
        fallback_value = env.get(fallback)
        if fallback_value:
            return fallback, fallback_value
    return None, None


def case_defaults() -> dict:
    return dict(
        expected_steps=(tuple(range(1, STEPS + 1)),),
        check_loss=False,
        required_env=ASSETS,
        timeout=14400,
    )
