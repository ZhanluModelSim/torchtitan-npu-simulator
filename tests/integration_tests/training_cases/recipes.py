# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native TorchTitan 0.4.0 recipes used by the CI suites.

The case suites (``a3``/``a5``/``nightly``) stay declarative so GitCode can
read them without executing model code. Everything that needs the real
training stack lives here and is imported only on the NPU host. The runner
selects one factory by passing the case ID as ``CONFIG``.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

from torchtitan.config.parallelism import ParallelismConfig

from tests.integration_tests.training_cases.common import (
    DSV4_HF_ASSETS_ENV,
    DSV41_HF_ASSETS_ENV,
    HF_ASSETS_ENV_FALLBACK,
    resolve_hf_assets_env,
)
from torchtitan_npu.config import CompileConfig, ModelCompileConfig
from torchtitan_npu.models.common.alignment import compression_alignment
from torchtitan_npu_recipes.tests.models.deepseek_v4 import (
    deepseek_v4_flash_43layers_16experts_eager_bf16,
    deepseek_v4_flash_43layers_16experts_eager_fp8,
)
from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import (
    deepseek_v4_1_flash_40layers_16experts_multimodal,
    deepseek_v4_1_flash_40layers_16experts_text,
    deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8,
)

STEPS = 10
DEFAULT_CC12M = "tests/assets/cc12m_test"


def _hf_assets_path(primary_env: str) -> str:
    """Resolve a model-specific tokenizer path, falling back to HF_ASSETS_PATH."""
    _, path = resolve_hf_assets_env(os.environ, primary_env)
    if not path:
        raise KeyError(f"{primary_env} (or fallback {HF_ASSETS_ENV_FALLBACK})")
    return path


@contextmanager
def _with_hf_assets_env(path: str):
    """Temporarily bind HF_ASSETS_PATH while building a V4.1 recipe."""
    previous = os.environ.get(HF_ASSETS_ENV_FALLBACK)
    os.environ[HF_ASSETS_ENV_FALLBACK] = path
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(HF_ASSETS_ENV_FALLBACK, None)
        else:
            os.environ[HF_ASSETS_ENV_FALLBACK] = previous


def _finish(config, *, steps: int = STEPS):
    """Apply the Lite Actions observability contract to one recipe."""
    config.training.steps = steps
    config.debug.seed = 42
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    return config


def _compile(config):
    config.compile = CompileConfig(model=ModelCompileConfig(backend="inductor"))
    return config


def _multimodal_dataset(config):
    """Point the multimodal CPT loader at the site-provided corpus."""
    from torchtitan_npu.models.deepseek_v4_1.vision.data import vision_dataloader_config

    path = os.environ.get("DATASET_PATH") or DEFAULT_CC12M
    alignment = compression_alignment(config.model.compress_ratios)
    config.dataloader = vision_dataloader_config(
        dataset="cc12m-test",
        dataset_path=path,
        per_doc_alignment=alignment,
    )
    return config


def _a3_flash(*, cp: int = 1):
    world = 16 if cp == 2 else 8
    shard = world // cp
    config = deepseek_v4_flash_43layers_16experts_eager_bf16(
        parallelism=ParallelismConfig(
            expert_parallel_degree=8,
            data_parallel_shard_degree=shard,
            data_parallel_replicate_degree=1,
            context_parallel_degree=cp,
            fsdp_reshard_after_forward="always",
        ),
        hf_assets_path=_hf_assets_path(DSV4_HF_ASSETS_ENV),
        per_doc_alignment=128 * cp,
    )
    return _finish(config)


def dsv4_flash_a3_16p_cp2_ep8_eager():
    return _a3_flash(cp=2)


def _a3_v41_multimodal():
    with _with_hf_assets_env(_hf_assets_path(DSV41_HF_ASSETS_ENV)):
        config = deepseek_v4_1_flash_40layers_16experts_multimodal()
    return _multimodal_dataset(_finish(config))


def dsv41_flash_a3_8p_multimodal_cpt_eager():
    return _a3_v41_multimodal()


def dsv41_flash_a3_8p_multimodal_cpt_compile():
    return _compile(_a3_v41_multimodal())


def _a5_v4(*, cp: int = 1):
    config = deepseek_v4_flash_43layers_16experts_eager_fp8(
        parallelism=ParallelismConfig(
            expert_parallel_degree=8,
            data_parallel_shard_degree=8 // cp,
            data_parallel_replicate_degree=1,
            context_parallel_degree=cp,
            fsdp_reshard_after_forward="always",
        ),
        hf_assets_path=_hf_assets_path(DSV4_HF_ASSETS_ENV),
        per_doc_alignment=128 * cp,
    )
    return _finish(config)


def dsv4_flash_a5_8p_cp2_ep8_eager():
    return _a5_v4(cp=2)


def dsv4_flash_a5_8p_cp1_ep8_compile():
    return _compile(_a5_v4())


def _a5_v41_multimodal(recipe):
    with _with_hf_assets_env(_hf_assets_path(DSV41_HF_ASSETS_ENV)):
        config = recipe()
    return _multimodal_dataset(_finish(config))


def dsv41_text_a5_8p_cp2_ep8_eager():
    with _with_hf_assets_env(_hf_assets_path(DSV41_HF_ASSETS_ENV)):
        config = deepseek_v4_1_flash_40layers_16experts_text(
            parallelism=ParallelismConfig(
                expert_parallel_degree=8,
                data_parallel_shard_degree=4,
                data_parallel_replicate_degree=1,
                context_parallel_degree=2,
                fsdp_reshard_after_forward="always",
            ),
            a5=True,
        )
    return _finish(config)


def dsv41_flash_a5_8p_cp1_ep8_compile():
    config = _a5_v41_multimodal(deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8)
    config.dataloader.max_num_documents = 1
    return _compile(config)
