# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from tests.integration_tests import OverrideDefinitions


def build_qwen3_test_list() -> list[OverrideDefinitions]:
    """Dense Qwen3 native CP smoke; completion only, without a loss golden."""
    return [
        OverrideDefinitions(
            override_args=[
                (
                    "--training.steps=1",
                    "--training.local-batch-size=1",
                    "--training.global-batch-size=1",
                    "--training.seq-len=16",
                    "--activation-checkpoint.mode=full",
                    "--parallelism.context-parallel-degree=2",
                    "--parallelism.data-parallel-shard-degree=1",
                    "--parallelism.tensor-parallel-degree=1",
                    "--parallelism.expert-parallel-degree=1",
                    "--parallelism.spmd-backend=spmd_types",
                    "--hf-assets-path=tests/assets/tokenizer",
                    "--override.imports",
                    "torchtitan_npu.override.common.rms_norm.asc",
                    "torchtitan_npu.override.common.varlen_attention.asc_cp",
                )
            ],
            test_descr="Qwen3 smoke native CP2 with full AC",
            test_name="qwen3_smoketest_cp2",
            ngpu=2,
            env_vars={
                "MODULE": "torchtitan_npu.models.qwen3",
                "CONFIG": "qwen3_32b_smoketest",
            },
            use_golden=False,
            check_loss=False,
        )
    ]
