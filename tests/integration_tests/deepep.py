# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 quantized DeepEP and MoonEP training on two Ascend 950 NPUs."""

__all__ = ["build_deepep_test_list"]

from tests.integration_tests import OverrideDefinitions


def build_deepep_test_list() -> list[OverrideDefinitions]:
    """Run the production model, quantization converters and trainer at EP2/FSDP2."""
    moonep_overrides = (
        "torchtitan_npu.override.common.token_dispatcher.asc_moonep",
        "torchtitan_npu.override.common.activation_checkpoint.update_save_ops="
        '{"edits":"+torch.ops.torchtitan_npu.moonep_plan.default,+torch.ops.torchtitan_npu.moonep_dispatch.default,'
        "+torch.ops.torchtitan_npu.moonep_dispatch_quantized.default,"
        '+torch.ops.torchtitan_npu.moonep_combine.default"}',
    )
    mxfp8_tokens = ("--extension.quantization.all-to-all-quant-format=mxfp8",)
    packed_weights = (
        "--extension.quantization.enable-mxfp4-qat",
        "--extension.quantization.enable-fsdp-prequantize",
        "--extension.quantization.fsdp-prequantize-dtype=mxfp4",
    )
    return [
        OverrideDefinitions(
            test_name=f"dsv4_{backend}_{case}_ep2_fsdp2",
            test_descr=f"DeepSeek-V4 {backend} {case}, {recipe} experts and optimizer updates on A5",
            env_vars={
                "MODULE": "tests.integration_tests.deepep_config",
                "CONFIG": config_name,
            },
            override_args=[
                (
                    "--override.imports",
                    "torchtitan_npu.override.common.rope.workaround",
                    *overrides,
                    "--hf-assets-path=tests/assets/deepseek_v3",
                    "--training.steps=2",
                    "--training.local-batch-size=1",
                    "--training.global-batch-size=2",
                    "--training.seq-len=256",
                    "--parallelism.spmd-backend=spmd_types",
                    "--parallelism.data-parallel-shard-degree=2",
                    "--parallelism.data-parallel-replicate-degree=1",
                    "--parallelism.expert-parallel-degree=2",
                    "--parallelism.tensor-parallel-degree=1",
                    "--parallelism.context-parallel-degree=1",
                    "--parallelism.pipeline-parallel-degree=1",
                    "--optimizer.name=AdamW",
                    "--optimizer.lr=0.001",
                    "--optimizer.weight-decay=0.0",
                    "--lr-scheduler.warmup-steps=0",
                    "--extension.quantization.enable-quantized-training",
                    f"--extension.quantization.recipe={recipe}",
                    *quantization,
                    "--checkpoint.no-enable",
                    "--compile.no-enable",
                    "--debug.seed=42",
                )
            ],
            ngpu=2,
            use_golden=True,
            check_loss=False,
            check_grad_norm=True,
            expected_steps=((1, 2),),
            timeout=1800,
        )
        for backend, case, recipe, overrides, quantization, config_name in (
            ("deepep", "mxfp8", "all_block_fp8", (), mxfp8_tokens, "deepseek_v4_deepep_training"),
            ("moonep", "mxfp8", "all_block_fp8", moonep_overrides, mxfp8_tokens, "deepseek_v4_moonep_training"),
            ("moonep", "all_mxfp8", "all_mxfp8", moonep_overrides, mxfp8_tokens, "deepseek_v4_moonep_training"),
            ("moonep", "bf16", "all_block_fp8", moonep_overrides, packed_weights, "deepseek_v4_moonep_training"),
            (
                "moonep",
                "mxfp8_weight_payload",
                "all_block_fp8",
                moonep_overrides,
                mxfp8_tokens,
                "deepseek_v4_moonep_weight_payload_training",
            ),
        )
    ]
