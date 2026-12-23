# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace

from tests.integration_tests import OverrideDefinitions


def qwen35_debugmodel_text_cp2():
    """Text-only varlen debug factory for the real two-NPU CP smoke."""
    from torchtitan.components.tokenizer import HuggingFaceTokenizer
    from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader

    from torchtitan_npu.models.qwen3_5.config_registry import (
        _parallelize_long_text,
        qwen35_debugmodel_varlen_attn,
    )

    config = qwen35_debugmodel_varlen_attn()
    config.model_spec = replace(config.model_spec, parallelize_fn=_parallelize_long_text)
    config.dataloader = HuggingFaceTextDataLoader.Config(
        dataset="c4_test",
        dataset_path="tests/assets/c4_test",
        infinite=True,
    )
    config.tokenizer = HuggingFaceTokenizer.Config()
    config.parallelism.context_parallel_degree = 2
    config.parallelism.context_parallel_load_balancer = None
    config.parallelism.data_parallel_shard_degree = 1
    config.parallelism.tensor_parallel_degree = 1
    config.parallelism.expert_parallel_degree = 1
    config.parallelism.spmd_backend = "spmd_types"
    config.override.imports = [
        "torchtitan_npu.override.common.rms_norm.asc",
        "torchtitan_npu.override.qwen3_5.varlen_attention.asc_cp",
        "torchtitan_npu.override.qwen3_5.gated_delta.context_parallel",
    ]
    return config


# The Qwen3.5 launcher supplies the tokenizer and cc12m-test defaults.  Keep
# only the common metrics switches here so the suite exercises that launcher
# exactly as users do.
QWEN3_5_TRAIN_ARGS = (
    "--metrics.enable_tensorboard",
    "--metrics.log_freq=1",
    "--metrics.save_tb_folder=tb",
    "--training.disable-cuda-graphs",
)


def _build_case(
    *,
    test_name: str,
    test_descr: str,
    ngpu: int,
    extra_args: tuple[str, ...],
    disabled: bool = False,
    config: str = "qwen35_debugmodel",
    module: str = "torchtitan_npu.models.qwen3_5",
    train_script: str = "examples/qwen3_5/qwen3_5_debugmodel_1p_cpt_512.sh",
) -> OverrideDefinitions:
    env_vars = {
        "MODULE": module,
        "CONFIG": config,
    }
    return OverrideDefinitions(
        override_args=[extra_args],
        test_descr=test_descr,
        test_name=test_name,
        ngpu=ngpu,
        disabled=disabled,
        env_vars=env_vars,
        use_golden=False,
        check_loss=False,
        train_script=train_script,
        train_args=QWEN3_5_TRAIN_ARGS,
    )


def build_qwen3_5_test_list() -> list[OverrideDefinitions]:
    """Return the runnable Qwen3.5 NPU smoke case.

    The multimodal stack (torchvision and the torchtitan tokenizer and
    cc12m-test assets) is installed by .ci/smoke_test.sh in the smoke
    runner environment.
    """
    common = (
        "--training.steps=1",
        "--training.local-batch-size=1",
        "--training.global-batch-size=1",
    )
    return [
        _build_case(
            test_name="qwen3_5_debugmodel_1rank",
            test_descr="Qwen3.5 debug model 1rank",
            ngpu=1,
            extra_args=(*common, "--training.seq-len=512"),
        ),
        _build_case(
            test_name="qwen3_5_debugmodel_cp2",
            test_descr="Qwen3.5 debug varlen native CP2 with full AC",
            ngpu=2,
            config="qwen35_debugmodel_text_cp2",
            module="tests.integration_tests.qwen3_5",
            train_script="scripts/run_train.sh",
            extra_args=(
                *common,
                "--training.seq-len=512",
                "--activation-checkpoint.mode=full",
                "--parallelism.context-parallel-degree=2",
                "--parallelism.data-parallel-shard-degree=1",
                "--parallelism.tensor-parallel-degree=1",
                "--parallelism.expert-parallel-degree=1",
                "--parallelism.spmd-backend=spmd_types",
            ),
        ),
    ]


def build_qwen3_5_quantized_test_list() -> list[OverrideDefinitions]:
    """Return the opt-in Qwen3.5 dense quantization smoke cases."""
    return [
        _build_case(
            test_name="qwen3_5_w4a8_mxfp_1rank",
            test_descr="Qwen3.5 debug model W4A8_MXFP 1rank",
            ngpu=1,
            extra_args=(
                "--training.steps=1",
                "--training.local-batch-size=1",
                "--training.global-batch-size=1",
                "--training.seq-len=512",
                "--extension.quantization.enable-quantized-training",
                "--extension.quantization.recipe=W4A8_MXFP",
            ),
        ),
        _build_case(
            test_name="qwen3_5_w8a8_mxfp8_1rank",
            test_descr="Qwen3.5 debug model W8A8_MXFP8 1rank",
            ngpu=1,
            extra_args=(
                "--training.steps=1",
                "--training.local-batch-size=1",
                "--training.global-batch-size=1",
                "--training.seq-len=512",
                "--extension.quantization.enable-quantized-training",
                "--extension.quantization.recipe=W8A8_MXFP8",
            ),
        ),
        _build_case(
            test_name="qwen3_5_w4a8_w8a8_mix_1rank",
            test_descr="Qwen3.5 debug model W4A8_W8A8_MIX 1rank",
            ngpu=1,
            extra_args=(
                "--training.steps=1",
                "--training.local-batch-size=1",
                "--training.global-batch-size=1",
                "--training.seq-len=512",
                "--extension.quantization.enable-quantized-training",
                "--extension.quantization.recipe=W4A8_W8A8_MIX",
            ),
        ),
    ]
