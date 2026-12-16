# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from torchtitan_simulator.cli import main
from torchtitan_simulator.config import SimulationConfig


@pytest.mark.parametrize("mtp", [0, 1], ids=["main-loss", "main-and-mtp"])
def test_cli_builds_native_dsv4_with_eager_meta_parameters(mtp, capsys):
    report = main(["--build-only", "--training.num-mtp-modules", str(mtp)])

    assert report["scope"] == "model_build_only"
    assert report["parameter_devices"] == ["meta"]
    assert report["mtp_layers"] == mtp
    assert report["num_layers"] == 4
    assert report["token_embedding_shape"] == [129280, 256]
    assert report["compile"] is False
    assert report["cuda_graphs"] is False
    assert report["spmd_backend"] == "spmd_types"
    assert '"model_build_only"' in capsys.readouterr().out


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"pipeline_parallel_degree": 2}, "PP is deferred"),
        ({"enable_ep_dispatch_fp8": True}, "FP8 communication"),
        ({"enable_fsdp_allgather_fp8": True}, "FP8 communication"),
    ],
    ids=["pp", "fp8-dispatch", "fp8-ag"],
)
def test_deferred_options_fail_before_model_construction(kwargs, message):
    with pytest.raises(ValueError, match=message):
        SimulationConfig(**kwargs).validate()


def test_plain_imports_leave_native_training_bindings_unchanged():
    import os
    import subprocess
    import sys

    script = """
import sys
import torch
import torch.distributed as dist
import torchtitan_npu
assert "torchtitan_simulator" not in sys.modules
bindings = (torch.Tensor.backward, torch.autocast, dist.all_reduce)
import torchtitan_simulator
assert bindings == (torch.Tensor.backward, torch.autocast, dist.all_reduce)
assert "torchtitan_simulator.runtime" not in sys.modules
assert not any(name.startswith("torchtitan_simulator.compat.") for name in sys.modules)
"""
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True)


def test_cli_build_only_defaults_to_a5_and_accepts_non_a5():
    report_default = main(["--build-only"])
    assert report_default["capabilities"]["target_npu_device_type"] == "a5"
    report_non_a5 = main(["--build-only", "--simulation.target-npu-device-type", "non_a5"])
    assert report_non_a5["capabilities"]["target_npu_device_type"] == "non_a5"


def test_invalid_capture_target_is_rejected_before_native_preparation(monkeypatch):
    from torchtitan_simulator import config

    monkeypatch.setattr(config, "prepare_config", lambda _: pytest.fail("native config was prepared"))
    with pytest.raises(ValueError, match="target_npu_device_type must be"):
        config.prepare_capture_config(SimulationConfig(target_npu_device_type="unknown"))


def test_logical_device_selection_does_not_inherit_host_a5_flags(monkeypatch):
    from importlib import import_module

    from torchtitan_simulator.config import build_meta_model, prepare_config
    from torchtitan_simulator.runtime import meta_runtime

    prepared_non_a5 = prepare_config(SimulationConfig(num_mtp_modules=1, target_npu_device_type="non_a5"))
    prepared_a5 = prepare_config(SimulationConfig(num_mtp_modules=1, target_npu_device_type="a5"))
    owners = [
        import_module(name)
        for name in (
            "torchtitan_npu.override",
            "torchtitan_npu.override.deepseek_v4.mhc.ascendc",
            "torchtitan_npu.override.deepseek_v4.sparse_attn.ascendc",
            "torchtitan_npu.override.deepseek_v4.lightning_indexer.ascendc",
        )
    ]
    for owner in owners:
        monkeypatch.setattr(owner, "_IS_A5", True)
    with meta_runtime() as runtime:
        runtime.configure_model(prepared_non_a5)
        assert all(owner._IS_A5 is False for owner in owners)
        model = build_meta_model(prepared_non_a5)
        fused_pre = [module for module in model.modules() if hasattr(module, "_use_split_backend")]
        assert fused_pre and all(not module._use_split_backend for module in fused_pre)
        assert runtime.capabilities["target_npu_device_type"] == "non_a5"
    assert all(owner._IS_A5 is True for owner in owners)

    for owner in owners:
        monkeypatch.setattr(owner, "_IS_A5", False)
    with meta_runtime() as runtime:
        runtime.configure_model(prepared_a5)
        assert all(owner._IS_A5 is True for owner in owners)
        model = build_meta_model(prepared_a5)
        fused_pre = [module for module in model.modules() if hasattr(module, "_use_split_backend")]
        assert fused_pre and all(module._use_split_backend for module in fused_pre)
        assert runtime.capabilities["target_npu_device_type"] == "a5"
        assert runtime.capabilities["mhc_pre_meta_autograd"] in {"bridge", "native"}
        assert runtime.capabilities["mhc_sinkhorn_meta_autograd"] in {"bridge", "native"}
    assert all(owner._IS_A5 is False for owner in owners)


@pytest.mark.parametrize("preset", ["flash", "pro", "pro_20t"])
@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
@pytest.mark.parametrize("quantized", [False, True])
def test_precision_specific_presets_are_rejected_before_factory_import(preset, precision, quantized, monkeypatch):
    from torchtitan_simulator import config

    def unexpected_import(name):
        pytest.fail(f"Removed preset must fail before importing a model factory: {name}")

    monkeypatch.setattr(config, "import_module", unexpected_import)
    with pytest.raises(ValueError, match=f"was removed; use config='deepseek_v4_{preset}'"):
        config.prepare_config(
            SimulationConfig(config=f"deepseek_v4_{preset}_baseline_{precision}", enable_quantized_training=quantized)
        )


@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
def test_cli_rejects_removed_precision_specific_presets_with_migration_guidance(precision):
    with pytest.raises(ValueError, match="Control quantization explicitly"):
        main(["--build-only", "--config", f"deepseek_v4_flash_baseline_{precision}"])


@pytest.mark.parametrize(
    "shard,global_size,expected_ga",
    [(-1, None, 1), (2, 16, 2)],
    ids=["native-auto-batch-and-shard", "explicit-batch-and-shard"],
)
def test_prepared_batch_resolves_native_sentinels_and_separates_ep(shard, global_size, expected_ga):
    from torchtitan_simulator.config import prepare_config

    prepared = prepare_config(
        SimulationConfig(
            world_size=8,
            data_parallel_replicate_degree=2,
            data_parallel_shard_degree=shard,
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
            local_batch_size=2,
            global_batch_size=global_size,
        )
    )
    assert prepared.batch_configuration == {
        "data_parallel_replicate_degree": 2,
        "data_parallel_shard_degree": 2,
        "data_parallel_degree": 4,
        "local_batch_size": 2,
        "global_batch_size": 8 * expected_ga,
        "gradient_accumulation": expected_ga,
    }


def test_invalid_gbs_rejected_by_prepare_and_execution_before_runtime(monkeypatch):
    from torchtitan_simulator import runner
    from torchtitan_simulator.config import prepare_config

    monkeypatch.setattr(runner, "meta_runtime", lambda: pytest.fail("invalid batch entered the runtime"))
    config = SimulationConfig(world_size=4, local_batch_size=1, global_batch_size=3)
    for entry in (prepare_config, runner.simulate):
        with pytest.raises(ValueError, match=r"global_batch_size=3.*local_batch_size=1.*data_parallel_degree=4"):
            entry(config)


@pytest.mark.parametrize(
    ("preset", "overrides", "expected_heads", "expected_index_heads"),
    [
        ("deepseek_v4_smoketest", None, 16, 8),
        ("deepseek_v4_flash", None, 64, 64),
        ("deepseek_v4_pro", None, 128, 64),
        ("deepseek_v4_pro_20t", None, 192, 64),
        ("deepseek_v4_smoketest", {"n_heads": 32, "index_n_heads": 16}, 32, 16),
    ],
    ids=["smoketest", "flash", "pro", "pro-20t", "custom-overrides"],
)
def test_dsv4_default_overrides_apply_registered_fused_geometry(
    preset, overrides, expected_heads, expected_index_heads
):
    from torchtitan_simulator.config import prepare_config
    from torchtitan_simulator.model_overrides import ModelOverrides

    from torchtitan_npu.override.deepseek_v4.lightning_indexer.ascendc import AscLightningIndexer
    from torchtitan_npu.override.deepseek_v4.sparse_attn.ascendc import AscCompressedSparseInnerAttention

    simulation = SimulationConfig(
        config=preset,
        num_mtp_modules=1,
        model_overrides=ModelOverrides(**overrides) if overrides is not None else None,
    )
    prepared = prepare_config(simulation)
    model = prepared.trainer.model_spec.model
    all_layers = [*model.layers, *model.mtp_layers]
    assert all(
        isinstance(layer.attention.inner_attention, AscCompressedSparseInnerAttention.Config) for layer in all_layers
    )
    for layer in all_layers:
        inner = layer.attention.inner_attention
        assert inner.num_heads == expected_heads
        assert inner.head_dim == 512
        assert inner.index_num_heads == expected_index_heads
        assert inner.index_head_dim == 128
    ratio4_layers = [layer for layer in all_layers if layer.attention.compress_ratio == 4]
    assert ratio4_layers
    assert all(isinstance(layer.attention.lightning_indexer, AscLightningIndexer.Config) for layer in ratio4_layers)
