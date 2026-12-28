# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import importlib
import logging
import math
import os
import re
from functools import partial
from unittest.mock import patch

from tests.integration_tests import OverrideDefinitions


def build_deepseek_cp_test_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_name=f"{model}_cp2_{layout}",
            test_descr=f"Fused {model} CP2 with {layout} document layout"
            + (" and Engram" if model == "dsv41_multimodal" else ""),
            ngpu=2,
            env_vars={"MODULE": __name__, "CONFIG": f"{model}_cp2_{layout}"},
            expected_steps=((1, 2),),
            check_loss=False,
        )
        for model in ("dsv4", "dsv41", "dsv41_multimodal")
        for layout in ("chunk",)
    ] + build_deepseek_graph_cp_test_list()


def build_deepseek_graph_cp_test_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_name="dsv4_graph_cp2_chunk",
            test_descr="GraphTrainer fused DSV4 without optimization passes",
            ngpu=2,
            override_args=[()],
            env_vars={"MODULE": __name__, "CONFIG": "dsv4_graph_cp2_chunk"},
            expected_steps=((1, 2, 3),),
            check_loss=False,
        )
    ]


def build_deepseek_cp_overlap_test_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_name="dsv4_graph_cp2_overlap",
            test_descr="GraphTrainer DSV4 CP2/EP2/FSDP2 with CP overlap off/on",
            ngpu=4,
            timeout=1200,
            override_args=((), ()),
            env_vars={
                "MODULE": __name__,
                "CONFIG": "dsv4_graph_cp2_overlap",
                "TRAIN_FILE": __name__,
                "TORCHINDUCTOR_USE_TORCH_PROFILER_BENCHMARKER": "1",
                "TORCHINDUCTOR_USE_EXPERIMENTAL_BENCHMARKER": "0",
            },
            expected_steps=((1, 2, 3), (1, 2, 3)),
            check_loss=False,
            check_phase_alignment=True,
        )
    ]


def _config(family, *, cp_degree=2, dp_degree=1, ep_degree=1, multimodal=False):
    from torchtitan.components.optim import AdamW
    from torchtitan.config.parallelism import ParallelismConfig

    from torchtitan_npu.config import OptimizerConfig
    from torchtitan_npu_recipes.tests.models.deepseek_v4 import deepseek_v4_debugmodel
    from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import _make_trainer_config, _vision_dataloader_config

    parallelism = ParallelismConfig(
        context_parallel_degree=cp_degree,
        context_parallel_load_balancer=None,
        data_parallel_shard_degree=dp_degree,
        expert_parallel_degree=ep_degree,
    )
    if family == "deepseek_v4":
        config = deepseek_v4_debugmodel(parallelism=parallelism, seq_len=2048)
        geometry = {"num_heads": 16, "index_num_heads": 8}
    else:
        from torchtitan_npu.models.deepseek_v4_1 import EngramArgs

        flavor = (
            "deepseek_v4_1_flash_40layers_16experts_vision"
            if multimodal
            else "deepseek_v4_1_flash_40layers_16experts_text"
        )
        seq_len = 512 if multimodal else 2048
        engram = (
            EngramArgs(
                layer_ids=(1,),
                ngram_orders=(2, 3, 4),
                vocab_size_per_ngram=(1024, 1024, 1024),
                n_embed_per_ngram=256,
                num_heads_per_ngram=2,
                pad_id=2,
                norm_eps=1e-20,
                require_token_id_map=False,
            )
            if multimodal
            else None
        )
        config = _make_trainer_config(
            flavor,
            parallelism=parallelism,
            seq_len=seq_len,
            hf_assets_path="tests/assets/deepseek_v3",
            engram=engram,
            engram_enabled=multimodal,
        )
        from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model

        # Keep the released fused-kernel widths and include both source and reuse layers.
        model = config.model
        assert isinstance(model, DeepSeekV41Model.Config)
        model.layers = model.layers[:4]
        model.n_layers = len(model.layers)
        model.compress_ratios = model.compress_ratios[: model.n_layers]
        model.kv_source_layers = (2,)
        model.index_source_layers = (2,)
        geometry = {}
        if multimodal:
            from torchtitan_npu.override.deepseek_v4.cp_metadata import document_alignment

            config.dataloader = _vision_dataloader_config(
                dataset_path="tests/assets/cc12m_test",
                num_packing_bins=4,
                per_doc_alignment=document_alignment(model.compress_ratios, parallelism),
            )
    config.override.imports += [
        (f"torchtitan_npu.override.{family}.sparse_attn.asc", geometry),
        f"torchtitan_npu.override.{family}.lightning_indexer.asc",
    ]
    if multimodal:
        from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import HostSparseOptimizersContainer
        from torchtitan_npu.models.deepseek_v4_1.optimizer import EngramTableOptimizerConfig

        config.optim.optimizer = HostSparseOptimizersContainer.Config(
            optimizers=[
                EngramTableOptimizerConfig(pattern=r".*\.engram\.table\.weight$", lr=5e-5, betas=(0.9, 0.95), eps=1e-6),
                AdamW.Config(pattern=".*", lr=1e-4, fused=True),
            ]
        )
    else:
        config.optim.optimizer = OptimizerConfig(optimizers=[AdamW.Config(pattern=".*", lr=1e-4, fused=True)])
    config.training.steps = 2
    config.training.num_tokens_per_train_step = config.training.max_context_length
    config.metrics.log_freq = 1
    config.metrics.enable_tensorboard = True
    config.metrics.save_tb_folder = "tb_phase_0"
    if multimodal:
        # Keep the smoke case runnable on torch_npu builds without placeholder storage support.
        config.activation_remat = None
    return config


dsv4_cp2_chunk = partial(_config, "deepseek_v4")
dsv41_cp2_chunk = partial(_config, "deepseek_v4_1")
dsv41_multimodal_cp2_chunk = partial(_config, "deepseek_v4_1", multimodal=True)


def _graph_config(*, cp_degree, dp_degree=1, ep_degree=1):
    from torchtitan_npu_recipes.graph_trainer.deepseek_v4 import _to_graph_config

    config = _config("deepseek_v4", cp_degree=cp_degree, dp_degree=dp_degree, ep_degree=ep_degree)
    config.override.imports = [
        entry for entry in config.override.imports if entry != "torchtitan_npu.override.common.rope.workaround"
    ] + [
        "torchtitan_npu.override.common.rms_norm.asc",
        "torchtitan_npu.override.common.token_dispatcher.asc",
        "torchtitan_npu.override.common.rope.asc_complex",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
        "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
    ]
    config.activation_remat = None
    config.checkpointer = None
    config.training.steps = 3
    config.training.disable_cuda_graphs = True
    config.training.extension.allow_hf32 = False
    config.debug.seed = 42
    # CANN SparseFlashMlaGrad does not support deterministic execution.
    config.debug.deterministic = False
    return _to_graph_config(config)


def dsv4_graph_cp2_chunk():
    return _graph_config(cp_degree=2)


def _cp_overlap_enabled() -> bool:
    return os.environ.get("TT_NPU_INTEGRATION_PHASE", "1") == "1"


def dsv4_graph_cp2_overlap():
    from torchtitan.components.data.loader import GrainDataLoader

    from torchtitan_npu.patches.torchtitan.experiments.graph_trainer import GraphTrainerCompileConfig

    config = _graph_config(cp_degree=2, dp_degree=2, ep_degree=2)
    assert isinstance(config.compile, GraphTrainerCompileConfig)
    assert isinstance(config.dataloader, GrainDataLoader.Config)
    config.training.num_tokens_per_train_step = (
        config.training.num_tokens_per_microbatch_per_dp_rank * config.parallelism.data_parallel_shard_degree
    )
    config.compile.enable_passes = True
    config.compile.memory_policy = "full"
    config.compile.ep_overlap.enabled = False
    config.compile.pass_pipeline = "mutation-functionalization"
    config.compile.cp_overlap.enabled = _cp_overlap_enabled()
    assert config.debug.seed is not None
    config.dataloader.seed = config.debug.seed
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '1')}"
    return config


def main():
    from torchtitan_npu.train import main as train_main

    # A custom training entry must activate NPU before upstream caches the device.
    metrics = importlib.import_module("torchtitan.observability.metrics")
    original_log = metrics.MetricsProcessor.log
    steps = set()
    patterns = {
        "halo": r"NPU CP halo overlap: launches=\d+ moved=(\d+)",
        "backward": r"NPU CP backward overlap: windows=\d+ accepted=(\d+)",
    }
    counts = dict.fromkeys(patterns, 0)

    class CPOverlapAudit(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            for name, pattern in patterns.items():
                match = re.search(pattern, message)
                if match:
                    counts[name] += int(match[1])

    def verified_log(self, step, global_avg_loss, global_max_loss, grad_norm, extra_metrics=None):
        assert all(math.isfinite(float(value)) for value in (global_avg_loss, global_max_loss, grad_norm)), (
            f"Non-finite training metrics at step {step}: "
            f"loss={global_avg_loss}, max_loss={global_max_loss}, grad_norm={grad_norm}"
        )
        steps.add(step)
        return original_log(self, step, global_avg_loss, global_max_loss, grad_norm, extra_metrics)

    logger = logging.getLogger("torchtitan_npu.extensions.torchtitan.experiments.graph_trainer")
    audit = CPOverlapAudit()
    logger.addHandler(audit)
    try:
        with patch.object(metrics.MetricsProcessor, "log", verified_log):
            train_main()
    finally:
        logger.removeHandler(audit)
    assert steps == {1, 2, 3}, f"Expected three optimizer steps, got {sorted(steps)}"
    if _cp_overlap_enabled():
        assert counts["halo"] > 0, "The CP overlap pipeline did not move any halo launches"
        assert counts["backward"] > 0, "The CP overlap pipeline did not overlap any key-gradient reductions"
    else:
        assert not any(counts.values()), "The baseline unexpectedly used CP overlap"


if __name__ == "__main__":
    main()
