# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adapt bucketing and compilation without dropping the recipe's base passes."""

import logging
from functools import partial
from threading import RLock

from torchtitan.experiments.graph_trainer import passes as upstream
from torchtitan.experiments.graph_trainer.registry import register_pass_pipeline

from torchtitan_npu.patches.torch_npu.device import is_a5

from .auto_overlap import MUTATION_FUNCTIONALIZATION_PIPELINE, _base_passes, is_npu_auto_overlap_pipeline

_FULL = "npu_spmd_full_inductor"
_PIPELINES = {"default": _FULL, MUTATION_FUNCTIONALIZATION_PIPELINE: f"{MUTATION_FUNCTIONALIZATION_PIPELINE}+{_FULL}"}
compile_lock = RLock()  # Bucketing and lowering temporarily replace process-wide methods.


def _validate_full_inductor(config, ctx):
    cfg = config.compile
    options = getattr(config, "full_inductor_options", None)
    if cfg.inductor_compilation != "full" or not is_a5() or not callable(options):
        raise ValueError("NPU Full Inductor requires DeepSeek V4.1 on A5 with inductor_compilation='full'")
    if getattr(config.loss, "num_chunks", 0) <= 1:
        raise ValueError("NPU Full Inductor requires chunked loss")
    if not cfg.enable_passes or cfg.precompile_artifact_dir:
        raise ValueError("Full Inductor requires live compilation with passes enabled")
    if ctx is None or ctx.pp_enabled:
        raise ValueError("Full Inductor requires a PP1 parallelism context")
    batch = config.training.num_tokens_per_microbatch_per_dp_rank * ctx.dp_replicate * ctx.dp_shard
    tokens = config.training.num_tokens_per_train_step
    if tokens >= 0 and tokens != batch:
        raise ValueError("Full Inductor requires one microbatch per step")


def configure_full_inductor(config, ctx):
    cfg = config.compile
    name = cfg.pass_pipeline
    if name in _PIPELINES.values():
        _validate_full_inductor(config, ctx)
    elif cfg.inductor_compilation == "full":
        if is_npu_auto_overlap_pipeline(name):
            logging.getLogger(__name__).warning("Auto Overlap skips NPU Full Inductor optimizations")
            return
        if name not in _PIPELINES:
            raise ValueError(f"Unsupported Full Inductor pass pipeline {name!r}")
        _validate_full_inductor(config, ctx)
        cfg.pass_pipeline = _PIPELINES[name]


def uses_full_inductor(config):
    return config.compile is not None and config.compile.pass_pipeline in _PIPELINES.values()


def build_full_inductor_passes(base, traced_result, config, *, parallelism_context=None):
    from .fsdp_passes import with_mixed_dtype_all_gather
    from .inductor_passes import compile_full_inductor

    _validate_full_inductor(config, parallelism_context)
    passes = _base_passes(base, traced_result, config, parallelism_context)
    options, extra = config.full_inductor_options()

    def replace(target, replacement, **kwargs):
        matches = [(i, fn) for i, fn in enumerate(passes) if isinstance(fn, partial) and fn.func is target]
        if len(matches) != 1 or target.__name__ in config.compile.disable_passes:
            raise ValueError(f"Full Inductor requires exactly one enabled {target.__name__}")
        index, original = matches[0]
        passes[index] = wrapped = partial(replacement, *original.args, **(original.keywords | kwargs))
        return wrapped.keywords

    bucket = upstream.joint_transformer_block_bucketing_reordering_pass
    params = replace(bucket, with_mixed_dtype_all_gather(bucket))
    if extra:
        plans = list(params["module_bucket_plans"])
        start = plans.index("tok_embeddings") + 1
        plans[start:start] = [name for name in extra if name not in plans]
        params["module_bucket_plans"] = plans
    replace(upstream.full_inductor_compilation_pass, compile_full_inductor, engram_options=options)
    return passes


for _base, _name in _PIPELINES.items():
    register_pass_pipeline(_name)(partial(build_full_inductor_passes, _base))
