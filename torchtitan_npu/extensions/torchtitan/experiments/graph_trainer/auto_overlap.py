# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""NPU auto-overlap pass for GraphTrainer."""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING

from torchtitan.experiments.graph_trainer.configs import MOE_BLOCK_FQN
from torchtitan.experiments.graph_trainer.registry import (
    PASS_PIPELINE_REGISTRY,
    register_pass_pipeline,
)

from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer.utils import (
    assign_stable_node_tags,
    canonical_order,
    dump_fx_graph,
    node_id,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable

AUTO_OVERLAP_PIPELINE = "npu_auto_overlap"
MUTATION_FUNCTIONALIZATION_PIPELINE = "mutation-functionalization"
MUTATION_FUNCTIONALIZATION_AUTO_OVERLAP_PIPELINE = "mutation-functionalization+npu_auto_overlap"
_AUTO_OVERLAP_PIPELINES = {
    "default": AUTO_OVERLAP_PIPELINE,
    MUTATION_FUNCTIONALIZATION_PIPELINE: (MUTATION_FUNCTIONALIZATION_AUTO_OVERLAP_PIPELINE),
}
_CP_OVERLAP_PIPELINES = {
    "cp_overlap": "default",
    "mutation-functionalization+cp_overlap": MUTATION_FUNCTIONALIZATION_PIPELINE,
}
_EP_OVERLAP_SCHEDULE_PASS = "ep_overlap_schedule_pass"
_EAGER_CHUNK_METADATA_PASS = "populate_eager_chunk_metadata_pass"
_WHOLE_GRAPH_CALIBRATION_ROUNDS = 2


def _pass_name(pass_fn: Callable) -> str:
    return getattr(getattr(pass_fn, "func", pass_fn), "__name__", "")


def is_npu_auto_overlap_pipeline(name: str) -> bool:
    """Return whether ``name`` selects an NPU auto-overlap composition."""
    return name in _AUTO_OVERLAP_PIPELINES.values()


def npu_moe_auto_overlap_pass(
    gm,
    _example_inputs,
    *,
    config,
    run_graph=None,
):
    """Benchmark and schedule the configured NPU MoE regions."""
    debug = getattr(config, "npu_auto_overlap_debug", False)
    if debug:
        dump_fx_graph(gm, prefix="auto_overlap_before")
    from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer.npu_moe_auto_scheduler import (
        NpuMoeAutoOverlapScheduler,
    )
    from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer.whole_graph_benchmark import (
        profile_whole_graph_costs,
    )

    ep_overlap_config = getattr(config.compile, "ep_overlap", None)
    module_pattern = getattr(
        ep_overlap_config,
        "module_fqn",
        MOE_BLOCK_FQN,
    )
    assign_stable_node_tags(gm)
    original_order = canonical_order(gm)

    scheduler = NpuMoeAutoOverlapScheduler(
        gm,
        module_pattern=module_pattern,
        canonical_order_override=original_order,
        debug=debug,
    )
    scheduled = scheduler.run()
    if run_graph is None:
        logger.warning(
            "Skipped NPU auto-overlap whole-graph calibration because "
            "the joint graph builder did not provide a candidate runner; keeping "
            "the first benchmark-driven schedule"
        )
    else:
        for calibration_round in range(1, _WHOLE_GRAPH_CALIBRATION_ROUNDS + 1):
            # Profile and reschedule the graph produced by the previous round.
            # Stable IDs and canonical heuristic order stay fixed.
            fallback_costs = scheduler.costs_by_node_id
            logger.info(
                "NPU auto-overlap calibration round starting: calibration_round=%d total_rounds=%d cost_nodes=%d",
                calibration_round,
                _WHOLE_GRAPH_CALIBRATION_ROUNDS,
                len(fallback_costs),
            )
            profile_costs = profile_whole_graph_costs(
                scheduled,
                run_graph,
                profile_node_ids=frozenset(fallback_costs),
                calibration_round=calibration_round,
                debug=debug,
            )
            if profile_costs is None:
                logger.warning(
                    "Stopped NPU auto-overlap calibration after round %d; keeping the previous schedule",
                    calibration_round,
                )
                break
            # Whole-graph measurements replace prior costs directly; missing
            # measurements retain the latest available cost.
            applied_costs = fallback_costs | profile_costs.aligned_ms

            def calibrated_cost(
                node,
                *,
                applied_costs=applied_costs,
                fallback_costs=fallback_costs,
                aligned_costs=profile_costs.aligned_ms,
                calibration_round=calibration_round,
            ):
                stable_id = node_id(node)
                if stable_id is None:
                    raise RuntimeError(f"FX node {node.name} has no auto-overlap node ID")
                previous_ms = fallback_costs.get(stable_id, 0.0)
                measured_ms = aligned_costs.get(stable_id)
                cost = applied_costs.get(stable_id, 0.0)
                if debug:
                    logger.info(
                        "NPU auto-overlap calibration applied cost: "
                        "calibration_round=%d schedule_round=%d node_id=%s "
                        "node=%s target=%s previous_ms=%.6f scheduler_ms=%.6f "
                        "delta_ms=%.6f source=%s",
                        calibration_round,
                        calibration_round + 1,
                        stable_id,
                        node.name,
                        node.target,
                        previous_ms,
                        cost,
                        cost - previous_ms,
                        "previous_round_fallback" if measured_ms is None else "whole_graph_profile",
                    )
                return cost

            scheduler = NpuMoeAutoOverlapScheduler(
                scheduled,
                module_pattern=module_pattern,
                compute_cost_fn=calibrated_cost,
                use_profile_compute_costs=True,
                collective_cost_fn=calibrated_cost,
                align_across_ranks=False,
                canonical_order_override=original_order,
                debug=debug,
            )
            # Callbacks are consumed synchronously here, before loop state
            # changes. No single-op benchmark is rerun in calibrated rounds.
            scheduled = scheduler.run()
            next_costs = scheduler.costs_by_node_id
            logger.info(
                "NPU auto-overlap calibration round completed: "
                "calibration_round=%d measured_nodes=%d aligned_nodes=%d "
                "fallback_nodes=%d",
                calibration_round,
                len(profile_costs.local_ms),
                len(profile_costs.aligned_ms),
                len(next_costs.keys() - profile_costs.aligned_ms.keys()),
            )
    scheduled.graph.lint()
    if debug:
        dump_fx_graph(scheduled, prefix="auto_overlap_after")
    return scheduled


def _configure_npu_auto_overlap_passes(
    passes: list[Callable],
    config,
    *,
    run_graph=None,
) -> list[Callable]:
    """Insert the only supported NPU MoE scheduler pass into ``passes``."""
    precompile_artifact_dir = getattr(
        config.compile,
        "precompile_artifact_dir",
        "",
    )
    if precompile_artifact_dir:
        logger.warning(
            "Skipped NPU auto-overlap because a precompiled artifact is "
            "being loaded; keeping the original runtime graph-pass pipeline"
        )
        return passes

    schedule_passes = [pass_fn for pass_fn in passes if _pass_name(pass_fn) == _EP_OVERLAP_SCHEDULE_PASS]
    metadata_passes = [pass_fn for pass_fn in passes if _pass_name(pass_fn) == _EAGER_CHUNK_METADATA_PASS]
    if len(schedule_passes) != 1 or len(metadata_passes) != 1:
        logger.warning(
            "Skipped NPU auto-overlap because its required pass pipeline "
            "is unavailable: %s=%d, %s=%d; keeping the "
            "original graph-pass pipeline",
            _EP_OVERLAP_SCHEDULE_PASS,
            len(schedule_passes),
            _EAGER_CHUNK_METADATA_PASS,
            len(metadata_passes),
        )
        return passes

    schedule_index = passes.index(schedule_passes[0])
    if passes.index(metadata_passes[0]) >= schedule_index:
        logger.warning(
            "Skipped NPU auto-overlap because the original pass order is "
            "unsupported: %s must precede %s; keeping the original "
            "graph-pass pipeline",
            _EAGER_CHUNK_METADATA_PASS,
            _EP_OVERLAP_SCHEDULE_PASS,
        )
        return passes

    # Install the compatibility patch only after confirming that this pipeline
    # will use auto-overlap. Remove it after the torch_npu support lands.
    from torchtitan_npu.patches.torch_npu import inductor_benchmarking

    inductor_benchmarking.apply()

    # Eager chunking already provides the region metadata at this position.
    from torchtitan.experiments.graph_trainer.ep_overlap_pass import (
        ep_overlap_validate_pass,
    )

    schedule_pass = schedule_passes[0]
    if isinstance(schedule_pass, functools.partial):
        validation_kwargs = dict(schedule_pass.keywords or {})
        # The pinned validator uses ``require_all_to_all`` only on its
        # scheduling branch and raises when ``reorder=False``. The NPU
        # scheduler below independently requires a matching chunked region.
        validation_kwargs["require_all_to_all"] = False
        validation_pass = functools.partial(
            ep_overlap_validate_pass,
            *schedule_pass.args,
            **validation_kwargs,
        )
    else:
        validation_pass = ep_overlap_validate_pass
    schedule = functools.partial(npu_moe_auto_overlap_pass, config=config, run_graph=run_graph)
    next_pass_index = schedule_index + 1
    return [*passes[:schedule_index], validation_pass, schedule, *passes[next_pass_index:]]


def enable_npu_auto_overlap(config):
    """Select the NPU auto-overlap composition for the current base pipeline."""
    base_pipeline = config.compile.pass_pipeline
    try:
        config.compile.pass_pipeline = _AUTO_OVERLAP_PIPELINES[base_pipeline]
    except KeyError as error:
        supported = ", ".join(sorted(_AUTO_OVERLAP_PIPELINES))
        raise ValueError(
            f"NPU auto-overlap does not support base pass pipeline {base_pipeline!r}; supported pipelines: {supported}"
        ) from error
    return config


def _construct_npu_auto_overlap_pipeline(
    base_pipeline: str,
    traced_result,
    config,
    *,
    parallelism_context=None,
    run_graph=None,
) -> list[Callable]:
    """Build ``base_pipeline`` with EP validation and NPU scheduling."""
    passes = _base_passes(base_pipeline, traced_result, config, parallelism_context)
    passes = _configure_npu_auto_overlap_passes(passes, config, run_graph=run_graph)
    if _cp_overlap_enabled(config.compile):
        return _insert_cp_overlap_pass(passes, config)
    return passes


def _base_passes(base_pipeline, traced_result, config, parallelism_context) -> list[Callable]:
    if base_pipeline == "default":
        from torchtitan.experiments.graph_trainer.passes import (
            construct_default_graph_passes,
        )

        pipeline_fn = construct_default_graph_passes
    else:
        pipeline_fn = PASS_PIPELINE_REGISTRY.get(base_pipeline)
        if pipeline_fn is None:
            raise ValueError(f"Base pass pipeline {base_pipeline!r} is not registered")

    return pipeline_fn(traced_result, config, parallelism_context=parallelism_context)


@register_pass_pipeline(AUTO_OVERLAP_PIPELINE)
def construct_npu_auto_overlap_passes(
    traced_result,
    config,
    *,
    parallelism_context=None,
    run_graph=None,
) -> list[Callable]:
    """Build the default pipeline with the NPU MoE scheduler as its EP pass."""
    return _construct_npu_auto_overlap_pipeline(
        "default",
        traced_result,
        config,
        parallelism_context=parallelism_context,
        run_graph=run_graph,
    )


# Compatibility composition for the local functionalization backport in
# torchtitan_npu/patches/torchtitan/experiments/graph_trainer/
# functionalize_recompute_mutations.py.
# Remove this pipeline after pytorch/torchtitan#4708 lands in the pinned
# TorchTitan dependency with equivalent pipeline support.
@register_pass_pipeline(MUTATION_FUNCTIONALIZATION_AUTO_OVERLAP_PIPELINE)
def construct_mutation_functionalization_npu_auto_overlap_passes(
    traced_result,
    config,
    *,
    parallelism_context=None,
    run_graph=None,
) -> list[Callable]:
    """Compose the local mutation-functionalization pipeline with the NPU scheduler."""
    return _construct_npu_auto_overlap_pipeline(
        MUTATION_FUNCTIONALIZATION_PIPELINE,
        traced_result,
        config,
        parallelism_context=parallelism_context,
        run_graph=run_graph,
    )


def _cp_overlap_enabled(compile_config) -> bool:
    return getattr(getattr(compile_config, "cp_overlap", None), "enabled", False)


def _validate_cp_overlap(compile_config) -> None:
    if not compile_config.enable_passes:
        raise ValueError("CP overlap requires compile.enable_passes=True")
    if compile_config.precompile_artifact_dir:
        raise ValueError("CP overlap does not support precompiled artifacts")
    if "npu_cp_overlap_pass" in getattr(compile_config, "disable_passes", ()):
        raise ValueError("CP overlap requires npu_cp_overlap_pass")


def resolve_cp_overlap_pipeline(compile_config) -> str:
    """Keep the selected EP scheduler and enable CP independently."""
    name = compile_config.pass_pipeline
    if not _cp_overlap_enabled(compile_config) and name not in _CP_OVERLAP_PIPELINES:
        return name
    _validate_cp_overlap(compile_config)
    if is_npu_auto_overlap_pipeline(name) and compile_config.ep_overlap.enabled:
        return name
    for cp_pipeline, base in _CP_OVERLAP_PIPELINES.items():
        if name in (cp_pipeline, base, _AUTO_OVERLAP_PIPELINES[base]):
            return cp_pipeline
    raise ValueError(f"CP overlap does not support pass pipeline {name!r}")


def _construct_cp_overlap_pipeline(
    base_pipeline: str,
    traced_result,
    config,
    *,
    parallelism_context=None,
) -> list[Callable]:
    passes = _base_passes(base_pipeline, traced_result, config, parallelism_context)
    return _insert_cp_overlap_pass(passes, config)


def _insert_cp_overlap_pass(passes: list[Callable], config) -> list[Callable]:
    """Schedule CP on executable FX after regional lowering, independent of EP scheduling."""
    _validate_cp_overlap(config.compile)
    if getattr(config.parallelism, "context_parallel_degree", 1) <= 1:
        raise ValueError("CP overlap requires context_parallel_degree > 1")
    if getattr(config.parallelism, "pipeline_parallel_degree", 1) != 1:
        raise ValueError("CP overlap currently requires pipeline_parallel_degree=1")
    if not getattr(config.model, "_supports_document_cp_overlap", False):
        raise ValueError("CP overlap requires a DeepSeek V4 or V4.1 document-CP GraphTrainer text model")
    from .cp_overlap import npu_cp_overlap_pass

    names = [_pass_name(fn) for fn in passes]
    regional = "regional_inductor_pass"
    if names.count(regional) != 1 or regional in getattr(config.compile, "disable_passes", ()):
        raise ValueError("CP overlap requires regional_inductor_pass exactly once")
    index = names.index(regional) + 1
    return [*passes[:index], npu_cp_overlap_pass, *passes[index:]]


for _pipeline_name, _base_pipeline in _CP_OVERLAP_PIPELINES.items():
    register_pass_pipeline(_pipeline_name)(functools.partial(_construct_cp_overlap_pipeline, _base_pipeline))
