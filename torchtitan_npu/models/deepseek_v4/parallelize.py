# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING, Any

import torch
from torch.fx.traceback import annotate_fn
from torchtitan.experiments.graph_trainer.common_utils import (
    annotate_module_fqns,
    annotate_moe_ep_regions,
    apply_simple_fsdp,
    matches_module_fqn_pattern,
)
from torchtitan.experiments.graph_trainer.compile import (
    apply_compile as apply_graph_trainer_compile,
)
from torchtitan.experiments.graph_trainer.configs import MOE_BLOCK_FQN, validate_ep_overlap_config

from torchtitan_npu.models.common.compile_policy import configure_model_compile

if TYPE_CHECKING:
    from torchtitan.config import TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.parallelism_context import ParallelismContext
    from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig

    from torchtitan_npu.config import ModelCompileConfig
    from torchtitan_npu.models.deepseek_v4.model import (
        DeepSeekV4Model,
        GraphTrainerDeepSeekV4Model,
    )


def _apply_compile_v4(model: DeepSeekV4Model, *, compile_config: ModelCompileConfig) -> None:
    """Compile each DeepSeek-V4 block with MoE-routing-aware fullgraph policy."""
    import logging

    from torchtitan.models.common.moe import RoundRobinTokenChoiceTopKRouter
    from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

    from torchtitan_npu.override.common.token_dispatcher import configure_dispatchers_for_compile
    from torchtitan_npu.override.deepseek_v4.compressor.ascendc import configure_compressors_for_compile

    from .moe import RoundRobinDeepSeekV4Router

    logger = logging.getLogger(__name__)
    configure_model_compile()
    configure_compressors_for_compile(model)

    blocks = [*model.layers.values(), *(model.mtp_layers if model.mtp_layers is not None else ())]
    routers = [
        router
        for block in blocks
        if (router := getattr(getattr(block, "feed_forward", None), "router", None)) is not None
    ]
    force_balanced_moe = bool(routers) and all(
        isinstance(router, (RoundRobinDeepSeekV4Router, RoundRobinTokenChoiceTopKRouter)) for router in routers
    )
    # Only EP>1 AllToAllTokenDispatcher passes data-dependent host split sizes to
    # all_to_all_single; DeepEP custom ops and EP=1 local dispatch keep fullgraph=True.
    has_ep_all_to_all = any(
        isinstance(module, AllToAllTokenDispatcher) and module.ep_mesh is not None
        for block in blocks
        for module in block.modules()
    )
    eager_all_to_all = compile_config.backend == "inductor" and not force_balanced_moe and has_ep_all_to_all
    fullgraph = (not eager_all_to_all) and compile_config.fullgraph
    configure_dispatchers_for_compile(model, eager_all_to_all=eager_all_to_all)

    for block in blocks:
        block.compile(backend=compile_config.backend, fullgraph=fullgraph)

    logger.info(
        "Compiling each V4 TransformerBlock with torch.compile "
        "(backend=%s, fullgraph=%s, force_balanced_moe=%s, eager_all_to_all=%s)",
        compile_config.backend,
        fullgraph,
        force_balanced_moe,
        eager_all_to_all,
    )


def parallelize_deepseek_v4(model, **kwargs):
    """Apply upstream eager parallelization with DSV4 FP32 parameter policies."""
    from torchtitan.models.base.model import BaseModel

    return BaseModel.parallelize(model, **kwargs)


def annotate_deepseek_v4(model: GraphTrainerDeepSeekV4Model) -> None:
    """Attach annotations to FX graph nodes for DeepSeek V4.

    - Expert Parallel (EP) annotations: Tags "dispatch", "combine", and "compute"
      regions in MoE for debugging purposes.
    - Module FQN annotation: Tags each submodule's forward with its
      fully-qualified name for downstream passes (bucketing, SAC region
      boundaries, etc.).
    """
    annotate_moe_ep_regions()
    annotate_module_fqns(model)


def _chunk_dsv4_moe_forward(forward, fqn: str):
    region = {"chunked_region_fqn": fqn}
    split = annotate_fn({**region, "chunked_region_role": "split_boundary"})(torch.split)
    bodies = tuple(
        annotate_fn({**region, "chunked_region_role": "body", "chunk_id": chunk_id})(forward) for chunk_id in (0, 1)
    )
    cat = annotate_fn({**region, "chunked_region_role": "materialization"})(torch.cat)

    @wraps(forward)
    def chunked_forward(x, *, input_ids_T=None, padding_mask_T=None, aux_loss_denominator=None):
        # DSV4's hash router needs token IDs split at the same boundary as x.
        num_tokens = x.shape[0]
        torch._check(num_tokens % 2 == 0, lambda: f"EP overlap requires an even token count in {fqn}")
        sizes = [num_tokens // 2] * 2
        hidden_chunks = split(x, sizes, dim=0)
        id_chunks = (None, None) if input_ids_T is None else split(input_ids_T, sizes, dim=0)
        mask_chunks = (None, None) if padding_mask_T is None else split(padding_mask_T, sizes, dim=0)
        return cat(
            [
                body(
                    hidden.contiguous(),
                    **({} if ids is None else {"input_ids_T": ids.contiguous()}),
                    padding_mask_T=None if mask is None else mask.contiguous(),
                    aux_loss_denominator=aux_loss_denominator,
                )
                for body, hidden, ids, mask in zip(bodies, hidden_chunks, id_chunks, mask_chunks, strict=True)
            ],
            dim=0,
        )

    return chunked_forward


def parallelize_graph_trainer_deepseek_v4(
    model: GraphTrainerDeepSeekV4Model,
    *,
    parallelism_context: ParallelismContext,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: GraphTrainerCompileConfig,
    activation_remat: Any,
    dump_folder: str,
):
    if parallelism_context.cp > 1:
        if not getattr(model.config, "_requires_cp_layout_specialization", False):
            raise ValueError("DeepSeek-V4 GraphTrainer CP requires a document CP graph model.")
        if parallelism_context.tp > 1 or parallelism_context.pp_enabled:
            raise ValueError("DeepSeek-V4 GraphTrainer document CP requires TP=PP=1.")

    token_divisor = parallelism_context.cp * (
        parallelism_context.tp if parallelism_context.enable_sequence_parallel else 1
    )
    token_budget = training.num_tokens_per_microbatch_per_dp_rank
    assert token_budget % token_divisor == 0, (
        f"Token budget {token_budget} must be divisible by the activation sharding degree {token_divisor}."
    )

    annotate_deepseek_v4(model)

    # SPMD declarations must be resolved even when every model-parallel axis is
    # singleton; the non-graph path applies the same unconditional lifecycle.
    with parallelism_context.activate_spmd():
        model._parallelize(parallelism_context)

    # Apply simple_fsdp unconditionally. The ``fsdp`` mesh always exists with a
    # real backend (see ParallelismContext._mesh_exist), even at degree 1, so that
    # MixedPrecisionPolicy's param_dtype cast still applies in single-GPU runs.
    # pyrefly: ignore [bad-assignment]
    model = apply_simple_fsdp(model, parallelism_context=parallelism_context, training=training)

    if compile_config.ep_overlap.enabled:
        _, module_fqn = validate_ep_overlap_config(compile_config.ep_overlap)
        if module_fqn != MOE_BLOCK_FQN:
            raise ValueError(f"DeepSeek-V4 EP overlap requires module_fqn={MOE_BLOCK_FQN!r}")
        for fqn, module in model.named_modules():
            if matches_module_fqn_pattern(module_fqn, fqn):
                module.forward = _chunk_dsv4_moe_forward(module.forward, fqn)  # pyrefly: ignore [bad-override]

    # Apply compilation based on mode
    # pyrefly: ignore [bad-assignment]
    model = apply_graph_trainer_compile(
        model,
        compile_config=compile_config,
        parallelism_context=parallelism_context,
    )

    return model
