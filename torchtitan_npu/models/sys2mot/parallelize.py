# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parallelization for the sys2mot VLA.

DP/FSDP follows the shared decoder recipe: native AC policy first, then
``apply_fsdp_to_decoder``. Every backbone block carries ``moe_enabled`` with a
``moe.routed_experts.inner_experts`` grouped-GEMM child, so the shared helper's
MoE branch applies; the vision encoder and the action stream ride the root
FSDP unit. The host-resident Engram tables shard their rows over the EP mesh
themselves and are excluded from FSDP via ``ignored_params``. The small dim-0
parameters that dim-0 sharding would pad (grouped output low-rank factors,
indexer score weights, Engram gate weights, action ``oa``/``position``) ride a
replicated FSDP unit and all-reduce their gradients instead (see
``_sys2mot_replicated_params``).

TP and CP fail fast (config level and here): the CSA2 head axis, the grouped
output low-rank factors and the mHC branch mixing would need sharded layouts,
and the compressed KV grid, Engram hash and the per-layer prefix/action joint
attention span the full sequence. EP follows the shared MoE decoder recipe:
the routed experts ride the expert-parallel FSDP mesh (efsdp) and the token
dispatcher runs the all-to-all exchange (local fallback at EP=1).
"""

import torch
from torchtitan.config import (
    TORCH_DTYPE_MAP,
    CompileConfig,
    ParallelismConfig,
    TrainingConfig,
)
from torchtitan.distributed import ParallelDims
from torchtitan.distributed.activation_checkpoint import ActivationCheckpointingConfig
from torchtitan.distributed.compile import apply_compile
from torchtitan.distributed.full_dtensor import resolve_fsdp_mesh, resolve_sparse_fsdp_mesh
from torchtitan.models.common.decoder import Decoder

from torchtitan_npu.extensions.torchtitan.distributed.fsdp import apply_fsdp_to_decoder


def _shard_sys2mot_engram_tables(
    model,
    *,
    edp_mesh,
    edp_mesh_dims,
) -> set[torch.nn.Parameter]:
    """Exclude CPU hash tables from FSDP and wire their sparse-grad replicas.

    A table FSDP does not manage still has replicas along the sparse
    data-parallel axes, and their owner-local sparse gradients have to be
    summed before the optimizer step.
    """
    ignored_params: set[torch.nn.Parameter] = set()
    for module in model.modules():
        if getattr(module, "uses_host_offload", False):
            ignored_params.add(module.weight)
            wire_replicas = getattr(module, "wire_sparse_grad_replicas", None)
            if wire_replicas is not None:
                wire_replicas(edp_mesh=edp_mesh, edp_mesh_dims=edp_mesh_dims)
    return ignored_params


def _sys2mot_replicated_params(model, *, fsdp_world: int) -> set[torch.nn.Parameter]:
    """Owner-approved dim-0 parameters that ride a replicated FSDP unit.

    Dim-0 FSDP sharding pads every parameter with ``dim0 % fsdp_world != 0``
    up to the next multiple of ``fsdp_world`` in every all-gather and
    reduce-scatter of its FSDP unit. The grouped output low-rank factors
    (``attention.oa`` [o_groups, o_rank, group_dim] -> 16x padding at the
    production world 128), the indexer score weights, the Engram gate weights
    and the action stream's ``oa``/``position`` dominate that padding (see the
    D2 communication-view findings); they move to a replicated FSDP placement
    instead: stored whole (no padding, no all-gather) and all-reduced over the
    DP mesh in backward.

    Excluded on purpose: the HyperMix ``fn`` mixing weights (their
    communication-to-memory ratio under replicate is roughly 1:1 — a layout
    change, not a placement change, is the real fix), the MoE router (padding
    ratio 1.14x makes the all-reduce more expensive than the padded
    all-gather/reduce-scatter), and parameters below the 2 MiB/step padding
    threshold (``action.out``, the sinks, the base/scale factors).

    No-op at ``fsdp_world == 1``: a single-rank world neither pads nor
    all-gathers, so the plain FSDP path stays byte-identical there.
    """
    if fsdp_world <= 1:
        return set()
    replicated: set[torch.nn.Parameter] = set()
    for block in model.layers.values():
        attention = block.attention
        replicated.add(attention.oa)
        if attention.indexer is not None:
            replicated.add(attention.indexer.weights.weight)
        engram = getattr(block, "engram", None)
        if engram is not None:
            replicated.add(engram.q_weight)
            replicated.add(engram.k_weight)
    action = model.action
    for block in action.blocks:
        replicated.add(block.oa)
    replicated.add(action.position)
    return replicated


def parallelize_sys2mot(
    model: Decoder,
    *,
    parallel_dims: ParallelDims,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig | None,
    dump_folder: str,
):
    """Apply AC, compile and data parallelism to the model."""
    if parallelism.spmd_backend == "full_dtensor":
        raise NotImplementedError("full_dtensor is not supported for sys2mot.")

    model_compile_enabled = compile_config.enable and "model" in compile_config.components

    if parallel_dims.cp_enabled:
        raise NotImplementedError(
            "sys2mot does not support context parallel: the CSA2 compressed KV "
            "grid, Engram hash and the per-layer prefix/action joint attention "
            "span the full sequence"
        )

    if parallelism.spmd_backend == "spmd_types" or parallel_dims.tp_enabled or parallel_dims.ep_enabled:
        # Module protocol: sharding configs are replicated on TP (rejected
        # above); with EP this wires the dispatcher's EP meshes.
        model.parallelize(parallel_dims)

    if ac_config is not None:
        ac_policy = ac_config.build(dump_folder=dump_folder)
        ac_policy.apply(model)

    if model_compile_enabled:
        apply_compile(
            model,
            compile_config=compile_config,
            parallel_dims=parallel_dims,
        )

    if parallelism.spmd_backend == "spmd_types":
        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallel_dims)
        edp_mesh, edp_mesh_dims = resolve_sparse_fsdp_mesh(parallel_dims)
    else:
        dp_mesh_names = ["dp_replicate", "fsdp"] if parallel_dims.dp_replicate_enabled else ["fsdp"]
        dp_mesh = parallel_dims.get_mesh(dp_mesh_names)
        dp_mesh_dims = None
        edp_mesh = None
        edp_mesh_dims = None
        if parallel_dims.ep_enabled:
            edp_mesh_names = ["dp_replicate", "efsdp"] if parallel_dims.dp_replicate_enabled else ["efsdp"]
            edp_mesh = parallel_dims.get_optional_mesh(edp_mesh_names)

    # Host tables are unmanaged everywhere (EP degree included): each one
    # shards itself over EP at EP>1 and reduces its sparse gradient across
    # the data-parallel replicas of its shard.
    ignored_params = _shard_sys2mot_engram_tables(
        model,
        edp_mesh=edp_mesh if parallel_dims.ep_enabled else dp_mesh,
        edp_mesh_dims=edp_mesh_dims if parallel_dims.ep_enabled else dp_mesh_dims,
    )
    # Replicate+all-reduce rides both the plain FSDP2 path and the spmd_types
    # DTensor path (the replicated unit takes the routed-expert spec path
    # there); only the full-dtensor backend has no sys2mot support at all.
    replicated_params = _sys2mot_replicated_params(model, fsdp_world=parallel_dims.dp_shard * parallel_dims.cp)
    apply_fsdp_to_decoder(
        model,
        dp_mesh,
        ignored_params=ignored_params,
        replicated_params=replicated_params,
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        pp_enabled=parallel_dims.pp_enabled,
        cpu_offload=training.enable_cpu_offload,
        reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
        ep_degree=parallel_dims.ep,
        edp_mesh=edp_mesh,
        dp_mesh_dims=dp_mesh_dims,
        edp_mesh_dims=edp_mesh_dims,
    )

    return model
