# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parallelization for the system3 decoder.

DP/FSDP/HSDP and EP follow the shared decoder recipe: native AC policy first,
then ``apply_fsdp_to_decoder`` (routed experts land on the expert FSDP mesh
when EP > 1). The ``spmd_types`` sharding-config backend is the only supported
backend -- the shared decoder seam removed ``full_dtensor``'s input path
stack-wide, and the entry rejects it (and any other backend) fail-fast. The
small dim-0 parameters that dim-0 sharding would pad (the multimodal
``pos_embed`` tables, ``modality_type_embedding`` and the GDN2 ``da_proj``)
ride a replicated FSDP unit and all-reduce their gradients instead (see
``_system3_replicated_params``).

TP and CP fail fast: the ISA/GDN2 head axes and the mHC branch mixing would
need head-sharded layouts, and the compressed KV grid, GDN2 state and Engram
hash all span the full sequence (``System3Model.Config.update_from_config``
rejects both at the config level as well).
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
from torchtitan.distributed.full_dtensor import (
    resolve_fsdp_mesh,
    resolve_sparse_fsdp_mesh,
)
from torchtitan.models.common.decoder import Decoder

from torchtitan_npu.extensions.torchtitan.distributed.fsdp import apply_fsdp_to_decoder


def _shard_system3_engram_tables(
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


def _system3_replicated_params(model, *, fsdp_world: int) -> set[torch.nn.Parameter]:
    """Owner-approved dim-0 parameters that ride a replicated FSDP unit.

    Dim-0 FSDP sharding pads every parameter with ``dim0 % fsdp_world != 0``
    up to the next multiple of ``fsdp_world`` in every all-gather and
    reduce-scatter of its FSDP unit. At the production geometry
    (``preview40t_l20_multimodal``, dp_shard 1024) the dim-0 padding audit
    flags 183 parameters worth 59.45 GB/step of padded communication; the
    dominated entries move to a replicated FSDP placement instead: stored
    whole (no padding, no all-gather) and all-reduced over the DP mesh in
    backward. Included:

    - the image/audio/haptic ``pos_embed`` ([1, frames, width], dim-0 padded
      1024x: 25.8/19.3/12.9 GB/step of padded all-gather+reduce-scatter, vs
      34/25/17 MB replicate all-reduce),
    - ``modality_type_embedding`` ([5, hidden], 204.8x: 100.7 -> 0.7 MB),
    - the GDN2 ``da_proj`` weights ([heads*da, hidden], 5.33x: 100.7 ->
      25.2 MB per layer, 15 layers in the audited geometry).

    Excluded on purpose: the ratio-1.33 encoder weights (audio ``mlp_down``/
    ``qkv``/``stem_conv2``), whose replicate all-reduce exactly equals the
    padded all-gather+reduce-scatter (a layout change, not a placement
    change, is the real fix — the HyperMix ``fn`` precedent); the ratio-2.0
    point3d/haptic MLP and attention output weights, whose per-step padding
    is below the 2 MiB/step threshold; and the remaining tail (``mix_weights``
    256x but 24 KB, ``da_norm``, the encoder norms, the small stems and
    ``mlp_in`` — all below the same threshold). The MoE router carries no
    dim-0 padding at this geometry (its weight is [hidden, experts]).

    No-op at ``fsdp_world == 1``: a single-rank world neither pads nor
    all-gathers, so the plain FSDP path stays byte-identical there.
    """
    if fsdp_world <= 1:
        return set()
    replicated: set[torch.nn.Parameter] = set()
    modality_encoder = getattr(model, "modality_encoder", None)
    if modality_encoder is not None:
        for encoder_name in ("image_encoder", "audio_encoder", "haptic_encoder"):
            encoder = getattr(modality_encoder, encoder_name, None)
            if encoder is not None:
                replicated.add(encoder.pos_embed)
        replicated.add(modality_encoder.modality_type_embedding.weight)
    for block in model.layers.values():
        da_proj = getattr(block.attention, "da_proj", None)
        if da_proj is not None:
            replicated.add(da_proj.weight)
    return replicated


def parallelize_system3(
    model: Decoder,
    *,
    parallel_dims: ParallelDims,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig | None,
    dump_folder: str,
):
    """Apply AC, compile and data/expert parallelism to the model."""
    # ``spmd_types`` is the only supported backend: the shared decoder seam
    # removed full_dtensor's input path stack-wide, and any other value has
    # no implementation behind it (the previously kept default-DTensor mesh
    # branch was unreachable dead code).
    if parallelism.spmd_backend != "spmd_types":
        raise NotImplementedError(
            "system3 supports the spmd_types backend only, got "
            f"{parallelism.spmd_backend!r} (full_dtensor's input path was removed stack-wide)"
        )

    model_compile_enabled = compile_config.enable and "model" in compile_config.components

    if parallel_dims.cp_enabled:
        raise NotImplementedError(
            "system3 does not support context parallel: the compressed KV grid, "
            "GDN2 state and Engram hash span the full sequence"
        )

    # Module protocol: wires the EP mesh on the latent token dispatcher via
    # LatentRoutedExperts.parallelize; dense modules carry no sharding configs.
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

    dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallel_dims)
    edp_mesh, edp_mesh_dims = resolve_sparse_fsdp_mesh(parallel_dims)

    ignored_params = _shard_system3_engram_tables(
        model,
        edp_mesh=edp_mesh if parallel_dims.ep_enabled else dp_mesh,
        edp_mesh_dims=edp_mesh_dims if parallel_dims.ep_enabled else dp_mesh_dims,
    )
    # Replicate+all-reduce rides the spmd_types DTensor path (the replicated
    # unit takes the routed-expert spec path there); CP is rejected above, so
    # the FSDP world is the dp_shard axis alone.
    replicated_params = _system3_replicated_params(model, fsdp_world=parallel_dims.dp_shard)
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
