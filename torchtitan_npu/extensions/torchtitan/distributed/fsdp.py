# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the LICENSE file.

"""TorchTitan 0.3 decoder FSDP helper with explicit ignored parameters.

Based on TorchTitan 086bf6c166ec85c1298eb5596fa9bf95f6a2d840.
Backport of the proposed generic interface; replace with upstream once available.
"""

# ruff: noqa: B905, RUF005, SIM108
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, DataParallelMeshDims, FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Shard
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    enable_fsdp_symm_mem,
    get_fsdp_reshard_after_forward_policy,
)
from torchtitan.tools.logging import logger

if TYPE_CHECKING:
    from torch.distributed.fsdp._fully_shard._fsdp_common import HSDPMeshInfo
    from torchtitan.models.common.decoder import Decoder


def _build_replicated_mesh_info(
    dp_mesh: DeviceMesh,
    dp_mesh_dims: "DataParallelMeshDims | None" = None,
) -> "HSDPMeshInfo":
    """Degenerate HSDP mesh info: replicate over the whole DP mesh, shard over one rank.

    A parameter placed on this mesh info forms its own FSDP unit with
    ``shard_mesh_size=1``: the full (unsharded) parameter is stored, dim-0
    sharding never pads it, and unshard all-gathers nothing (world size 1).
    Backward sums the gradient over the replicate axis, i.e. one all-reduce
    across the whole DP mesh — the FSDP2-native "replicate + all_reduce"
    placement for parameters whose dim-0 sharding would pad the all-gather
    bucket.

    Without ``dp_mesh_dims`` (plain fsdp2 storage) the mesh info is built
    directly. With ``dp_mesh_dims`` (spmd_types / full_dtensor storage) the
    mesh info must be SPMD-flavored: the spmd_types storage resolution
    requires a named full storage mesh and DP axes to type as ``spmd.R``, so
    the caller's DP axes are redeclared as replicate-only dims on the same
    storage mesh and the group takes the same spec path as its neighbors.
    The one-rank shard dim never appears in the SPMD dim names.
    """
    from torch.distributed.fsdp._fully_shard._fsdp_common import HSDPMeshInfo

    world = dp_mesh.size()
    mesh = DeviceMesh(
        dp_mesh.device_type,
        torch.arange(world).view(world, 1),
        mesh_dim_names=("dp_replicate", "fsdp"),
    )
    if dp_mesh_dims is not None:
        dp_names = (*dp_mesh_dims.shard_names, *dp_mesh_dims.replicate_names)
        return HSDPMeshInfo(
            mesh,
            shard_mesh_dim=1,
            replicate_mesh_dim=0,
            dp_mesh_dims=DataParallelMeshDims(shard=None, replicate=dp_names),
            spmd_mesh=dp_mesh,
        )
    return HSDPMeshInfo(mesh, shard_mesh_dim=1, replicate_mesh_dim=0)


def _forward_prefetch_targets(transformer_block: nn.Module) -> list[nn.Module]:
    """Include nested FSDP units, such as a separately sharded MoE router."""
    targets = [transformer_block]
    router = None
    candidates = [transformer_block]
    seen: set[int] = set()
    while candidates:
        candidate = candidates.pop()
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        router = getattr(getattr(candidate, "moe", None), "router", None)
        if router is not None:
            break
        for wrapper_name in ("_checkpoint_wrapped_module", "_orig_module"):
            wrapped = getattr(candidate, wrapper_name, None)
            if isinstance(wrapped, nn.Module):
                candidates.append(wrapped)
    if isinstance(router, FSDPModule):
        targets.append(router)
    return targets


def _backward_prefetch_targets(transformer_block: nn.Module) -> list[nn.Module]:
    """Include every FSDP unit consumed by a backward layer prefetch.

    MoE routers are sharded independently from their enclosing block. Forward
    prefetch already handles that nested unit. Backward must use the same target
    expansion or the router all-gather is launched only at its consumer and is
    fully exposed on the critical path.
    """
    return _forward_prefetch_targets(transformer_block)


def apply_fsdp_to_vision_encoder(
    vision_encoder: nn.Module,
    dp_mesh: DeviceMesh,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    reshard_after_forward_policy: str = "default",
    pp_enabled: bool = False,
    cpu_offload: bool = False,
    *,
    dp_mesh_dims: DataParallelMeshDims | None = None,
) -> None:
    """Upstream ``apply_fsdp_to_vision_encoder`` with a CPU offload policy.

    Upstream wraps the vision encoder without ``offload_policy``; under CPU
    offload the parameters still materialize on CPU, so unshard's foreach
    fast path fails on the CPU->NPU copy (device-mismatch error).
    """
    mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype)
    reshard_after_forward = get_fsdp_reshard_after_forward_policy(reshard_after_forward_policy, pp_enabled=pp_enabled)
    fsdp_config: dict[str, Any] = {"mesh": dp_mesh, "mp_policy": mp_policy}
    if dp_mesh_dims is not None:
        fsdp_config["dp_mesh_dims"] = dp_mesh_dims
    if cpu_offload:
        fsdp_config["offload_policy"] = CPUOffloadPolicy()
    fully_shard(
        vision_encoder,
        **fsdp_config,
        reshard_after_forward=reshard_after_forward,
    )


def apply_fsdp_to_decoder(
    model: "Decoder",
    dp_mesh: DeviceMesh,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    pp_enabled: bool,
    cpu_offload: bool = False,
    reshard_after_forward_policy: str = "default",
    ep_degree: int = 1,
    edp_mesh: DeviceMesh | None = None,
    dp_mesh_dims: "DataParallelMeshDims | None" = None,
    edp_mesh_dims: "DataParallelMeshDims | None" = None,
    enable_symm_mem: bool = False,
    *,
    ignored_params: set[nn.Parameter] | None = None,
    replicated_params: set[nn.Parameter] | None = None,
):
    """
    Apply data parallelism (via FSDP2) to a decoder-style transformer model.

    Shared by all dense and MoE decoders (llama3, qwen3, deepseek_v3,
    gpt_oss, qwen3_vl, ...). The MoE handling is a strict superset of the dense
    case: a dense model leaves ``ep_degree=1`` / ``edp_mesh=None`` and has no
    ``moe_enabled`` blocks, so every transformer block is sharded as a single
    FSDP unit and the expert-parallel prefetching below is skipped.

    Args:
        model (Decoder): The model to apply data parallelism to.
        dp_mesh (DeviceMesh): The device mesh to use for data parallelism.
        param_dtype (torch.dtype): The data type to use for model parameters.
        reduce_dtype (torch.dtype): The data type to use for reductions.
        pp_enabled (bool): Whether pipeline parallelism is enabled.
        cpu_offload (bool, optional): Whether to offload model parameters to
            CPU. Defaults to False.
        reshard_after_forward_policy (str, optional): The policy to use for
            resharding after the forward pass. Defaults to "default". Other
            options: "never", "always".
            - "default" applies default resharding behavior, implementing
              "smart defaults" for known optimal scenarios.
            - "always" enables ``reshard_after_forward`` for all forward passes.
            - "never" disables ``reshard_after_forward`` for all forward passes.
        ep_degree (int, optional): Expert-parallel degree. Defaults to 1 (no EP),
            in which case the MoE-specific sharding and prefetching are no-ops.
        edp_mesh (DeviceMesh | None, optional): The FSDP mesh for routed experts
            when EP > 1. Required (non-None) iff ``ep_degree > 1``.
        dp_mesh_dims: Under full_dtensor, ``fully_shard`` must flatten
            ``dp_shard`` and ``cp`` into a single FSDP shard dim, so it
            needs to know which axes of the multi-D SPMD mesh are
            data-parallel. We pass this explicitly via ``dp_mesh_dims``
            rather than letting FSDP infer it from mesh axis names: the
            naming contract between ``fully_shard`` and torchtitan is not
            strong enough to infer safely, and an explicit declaration
            avoids silent miscategorization when new mesh axes appear.
        edp_mesh_dims: Sibling of ``dp_mesh_dims`` for the sparse SPMD mesh
            used by routed experts. ``None`` outside full_dtensor.
        ignored_params: Parameters managed outside FSDP, forwarded to every shard.
        replicated_params: Parameters placed on a replicated FSDP unit
            (``shard_mesh_size=1``) instead of the dim-0 shard: stored whole
            with no all-gather, gradients all-reduced over the DP mesh in
            backward. Intended for small dim-0 parameters whose sharding
            would pad the all-gather/reduce-scatter buckets. Works with both
            plain parameters (fsdp2 backend) and DTensor parameters riding a
            full SPMD mesh (spmd_types / full_dtensor backends), where the
            replicated unit takes the same TP/EP spec path as the routed
            experts.
        enable_symm_mem (bool): Whether to enable symmetric-memory FSDP
            communication.
    """
    mp_policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    fsdp_config: dict[str, Any] = {"mesh": dp_mesh, "mp_policy": mp_policy}
    if ignored_params is not None:
        fsdp_config["ignored_params"] = ignored_params
    if dp_mesh_dims is not None:
        fsdp_config["dp_mesh_dims"] = dp_mesh_dims
    if cpu_offload:
        fsdp_config["offload_policy"] = CPUOffloadPolicy()

    reshard_after_forward = get_fsdp_reshard_after_forward_policy(reshard_after_forward_policy, pp_enabled)

    replicate_mesh_info = None
    replicate_set: set[nn.Parameter] = set()
    if replicated_params:
        replicate_mesh_info = _build_replicated_mesh_info(dp_mesh, dp_mesh_dims)
        replicate_set = replicated_params

    def _replicate_placement(
        base_fn: Any | None = None,
    ) -> Any | None:
        """Wrap a per-param placement fn with the replicated-unit diversion.

        ``None`` (no base fn) stays ``None`` when nothing is replicated, so
        the plain FSDP calls keep their fast path unchanged.
        """
        if replicate_mesh_info is None:
            return base_fn
        from torch.distributed.fsdp._fully_shard._fsdp_common import ShardPlacementResult

        def placement_fn(
            param: nn.Parameter,
            _base_fn: Any | None = base_fn,
            _replicated: set[nn.Parameter] = replicate_set,
            _mesh_info: Any = replicate_mesh_info,
        ) -> Any:
            if param in _replicated:
                return ShardPlacementResult(placement=Shard(0), mesh_info=_mesh_info)
            return _base_fn(param) if _base_fn is not None else None

        return placement_fn

    if model.enable_weight_tying:
        # When weights are tied, tok_embeddings and output share the same parameter.
        # Group them together in one FSDP unit to avoid duplicate all-gathers.
        modules = [m for m in (model.tok_embeddings, model.norm, model.lm_head) if m is not None]
        fully_shard(
            modules,
            **fsdp_config,
            reshard_after_forward=reshard_after_forward_policy == "always",
            shard_placement_fn=_replicate_placement(),
        )
    else:
        if model.tok_embeddings is not None:
            fully_shard(
                model.tok_embeddings,
                **fsdp_config,
                reshard_after_forward=reshard_after_forward,
                shard_placement_fn=_replicate_placement(),
            )
        # As an optimization, do not reshard_after_forward the last layers
        # by default since FSDP would prefetch them immediately.
        if model.norm is not None and model.lm_head is not None:
            fully_shard(
                [model.norm, model.lm_head],
                **fsdp_config,
                reshard_after_forward=reshard_after_forward_policy == "always",
                shard_placement_fn=_replicate_placement(),
            )

    for layer_id, transformer_block in model.layers.items():
        # NOTE: In an MoE layer, we use shard_placement_fn to apply different
        # FSDP mesh and shard placement to different parameters:
        # - When EP > 1: routed experts use edp_mesh, other params use dp_mesh
        # - When EP = 1: all params use the same FSDP mesh, but experts may
        #   use Shard(1) when FSDP degree > num_experts to avoid padding
        # Dense blocks (no ``moe_enabled``) fall through to a plain fully_shard.
        if getattr(transformer_block, "moe_enabled", False):
            assert hasattr(transformer_block, "moe")
            # Expert weights live on the grouped-GEMM child (inner_experts).
            # pyrefly: ignore [missing-attribute]
            experts = transformer_block.moe.routed_experts.inner_experts
            expert_params = set(experts.parameters())
            num_experts = experts.num_experts

            if ep_degree > 1:
                assert edp_mesh is not None
                shard_axes = edp_mesh_dims.shard if edp_mesh_dims is not None else "efsdp"
                assert shard_axes is not None
                efsdp_ep_size = edp_mesh[shard_axes].size() * ep_degree
            else:
                efsdp_ep_size = fsdp_config["mesh"].size()

            if efsdp_ep_size > num_experts:
                expert_shard_placement = Shard(1)
            else:
                expert_shard_placement = Shard(0)

            # When ep_degree == 1 and no Shard(1) override needed, skip
            # shard_placement_fn entirely for simplicity
            if ep_degree == 1 and expert_shard_placement == Shard(0):
                fully_shard(
                    transformer_block,
                    **fsdp_config,
                    reshard_after_forward=reshard_after_forward,
                    shard_placement_fn=_replicate_placement(),
                )
            elif ep_degree == 1:
                # ep_degree == 1 but need Shard(1) for experts to avoid padding
                def _experts_shard_placement_fn(
                    param: nn.Parameter,
                    _expert_params: set = expert_params,
                ) -> Shard | None:
                    if param in _expert_params:
                        return Shard(1)
                    return None

                fully_shard(
                    transformer_block,
                    **fsdp_config,
                    reshard_after_forward=reshard_after_forward,
                    shard_placement_fn=_replicate_placement(_experts_shard_placement_fn),
                )
            else:
                # ep_degree > 1: per-param mesh
                from torch.distributed.fsdp._fully_shard._fsdp_common import (
                    FSDPMeshInfo,
                    ShardPlacementResult,
                )
                from torch.distributed.fsdp._fully_shard._fsdp_init import (
                    _get_mesh_info,
                )

                assert edp_mesh is not None

                # Delegate to FSDP2's mesh-info builder. Under full_dtensor
                # (mesh_dims set) it extracts and FLATTENS the DP submesh from
                # the full SPMD mesh.
                edp_mesh_info = _get_mesh_info(edp_mesh, edp_mesh_dims)
                dp_mesh_info = _get_mesh_info(dp_mesh, dp_mesh_dims)
                # _get_mesh_info is typed to the DataParallelMeshInfo base; with
                # a shard dim it always yields FSDPMeshInfo/HSDPMeshInfo.
                assert isinstance(edp_mesh_info, FSDPMeshInfo)
                assert isinstance(dp_mesh_info, FSDPMeshInfo)

                def _shard_placement_fn(
                    param: nn.Parameter,
                    _expert_params: set = expert_params,
                    _expert_placement: Shard = expert_shard_placement,
                    _edp_mesh_info: FSDPMeshInfo = edp_mesh_info,
                    _dp_mesh_info: FSDPMeshInfo = dp_mesh_info,
                ) -> ShardPlacementResult:
                    if param in _expert_params:
                        return ShardPlacementResult(placement=_expert_placement, mesh_info=_edp_mesh_info)
                    else:
                        return ShardPlacementResult(placement=Shard(0), mesh_info=_dp_mesh_info)

                fully_shard(
                    transformer_block,
                    **fsdp_config,
                    reshard_after_forward=reshard_after_forward,
                    shard_placement_fn=_replicate_placement(_shard_placement_fn),
                )
        else:
            fully_shard(
                transformer_block,
                **fsdp_config,
                reshard_after_forward=reshard_after_forward,
                shard_placement_fn=_replicate_placement(),
            )

    fully_shard(model, **fsdp_config, shard_placement_fn=_replicate_placement())

    if enable_symm_mem:
        enable_fsdp_symm_mem(model)

    # Disable FSDP's automatic gradient division for all FSDP modules
    disable_fsdp_gradient_division(model)

    # HSDP when the data-parallel mesh carries a replicate axis, else pure FSDP.
    if "dp_replicate" in (dp_mesh.mesh_dim_names or ()):
        logger.info("Applied HSDP to the model")
    else:
        logger.info("Applied FSDP to the model")
    if cpu_offload:
        logger.info("Applied CPU Offloading to the model")

    # NOTE: set up explicit prefetching when EP is enabled, as D2H syncs
    # in EP could interfere with implicit prefetching in FSDP
    if ep_degree == 1:
        return

    # set up explicit prefetching when EP is enabled for forward
    transformer_blocks = list(model.layers.values())
    next_transformer_blocks = transformer_blocks[1:] + [None]

    if model.tok_embeddings is not None and len(model.layers) > 0:
        model.tok_embeddings.set_modules_to_forward_prefetch(_forward_prefetch_targets(transformer_blocks[0]))

    for transformer_block, next_transformer_block in zip(transformer_blocks, next_transformer_blocks):
        if next_transformer_block is not None:
            # pyrefly: ignore [not-callable]
            transformer_block.set_modules_to_forward_prefetch(_forward_prefetch_targets(next_transformer_block))
        elif model.norm is not None and model.lm_head is not None:
            # pyrefly: ignore [not-callable]
            transformer_block.set_modules_to_forward_prefetch([model.norm, model.lm_head])

    # set up explicit prefetching when EP is enabled for backward
    # pyrefly: ignore [no-matching-overload]
    reversed_transformer_blocks = list(reversed(model.layers.values()))
    prev_transformer_blocks = reversed_transformer_blocks[1:] + [None]

    if model.norm is not None and model.lm_head is not None and len(model.layers) > 0:
        model.lm_head.set_modules_to_backward_prefetch(_backward_prefetch_targets(reversed_transformer_blocks[0]))

    for transformer_block, prev_transformer_block in zip(reversed_transformer_blocks, prev_transformer_blocks):
        if prev_transformer_block is not None:
            # pyrefly: ignore [missing-attribute]
            transformer_block.set_modules_to_backward_prefetch(_backward_prefetch_targets(prev_transformer_block))
        elif model.tok_embeddings is not None:
            # pyrefly: ignore [missing-attribute]
            transformer_block.set_modules_to_backward_prefetch([model.tok_embeddings])
