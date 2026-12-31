# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CANN MegaMoE with fused routed and shared experts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import torch_npu
import torch_remat as remat
from torch.distributed.tensor import DTensor
from torchtitan.models.base.module import Module
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import ColumnParallelLinear, GroupedLinear, Linear, RowParallelLinear
from torchtitan.models.common.moe import MoE, RoutedExperts

from torchtitan_npu.patches.torch_npu.device import is_ascend910
from torchtitan_npu.patches.torchtitan.models.common.token_dispatcher import (
    AllToAllTokenDispatcher,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.distributed import ProcessGroup
    from torchtitan.distributed.parallelism_context import ParallelismContext

    from torchtitan_npu.ops.ascendc import mega_moe as mega_moe_ops

# The vendor SymmBuffer is a process-wide singleton, so every layer must agree on
# the geometry it was created with.
_MEGA_MOE_INIT_SIGNATURE: tuple[Any, ...] | None = None
_CONTEXT: mega_moe_ops.MegaMoeSymmBufferHandle | None = None


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _swiglu_limit(activation: SwiGLU.Config) -> float | None:
    """Return the SwiGLU clamp the fused op must apply to the experts."""
    limit = getattr(activation, "swiglu_limit", None)
    if limit is None:
        return None
    limit = float(limit)
    if limit <= 0.0:
        raise ValueError(f"MegaMoE requires a positive swiglu_limit; got {limit}.")
    return limit


def _hccl_buffer_size_mb(
    *,
    ep_world_size: int,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_max_tokens_per_rank: int,
    max_recv_token_num: int,
) -> int:
    """Required CCL window in megabytes for the A16W16 path."""
    from cann_ops_transformer.ops.mc2.mega_moe.mega_moe import _get_mega_moe_ccl_buffer_size

    required_mb = _get_mega_moe_ccl_buffer_size(
        ep_world_size=ep_world_size,
        moe_expert_num=num_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
        max_recv_token_num=max_recv_token_num,
        dispatch_quant_mode=0,
        dispatch_quant_out_dtype=None,
        combine_quant_mode=0,
        comm_alg="",
        combine_comm_mode=0,
        topk_weights_type=0,
        server_num=0,
    )
    return max(int(required_mb), 1)


def init_mega_moe_context(
    ep_group,
    *,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_max_tokens_per_rank: int,
    max_recv_token_num: int = 0,
) -> mega_moe_ops.MegaMoeSymmBufferHandle:
    """Create the process-wide handle: dedicated HCCL group, ``SymmBuffer`` and ``ep_group``.

    Mirrors the dispatcher buffer lifecycle: this component layer owns creation
    because the vendor requires a single, exclusively-owned SymmBuffer per
    process. The caller's ``ep_group`` is used by the backward collectives; the
    dedicated group created here belongs to the vendor buffer.
    """
    import cann_ops_transformer.ops.mc2.mega_moe as _vendor_mega_moe

    from torchtitan_npu.ops.ascendc import mega_moe as mega_moe_ops

    global _CONTEXT

    if ep_group is None:
        raise ValueError("init_mega_moe_context requires an EP process group; got None.")
    if not dist.is_initialized():
        raise RuntimeError("init_mega_moe_context requires torch.distributed to be initialized")
    if _CONTEXT is not None:
        raise RuntimeError(
            "MegaMoE context is already initialized in this process; "
            "call get_mega_moe_context() instead of init_mega_moe_context()"
        )

    # Warm the EP communicator so the first backward does not initialize HCCL
    # inside the autograd engine.
    ep_group._get_backend(torch.device("npu")).get_hccl_comm_name(dist.get_rank(ep_group))

    ranks = tuple(dist.get_process_group_ranks(ep_group))
    if len(ranks) < 2:
        raise ValueError(f"MegaMoE requires an EP group with at least 2 ranks, got {len(ranks)}.")
    if num_experts % len(ranks) != 0:
        raise ValueError(f"num_experts ({num_experts}) must be divisible by the EP group size ({len(ranks)}).")

    group_kwargs: dict[str, Any] = {
        "ranks": list(ranks),
        "backend": "hccl",
        "group_desc": "asc_mega_moe",
        "use_local_synchronization": True,
    }
    # A2/A3 use the KFC backend, which borrows HCCL's communicator buffer, so
    # the group needs an explicit size; other products allocate their own window.
    if is_ascend910():
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {
            "hccl_buffer_size": _hccl_buffer_size_mb(
                ep_world_size=len(ranks),
                num_experts=num_experts,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=intermediate_hidden,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                max_recv_token_num=max_recv_token_num,
            )
        }
        group_kwargs["pg_options"] = options
    mega_group: Any = dist.new_group(**group_kwargs)
    try:
        mega_group._get_backend(torch.device("npu")).get_hccl_comm_name(dist.get_rank(mega_group))
        sym_buffer = _vendor_mega_moe.get_symm_buffer_for_mega_moe(
            mega_group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            max_recv_token_num=max_recv_token_num,
            dispatch_quant_mode=0,
            dispatch_quant_out_dtype=None,
        )
    except BaseException:
        # No buffer depends on ``mega_group`` yet; release its communicator so a
        # retry in this process can create a fresh one.
        dist.destroy_process_group(mega_group)
        raise

    _CONTEXT = mega_moe_ops.MegaMoeSymmBufferHandle(
        sym_buffer=sym_buffer,
        ep_group=ep_group,
        mega_group=mega_group,
    )
    return _CONTEXT


def mega_moe_context_initialized() -> bool:
    """Whether this process already created the singleton MegaMoE handle."""
    return _CONTEXT is not None


def destroy_mega_moe_context() -> None:
    """Release the process-wide handle: the vendor ``SymmBuffer`` and its dedicated HCCL group.

    Idempotent; also clears the recorded geometry so every layer can initialize
    again. The caller's EP group passed to :func:`init_mega_moe_context` is not
    touched. Whether the vendor allows re-initialization afterwards depends on
    it releasing its communicator context in ``SymmBuffer.destroy()``.
    """
    global _CONTEXT, _MEGA_MOE_INIT_SIGNATURE
    if _CONTEXT is None:
        return
    handle = _CONTEXT
    _CONTEXT = None
    _MEGA_MOE_INIT_SIGNATURE = None
    try:
        handle.sym_buffer.destroy()
    finally:
        dist.destroy_process_group(handle.mega_group)


def get_mega_moe_context() -> mega_moe_ops.MegaMoeSymmBufferHandle:
    """Return the process-wide handle, or raise if ``parallelize`` has not created it."""
    if _CONTEXT is None:
        raise RuntimeError(
            "npu_mega_moe context is not initialized; MegaMoE._parallelize creates it before the first forward"
        )
    return _CONTEXT


class MegaMoECompute(Module):
    """Local-SPMD region that calls the fused routed + shared expert op."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        swiglu_limit: float | None = None

        def __post_init__(self) -> None:
            if self.swiglu_limit is not None and self.swiglu_limit <= 0.0:
                raise ValueError(f"MegaMoE requires a positive swiglu_limit; got {self.swiglu_limit}.")

    def __init__(
        self,
        config: Config,
        *,
        weight_modules: tuple[RoutedExperts, DenseFeedForward | None],
    ):
        super().__init__()
        # Held by reference only: the experts are built and parallelized by
        # ``MegaMoE``, so they must not be registered as children here.
        self.weight_modules = weight_modules
        self.swiglu_limit = config.swiglu_limit

    def _fused_forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        handle: mega_moe_ops.MegaMoeSymmBufferHandle,
    ) -> torch.Tensor:
        """Run the fused op from the local tensors and the stock weight layout."""
        routed, shared = self.weight_modules
        # The op is token-major; normalize any leading batch axis on all three
        # inputs the same way and restore it on the output. The leading dims
        # must agree so the flatten cannot silently misalign tokens.
        if not (x_TD.shape[:-1] == topk_scores_TK.shape[:-1] == topk_expert_ids_TK.shape[:-1]):
            raise ValueError(
                "MegaMoE expects matching token shapes; got "
                f"x={tuple(x_TD.shape)}, scores={tuple(topk_scores_TK.shape)}, "
                f"ids={tuple(topk_expert_ids_TK.shape)}."
            )
        x_shape = x_TD.shape
        x_TD = x_TD.flatten(0, -2)
        topk_scores_TK = topk_scores_TK.flatten(0, -2)
        # ``torch.topk`` returns int64 indices; the kernel requires int32.
        topk_ids_TK = topk_expert_ids_TK.flatten(0, -2).to(torch.int32)
        out_TD, _ = torch.ops.torchtitan_npu.npu_mega_moe(
            x_TD.bfloat16(),  # as the stock RoutedExperts: the expert FFN runs in bf16, cast silently
            topk_ids_TK,
            topk_scores_TK,
            _local(routed.w13.weight),
            _local(routed.w2.weight),
            handle,
            None if shared is None else _local(shared.w13.weight),
            None if shared is None else _local(shared.w2.weight),
            None,  # activation: default swiglu
            self.swiglu_limit,
        )
        # The stock routed experts return the activation dtype.
        return out_TD.reshape(x_shape).to(x_TD.dtype)

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
    ) -> torch.Tensor:
        if any(isinstance(t, DTensor) for t in (x_TD, topk_scores_TK, topk_expert_ids_TK)):
            raise ValueError("MegaMoECompute expects local tensors; the routed region must convert them first.")
        return remat.region(
            self._fused_forward,
            self.remat_region_name("mega_moe"),
            recompute=False,
        )(x_TD, topk_scores_TK, topk_expert_ids_TK, get_mega_moe_context())


class MegaMoE(MoE):
    """MoE whose routed and shared experts run in one fused op; the router is unchanged."""

    # The fused compute owns dispatch/combine; the stock token dispatcher config
    # remains only for its dedicated EP mesh and is never called in forward.
    owns_token_dispatch: bool = True

    @dataclass(kw_only=True, slots=True)
    class Config(MoE.Config):
        # Per-rank input-token bound (local_batch_size * seq_len / cp / tp) that
        # sizes the vendor SymmBuffer.
        num_max_tokens_per_rank: int
        expert_compute: MegaMoECompute.Config

    def __init__(self, config: Config):
        super().__init__(config)
        if config.num_max_tokens_per_rank <= 0:
            raise ValueError(f"num_max_tokens_per_rank must be positive, got {config.num_max_tokens_per_rank}.")
        self.num_max_tokens_per_rank = config.num_max_tokens_per_rank
        self.expert_compute = config.expert_compute.build(weight_modules=(self.routed_experts, self.shared_experts))

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        super()._parallelize(parallelism_context)
        if parallelism_context.tp_enabled:
            raise ValueError(
                "MegaMoE requires tensor_parallel_degree == 1: the fused kernel computes the full expert FFN."
            )
        # Re-use the token dispatcher's EP group: its mesh is the dedicated
        # group registered by the EP separation patch, while the context's EP
        # axis can alias the FSDP group.
        # The context entry owns the EP-size (>= 2) and divisibility checks.
        ep_mesh = self.routed_experts.token_dispatcher.ep_mesh
        if ep_mesh is None:
            raise ValueError("MegaMoE requires expert_parallel_degree > 1 (the fused kernel rejects EP=1).")
        self._init_mega_moe(ep_mesh.get_group(), num_experts=self.routed_experts.w13.group_size)

    def _init_mega_moe(self, ep_group: ProcessGroup, *, num_experts: int) -> None:
        """Create or reuse the process-wide vendor SymmBuffer for this layer's geometry.

        The buffer lives on a dedicated HCCL group built from the EP ranks; ``ep_group``
        itself is used by the backward collectives.
        """
        global _MEGA_MOE_INIT_SIGNATURE

        inner = self.routed_experts
        signature = (
            ep_group.group_name,
            num_experts,
            self.router.top_k,
            inner.w13.in_features,
            inner.w13.out_features,
            self.num_max_tokens_per_rank,
        )
        if _CONTEXT is None:
            init_mega_moe_context(
                ep_group,
                num_experts=num_experts,
                num_topk=self.router.top_k,
                hidden=inner.w13.in_features,
                intermediate_hidden=inner.w13.out_features,
                num_max_tokens_per_rank=self.num_max_tokens_per_rank,
            )
            _MEGA_MOE_INIT_SIGNATURE = signature
            return
        if signature != _MEGA_MOE_INIT_SIGNATURE:
            raise RuntimeError(
                f"MegaMoE context is already initialized with signature {_MEGA_MOE_INIT_SIGNATURE}, "
                f"got {signature}; all MoE layers must share the geometry, capacity and EP group."
            )

    def forward(
        self,
        x_TD: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        """Run the router, then the fused routed + shared experts."""
        topk_scores_TK, topk_expert_ids_TK, _ = self.router(
            x_TD,
            self.expert_bias_E,
            padding_mask_T=padding_mask_T,
            aux_loss_denominator=aux_loss_denominator,
            **router_kwargs,
        )
        return self._forward_experts(x_TD, topk_scores_TK, topk_expert_ids_TK)

    def _forward_experts(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
    ) -> torch.Tensor:
        """Run the fused expert compute region for the router outputs."""
        return self.expert_compute(x_TD, topk_scores_TK, topk_expert_ids_TK)


def _compute_sharding_config(base: ShardingConfig) -> ShardingConfig:
    """Derive the fused-compute local region from the stock routed-experts region."""
    # The stock routed-experts region takes this input; the fused op computes
    # the counts itself, so the compute region does not declare it.
    routed_count_input = "num_local_tokens_per_expert_E"
    # The fused compute is a local custom kernel, and ``out_dst_shardings``
    # alone is rejected upstream on the first forward redistribution.
    if not base.local_spmd:
        raise ValueError("MegaMoE requires the routed-expert region to be local (local_spmd=True).")
    if base.out_src_shardings is None:
        raise ValueError("MegaMoE requires the routed-expert source output sharding set by the model builder.")
    return ShardingConfig(
        in_src_shardings={
            name: layout for name, layout in (base.in_src_shardings or {}).items() if name != routed_count_input
        },
        in_dst_shardings=(
            None
            if base.in_dst_shardings is None
            else {name: layout for name, layout in base.in_dst_shardings.items() if name != routed_count_input}
        ),
        out_src_shardings=base.out_src_shardings,
        out_dst_shardings=base.out_dst_shardings,
        # ``MegaMoECompute`` owns no parameters or buffers of its own.
        state_shardings={},
        local_spmd=base.local_spmd,
    )


def _validate_shared_sharding_consistency(
    routed: RoutedExperts.Config,
    shared: DenseFeedForward.Config | None,
) -> None:
    """Require the shared region's layouts to match the routed region's.

    The fused op computes the shared FFN from the routed input and sums it into
    the routed output before either region's boundary redistribution, so the
    shared side cannot declare different input or output layouts.
    """
    if shared is None or shared.sharding_config is None or routed.sharding_config is None:
        return
    routed_sharding = routed.sharding_config
    shared_sharding = shared.sharding_config
    routed_in = (routed_sharding.in_dst_shardings or {}).get("x_TD") or (routed_sharding.in_src_shardings or {}).get(
        "x_TD"
    )
    shared_in = (shared_sharding.in_dst_shardings or {}).get("x") or (shared_sharding.in_src_shardings or {}).get("x")
    if shared_in != routed_in:
        raise ValueError("MegaMoE requires the shared experts' input layout to match the routed experts'.")
    if (
        shared_sharding.out_src_shardings != routed_sharding.out_src_shardings
        or shared_sharding.out_dst_shardings != routed_sharding.out_dst_shardings
    ):
        raise ValueError("MegaMoE requires the shared experts' output layout to match the routed experts'.")


# The fused op reads the stock BF16 expert weights and never runs the
# projections' ``forward``/``_grouped_mm``. LoRA, quantized and other subclasses
# keep extra parameters or compute there, so the factory accepts only the plain
# storage classes; exact-type membership, not ``isinstance``, is what rejects
# them. ``ColumnParallelLinear``/``RowParallelLinear`` are plain Linears here
# because ``_parallelize`` rejects tensor parallelism.
_STOCK_ROUTED_PROJECTIONS = (GroupedLinear.Config,)
_STOCK_SHARED_PROJECTIONS = (Linear.Config, ColumnParallelLinear.Config, RowParallelLinear.Config)


def _is_stock_routed_projection(projection: object) -> bool:
    return type(projection) in _STOCK_ROUTED_PROJECTIONS


def _is_stock_shared_projection(projection: object) -> bool:
    return type(projection) in _STOCK_SHARED_PROJECTIONS


def _validate_activation(activation) -> None:
    if not isinstance(activation, SwiGLU.Config):
        raise ValueError(f"MegaMoE fuses the experts with SwiGLU; got {type(activation).__qualname__}.")


def _validate_mega_moe_capacity(num_max_tokens_per_rank: int) -> None:
    if num_max_tokens_per_rank <= 0:
        raise ValueError(f"num_max_tokens_per_rank must be positive, got {num_max_tokens_per_rank}.")


def _validate_stock_expert_projections(
    routed: RoutedExperts.Config,
    shared: DenseFeedForward.Config | None,
    *,
    is_routed_projection_cls: Callable[[object], bool] = _is_stock_routed_projection,
    is_shared_projection_cls: Callable[[object], bool] = _is_stock_shared_projection,
) -> None:
    """Validate the MegaMoE ``asc`` contract.

    The projection type predicates default to the exact stock storage classes
    used by the BF16 path; a quantizing adaptor supplies its own predicates.
    This module stays unaware of quantization.  Callers compute the activation
    clamp and the fused-compute sharding after validation.
    """
    for name, projection in (("w13", routed.w13), ("w2", routed.w2)):
        if not is_routed_projection_cls(projection):
            raise ValueError(
                f"MegaMoE requires the stock routed-expert {name} (GroupedLinear) or an enabled adaptor; "
                f"got {type(projection).__qualname__}."
            )

    if routed.w2.in_features != routed.w13.out_features or routed.w2.out_features != routed.w13.in_features:
        raise ValueError(
            "MegaMoE requires routed w13/w2 to have compatible dimensions; got "
            f"w13.in_features={routed.w13.in_features}, w13.out_features={routed.w13.out_features}, "
            f"w2.in_features={routed.w2.in_features}, w2.out_features={routed.w2.out_features}."
        )

    if routed.output_postprocess is not None:
        raise ValueError("MegaMoE fuses the full expert FFN and does not support routed_experts.output_postprocess.")
    if not isinstance(routed.token_dispatcher, AllToAllTokenDispatcher.Config):
        # The fused op does its own dispatch; a static-buffer backend would only
        # allocate an unused communication buffer.
        raise ValueError(
            "MegaMoE requires the standard all-to-all token dispatcher, "
            f"got {type(routed.token_dispatcher).__qualname__}."
        )

    _validate_activation(routed.activation_fn)

    if routed.sharding_config is None:
        raise ValueError("MegaMoE requires the routed-expert shardings set by the model builder.")

    if shared is None:
        return

    if type(shared) is not DenseFeedForward.Config:
        raise ValueError(f"MegaMoE requires a DenseFeedForward shared expert; got {type(shared).__qualname__}.")
    for name in ("w13", "w2"):
        projection = getattr(shared, name)
        if not is_shared_projection_cls(projection):
            raise ValueError(
                f"MegaMoE requires the stock shared-expert {name} "
                f"(Linear, ColumnParallelLinear or RowParallelLinear) or an enabled adaptor; "
                f"got {type(projection).__qualname__}."
            )
        if projection.bias:
            raise ValueError(f"MegaMoE does not support a bias on shared_experts.{name}.")
    if shared.w13.in_features != routed.w13.in_features or shared.w13.out_features != routed.w13.out_features:
        raise ValueError(
            "MegaMoE supports a single shared expert with the same model shape and intermediate "
            "size as routed w13; got "
            f"shared w13.in_features={shared.w13.in_features}, "
            f"shared w13.out_features={shared.w13.out_features}, "
            f"routed w13.in_features={routed.w13.in_features}, "
            f"routed w13.out_features={routed.w13.out_features}."
        )
    if shared.w2.in_features != routed.w2.in_features or shared.w2.out_features != routed.w2.out_features:
        raise ValueError(
            "MegaMoE requires shared w2 to match routed w2; got "
            f"shared w2.in_features={shared.w2.in_features}, "
            f"shared w2.out_features={shared.w2.out_features}, "
            f"routed w2.in_features={routed.w2.in_features}, "
            f"routed w2.out_features={routed.w2.out_features}."
        )

    _validate_activation(shared.activation_fn)

    routed_limit = getattr(routed.activation_fn, "swiglu_limit", None)
    shared_limit = getattr(shared.activation_fn, "swiglu_limit", None)
    if shared_limit != routed_limit:
        raise ValueError(
            "MegaMoE requires a consistent activation clamp value; "
            f"got routed swiglu_limit={routed_limit} and shared swiglu_limit={shared_limit}."
        )


def build_compute_config(cfg: MoE.Config) -> MegaMoECompute.Config:
    routed = cfg.routed_experts
    shared = cfg.shared_experts
    _validate_stock_expert_projections(routed, shared)
    routed_limit = _swiglu_limit(cast("SwiGLU.Config", routed.activation_fn))
    compute_sharding = _compute_sharding_config(cast("ShardingConfig", routed.sharding_config))
    _validate_shared_sharding_consistency(routed, shared)
    return MegaMoECompute.Config(sharding_config=compute_sharding, swiglu_limit=routed_limit)
