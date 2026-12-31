# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adaptor for MoE whose MXFP8 experts run through the fused A8W8 training pair.

The fused pair owns dispatch, the expert FFN, combine, and backward L1
recomputation.  It requires MXFP8 expert weights with per-weight quantization
configs, BF16 activations, a device Plan hand-off, and one HCCL EP group shared
by forward and backward.  Since the pair replaces the token dispatcher,
``MXMegaMoE`` borrows that dispatcher's dedicated EP group instead of creating
another communicator.

The adaptor preserves the stock Torchtitan parameter and checkpoint layout:
routed ``w13``/``w2`` stay ``(E, 2, F, D)`` / ``(E, D, F)`` and the shared pair
stays ``(2, F, D)`` / ``(D, F)``; only quantized payloads are handed to the op.
"""

from __future__ import annotations

__all__ = [
    "MXMegaMoE",
    "MXMegaMoECompute",
    "asc",
    "destroy_mx_mega_moe_context",
    "get_mx_mega_moe_context",
    "init_mx_mega_moe_context",
]

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import torch_remat as remat
from torch.distributed.tensor import DTensor
from torchtitan.config import derive, override
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import ColumnParallelLinear, GroupedLinear, Linear, RowParallelLinear
from torchtitan.models.common.moe import MoE, RoutedExperts

from torchtitan_npu.extensions.adaptor.torchao.recipes import _npu_quantized_module_cache
from torchtitan_npu.override.common.mega_moe import (
    MegaMoE,
    _compute_sharding_config,
    _local,
    _swiglu_limit,
    _validate_mega_moe_capacity,
    _validate_shared_sharding_consistency,
    _validate_stock_expert_projections,
)

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup
    from torchao_npu.ops.mx_mega_moe import MXMegaMoESymmBufferHandle
    from torchao_npu.wrapper_tensors import BlockMXTrainingWeightWrapperTensor, MXTrainingWeightWrapperTensor
    from torchtitan.models.base.sharding import ShardingConfig
    from torchtitan.models.common.activation import SwiGLU
    from torchtitan.models.common.feed_forward import DenseFeedForward


_CONTEXT: MXMegaMoESymmBufferHandle | None = None
_INIT_SIGNATURE: tuple[Any, ...] | None = None


def init_mx_mega_moe_context(
    ep_group: ProcessGroup,
    *,
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_max_tokens_per_rank: int,
    num_shared_experts: int,
) -> MXMegaMoESymmBufferHandle:
    """Create the process-wide fused training handle on a borrowed EP group.

    ``ep_group`` is the token dispatcher's dedicated EP group from the
    separated sparse mesh.  The fused pair owns dispatch, combine, and the
    expert FFN, so ``MXMegaMoE`` is its sole consumer; borrowing the group keeps
    EP communication on the separated communicator and lets FSDP
    all-gather/reduce-scatter overlap.  Both forward and backward use this
    group.

    In standard training the handle is a process-lifetime singleton created by
    the first ``MXMegaMoE`` module whose ``_parallelize`` runs (the module
    parallelization traversal order is not layer-index order).  Same-process
    multi-model training or reconfiguration with a different EP group, geometry,
    or capacity is unsupported.  ``destroy_mx_mega_moe_context()`` is a
    low-level collective teardown helper for tests and direct callers, not part
    of the trainer lifecycle.

    The group's lifetime belongs to the parallel context; this function neither
    creates nor destroys it.
    """
    global _CONTEXT

    if ep_group is None:
        raise ValueError("init_mx_mega_moe_context requires an EP process group; got None.")
    if not dist.is_initialized():
        raise RuntimeError("init_mx_mega_moe_context requires torch.distributed to be initialized")
    if _CONTEXT is not None:
        raise RuntimeError(
            "MX MegaMoE context is a process-lifetime singleton and is already initialized; "
            "call get_mx_mega_moe_context() instead. Same-process reconfiguration is unsupported."
        )

    ranks = tuple(dist.get_process_group_ranks(ep_group))
    if len(ranks) < 2:
        raise ValueError(f"MX MegaMoE requires an EP group with at least 2 ranks, got {len(ranks)}.")
    if num_experts % len(ranks):
        raise ValueError(f"num_experts ({num_experts}) must be divisible by the EP group size ({len(ranks)}).")

    from mega_moe_dsl.training.a8w8 import get_mega_moe_sym_buffer  # pyrefly: ignore [missing-import]
    from torchao_npu.ops.mx_mega_moe import MXMegaMoESymmBufferHandle

    buffer = get_mega_moe_sym_buffer(
        ep_group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts,
    )

    _CONTEXT = MXMegaMoESymmBufferHandle(sym_buffer=buffer)
    return _CONTEXT


def get_mx_mega_moe_context() -> MXMegaMoESymmBufferHandle:
    """Return the process-lifetime MegaMoE context."""
    if _CONTEXT is None:
        raise RuntimeError(
            "MX MegaMoE context is not initialized; MXMegaMoE._parallelize creates it before the first forward"
        )
    return _CONTEXT


def destroy_mx_mega_moe_context() -> None:
    """Collectively close the process-wide fused training buffer.

    This is a low-level teardown helper for tests and direct callers; standard
    TorchTitan training keeps the buffer for the process lifetime and does not
    call it.  All participating EP ranks must call it together before the
    borrowed EP group is destroyed.  It clears the singleton state so another
    initialization can run in the same process, but does not destroy the EP
    group, which remains owned by the parallel context.
    """
    global _CONTEXT, _INIT_SIGNATURE
    if _CONTEXT is None:
        return
    handle = _CONTEXT
    _CONTEXT = None
    _INIT_SIGNATURE = None
    handle.sym_buffer.close()


class MXMegaMoECompute(Module):
    """Local-SPMD region that calls the fused MXFP8 training forward."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        swiglu_limit: float | None = None
        enable_deterministic_algorithm: bool | None = None
        save_quantized_activations: bool = False
        recompute_l1: bool = True
        recompute_shared_l1: bool | None = None

        def __post_init__(self) -> None:
            if self.swiglu_limit is not None and self.swiglu_limit <= 0.0:
                raise ValueError(f"MX MegaMoE requires a positive swiglu_limit; got {self.swiglu_limit}.")

    def __init__(self, config: Config):
        super().__init__()
        self.swiglu_limit = config.swiglu_limit
        self.enable_deterministic_algorithm = config.enable_deterministic_algorithm
        self.save_quantized_activations = config.save_quantized_activations
        self.recompute_l1 = config.recompute_l1
        self.recompute_shared_l1 = config.recompute_shared_l1

    def _fused_forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        w13: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor,
        w2: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor,
        shared_w13: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor | None,
        shared_w2: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor | None,
        handle: MXMegaMoESymmBufferHandle,
    ) -> torch.Tensor:
        """Flatten token dimensions and run the fused MXFP8 forward op."""
        from torchao_npu.ops.mx_mega_moe import mx_mega_moe

        if not (x_TD.shape[:-1] == topk_scores_TK.shape[:-1] == topk_expert_ids_TK.shape[:-1]):
            raise ValueError(
                "MX MegaMoE expects matching token shapes; got "
                f"x={tuple(x_TD.shape)}, scores={tuple(topk_scores_TK.shape)}, ids={tuple(topk_expert_ids_TK.shape)}."
            )
        x_shape = x_TD.shape
        x_TD = x_TD.flatten(0, -2)
        topk_scores_TK = topk_scores_TK.flatten(0, -2)
        topk_expert_ids_TK = topk_expert_ids_TK.flatten(0, -2)
        out = mx_mega_moe(
            x_TD.bfloat16(),
            topk_expert_ids_TK,
            topk_scores_TK,
            w13,
            w2,
            shared_w13,
            shared_w2,
            handle,
            activation_clamp=self.swiglu_limit,
            deterministic=self.enable_deterministic_algorithm,
            save_quantized_activations=self.save_quantized_activations,
            recompute_l1=self.recompute_l1,
            recompute_shared_l1=self.recompute_shared_l1,
        )
        return out.reshape(x_shape).to(x_TD.dtype)

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        *,
        w13: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor,
        w2: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor,
        shared_w13: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor | None,
        shared_w2: MXTrainingWeightWrapperTensor | BlockMXTrainingWeightWrapperTensor | None,
    ) -> torch.Tensor:
        """Quantize expert payloads and run the fused forward in a retained remat region.

        Weights are passed by ``MXMegaMoE`` as keyword-only arguments so the
        local-SPMD wrapper only redistributes the positional token inputs.

        When FSDP does not supply a prequantized payload (prequantize disabled,
        not whitelisted, or fallback), when an FP4 ``MXTensor`` is converted to
        block MX, or when a high-precision MX weight is turned into a
        ``DualAxisMXTensor``, ``quantize_payload`` allocates a new quantized
        payload outside the retained remat region. ``_MXMegaMoE`` saves the
        resulting wrapper for backward, so FSDP resharding cannot reclaim that
        per-layer allocation until backward. This affects only memory lifetime,
        not numerics.
        """
        if any(isinstance(t, DTensor) for t in (x_TD, topk_scores_TK, topk_expert_ids_TK)):
            raise ValueError("MXMegaMoECompute expects local tensors; the routed region must convert them first.")
        from torchao_npu.ops.mx_mega_moe import quantize_payload

        w13 = quantize_payload(_local(w13))
        w2 = quantize_payload(_local(w2))
        if shared_w13 is None:
            assert shared_w2 is None
        else:
            assert shared_w2 is not None
            shared_w13 = quantize_payload(_local(shared_w13))
            shared_w2 = quantize_payload(_local(shared_w2))
        return remat.region(
            self._fused_forward,
            self.remat_region_name("mx_mega_moe"),
            recompute=False,
        )(x_TD, topk_scores_TK, topk_expert_ids_TK, w13, w2, shared_w13, shared_w2, get_mx_mega_moe_context())


class MXMegaMoE(MegaMoE):
    """MoE whose routed and shared experts run in the fused MXFP8 training op."""

    @dataclass(kw_only=True, slots=True)
    class Config(MegaMoE.Config):
        expert_compute: MXMegaMoECompute.Config  # pyrefly: ignore [bad-override]

    def __init__(self, config: Config):
        # Skip ``MegaMoE.__init__``: it builds the BF16 compute region with weight references.
        MoE.__init__(self, config)
        if config.num_max_tokens_per_rank <= 0:
            raise ValueError(f"num_max_tokens_per_rank must be positive, got {config.num_max_tokens_per_rank}.")
        self.num_max_tokens_per_rank = config.num_max_tokens_per_rank
        self.expert_compute = config.expert_compute.build()

    def _init_mega_moe(self, ep_group: ProcessGroup, *, num_experts: int) -> None:
        """Create or reuse the process-lifetime fused training context.

        ``ep_group`` is the dedicated EP group from
        ``token_dispatcher.ep_mesh.get_group()`` created by the EP separation
        patch.  It is borrowed, not owned or destroyed here.  The first
        ``MXMegaMoE`` whose ``_parallelize`` runs creates the context; all later
        modules in the process must match the recorded signature because
        same-process reconfiguration is unsupported.
        """
        global _INIT_SIGNATURE

        inner = self.routed_experts
        # The model stores the shared FFN as one ``(2, I, D)`` gate/up stack,
        # which the fused op consumes as a single shared expert.
        num_shared = 0 if self.shared_experts is None else 1
        signature = (
            ep_group.group_name,
            num_experts,
            self.router.top_k,
            inner.w13.in_features,
            inner.w13.out_features,
            self.num_max_tokens_per_rank,
            num_shared,
        )
        if _CONTEXT is None:
            init_mx_mega_moe_context(
                ep_group,
                num_experts=num_experts,
                num_topk=self.router.top_k,
                hidden=inner.w13.in_features,
                intermediate_hidden=inner.w13.out_features,
                num_max_tokens_per_rank=self.num_max_tokens_per_rank,
                num_shared_experts=num_shared,
            )
            _INIT_SIGNATURE = signature
            return
        if signature != _INIT_SIGNATURE:
            raise RuntimeError(
                f"MX MegaMoE context is process-lifetime and already initialized with signature {_INIT_SIGNATURE}, "
                f"got {signature}; all MoE layers must share the geometry, capacity, EP group and "
                "shared-expert count, and same-process reconfiguration is unsupported."
            )

    def _forward_experts(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
    ) -> torch.Tensor:
        shared_w13 = shared_w2 = None
        if self.shared_experts is not None:
            shared_w13 = self.shared_experts.w13.weight
            shared_w2 = self.shared_experts.w2.weight
        return self.expert_compute(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            w13=self.routed_experts.w13.weight,
            w2=self.routed_experts.w2.weight,
            shared_w13=shared_w13,
            shared_w2=shared_w2,
        )


def _quant_configs(node: object, name: str) -> tuple[Any, Any]:
    """Return the weight and activation quantization configs carried by ``node``."""
    swap = getattr(node, "_torchao_npu_config", None)
    if swap is None:
        raise ValueError(
            f"MX MegaMoE requires quantized expert projections; {name} has no _torchao_npu_config. "
            "Enable quantized training before applying this override."
        )
    weight_config, act_config = swap.weight_config, swap.activation_config
    if weight_config is None or act_config is None:
        raise ValueError(f"MX MegaMoE requires both weight and activation configs on {name}.")
    return weight_config, act_config


def _retrieve_quantized_config_cls(parent_cls: type[Module]) -> type | None:
    """Return the generated Config class for a quantized projection owner, if cached."""
    module_cls = _npu_quantized_module_cache.get(parent_cls)
    return None if module_cls is None else module_cls.Config


def _is_quantized_routed_projection(projection: object) -> bool:
    """Return whether ``projection`` is a quantized routed-expert projection."""
    generated = _retrieve_quantized_config_cls(GroupedLinear)
    return generated is not None and type(projection) is generated and hasattr(projection, "_torchao_npu_config")


def _is_quantized_shared_projection(projection: object) -> bool:
    """Return whether ``projection`` is a quantized shared-expert projection."""
    for parent_cls in (ColumnParallelLinear, RowParallelLinear, Linear):
        generated = _retrieve_quantized_config_cls(parent_cls)
        if generated is not None and type(projection) is generated:
            return hasattr(projection, "_torchao_npu_config")
    return False


def _validate_quant_configs(
    routed: RoutedExperts.Config,
    shared: DenseFeedForward.Config | None,
) -> None:
    """Validate per-weight quantization configs and shared-expert consistency.

    The MX or Block MX weight config type selects the matching training weight
    wrapper.  Routed ``w13`` and ``w2`` may use different wrapper types but must
    share an activation policy; each shared projection must match its routed
    counterpart in both weight and activation configs.
    """
    from torchao_npu.ops.mx_mega_moe import _BLOCK_SIZE, _validate_activation_config
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig

    def _check(node: object, name: str) -> tuple[object, object]:
        weight_config, act_config = _quant_configs(node, name)
        if type(weight_config) not in (MXQuantizeConfig, BlockMXQuantizeConfig):
            raise ValueError(
                f"{name} must use the MX or Block MX training weight wrapper; got {type(weight_config).__name__}."
            )
        if weight_config.elem_dtype is not torch.float8_e4m3fn:
            raise ValueError(f"{name} weight destination dtype must be float8_e4m3fn; got {weight_config.elem_dtype}.")
        if weight_config.block_size != _BLOCK_SIZE:
            raise ValueError(f"{name} weight block_size must be {_BLOCK_SIZE}; got {weight_config.block_size}.")
        _validate_activation_config(act_config, name=f"{name}.activation_config")
        return weight_config, act_config

    routed_w13 = _check(routed.w13, "routed_experts.w13")
    routed_w2 = _check(routed.w2, "routed_experts.w2")
    if routed_w13[1] != routed_w2[1]:
        raise ValueError("routed_experts.w13 and routed_experts.w2 must share one activation quant config.")

    if shared is None:
        return
    for shared_node, routed_pair, name in (
        (shared.w13, routed_w13, "shared_experts.w13"),
        (shared.w2, routed_w2, "shared_experts.w2"),
    ):
        weight_config, act_config = _check(shared_node, name)
        routed_weight, routed_act = routed_pair
        if weight_config != routed_weight:
            raise ValueError(f"{name} weight quant config must match its routed counterpart.")
        if act_config != routed_act:
            raise ValueError(f"{name} activation quant config must match its routed counterpart.")


@override(
    target=MoE.Config,
    description="Fused MXFP8 MegaMoE routed+shared experts (mega_moe_fwd/mega_moe_bwd); requires quantized experts",
)
def asc(cfg: MoE.Config, num_max_tokens_per_rank: int) -> MXMegaMoE.Config:
    """Replace the MoE expert computation with the fused MXFP8 training op."""
    _validate_mega_moe_capacity(num_max_tokens_per_rank)
    _validate_stock_expert_projections(
        cfg.routed_experts,
        cfg.shared_experts,
        is_routed_projection_cls=_is_quantized_routed_projection,
        is_shared_projection_cls=_is_quantized_shared_projection,
    )
    if not getattr(cfg.routed_experts.token_dispatcher, "absorb_router_scores", False):
        raise ValueError(
            "MegaMoE requires pre-W2 router scores (absorb_router_scores=True); got "
            f"absorb_router_scores={getattr(cfg.routed_experts.token_dispatcher, 'absorb_router_scores', False)}."
        )
    _validate_quant_configs(cfg.routed_experts, cfg.shared_experts)
    routed_limit = _swiglu_limit(cast("SwiGLU.Config", cfg.routed_experts.activation_fn))
    compute_sharding = _compute_sharding_config(cast("ShardingConfig", cfg.routed_experts.sharding_config))
    _validate_shared_sharding_consistency(cfg.routed_experts, cfg.shared_experts)
    return derive(
        cfg,
        MXMegaMoE.Config,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        expert_compute=MXMegaMoECompute.Config(
            sharding_config=compute_sharding,
            swiglu_limit=routed_limit,
        ),
    )
