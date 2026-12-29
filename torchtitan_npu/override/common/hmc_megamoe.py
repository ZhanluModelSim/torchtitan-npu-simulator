# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""BF16 and FP8 MegaMoE execution with TorchTitan-owned expert weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from weakref import WeakValueDictionary

import spmd_types as spmd
import torch_remat as remat
from torch.distributed.tensor import DTensor
from torchtitan.config import derive, override
from torchtitan.distributed.spmd_types import spmd_sparse_mesh
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts

from torchtitan_npu.models.common.activation import LimitedSwiGLU

if TYPE_CHECKING:
    import torch
    from hyper_multicore import MegaMoeExperts
    from torchtitan.distributed import ParallelismContext


def _block_weight(weight: torch.Tensor) -> torch.Tensor:
    """Quantize the EIO weight once and share the payload across both contractions."""
    import torch
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig
    from torchao_npu.quantization.quant_primitives.block_mx import block_mx_quantize

    root: Any = weight.transpose(-1, -2)
    with torch.no_grad():
        root.qdata, root.scale1, root.scale2 = block_mx_quantize(root.contiguous(), BlockMXQuantizeConfig())
    return root


class _ExecutionGroup:
    """Share scratch buffers in the same layer order on every EP rank."""

    def __init__(self, context: ParallelismContext) -> None:
        self.context = context
        self.executors: WeakValueDictionary[int, MegaMoeExperts] = WeakValueDictionary()
        self.prepared = False

    def add(self, executor: MegaMoeExperts) -> None:
        if self.prepared:
            raise RuntimeError("All MegaMoE layers must be parallelized before forward")
        self.executors[id(executor)] = executor

    def prepare(self, executor: MegaMoeExperts) -> None:
        if not self.prepared:
            type(executor).share_execution_resources(list(self.executors.values()))
            self.prepared = True


_execution_groups: WeakValueDictionary[
    tuple[int, int, int, int, int, float, str, bool, str, str | None], _ExecutionGroup
] = WeakValueDictionary()


class MegaMoeRoutedExperts(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        w13: GroupedLinear.Config
        w2: GroupedLinear.Config
        top_k: int
        swiglu_limit: float
        use_fx: bool = False
        precision: Literal["bf16", "block_fp8"] = "bf16"
        forward_dispatch_dtype: Literal["bf16", "mxfp8"] = "bf16"
        token_reduction: Literal["default", "expert_order_fp32"] | None = None

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.w13 = config.w13.build()
        self.w2 = config.w2.build()
        self.top_k = config.top_k
        self.swiglu_limit = config.swiglu_limit
        self.use_fx = config.use_fx
        self.precision = config.precision
        self.forward_dispatch_dtype = config.forward_dispatch_dtype
        self.token_reduction = config.token_reduction
        if self.precision == "block_fp8" and (self.w13.in_features % 64 or self.w2.in_features % 64):
            raise ValueError("Block FP8 MegaMoE requires hidden and intermediate sizes divisible by 64")
        self._executor: MegaMoeExperts | None = None
        self._execution_group: _ExecutionGroup | None = None

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        context = parallelism_context
        if (context.tp, context.cp, context.pp) != (1, 1, 1) or context.ep <= 1:
            raise ValueError("MegaMoE requires TP=CP=PP=1 and EP>1")
        if self.w13.group_size % context.ep:
            raise ValueError("MegaMoE requires the expert count to be divisible by EP")

        from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, SwiGLUParameters

        if self.use_fx and not callable(getattr(MegaMoeExperts, "forward_fx", None)):
            raise RuntimeError(
                "GraphTrainer MegaMoE requires MegaMoeExperts.forward_fx(). "
                "Install the HyperMulticore wheel specified in docs/feature_guides/hmc_megamoe.md."
            )

        with spmd.no_typecheck():
            sparse_mesh = spmd_sparse_mesh()
            if sparse_mesh is None:
                raise RuntimeError("Activate the sparse SPMD mesh before parallelizing MegaMoE experts")
            ep_group = sparse_mesh["ep"].get_group()

        super()._parallelize(context)
        spec = (self.w13.in_features, self.w2.in_features, self.w13.group_size, self.top_k, self.swiglu_limit)
        selective = self.use_fx and self.precision == "block_fp8"
        key = (
            id(context),
            *spec,
            self.precision,
            selective,
            self.forward_dispatch_dtype,
            self.token_reduction,
        )
        group = _execution_groups.get(key)
        # A subsequent model can reuse the same parallelism context after the
        # previous model has already prepared its workspace.
        if group is None or group.prepared:
            group = _ExecutionGroup(context)
            _execution_groups[key] = group
        options: dict[str, Any] = {}
        if self.precision == "block_fp8":
            from hyper_multicore.experimental import MegaMoeTuningOptions

            options["tuning_options"] = MegaMoeTuningOptions(forward_dispatch_dtype=self.forward_dispatch_dtype)
        if selective:
            from hyper_multicore import MegaMoeRecomputeOptions

            options["recompute_options"] = MegaMoeRecomputeOptions(permute=True, activation=True)
        # Eager block_fp8 pins token_reduction="default". FX (block_fp8_graph) keeps None
        # unless explicitly set so HMC's preset governs it (under A5's default aiv_bound
        # preset, None resolves to "expert_order_fp32", which requires UDMA); recipes that
        # want "default" pass token_reduction="default" via override kwargs.
        token_reduction = (
            self.token_reduction
            if self.token_reduction is not None
            else ("default" if self.precision == "block_fp8" and not self.use_fx else None)
        )
        executor = MegaMoeExperts(
            hidden_size=self.w13.in_features,
            intermediate_size=self.w2.in_features,
            num_experts=self.w13.group_size,
            top_k=self.top_k,
            ep_group=ep_group,
            activation=SwiGLUParameters(clamp_limit=self.swiglu_limit, clamp_after_silu=False),
            precision=self.precision,
            numerics_options=MegaMoeNumericsOptions(
                apply_probs_before_fc2=True,
                token_reduction=token_reduction,
            ),
            **options,
        )
        group.add(executor)
        self._execution_group = group
        # The executor owns no model state and is outside the TorchTitan module tree.
        object.__setattr__(self, "_executor", executor)

    def prepare_for_compile(self) -> None:
        """Share execution resources across layers before torch.compile traces forward."""
        if self._executor is not None and self._execution_group is not None:
            self._execution_group.prepare(self._executor)

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Local SPMD looks up input shardings by the upstream forward parameter names.
        # The stock path computes padding rows. MegaMoE counts routes from the IDs.
        del num_local_tokens_per_expert_E, padding_mask_T
        executor = self._executor
        if executor is None or self._execution_group is None:
            raise RuntimeError("Parallelize MegaMoE experts before forward")
        self._execution_group.prepare(executor)
        output = remat.region(
            self._execute_graph if self.use_fx else self._execute,
            self.remat_region_name("megamoe"),
            recompute=self.remat_should_recompute("megamoe"),
        )(executor, x_TD, topk_scores_TK, topk_expert_ids_TK, self.w13.weight, self.w2.weight)
        remat.recompute_needs_tensor(output)
        if spmd.is_type_checking():
            spmd.assert_type_like(output, x_TD)
        return output

    def _execute_graph(
        self,
        executor: MegaMoeExperts,
        x: torch.Tensor,
        scores: torch.Tensor,
        expert_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
    ) -> torch.Tensor:
        with spmd.no_typecheck():
            return self._execute_with(executor.forward_fx, x, scores, expert_ids, w13, w2)

    def _execute(
        self,
        executor: MegaMoeExperts,
        x: torch.Tensor,
        scores: torch.Tensor,
        expert_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
    ) -> torch.Tensor:
        with spmd.no_typecheck():
            return self._execute_with(executor, x, scores, expert_ids, w13, w2)

    def _execute_with(self, execute, x, scores, expert_ids, w13, w2):
        w13 = w13.to_local() if isinstance(w13, DTensor) else w13
        w2 = w2.to_local() if isinstance(w2, DTensor) else w2
        gate_up = w13.bfloat16().flatten(1, 2)
        down = w2.bfloat16()
        if self.precision == "block_fp8" and self.use_fx:
            # The graph op quantizes the logical EIO views on each invocation.
            weights = (gate_up.mT, down.mT)
        elif self.precision == "block_fp8":
            weights = (_block_weight(gate_up), _block_weight(down))
        else:
            weights = (gate_up.contiguous(), down.contiguous())
        return execute(
            x.bfloat16().contiguous(),
            topk_ids=expert_ids.contiguous(),
            topk_weights=scores.float().contiguous(),
            expert_weights=weights,
        ).to(x.dtype)


@override(
    target=RoutedExperts.Config,
    exact=True,
    fqns=["*.feed_forward.routed_experts"],
    description="Fuse BF16 routed experts with HyperMulticore MegaMoE.",
)
def bf16(cfg: RoutedExperts.Config) -> MegaMoeRoutedExperts.Config:
    return _experts_config(cfg, precision="bf16")


def _experts_config(
    cfg: RoutedExperts.Config, *, precision: Literal["bf16", "block_fp8"]
) -> MegaMoeRoutedExperts.Config:
    if not isinstance(cfg.activation_fn, LimitedSwiGLU.Config) or not getattr(
        cfg.token_dispatcher, "absorb_router_scores", False
    ):
        raise ValueError("MegaMoE requires clamped SwiGLU with pre-W2 router scores")
    if cfg.output_postprocess is not None or any(type(proj) is not GroupedLinear.Config for proj in (cfg.w13, cfg.w2)):
        raise ValueError("MegaMoE requires plain grouped linears and no expert output postprocessing")
    return derive(
        cfg,
        MegaMoeRoutedExperts.Config,
        precision=precision,
        top_k=cfg.token_dispatcher.top_k,
        swiglu_limit=cfg.activation_fn.swiglu_limit,
    )


@override(
    target=RoutedExperts.Config,
    exact=True,
    fqns=["*.feed_forward.routed_experts"],
    description="Expose MegaMoE as opaque BF16 ops for GraphTrainer without device graph capture.",
)
def bf16_graph(cfg: RoutedExperts.Config) -> MegaMoeRoutedExperts.Config:
    return derive(bf16(cfg), MegaMoeRoutedExperts.Config, use_fx=True)


@override(
    target=RoutedExperts.Config,
    exact=True,
    fqns=["*.feed_forward.routed_experts"],
    description="Run A5 Block FP8 MegaMoE with pre-W2 router scores in eager mode.",
)
def block_fp8(cfg: RoutedExperts.Config) -> MegaMoeRoutedExperts.Config:
    return _experts_config(cfg, precision="block_fp8")


@override(
    target=RoutedExperts.Config,
    exact=True,
    fqns=["*.feed_forward.routed_experts"],
    description="Trace Block FP8 MegaMoE as opaque forward and backward operators.",
)
def block_fp8_graph(
    cfg: RoutedExperts.Config,
    *,
    forward_dispatch_dtype: Literal["bf16", "mxfp8"] = "bf16",
    token_reduction: Literal["default", "expert_order_fp32"] | None = None,
) -> MegaMoeRoutedExperts.Config:
    return derive(
        block_fp8(cfg),
        MegaMoeRoutedExperts.Config,
        use_fx=True,
        forward_dispatch_dtype=forward_dispatch_dtype,
        token_reduction=token_reduction,
    )
