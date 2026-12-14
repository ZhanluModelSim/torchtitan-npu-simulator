# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Eager BF16 MegaMoE execution with TorchTitan-owned expert weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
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


_execution_groups: WeakValueDictionary[tuple[int, int, int, int, int, float], _ExecutionGroup] = WeakValueDictionary()


class MegaMoeRoutedExperts(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        w13: GroupedLinear.Config
        w2: GroupedLinear.Config
        top_k: int
        swiglu_limit: float
        use_fx: bool = False

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.w13 = config.w13.build()
        self.w2 = config.w2.build()
        self.top_k = config.top_k
        self.swiglu_limit = config.swiglu_limit
        self.use_fx = config.use_fx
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
        key = (id(context), *spec)
        group = _execution_groups.get(key)
        # A subsequent model can reuse the same parallelism context after the
        # previous model has already prepared its workspace.
        if group is None or group.prepared:
            group = _ExecutionGroup(context)
            _execution_groups[key] = group
        executor = MegaMoeExperts(
            hidden_size=self.w13.in_features,
            intermediate_size=self.w2.in_features,
            num_experts=self.w13.group_size,
            top_k=self.top_k,
            ep_group=ep_group,
            activation=SwiGLUParameters(clamp_limit=self.swiglu_limit, clamp_after_silu=False),
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
        )
        group.add(executor)
        self._execution_group = group
        # The executor owns no model state and is outside the TorchTitan module tree.
        object.__setattr__(self, "_executor", executor)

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
            recompute=not self.use_fx and self.remat_should_recompute("megamoe"),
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

    @staticmethod
    def _execute(
        executor: MegaMoeExperts,
        x: torch.Tensor,
        scores: torch.Tensor,
        expert_ids: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
    ) -> torch.Tensor:
        with spmd.no_typecheck():
            return MegaMoeRoutedExperts._execute_with(executor, x, scores, expert_ids, w13, w2)

    @staticmethod
    def _execute_with(execute, x, scores, expert_ids, w13, w2):
        w13 = w13.to_local() if isinstance(w13, DTensor) else w13
        w2 = w2.to_local() if isinstance(w2, DTensor) else w2
        return execute(
            x.bfloat16().contiguous(),
            topk_ids=expert_ids.contiguous(),
            topk_weights=scores.float().contiguous(),
            expert_weights=(w13.bfloat16().flatten(1, 2).contiguous(), w2.bfloat16().contiguous()),
        ).to(x.dtype)


@override(
    target=RoutedExperts.Config,
    exact=True,
    fqns=["*.feed_forward.routed_experts"],
    description="Fuse BF16 routed experts with HyperMulticore MegaMoE.",
)
def bf16(cfg: RoutedExperts.Config) -> MegaMoeRoutedExperts.Config:
    if not isinstance(cfg.activation_fn, LimitedSwiGLU.Config) or not getattr(
        cfg.token_dispatcher, "absorb_router_scores", False
    ):
        raise ValueError("MegaMoE requires clamped SwiGLU with pre-W2 router scores")
    if cfg.output_postprocess is not None or any(type(proj) is not GroupedLinear.Config for proj in (cfg.w13, cfg.w2)):
        raise ValueError("MegaMoE requires plain grouped linears and no expert output postprocessing")
    return derive(
        cfg,
        MegaMoeRoutedExperts.Config,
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
