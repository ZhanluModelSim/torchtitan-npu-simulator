# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Simulator-scoped selective activation-checkpoint policy overrides."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, cast

import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)
from torch.utils.checkpoint import (
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)
from torchtitan.distributed.activation_checkpoint import SelectiveAC

from torchtitan_simulator.selective_offload import (
    activation_action,
    normalize_op_type,
    parse_activation_policy,
)

SelectiveACSaveOp = Literal[
    "full",
    "none",
    "default",
    "compute-intensive",
    "attention",
    "linear",
    "mm",
    "gmm",
    "quant-mm",
    "comm",
    "all-to-all",
    "max",
]

# Extra synthetic cache extensions are separate from native collective SAC.
_FULL_CHOICES: frozenset[SelectiveACSaveOp] = frozenset(
    {
        "default",
        "compute-intensive",
        "attention",
        "linear",
        "mm",
        "gmm",
        "quant-mm",
        "comm",
        "max",
    }
)
_OP_PATHS: dict[str, tuple[str, ...]] = {
    "attention": (
        "aten._scaled_dot_product_cudnn_attention.default",
        "aten._scaled_dot_product_attention_math.default",
        "aten._scaled_dot_product_fused_attention_overrideable.default",
        "cann_ops_transformer.sparse_flash_mla.default",
        "npu.npu_sparse_flash_attention.default",
    ),
    # These are intentionally delegated to the upstream policy. Its every
    # second mm/linear recompute rule remains in effect.
    "linear": ("aten.linear.default",),
    "mm": ("aten.mm.default",),
    "gmm": (
        "aten._grouped_mm.default",
        "npu.npu_grouped_matmul.default",
    ),
    "quant-mm": ("npu.npu_quant_matmul.default",),
    "comm": (
        "_c10d_functional.reduce_scatter_tensor.default",
        "_c10d_functional.all_to_all_single.default",
    ),
    "max": ("aten.max.default",),
}


def _resolve_ops(paths: tuple[str, ...]) -> set[Any]:
    resolved: set[Any] = set()
    for path in paths:
        op: Any = torch.ops
        try:
            for part in path.split("."):
                op = getattr(op, part)
        except AttributeError:
            continue
        resolved.add(op)
    return resolved


def _compute_intensive_ops() -> set[Any]:
    from torch._functorch.partitioners import get_default_op_list

    return {getattr(op, "default", op) for op in get_default_op_list().compute_intensive_ops}


def _validate_selection(save_ops: list[SelectiveACSaveOp]) -> None:
    selected = set(save_ops)
    unknown = selected - {"full", "none", "default", "compute-intensive", *_OP_PATHS, "all-to-all"}
    if unknown:
        raise ValueError(f"Unknown selective AC save groups: {sorted(unknown)}")
    if "all-to-all" in selected:
        raise ValueError("Synthetic all-to-all SAC extension is deferred; use native comm policy")
    if "none" in selected and len(selected) != 1:
        raise ValueError("simulation.selective_ac_save_ops 'none' must be used alone")


def _normalized_selection(save_ops: list[SelectiveACSaveOp]) -> set[SelectiveACSaveOp]:
    selected = set(save_ops)
    if "full" in selected:
        selected.remove("full")
        selected.update(_FULL_CHOICES)
    return selected


def _selected_save_ops(
    save_ops: list[SelectiveACSaveOp],
    upstream_save_ops: set[Any],
) -> set[Any]:
    selected = _normalized_selection(save_ops)
    if "none" in selected:
        return set()

    resolved = set(upstream_save_ops) if "default" in selected else set()
    if "compute-intensive" in selected:
        resolved.update(_compute_intensive_ops())
    for choice, paths in _OP_PATHS.items():
        if choice in selected:
            operators = _resolve_ops(paths)
            if not operators:
                raise ValueError(f"Selected SAC group {choice!r} has no registered operators in this environment")
            resolved.update(operators)
    return resolved


class SimulatorSelectiveAC(SelectiveAC):
    """Use native SAC with explicit groups or explicit per-instance actions."""

    @dataclass(kw_only=True, slots=True)
    class Config(SelectiveAC.Config):
        save_ops: list[SelectiveACSaveOp] | None = None
        activation_policy: dict[str, Any] | None = None

    def get_save_ops(self) -> set:
        selected = cast("SimulatorSelectiveAC.Config", self.config).save_ops
        policy = cast("SimulatorSelectiveAC.Config", self.config).activation_policy
        upstream = super().get_save_ops()
        if policy is not None:
            # The per-instance policy is applied in _wrap_block. Returning the
            # upstream set is only a conservative hint for diagnostics; the
            # decision can save ops outside the fixed group vocabulary.
            return upstream
        if selected is None:
            return upstream
        _validate_selection(selected)
        return _selected_save_ops(selected, upstream)

    def _wrap_block(self, module: Any, *, base_fqn: str | None = None) -> Any:
        config = cast("SimulatorSelectiveAC.Config", self.config)
        policy_config = config.activation_policy
        if policy_config is None:
            return super()._wrap_block(module, base_fqn=base_fqn)
        rules = parse_activation_policy(policy_config)
        layer = base_fqn or ""
        from torchtitan_simulator.capture.dispatch_capture import get_active_capture
        from torchtitan_simulator.capture.sac_trace import active_trace, warming_up
        from torchtitan_simulator.selective_offload import strict_actions

        lookup = strict_actions(policy_config)
        counters: dict[tuple[str, str], int] = {}

        def wrapped_policy(ctx: Any, func: Any, *args: Any, **kwargs: Any) -> CheckpointPolicy:
            # Preserve the upstream escape hatch for MoE CPU metadata.
            if (
                func == torch.ops.aten._to_copy.default
                and "cuda" in str(args[0].device)
                and "device" in kwargs
                and str(kwargs.get("device")) == "cpu"
            ):
                return CheckpointPolicy.MUST_SAVE
            raw_op = normalize_op_type(func)
            mode = "recompute" if ctx.is_recompute else "forward"
            key = (mode, raw_op)
            counters[key] = counters.get(key, 0) + 1
            identity = (layer, raw_op, counters[key])
            if lookup is not None:
                # Lazy initialization changes ordinal positions during a cold warmup.
                # Use the same warmup as the profiling pass, before consuming the plan.
                if warming_up.get():
                    return CheckpointPolicy.PREFER_RECOMPUTE
                if identity not in lookup:
                    raise ValueError(f"Missing SAC rule: {identity}")
                action = lookup[identity]
            else:
                action = activation_action(rules, layer=layer, op=raw_op, occurrence=counters[key]) or "recompute"
            trace = active_trace.get()
            capture = get_active_capture()
            if trace is not None and capture is not None and not ctx.is_recompute:
                trace.dispatch(identity, action, capture.sac_position()[1])
            if action in {"offload", "retain"}:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        def contexts():
            counters.clear()
            return create_selective_checkpoint_contexts(wrapped_policy)

        return ptd_checkpoint_wrapper(
            module,
            context_fn=contexts,
            preserve_rng_state=config.preserve_rng_state,
            determinism_check=config.determinism_check,
            early_stop=False,
            debug=config.debug,
            respect_saved_tensors_hooks=True,
        )
