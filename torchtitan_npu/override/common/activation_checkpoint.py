# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Override: selective AC with caller-selected edits to the saved-op set.

The selective-AC save set is fixed in torchtitan, and some of its entries are
always saved (``bmm``, matmul shapes not covered by
``force_recompute_mm_shapes_by_fqns``). This override keeps the selected
policy's knobs -- including ``force_recompute_mm_shapes_by_fqns`` -- and
supports:

* ``edits``: apply global ``+`` / ``-`` op overload edits to the save set:

    +torch.ops.aten.bmm.default   add the op (always save its outputs)
    -torch.ops.aten.bmm.default   drop the op (always recompute its outputs)

* ``save_mm_shapes_by_fqns``: resolve linear weight shapes from matching
  ``nn.Linear`` submodules and save matmuls with those shapes even when
  ``aten.mm`` / ``aten.linear`` are dropped from ``save_ops``.
* ``save_moe_gmm_w1_w3``: when ``True``, save the first two routed-expert
  grouped-matmul outputs (W1 and W3) per block alongside ``edits`` and
  ``save_mm_shapes_by_fqns``. Supports both ``aten._grouped_mm.default``
  (BF16 / ``all_block_fp8`` / ``mxfp8``) and ``npu.npu_grouped_matmul.default``
  (``all_hif8``); raises ``ValueError`` if neither operator is registered or if
  ``edits`` also modifies a grouped-matmul operator.
* ``skip_last_layers``: skip recomputation on the last N transformer blocks in
  ``model.layers`` (wrapping them in a zero-recompute passthrough
  ``CheckpointWrapper`` to keep block discovery aligned with activation
  offload), without affecting auxiliary extension blocks.

Each entry in ``edits`` must start with ``+`` or ``-`` followed by a fully
qualified op overload such as ``torch.ops.aten.bmm.default``. Installing the
override validates all arguments. The default is a no-op baseline.

Import it through ``--override.imports`` together with
``activation-checkpoint:selective``, e.g.:

    'torchtitan_npu.override.common.activation_checkpoint.update_save_ops={"edits": "-torch.ops.aten.bmm.default"}'
"""

from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    CheckpointWrapper,
    checkpoint_wrapper,
)
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from torchtitan.config import derive, override
from torchtitan.distributed.activation_checkpoint import SelectiveAC

_OP_PREFIX = "torch.ops."
_MIN_MATRIX_NDIM = 2
_GMM_OUTPUTS_TO_SAVE = 2
_GMM_OP_NAMES = (
    "torch.ops.aten._grouped_mm.default",
    "torch.ops.npu.npu_grouped_matmul.default",
)


def _optional_op(namespace: str, op_name: str):
    ns = getattr(torch.ops, namespace, None)
    if ns is None:
        return None
    packet = getattr(ns, op_name, None)
    if packet is None:
        return None
    return getattr(packet, "default", None)


def _resolve_gmm_ops() -> tuple:
    ops = tuple(
        op
        for op in (
            _optional_op("aten", "_grouped_mm"),
            _optional_op("npu", "npu_grouped_matmul"),
        )
        if op is not None
    )
    if not ops:
        raise ValueError("save_moe_gmm_w1_w3 requires aten._grouped_mm or npu.npu_grouped_matmul")
    return ops


def _parse_edits(edits: list[str] | str | None) -> list[str]:
    """Validate the syntax of the ``edits`` override kwarg.

    Override kwargs are parsed from JSON by torchtitan (``parse_cli_imports``),
    not by tyro, so a comma-separated string and a JSON array are both accepted
    here.
    """
    if edits is None:
        return []
    entries = edits.split(",") if isinstance(edits, str) else edits
    parsed = []
    for entry in entries:
        entry = entry.strip()
        if not entry or entry[0] not in ("+", "-"):
            raise ValueError(f"save-op edit must be '+torch.ops.<path>' or '-torch.ops.<path>', got {entry!r}.")
        name = entry[1:]
        path = name.removeprefix(_OP_PREFIX).split(".")
        if not name.startswith(_OP_PREFIX) or not all(part.isidentifier() for part in path):
            raise ValueError(f"save-op edit must use a dotted attribute path under 'torch.ops.', got {entry!r}.")
        parsed.append(entry)
    return parsed


def _parse_fqns(fqns: list[str] | str | None, *, param_name: str) -> list[str]:
    """Parse a JSON array or comma-separated string of module FQN substrings."""
    if fqns is None:
        return []
    raw_entries = fqns.split(",") if isinstance(fqns, str) else fqns
    parsed: list[str] = []
    for entry in raw_entries:
        token = entry.strip()
        if not token:
            if isinstance(fqns, str) and not fqns.strip():
                return []
            raise ValueError(f"{param_name} entries must be non-empty strings, got {entry!r}.")
        parsed.append(token)
    return parsed


def _resolve_op(qualified: str):
    """Resolve a ``torch.ops.<path>`` name to a specific op overload."""
    obj = torch.ops
    for part in qualified[len(_OP_PREFIX) :].split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError as exc:
            raise ValueError(f"save-op edit {qualified!r} is not a registered torch op.") from exc
    if not isinstance(obj, torch._ops.OpOverload):
        raise ValueError(
            f"save-op edit {qualified!r} must name a specific op overload "
            f"(e.g. 'torch.ops.aten.mm.default'), got {type(obj).__name__}."
        )
    return obj


def _linear_rhs_shapes(
    block: nn.Module,
    *,
    prefix: str | None,
    patterns: list[str],
    field_name: str,
) -> set[tuple[int, int]]:
    """Derive ``(in_features, out_features)`` weight shapes for ``nn.Linear`` layers matching ``patterns``."""
    if not patterns:
        return set()
    matched: set[tuple[int, int]] = set()
    for rel_name, child in block.named_modules():
        full_name = f"{prefix}.{rel_name}" if prefix else rel_name
        if not any(pat in full_name for pat in patterns):
            continue
        if not isinstance(child, nn.Linear):
            raise ValueError(f"{field_name} expected to match a nn.Linear, but got: {child}")
        rows, cols = child.weight.shape
        matched.add((cols, rows))
    return matched


def _mm_rhs_shape(op, op_args: tuple) -> tuple[int, int] | None:
    """Return the normalized ``(k, n)`` weight shape of a matmul-family op."""
    weight_pos = 2 if op == torch.ops.aten.addmm.default else 1
    if len(op_args) <= weight_pos:
        return None
    weight = op_args[weight_pos]
    shape = getattr(weight, "shape", None)
    if shape is None or len(shape) != _MIN_MATRIX_NDIM:
        return None
    if op == torch.ops.aten.linear.default:
        return (int(shape[-1]), int(shape[-2]))
    return (int(shape[-2]), int(shape[-1]))


class _FineGrainedSavePolicy:
    """Per-pass SAC decision callback combining FQN matmul rules, MoE grouped-mm saving, and save_ops."""

    def __init__(
        self,
        *,
        save_ops: set,
        recompute_shapes: set[tuple[int, int]],
        save_shapes: set[tuple[int, int]],
        gmm_ops: tuple,
        save_moe_gmm_w1_w3: bool,
    ) -> None:
        self._save_ops = save_ops
        self._recompute_shapes = recompute_shapes
        self._save_shapes = save_shapes
        self._gmm_ops = gmm_ops
        self._gmm_limit = _GMM_OUTPUTS_TO_SAVE if save_moe_gmm_w1_w3 else 0
        self._alt_mm_ops = (torch.ops.aten.mm.default, torch.ops.aten.linear.default)
        self._shape_mm_ops = tuple(
            op
            for op in (
                torch.ops.aten.mm.default,
                torch.ops.aten.linear.default,
                getattr(torch.ops.aten.matmul, "default", None),
                torch.ops.aten.addmm.default,
                _optional_op("npu", "npu_quant_matmul"),
            )
            if op is not None
        )
        self._mm_seen = [0, 0]
        self._gmm_seen = [0, 0]

    def _decide_matmul(self, op, op_args: tuple, pass_idx: int) -> CheckpointPolicy | None:
        rhs_shape = _mm_rhs_shape(op, op_args)
        if rhs_shape in self._recompute_shapes:
            return CheckpointPolicy.PREFER_RECOMPUTE
        if op in self._alt_mm_ops:
            self._mm_seen[pass_idx] += 1
        if self._save_shapes and rhs_shape in self._save_shapes:
            return CheckpointPolicy.MUST_SAVE
        if op in self._alt_mm_ops and op in self._save_ops and self._mm_seen[pass_idx] % 2 == 0:
            return CheckpointPolicy.PREFER_RECOMPUTE
        return None

    def __call__(self, ctx, op, *op_args, **op_kwargs) -> CheckpointPolicy:
        if (
            op == torch.ops.aten._to_copy.default
            and "cuda" in str(op_args[0].device)
            and str(op_kwargs.get("device", "")) == "cpu"
        ):
            return CheckpointPolicy.MUST_SAVE

        pass_idx = 1 if ctx.is_recompute else 0
        if op in self._shape_mm_ops:
            mm_decision = self._decide_matmul(op, op_args, pass_idx)
            if mm_decision is not None:
                return mm_decision

        if self._gmm_limit > 0 and op in self._gmm_ops:
            keep = self._gmm_seen[pass_idx] < self._gmm_limit
            self._gmm_seen[pass_idx] += 1
            return CheckpointPolicy.MUST_SAVE if keep else CheckpointPolicy.PREFER_RECOMPUTE

        if op in self._save_ops:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE


def _no_recompute_passthrough(module: nn.Module, *args: Any, **kwargs: Any) -> Any:
    """Invoke ``module`` directly without activation recomputation."""
    kwargs.pop("use_reentrant", None)
    kwargs.pop("respect_saved_tensors_hooks", None)
    return module(*args, **kwargs)


class SelectiveACWithSaveOpEdits(SelectiveAC):
    """Selective AC whose save policy is customized through typed config options."""

    @dataclass(kw_only=True, slots=True)
    class Config(SelectiveAC.Config):
        save_op_edits: list[str] = field(default_factory=list)
        save_mm_shapes_by_fqns: list[str] = field(default_factory=list)
        save_moe_gmm_w1_w3: bool = False
        skip_last_layers: int = 0

    def get_save_ops(self) -> set:
        save_ops = set(super().get_save_ops())
        config = cast("SelectiveACWithSaveOpEdits.Config", self.config)
        for entry in config.save_op_edits:
            op = _resolve_op(entry[1:])
            if entry[0] == "+":
                save_ops.add(op)
            else:
                save_ops.discard(op)
        return save_ops

    def apply(self, model: nn.Module) -> None:
        config = cast("SelectiveACWithSaveOpEdits.Config", self.config)
        if config.skip_last_layers <= 0:
            super().apply(model)
            return
        layers = model.get_submodule("layers")
        children = list(layers.named_children())
        ac_count = max(len(children) - config.skip_last_layers, 0)
        self._skip_ac_fqns: frozenset[str] = frozenset(f"layers.{layer_id}" for layer_id, _ in children[ac_count:])
        try:
            super().apply(model)
        finally:
            self._skip_ac_fqns = frozenset()

    def _wrap_block(self, module, *, base_fqn=None):
        if base_fqn is not None and base_fqn in getattr(self, "_skip_ac_fqns", ()):
            return CheckpointWrapper(
                module,
                checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                checkpoint_fn=_no_recompute_passthrough,
            )
        config = cast("SelectiveACWithSaveOpEdits.Config", self.config)
        if not config.save_mm_shapes_by_fqns and not config.save_moe_gmm_w1_w3:
            return super()._wrap_block(module, base_fqn=base_fqn)

        save_ops = self.get_save_ops()
        recompute_shapes = _linear_rhs_shapes(
            module,
            prefix=base_fqn,
            patterns=config.force_recompute_mm_shapes_by_fqns,
            field_name="force_recompute_mm_shapes_by_fqns",
        )
        save_shapes = _linear_rhs_shapes(
            module,
            prefix=base_fqn,
            patterns=config.save_mm_shapes_by_fqns,
            field_name="save_mm_shapes_by_fqns",
        )
        overlap = recompute_shapes & save_shapes
        if overlap:
            raise ValueError(
                "force_recompute_mm_shapes_by_fqns and save_mm_shapes_by_fqns matched the same "
                f"weight shape(s): {sorted(overlap)}"
            )
        gmm_ops: tuple = ()
        if config.save_moe_gmm_w1_w3:
            gmm_ops = _resolve_gmm_ops()
            if any(_resolve_op(entry[1:]) in gmm_ops for entry in config.save_op_edits):
                raise ValueError(
                    "save_moe_gmm_w1_w3=True conflicts with editing a grouped-matmul op "
                    f"({', '.join(_GMM_OP_NAMES)}) in edits; remove it from edits or set save_moe_gmm_w1_w3=False."
                )

        def _make_contexts():
            policy = _FineGrainedSavePolicy(
                save_ops=save_ops,
                recompute_shapes=recompute_shapes,
                save_shapes=save_shapes,
                gmm_ops=gmm_ops,
                save_moe_gmm_w1_w3=config.save_moe_gmm_w1_w3,
            )
            return create_selective_checkpoint_contexts(policy)

        return checkpoint_wrapper(
            module,
            context_fn=_make_contexts,
            preserve_rng_state=config.preserve_rng_state,
            determinism_check=config.determinism_check,
            early_stop=False,
            debug=config.debug,
        )


@override(
    target=SelectiveAC.Config,
    description=(
        "Customize selective activation-checkpointing save ops, FQN-selected matmul shapes, "
        "MoE grouped-matmul W1/W3 saving, and optional tail-layer recompute skipping"
    ),
)
def update_save_ops(
    cfg: SelectiveAC.Config,
    edits: list[str] | str | None = None,
    save_mm_shapes_by_fqns: list[str] | str | None = None,
    save_moe_gmm_w1_w3: bool = False,
    skip_last_layers: int = 0,
) -> SelectiveACWithSaveOpEdits.Config:
    """Install the editing policy; all options default to empty (a no-op).

    ``save_moe_gmm_w1_w3`` supports ``aten._grouped_mm.default`` (BF16 / MX /
    Block-FP8) and ``npu.npu_grouped_matmul.default`` (HiF8), and cannot be
    combined with ``edits`` targeting either grouped-matmul operator.
    ``skip_last_layers`` skips recomputation on the trailing N layers of
    ``model.layers`` while preserving ``CheckpointWrapper`` discovery.
    """
    if skip_last_layers < 0:
        raise ValueError(f"skip_last_layers must be >= 0, got {skip_last_layers}")
    parsed_edits = _parse_edits(edits)
    if save_moe_gmm_w1_w3 and any(entry[1:] in _GMM_OP_NAMES for entry in parsed_edits):
        raise ValueError(
            "save_moe_gmm_w1_w3=True conflicts with editing a grouped-matmul op "
            f"({', '.join(_GMM_OP_NAMES)}) in edits; remove it from edits or set save_moe_gmm_w1_w3=False."
        )
    return derive(
        cfg,
        SelectiveACWithSaveOpEdits.Config,
        save_op_edits=parsed_edits,
        save_mm_shapes_by_fqns=_parse_fqns(save_mm_shapes_by_fqns, param_name="save_mm_shapes_by_fqns"),
        save_moe_gmm_w1_w3=save_moe_gmm_w1_w3,
        skip_last_layers=skip_last_layers,
    )
