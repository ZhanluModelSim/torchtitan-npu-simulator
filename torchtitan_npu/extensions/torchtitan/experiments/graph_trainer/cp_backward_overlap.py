# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Overlap CP key-gradient reductions and inverse halos with local backward work."""

from __future__ import annotations

import logging
import operator
from collections import Counter
from dataclasses import dataclass

import torch
import torch.fx as fx
from torch._functorch.partitioners import must_recompute
from torch._higher_order_ops.auto_functionalize import auto_functionalized_v2

from . import cp_overlap as cp
from .utils import is_metadata_only_compute_node

logger = logging.getLogger(__name__)
_RS = torch.ops._c10d_functional.reduce_scatter_tensor.default
_DONE = "npu_cp_backward_overlapped"
_SPARSE_GRADIENT_OP = "cann_ops_transformer.sparse_flash_mla_grad.default"
_PARTIAL_ROPE_BACKWARD = "cann_ops_transformer.inplace_partial_rotary_mul_backward.default"
_QUANT_MATMUL_OP = "npu.npu_quant_matmul.default"
_QUERY_BACKWARD_MATMULS = {"aten.matmul_backward.default", "aten.mm.default", _QUANT_MATMUL_OP}
_TUPLE_GRADIENT_OPS = {
    "aten.matmul_backward.default",
    "npu.npu_rms_norm_backward.default",
    "npu.npu_rotary_mul_backward.default",
}


def _key_rs(node):
    return node.target == _RS and cp._role(node) in ("main_key", "indexer_key") and _true_attention_backward(node)


def _tuple_gradient(node: fx.Node) -> bool:
    value = node.meta.get("val")
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and str(node.target) in _TUPLE_GRADIENT_OPS
        and isinstance(value, tuple)
        and any(isinstance(item, torch.Tensor) for item in value)
        and all(item is None or isinstance(item, torch.Tensor) for item in value)
    )


def _true_attention_backward(node, root=None):
    if node.op != "call_function" or not cp._backward(node) or must_recompute(node):
        return False
    return bool(cp._attention_scope(node)) if root is None else cp._attention_scope(node) == root


def _pure_local(node, root):
    return (
        _true_attention_backward(node, root)
        and not cp._is_effect(node)
        and (isinstance(node.meta.get("val"), torch.Tensor) or _tuple_gradient(node))
        and (isinstance(node.target, torch._ops.OpOverload) or node.target is operator.getitem)
    )


def _crossable_cp_communication(node, root, *, query=False):
    source = node
    while source.target == cp._WAIT and source.args and isinstance(source.args[0], fx.Node):
        source = source.args[0]
    if cp._attention_scope(source) != root or not cp._backward(source):
        return False
    # dQ can cross same-layer indexer replay; key gradients cannot cross replay.
    if not query and (cp._attention_scope(node) != root or must_recompute(source)):
        return False
    if source.target == cp._A2A:
        return cp._role(source) == "layout" or (not query and cp._role(source) == "carry")
    return cp._role(source) == "indexer_key" and (
        source.target == _RS or (query and source.target == torch.ops._c10d_functional.all_gather_into_tensor.default)
    )


@dataclass
class _BackwardWindow:
    wait: fx.Node
    work: list[fx.Node]
    roots: list[fx.Node]
    terminals: list[fx.Node]
    early_rs: tuple[fx.Node, fx.Node, fx.Node] | None = None

    def can_move(self, nodes, launch, dependencies, *, early: bool) -> bool:
        if not early:
            return cp._can_insert(nodes, launch, self.work, dependencies)
        if self.early_rs is None:
            return False
        cast, rs, _ = self.early_rs
        return cp._can_insert(nodes, launch, [cast, rs, *self.work], dependencies)


def _window(wait: fx.Node, moved: set[fx.Node], positions: dict[fx.Node, int]) -> _BackwardWindow:
    work = sorted(moved, key=positions.__getitem__)
    roots = [node for node in work if moved.isdisjoint(node.all_input_nodes)]
    terminals = [node for node in work if moved.isdisjoint(node.users)]
    return _BackwardWindow(wait, work, roots, terminals)


def _plan_key_rs(launch, nodes, positions):
    waits = cp._waits_for(launch)
    if len(waits) != 1:
        return "ambiguous_wait"
    wait = waits[0]
    start, end = positions[launch], positions[wait]
    root = cp._attention_scope(launch)
    moved = set()
    # Collect only pure local work whose entire post-launch dependency chain
    # is available without consuming the pending collective or another effect.
    for i in range(start + 1, len(nodes)):
        node = nodes[i]
        if node is wait:
            continue
        if (
            cp._role(launch) == "main_key"
            and (cp._is_collective(node) or node.target == cp._WAIT)
            and _crossable_cp_communication(node, root)
        ):
            continue
        if cp._is_effect(node) or (
            node.op == "call_function"
            and not isinstance(node.target, torch._ops.OpOverload)
            and node.target is not operator.getitem
        ):
            if i <= end:
                return "barrier"
            break
        if i > end and _pure_local(node, root):
            required = cp._ancestors([node], positions, start)
            if launch not in required and all(_pure_local(n, root) for n in required - moved):
                moved.update(required)
    if not any(cp._is_tensor_compute(n) or _tuple_gradient(n) for n in moved):
        return "no_independent_work"
    plan = _window(wait, moved, positions)
    if not all(isinstance(n.meta.get("val"), torch.Tensor) for n in plan.terminals):
        return "tuple_without_tensor_terminal"
    return plan


def _tuple_item(node: fx.Node, source: fx.Node, index: int) -> bool:
    return node.target is operator.getitem and node.args == (source, index)


def _tuple_source(node: fx.Node, index: int) -> fx.Node | None:
    if (
        node.target is operator.getitem
        and len(node.args) == 2
        and node.args[1] == index
        and isinstance(node.args[0], fx.Node)
    ):
        return node.args[0]
    return None


def _inverse_halo(node):
    return node.target == cp._A2A and cp._role(node) == "halo" and _true_attention_backward(node)


def _private_rope_backward(node: fx.Node, root: str) -> bool:
    """Recognize the functionalized CANN update to a private contiguous clone."""
    if (
        node.target is not auto_functionalized_v2
        or len(node.args) != 1
        or (clone := cp._private_rope_base(node, _PARTIAL_ROPE_BACKWARD)) is None
        or cp._module_fqn(node) not in (root + ".rope", root + ".indexer.rope", root + ".compressor.rope")
        or not _true_attention_backward(node, root)
        or set(node.kwargs) != {"r1", "r2", "rotary_mode", "partial_slice", "_grad_output_base_index", "_all_bases"}
        or node.kwargs["_grad_output_base_index"] != 0
    ):
        return False
    value = node.meta.get("val")
    return (
        clone.kwargs.get("memory_format") == torch.contiguous_format
        and _true_attention_backward(clone, root)
        and node.kwargs["r1"] is not clone
        and node.kwargs["r2"] is not clone
        and isinstance(value, tuple)
        and len(value) == 2
        and value[0] is None
        and isinstance(value[1], torch.Tensor)
        # Without EP lowering, FX can retain a dead getitem of the None return.
        and any(_tuple_item(user, node, 1) for user in node.users)
        and all(_tuple_item(user, node, 1) or (_tuple_item(user, node, 0) and not user.users) for user in node.users)
    )


def _query_dependency(node: fx.Node, root: str) -> bool:
    if cp._attention_scope(node) != root or not cp._backward(node):
        return False
    if _private_rope_backward(node, root):
        return True
    if cp._is_effect(node):
        return False
    if must_recompute(node):
        # AOT can leave FP8 weight-layout views in the backward graph after
        # the halo. Move only metadata operations from that replay.
        return is_metadata_only_compute_node(node) or node.target == torch.ops.aten.view.dtype
    return node.target is operator.getitem or (
        isinstance(node.target, torch._ops.OpOverload) and not node.target._schema.is_mutable
    )


def _plan_inverse_halo(halo: fx.Node, nodes: list[fx.Node], positions: dict[fx.Node, int]) -> _BackwardWindow | str:
    root = cp._attention_scope(halo)
    waits = cp._waits_for(halo)
    if len(waits) != 1 or not halo.args or not isinstance(halo.args[0], fx.Node):
        return "ambiguous_halo"
    wait = waits[0]
    start = positions[halo]
    floor = next(index for index, node in enumerate(nodes) if cp._attention_scope(node) == root)
    send_inputs = cp._ancestors([halo.args[0]], positions, floor)
    sparse_sources = [
        src
        for n in send_inputs
        if (src := _tuple_source(n, 1)) is not None
        and str(src.target) == _SPARSE_GRADIENT_OP
        and _true_attention_backward(src, root)
    ]
    if len(sparse_sources) != 1:
        return "ambiguous_sparse_dkv"
    sparse = sparse_sources[0]
    dq = {node for node in sparse.users if _tuple_item(node, sparse, 0)}
    if len(dq) != 1:
        return "ambiguous_sparse_dq"
    other_outputs = set(sparse.users) - dq
    after_halo = start + 1
    main_rs = []
    for n in nodes[after_halo:]:
        if _key_rs(n) and cp._role(n) == "main_key" and cp._attention_scope(n) == root:
            main_rs.append(n)
    rs_waits = cp._waits_for(main_rs[0]) if len(main_rs) == 1 else []
    known_comm = {main_rs[0], rs_waits[0]} if len(rs_waits) == 1 else set()

    def barrier(n):
        if n is wait or n in known_comm or _private_rope_backward(n, root):
            return False
        if cp._is_collective(n) or n.target == cp._WAIT:
            return not _crossable_cp_communication(n, root, query=True)
        return cp._is_ordering_barrier(n)

    stop = next((i for i in range(after_halo, len(nodes)) if barrier(nodes[i])), len(nodes))
    moved: set[fx.Node] = set()
    # Indexer layers may reach layout before the first dQ GEMM. In that case
    # even the independent dQ rotary update can cover the exchange.
    after_wait = positions[wait] + 1
    for n in nodes[after_wait:stop]:
        if not _true_attention_backward(n, root):
            continue
        projection = cp._module_fqn(n) in (root + ".wq_b", root + ".wq_a") and str(n.target) in _QUERY_BACKWARD_MATMULS
        if not projection and not ((src := _tuple_source(n, 1)) is not None and _private_rope_backward(src, root)):
            continue
        lineage = cp._ancestors([n], positions, positions[sparse])
        if not (lineage & dq) or lineage & other_outputs:
            continue
        closure = cp._ancestors([n], positions, start + 1)
        if all(_query_dependency(node, root) for node in closure):
            moved.update(closure)
    if not moved:
        return "no_independent_dq"
    moved.update(_deferred_gradients(nodes, positions, root, sparse, dq, moved, halo, wait, floor))
    plan = _window(wait, moved, positions)
    if not all(isinstance(node.meta.get("val"), torch.Tensor) for node in (*plan.roots, *plan.terminals)):
        return "non_tensor_order_token"

    if len(rs_waits) == 1 and main_rs[0].args:
        rs = main_rs[0]
        rs_position = positions[rs]
        cast = rs.args[0]
        # This exact cast is fed by the compressed-key output, independently of
        # the halo wait. Keep other collectives and effects at their positions.
        if (
            isinstance(cast, fx.Node)
            and rs_position < stop
            and start < positions[cast] < rs_position
            and cast.target == torch.ops.aten._to_copy.default
            and _query_dependency(cast, root)
            and tuple(cast.users) == (rs,)
            and not any(cp._is_collective(node) or barrier(node) for node in nodes[after_halo:rs_position])
            and any(_tuple_item(node, sparse, 2) for node in cp._ancestors([cast], positions, positions[sparse]))
        ):
            plan.early_rs = cast, rs, rs_waits[0]

    return plan


def _deferred_gradients(nodes, pos, root, sparse, dq, moved, halo, wait, floor):
    """Delay private dQ slices and output weight gradients, never dX or a shared view."""
    sparse_pos = pos[sparse]
    start, end = sparse_pos + 1, pos[halo]
    for n in reversed(nodes[start:end]):
        if cp._is_effect(n):
            break
        if (
            n.target == torch.ops.aten.slice_backward.default
            and n.args[0] in dq
            and n.users
            and moved.issuperset(n.users)
            and _pure_local(n, root)
        ):
            yield n

    aten = torch.ops.aten
    views = {aten.transpose.int, aten.permute.default, aten.view.default, aten._to_copy.default}
    for n in reversed(nodes[floor:sparse_pos]):
        if _private_rope_backward(n, root):
            continue
        if cp._is_effect(n):
            break
        if (
            str(n.target) != _QUANT_MATMUL_OP
            or cp._module_fqn(n) not in (root + ".wo_a", root + ".wo_b")
            or not _true_attention_backward(n, root)
        ):
            continue
        chain = [n]
        while len(n.users) == 1:
            user = next(iter(n.users))
            if pos[user] >= pos[halo] or user.target not in views:
                break
            chain.append(user)
            n = user
        if n.target == aten._to_copy.default and n.users and all(pos[user] > pos[wait] for user in n.users):
            yield from chain


def _inverse_layout(node):
    return node.target == cp._A2A and cp._role(node) == "layout" and _true_attention_backward(node)


def _plan_layout_replay(rs, nodes, positions):
    """Issue the compressor replay alongside the ready main RS before dQ."""
    root = cp._attention_scope(rs)
    for index in range(positions[rs] + 1, len(nodes)):
        node = nodes[index]
        if cp._is_collective(node):
            break
        if node.target == cp._WAIT:
            if not node.args or (node.args[0] is not rs and not _inverse_halo(node.args[0])):
                return "unrelated_wait"
        elif cp._is_ordering_barrier(node) and not _private_rope_backward(node, root):
            return "effect"
    else:
        return "no_layout"
    if (
        node.target != cp._A2A
        or cp._role(node) != "layout"
        or cp._module_fqn(node) != root + ".compressor"
        or not must_recompute(node)
        or not isinstance(pack := node.args[0], fx.Node)
        or pack.target != torch.ops.aten.index_select.default
        or positions[pack] <= positions[rs]
        or tuple(pack.users) != (node,)
    ):
        return "no_layout"
    waits = cp._waits_for(node)
    if len(waits) != 1:
        return "ambiguous_wait"
    work = {pack, node}
    work.update(n for n in cp._layout_sizes(node) if positions[n] > positions[rs])
    return _window(waits[0], work, positions)


def _apply_window(launch, plan: _BackwardWindow, dependencies, *, early: bool) -> None:
    if early:
        assert plan.early_rs is not None
        cast, rs, rs_wait = plan.early_rs
        launch.append(cast)
        cast.append(rs)
        dependencies[cast].add(launch)
        dependencies[rs_wait].update(plan.terminals)
        launch = rs
    cp._move_exchange_after(launch, plan.work, dependencies, preserve_anchor=False)
    for node in plan.roots:
        dependencies[node].add(launch)
    dependencies[plan.wait].update(plan.terminals)


def _schedule_windows(gm, dependencies, match, planner, label: str) -> None:
    nodes, pos = cp._indexed_nodes(gm)
    launches = list(filter(match, nodes))
    reasons = Counter()
    votes = []
    keys = [(i, cp._attention_scope(n), cp._role(n)) for i, n in enumerate(launches)]
    for key, launch in zip(keys, launches, strict=True):
        plan = planner(launch, nodes, pos)
        if isinstance(plan, str):
            reasons[plan] += 1
        for early in (True, False):
            legal = isinstance(plan, _BackwardWindow) and plan.can_move(nodes, launch, dependencies, early=early)
            votes.append(((key, early), legal))

    agreed = cp._common_eligibility(votes)
    accepted = moved = early_count = 0
    for key, launch in zip(keys, launches, strict=True):
        early = (key, True) in agreed
        if not early and (key, False) not in agreed:
            continue
        # Earlier moves may change both the window and its dependencies.
        nodes, pos = cp._indexed_nodes(gm)
        plan = planner(launch, nodes, pos)
        if isinstance(plan, str) or not plan.can_move(nodes, launch, dependencies, early=early):
            raise RuntimeError(f"Accepted CP {label} window became invalid: {launch.name}")
        _apply_window(launch, plan, dependencies, early=early)
        accepted += 1
        moved += len(plan.work)
        early_count += early
    log = logger.info if accepted else logger.warning
    log(
        "NPU CP %s: windows=%d accepted=%d early_main_rs=%d moved=%d skipped=%s",
        label,
        len(launches),
        accepted,
        early_count,
        moved,
        dict(reasons),
    )


def overlap_cp_key_backward(gm: fx.GraphModule, dependencies) -> fx.GraphModule:
    """Overlap key RS first, then schedule independent dQ and ready main-key RS under inverse halos."""
    if gm.meta.get(_DONE, False):
        return gm
    launch_order = cp._group_order(list(gm.graph.nodes))
    _schedule_windows(gm, dependencies, _key_rs, _plan_key_rs, "backward overlap")
    _schedule_windows(gm, dependencies, _inverse_halo, _plan_inverse_halo, "inverse halo")
    _schedule_windows(gm, dependencies, _inverse_layout, _plan_key_rs, "inverse layout")
    _schedule_windows(
        gm, dependencies, lambda n: _key_rs(n) and cp._role(n) == "main_key", _plan_layout_replay, "layout replay"
    )
    if cp._group_order(list(gm.graph.nodes)) != launch_order:
        raise RuntimeError("CP key backward overlap changed collective launch order")
    gm.meta[_DONE] = True
    return gm
