# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in scheduling of document context-parallel communication."""

from __future__ import annotations

import logging
import operator
from collections import defaultdict
from typing import Any
from weakref import ReferenceType, ref

import torch
import torch.distributed as dist
import torch.fx as fx
from torch._functorch.partitioners import must_recompute
from torch._higher_order_ops.auto_functionalize import auto_functionalized_v2
from torch._inductor.fx_passes.control_dependencies import control_deps
from torch.distributed.distributed_c10d import GroupName
from torch.utils._ordered_set import OrderedSet

from .utils import collective_group, is_collective_launch, is_metadata_only_compute_node

logger = logging.getLogger(__name__)

_ROLE = "cp_collective_role"
_HALO_WAIT = "npu_cp_dedicated_halo_wait"
_SCHEDULED = "npu_cp_halo_scheduled"
_A2A = torch.ops._c10d_functional.all_to_all_single.default
_WAIT = torch.ops._c10d_functional.wait_tensor.default
_HALO_GROUPS: dict[str, tuple[ReferenceType[dist.ProcessGroup], ReferenceType[dist.ProcessGroup]]] = {}


def _indexed_nodes(gm):
    nodes = list(gm.graph.nodes)
    return nodes, {n: i for i, n in enumerate(nodes)}


def _backward(node):
    return bool(node.meta.get("autograd_backward"))


def _custom(node):
    data = node.meta.get("custom")
    return data if isinstance(data, dict) else {}


def _module_fqn(node):
    return _custom(node).get("module_fqn", "")


def _is_collective(node):
    # Also recognize custom targets in exported graphs.
    if isinstance(node.target, torch._ops.OpOverload):
        return is_collective_launch(node)
    return node.op == "call_function" and str(node.target).startswith("_c10d_functional.")


def _is_effect(node):
    return _is_collective(node) or node.target == _WAIT or _is_ordering_barrier(node)


def _private_rope_base(node, target):
    if node.target is not auto_functionalized_v2 or not node.args or str(node.args[0]) != target:
        return None
    bases = node.kwargs.get("_all_bases")
    if not isinstance(bases, (tuple, list)) or len(bases) != 1 or not isinstance(base := bases[0], fx.Node):
        return None
    return base if base.target == torch.ops.aten.clone.default and tuple(base.users) == (node,) else None


def _is_known_compute(node: fx.Node) -> bool:
    return node.op == "call_function" and (
        isinstance(node.target, torch._ops.OpOverload) or node.target in (operator.getitem, operator.add, operator.sub)
    )


def _is_ordering_barrier(node):
    if _is_collective(node) or node.target == _WAIT:
        return False
    return (
        node.target is control_deps
        or node.is_impure()
        or node.op in ("call_module", "call_method")
        or (node.op == "call_function" and not _is_known_compute(node))
    )


def _is_forward_halo(node: fx.Node) -> bool:
    # Inverse A2As inherit the role but not the checkpoint policy.
    return node.target == _A2A and _role(node) == "halo" and (not _backward(node) or must_recompute(node))


def _halo_process_group(source: str) -> str:
    """Create a same-rank PG so halo launches do not overtake layout A2As."""
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("CP halo overlap requires initialized distributed communication")
    source_group = dist.distributed_c10d._resolve_process_group(GroupName(source))
    backend = dist.get_backend(source_group)
    if backend == "fake":
        return source
    if cached := _HALO_GROUPS.pop(source, None):
        cached_source, cached_target = cached
        target = cached_target()
        if cached_source() is source_group and target is not None:
            try:
                current = dist.distributed_c10d._resolve_process_group(GroupName(target.group_name))
            except RuntimeError:
                pass
            else:
                if current is target:
                    _HALO_GROUPS[source] = cached
                    return target.group_name
    target = dist.new_group(
        ranks=dist.get_process_group_ranks(source_group),
        backend=backend,
        group_desc="cp_halo_overlap",
        use_local_synchronization=True,
    )
    if not isinstance(target, dist.ProcessGroup):
        raise RuntimeError("CP halo process group does not include this rank")
    _HALO_GROUPS[source] = (ref(source_group), ref(target))
    return target.group_name


def _role(node: fx.Node) -> str | None:
    return _custom(node).get(_ROLE)


def _attention_scope(node: fx.Node) -> str:
    parts = _module_fqn(node).split(".")
    return ".".join(parts[:3]) if len(parts) >= 3 and parts[0] == "layers" and parts[2] == "attention" else ""


def _ancestors(nodes, positions=None, floor=0, *, accept=None) -> set[fx.Node]:
    result = set()
    pending = list(nodes)
    while pending:
        node = pending.pop()
        if node in result or (positions is not None and positions[node] < floor) or (accept and not accept(node)):
            continue
        result.add(node)
        pending.extend(node.all_input_nodes)
    return result


def _group_order(nodes: list[fx.Node]) -> dict[str, list[fx.Node]]:
    groups: dict[str, list[fx.Node]] = defaultdict(list)
    for node in nodes:
        if _is_collective(node):
            groups[collective_group(node)].append(node)
    return dict(groups)


def _can_insert(
    nodes: list[fx.Node],
    anchor: fx.Node,
    moved: list[fx.Node],
    dependencies: dict[fx.Node, OrderedSet[fx.Node]] | None = None,
) -> bool:
    """Check data edges, pending control edges and per-group launch order before moving nodes."""
    moved_set = set(moved)
    remaining = [node for node in nodes if node not in moved_set]
    index = remaining.index(anchor) + 1
    planned = [*remaining[:index], *moved, *remaining[index:]]
    order = {node: i for i, node in enumerate(planned)}
    return (
        all(order[dep] < order[node] for node in planned for dep in node.all_input_nodes)
        and all(order[dep] < order[node] for node, deps in (dependencies or {}).items() for dep in deps)
        and _group_order(planned) == _group_order(nodes)
    )


class _ExecutionOrder(defaultdict[fx.Node, OrderedSet[fx.Node]]):
    """Ordering constraints on an executable FX graph with no further lowering."""

    def __init__(self):
        super().__init__(OrderedSet)

    def finish(self, gm: fx.GraphModule) -> None:
        positions = {node: i for i, node in enumerate(gm.graph.nodes)}
        for node, prerequisites in self.items():
            for prerequisite in prerequisites:
                if positions[prerequisite] >= positions[node]:
                    raise RuntimeError(f"Invalid CP execution order: {prerequisite} must precede {node}")
        gm.graph.lint()
        gm.recompile()


def _move_exchange_after(anchor, ordered, dependencies, *, preserve_anchor: bool) -> None:
    """Move an exchange and keep independent preparation behind an effect."""
    previous = anchor
    for node in ordered:
        previous.append(node)
        previous = node
    if preserve_anchor:
        moved = set(ordered)
        for node in ordered:
            if moved.intersection(node.all_input_nodes) or anchor in _ancestors(node.all_input_nodes):
                continue
            dependencies[node].add(anchor)


def _gather_manifests(manifest: list[tuple]) -> list[list[tuple]]:
    """Preserve repeated keys and their order; the rest of each entry is rank-local."""
    if not dist.is_available() or not dist.is_initialized():
        return [manifest]
    reports: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(reports, manifest)
    keys = [entry[0] for entry in manifest]
    if any(report is None or [entry[0] for entry in report] != keys for report in reports):
        raise RuntimeError("CP schedule manifests differ across ranks")
    return reports


def _common_eligibility(votes):
    reports = _gather_manifests(votes)
    return {key for i, (key, _) in enumerate(votes) if all(report[i][1] for report in reports)}


def _preparation_nodes(launch: fx.Node) -> set[fx.Node]:
    """Collect packing and the independent SWA KV producer branch."""
    fqn = _module_fqn(launch)
    root = fqn.removesuffix(".inner_attention")
    scopes = {fqn, root, root + ".wkv", root + ".kv_norm", root + ".rope"}

    def local(n):
        return (
            n.op == "call_function"
            and _module_fqn(n) in scopes
            and _backward(n) == _backward(launch)
            and not _is_effect(n)
        )

    return {launch} | _ancestors(launch.all_input_nodes, accept=local)


def _waits_for(launch: fx.Node) -> list[fx.Node]:
    result: list[fx.Node] = []
    pending = list(launch.users)
    while pending:
        node = pending.pop()
        if node.target == _WAIT and node not in result:
            result.append(node)
            pending.extend(node.users)
    return result


def _is_tensor_compute(node: fx.Node) -> bool:
    return (
        _is_known_compute(node)
        and isinstance(node.meta.get("val"), torch.Tensor)
        and not node.is_impure()
        and not _is_collective(node)
        and node.target != _WAIT
        and not is_metadata_only_compute_node(node)
    )


def _overlap_cp_halo(gm: fx.GraphModule, dependencies) -> fx.GraphModule:
    """Give the halo a dedicated group, keeping layer and phase order on every rank."""
    halos = [n for n in gm.graph.nodes if _is_forward_halo(n)]
    slots = {}
    manifest = []
    for launch in halos:
        slot = slots.setdefault(collective_group(launch), len(slots))
        key = (slot, _module_fqn(launch), _backward(launch))
        manifest.append((key, _custom(launch).get(_SCHEDULED, False)))
    reports = _gather_manifests(manifest)
    scheduled = set()
    for report in reports:
        scheduled.update(done for _, done in report)
    if len(scheduled) > 1:
        raise RuntimeError("CP graph contains a partially applied halo schedule")
    if not halos or True in scheduled:
        if not halos:
            logger.warning("NPU CP halo overlap: launches=0 moved=0 skipped=no_forward_or_remat_halo")
        return gm
    if not all(map(_module_fqn, halos)):
        raise ValueError("CP halo collectives require module_fqn metadata")
    groups = {source: _halo_process_group(source) for source in slots}
    previous = None
    moved = 0
    for launch in halos:
        group = groups[collective_group(launch)]
        if len(launch.args) > 3:
            launch.args = (*launch.args[:3], group, *launch.args[4:])
        else:
            launch.kwargs = {**launch.kwargs, "group_name": group}
        moved += _hoist_halo(gm, launch, previous, dependencies)
        previous = launch
        launch.meta["custom"] = {**_custom(launch), _SCHEDULED: True}
    halo_set = set(halos)
    if [n for n in gm.graph.nodes if n in halo_set] != halos:
        raise RuntimeError("CP halo scheduling changed collective launch order")
    log = logger.info if moved else logger.warning
    log("NPU CP halo overlap: launches=%d moved=%d skipped=%d", len(halos), moved, len(halos) - moved)
    return gm


def _layout_sizes(launch):
    return {n for n in launch.all_input_nodes if n.target == torch.ops.aten.sym_size.int}


def _prep_floor(nodes, pos, prep, previous=None):
    external = {dep for n in prep for dep in n.all_input_nodes} - prep
    external.update(n for n in nodes if n.op == "placeholder")
    if previous is not None:
        external.add(previous)
    return max(map(pos.__getitem__, external), default=0)


def _hoist_halo(gm, launch, previous, dependencies):
    waits = _waits_for(launch)
    if not waits:
        return False
    backward = _backward(launch)
    for wait in waits:
        if wait.args == (launch,) and not backward:
            wait.meta["custom"] = {**_custom(wait), _HALO_WAIT: True}
    nodes, pos = _indexed_nodes(gm)
    prep = _preparation_nodes(launch)
    floor = _prep_floor(nodes, pos, prep, previous)
    end = pos[launch]
    # Do not move a replay into forward or past an opaque effect.
    boundary = False
    for i in range(end - 1, floor - 1, -1):
        if _backward(nodes[i]) != backward:
            boundary = True
            floor = i + 1
            break
        if i > floor and _is_ordering_barrier(nodes[i]):
            floor = i
            break
    start = floor + 1
    window = nodes[start:end]
    first = next((n for n in window if n not in prep and _is_tensor_compute(n)), None)
    if first is None:
        return False
    ordered = [n for n in window if n in prep] + [launch]
    anchor = nodes[floor]
    _move_exchange_after(anchor, ordered, dependencies, preserve_anchor=boundary or _is_effect(anchor))
    dependencies[first].add(launch)
    work_start = min(pos[first], pos[ordered[0]])
    for wait in waits:
        work_end = pos[wait]
        work = nodes[work_start:work_end]
        last = next(n for n in reversed(work) if n not in prep and _is_tensor_compute(n))
        dependencies[wait].add(last)
    return True


def npu_cp_overlap_pass(gm: fx.GraphModule, _example_inputs=None) -> fx.GraphModule:
    """Schedule document CP on the executable FX graph after regional lowering."""
    from .cp_backward_overlap import overlap_cp_key_backward
    from .cp_forward_overlap import (
        overlap_cp_forward_layout,
        overlap_cp_key_all_gathers,
        overlap_cp_shared_key_queries,
        schedule_reused_key_waits,
    )

    roles = {_role(node) for node in gm.graph.nodes if _is_collective(node)}
    if not roles.intersection({"halo", "layout", "indexer_key", "main_key"}):
        logger.warning("CP overlap found no document-CP collectives. Check the document-CP model and fused overrides.")
    # After regional compilation FX executes in graph order. Keep the original targets
    # visible to every planner and verify all scheduling constraints once before codegen.
    order = _ExecutionOrder()
    schedule_reused_key_waits(gm, order)
    gm = _overlap_cp_halo(gm, order)
    gm = overlap_cp_shared_key_queries(gm, order)
    gm = overlap_cp_key_backward(gm, order)
    gm = overlap_cp_key_all_gathers(gm, order)
    gm = overlap_cp_forward_layout(gm, order)
    order.finish(gm)
    return gm
