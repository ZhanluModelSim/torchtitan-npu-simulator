# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Overlap document-CP key gathers and compressor layout exchanges with attention projections."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict

import torch
import torch.fx as fx
from torch._functorch.partitioners import must_recompute

from . import cp_overlap as cp
from .cp_overlap import _common_eligibility
from .utils import collective_group, is_metadata_only_compute_node

logger = logging.getLogger(__name__)

_AG = torch.ops._c10d_functional.all_gather_into_tensor.default
_KEY_SCHEDULE = "npu_cp_key_schedule"
_QUERY_DONE = "npu_cp_query_interleaved"
_ALL_GATHER_DONE = "npu_cp_allgather_scheduled"
_LAYOUT_DONE = "npu_cp_forward_layout_scheduled"
_LIGHTNING_INDEXER = "cann_ops_transformer.lightning_indexer.default"
_QUERY_MATMULS = {
    torch.ops.aten.mm.default,
    torch.ops.aten.matmul.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.bmm.default,
}


def _in_scope(node, prefix):
    name = cp._module_fqn(node)
    return name == prefix or name.startswith(prefix + ".")


def _main_scope(node, root):
    return any(_in_scope(node, root + s) for s in (".compressor", ".compressor_128"))


def _dependent(nodes, seeds):
    seen = set(seeds)
    for node in nodes:
        if not seen.isdisjoint(node.all_input_nodes):
            seen.add(node)
            yield node


def _indexer_output(nodes, order, index_ag, index_waits, main_ag):
    """Identify actual scores, not a view of the gathered keys."""
    prefix = cp._attention_scope(index_ag) + ".indexer"
    branch = [n for n in _dependent(nodes, index_waits) if _in_scope(n, prefix)]
    scorers = []
    for n in branch:
        if str(n.target) == _LIGHTNING_INDEXER and not cp._backward(n) and cp._module_fqn(n) != prefix:
            scorers.append(n)
    if len(scorers) > 1:
        return "ambiguous_indexer_output"
    result = "missing_index_output"
    if scorers:
        local = (n for n in branch if order[n] > order[scorers[0]] and not cp._backward(n))
        for n in _dependent(local, scorers):
            if getattr(n.meta.get("val"), "dtype", None) in (torch.int32, torch.int64) and any(
                not cp._module_fqn(user).startswith(prefix) for user in n.users
            ):
                result = n
        return result

    keys = index_waits[0].meta.get("val")
    if not isinstance(keys, torch.Tensor) or not keys.ndim:
        return result

    def score(t):
        return isinstance(t, torch.Tensor) and t.ndim >= 2 and str(t.shape[-1]) == str(keys.shape[0])

    computed = set()
    for n in branch:
        if order[n] >= order[main_ag]:
            break
        value = n.meta.get("val")
        values = value if isinstance(value, (tuple, list)) else (value,)
        if computed.isdisjoint(n.all_input_nodes) and (
            n.op != "call_function"
            or cp._is_effect(n)
            or is_metadata_only_compute_node(n)
            or not any(map(score, values))
        ):
            continue
        computed.add(n)
        if score(value):
            result = n
    return result


def _plan_shared_key_queries(nodes, order, index_ag, main_ag):
    """Hoist a shared-key pair without moving query kernels or consumer waits."""
    root = cp._attention_scope(index_ag)
    # Grouping guarantees one scope and a forward indexer followed by the main key.
    pair = (index_ag, main_ag)
    if any(len(n.all_input_nodes) != 1 or not n.args or not isinstance(n.args[0], fx.Node) for n in pair):
        return "query_key_input"
    index_input, main_input = (n.all_input_nodes[0] for n in pair)
    source = cp._attention_scope(main_input)
    if not (
        source
        and _main_scope(main_input, source)
        and _in_scope(index_input, source + ".indexer")
        and collective_group(index_ag) == collective_group(main_ag)
    ):
        return "query_shared_key_scope"
    # Sharing only a layer input is insufficient. Both keys need a common compressor computation.
    common = cp._ancestors([index_input]) & cp._ancestors([main_input])
    if not any(_main_scope(node, source) and cp._is_tensor_compute(node) for node in common):
        return "query_missing_shared_latent"
    index_waits, main_waits = map(cp._waits_for, pair)
    if not index_waits or not main_waits:
        return "query_missing_wait"
    floor = max(order[index_input], order[main_input])
    if not floor < order[index_ag] < order[main_ag]:
        return "query_key_order"
    start, end = floor + 1, order[index_ag]
    anchor = next((n for n in reversed(nodes[start:end]) if cp._is_effect(n)), nodes[floor])
    start, stop = end + 1, order[main_ag]
    window = nodes[start:stop]
    if any(n not in index_waits and cp._is_effect(n) for n in window):
        return "query_barrier"
    scopes = (".q_norm", ".wq_b", ".indexer.wq_b", ".indexer.weights_proj", ".indexer.rope")
    query_start = order[anchor] + 1
    query = [
        n
        for n in nodes[query_start:end]
        if not cp._backward(n) and cp._is_tensor_compute(n) and any(_in_scope(n, root + s) for s in scopes)
    ]
    if not any(
        n.target in _QUERY_MATMULS and cp._module_fqn(n) in (root + ".indexer.wq_b", root + ".indexer.weights_proj")
        for n in query
    ):
        return "query_missing_projection"
    index_output = _indexer_output(nodes, order, index_ag, index_waits, main_ag)
    if isinstance(index_output, str):
        return index_output
    if order[query[-1]] >= min(map(order.__getitem__, index_waits)) or order[index_output] >= min(
        map(order.__getitem__, main_waits)
    ):
        return "query_wait_order"
    if not cp._can_insert(nodes, anchor, [index_ag, main_ag]):
        return "query_input_or_collective_order"
    return anchor, index_waits, main_waits, query, index_output, main_input


_INDEXER_PROJECTIONS = {"main_key": ".indexer.wk", "indexer_key": ".indexer.weights_proj"}


def _key_groups(nodes, *, include_remat=False):
    """Collect launches in graph order. Remat indexer AG stays after its gradient reduction."""
    groups = defaultdict(list)
    for node in nodes:
        if node.target != _AG or not (root := cp._attention_scope(node)):
            continue
        if cp._backward(node):
            if include_remat and cp._role(node) == "main_key" and must_recompute(node):
                groups[root, True].append(node)
        elif cp._role(node) in _INDEXER_PROJECTIONS:
            groups[root, False].append(node)
    return groups


def _common_plans(plans, skipped=None, veto="rank_vote"):
    """Vote on all candidates. A missing plan or a rejection reason is a local veto."""
    votes = [(key, plan is not None and not isinstance(plan, str)) for key, plan in plans.items()]
    eligible = _common_eligibility(votes)
    if skipped is not None:
        for key, valid in votes:
            if isinstance(plans[key], str):
                skipped[plans[key]] += 1
            elif valid and key not in eligible:
                skipped[veto] += 1
    return [plans[key] for key, valid in votes if valid and key in eligible]


def _order_window(dependencies, launch, projections, waits):
    """Keep independent projections between the launch and its wait."""
    for projection in projections:
        dependencies[projection].add(launch)
    for wait in waits:
        dependencies[wait].update(projections)


def _immediate_wait(launch):
    wait = launch.next
    if wait.target == cp._WAIT and wait.args == (launch,) and len(launch.users) == 1:
        return wait
    return None


def overlap_cp_shared_key_queries(gm: fx.GraphModule, dependencies) -> fx.GraphModule:
    """Choose a schedule for each forward pair without reversing its launch order."""
    if gm.meta.get(_QUERY_DONE, False):
        return gm
    nodes, order = cp._indexed_nodes(gm)
    groups = _key_groups(nodes)
    reasons: Counter[str] = Counter()
    main_first = []
    delayed = 0
    plans = {}
    for key, launches in groups.items():
        roles = list(map(cp._role, launches))
        if "indexer_key" not in roles:
            continue
        plans[key] = None
        if roles == ["main_key", "indexer_key"]:
            main_first.append(launches)
        elif roles != ["indexer_key", "main_key"]:
            plans[key] = "ambiguous_pair"
        elif launches[0].meta.get(_KEY_SCHEDULE) == "delayed":
            delayed += 1
        else:
            plan = _plan_shared_key_queries(nodes, order, *launches)
            plans[key] = plan if isinstance(plan, str) else launches

    hoisted = _common_plans(plans, reasons)
    for index_ag, main_ag in hoisted:
        # Earlier pairs may already have moved. Recheck the current graph before editing it.
        nodes, order = cp._indexed_nodes(gm)
        plan = _plan_shared_key_queries(nodes, order, index_ag, main_ag)
        if isinstance(plan, str):
            raise RuntimeError(f"Accepted CP query pair became invalid: {cp._attention_scope(index_ag)}: {plan}")
        anchor, index_waits, main_waits, query, index_output, main_input = plan
        anchor.append(index_ag)
        index_ag.append(main_ag)
        dependencies[index_ag].add(main_input)
        if cp._is_effect(anchor) and anchor not in cp._ancestors([*index_ag.all_input_nodes, main_input]):
            dependencies[index_ag].add(anchor)
        dependencies[main_ag].add(index_ag)
        for node in query:
            dependencies[node].update((index_ag, main_ag))
        for wait in index_waits:
            dependencies[wait].update(query)
        for wait in main_waits:
            dependencies[wait].add(index_output)
    if hoisted:
        nodes, order = cp._indexed_nodes(gm)
    _overlap_indexer_projections(groups, nodes, order, dependencies)
    projected = sum(all(n.meta.get(_KEY_SCHEDULE) == "projected" for n in pair) for pair in main_first)
    if projected < len(main_first):
        reasons["query_key_order"] = len(main_first) - projected
    gm.meta[_QUERY_DONE] = True
    if not plans:
        reasons["no_index_key_pair"] += 1
    matched = len(hoisted) + delayed + projected
    log = logger.info if matched else logger.warning
    log(
        "NPU CP query overlap: pairs=%d accepted=%d hoisted=%d delayed=%d projected=%d skipped=%s",
        len(plans),
        matched,
        len(hoisted),
        delayed,
        projected,
        dict(reasons),
    )
    return gm


def _independent_bucket_op(node: fx.Node, group: str) -> bool:
    # FSDP uses out-variant gathers into parameter buckets, never the fresh CP output.
    bucket = torch.ops._c10d_functional.all_gather_into_tensor_out.default
    if node.target == torch.ops.aten.split_with_sizes_copy.out:
        for target in (torch.ops.aten.view.default, cp._WAIT):
            if not node.all_input_nodes or node.all_input_nodes[0].target != target:
                return False
            node = node.all_input_nodes[0]
    if node.target == cp._WAIT and node.all_input_nodes:
        node = node.all_input_nodes[0]
    if node.target != bucket:
        return False
    other = collective_group(node)
    return other != group and not other.startswith("unknown:")


def _reuse_window(nodes, positions, root, launches, backward):
    """Keep the original launch order and delay only waits on fresh, unconsumed keys."""
    roles = [cp._role(n) for n in launches]
    if roles not in (["main_key"], ["indexer_key", "main_key"]):
        return None
    group = collective_group(launches[0])
    if group.startswith("unknown:") or any(collective_group(n) != group for n in launches):
        return None
    waits = [w for launch in launches if (w := _immediate_wait(launch)) is not None and w.users]
    if len(waits) != len(launches):
        return None
    views = [
        u
        for w in waits
        for u in w.users
        if u.target == torch.ops.aten.unsqueeze.default and cp._attention_scope(u) == root
    ]
    moving = set(waits + views)
    consumers = []
    for node in moving:
        consumers.extend(positions[u] for u in node.users if u not in moving)
    if not consumers:
        return None
    for i in range(positions[launches[0]] + 1, min(consumers)):
        node = nodes[i]
        if cp._backward(node) != backward:
            break
        if node in launches or node in moving:
            continue
        if cp._is_effect(node) and not _independent_bucket_op(node, group):
            break
        if (
            i > positions[waits[-1]]
            and cp._module_fqn(node) == root + ".wq_b"
            and (node.target in _QUERY_MATMULS or _is_fp8_quant_matmul(node))
            and (not backward or must_recompute(node))
            and all(positions[v] < i for v in views)
        ):
            return node, waits, views
    return None


def schedule_reused_key_waits(gm: fx.GraphModule, dependencies):
    """Sink adjacent waits past the local Q projection before scheduling halos."""
    nodes, positions = cp._indexed_nodes(gm)
    plans = {}
    for (root, backward), launches in _key_groups(nodes, include_remat=True).items():
        window = _reuse_window(nodes, positions, root, launches, backward)
        plans[f"{root}.{len(launches)}", backward] = (launches, backward, window) if window else None
    accepted = Counter()
    for launches, backward, (query, waits, views) in _common_plans(plans):
        cp._move_exchange_after(query, waits + views, dependencies, preserve_anchor=False)
        previous = query
        for launch, wait in zip(launches, waits, strict=True):
            dependencies[query].add(launch)
            dependencies[wait].add(previous)
            previous = wait
            launch.meta[_KEY_SCHEDULE] = "delayed"
            accepted["remat_main_key" if backward else str(cp._role(launch))] += 1
    logger.info("NPU CP delayed key waits: accepted=%s", dict(accepted))


def _independent_projection(launch, nodes, positions, scope):
    """Only lift a pure projection and its alias inputs across a single CP wait."""
    wait = _immediate_wait(launch)
    if wait is None or cp._backward(wait):
        return None
    for i in range(positions[wait] + 1, len(nodes)):
        node = nodes[i]
        if cp._is_effect(node) or cp._backward(node):
            break
        if cp._module_fqn(node) != scope or node.target not in _QUERY_MATMULS:
            continue
        aliases = [arg for arg in node.all_input_nodes if positions[arg] >= positions[launch]]
        for arg in aliases:
            if arg.target != torch.ops.aten.alias.default or any(
                positions[p] >= positions[launch] for p in arg.all_input_nodes
            ):
                return None
        return launch, wait, [*aliases, node]
    return None


def _overlap_indexer_projections(groups, nodes, positions, dependencies):
    plans = {}
    for (root, _), launches in groups.items():
        for launch in launches:
            scope = root + _INDEXER_PROJECTIONS[str(cp._role(launch))]
            key = (scope, False)
            plans[key] = None if key in plans else _independent_projection(launch, nodes, positions, scope)
    accepted = Counter()
    for launch, wait, work in _common_plans(plans):
        cp._move_exchange_after(launch, work, dependencies, preserve_anchor=False)
        _order_window(dependencies, launch, [work[-1]], [wait])
        launch.meta[_KEY_SCHEDULE] = "projected"
        accepted[str(cp._role(launch))] += 1
    logger.info("NPU CP forward indexer projections: accepted=%s", dict(accepted))


def _is_fp8_quant_matmul(node: fx.Node) -> bool:
    # Inspect the traced overload without depending on NPU op registration at import time.
    return (
        str(node.target) == "npu.npu_quant_matmul.default"
        and cp._is_tensor_compute(node)
        and len(node.args) >= 2
        and all(
            isinstance(operand, fx.Node) and getattr(operand.meta.get("val"), "dtype", None) == torch.float8_e4m3fn
            for operand in node.args[:2]
        )
    )


def _gather_window(nodes, pos, launch, effects):
    """Choose the nearest independent projection, respecting replay and private RoPE boundaries."""
    if len(launch.all_input_nodes) != 1:
        return "unsupported_key_input"
    root = cp._attention_scope(launch)
    remat = cp._backward(launch)
    main = cp._role(launch) == "main_key"
    scopes = (root + ".wq_b",) if main else (root + ".indexer.wq_b", root + ".indexer.weights_proj")
    ready = pos[launch.all_input_nodes[0]]
    floor = effects[-1]
    query = []
    projected = False
    start, end = max(ready, floor) + 1, pos[launch]
    for n in nodes[start:end]:
        if cp._backward(n) != remat or (remat and not must_recompute(n)):
            continue
        scope = cp._module_fqn(n)
        if remat and scope == scopes[0] and _is_fp8_quant_matmul(n):
            projected = True
        elif main and remat:
            continue
        elif scope in scopes and n.target in _QUERY_MATMULS:
            projected = True
        elif scope != root + ".q_norm" or not main or n.op != "call_function" or is_metadata_only_compute_node(n):
            continue
        query.append(n)

    if not projected and not remat:
        for floor in reversed(effects):
            if (
                floor < 0
                or cp._module_fqn(nodes[floor]) != root + ".rope"
                or cp._private_rope_base(nodes[floor], "cann_ops_transformer.inplace_partial_rotary_mul.default")
                is None
            ):
                break
        start = max(ready, floor) + 1
        query = [
            n
            for n in nodes[start:end]
            if cp._module_fqn(n) == scopes[0] and not cp._backward(n) and _is_fp8_quant_matmul(n)
        ]
    if not query or not launch.users or any(n.target != cp._WAIT for n in launch.users):
        return "no_window"
    return launch, nodes[floor] if floor >= 0 else None, query, list(launch.users)


def overlap_cp_key_all_gathers(gm: fx.GraphModule, dependencies) -> fx.GraphModule:
    if gm.meta.get(_ALL_GATHER_DONE, False):
        return gm
    nodes, pos = cp._indexed_nodes(gm)
    groups = cp._group_order(nodes)
    effects = [-1]
    plans = {}
    prior = Counter()
    skipped = Counter()
    for launch in nodes:
        if not cp._is_effect(launch):
            continue
        role = cp._role(launch)
        remat = cp._backward(launch)
        eligible = role in _INDEXER_PROJECTIONS and must_recompute(launch) if remat else role == "main_key"
        if launch.target == _AG and eligible and (root := cp._attention_scope(launch)):
            category = ("remat_" if remat else "forward_") + str(role)
            key = (root, category)
            if key in plans:
                plans[key] = "ambiguous_gather"
            elif _KEY_SCHEDULE in launch.meta:
                prior[category] += 1
                plans[key] = None
            else:
                plans[key] = _gather_window(nodes, pos, launch, effects)
        effects.append(pos[launch])

    # Vote separately on the optional FP8 projection. Keep weights_proj on a peer veto.
    candidates = {}
    for (root, category), plan in plans.items():
        if category == "remat_indexer_key":
            candidates[root, "fp8_query"] = None
            if isinstance(plan, tuple) and any(map(_is_fp8_quant_matmul, plan[2])):
                candidates[root, "fp8_query"] = plan
                launch, previous, query, waits = plan
                fallback = [n for n in query if not _is_fp8_quant_matmul(n)]
                plan = (launch, previous, fallback, waits) if fallback else None
        candidates[root, category] = plan

    accepted = Counter()
    scheduled = set()
    for launch, previous, query, waits in _common_plans(candidates, skipped):
        if launch in scheduled:
            continue
        scheduled.add(launch)
        query[0].prepend(launch)
        if previous is not None:
            dependencies[launch].add(previous)
        _order_window(dependencies, launch, query, waits)
        accepted[("remat_" if cp._backward(launch) else "forward_") + str(cp._role(launch))] += 1
    if dependencies and cp._group_order(list(gm.graph.nodes)) != groups:
        raise RuntimeError("CP key all-gather scheduling changed collective order")
    gm.meta[_ALL_GATHER_DONE] = True
    logger.info(
        "NPU CP key all-gather overlap: accepted=%s already_scheduled=%s skipped=%s",
        dict(accepted + prior),
        dict(prior),
        dict(skipped),
    )
    return gm


_LayoutWindow = tuple[fx.Node, list[fx.Node], list[fx.Node], fx.Node]


def _plan_layout_window(nodes: list[fx.Node], positions: dict[fx.Node, int], launch: fx.Node) -> _LayoutWindow | str:
    waits = [user for user in launch.users if user.target == cp._WAIT]
    if len(waits) != 1:
        return "ambiguous_wait"
    if not launch.args or not isinstance(payload := launch.args[0], fx.Node):
        return "unsupported_payload"

    scope = cp._module_fqn(launch)
    root = cp._attention_scope(launch)
    preparation = {launch}
    x = payload
    if payload.target == torch.ops.aten.index_select.default:
        if cp._module_fqn(payload) != scope or cp._backward(payload) or len(payload.args) != 3 or payload.args[1] != 0:
            return "unsupported_payload"
        x = payload.args[0]
        preparation.add(payload)
    if not isinstance(x, fx.Node) or cp._module_fqn(x) != root.removesuffix(".attention") + ".attention_norm":
        return "unsupported_payload"
    preparation.update(n for n in cp._layout_sizes(launch) if cp._module_fqn(n) == scope and not cp._backward(n))
    end = positions[launch]
    anchor = nodes[cp._prep_floor(nodes, positions, preparation)]
    start = positions[anchor] + 1
    for node in nodes[start:end]:
        dedicated = node.meta.get("custom", {}).get(cp._HALO_WAIT) and cp._attention_scope(node) == root
        if cp._backward(node) or (cp._is_effect(node) and not dedicated):
            anchor = node

    # Only projections fed by the same hidden states as the send buffer can
    # anchor the window. The receive-side compressor matmuls consume the wait.
    scopes = {root + ".wq_a", root + ".wq_b", root + ".wkv"}
    input_start = positions[x] + 1
    projections = [
        n
        for n in _dependent(nodes[input_start:end], [x])
        if positions[n] > positions[anchor]
        and n not in preparation
        and cp._module_fqn(n) in scopes
        and ((n.target in _QUERY_MATMULS and cp._is_tensor_compute(n)) or _is_fp8_quant_matmul(n))
    ]
    if not projections:
        return "no_independent_projection"
    start, stop = positions[anchor] + 1, end + 1
    ordered = [node for node in nodes[start:stop] if node in preparation]
    return anchor, ordered, projections, waits[0]


def overlap_cp_forward_layout(gm: fx.GraphModule, dependencies) -> fx.GraphModule:
    """Move layout packing and launch ahead of same-layer Q/SWA projections."""
    nodes, positions = cp._indexed_nodes(gm)
    plans = {}
    for n in nodes:
        if n.target != cp._A2A or cp._backward(n) or cp._role(n) != "layout":
            continue
        scope = cp._module_fqn(n)
        if not (root := cp._attention_scope(n)) or scope != root + ".compressor":
            continue
        if scope in plans:
            plans[scope] = "ambiguous_launch"
        elif n.meta["custom"].get(_LAYOUT_DONE):
            plans[scope] = "already_scheduled"
        else:
            plans[scope] = _plan_layout_window(nodes, positions, n)
    skipped: Counter[str] = Counter()
    eligible = _common_plans(plans, skipped, veto="rank_ineligible")
    for anchor, preparation, projections, wait in eligible:
        launch = preparation[-1]
        cp._move_exchange_after(
            anchor,
            preparation,
            dependencies,
            preserve_anchor=cp._is_effect(anchor) or cp._backward(anchor),
        )
        _order_window(dependencies, launch, projections, [wait])
        launch.meta["custom"] = {**launch.meta["custom"], _LAYOUT_DONE: True}

    if dependencies:
        collectives = tuple(node for node in nodes if cp._is_collective(node))
        if tuple(node for node in gm.graph.nodes if cp._is_collective(node)) != collectives:
            raise RuntimeError("CP forward layout prefetch changed collective launch order")
    if not plans:
        skipped["no_layout_collective"] += 1
    log = logger.info if eligible else logger.warning
    log("NPU CP forward layout overlap: windows=%d accepted=%d skipped=%s", len(plans), len(eligible), dict(skipped))
    return gm
