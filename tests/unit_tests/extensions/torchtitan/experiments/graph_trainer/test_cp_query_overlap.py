# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""FP8 query projections and key all-gathers in the CP schedule."""

import logging

import pytest
import torch
from torch.utils.checkpoint import CheckpointPolicy

from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer import cp_forward_overlap
from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer.cp_overlap import npu_cp_overlap_pass


def _query_graph(role, *, recompute, dependent_key=False):
    graph = torch.fx.Graph()
    comm = torch.ops._c10d_functional
    indexer = role == "indexer_key"
    scope = "indexer.inner_indexer" if indexer else "inner_attention"

    def argument(name, shape, dtype=torch.bfloat16):
        node = graph.placeholder(name)
        node.meta["val"] = torch.empty(shape, dtype=dtype, device="meta")
        return node

    def call(name, op, args, module, shape=(2, 3), *, remat=recompute):
        node = graph.call_function(op, args, name=name)
        node.meta["custom"] = {"module_fqn": f"layers.2.attention.{module}"}
        node.meta["val"] = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        if recompute:
            node.meta["autograd_backward"] = True
        if remat:
            node.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
        return node

    x = argument("x", (2, 3), torch.float8_e4m3fn)
    weight = argument("weight", (3, 3), torch.float8_e4m3fn)
    scale = argument("scale", (3,), torch.uint8)
    key = argument("key", (2, 3))
    outputs = []
    index_weight = argument("index_weight", (3, 3)) if indexer else None
    if indexer:
        dk = argument("dk", (4, 3))
        rs = call("previous_rs", comm.reduce_scatter_tensor.default, (dk, "sum", 2, "cp"), scope, remat=False)
        outputs.append(call("previous_wait", comm.wait_tensor.default, (rs,), scope, remat=False))

    projection = "indexer.wq_b" if indexer else "wq_b"
    query = call("query", torch.ops.npu.npu_quant_matmul.default, (x, weight, scale), projection)
    if dependent_key:
        key = call("dependent_key", torch.ops.aten.add.Tensor, (key, query), "compressor")
    if indexer:
        outputs.append(call("weights_proj", torch.ops.aten.mm.default, (key, index_weight), "indexer.weights_proj"))
    gather = call("gather", comm.all_gather_into_tensor.default, (key, 2, "cp"), scope, (4, 3))
    gather.meta["custom"]["cp_collective_role"] = role
    wait = call("wait", comm.wait_tensor.default, (gather,), scope, (4, 3))
    keys = call("keys", torch.ops.aten.t.default, (wait,), scope, (3, 4))
    scores = call("scores", torch.ops.aten.mm.default, (query, keys), scope, (2, 4))
    graph.output((scores, *outputs))
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize(
    ("role", "recompute"),
    [("main_key", False), ("main_key", True), ("indexer_key", True)],
    ids=["forward-main", "remat-main", "remat-indexer"],
)
def test_cp_overlap_launches_key_gather_before_fp8_query(role, recompute):
    gm = _query_graph(role, recompute=recompute)
    npu_cp_overlap_pass(gm)
    gm.graph.lint()

    nodes = {node.name: node for node in gm.graph.nodes}
    order = list(nodes).index
    assert order("gather") < order("query") < order("wait") < order("keys")
    assert nodes["wait"].all_input_nodes == [nodes["gather"]]
    assert nodes["wait"] in nodes["keys"].all_input_nodes
    if role == "indexer_key":
        assert order("previous_wait") < order("gather") < order("weights_proj") < order("wait")


def test_shared_key_pair_keeps_collectives_after_independent_effect():
    graph = torch.fx.Graph()
    x, weight = graph.placeholder("x"), graph.placeholder("weight")
    comm = torch.ops._c10d_functional

    def call(target, args, scope, shape=(2, 3)):
        node = graph.call_function(target, args)
        node.meta["custom"] = {"module_fqn": f"layers.2.attention.{scope}"}
        node.meta["val"] = torch.empty(shape, device="meta")
        return node

    latent = call(torch.ops.aten.sin.default, (x,), "compressor")
    index_key = call(torch.ops.aten.cos.default, (latent,), "indexer")
    main_key = call(torch.ops.aten.mul.Tensor, (latent, 2), "compressor")
    effect = call(comm.all_reduce.default, (x, "sum", "other"), "wq_a")
    query = call(torch.ops.aten.mm.default, (x, weight), "indexer.wq_b")
    index_ag = call(comm.all_gather_into_tensor.default, (index_key, 2, "cp"), "indexer", (4, 3))
    index_ag.meta["custom"]["cp_collective_role"] = "indexer_key"
    index_wait = call(comm.wait_tensor.default, (index_ag,), "indexer", (4, 3))
    keys = call(torch.ops.aten.t.default, (index_wait,), "indexer", (3, 4))
    score = call(torch.ops.aten.mm.default, (query, keys), "indexer", (2, 4))
    main_ag = call(comm.all_gather_into_tensor.default, (main_key, 2, "cp"), "inner_attention", (4, 3))
    main_ag.meta["custom"]["cp_collective_role"] = "main_key"
    main_wait = call(comm.wait_tensor.default, (main_ag,), "inner_attention", (4, 3))
    graph.output((score, main_wait, effect))

    gm = npu_cp_overlap_pass(torch.fx.GraphModule({}, graph))
    order = list(gm.graph.nodes).index
    assert max(order(effect), order(main_key)) < order(index_ag) < order(main_ag) < order(query)


def test_cp_overlap_does_not_hoist_a_key_that_depends_on_the_query():
    gm = _query_graph("main_key", recompute=True, dependent_key=True)
    original = tuple(gm.graph.nodes)
    npu_cp_overlap_pass(gm)
    assert tuple(gm.graph.nodes) == original
    gm.graph.lint()


def _key_gather(graph, key, role, group="cp", root="layers.2.attention"):
    comm = torch.ops._c10d_functional
    ag = graph.call_function(comm.all_gather_into_tensor.default, (key, 2, group))
    ag.meta["custom"] = {"module_fqn": root + ".inner_attention", "cp_collective_role": role}
    return ag, graph.call_function(comm.wait_tensor.default, (ag,))


def _graph_module(graph, outputs):
    for node in graph.nodes:
        node.meta["val"] = torch.empty((2, 2), device="meta")
    graph.output(outputs)
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize(("role", "scope"), [("main_key", "indexer.wk"), ("indexer_key", "indexer.weights_proj")])
@pytest.mark.parametrize("case", ["independent", "dependent", "barrier", "remat", "rank_veto"])
def test_forward_indexer_projection_inside_immediate_wait(monkeypatch, role, scope, case):
    graph = torch.fx.Graph()
    comm = torch.ops._c10d_functional
    x, weight = graph.placeholder("x"), graph.placeholder("weight")
    gather, wait = _key_gather(graph, x, role)
    if case == "barrier":
        graph.call_function(comm.all_reduce.default, (x, "sum", "other"))
    alias = graph.call_function(torch.ops.aten.alias.default, (wait if case == "dependent" else x,))
    proj = graph.call_function(torch.ops.aten.mm.default, (alias, weight))
    proj.meta["custom"] = {"module_fqn": f"layers.2.attention.{scope}"}
    if case == "remat":
        proj.meta["autograd_backward"] = True
    if case == "rank_veto":
        monkeypatch.setattr(cp_forward_overlap, "_common_eligibility", lambda votes: set())
    gm = _graph_module(graph, (wait, proj))
    original = list(graph.nodes)
    npu_cp_overlap_pass(gm)
    graph.lint()
    if case != "independent":
        assert list(graph.nodes) == original
        return
    order = list(graph.nodes).index
    assert order(gather) < order(proj) < order(wait)


@pytest.mark.parametrize(
    "case",
    [
        "main",
        "pair",
        "early_use",
        "barrier",
        "backward",
        "rank_veto",
        "wrong_group",
        "fsdp",
        "same_group",
        "remat_main",
        "backward_only",
        "non_remat_query",
    ],
)
def test_reused_keys_wait_for_query_without_reordering_launches(monkeypatch, caplog, case):
    caplog.set_level(logging.INFO)
    graph = torch.fx.Graph()
    comm = torch.ops._c10d_functional
    x, weight = graph.placeholder("x"), graph.placeholder("weight")
    root = "layers.24.attention"
    launches, waits, views = [], [], []
    roles = ["indexer_key", "main_key"] if case in ("pair", "wrong_group") else ["main_key"]
    for role in roles:
        group = "other" if case == "wrong_group" and launches else "cp"
        ag, wait = _key_gather(graph, x, role, group, root)
        view = graph.call_function(torch.ops.aten.unsqueeze.default, (wait, 0))
        view.meta["custom"] = {"module_fqn": root + ".inner_attention.inner"}
        launches.append(ag)
        waits.append(wait)
        views.append(view)
    if case == "barrier":
        graph.call_function(torch.ops.aten.copy_.default, (x, weight))
    if case in ("fsdp", "same_group"):
        pg = "fsdp" if case == "fsdp" else "cp"
        bucket = graph.call_function(comm.all_gather_into_tensor_out.default, (x, 2, pg), {"out": weight})
        done = graph.call_function(comm.wait_tensor.default, (bucket,))
        unpack = graph.call_function(torch.ops.aten.view.default, (done, [2, 2]))
        graph.call_function(torch.ops.aten.split_with_sizes_copy.out, (unpack, [2], 0), {"out": [weight]})
    if case == "early_use":
        graph.call_function(torch.ops.aten.sin.default, (views[0],))
    query = graph.call_function(torch.ops.aten.mm.default, (x, weight))
    query.meta["custom"] = {"module_fqn": root + ".wq_b"}
    if case in ("remat_main", "backward_only", "non_remat_query"):
        for node in graph.nodes:
            if node.op == "call_function":
                node.meta["autograd_backward"] = True
                if case != "backward_only" and not (case == "non_remat_query" and node is query):
                    node.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
    if case == "backward":
        query.meta["autograd_backward"] = True
    if case == "rank_veto":
        monkeypatch.setattr(cp_forward_overlap, "_common_eligibility", lambda votes: set())
    gm = _graph_module(graph, (query, *views))
    original = list(graph.nodes)
    npu_cp_overlap_pass(gm)
    graph.lint()
    if case not in ("main", "pair", "fsdp", "remat_main"):
        assert list(graph.nodes) == original
        return
    order = list(graph.nodes).index
    assert [n for n in graph.nodes if n.target == comm.all_gather_into_tensor.default] == launches
    assert all(order(launch) < order(query) for launch in launches)
    assert "already_scheduled=" in caplog.text
    for previous, wait, view in zip([query, *waits[:-1]], waits, views, strict=True):
        assert order(previous) < order(wait)
        assert wait in view.all_input_nodes


def test_main_first_pair_preserves_launch_order_and_overlaps_both_waits(caplog):
    caplog.set_level(logging.INFO)
    graph = torch.fx.Graph()
    x, weight = graph.placeholder("x"), graph.placeholder("weight")
    comm = torch.ops._c10d_functional
    root = "layers.2.attention."
    windows = []
    for role, scope in (("main_key", "indexer.wk"), ("indexer_key", "indexer.weights_proj")):
        key = x if not windows else windows[0][1]
        ag, wait = _key_gather(graph, key, role)
        proj = graph.call_function(torch.ops.aten.mm.default, (x, weight))
        proj.meta["custom"] = {"module_fqn": root + scope}
        windows.append((ag, proj, wait))
    gm = _graph_module(graph, tuple((w, p) for _, p, w in windows))
    npu_cp_overlap_pass(gm)
    graph.lint()
    order = list(graph.nodes).index
    assert [n for n in graph.nodes if n.target == comm.all_gather_into_tensor.default] == [a for a, _, _ in windows]
    for ag, proj, wait in windows:
        assert order(ag) < order(proj) < order(wait)
    assert "pairs=1 accepted=1 hoisted=0 delayed=0 projected=1" in caplog.text
