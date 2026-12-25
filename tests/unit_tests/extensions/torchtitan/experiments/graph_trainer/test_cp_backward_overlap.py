# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Two-rank CPU coverage of inverse halo and compressed-key gradient scheduling."""

import operator
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import CheckpointPolicy

from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer import cp_backward_overlap, cp_overlap


def _backward_graph(group, dependency):
    graph = torch.fx.Graph()
    gradients = graph.placeholder("gradients")
    weight = graph.placeholder("weight")
    value = torch.empty(2, 2, device="meta")
    c10d = torch.ops._c10d_functional

    def call(name, target, args, scope="inner_attention", *, role=None, **kwargs):
        node = graph.call_function(target, args, kwargs, name=name)
        node.meta["custom"] = {"module_fqn": f"layers.0.attention.{scope}", "cp_collective_role": role}
        node.meta["autograd_backward"] = True
        node.meta["val"] = value
        return node

    # Unpack the three supplied gradients in the order returned by SparseFlashMlaGrad.
    grads = call("sparse_grad", torch.ops.aten.unbind.int, (gradients, 0))
    grads.meta["val"] = (value,) * 3
    dq, swa, key = [call(name, operator.getitem, (grads, i)) for i, name in enumerate(("dq", "swa", "key"))]
    dq = call("dq_slice", torch.ops.aten.slice_backward.default, (dq, [2, 2], 0, 0, 2, 1))
    halo = call("halo", c10d.all_to_all_single.default, (swa, [1, 1], [1, 1], group), role="halo")
    halo_wait = call("halo_wait", c10d.wait_tensor.default, (halo,))
    if dependency == "key":
        key = call("key_add", torch.ops.aten.add.Tensor, (key, halo_wait))
    cast = call("cast", torch.ops.aten._to_copy.default, (key,), "compressor", dtype=torch.float32)
    rs = call("rs", c10d.reduce_scatter_tensor.default, (cast, "sum", 2, group), role="main_key")
    rs_wait = call("rs_wait", c10d.wait_tensor.default, (rs,))
    rs.meta["val"] = rs_wait.meta["val"] = value[:1]
    if dependency == "query":
        dq = call("query_add", torch.ops.aten.add.Tensor, (dq, halo_wait))
    # The FP8 projection replays a metadata-only view of its weight.
    alias = call("weight_alias", torch.ops.aten.view.dtype, (weight, torch.float32), "wq_b")
    alias.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
    projected = call("projected", torch.ops.aten.mm.default, (dq, alias), "wq_b")
    graph.output((projected, halo_wait, rs_wait))
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize("replay", [False, True], ids=["inverse-layout", "layout-replay"])
def test_backward_layout_schedules_only_independent_work(replay):
    graph = torch.fx.Graph()
    x, indices = graph.placeholder("x"), graph.placeholder("indices")
    comm = torch.ops._c10d_functional
    aten = torch.ops.aten

    def call(target, *args, role=None):
        node = graph.call_function(target, args)
        node.meta.update(
            custom={"module_fqn": "layers.0.attention.compressor", "cp_collective_role": role},
            autograd_backward=True,
            val=torch.empty(2, 2, device="meta"),
        )
        return node

    if replay:
        rs = call(comm.reduce_scatter_tensor.default, x, "sum", 2, "cp", role="main_key")
        rs_wait = call(comm.wait_tensor.default, rs)
        work = call(aten.mm.default, x, x)
    pack = call(aten.index_select.default, x, 0, indices)
    layout = call(comm.all_to_all_single.default, pack, [1, 1], [1, 1], "cp", role="layout")
    wait = call(comm.wait_tensor.default, layout)
    if replay:
        for node in (pack, layout, wait):
            node.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
    else:
        work = call(aten.mm.default, x, x)
    consumer = call(aten.mm.default, wait, x)
    graph.output((consumer, work, rs_wait if replay else wait))

    cp_overlap.npu_cp_overlap_pass(torch.fx.GraphModule({}, graph))
    order = list(graph.nodes).index
    assert order(pack) < order(layout) < order(work) < order(wait) < order(consumer)
    if replay:
        assert order(rs) < order(pack) < order(work) < order(rs_wait)


@pytest.mark.parametrize("projection", ["wo_a", "wo_b"])
@pytest.mark.parametrize("shared", [False, True], ids=["private", "shared-view"])
def test_inverse_halo_defers_private_output_weight_gradients(monkeypatch, projection, shared):
    aten = torch.ops.aten
    monkeypatch.setattr(cp_backward_overlap, "_SPARSE_GRADIENT_OP", str(aten.unbind.int))
    monkeypatch.setattr(cp_backward_overlap, "_QUANT_MATMUL_OP", str(aten.mm.default))
    gm = _backward_graph("cp", None)
    nodes = {node.name: node for node in gm.graph.nodes}
    weight = nodes["weight"]
    with gm.graph.inserting_before(nodes["sparse_grad"]):
        grad = gm.graph.call_function(aten.mm.default, (weight, weight))
        view = gm.graph.call_function(aten.transpose.int, (grad, 0, 1))
        cast = gm.graph.call_function(aten._to_copy.default, (view,), {"dtype": torch.float32})
    for node in (grad, view, cast):
        node.meta.update(
            custom={"module_fqn": f"layers.0.attention.{projection}"},
            autograd_backward=True,
            val=torch.empty(2, 2, device="meta"),
        )
    output = nodes["output"]
    output.args = ((*output.args[0], cast, view if shared else weight),)

    cp_overlap.npu_cp_overlap_pass(gm)
    order = list(gm.graph.nodes).index
    assert order(grad) < order(view) < order(cast)
    if shared:
        assert order(cast) < order(nodes["sparse_grad"])
    else:
        assert order(nodes["halo"]) < order(grad) < order(cast) < order(nodes["halo_wait"])


def _check_backward_schedule(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        inputs = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
        weight = torch.tensor([[1.0, 3.0], [-2.0, 0.25]])
        halo = inputs[:, 1, rank]
        group = dist.group.WORLD
        assert group is not None
        for dependency in (None, "key", "query"):
            # A dependency on one peer must block the corresponding move on both ranks.
            local = dependency if rank == 1 else None
            gm = _backward_graph(group.group_name, local)
            dq = inputs[rank, 0] + halo if local == "query" else inputs[rank, 0]
            keys = inputs[:, 2].sum(dim=0)
            if dependency == "key":
                keys += inputs[:, 1, 1]
            expected = (dq @ weight, halo, keys[rank].unsqueeze(0))

            original = gm(inputs[rank], weight)
            with patch.object(cp_backward_overlap, "_SPARSE_GRADIENT_OP", str(torch.ops.aten.unbind.int)):
                cp_overlap.npu_cp_overlap_pass(gm)

            order = {node.name: i for i, node in enumerate(gm.graph.nodes)}
            assert order["halo"] < order["rs"] < order["rs_wait"]
            if dependency != "query":
                assert order["halo"] < order["dq_slice"] < order["projected"]
            if dependency == "query":
                assert order["dq_slice"] < order["halo"] < order["halo_wait"] < order["projected"]
            elif dependency == "key":
                assert order["projected"] < order["halo_wait"] < order["cast"] < order["rs"]
            else:
                assert order["rs"] < order["projected"] < min(order["halo_wait"], order["rs_wait"])
            actual = gm(inputs[rank], weight)
            for before, after, reference in zip(original, actual, expected, strict=True):
                torch.testing.assert_close(before, reference, rtol=0, atol=0)
                torch.testing.assert_close(after, reference, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_private_rope_allows_only_unused_none_projection():
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    root = "layers.0.attention"
    clone = graph.call_function(torch.ops.aten.clone.default, (source,), {"memory_format": torch.contiguous_format})
    rope = graph.call_function(
        cp_backward_overlap.auto_functionalized_v2,
        (torch.ops.aten.neg_.default,),
        {
            "r1": source,
            "r2": source,
            "rotary_mode": 0,
            "partial_slice": [0, 64],
            "_grad_output_base_index": 0,
            "_all_bases": [clone],
        },
    )
    for node in (clone, rope):
        node.meta.update(custom={"module_fqn": root + ".rope"}, autograd_backward=True)
    rope.meta["val"] = (None, torch.empty(1, device="meta"))
    unused = graph.call_function(operator.getitem, (rope, 0))
    with patch.object(cp_backward_overlap, "_PARTIAL_ROPE_BACKWARD", str(torch.ops.aten.neg_.default)):
        assert not cp_backward_overlap._private_rope_backward(rope, root)
        result = graph.call_function(operator.getitem, (rope, 1))
        assert cp_backward_overlap._private_rope_backward(rope, root)
        graph.output((unused, result))
        assert not cp_backward_overlap._private_rope_backward(rope, root)


def test_inverse_halo_overlaps_only_rank_independent_gradients(tmp_path):
    mp.spawn(_check_backward_schedule, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)
