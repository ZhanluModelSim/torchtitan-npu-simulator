# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Standalone CP pipeline and forward AllToAllV routing on two CPU ranks."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import CheckpointPolicy
from torchtitan.experiments.graph_trainer.registry import PASS_PIPELINE_REGISTRY

from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer import auto_overlap, cp_overlap
from torchtitan_npu.patches.torchtitan.experiments.graph_trainer import GraphTrainerCompileConfig


def _pipeline_config():
    return SimpleNamespace(
        parallelism=SimpleNamespace(context_parallel_degree=4, pipeline_parallel_degree=1),
        compile=SimpleNamespace(
            enable_passes=True, ep_overlap=SimpleNamespace(enabled=False), precompile_artifact_dir=""
        ),
        model=SimpleNamespace(_supports_document_cp_overlap=True),
    )


@pytest.mark.parametrize("name", ["npu_auto_overlap", "mutation-functionalization+npu_auto_overlap"])
def test_cp_overlap_does_not_register_joint_pipelines(name):
    assert name in PASS_PIPELINE_REGISTRY
    assert f"{name}+cp_overlap" not in PASS_PIPELINE_REGISTRY


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("parallelism", "context_parallel_degree", 1, "context_parallel_degree"),
        ("parallelism", "pipeline_parallel_degree", 2, "pipeline_parallel_degree"),
        ("compile", "enable_passes", False, "enable_passes"),
        ("compile", "precompile_artifact_dir", "/artifact", "precompiled artifacts"),
        ("model", "_supports_document_cp_overlap", False, "document-CP"),
    ],
)
def test_cp_overlap_rejects_unsupported_configs(section, field, value, message):
    config = _pipeline_config()
    setattr(getattr(config, section), field, value)
    with pytest.raises(ValueError, match=message):
        auto_overlap._insert_cp_overlap_pass([], config)


@pytest.mark.parametrize(
    ("name", "expected_base"),
    [("cp_overlap", "default"), ("mutation-functionalization+cp_overlap", "mutation-functionalization")],
)
def test_standalone_cp_schedules_executable_graph_without_ep(monkeypatch, name, expected_base):
    config = _pipeline_config()
    config.compile.pass_pipeline = name

    def regional_inductor_pass(gm, inputs):
        return gm

    def base_passes(base, traced_result, cfg, context):
        assert base == expected_base and cfg is config
        return [regional_inductor_pass]

    monkeypatch.setattr(auto_overlap, "_base_passes", base_passes)
    monkeypatch.setattr(cp_overlap, "_halo_process_group", lambda source: source)
    assert not auto_overlap.is_npu_auto_overlap_pipeline(name)
    lowering, schedule = PASS_PIPELINE_REGISTRY[name](None, config)
    assert lowering is regional_inductor_pass
    gm, _, launch, query, wait = _exchange_graph("halo", [1, 1], [1, 1], "cp")
    schedule(gm, [])
    nodes = list(gm.graph.nodes)
    assert nodes.index(launch) < nodes.index(query) < nodes.index(wait)
    assert all(node.target is not cp_overlap.control_deps for node in nodes)
    assert all(node.target != torch.ops.aten.alias.default for node in nodes)


def test_standalone_cp_requires_executable_regional_graph(monkeypatch):
    config = _pipeline_config()
    monkeypatch.setattr(auto_overlap, "_base_passes", lambda *args: [])
    with pytest.raises(ValueError, match="regional_inductor_pass"):
        PASS_PIPELINE_REGISTRY["cp_overlap"](None, config)


@pytest.mark.parametrize("base", ["default", "mutation-functionalization"])
@pytest.mark.parametrize("auto", [False, True])
def test_cp_overlap_switch_preserves_recipe_without_ep(base, auto):
    name = auto_overlap._AUTO_OVERLAP_PIPELINES[base] if auto else base
    config = GraphTrainerCompileConfig(pass_pipeline=name)
    assert auto_overlap.resolve_cp_overlap_pipeline(config) == name
    config.cp_overlap.enabled = True
    selected = auto_overlap.resolve_cp_overlap_pipeline(config)
    assert selected in PASS_PIPELINE_REGISTRY
    assert auto_overlap._CP_OVERLAP_PIPELINES[selected] == base
    assert not auto_overlap.is_npu_auto_overlap_pipeline(selected)
    assert not config.ep_overlap.enabled
    assert config.pass_pipeline == name
    assert not GraphTrainerCompileConfig().cp_overlap.enabled
    config.cp_overlap.enabled = False
    assert auto_overlap.resolve_cp_overlap_pipeline(config) == name


@pytest.mark.parametrize("name", ["npu_auto_overlap", "mutation-functionalization+npu_auto_overlap"])
def test_cp_switch_preserves_ep_auto_schedule_and_runner(monkeypatch, name):
    config = _pipeline_config()
    config.compile = GraphTrainerCompileConfig(pass_pipeline=name)
    config.compile.ep_overlap.enabled = True
    runner = object()

    def regional_inductor_pass(gm, inputs):
        return gm

    def configure(passes, cfg, *, run_graph):
        assert cfg is config and run_graph is runner
        return [auto_overlap.npu_moe_auto_overlap_pass, *passes]

    monkeypatch.setattr(auto_overlap, "_base_passes", lambda *args: [regional_inductor_pass])
    monkeypatch.setattr(auto_overlap, "_configure_npu_auto_overlap_passes", configure)
    for enabled in (False, True):
        config.compile.cp_overlap.enabled = enabled
        selected = auto_overlap.resolve_cp_overlap_pipeline(config.compile)
        assert selected == name
        passes = PASS_PIPELINE_REGISTRY[selected](None, config, run_graph=runner)
        expected = [auto_overlap.npu_moe_auto_overlap_pass, regional_inductor_pass]
        if enabled:
            expected.append(cp_overlap.npu_cp_overlap_pass)
        assert passes == expected


def test_cp_overlap_switch_rejects_unavailable_schedules():
    config = GraphTrainerCompileConfig(pass_pipeline="custom")
    config.cp_overlap.enabled = True
    with pytest.raises(ValueError, match="custom"):
        auto_overlap.resolve_cp_overlap_pipeline(config)
    config.disable_passes = ["npu_cp_overlap_pass"]
    with pytest.raises(ValueError, match="npu_cp_overlap_pass"):
        auto_overlap.resolve_cp_overlap_pipeline(config)


def test_cp_overlap_config_rejects_disabled_passes_before_tracing():
    config = SimpleNamespace(pass_pipeline="cp_overlap", enable_passes=False)
    with pytest.raises(ValueError, match="enable_passes"):
        auto_overlap.resolve_cp_overlap_pipeline(config)


def test_cp_overlap_warns_when_no_document_cp_collectives(caplog):
    gm = torch.fx.symbolic_trace(torch.nn.Identity())
    assert cp_overlap.npu_cp_overlap_pass(gm) is gm
    assert "found no document-CP collectives" in caplog.text


def _exchange_graph(role, sends, receives, group):
    graph = torch.fx.Graph()
    x, weight, rows = (graph.placeholder(name) for name in ("x", "weight", "rows"))
    x.meta["custom"] = {"module_fqn": "layers.2.attention_norm"}

    def call(target, args, suffix):
        node = graph.call_function(target, args)
        node.meta["custom"] = {"module_fqn": f"layers.2.attention.{suffix}"}
        node.meta["val"] = torch.empty((2, 3), device="meta", dtype=torch.float64)
        return node

    query = call(torch.ops.aten.mm.default, (x, weight), "wq_a")
    scope = "inner_attention" if role == "halo" else "compressor"
    payload = call(torch.ops.aten.sin.default, (x,), "kv_norm") if role == "halo" else x
    packed = call(torch.ops.aten.index_select.default, (payload, 0, rows), scope)
    launch = call(torch.ops._c10d_functional.all_to_all_single.default, (packed, receives, sends, group), scope)
    launch.meta["custom"]["cp_collective_role"] = role
    wait = call(torch.ops._c10d_functional.wait_tensor.default, (launch,), scope)
    launch.meta["val"] = wait.meta["val"] = torch.empty((sum(receives), 3), device="meta", dtype=torch.float64)
    graph.output((wait, query))
    return torch.fx.GraphModule({}, graph), packed, launch, query, wait


@pytest.mark.parametrize("role", ["halo", "layout"])
def test_exchange_preparation_stays_after_independent_effect(monkeypatch, role):
    gm, _, launch, query, _ = _exchange_graph(role, [1, 1], [1, 1], "cp")
    with gm.graph.inserting_before(query):
        other = gm.graph.call_function(
            torch.ops._c10d_functional.all_reduce.default, (query.args[0], "sum", "independent")
        )
        barrier = gm.graph.call_function(torch.ops._c10d_functional.wait_tensor.default, (other,))
        barrier.meta["val"] = query.meta["val"]
    monkeypatch.setattr(cp_overlap, "_halo_process_group", lambda source: source)

    if role == "halo":
        # Halo's opaque barrier is an effect with no data edge into the exchange.
        barrier.target = torch.ops.aten.copy_.default
        barrier.args = (query.args[0], query.args[0])
    cp_overlap.npu_cp_overlap_pass(gm)
    order = list(gm.graph.nodes).index
    assert order(barrier) < order(launch) < order(query)
    assert barrier not in cp_overlap._ancestors(launch.all_input_nodes)


def test_remat_halo_stays_in_the_backward_phase(monkeypatch, caplog):
    gm, packed, launch, query, wait = _exchange_graph("halo", [1, 1], [1, 1], "cp")
    for node in (packed.all_input_nodes[0], packed, launch, wait):
        node.meta["autograd_backward"] = True
        node.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
    monkeypatch.setattr(cp_overlap, "_halo_process_group", lambda source: source)

    cp_overlap.npu_cp_overlap_pass(gm)

    ordered = list(gm.graph.nodes)
    assert ordered.index(query) < ordered.index(packed) < ordered.index(launch)
    assert "moved=0" in caplog.text


def _check_uneven_exchange(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        assert dist.group.WORLD is not None
        group = dist.group.WORLD.group_name
        # Rank 0 sends both rows to rank 1. Rank 1 sends one row to each peer.
        sends = [[0, 2], [1, 1]]
        receives = [split[rank] for split in sends]
        for role in ("halo", "layout"):
            gm, packed, launch, query, wait = _exchange_graph(role, sends[rank], receives, group)
            inputs = [(torch.arange(6, dtype=torch.float64).view(2, 3) + 2 * i).requires_grad_() for i in range(2)]
            weights = [(torch.eye(3, dtype=torch.float64) + i / 8).requires_grad_() for i in range(2)]
            a, b = [x.sin() if role == "halo" else x for x in inputs]
            expected = [b[1:], torch.cat((a.flip(0), b[:1]))]
            loss = sum((i + 1) * expected[i].square().sum() + (inputs[i] @ weights[i]).square().sum() for i in range(2))
            assert isinstance(loss, torch.Tensor)
            loss.backward()

            for scheduled in (False, True):
                if scheduled:
                    gm, packed, launch, query, wait = _exchange_graph(role, sends[rank], receives, group)
                    cp_overlap.npu_cp_overlap_pass(gm)
                    order = {node.name: i for i, node in enumerate(gm.graph.nodes)}
                    assert order[packed.name] < order[launch.name] < order[query.name] < order[wait.name]
                    assert (launch.args[3] != group) == (role == "halo")

                x = inputs[rank].detach().requires_grad_()
                w = weights[rank].detach().requires_grad_()
                received, q = gm(x, w, torch.tensor([1, 0]))
                ((rank + 1) * received.square().sum() + q.square().sum()).backward()
                torch.testing.assert_close(received, expected[rank])
                torch.testing.assert_close(q, inputs[rank] @ weights[rank])
                torch.testing.assert_close(x.grad, inputs[rank].grad)
                torch.testing.assert_close(w.grad, weights[rank].grad)

        cached = cp_overlap._halo_process_group(group)
        assert cp_overlap._halo_process_group(group) == cached
        old_target = dist.distributed_c10d._resolve_process_group(cp_overlap.GroupName(cached))
        dist.destroy_process_group(old_target)
        replacement = cp_overlap._halo_process_group(group)
        new_target = dist.distributed_c10d._resolve_process_group(cp_overlap.GroupName(replacement))
        assert new_target is not old_target
        assert dist.get_process_group_ranks(new_target) == dist.get_process_group_ranks(dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def test_joint_halo_and_layout_preserve_uneven_routing_and_gradients(tmp_path):
    mp.spawn(_check_uneven_exchange, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


@pytest.mark.parametrize("same_layer", [True, False])
def test_layout_only_overlaps_dedicated_halo_wait_in_same_layer(monkeypatch, same_layer):
    gm, packed, layout, query, _ = _exchange_graph("layout", [1, 1], [1, 1], "cp")
    scope = f"layers.{2 if same_layer else 1}.attention.inner_attention"
    comm = torch.ops._c10d_functional
    with gm.graph.inserting_before(query):
        halo = gm.graph.call_function(comm.all_to_all_single.default, (query.args[0], [1, 1], [1, 1], "cp"))
        halo.meta["custom"] = {"module_fqn": scope, "cp_collective_role": "halo"}
    with gm.graph.inserting_before(packed):
        wait = gm.graph.call_function(comm.wait_tensor.default, (halo,))
        wait.meta["custom"] = {"module_fqn": scope}
        wait.meta["val"] = halo.meta["val"] = query.meta["val"]
    monkeypatch.setattr(cp_overlap, "_halo_process_group", lambda source: "dedicated_halo")
    cp_overlap.npu_cp_overlap_pass(gm)
    gm.graph.lint()
    order = [node.name for node in gm.graph.nodes].index
    assert order(halo.name) < order(layout.name)
    if same_layer:
        assert order(layout.name) < order(query.name) < order(wait.name)
    else:
        assert order(wait.name) < order(layout.name)
