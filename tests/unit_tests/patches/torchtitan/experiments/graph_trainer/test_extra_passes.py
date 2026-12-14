# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields
from functools import partial
from inspect import signature
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
from torchtitan.experiments.graph_trainer import (
    configs,
    graph_builder_utils,
    passes,
    precompile,
    registry,
    spmd_graph_builder,
)
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer

from torchtitan_npu.patches.torchtitan.experiments.graph_trainer import GraphTrainerCompileConfig, register_graph_pass
from torchtitan_npu_recipes.graph_trainer.deepseek_v4_1 import graph_trainer_deepseek_v4_1_flash_40layers_16experts_text

if TYPE_CHECKING:
    from torchtitan.distributed import ParallelismContext
    from torchtitan.experiments.graph_trainer.make_fx_tracer import TracedResult

pytestmark = pytest.mark.cpu


def _first_pass(gm, _inputs):
    gm.meta["extra_passes"] = ["first"]
    return gm


def _second_pass(gm, _inputs):
    gm.meta.setdefault("extra_passes", []).append("second")
    return gm


def _names(functions: Sequence[Callable]):
    return [(fn.func if isinstance(fn, partial) else fn).__name__ for fn in functions]


@pytest.fixture
def registered_passes(monkeypatch):
    active = vars(registry)["GRAPH_PASS_REGISTRY"]
    for fn in (_first_pass, _second_pass):
        monkeypatch.setitem(active, fn.__name__, None)
        register_graph_pass(fn)
    return [_first_pass.__name__, _second_pass.__name__]


def test_deepseek_recipe_exposes_isolated_extra_pass_config():
    recipe = graph_trainer_deepseek_v4_1_flash_40layers_16experts_text(lm_head_grad_reuse=False)
    assert isinstance(recipe.compile, GraphTrainerCompileConfig)
    assert isinstance(recipe.compile, configs.GraphTrainerCompileConfig)
    assert recipe.compile.extra_passes == []
    assert "passes" not in asdict(recipe.compile)
    assert "passes" not in signature(GraphTrainerCompileConfig).parameters
    recipe.compile.extra_passes.append("example")
    assert GraphTrainerCompileConfig().extra_passes == []


def test_upstream_trainer_default_factory_exposes_extra_passes():
    recipe = graph_trainer_deepseek_v4_1_flash_40layers_16experts_text()
    values = {field.name: getattr(recipe, field.name) for field in fields(GraphTrainer.Config)}
    del values["compile"]
    config = GraphTrainer.Config(**values)

    assert isinstance(config.compile, GraphTrainerCompileConfig)
    assert config.compile.extra_passes == []
    assert "passes" not in asdict(config.compile)


@pytest.fixture
def pass_config():
    return SimpleNamespace(
        compile=GraphTrainerCompileConfig(inductor_compilation="full"),
        model=SimpleNamespace(layers=[SimpleNamespace(feed_forward=None)]),
        parallelism=SimpleNamespace(),
        training=SimpleNamespace(disable_cuda_graphs=True),
    )


def test_default_builder_accepts_compile_config_imported_before_backport(pass_config):
    traced_result = cast("TracedResult", SimpleNamespace(state_fqns=[]))
    expected = passes.construct_default_graph_passes(traced_result, pass_config)
    legacy_config = GraphTrainerCompileConfig.__bases__[0]
    pass_config.compile = legacy_config(inductor_compilation="full")

    assert _names(passes.construct_default_graph_passes(traced_result, pass_config)) == _names(expected)

    pass_config.compile.passes = ["_first_pass"]
    with pytest.raises(ValueError, match=r"legacy compile.passes"):
        passes.construct_default_graph_passes(traced_result, pass_config)


def test_default_builder_inserts_and_executes_extra_passes(pass_config, registered_passes):
    traced_result = cast("TracedResult", SimpleNamespace(state_fqns=[]))
    pass_config.compile.extra_passes = registered_passes
    selected = passes.construct_default_graph_passes(traced_result, pass_config)
    inductor = _names(selected).index("full_inductor_compilation_pass")
    first_extra = inductor - len(registered_passes)
    selected_extras = selected[first_extra:inductor]
    assert _names(selected_extras) == registered_passes

    gm = torch.fx.symbolic_trace(torch.nn.Identity())
    assert passes.apply_graph_passes(gm, (), selected_extras).meta["extra_passes"] == ["first", "second"]

    gm = torch.fx.symbolic_trace(torch.nn.Identity())
    pass_config.compile.disable_passes = registered_passes[:1]
    result = passes.apply_graph_passes(gm, (), selected_extras, compile_config=pass_config.compile)
    assert result.meta["extra_passes"] == ["second"]


def test_runtime_gates_extras_but_direct_compile_resolves_them(pass_config, registered_passes):
    traced_result = cast("TracedResult", SimpleNamespace(state_fqns=[]))
    pass_config.compile.enable_passes = False
    pass_config.compile.extra_passes = registered_passes
    parallelism = cast("ParallelismContext", SimpleNamespace())
    runtime = spmd_graph_builder.construct_joint_train_step_passes(
        traced_result, pass_config, parallelism_context=parallelism
    )
    assert _names(runtime) == ["remove_parameter_gradient_markers_pass"]

    direct = graph_builder_utils.compile_time_passes(traced_result, pass_config, include_inductor=False)
    assert _names(direct)[-2:] == registered_passes


@pytest.mark.parametrize("duplicate", [False, True], ids=["unknown", "duplicate"])
def test_invalid_extra_pass_selection(pass_config, registered_passes, duplicate):
    pass_config.compile.extra_passes = registered_passes[:1] * 2 if duplicate else ["unknown_extra_pass"]
    with pytest.raises(ValueError, match=r"more than once|not a registered"):
        passes.compile_time_passes(cast("TracedResult", SimpleNamespace(state_fqns=[])), pass_config)


def test_precompile_fingerprint_matches_upstream(registered_passes, monkeypatch):
    @dataclass
    class Parallelism:
        dp_shard: int = 1

    monkeypatch.setattr(torch, "__version__", "2.15.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = torch.nn.Linear(4, 4, dtype=torch.float32)
    parallelism = cast("ParallelismContext", Parallelism())
    config = GraphTrainerCompileConfig()
    base = precompile.compute_config_fingerprint(model, config, parallelism)
    config.extra_passes = registered_passes
    selected = precompile.compute_config_fingerprint(model, config, parallelism)
    config.extra_passes = registered_passes[::-1]
    reversed_passes = precompile.compute_config_fingerprint(model, config, parallelism)
    # Expected hashes from upstream #5827 at d0ab95e4.
    assert (base, selected, reversed_passes) == ("c31b1535d2c06d8c", "48aa361a005d73a8", "8fec5af5ba8e6fa1")
