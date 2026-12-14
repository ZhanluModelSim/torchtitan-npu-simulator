# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torch import fx
from torchtitan.experiments.graph_trainer.simple_fsdp import FSDP_PARAM_FQNS_META

from torchtitan_npu.extensions.compile.lm_head_grad_reuse import reuse_lm_head_grad_buffer_pass
from torchtitan_npu_recipes.graph_trainer.deepseek_v4_1 import (
    graph_trainer_deepseek_v4_1_flash_40layers_16experts_text,
)

pytestmark = pytest.mark.cpu


def _grad_graph(parameters, keep_first):
    graph = fx.Graph()
    chunk_grads = []
    for index in range(3):
        chunk = graph.placeholder(f"chunk_{index}")
        chunk.meta["val"] = torch.empty((4, 8), dtype=torch.bfloat16)
        cast = graph.call_function(torch.ops.aten._to_copy.default, (chunk,), {"dtype": torch.float32})
        cast.meta["val"] = torch.empty((4, 8))
        chunk_grads.append(cast)

    first, *remaining = chunk_grads
    total = first
    adds = []
    for grad in remaining:
        total = graph.call_function(torch.ops.aten.add.Tensor, (total, grad))
        total.meta["val"] = torch.empty_like(first.meta["val"])
        adds.append(total)
    layout = graph.call_function(torch.ops.aten.view.default, (total, (4, 8)))
    reduce_scatter = graph.call_function(
        torch.ops._c10d_functional.reduce_scatter_tensor.default, (layout, "sum", 2, "0")
    )
    reduce_scatter.meta["custom"] = {FSDP_PARAM_FQNS_META: parameters}
    graph.output((reduce_scatter, first) if keep_first else (reduce_scatter,))
    return fx.GraphModule(torch.nn.Module(), graph), adds, reduce_scatter


@pytest.mark.parametrize(
    ("parameters", "keep_first", "expected"),
    [
        (("lm_head.weight",), False, (torch.ops.aten.add_.Tensor, torch.ops.aten.add_.Tensor)),
        (("lm_head.weight",), True, (torch.ops.aten.add.Tensor, torch.ops.aten.add_.Tensor)),
        (("other.weight",), False, (torch.ops.aten.add.Tensor, torch.ops.aten.add.Tensor)),
        (("lm_head.weight", "other.weight"), False, (torch.ops.aten.add.Tensor, torch.ops.aten.add.Tensor)),
    ],
    ids=["private-accumulator", "live-first-chunk", "other-weight", "bucketed-weights"],
)
def test_reinplace_only_private_lm_head_accumulator(parameters, keep_first, expected):
    module, adds, reduce_scatter = _grad_graph(parameters, keep_first)
    reuse_lm_head_grad_buffer_pass(module, ())
    assert tuple(node.target for node in adds) == expected

    # Observe the local gradient at the collective boundary without a process group.
    reduce_scatter.target = torch.ops.aten.alias.default
    reduce_scatter.args = reduce_scatter.args[:1]
    module.recompile()
    values = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    large = values * (2**24)
    chunks = (large, -large, values / 8)
    totals = module(*chunks)
    reference = (chunks[0].float() + chunks[1].float()) + chunks[2].float()
    assert torch.equal(totals[0].view(torch.int32), reference.view(torch.int32))
    if keep_first:
        assert torch.equal(totals[1], chunks[0].float())


def test_lm_head_extra_pass_is_enabled_by_default():
    factory = graph_trainer_deepseek_v4_1_flash_40layers_16experts_text
    default = factory()
    disabled = factory(lm_head_grad_reuse=False)
    assert default.compile.extra_passes == [reuse_lm_head_grad_buffer_pass.__name__]
    assert disabled.compile.extra_passes == []
    assert default.compile.pass_pipeline == disabled.compile.pass_pipeline
