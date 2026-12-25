# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils.checkpoint import CheckpointPolicy
from torchtitan.experiments.graph_trainer.memory_policy import tag_sac_policy

from torchtitan_npu.patches.torchtitan.experiments.graph_trainer.functionalize_recompute_mutations import (
    functionalize_recompute_mutations_pass,
)


def test_functionalization_preserves_only_the_cross_layer_tuple_output():
    def model(x):
        y = x.clone().add_(1).sin()
        a, mean, inv = torch.ops.aten.native_layer_norm.default(y, [8], None, None, 1e-5)
        b, other_mean, other_inv = torch.ops.aten.native_layer_norm.default(a, [8], None, None, 1e-5)
        return (b + other_mean + other_inv + inv) * mean

    x = torch.randn(2, 8)
    gm = make_fx(model)(x)
    for node in gm.graph.nodes:
        layer = 1 if node.target == torch.ops.aten.mul.Tensor else 0
        node.meta["custom"] = {"module_fqn": f"layers.{layer}"}
    recompute = CheckpointPolicy.MUST_RECOMPUTE
    tag_sac_policy(gm, policy_fn=lambda _: recompute)

    def policies(graph):
        return [n.meta["recompute"] for n in graph.nodes if n.target == operator.getitem]

    expected = [recompute, CheckpointPolicy.MUST_SAVE, recompute, recompute, recompute, recompute]
    assert policies(gm.graph) == expected
    traced = functionalize_recompute_mutations_pass(gm, (x,))
    assert traced is not gm
    assert policies(traced.graph) == expected
    torch.testing.assert_close(traced(x), model(x))
