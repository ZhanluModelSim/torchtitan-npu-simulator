# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this tree.

"""Omni's pre fusion must preserve the learned gain and asymmetric routing."""

import pytest
import torch
from torchtitan_simulator.compat.omni_mhc import fused_pre

from torchtitan_npu.models.omni100t.config_registry import omni100t_dsa_tiny
from torchtitan_npu.models.omni100t.layers import StreamMix


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_pre_matches_stream_mix_and_all_gradients(dtype):
    geometry = omni100t_dsa_tiny().model_spec.model.geometry
    generator = torch.Generator().manual_seed(47)
    module = StreamMix(geometry, slot=1)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(std=0.1, generator=generator)
        module.norm.weight.add_(1)
    module.proj.mm_dtype = dtype
    stream = torch.randn(
        (2, 5, geometry.n_streams, geometry.d_model), generator=generator, dtype=dtype, requires_grad=True
    )
    parameters = (stream, module.norm.weight, module.proj.weight, module.pre_b, module.post_b, module.res_b)
    expected = module._pre(stream)
    upstream = tuple(torch.randn(t.shape, generator=generator, dtype=t.dtype) for t in expected)
    grads = torch.autograd.grad(expected, parameters, upstream)
    saved = []

    def record(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        actual = fused_pre(module, stream)
    actual_grads = torch.autograd.grad(actual, parameters, upstream)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grads, grads, rtol=1e-4, atol=3e-6)
    # The stream is the only saved tensor as wide as a batch of flattened streams.
    assert [t.shape for t in saved if t.shape == stream.shape] == [stream.shape]
    assert all(t.shape != stream.flatten(2).shape for t in saved)
