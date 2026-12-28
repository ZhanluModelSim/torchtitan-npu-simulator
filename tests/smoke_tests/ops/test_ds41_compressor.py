# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""One Ascend 950 with CANN compressor_v2. Check BF16 C2 pooling and native backward."""

import pytest
import torch
import torch_npu  # noqa: F401
from torchtitan.models.common.linear import Linear

from torchtitan_npu.models.deepseek_v4_1.compressor import CompressorImplementation
from torchtitan_npu.override.deepseek_v4_1.compressor.ascendc import AscV41CompressorImplementation


@pytest.mark.parametrize("head_dim", [128, 512])
def test_compressor_forward_backward(head_dim):
    if not torch.npu.is_available() or not torch.npu.get_device_name().startswith("Ascend950"):
        pytest.skip("DS41 compressor_v2 requires Ascend 950")
    generator = torch.Generator().manual_seed(42)

    def sample(*shape):
        return torch.randn(*shape, generator=generator).to("npu", torch.bfloat16)

    x = sample(2, 128, 1024).requires_grad_()
    config = Linear.Config(in_features=1024, out_features=head_dim, bias=False)
    kv, gate = (config.build().to("npu", torch.bfloat16) for _ in range(2))
    with torch.no_grad():
        for layer in (kv, gate):
            layer.weight.copy_(sample(head_dim, 1024) / 32)
    upstream = sample(2, 64, head_dim)

    def run(module):
        y = module(x, kv, gate, 2)
        return (y, *torch.autograd.grad(y, (x, kv.weight, gate.weight), upstream))

    reference = run(CompressorImplementation.Config().build())
    fused = AscV41CompressorImplementation.Config().build()
    actual = run(fused)
    compiled = run(torch.compile(fused, backend="aot_eager", fullgraph=True))
    for ref, out, traced in zip(reference, actual, compiled, strict=True):
        torch.testing.assert_close(traced, out, rtol=0, atol=0)
        cosine = torch.nn.functional.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0)
        assert cosine.item() >= 0.9999
