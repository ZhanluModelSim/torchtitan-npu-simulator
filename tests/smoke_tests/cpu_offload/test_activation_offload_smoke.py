# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-card Ascend NPU smoke tests for asynchronous remat activation offloading."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.base.module import Module

from torchtitan_npu.extensions.cpu_offload.activation_offload import (
    ActivationOffloadManager,
    OffloadedFullRemat,
)


def _require_npu() -> tuple[torch.device, Any]:
    try:
        import torch_npu
    except ImportError:
        pytest.skip("torch_npu is not installed")
    if not torch_npu.npu.is_available():
        pytest.skip("Ascend NPU device is not available")
    return torch.device("npu", torch_npu.npu.current_device()), torch_npu.npu


class _NpuBlock(Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj1 = nn.Linear(dim, dim * 2, bias=False)
        self.proj2 = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = remat.region(
            lambda t: F.silu(self.proj1(t)),
            self.remat_region_name("mlp.w13"),
            recompute=self.remat_should_recompute("mlp.w13"),
        )(x)
        return remat.region(
            lambda t: self.proj2(t) + x,
            self.remat_region_name("mlp.w2"),
            recompute=self.remat_should_recompute("mlp.w2"),
        )(h)


class _NpuModel(Module):
    def __init__(self, num_layers: int = 4, dim: int = 512) -> None:
        super().__init__()
        self.layers = nn.ModuleDict({str(i): _NpuBlock(dim) for i in range(num_layers)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.layers.values():
            x = block(x)
        return x


def test_npu_fullac_activation_offload_parity_and_last_layer_resident() -> None:
    device, npu_mod = _require_npu()
    torch.manual_seed(42)

    ref = _NpuModel(num_layers=4, dim=512).to(device=device, dtype=torch.bfloat16)
    off = copy.deepcopy(ref)
    opt_ref = torch.optim.SGD(ref.parameters(), lr=1e-2)
    opt_off = torch.optim.SGD(off.parameters(), lr=1e-2)

    FullActivationRematConfig().apply(ref)
    policy = OffloadedFullRemat()
    policy.manager = ActivationOffloadManager(
        min_tensor_bytes=1 << 20,
        offload_block_input=True,
        keep_last_n_blocks=1,
    )
    policy.apply(off)

    peak_step1 = 0
    for step in range(2):
        opt_ref.zero_grad(set_to_none=True)
        opt_off.zero_grad(set_to_none=True)

        x_ref = torch.randn(4, 512, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        x_off = x_ref.detach().clone().requires_grad_(True)

        ref_loss = ref(x_ref).float().pow(2).mean()
        ref_loss.backward()

        with policy.manager.microbatch():
            off_loss = off(x_off).float().pow(2).mean()
            off_loss.backward()
        npu_mod.synchronize()

        offloader = policy.manager.offloaders[0]
        assert offloader._resident_tail_fqns == {"layers.3"}
        assert offloader.forward_stats.d2h_count == 2
        assert offloader.forward_stats.h2d_count == 2
        assert not offloader.forward_stats.still_resident_bytes
        torch.testing.assert_close(off_loss, ref_loss, rtol=0, atol=0)
        assert x_off.grad is not None and x_ref.grad is not None
        torch.testing.assert_close(x_off.grad, x_ref.grad, rtol=0, atol=0)
        for p_off, p_ref in zip(off.parameters(), ref.parameters(), strict=True):
            assert p_off.grad is not None and p_ref.grad is not None
            torch.testing.assert_close(p_off.grad, p_ref.grad, rtol=0, atol=0)
        assert offloader._host_buffers is not None
        if step == 0:
            peak_step1 = offloader._host_buffers.peak_bytes
        else:
            assert offloader._host_buffers.peak_bytes == peak_step1

        opt_ref.step()
        opt_off.step()

    policy.manager.close()
