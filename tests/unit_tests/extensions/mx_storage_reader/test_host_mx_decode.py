# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest
import torch

from torchtitan_npu.extensions.mx_storage_reader.mx_dequant_backend import dequantize_mx


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_host_decode_crops_across_scale_blocks(monkeypatch, packed, dtype):
    monkeypatch.setenv("TORCHTITAN_NPU_MX_CPU_DEQUANT", "1")
    if packed:
        codes = torch.tensor([0x21, 0xBA], dtype=torch.uint8).repeat(1025, 16)
        values = torch.tensor([0.5, 1.0, -1.0, -1.5]).repeat(1025, 16)
    else:
        values = torch.tensor([0.5, 1.0, -1.0, -1.5]).repeat(1025, 16)
        codes = values.to(torch.float8_e4m3fn)
    scale = torch.tensor([126, 128], dtype=torch.uint8).repeat(1025, 1)
    oracle = values * torch.tensor([0.5] * 32 + [2.0] * 32)
    destination = torch.empty(1025, 29, dtype=dtype)
    (staging,) = dequantize_mx(codes, scale, crop_start=19, requested_length=29, target=destination)
    torch.testing.assert_close(destination, oracle[:, 19:48].to(dtype), rtol=0, atol=0)
    assert staging.device.type == "cpu"


def test_empty_host_shard(monkeypatch):
    monkeypatch.setenv("TORCHTITAN_NPU_MX_CPU_DEQUANT", "1")
    data = torch.empty(0, 32, dtype=torch.uint8)
    scale = torch.empty(0, 2, dtype=torch.uint8)
    target = torch.empty(0, 64)
    assert dequantize_mx(data, scale, crop_start=0, requested_length=64, target=target) == ()


def test_default_keeps_native_reader(monkeypatch):
    from torchtitan_npu.extensions.mx_storage_reader import mx_dequant_backend

    monkeypatch.delenv("TORCHTITAN_NPU_MX_CPU_DEQUANT", raising=False)
    seen = []

    def native(qdata, scale, **kwargs):
        seen.append((qdata, scale, kwargs))
        return ()

    monkeypatch.setattr(mx_dequant_backend, "dequantize_mx_on_npu", native)
    target = SimpleNamespace(device=SimpleNamespace(type="npu"))
    assert dequantize_mx("data", "scale", crop_start=2, requested_length=5, target=target) == ()
    assert seen == [("data", "scale", {"crop_start": 2, "requested_length": 5, "target": target})]
