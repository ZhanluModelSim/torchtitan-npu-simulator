# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The fused RMSNorm keeps its unit-scale buffer device-resident."""

import pytest
import torch
import torch_npu

from torchtitan_npu.override.common.rms_norm import AscRMSNorm

requires_npu = pytest.mark.skipif(
    not torch_npu.npu.is_available(), reason="NPU not available"
)


@requires_npu
def test_unit_scale_buffer_lives_on_compute_device() -> None:
    norm = AscRMSNorm.Config(normalized_shape=(128,), elementwise_affine=False).build()
    norm.init_states()
    # The scale is a non-persistent buffer, so FSDP never manages it: under
    # CPU-offload construction it would stay on the host and fail the fused
    # operator's device check.
    assert norm.weight.device.type == "npu"
    assert torch.all(norm.weight == 1)


@requires_npu
def test_unit_scale_buffer_migrates_with_a_device_object(monkeypatch) -> None:
    # ``current_device()`` is a bare index. Handing it straight to ``Tensor.to``
    # only resolves through PyTorch's implicit integer -> accelerator mapping
    # (a CUDA index on upstream), and the ``!=`` guard against it never
    # short-circuits. The migration target has to be a ``torch.device``.
    real_to = torch.Tensor.to
    targets: list[object] = []

    def recording_to(self, *args, **kwargs):
        targets.extend(args)
        if "device" in kwargs:
            targets.append(kwargs["device"])
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", recording_to)
    norm = AscRMSNorm.Config(normalized_shape=(128,), elementwise_affine=False).build()
    norm.init_states()
    device = torch.device("npu", torch_npu.npu.current_device())
    assert norm.weight.device == device
    # The host buffer is migrated through ``to`` with the device object itself:
    # the count assertion keeps an empty ``targets`` from passing vacuously.
    copies = len(targets)
    assert copies >= 1
    assert all(isinstance(target, torch.device) for target in targets)
    assert all(target == device for target in targets)

    # Already device-resident: the guard skips the copy instead of redoing it.
    weight = norm.weight
    norm.init_states()
    assert norm.weight is weight
    assert len(targets) == copies


@requires_npu
def test_unit_scale_buffer_lands_on_the_current_device() -> None:
    count = torch_npu.npu.device_count()
    if count < 2:
        pytest.skip("needs two visible NPUs")
    index = count - 1
    previous = torch_npu.npu.current_device()
    torch_npu.npu.set_device(index)
    try:
        norm = AscRMSNorm.Config(normalized_shape=(128,), elementwise_affine=False).build()
        norm.init_states()
        assert norm.weight.device == torch.device("npu", index)
        x = torch.randn(2, 128, dtype=torch.bfloat16).npu(index)
        assert norm(x).device == x.device
    finally:
        torch_npu.npu.set_device(previous)
