# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-NPU regression for skipped torch_remat outputs during backward."""

import pytest
import torch
import torch_remat as remat
import torch_remat._placeholder as placeholder


@pytest.fixture(scope="module")
def replay_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    import torchtitan_npu  # noqa: F401

    return torch.device("npu", torch.npu.current_device())


@pytest.mark.smoke
def test_saved_region_replays_with_a_storage_free_npu_view(replay_device):
    placeholders = []

    @remat.checkpoint()
    def block(x):
        # Neither addition needs its input for backward. Only the square
        # needs a real input during replay, so the first sum can be skipped.
        y = remat.region(lambda t: t + 1, "first", recompute=False)(x)
        view = y.transpose(0, 1)
        if remat.is_placeholder(view):
            placeholders.append(view)
        z = remat.region(lambda t: t + 1, "second", recompute=False)(view)
        return remat.region(torch.square, "square", recompute=True)(z)

    x = torch.ones(2, 3, dtype=torch.float32, device=replay_device, requires_grad=True)
    block(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 6.0))

    (view,) = placeholders
    assert view.device == x.device and view.dtype == x.dtype
    assert view.shape == (3, 2) and view.stride() == (1, 3)
    assert view.untyped_storage().nbytes() == x.nbytes
    with pytest.raises(RuntimeError, match=r"first.*placeholder"):
        view.untyped_storage().data_ptr()


@pytest.mark.smoke
def test_npu_placeholder_and_view_do_not_increase_peak_allocation(replay_device):
    shape = (4096, 4096)
    nbytes = shape[0] * shape[1] * torch.float32.itemsize
    meta = placeholder._TensorMetadata(shape, (shape[1], 1), torch.float32, replay_device, nbytes)
    placeholder._make_placeholder_tensor(meta, "warmup").transpose(0, 1)
    torch.npu.synchronize(replay_device)
    baseline = torch.npu.memory_allocated(replay_device)
    torch.npu.reset_peak_memory_stats(replay_device)

    skipped = placeholder._make_placeholder_tensor(meta, "skipped")
    view = skipped.transpose(0, 1)
    torch.npu.synchronize(replay_device)

    assert torch.npu.max_memory_allocated(replay_device) == baseline
    assert view.device == replay_device
    assert view.untyped_storage().nbytes() == nbytes
    assert remat.is_placeholder(view)
