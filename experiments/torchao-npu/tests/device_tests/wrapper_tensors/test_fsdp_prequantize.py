# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Two-rank HCCL checks for Block FP8 fallback and BF16 unshard reuse."""

from datetime import timedelta
from math import prod

import pytest
import torch
import torch.distributed as dist


def _check_fsdp_fallback(rank, init_method):
    import torch_npu
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor import Shard
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
    from torchao_npu.quantized_tensors.base_quantized_tensor import BaseQuantizedTensor
    from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor

    class WeightProbe(torch.nn.Module):
        def __init__(self, master, prequantize):
            super().__init__()
            self.weight = torch.nn.Parameter(
                BlockMXTrainingWeightWrapperTensor(
                    master.clone(),
                    weight_config=BlockMXQuantizeConfig(fsdp_prequantize=prequantize),
                    activation_config=MXQuantizeConfig(),
                )
            )

        def forward(self):
            # Inspect the unsharded operand before matmul can quantize it again.
            assert isinstance(self.weight, BlockMXTrainingWeightWrapperTensor)
            assert not isinstance(self.weight._data, BaseQuantizedTensor)
            return self.weight._data.clone()

    torch_npu.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        mesh = init_device_mesh("npu", (2,))
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
        # Only rank 0 is aligned for the matrix. Both stacked layouts have
        # aligned matrix rows but cannot reassemble a multi-component payload.
        cases = (
            ((127, 128), 0, (64 - rank, 128)),
            ((2, 128, 128), 1, (2, 64, 128)),
            ((2, 2, 128, 128), 2, (2, 2, 64, 128)),
        )
        with torch.no_grad():
            for shape, dim, local_shape in cases:
                master = (torch.arange(prod(shape), dtype=torch.float32).reshape(shape) % 251).to("npu")
                for prequantize in (False, True):
                    probe = WeightProbe(master, prequantize)
                    fully_shard(
                        probe,
                        mesh=mesh,
                        mp_policy=policy,
                        reshard_after_forward=True,
                        shard_placement_fn=lambda param, axis=dim: Shard(axis),
                    )
                    assert probe.weight.to_local().shape == local_shape
                    assert probe.weight.to_local().weight_config.fsdp_prequantize is prequantize
                    for offset in (0, 1):
                        if offset:
                            # Lazy init may re-pad and replace the original local shard.
                            probe.weight.to_local()._data.add_(offset)
                        gathered = probe()
                        assert gathered.dtype is torch.bfloat16
                        assert torch.equal(gathered, (master + offset).bfloat16()), (rank, shape, prequantize, offset)
                        assert probe.weight.to_local().shape == local_shape
    finally:
        dist.destroy_process_group()


def test_fsdp_prequantize_fallback_keeps_both_ranks_in_high_precision(tmp_path):
    """Uneven or non-leading shards must gather BF16 on both the initial and subsequent unshard."""
    if torch.npu.device_count() < 2:
        pytest.skip("requires two visible Ascend NPUs and HCCL")
    torch.multiprocessing.spawn(_check_fsdp_fallback, args=((tmp_path / "store").as_uri(),), nprocs=2)
