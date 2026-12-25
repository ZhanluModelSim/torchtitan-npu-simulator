# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import pytest
import torch
from _support.testing_utils import _SizeOnlyMesh
from torch import nn
from torch.distributed._tensor import DTensor, Shard
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torchao_npu import ParamSwapConfig
from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
from torchao_npu.quantization.transform import _PARAM_SWAP_QUANTIZE_CONFIG_HANDLER
from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor


def test_block_mx_handler_wraps_parameter_and_preserves_requires_grad():
    parameter = nn.Parameter(torch.randn(2, 4), requires_grad=True)
    config = ParamSwapConfig(
        weight_config=BlockMXQuantizeConfig(),
        activation_config=MXQuantizeConfig(),
    )
    handler = _PARAM_SWAP_QUANTIZE_CONFIG_HANDLER[BlockMXQuantizeConfig]

    result = handler(nn.Linear(4, 2), "weight", parameter, (config,))

    assert isinstance(result.data, BlockMXTrainingWeightWrapperTensor)
    assert result.data.weight_config is config.weight_config
    assert result.data.activation_config is config.activation_config
    assert result.requires_grad


@pytest.mark.parametrize(
    "shape",
    [(32, 128), (64, 32), (64, 96)],
    ids=["short_rows", "short_cols", "cols_not_block_aligned"],
)
def test_fp8_prequantize_rejects_misaligned_shards(shape):
    """A shard whose trailing dims are not 64-aligned would be padded mid-gather."""
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.randn(shape),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=True),
        activation_config=MXQuantizeConfig(),
    )

    with pytest.raises(RuntimeError, match="Cannot quantize sharded weight before FSDP"):
        wrapper.fsdp_pre_all_gather(
            _SizeOnlyMesh(2),
            wrapper.shape,
            wrapper.stride(),
            None,
            MixedPrecisionPolicy(param_dtype=torch.bfloat16),
        )


def test_prequantize_falls_back_on_size_one_mesh():
    """A size-1 mesh has no collective: the HP shard is gathered even when enabled."""
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.randn(32, 32, dtype=torch.bfloat16),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=True),
        activation_config=MXQuantizeConfig(),
    )

    payload, metadata = wrapper.fsdp_pre_all_gather(
        _SizeOnlyMesh(1),
        wrapper.shape,
        wrapper.stride(),
        None,
        MixedPrecisionPolicy(param_dtype=torch.bfloat16),
    )

    assert metadata == ()
    assert len(payload) == 1
    assert payload[0].dtype is torch.bfloat16
    assert payload[0].data_ptr() == wrapper._data.data_ptr()


def test_prequantize_disabled_falls_back_to_hp_payload():
    """With the flag off, misaligned shards are gathered in high precision."""
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.randn(32, 32, dtype=torch.bfloat16),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )

    payload, metadata = wrapper.fsdp_pre_all_gather(
        _SizeOnlyMesh(2),
        wrapper.shape,
        wrapper.stride(),
        None,
        MixedPrecisionPolicy(param_dtype=torch.bfloat16),
    )

    assert metadata == ()
    assert len(payload) == 1
    assert payload[0].dtype is torch.bfloat16


def test_disabled_prequantize_falls_back_to_padded_hp_payload():
    """Uneven dim-0: base pads the HP payload; pre stashes the logical dim-0 for post."""
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.randn(1, 8, 16, dtype=torch.bfloat16),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )

    payload, metadata = wrapper.fsdp_pre_all_gather(
        _SizeOnlyMesh(2),
        torch.Size([3, 8, 16]),
        (128, 16, 1),
        None,
        MixedPrecisionPolicy(param_dtype=torch.bfloat16),
    )

    assert payload[0].shape == (2, 8, 16)
    assert metadata == {"_uneven_logical_dim0": 3}


@pytest.mark.parametrize("num_components", [0, 4], ids=["none", "too_many"])
def test_fsdp_post_all_gather_rejects_unsupported_payload_counts(num_components):
    """Only 1 (HP), 2 (MXFP4), and 3 (FP8) component payloads exist."""
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.randn(64, 128, dtype=torch.bfloat16),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=True),
        activation_config=MXQuantizeConfig(),
    )

    with pytest.raises(RuntimeError, match=r"`len\(all_gather_outputs\)` in \(1, 2, 3\)"):
        wrapper.fsdp_post_all_gather(tuple(torch.empty(0) for _ in range(num_components)), {}, torch.bfloat16)


def test_fsdp_post_all_gather_single_payload_requires_hp_dtype():
    """The 1-component fallback is only valid for a high-precision gathered shard."""
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.randn(64, 128, dtype=torch.bfloat16),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=True),
        activation_config=MXQuantizeConfig(),
    )

    with pytest.raises(AssertionError, match="expected to be in high precision"):
        wrapper.fsdp_post_all_gather((torch.empty(64, 128, dtype=torch.float8_e4m3fn),), (), torch.bfloat16)


@pytest.mark.parametrize("wrap_out", [False, True], ids=["bare", "dtensor"])
def test_hp_post_all_gather_non_dim0_shard_restores_out_shape(wrap_out, mock_distributed_env):
    """Non-dim-0 shard: the out-reuse hook must restore the dim-0-flattened gather view to the local logical shape.

    local (2,4,8), logical (2,16,8), Shard(1) over 4 ranks: the gather view is (8,4,8).
    """
    full = torch.arange(1, 1 + 2 * 16 * 8, dtype=torch.float32).reshape(2, 16, 8)
    local = full[:, 0:4, :].contiguous()
    wrapper = BlockMXTrainingWeightWrapperTensor(
        local,
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )
    mp = MixedPrecisionPolicy(param_dtype=torch.float32)

    _, metadata = wrapper.fsdp_pre_all_gather(_SizeOnlyMesh(4), full.shape, full.stride(), None, mp)
    assert metadata == ()  # dim 0 intact, no trim marker

    # Real FSDP2 gather layout for a Shard(1) param is full.reshape(8, 4, 8).
    gathered = full.reshape(8, 4, 8).contiguous()
    output, _ = wrapper.fsdp_post_all_gather((gathered,), metadata, torch.float32)
    out = torch.as_strided(output, full.shape, full.stride())
    if wrap_out:
        # Single-process UT runs at world size 1, so a DTensor's global shape
        # equals its local shape; the local-vs-global restore is exercised by
        # the multi-rank FSDP2 coverage instead.
        out = DTensor.from_local(out, DeviceMesh("cpu", torch.arange(1)), [Shard(0)])
    out_local = out._local_tensor if wrap_out else out

    gathered2 = (full + 1).reshape(8, 4, 8).contiguous()
    wrapper.fsdp_post_all_gather((gathered2,), metadata, torch.float32, out=out)
    assert out_local.shape == out_local._data.shape == full.shape
    assert torch.equal(out_local._data, full + 1)
    # The view restore is zero-copy: _data still aliases the gather buffer.
    assert out_local._data.data_ptr() == gathered2.data_ptr()
