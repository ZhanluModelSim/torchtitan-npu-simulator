# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import logging

import pytest
import torch
from _support.testing_utils import _SizeOnlyMesh
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy
from torchao_npu import ParamSwapConfig
from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
from torchao_npu.quantization.transform import _PARAM_SWAP_QUANTIZE_CONFIG_HANDLER
from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor
from torchao_npu.quantized_tensors.mx_tensor import MXTensor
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
    "rows, cols, dtype",
    [(64, 128, "fp8"), (128, 32, "fp8"), (128, 96, "fp8"), (127, 128, "fp8"), (128, 96, "mxfp4")],
    ids=["short_rows", "short_cols", "cols_not_block_aligned", "aligned_first_rank_short_last_rank", "mxfp4_cols"],
)
def test_prequantize_misaligned_shards_gather_high_precision_on_both_ranks(rows, cols, dtype):
    """Simulate Shard(0) copy-out: even the 64-row rank must fall back if its peer has 63 rows."""
    full = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols) / 37
    qat = MXQuantizeConfig(elem_dtype=torch.float4_e2m1fn_x2) if dtype == "mxfp4" else None
    config = BlockMXQuantizeConfig(fsdp_prequantize=True, fsdp_prequantize_dtype=dtype, mxfp4_fake_quantize_config=qat)
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    wrappers = [
        BlockMXTrainingWeightWrapperTensor(shard, weight_config=config, activation_config=MXQuantizeConfig())
        for shard in full.chunk(2)
    ]

    results = [
        wrapper.fsdp_pre_all_gather(_SizeOnlyMesh(2), full.shape, full.stride(), nn.Module(), policy)
        for wrapper in wrappers
    ]

    for (payload, _), shard in zip(results, full.chunk(2), strict=True):
        (data,) = payload
        assert data.dtype is torch.bfloat16
        assert data.shape == ((rows + 1) // 2, cols)
        shard_rows = len(shard)
        assert torch.equal(data[:shard_rows], shard.bfloat16())
        if shard_rows < len(data):
            assert torch.count_nonzero(data[shard_rows:]) == 0

    gathered = torch.cat([payload[0] for payload, _ in results])
    for wrapper, (_, metadata) in zip(wrappers, results, strict=True):
        output, inner = wrapper.fsdp_post_all_gather((gathered,), metadata, torch.bfloat16)
        assert type(output._data) is torch.Tensor
        assert output._data.dtype is torch.bfloat16
        assert torch.equal(output._data, full.bfloat16())
        assert output.weight_config.mxfp4_fake_quantize_config == qat
        assert len(inner) == 1 and inner[0] is gathered
        updated = -gathered
        assert wrapper.fsdp_post_all_gather((updated,), metadata, torch.bfloat16, out=output) is None
        assert torch.equal(output._data, -full.bfloat16())
    assert config.fsdp_prequantize is True


def test_uneven_fp8_matrix_falls_back_even_when_all_chunks_are_aligned(caplog):
    full = torch.randn(16320, 128, dtype=torch.bfloat16)
    chunks = full.chunk(128)
    assert [len(chunk) for chunk in chunks] == [128] * 127 + [64]
    config = BlockMXQuantizeConfig(fsdp_prequantize=True)
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    module = nn.Module()
    payloads = []
    for chunk in chunks:
        wrapper = BlockMXTrainingWeightWrapperTensor(chunk, weight_config=config, activation_config=MXQuantizeConfig())
        (data,), metadata = wrapper.fsdp_pre_all_gather(_SizeOnlyMesh(128), full.shape, full.stride(), module, policy)
        assert data.dtype == torch.bfloat16 and data.shape == (128, 128)
        assert metadata["_fsdp_prequantize_fallback"] is True
        assert metadata["_uneven_logical_dim0"] == 16320
        payloads.append(data)

    output, _ = wrapper.fsdp_post_all_gather((torch.cat(payloads),), metadata, torch.bfloat16)
    assert torch.equal(output._data, full)
    warnings = [r.getMessage() for r in caplog.records if r.name == BlockMXTrainingWeightWrapperTensor.__module__]
    assert len(warnings) == 1 and "uneven dim-0" in warnings[0] and "scale2" in warnings[0]


def test_fp8_prequantize_fallback_warns_once_per_module(caplog):
    module = nn.Module()
    full = torch.ones(64, 256)
    wrapper = BlockMXTrainingWeightWrapperTensor(
        full[:32],
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=True),
        activation_config=MXQuantizeConfig(),
    )
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    logger_name = BlockMXTrainingWeightWrapperTensor.__module__

    with caplog.at_level(logging.WARNING, logger=logger_name):
        for _ in range(3):
            wrapper.fsdp_pre_all_gather(_SizeOnlyMesh(2), full.shape, full.stride(), module, policy)

    (warning,) = [record for record in caplog.records if record.name == logger_name]
    assert warning.levelno == logging.WARNING
    assert "fp8" in warning.getMessage().lower()
    assert "64" in warning.getMessage()


def test_prequantize_size_one_mesh_returns_an_empty_payload():
    """A size-1 mesh runs no collective; the empty payload keeps FSDP's buffer at zero bytes."""
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.empty(32, 32, dtype=torch.bfloat16, device="meta"),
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
    assert payload[0].numel() == 0, "the payload must be empty so FSDP allocates no gather buffer"
    assert payload[0].dtype is torch.bfloat16


@pytest.mark.parametrize(("mesh_size", "expected"), [(1, True), (2, False)], ids=("singleton", "distributed"))
def test_singleton_payload_capability_matches_mesh_size(mesh_size, expected):
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.empty(32, 32, dtype=torch.bfloat16, device="meta"),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=True),
        activation_config=MXQuantizeConfig(),
    )

    assert wrapper.fsdp_singleton_payload_is_empty(_SizeOnlyMesh(mesh_size)) is expected


@pytest.mark.parametrize("master_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_disabled_prequantize_size_one_mesh_skips_the_gather_buffer(master_dtype):
    """A size-1 mesh skips the buffer even without ``fsdp_prequantize``.

    The high-precision weight is rebuilt without casting to ``param_dtype``: the matmul
    quantizes it anyway, so a cast would only add a full-size copy.
    """
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.empty(32, 32, dtype=master_dtype, device="meta"),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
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
    assert payload[0].numel() == 0, "the payload must be empty so FSDP allocates no gather buffer"
    assert payload[0].dtype is torch.bfloat16

    output, inner = wrapper.fsdp_post_all_gather(payload, metadata, torch.bfloat16)

    assert isinstance(output, BlockMXTrainingWeightWrapperTensor)
    assert not isinstance(output._data, (BlockMXTensor, MXTensor)), "no quantization is expected"
    assert output._data.shape == wrapper.shape
    assert output._data.dtype is master_dtype, "the high-precision weight keeps the master dtype at size 1"
    assert output._data is wrapper._data, "the sharded weight backs the unsharded one"
    assert len(inner) == 1 and inner[0] is payload[0], "FSDP keeps the empty payload for an aliased shard"


def test_cpu_resident_size_one_post_gather_uses_payload_device():
    weight = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32)
    wrapper = BlockMXTrainingWeightWrapperTensor(
        weight,
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )
    device_copy = wrapper.to(device="meta", non_blocking=True)

    payload, metadata = device_copy.fsdp_pre_all_gather(
        _SizeOnlyMesh(1),
        wrapper.shape,
        wrapper.stride(),
        None,
        MixedPrecisionPolicy(param_dtype=torch.bfloat16),
    )

    (empty_payload,) = payload
    assert empty_payload.device.type == "meta"
    assert empty_payload.numel() == 0

    output, inner = wrapper.fsdp_post_all_gather(payload, metadata, torch.bfloat16)
    assert isinstance(output, BlockMXTrainingWeightWrapperTensor)
    assert output._data.device.type == "meta"
    assert output._data.shape == weight.shape
    assert len(inner) == 1 and inner[0] is output._data


def test_disabled_prequantize_size_one_reuses_out_storage_on_later_steps():
    """Step 1+ copies into the existing ``out._data`` instead of replacing it."""
    source = BlockMXTrainingWeightWrapperTensor(
        torch.zeros(32, 32, dtype=torch.float32),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )
    payload = (torch.empty(0, dtype=torch.float32),)
    first, inner = source.fsdp_post_all_gather(payload, (), torch.bfloat16)
    assert len(inner) == 1 and inner[0] is payload[0]
    managed = first._data
    assert managed is source._data

    out = BlockMXTrainingWeightWrapperTensor(
        managed,
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )
    updated_source = BlockMXTrainingWeightWrapperTensor(
        torch.ones(32, 32, dtype=torch.float32),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )

    assert updated_source.fsdp_post_all_gather(payload, (), torch.bfloat16, out=out) is None
    assert out._data is managed, "the existing storage must be reused, not replaced"
    assert torch.equal(out._data, updated_source._data)


def test_disabled_prequantize_size_one_alias_step_keeps_version():
    """A no-offload size-1 shard aliases ``out``; copying it into itself must be skipped."""
    source = BlockMXTrainingWeightWrapperTensor(
        torch.zeros(32, 32, dtype=torch.float32),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )
    payload = (torch.empty(0, dtype=torch.float32),)
    out, inner = source.fsdp_post_all_gather(payload, (), torch.bfloat16)
    assert out._data is source._data
    assert len(inner) == 1 and inner[0] is payload[0]

    version = source._data._version
    assert source.fsdp_post_all_gather(payload, (), torch.bfloat16, out=out) is None
    assert source._data._version == version, "copy_(self) must not bump the autograd version"


def test_prequantize_disabled_falls_back_to_hp_payload():
    """With the flag off, the base hook gathers the shard cast to ``param_dtype``."""
    weight = torch.randn(32, 32, dtype=torch.float32)
    wrapper = BlockMXTrainingWeightWrapperTensor(
        weight,
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )

    payload, metadata = wrapper.fsdp_pre_all_gather(
        _SizeOnlyMesh(2),
        torch.Size((64, 32)),
        wrapper.stride(),
        None,
        MixedPrecisionPolicy(param_dtype=torch.bfloat16),
    )

    assert metadata == ()
    assert len(payload) == 1
    (data,) = payload
    assert data.dtype is torch.bfloat16
    assert data.shape == weight.shape
    assert torch.equal(data, weight.to(torch.bfloat16))


@pytest.mark.parametrize(
    "local_shape, outer_size, world_size",
    [
        # Uneven: the padded rank (1 of 3 rows over 2 ranks) pads to the largest chunk.
        (torch.Size([1, 8, 16]), torch.Size([3, 8, 16]), 2),
        # Uneven: rank 0 already holds the largest chunk, left untouched.
        (torch.Size([2, 8, 16]), torch.Size([3, 8, 16]), 2),
    ],
)
def test_disabled_prequantize_falls_back_to_padded_hp_payload(local_shape, outer_size, world_size):
    """The high-precision fallback pads an uneven dim-0 shard like the base hook."""
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.randn(local_shape),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )

    payload, metadata = wrapper.fsdp_pre_all_gather(
        _SizeOnlyMesh(world_size),
        outer_size,
        wrapper.stride(),
        None,
        MixedPrecisionPolicy(param_dtype=torch.bfloat16),
    )

    (data,) = payload
    expected_metadata = {"_uneven_logical_dim0": outer_size[0]} if outer_size[0] % world_size else ()
    assert metadata == expected_metadata
    local_dim0 = local_shape[0]
    padded_dim0 = -(-outer_size[0] // world_size)
    assert data.shape == (padded_dim0, *local_shape[1:])
    assert torch.equal(data[:local_dim0], wrapper._data.to(torch.bfloat16))
    if local_dim0 < padded_dim0:
        assert torch.count_nonzero(data[local_dim0:]) == 0


def test_disabled_prequantize_multi_rank_post_rebuilds_from_the_payload():
    """With the flag off, the gathered HP payload is rebound into the wrapper, not copied."""
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.randn(32, 32, dtype=torch.bfloat16),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )
    gathered = torch.randn(32, 32, dtype=torch.bfloat16)
    payload = (gathered,)

    output, inner = wrapper.fsdp_post_all_gather(payload, (), torch.bfloat16)

    assert isinstance(output, BlockMXTrainingWeightWrapperTensor)
    assert not isinstance(output._data, (BlockMXTensor, MXTensor)), "no quantization is expected"
    assert output._data.dtype is torch.bfloat16
    assert output._data.data_ptr() == gathered.data_ptr(), "the unsharded weight should alias the gathered payload"
    assert inner is payload

    out = BlockMXTrainingWeightWrapperTensor(
        torch.randn(32, 32, dtype=torch.bfloat16),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )

    assert wrapper.fsdp_post_all_gather(payload, (), torch.bfloat16, out=out) is None
    assert out._data.data_ptr() == gathered.data_ptr(), "the step-1+ path should rebind ``_data`` to the payload"
    assert out.weight_config is wrapper.weight_config
    assert out.activation_config is wrapper.activation_config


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


def test_hp_post_all_gather_rejects_gathered_dtype_mismatch():
    source = BlockMXTrainingWeightWrapperTensor(
        torch.randn(2, 2, 4, dtype=torch.float32),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )
    out = BlockMXTrainingWeightWrapperTensor(
        torch.randn(2, 2, 4, dtype=torch.float32),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )

    with pytest.raises(AssertionError, match="param_dtype"):
        source.fsdp_post_all_gather((torch.zeros(2, 2, 4, dtype=torch.bfloat16),), {}, torch.float32, out=out)


def test_hp_post_all_gather_singleton_batch_marker_allows_master_dtype():
    source = BlockMXTrainingWeightWrapperTensor(
        torch.randn(2, 2, 4, dtype=torch.float32),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )
    payload = torch.randn(2, 2, 4, dtype=torch.float32)

    output, _ = source.fsdp_post_all_gather((payload,), {"_singleton_batch_full_weight": True}, torch.bfloat16)

    assert output._data.dtype is torch.float32

    payload2 = payload + 1
    assert (
        source.fsdp_post_all_gather((payload2,), {"_singleton_batch_full_weight": True}, torch.bfloat16, out=output)
        is None
    )
    assert output._data.dtype is torch.float32
    assert torch.equal(output._data, payload2)


def test_hp_post_all_gather_trims_to_stashed_logical_dim0_not_out_size():
    # ``out`` is the outer EP DTensor: its dim-0 is the global expert count, larger
    # than the gathered buffer's EP-local padded dim-0. Narrowing to ``out.size(0)``
    # would exceed the buffer; the fix trims to the EP-local dim-0 stashed by pre.
    gathered = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 2, 4)
    out = BlockMXTrainingWeightWrapperTensor(
        torch.randn(6, 2, 4, dtype=torch.float32),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )
    source = BlockMXTrainingWeightWrapperTensor(
        torch.randn(2, 2, 4, dtype=torch.float32),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )

    assert source.fsdp_post_all_gather((gathered,), {"_uneven_logical_dim0": 3}, torch.float32, out=out) is None
    assert out._data.shape == (3, 2, 4)
    assert torch.equal(out._data, gathered[:3])


@pytest.mark.parametrize("experts", [3, 4], ids=["uneven", "even"])
def test_hp_post_all_gather_reused_out_preserves_logical_experts(experts):
    # FSDP retains the padded payload on step 0, then hands post-gather a
    # logical-size wrapper on subsequent steps. Padding must stay out of _data.
    logical = torch.arange(experts * 8, dtype=torch.float32).reshape(experts, 2, 4)
    padded = torch.cat((logical, torch.zeros(4 - experts, 2, 4)))
    source = BlockMXTrainingWeightWrapperTensor(
        logical[:2],
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )

    metadata = {"_uneven_logical_dim0": experts} if experts < 4 else ()
    initial, buffers = source.fsdp_post_all_gather((padded,), metadata, torch.float32)

    assert initial.shape == logical.shape
    assert buffers[0] is padded
    out = torch.as_strided(initial, logical.shape, logical.stride())
    for step in (1, 2):
        gathered = padded + step
        source.fsdp_post_all_gather((gathered,), metadata, torch.float32, out=out)
        assert out.shape == out._data.shape == logical.shape
        assert torch.equal(out._data, logical + step)
        assert out._data.untyped_storage().data_ptr() == gathered.untyped_storage().data_ptr()


def test_hp_post_all_gather_size_one_mesh_with_outer_out():
    # E-FSDP=1 + EP: 0-byte payload, rebuild from the local weight; out mimics the
    # outer EP DTensor, whose global dim-0 made an ``out.size(0)`` trim overflow.
    logical = torch.arange(6 * 8, dtype=torch.float32).reshape(6, 2, 4)
    source = BlockMXTrainingWeightWrapperTensor(
        logical,
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )
    out = BlockMXTrainingWeightWrapperTensor(
        torch.randn(24, 2, 4, dtype=torch.float32),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=False),
        activation_config=MXQuantizeConfig(),
    )

    payload = (torch.empty(0, dtype=torch.float32),)
    assert source.fsdp_post_all_gather(payload, (), torch.float32, out=out) is None
    assert out._data.shape == logical.shape
    assert torch.equal(out._data, logical)
