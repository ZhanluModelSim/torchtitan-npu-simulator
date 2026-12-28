# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import logging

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
    "rows, cols, dtype",
    [(64, 128, "fp8"), (128, 32, "fp8"), (128, 96, "fp8"), (127, 128, "fp8"), (128, 96, "mxfp4")],
    ids=["short_rows", "short_cols", "cols_not_block_aligned", "aligned_first_rank_short_last_rank", "mxfp4_cols"],
)
def test_prequantize_misaligned_shards_gather_high_precision_on_both_ranks(rows, cols, dtype, caplog):
    """Even the 64-row shard must fall back if the other rank has 63 rows."""
    full = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols) / 37
    qat = MXQuantizeConfig(elem_dtype=torch.float4_e2m1fn_x2) if dtype == "mxfp4" else None
    config = BlockMXQuantizeConfig(fsdp_prequantize=True, fsdp_prequantize_dtype=dtype, mxfp4_fake_quantize_config=qat)
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    module = nn.Module()
    wrappers = [
        BlockMXTrainingWeightWrapperTensor(shard, weight_config=config, activation_config=MXQuantizeConfig())
        for shard in full.chunk(2)
    ]
    mesh = _SizeOnlyMesh(2)
    results = [wrapper.fsdp_pre_all_gather(mesh, full.shape, full.stride(), module, policy) for wrapper in wrappers]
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
        assert wrapper.fsdp_post_all_gather((-gathered,), metadata, torch.bfloat16, out=output) is None
        assert torch.equal(output._data, -full.bfloat16())
    assert config.fsdp_prequantize is True
    (warning,) = [record for record in caplog.records if record.name == BlockMXTrainingWeightWrapperTensor.__module__]
    assert warning.levelno == logging.WARNING
    assert dtype in warning.getMessage().lower()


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


def _misaligned_fallback_pre_gather(name, seen):
    """Pre-gather one misaligned FP8 shard through a module with trainer-bound diagnostics."""
    module = nn.Module()
    module._fsdp_prequantize_diagnostics = (name, seen)
    wrapper = BlockMXTrainingWeightWrapperTensor(
        torch.randn(32, 128),
        weight_config=BlockMXQuantizeConfig(fsdp_prequantize=True),
        activation_config=MXQuantizeConfig(),
    )
    return wrapper.fsdp_pre_all_gather(
        _SizeOnlyMesh(2),
        torch.Size((64, 128)),
        (128, 1),
        module,
        MixedPrecisionPolicy(param_dtype=torch.bfloat16),
    )


def test_bound_diagnostics_warn_once_for_equivalent_layers(caplog):
    """Equivalent layers share one registry, so one logical module warns once."""
    logger_name = BlockMXTrainingWeightWrapperTensor.__module__
    seen = set()

    with caplog.at_level(logging.WARNING, logger=logger_name):
        for _ in range(2):
            _, metadata = _misaligned_fallback_pre_gather("layers.*.attention.wq_a", seen)
            assert metadata["_fsdp_prequantize_fallback"] is True

    warnings = [record.getMessage() for record in caplog.records if record.name == logger_name]
    assert len(warnings) == 1
    assert "module=layers.*.attention.wq_a" in warnings[0]
    assert len(seen) == 1


def test_bound_diagnostics_warn_once_per_logical_module(caplog):
    """Distinct logical names keep separate entries instead of hiding each other."""
    logger_name = BlockMXTrainingWeightWrapperTensor.__module__
    seen = set()

    with caplog.at_level(logging.WARNING, logger=logger_name):
        for name in ("layers.*.attention.wq_a", "layers.*.attention.wo_a"):
            _misaligned_fallback_pre_gather(name, seen)

    warnings = [record.getMessage() for record in caplog.records if record.name == logger_name]
    assert len(warnings) == 2
    assert "module=layers.*.attention.wq_a" in warnings[0]
    assert "module=layers.*.attention.wo_a" in warnings[1]
    assert len(seen) == 2


def test_bound_diagnostics_without_reporter_stay_silent(caplog):
    """A stage that does not report still falls back, without emitting a warning."""
    logger_name = BlockMXTrainingWeightWrapperTensor.__module__

    with caplog.at_level(logging.WARNING, logger=logger_name):
        _, metadata = _misaligned_fallback_pre_gather("layers.*.attention.wq_a", None)

    assert metadata["_fsdp_prequantize_fallback"] is True
    assert [record for record in caplog.records if record.name == logger_name] == []


@pytest.mark.parametrize("experts", [1, 5])
def test_prequantize_empty_expert_rank_falls_back_for_whole_group(experts):
    """Even a rank holding every expert must trim padding from empty peers."""
    full = torch.randn(experts, 64, 64, dtype=torch.bfloat16)
    config = BlockMXQuantizeConfig(fsdp_prequantize=True)
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    module = nn.Module()
    payloads = []
    probes = []
    chunks = full.chunk(4)
    for shard in (*chunks, *([full[:0]] * (4 - len(chunks)))):
        wrapper = BlockMXTrainingWeightWrapperTensor(shard, weight_config=config, activation_config=MXQuantizeConfig())
        (data,), metadata = wrapper.fsdp_pre_all_gather(_SizeOnlyMesh(4), full.shape, full.stride(), module, policy)
        assert data.dtype is torch.bfloat16 and data.shape == (len(chunks[0]), 64, 64)
        assert metadata["_uneven_logical_dim0"] == experts
        payloads.append(data)
        probes.append((wrapper, metadata))
    assert len(payloads) == 4 and torch.count_nonzero(payloads[-1]) == 0
    output, _ = wrapper.fsdp_post_all_gather((torch.cat(payloads),), metadata, torch.bfloat16)
    assert torch.equal(output._data, full)

    # Step 1+: FSDP reuses a pre-allocated unsharded param of the logical shape.
    # The rank holding every row must still trim its peers' padding; without the
    # marker the gather view cannot be reshaped to that shape.
    gathered = torch.cat(payloads)
    first, first_metadata = probes[0]
    unsharded = BlockMXTrainingWeightWrapperTensor(
        torch.empty_like(full), weight_config=config, activation_config=MXQuantizeConfig()
    )
    assert first.fsdp_post_all_gather((gathered,), first_metadata, torch.bfloat16, out=unsharded) is None
    assert unsharded._data.shape == full.shape
    assert torch.equal(unsharded._data, full)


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
        torch.Size((64, 32)),
        wrapper.stride(),
        None,
        MixedPrecisionPolicy(param_dtype=torch.bfloat16),
    )

    assert metadata == {"_uneven_logical_dim0": 64}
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


@pytest.mark.parametrize("shape", [(2, 128, 64), (4, 2, 128, 64)], ids=["shard1", "shard2"])
@pytest.mark.parametrize("dtype", ["fp8", "mxfp4"])
def test_aligned_non_dim0_prequantize_falls_back_and_restores_view(shape, dtype):
    """The 64-row matrix shards are aligned but cannot use multi-component copy-out."""
    full = torch.randn(shape)
    qat = MXQuantizeConfig(elem_dtype=torch.float4_e2m1fn_x2) if dtype == "mxfp4" else None
    config = BlockMXQuantizeConfig(fsdp_prequantize=True, fsdp_prequantize_dtype=dtype, mxfp4_fake_quantize_config=qat)
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    for shard in full.chunk(2, dim=-2):
        wrapper = BlockMXTrainingWeightWrapperTensor(
            shard.contiguous(), weight_config=config, activation_config=MXQuantizeConfig()
        )
        (data,), metadata = wrapper.fsdp_pre_all_gather(
            _SizeOnlyMesh(2), full.shape, full.stride(), nn.Module(), policy
        )
        assert data.dtype is torch.bfloat16 and torch.equal(data, shard.bfloat16())
        assert "_uneven_logical_dim0" not in metadata
        gathered = full.bfloat16().view(-1, *shard.shape[1:])
        initial, _ = wrapper.fsdp_post_all_gather((gathered,), metadata, torch.bfloat16)
        out = torch.as_strided(initial, full.shape, full.stride())
        assert torch.equal(out._data, full.bfloat16())
        updated = -gathered
        wrapper.fsdp_post_all_gather((updated,), metadata, torch.bfloat16, out=out)
        assert torch.equal(out._data, -full.bfloat16())
        assert out._data.data_ptr() == updated.data_ptr()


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
