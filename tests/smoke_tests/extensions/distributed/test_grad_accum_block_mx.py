# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
pytest.importorskip("torchao_npu")

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(not torch_npu.npu.is_available(), reason="Ascend NPU is required"),
]


class _SingletonMesh:
    def size(self) -> int:
        return 1


class _Allocator:
    @staticmethod
    def allocate(shape, *, dtype, device):
        return torch.empty(shape, dtype=dtype, device=device)


@pytest.mark.parametrize("prequantize", [True, False], ids=["prequantize-fp8", "runtime-quantize"])
def test_singleton_batched_h2d_preserves_fp32_master_dtype(prequantize):
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
    from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor
    from torchao_npu.quantized_tensors.mx_tensor import MXTensor
    from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor

    from torchtitan_npu.extensions.distributed import grad_accum

    torch_npu.npu.set_device(0)
    weight = ((torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64) % 31) - 15).div_(8.0).pin_memory()
    config = BlockMXQuantizeConfig(fsdp_prequantize=prequantize)
    wrapper = BlockMXTrainingWeightWrapperTensor(
        weight,
        weight_config=config,
        activation_config=MXQuantizeConfig(),
    )
    extensions_data = SimpleNamespace(all_gather_input_sizes=[], all_gather_metadata=None)
    fsdp_param = SimpleNamespace(
        offload_to_cpu=True,
        _sharded_local_tensor=wrapper,
        _sharded_param_data=weight,
        padded_sharded_param_size=wrapper.shape,
        param_dtype=torch.bfloat16,
        sharded_state=grad_accum.ShardedState.SHARDED,
        mesh_info=SimpleNamespace(mesh=_SingletonMesh()),
        _extensions_data=extensions_data,
    )

    plan = grad_accum._collect_cpu_ag_inputs([fsdp_param])

    assert plan is not None, "the size-1 empty-payload wrapper should use batched H2D"
    assert plan.destination_dtypes == [torch.float32]
    assert extensions_data.all_gather_input_sizes == [wrapper.shape]
    assert extensions_data.all_gather_metadata == {"_singleton_batch_full_weight": True}

    output, local_input = grad_accum._allocate_and_stage_all_gather_input(
        plan,
        _Allocator(),
        torch.device("npu"),
        world_size=1,
        rank=0,
        copy_in_stream=torch_npu.npu.current_stream(),
    )
    torch_npu.npu.synchronize()

    assert local_input.dtype is torch.float32
    assert torch.equal(local_input.cpu(), weight.reshape(-1))

    rebuilt, _ = wrapper.fsdp_post_all_gather(
        (output.view(wrapper.shape),), extensions_data.all_gather_metadata, torch.bfloat16
    )

    if prequantize:
        assert isinstance(rebuilt._data, BlockMXTensor)
        reference = BlockMXTensor.from_hp(weight.to("npu"), config, axis=-1, act_quant_config=MXQuantizeConfig())
        assert torch.equal(rebuilt._data.qdata.view(torch.uint8), reference.qdata.view(torch.uint8))
        assert torch.equal(rebuilt._data.scale1.view(torch.uint8), reference.scale1.view(torch.uint8))
        assert torch.equal(rebuilt._data.scale2.view(torch.uint8), reference.scale2.view(torch.uint8))
    else:
        assert not isinstance(rebuilt._data, (BlockMXTensor, MXTensor))
        assert rebuilt._data.dtype is torch.float32
        assert rebuilt._data.device.type == "npu"
        assert torch.equal(rebuilt._data.cpu(), weight)


@pytest.mark.parametrize("prequantize", [True, False], ids=["prequantize-fp8", "runtime-quantize"])
def test_singleton_batched_h2d_accepts_wrapper_sharded_param_data(prequantize):
    """The CPU-canonical shard of a wrapper parameter is itself a wrapper subclass."""
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
    from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor

    from torchtitan_npu.extensions.distributed import grad_accum

    weight = ((torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64) % 31) - 15).div_(8.0).pin_memory()
    config = BlockMXQuantizeConfig(fsdp_prequantize=prequantize)
    wrapper = BlockMXTrainingWeightWrapperTensor(
        weight,
        weight_config=config,
        activation_config=MXQuantizeConfig(),
    )
    source = wrapper.view(-1)
    assert isinstance(source, BlockMXTrainingWeightWrapperTensor)
    extensions_data = SimpleNamespace(all_gather_input_sizes=[], all_gather_metadata=None)
    fsdp_param = SimpleNamespace(
        offload_to_cpu=True,
        _sharded_local_tensor=wrapper,
        _sharded_param_data=source,
        padded_sharded_param_size=wrapper.shape,
        param_dtype=torch.bfloat16,
        sharded_state=grad_accum.ShardedState.SHARDED,
        mesh_info=SimpleNamespace(mesh=_SingletonMesh()),
        _extensions_data=extensions_data,
    )

    plan = grad_accum._collect_cpu_ag_inputs([fsdp_param])

    assert plan is not None, "a declared empty-payload wrapper shard should use batched H2D"
    assert plan.destination_dtypes == [torch.float32]
    _, local_input = grad_accum._allocate_and_stage_all_gather_input(
        plan,
        _Allocator(),
        torch.device("npu"),
        world_size=1,
        rank=0,
        copy_in_stream=torch_npu.npu.current_stream(),
    )
    torch_npu.npu.synchronize()
    assert torch.equal(local_input.cpu(), weight.reshape(-1))


@pytest.mark.parametrize("prequantize_dtype", ["fp8", "mxfp4"])
def test_nonempty_singleton_payload_returns_managed_storage_and_reuses_out(prequantize_dtype):
    """FSDP=1 batch copy-in feed a full HP shard into prequantize post-hook."""
    from torchao_npu.quantization.quant_configs import BlockMXQuantizeConfig, MXQuantizeConfig
    from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor
    from torchao_npu.quantized_tensors.mx_tensor import MXTensor
    from torchao_npu.wrapper_tensors.block_mx_wrapper_tensor import BlockMXTrainingWeightWrapperTensor

    torch_npu.npu.set_device(0)
    device = torch.device("npu")
    kwargs = {"fsdp_prequantize": True, "fsdp_prequantize_dtype": prequantize_dtype}
    if prequantize_dtype == "mxfp4":
        kwargs["mxfp4_fake_quantize_config"] = MXQuantizeConfig(elem_dtype=torch.float4_e2m1fn_x2)
    config = BlockMXQuantizeConfig(**kwargs)
    act_config = MXQuantizeConfig()
    hp = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
    source = BlockMXTrainingWeightWrapperTensor(hp, weight_config=config, activation_config=act_config)

    out, inner = source.fsdp_post_all_gather((hp,), (), torch.bfloat16)
    expected_type = MXTensor if prequantize_dtype == "mxfp4" else BlockMXTensor
    assert isinstance(out._data, expected_type)
    names, _ = out._data.__tensor_flatten__()
    expected_inner = tuple(getattr(out._data, name) for name in names)
    assert [id(t) for t in inner] == [id(t) for t in expected_inner], (
        "FSDP must be given the new quantized storage owners"
    )
    pointers = [t.data_ptr() for t in expected_inner]

    if prequantize_dtype == "mxfp4":
        reference = MXTensor.from_hp(hp, config.mxfp4_fake_quantize_config, axis=-1, act_quant_config=act_config)
    else:
        reference = BlockMXTensor.from_hp(hp, config, axis=-1, act_quant_config=act_config)

    def _comparable(tensor):
        if tensor.dtype is torch.float4_e2m1fn_x2 or tensor.element_size() == 1:
            return tensor.view(torch.uint8)
        return tensor

    for name in names:
        assert torch.equal(
            _comparable(getattr(out._data, name)),
            _comparable(getattr(reference, name)),
        )

    hp2 = hp + 1
    if prequantize_dtype == "mxfp4":
        reference2 = MXTensor.from_hp(hp2, config.mxfp4_fake_quantize_config, axis=-1, act_quant_config=act_config)
    else:
        reference2 = BlockMXTensor.from_hp(hp2, config, axis=-1, act_quant_config=act_config)

    result = source.fsdp_post_all_gather((hp2,), (), torch.bfloat16, out=out)
    assert result is None
    assert isinstance(out._data, expected_type)
    assert [getattr(out._data, name).data_ptr() for name in names] == pointers
    for name in names:
        assert torch.equal(
            _comparable(getattr(out._data, name)),
            _comparable(getattr(reference2, name)),
        )
