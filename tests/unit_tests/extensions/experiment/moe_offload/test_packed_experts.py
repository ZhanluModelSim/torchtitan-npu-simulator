# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import json
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.lora import get_lora_grouped_linear

from torchtitan_npu.extensions.experiment.moe_offload.packed_dequant import dequantize_packed_expert
from torchtitan_npu.extensions.experiment.moe_offload.packed_experts import packed_projection_class
from torchtitan_npu.models.deepseek_v4_1.packed_loading import load_packed_expert_state


@pytest.mark.parametrize("counts", [(0, 2, 0, 1, 0), (1, 0, 2, 1, 0), (0, 0, 0, 0, 0)])
def test_active_decode_preserves_bits_and_skips_empty_experts(monkeypatch, counts):
    monkeypatch.setenv("TORCHTITAN_NPU_PACKED_EXPERT_DECODER", "eager")
    packed = torch.arange(5 * 3 * 48).byte().reshape(5, 3, 48)
    scales = torch.arange(105, 150, dtype=torch.uint8).reshape(5, 3, 3)
    offsets = torch.tensor(counts).cumsum(0)
    active = torch.tensor(counts) > 0
    expected = dequantize_packed_expert(packed, scales)

    # A finite sentinel makes an accidental write visible even on an all-empty rank.
    empty = torch.empty

    def marked_empty(*args, **kwargs):
        return empty(*args, **kwargs).fill_(99)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", marked_empty)
        actual = dequantize_packed_expert(packed, scales, offsets=offsets, chunk_rows=4)
    torch.testing.assert_close(actual[active].view(torch.int16), expected[active].view(torch.int16), rtol=0, atol=0)
    assert (actual[~active] == 99).all()


@pytest.mark.parametrize("num_linears", [1, 2])
@pytest.mark.parametrize("counts", [(0, 2, 0, 1, 0), (1, 0, 0, 2, 1), (0, 0, 0, 0, 0)])
def test_packed_grouped_mm_matches_full_decode(monkeypatch, num_linears, counts):
    monkeypatch.setenv("TORCHTITAN_NPU_PACKED_EXPERT_DECODER", "eager")
    cls = packed_projection_class(GroupedLinear)
    with torch.device("meta"):
        module = cls.Config(group_size=len(counts), in_features=32, out_features=32, num_linears=num_linears).build()
    module.to_empty(device="cpu")
    module.weight.copy_(torch.arange(module.weight.numel()).reshape_as(module.weight))
    module.weight_scale.copy_(torch.arange(125, 130).view(-1, *([1] * (module.weight.ndim - 1))))
    offsets = torch.tensor(counts).cumsum(0, dtype=torch.int32)
    inputs = torch.ones(sum(counts), 32, dtype=torch.bfloat16, requires_grad=True)
    full = module.decode_frozen_weight(module.weight, module.weight_scale)
    expected = torch.cat(
        [rows @ weight.T for rows, weight in zip(inputs.split(counts), full.flatten(1, -2), strict=True)]
    )
    decode = Mock(wraps=module.decode_frozen_weight)
    monkeypatch.setattr(module, "decode_frozen_weight", decode)
    actual = module(inputs, offsets).flatten(1)
    assert decode.call_args.kwargs["offsets"] is offsets
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.ones_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad)[0], torch.autograd.grad(expected, inputs, grad)[0], rtol=0, atol=0
    )


def test_packed_decode_checks_offsets_and_handles_empty_shapes():
    packed = torch.zeros(2, 16, dtype=torch.int8)
    scales = torch.full((2, 1), 127, dtype=torch.uint8)
    for offsets in (torch.zeros(2, 1), torch.zeros(1), torch.zeros(2, device="meta")):
        with pytest.raises(ValueError, match="offset"):
            dequantize_packed_expert(packed, scales, offsets=offsets)
    for rows, width in ((0, 16), (2, 0)):
        result = dequantize_packed_expert(
            packed[:rows, :width], scales[:rows, : width // 16], offsets=torch.zeros(rows, dtype=torch.int32)
        )
        assert result.shape == (rows, width * 2)


@pytest.mark.parametrize("projection,parts", [("w13", ("w1", "w3")), ("w2", ("w2",))])
def test_native_projection_restores_packed_hf_and_preserves_adapters(tmp_path, projection, parts, monkeypatch):
    cls = packed_projection_class(get_lora_grouped_linear(GroupedLinear))
    config = cls.Config(group_size=2, in_features=32, out_features=32, num_linears=len(parts), rank=4, alpha=8)
    with torch.device("meta"):
        module = config.build()
    module.to_empty(device="cpu")
    file = {}
    for i in range(2):
        for j, part in enumerate(parts):
            prefix = f"layers.0.ffn.experts.{i}.{part}"
            file[prefix + ".weight"] = torch.full((32, 16), 17 * (1 + i + j), dtype=torch.int8)
            file[prefix + ".scale"] = torch.full((32, 1), 127, dtype=torch.uint8)
        file.setdefault(f"layers.0.ffn.experts.{i}.w1.weight", torch.zeros((32, 16), dtype=torch.int8))
    save_file(file, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(file, "model.safetensors")})
    )
    prefix = f"layers.0.feed_forward.routed_experts.{projection}."
    load_packed_expert_state({prefix + n: getattr(module, n) for n in ("weight", "weight_scale")}, tmp_path)
    weights = dequantize_packed_expert(module.weight, module.weight_scale)
    expected = torch.tensor([[0.5, 1.0], [1.0, 1.5]])[:, : len(parts)].reshape(2, len(parts), 1, 1)
    torch.testing.assert_close(weights.reshape(2, len(parts), 32, 32).float(), expected.expand(2, len(parts), 32, 32))

    # Use a dense reference for the primitive on CPU; exercise native v0.4 LoRA forward/backward.
    def grouped(inputs, matrix, *, offs):
        return torch.cat(
            [rows @ weight for rows, weight in zip(inputs.tensor_split(offs[:-1].tolist()), matrix, strict=True)]
        )

    monkeypatch.setattr(torch, "_grouped_mm", grouped)
    with torch.no_grad():
        module.lora_a.weight.fill_(0.25)
        module.lora_b.weight.zero_()
    x = torch.ones(3, 32, dtype=torch.bfloat16, requires_grad=True)
    y = module(x, torch.tensor([1, 3], dtype=torch.int32))
    expected_rows = expected[:, :, 0, 0].repeat_interleave(torch.tensor([1, 2]), 0) * 32
    torch.testing.assert_close(
        y.reshape(3, len(parts), 32).float(), expected_rows.unsqueeze(-1).expand(3, len(parts), 32)
    )
    y.sum().backward()
    assert x.grad is not None and module.lora_b.weight.grad.abs().sum() > 0
    assert module.weight.grad is None


@pytest.mark.parametrize("width", [16, 48, 256])
def test_torchao_decoder_preserves_e2m1_bits_across_chunk_boundaries(monkeypatch, width):
    from torchtitan_npu.extensions.experiment.moe_offload.packed_dequant import dequantize_packed_expert

    pytest.importorskip("torchao_npu.quantization.quant_primitives.mx")
    values = torch.arange(256, dtype=torch.int32).byte().repeat(251, 1)[:, :width].contiguous()
    scales = torch.arange(2, 253, dtype=torch.uint8)[:, None].expand(-1, width // 16).contiguous()
    monkeypatch.setenv("TORCHTITAN_NPU_PACKED_EXPERT_DECODER", "eager")
    expected = dequantize_packed_expert(values, scales)
    monkeypatch.setenv("TORCHTITAN_NPU_PACKED_EXPERT_DECODER", "torchao")
    actual = dequantize_packed_expert(values, scales, chunk_rows=17)
    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
    active = torch.arange(values.shape[0]) % 3 != 0
    selected = dequantize_packed_expert(values, scales, chunk_rows=17, offsets=active.cumsum(0))
    torch.testing.assert_close(selected[active].view(torch.int16), expected[active].view(torch.int16), rtol=0, atol=0)
    assert dequantize_packed_expert(values[:0], scales[:0]).shape == (0, width * 2)


def test_packed_decoder_rejects_unknown_implementation(monkeypatch):
    from torchtitan_npu.extensions.experiment.moe_offload.packed_dequant import dequantize_packed_expert

    monkeypatch.setenv("TORCHTITAN_NPU_PACKED_EXPERT_DECODER", "unrecognized")
    with pytest.raises(ValueError, match="Unsupported packed expert decoder"):
        dequantize_packed_expert(torch.zeros(1, 16, dtype=torch.int8), torch.full((1, 1), 127, dtype=torch.uint8))
