# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Test the CPU side of the NPU and FLA operator contracts."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torchtitan import config as titan_config
from torchtitan.config import OverrideConfig
from torchtitan.models.common.attention import VarlenAttention, VarlenMetadata

from torchtitan_npu.models.qwen3_5 import config_registry as recipes
from torchtitan_npu.models.qwen3_5 import model_registry
from torchtitan_npu.override.common.optimizer import VirtualOptimizersContainer
from torchtitan_npu.override.qwen3_5 import gated_delta, varlen_attention
from torchtitan_npu.override.qwen3_5.parallelize import QwenCPMetadata, build_sequence_metadata

pytestmark = pytest.mark.cpu

_FLA_OVERRIDE = "torchtitan_npu.override.qwen3_5.fla"


@pytest.fixture
def fla(monkeypatch):
    """Import the real adapter using recording CPU stand-ins for its two kernels."""
    parent = importlib.import_module("torchtitan_npu.override.qwen3_5")

    def unconfigured_kernel(*args, **kwargs):
        pytest.fail("The test must configure the FLA call boundary before executing it")

    for name, symbol in (
        ("fla.modules.causal_conv1d", "causal_conv1d"),
        ("fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
    ):
        module = ModuleType(name)
        vars(module)[symbol] = unconfigured_kernel
        monkeypatch.setitem(sys.modules, name, module)

    # Restore any earlier import, including the parent-package attribute.
    # Importing a fresh adapter gives these tests identical behavior with or
    # without a system FLA installation.
    sentinel = object()
    registry = vars(importlib.import_module("torchtitan.config.override"))["_REGISTRY"]
    override_name = f"{_FLA_OVERRIDE}.operators"
    previous_registration = registry.pop(override_name, sentinel)
    previous_module = sys.modules.pop(_FLA_OVERRIDE, sentinel)
    previous_attribute = vars(parent).pop("fla", sentinel)
    try:
        yield importlib.import_module(_FLA_OVERRIDE)
    finally:
        sys.modules.pop(_FLA_OVERRIDE, None)
        vars(parent).pop("fla", None)
        registry.pop(override_name, None)
        if previous_registration is not sentinel:
            registry[override_name] = previous_registration
        if previous_module is not sentinel:
            sys.modules[_FLA_OVERRIDE] = previous_module
        if previous_attribute is not sentinel:
            vars(parent)["fla"] = previous_attribute


def _distinct_tensor(shape, offset=0, dtype=torch.float32):
    return (torch.arange(torch.Size(shape).numel(), dtype=dtype) + offset).reshape(shape)


def _offsets(*values):
    cu = torch.tensor(values, dtype=torch.int64)
    max_length = max(end - start for start, end in zip(values[:-1], values[1:], strict=True))
    return build_sequence_metadata(VarlenMetadata(cu, cu, max_length, max_length), None, batch=1, length=values[-1])


def _mesh(rank, degree=2):
    return SimpleNamespace(size=lambda: degree, get_local_rank=lambda: rank)


@pytest.mark.parametrize("a5", [False, True], ids=["v3-tensor-lengths", "a5-host-lengths"])
@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("kv_gathered", [False, True])
@pytest.mark.parametrize("scale", [None, 0.125])
def test_cann_attention_receives_tnd_layout_and_lengths(monkeypatch, kv_heads, kv_gathered, scale, a5):
    batch, shard_len, head_dim = 2, 3, 2
    rank, degree = 1, 2
    global_len = shard_len * degree
    total_q_heads = 4
    q = _distinct_tensor((batch, shard_len, total_q_heads, head_dim), 1)
    kv_len = global_len if kv_gathered else shard_len
    k = _distinct_tensor((batch, kv_len, kv_heads, head_dim), 50)
    v = k + 20
    metadata = _offsets(0, 2, 6, 9, 12)
    mesh = _mesh(rank)
    exchanges = []

    def exchange(tensors, cp_mesh, axis):
        assert cp_mesh is mesh and axis == 2
        exchanges.append(tensors)
        # Give the operator a deterministic full sequence after the exchange.
        # Actual DTensor exchange values and gradients are tested on Gloo.
        return tuple(tensor.repeat(1, degree, 1, 1).chunk(degree, dim=axis)[rank] for tensor in tensors)

    received = []

    def fusion(**kwargs):
        received.append(kwargs)
        return (kwargs["query"] + 2,)

    def return_sequence(tensor, cp_mesh, axis):
        assert cp_mesh is mesh and axis == 2
        torch.testing.assert_close(tensor.flatten(0, 1).bfloat16(), received[0]["query"] + 2)
        return tensor[:, :shard_len].repeat(1, 1, degree, 1)

    monkeypatch.setattr(varlen_attention, "exchange_sequence_heads", exchange)
    monkeypatch.setattr(varlen_attention, "head_to_sequence_shard", return_sequence)
    monkeypatch.setattr(varlen_attention, "_IS_A5", a5)
    operator = "npu_fusion_attention" if a5 else "npu_fusion_attention_v3"
    monkeypatch.setattr(torch.ops.npu, operator, fusion, raising=False)
    module = varlen_attention.AscVarlenAttention.Config().build()
    module.context_parallel_mesh = mesh

    actual = module(q, k, v, attention_masks=metadata, scale=scale, enable_gqa=True)

    assert actual.shape == q.shape and actual.dtype == q.dtype
    assert len(exchanges) == 1
    assert len(exchanges[0]) == (1 if kv_gathered else 3)
    assert exchanges[0][0] is q
    assert len(received) == 1
    kwargs = received[0]
    assert kwargs["input_layout"] == "TND"
    assert kwargs["head_num"] == total_q_heads // degree
    assert kwargs["scale"] == pytest.approx(head_dim**-0.5 if scale is None else scale)
    if a5:
        assert kwargs["actual_seq_qlen"] is kwargs["actual_seq_kvlen"] is metadata.actual_seq_qlen_host
        assert kwargs["actual_seq_qlen"] == [2, 6, 9, 12]
    else:
        assert kwargs["actual_seq_qlen"] is metadata.actual_seq_qlen
        assert kwargs["actual_seq_kvlen"] is metadata.actual_seq_qlen
    assert kwargs["sparse_mode"] == 7
    assert kwargs["keep_prob"] == 1.0
    assert kwargs["pre_tockens"] == global_len and kwargs["next_tockens"] == 0
    assert kwargs["atten_mask"].dtype == torch.bool
    assert kwargs["atten_mask"][0, 1] and not kwargs["atten_mask"][1, 0]
    assert kwargs["query"].shape == (batch * global_len, total_q_heads // degree, head_dim)
    assert all(kwargs[name].dtype == torch.bfloat16 for name in ("query", "key", "value"))

    # GQA repeats K/V only when their head count cannot be sharded across CP.
    expected_k, expected_v = k, v
    if kv_heads % degree:
        expected_k = k.repeat_interleave(total_q_heads // kv_heads, dim=2)
        expected_v = v.repeat_interleave(total_q_heads // kv_heads, dim=2)
    for name, expected in (("key", expected_k), ("value", expected_v)):
        if not kv_gathered:
            expected = expected.repeat(1, degree, 1, 1)
        expected = expected.chunk(degree, dim=2)[rank].flatten(0, 1).bfloat16()
        torch.testing.assert_close(kwargs[name], expected)


@pytest.mark.parametrize("a5", [False, True], ids=["v3-tensor-lengths", "a5-host-lengths"])
def test_cann_attention_reuses_causal_mask_but_never_previous_batches_lengths(monkeypatch, a5):
    mesh = _mesh(0, degree=1)
    monkeypatch.setattr(varlen_attention, "exchange_sequence_heads", lambda tensors, *_: tensors)
    monkeypatch.setattr(varlen_attention, "head_to_sequence_shard", lambda tensor, *_: tensor)
    received = []

    def fusion(**kwargs):
        received.append(kwargs)
        return (kwargs["value"],)

    monkeypatch.setattr(varlen_attention, "_IS_A5", a5)
    operator = "npu_fusion_attention" if a5 else "npu_fusion_attention_v3"
    monkeypatch.setattr(torch.ops.npu, operator, fusion, raising=False)
    module = varlen_attention.AscVarlenAttention.Config().build()
    module.context_parallel_mesh = mesh
    inputs = torch.ones(1, 6, 2, 3)
    first_offsets = torch.tensor([0, 2, 6], dtype=torch.int64)
    first = QwenCPMetadata(first_offsets, first_offsets, first_offsets[1:])
    second = _offsets(0, 4, 5, 6)

    module(inputs, inputs, inputs, attention_masks=first)
    module(inputs, inputs, inputs, attention_masks=second)

    assert received[0]["atten_mask"] is received[1]["atten_mask"]
    if a5:
        assert received[0]["actual_seq_qlen"] == [2, 6]
        assert received[1]["actual_seq_qlen"] == [4, 5, 6]
    else:
        assert received[0]["actual_seq_qlen"] is first.actual_seq_qlen
        assert received[1]["actual_seq_qlen"] is second.actual_seq_qlen


@pytest.mark.parametrize("force_fp32", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_fla_delta_outputs_preserve_batch_shape_dtype_and_gradient(fla, monkeypatch, force_fp32, packed):
    batch, length, heads, dim = 2, 6, 2, 3
    shape = (batch, length, heads, dim)
    q, k, v = [(_distinct_tensor(shape, offset, torch.bfloat16) / 128).requires_grad_() for offset in (0, 32, 64)]
    g = (_distinct_tensor(shape[:-1], -24) / 128).requires_grad_()
    beta = (_distinct_tensor(shape[:-1], 24, torch.bfloat16) / 128).requires_grad_()
    metadata = _offsets(0, 1, 6, 10, 12) if packed else None
    calls = []

    def record_delta(query, key, value, gate, beta_, **kwargs):
        calls.append(((query, key, value, gate, beta_), kwargs))
        return value + query * 2 + key * 3 + gate.unsqueeze(-1) + beta_.unsqueeze(-1), None

    monkeypatch.setattr(fla, "chunk_gated_delta_rule", record_delta)
    module = fla.FLAGatedDeltaKernel.Config(backend="fla_chunked", force_fp32=force_fp32).build()

    result = module(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens=metadata.cu_seqlens if metadata else None,
        cu_seqlens_cpu=metadata.cu_seqlens_cpu if metadata else None,
    )

    assert result.shape == v.shape and result.dtype == v.dtype
    ((arguments, kwargs),) = calls
    sources = (q, k, v, g, beta)
    reference = tuple(source.float() if force_fp32 else source for source in sources)
    for expected, actual in zip(reference, arguments, strict=True):
        if packed:
            expected = expected.reshape(1, batch * length, *expected.shape[2:])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert kwargs["use_qk_l2norm_in_kernel"] is True
    assert kwargs["chunk_size"] == 64
    assert kwargs["cu_seqlens"] is (metadata.cu_seqlens if packed else None)
    assert kwargs["cu_seqlens_cpu"] is (metadata.cu_seqlens_cpu if packed else None)
    q_ref, k_ref, v_ref, gate_ref, beta_ref = reference
    expected = (v_ref + 2 * q_ref + 3 * k_ref + gate_ref[..., None] + beta_ref[..., None]).to(v.dtype)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    sensitivity = _distinct_tensor(result.shape, 1, result.dtype) / 64
    gradients = torch.autograd.grad(result, sources, sensitivity)
    expected_gradients = torch.autograd.grad(expected, sources, sensitivity)
    for actual, expected_gradient in zip(gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, expected_gradient, atol=0, rtol=0)


def test_fla_delta_refuses_a_non_chunked_kernel(fla):
    with pytest.raises(ValueError, match="requires the fla_chunked backend"):
        fla.FLAGatedDeltaKernel.Config(backend="torch").build()


@pytest.mark.parametrize("force_fp32", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_fla_cp_conv_passes_only_local_heads_and_retains_filter_gradient(fla, monkeypatch, force_fp32, rank):
    weight = nn.Parameter(_distinct_tensor((8, 1, 3), -12, torch.bfloat16) / 16)
    inp = (_distinct_tensor((2, 5, 4), -20, torch.bfloat16) / 64).requires_grad_()
    metadata = _offsets(0, 3, 5, 10)
    layer = SimpleNamespace(
        context_parallel_mesh=_mesh(rank),
        force_fp32=force_fp32,
    )
    calls = []

    def record_convolution(**kwargs):
        calls.append(kwargs.copy())
        return kwargs["x"] * kwargs["weight"].sum(-1), None

    monkeypatch.setattr(fla, "causal_conv1d", record_convolution)
    output = fla.FLAConvContextParallelGatedDeltaNet.causal_convolution(
        layer, inp, SimpleNamespace(weight=weight), metadata
    )

    assert output.shape == inp.shape and output.dtype == inp.dtype
    assert len(calls) == 1
    call = calls[0]
    compute_dtype = torch.float32 if force_fp32 else inp.dtype
    torch.testing.assert_close(call["x"], inp.reshape(1, 10, 4).to(compute_dtype), atol=0, rtol=0)
    shard = weight.chunk(2, dim=0)[rank].view(4, 3)
    torch.testing.assert_close(call["weight"], shard.to(compute_dtype))
    expected = (inp.to(compute_dtype) * shard.to(compute_dtype).sum(-1)).to(inp.dtype)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    assert call["bias"] is None
    assert call["activation"] == "silu"
    assert call["backend"] == "triton"
    assert call["cu_seqlens"] is metadata.cu_seqlens
    assert call["cu_seqlens_cpu"] is metadata.cu_seqlens_cpu

    sensitivity = _distinct_tensor(output.shape, 1, output.dtype).div(64)
    actual_grads = torch.autograd.grad(output, (inp, weight), sensitivity)
    expected_grads = torch.autograd.grad(expected, (inp, weight), sensitivity)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    assert torch.count_nonzero(actual_grads[1].chunk(2, dim=0)[1 - rank]).item() == 0


@pytest.mark.parametrize("packed", [False, True])
def test_fla_non_cp_uses_native_convolution_when_disabled(fla, packed):
    spec = model_registry("debugmodel")
    original = next(layer.delta_net for layer in spec.model.layers if layer.delta_net is not None)
    module = fla.operators(original, causal_conv1d=False).build()
    activation = (_distinct_tensor((1, 7, 2), -5) / 8).requires_grad_()
    conv = nn.Conv1d(2, 2, 3, groups=2, bias=False)
    with torch.no_grad():
        conv.weight.copy_(_distinct_tensor((2, 1, 3), 1) / 16)
    lengths = (2, 4, 1) if packed else (7,)
    metadata = _offsets(0, 2, 6, 7) if packed else None
    actual = module._causal_conv(
        activation,
        conv,
        metadata.cu_seqlens if packed else None,
        metadata.cu_seqlens_cpu if packed else None,
    )

    references = []
    for document in activation.split(lengths, dim=1):
        causal = F.conv1d(F.pad(document.transpose(1, 2), (2, 0)), conv.weight, groups=2)
        references.append(F.silu(causal.transpose(1, 2)))
    expected = torch.cat(references, dim=1)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual.square().sum(), (activation, conv.weight))
    expected_grads = torch.autograd.grad(expected.square().sum(), (activation, conv.weight))
    for observed, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(observed, reference)


def test_fla_native_convolution_compile_uses_new_device_offsets_for_each_batch(fla):
    spec = model_registry("debugmodel")
    original = next(layer.delta_net for layer in spec.model.layers if layer.delta_net is not None)
    module = fla.operators(original, causal_conv1d=False).build()
    conv = nn.Conv1d(3, 3, 4, groups=3, bias=False, dtype=torch.float64)
    with torch.no_grad():
        conv.weight.copy_(_distinct_tensor(conv.weight.shape, -6, torch.float64) / 16)

    def forward(inputs, cu_seqlens):
        # Compiled decoding receives device offsets and cannot inspect their
        # values on the host or reuse a Python segmentation from another row.
        return module._causal_conv(inputs, conv, cu_seqlens=cu_seqlens)

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    layouts = [(2, 1, 5), (1, 5, 2)]
    outputs = []
    for lengths in layouts:
        offsets = torch.tensor([0, lengths[0], lengths[0] + lengths[1], sum(lengths)], dtype=torch.long)
        inputs = (_distinct_tensor((1, 8, 3), 1, torch.float64) / 8).requires_grad_()
        expected_parts = []
        for piece in inputs.split(lengths, dim=1):
            x = F.pad(piece.transpose(1, 2), (3, 0))
            expected_parts.append(F.silu(F.conv1d(x, conv.weight, groups=3).transpose(1, 2)))
        expected = torch.cat(expected_parts, dim=1)

        actual = compiled(inputs, offsets)

        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        probe = _distinct_tensor(actual.shape, 3, torch.float64) / 16
        actual_grads = torch.autograd.grad(actual, (inputs, conv.weight), probe)
        expected_grads = torch.autograd.grad(expected, (inputs, conv.weight), probe)
        for observed, reference in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(observed, reference, atol=1e-12, rtol=1e-12)
        outputs.append(actual.detach())
    assert not torch.equal(*outputs)


@pytest.mark.parametrize("seq_len", [1, 2, 3])
def test_fla_native_convolution_compile_handles_short_sequences(fla, seq_len):
    spec = model_registry("debugmodel")
    original = next(layer.delta_net for layer in spec.model.layers if layer.delta_net is not None)
    module = fla.operators(original, causal_conv1d=False).build()
    conv = nn.Conv1d(3, 3, 4, groups=3, bias=False, dtype=torch.float64)
    with torch.no_grad():
        conv.weight.copy_(_distinct_tensor(conv.weight.shape, -6, torch.float64) / 16)

    def forward(inputs, cu_seqlens):
        return module._causal_conv(inputs, conv, cu_seqlens=cu_seqlens)

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    offsets = torch.tensor([0, seq_len], dtype=torch.long)
    inputs = (_distinct_tensor((1, seq_len, 3), 1, torch.float64) / 8).requires_grad_()

    x = F.pad(inputs.transpose(1, 2), (3, 0))
    expected = F.silu(F.conv1d(x, conv.weight, groups=3).transpose(1, 2))
    actual = compiled(inputs, offsets)

    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    probe = _distinct_tensor(actual.shape, 3, torch.float64) / 16
    actual_grads = torch.autograd.grad(actual, (inputs, conv.weight), probe)
    expected_grads = torch.autograd.grad(expected, (inputs, conv.weight), probe)
    for observed, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(observed, reference, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    ("offsets", "error"),
    [
        pytest.param(None, "requires CPU cu_seqlens metadata", id="missing-host-offsets"),
        pytest.param((1, 6), "Invalid Qwen3.5 cu_seqlens", id="leading-token-missing"),
        pytest.param((0, 5), "sequence_length=6", id="trailing-token-missing"),
        pytest.param((0, 2, 2, 6), "must be monotonic", id="empty-document"),
        pytest.param((0, 4, 3, 6), "must be monotonic", id="reversed-document"),
    ],
)
def test_fla_native_eager_convolution_rejects_invalid_document_metadata(fla, offsets, error):
    spec = model_registry("debugmodel")
    original = next(layer.delta_net for layer in spec.model.layers if layer.delta_net is not None)
    module = fla.operators(original, causal_conv1d=False).build()
    activation = _distinct_tensor((1, 6, 2))
    conv = nn.Conv1d(2, 2, 4, groups=2, bias=False)
    device_offsets = torch.tensor(offsets if offsets else (0, 6), dtype=torch.long)
    cpu_offsets = device_offsets.cpu() if offsets else None

    with pytest.raises(ValueError, match=error):
        module._causal_conv(activation, conv, device_offsets, cpu_offsets)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("kernel_width", [1, 3, 4])
def test_native_cp_convolution_resets_at_each_packed_document(rank, kernel_width):
    # The two rows and their boundaries differ. Building the reference by
    # convolving each document separately catches both kinds of state leak.
    rows = ((2, 5), (1, 4, 2))
    inputs = _distinct_tensor((2, 7, 2), dtype=torch.float64).requires_grad_()
    weight = (_distinct_tensor((4, 1, kernel_width), 1, torch.float64) / 64).requires_grad_()
    offsets = [0, 2, 7, 8, 12, 14]
    metadata = _offsets(*offsets)
    layer = SimpleNamespace(context_parallel_mesh=_mesh(rank), conv_kernel_size=kernel_width)
    reference_weight = weight.chunk(2, dim=0)[rank]

    actual = gated_delta.ContextParallelGatedDeltaNet.causal_convolution(
        layer, inputs, SimpleNamespace(weight=weight), metadata
    )
    outputs = []
    for row, lengths in zip(inputs, rows, strict=True):
        parts = [
            F.conv1d(
                F.pad(part.T.unsqueeze(0), (kernel_width - 1, 0)),
                reference_weight,
                groups=inputs.shape[-1],
            )
            .squeeze(0)
            .T
            for part in torch.split(row, lengths, dim=0)
        ]
        outputs.append(F.silu(torch.cat(parts)))
    expected = torch.stack(outputs)

    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual.sum(), (inputs, weight))
    expected_grad = torch.autograd.grad(expected.sum(), (inputs, weight))
    for lhs, rhs in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(lhs, rhs)


@pytest.mark.parametrize(
    ("context_parallel", "causal_conv1d", "class_name"),
    [
        (False, False, "FLAGatedDeltaNet"),
        (False, True, "FLAGatedDeltaNet"),
        (True, False, "ContextParallelGatedDeltaNet"),
        (True, True, "FLAConvContextParallelGatedDeltaNet"),
    ],
)
def test_fla_override_switches_only_requested_model_boundary(
    fla, monkeypatch, context_parallel, causal_conv1d, class_name
):
    monkeypatch.setenv("DATA_FILES", "unused.jsonl")
    config = recipes.qwen35_27b_long_text_sft()
    layers = config.model_spec.model.layers
    projections = {i: layer.delta_net.in_proj_q for i, layer in enumerate(layers) if layer.delta_net}
    full_attention = {i: layer.attention for i, layer in enumerate(layers) if layer.attention}
    override = OverrideConfig(
        imports=[
            (
                f"{_FLA_OVERRIDE}.operators",
                {"context_parallel": context_parallel, "causal_conv1d": causal_conv1d, "force_fp32": True},
            )
        ]
    )

    replacements = titan_config.apply_overrides(override, config)

    assert len(replacements) == len(projections)
    for index, before in projections.items():
        delta = config.model_spec.model.layers[index].delta_net
        assert type(delta).__qualname__ == f"{class_name}.Config"
        assert isinstance(delta.kernel, fla.FLAGatedDeltaKernel.Config) and delta.kernel.force_fp32
        assert delta.in_proj_q is before
        if not context_parallel:
            assert delta.causal_conv1d is causal_conv1d
    for index, before in full_attention.items():
        assert config.model_spec.model.layers[index].attention is before


def test_fla_and_native_cp_report_overlapping_gdn_overrides(fla, monkeypatch):
    monkeypatch.setenv("DATA_FILES", "unused.jsonl")
    config = recipes.qwen35_27b_long_text_sft()
    config.override.imports.append((f"{_FLA_OVERRIDE}.operators", {"context_parallel": True}))

    with pytest.raises(ValueError, match="both claim"):
        titan_config.apply_overrides(config.override, config)

    # The full attention selection appeared first in the recipe. A collision
    # must leave it available for a subsequent valid override attempt.
    layers = config.model_spec.model.layers
    assert all(
        isinstance(layer.attention.inner_attention, VarlenAttention.Config) for layer in layers if layer.attention
    )
    assert all(not isinstance(layer.delta_net, gated_delta.ContextParallelGatedDeltaNet.Config) for layer in layers)
    config.override.imports.pop()

    replacements = titan_config.apply_overrides(config.override, config)

    assert len(replacements) == 64
    assert all(
        isinstance(layer.attention.inner_attention, varlen_attention.AscVarlenAttention.Config)
        for layer in layers
        if layer.attention
    )


@pytest.mark.parametrize("force_fp32", [False, True])
def test_fla_cp_and_virtual_optimizer_can_share_the_long_recipe(fla, monkeypatch, force_fp32):
    monkeypatch.setenv("DATA_FILES", "unused.jsonl")
    config = recipes.qwen35_27b_long_text_sft()
    original_groups = config.optimizer.param_groups
    config.override.imports[:] = [
        "torchtitan_npu.override.qwen3_5.varlen_attention.asc_cp",
        (f"{_FLA_OVERRIDE}.operators", {"context_parallel": True, "force_fp32": force_fp32}),
        "torchtitan_npu.override.common.optimizer.virtual",
    ]
    replacements = titan_config.apply_overrides(config.override, config)

    assert len(replacements) == 65
    layers = config.model_spec.model.layers
    for delta in (layer.delta_net for layer in layers if layer.delta_net is not None):
        assert isinstance(delta, fla.FLAConvContextParallelGatedDeltaNet.Config)
        assert delta.force_fp32 is force_fp32 and delta.kernel.force_fp32 is force_fp32
    assert all(
        isinstance(layer.attention.inner_attention, varlen_attention.AscVarlenAttention.Config)
        for layer in layers
        if layer.attention
    )
    assert isinstance(config.optimizer, VirtualOptimizersContainer.Config)
    assert config.optimizer.param_groups == original_groups
