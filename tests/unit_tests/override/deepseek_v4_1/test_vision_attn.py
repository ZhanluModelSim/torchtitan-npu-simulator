# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contracts for ``torchtitan_npu.override.deepseek_v4_1.vision_attn``."""

import sys
import types
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.utils.checkpoint import DefaultDeviceType
from torchtitan.config import OverrideConfig
from torchtitan.config.override import apply_overrides

from torchtitan_npu.models.deepseek_v4_1 import model_registry
from torchtitan_npu.models.deepseek_v4_1.vision.encoder import (
    DeepSeekV41VisionEncoder,
    VisionAttention,
    VisionInnerAttention,
    _vision_rope_batch,
)
from torchtitan_npu.override.deepseek_v4_1 import vision_attn as vision_attn_mod

pytestmark = pytest.mark.cpu

VISION_ATTN_OVERRIDE = "torchtitan_npu.override.deepseek_v4_1.vision_attn.asc"
RMS_NORM_OVERRIDE = "torchtitan_npu.override.common.rms_norm.asc"
HALF_ROTATION_OVERRIDE = "torchtitan_npu.override.common.rope.asc_half_rotation"


def _fake_flash_attn_dense_per_image(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seqused: torch.Tensor | None):
    """Differentiable per-image SDPA stand-in matching ``cann_ops_transformer.flash_attn`` semantics."""
    batch, seqlen, heads, head_dim = q.shape
    outputs = q.new_zeros((batch, seqlen, heads, head_dim))
    for b in range(batch):
        length = seqlen if seqused is None else int(seqused[b].item())
        if length <= 0:
            continue
        qb = q[b, :length].transpose(0, 1).unsqueeze(0)
        kb = k[b, :length].transpose(0, 1).unsqueeze(0)
        vb = v[b, :length].transpose(0, 1).unsqueeze(0)
        out_b = F.scaled_dot_product_attention(qb, kb, vb, dropout_p=0.0)
        outputs[b, :length] = out_b.squeeze(0).transpose(0, 1)
    return outputs


def _dense_vision_attention_reference(attn_module, x, cos, sin, lengths):
    """Independent per-image reference without ``VisionInnerAttention`` or SDPA."""
    _, seqlen, dim = x.shape
    outputs = []
    for b, length in enumerate(lengths):
        qkv = F.linear(x[b], attn_module.wqkv.weight, attn_module.wqkv.bias)
        q, k, v = qkv.reshape(seqlen, 3, attn_module.num_heads, attn_module.head_dim).unbind(1)
        q = attn_module.rotary(q[:length], cos[b, :length], sin[b, :length]).transpose(0, 1).float()
        k = attn_module.rotary(k[:length], cos[b, :length], sin[b, :length]).transpose(0, 1).float()
        vb = v[:length].transpose(0, 1).float()
        probs = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * (attn_module.head_dim**-0.5), dim=-1)
        attended = torch.matmul(probs, vb).transpose(0, 1).to(x.dtype).reshape(length, dim)
        attended = F.pad(attended, (0, 0, 0, seqlen - length))
        outputs.append(F.linear(attended, attn_module.wo.weight, attn_module.wo.bias))
    return torch.stack(outputs)


def _attention_config(head_dim=64):
    cfg = VisionAttention.Config(dim=2 * head_dim, num_heads=2)
    apply_overrides(OverrideConfig(imports=[VISION_ATTN_OVERRIDE]), cfg)
    return cfg


def _expect_sdpa(monkeypatch, *, simulate_a5=True):
    if simulate_a5:
        monkeypatch.setattr(vision_attn_mod, "_is_npu_a5_device", lambda tensor: True)
    monkeypatch.setattr(vision_attn_mod, "_load_flash_attn_ops", Mock(side_effect=AssertionError("Unexpected FA load")))


def _assert_single_warning(caplog, reason):
    warnings = [msg for msg in caplog.messages if "vision_attn.asc falling back" in msg]
    assert len(warnings) == 1
    assert reason in warnings[0]


def _encoder_config():
    return DeepSeekV41VisionEncoder.Config(
        dim=128, num_layers=3, num_heads=2, inter_dim=256, patch_size=2, text_dim=128, downsample_ratio=2
    )


def _encoder_pair(monkeypatch, dtype, *, seed):
    # Keep CPU checkpoint_wrapper off the registered NPU backend.
    monkeypatch.setattr(DefaultDeviceType, "_default_device_type", "cpu")
    base_cfg = _encoder_config()
    asc_cfg = _encoder_config()
    apply_overrides(OverrideConfig(imports=[VISION_ATTN_OVERRIDE]), asc_cfg)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        golden_encoder = base_cfg.build().to(dtype)
        golden_encoder.init_states(buffer_device=torch.device("cpu"))
        for block in golden_encoder.blocks:
            torch.nn.init.normal_(block.attn.wo.weight, std=0.05)
            torch.nn.init.normal_(block.attn.wqkv.weight, std=0.05)
            torch.nn.init.normal_(block.mlp.w2.weight, std=0.05)
        asc_encoder = asc_cfg.build().to(dtype)
        asc_encoder.load_state_dict(golden_encoder.state_dict())

    for encoder in (golden_encoder, asc_encoder):
        for idx, block in enumerate(encoder.blocks):
            encoder.blocks[idx] = checkpoint_wrapper(block)
    return base_cfg, golden_encoder, asc_encoder


def test_vision_attn_override_coexists_with_rms_norm_and_half_rotation():
    from torchtitan_npu.override.common.rms_norm import AscRMSNorm
    from torchtitan_npu.override.common.rope import AscHalfRotation

    cfg = model_registry("deepseek_v4_1_debugmodel").model
    baseline = model_registry("deepseek_v4_1_debugmodel").model

    apply_overrides(
        OverrideConfig(imports=[RMS_NORM_OVERRIDE, HALF_ROTATION_OVERRIDE, VISION_ATTN_OVERRIDE]),
        cfg,
    )

    assert isinstance(cfg.vision_encoder.inner_attention, vision_attn_mod.AscVisionInnerAttention.Config)
    assert isinstance(cfg.vision_encoder.norm, AscRMSNorm.Config)
    assert isinstance(cfg.vision_encoder.rotary, AscHalfRotation.Config)

    with torch.device("meta"):
        overridden_encoder = cfg.vision_encoder.build()
        baseline_encoder = baseline.vision_encoder.build()

    assert isinstance(overridden_encoder.blocks[0].attn.inner_attention, vision_attn_mod.AscVisionInnerAttention)
    assert isinstance(baseline_encoder.blocks[0].attn.inner_attention, VisionInnerAttention)
    assert list(overridden_encoder.state_dict().keys()) == list(baseline_encoder.state_dict().keys())


@pytest.mark.parametrize(
    ("expect_seqused", "grids"),
    [(False, [[2, 4]]), (False, [[2, 4], [2, 4]]), (True, [[2, 4], [1, 4]])],
    ids=["unbatched", "uniform-multi-image", "padded-multi-image"],
)
def test_vision_attn_reuses_single_metadata_and_matches_golden_with_ac(monkeypatch, expect_seqused, grids):
    base_cfg, golden_encoder, asc_encoder = _encoder_pair(monkeypatch, torch.bfloat16, seed=101)
    metadata = Mock(return_value=torch.ones(4, dtype=torch.int32))

    def fake_flash_attn(q, k, v, **kwargs):
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert kwargs["layout_q"] == kwargs["layout_kv"] == kwargs["layout_out"] == "BSND"
        assert kwargs["mask_mode"] == 0 and kwargs["attn_mask"] is None
        assert kwargs["softmax_scale"] == pytest.approx((base_cfg.dim // base_cfg.num_heads) ** -0.5)
        assert kwargs["metadata"] is metadata.return_value
        for key in ("seqused_q", "seqused_kv"):
            assert kwargs[key] is metadata.call_args.kwargs[key]
        return _fake_flash_attn_dense_per_image(q, k, v, kwargs["seqused_q"]), None

    flash_attn = Mock(side_effect=fake_flash_attn)
    device_check = Mock(return_value=True)
    load_ops = Mock(return_value=(flash_attn, metadata))
    monkeypatch.setattr(vision_attn_mod, "_is_npu_a5_device", device_check)
    monkeypatch.setattr(vision_attn_mod, "_load_flash_attn_ops", load_ops)

    gen = torch.Generator().manual_seed(2026)
    lengths = [h * w for h, w in grids]
    max_patches = max(lengths)
    patches = torch.randn(len(grids), max_patches, 3 * base_cfg.patch_size**2, generator=gen, dtype=torch.bfloat16)
    grids_t = torch.tensor(grids, dtype=torch.long)

    ref_patches = patches.detach().clone().requires_grad_(True)
    asc_patches = patches.detach().clone().requires_grad_(True)

    golden_out = golden_encoder(ref_patches, grids_t)
    asc_out = asc_encoder(asc_patches, grids_t)

    metadata.assert_called_once()
    meta_kwargs = metadata.call_args.kwargs
    assert meta_kwargs["is_grad_enabled"] is True
    assert meta_kwargs["mask_mode"] == 0
    assert meta_kwargs["layout_q"] == meta_kwargs["layout_kv"] == meta_kwargs["layout_out"] == "BSND"
    assert meta_kwargs["num_heads_q"] == meta_kwargs["num_heads_kv"] == base_cfg.num_heads
    assert meta_kwargs["head_dim"] == base_cfg.dim // base_cfg.num_heads
    assert meta_kwargs["batch_size"] == len(grids)
    assert meta_kwargs["max_seqlen_q"] == meta_kwargs["max_seqlen_kv"] == max_patches
    expected_lengths = torch.tensor(lengths, dtype=torch.int32) if expect_seqused else None
    for key in ("seqused_q", "seqused_kv"):
        torch.testing.assert_close(meta_kwargs[key], expected_lengths)

    assert flash_attn.call_count == base_cfg.num_layers
    torch.testing.assert_close(asc_out, golden_out, atol=2e-2, rtol=2e-2)

    upstream = torch.randn(golden_out.shape, generator=gen, dtype=torch.bfloat16)
    golden_grads = torch.autograd.grad(golden_out, (ref_patches, *golden_encoder.parameters()), upstream)
    asc_grads = torch.autograd.grad(asc_out, (asc_patches, *asc_encoder.parameters()), upstream)

    device_check.assert_called_once()
    load_ops.assert_called_once()
    metadata.assert_called_once()
    assert flash_attn.call_count == 2 * base_cfg.num_layers
    torch.testing.assert_close(asc_grads[0], golden_grads[0], atol=2e-2, rtol=2e-2)
    for (name, _), actual_g, expected_g in zip(
        asc_encoder.named_parameters(), asc_grads[1:], golden_grads[1:], strict=True
    ):
        # Per-image and packed masked SDPA use different BF16 backward
        # reduction paths; the direct dense-reference check remains strict.
        atol = 5e-2 if name == "aligner.w1.weight" else 2e-2
        torch.testing.assert_close(actual_g, expected_g, atol=atol, rtol=2e-2, msg=name)


@pytest.mark.parametrize(
    ("head_dim", "dtype", "simulate_a5", "expected_reason"),
    [
        (16, torch.bfloat16, True, "head_dim=16"),
        (64, torch.float32, True, "dtype=torch.float32"),
        (64, torch.bfloat16, False, "Ascend 950 NPU"),
    ],
    ids=["unsupported-head-dim-16", "unsupported-fp32", "non-a5-device"],
)
def test_vision_attn_falls_back_to_sdpa_with_single_warning(
    monkeypatch, caplog, head_dim, dtype, simulate_a5, expected_reason
):
    num_heads = 2
    core = _attention_config(head_dim).inner_attention.build()
    _expect_sdpa(monkeypatch, simulate_a5=simulate_a5)

    gen = torch.Generator().manual_seed(77)
    q = torch.randn(2, 6, num_heads, head_dim, generator=gen, dtype=dtype)
    k = torch.randn(2, 6, num_heads, head_dim, generator=gen, dtype=dtype)
    v = torch.randn(2, 6, num_heads, head_dim, generator=gen, dtype=dtype)
    valid = torch.tensor([[True, True, True, True, False, False], [True, True, True, False, False, False]])
    grids = torch.tensor([[2, 2], [1, 3]], dtype=torch.long)

    with caplog.at_level("WARNING"):
        ctx = core.prepare_context(q, grids, valid, num_heads=num_heads, head_dim=head_dim, grad_enabled=False)
        out1 = core(q, k, v, valid, attn_context=ctx)
        out2 = core(q, k, v, valid)

    ref_mask = valid[:, None, :, None] & valid[:, None, None, :]
    expected = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=ref_mask, dropout_p=0.0
    ).transpose(1, 2)
    torch.testing.assert_close(out1, expected, atol=0, rtol=0)
    torch.testing.assert_close(out2, expected, atol=0, rtol=0)
    _assert_single_warning(caplog, expected_reason)


def test_vision_attn_multilayer_encoder_fallback_warns_once_with_ac(monkeypatch, caplog):
    base_cfg, golden_encoder, asc_encoder = _encoder_pair(monkeypatch, torch.float32, seed=55)
    _expect_sdpa(monkeypatch)
    gen = torch.Generator().manual_seed(88)
    patches = torch.randn(2, 8, 3 * base_cfg.patch_size**2, generator=gen, dtype=torch.float32)
    grids = torch.tensor([[2, 4], [1, 4]], dtype=torch.long)
    ref_patches = patches.detach().clone().requires_grad_(True)
    asc_patches = patches.detach().clone().requires_grad_(True)

    with caplog.at_level("WARNING"):
        golden_out = golden_encoder(ref_patches, grids)
        asc_out = asc_encoder(asc_patches, grids)
        upstream = torch.randn(golden_out.shape, generator=gen, dtype=torch.float32)
        golden_grads = torch.autograd.grad(golden_out, (ref_patches, *golden_encoder.parameters()), upstream)
        asc_grads = torch.autograd.grad(asc_out, (asc_patches, *asc_encoder.parameters()), upstream)

    torch.testing.assert_close(asc_out, golden_out, atol=0, rtol=0)
    for actual_g, expected_g in zip(asc_grads, golden_grads, strict=True):
        torch.testing.assert_close(actual_g, expected_g, atol=0, rtol=0)
    _assert_single_warning(caplog, "dtype=torch.float32")


@pytest.mark.parametrize(
    ("valid_rows", "expected_row0"),
    [
        ([[False, True, True], [True, True, True]], [0.0, 21.5, 21.5]),
        ([[True, False, True], [True, True, False]], [2.0, 0.0, 2.0]),
    ],
    ids=["left-padded", "non-contiguous"],
)
def test_vision_attn_direct_call_falls_back_to_sdpa_for_non_prefix_masks(
    monkeypatch, caplog, valid_rows, expected_row0
):
    head_dim, num_heads = 64, 2
    core = _attention_config(head_dim).inner_attention.build()
    _expect_sdpa(monkeypatch)

    valid = torch.tensor(valid_rows, dtype=torch.bool)
    q = torch.zeros((2, 3, num_heads, head_dim), dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros((2, 3, num_heads, head_dim), dtype=torch.bfloat16, requires_grad=True)
    v_vals = torch.tensor([1.0, 40.0, 3.0], dtype=torch.bfloat16).view(1, 3, 1, 1).expand(2, 3, num_heads, head_dim)
    v = v_vals.clone().requires_grad_(True)

    with caplog.at_level("WARNING"):
        out1 = core(q, k, v, valid)
        out2 = core(q, k, v, valid)

    expected_first = torch.tensor(expected_row0, dtype=torch.bfloat16).view(3, 1, 1).expand(3, num_heads, head_dim)
    torch.testing.assert_close(out1[0], expected_first, atol=0, rtol=0)
    torch.testing.assert_close(out2, out1, atol=0, rtol=0)

    ref_mask = valid[:, None, :, None] & valid[:, None, None, :]
    ref_v = v.detach().clone().requires_grad_(True)
    ref_out = F.scaled_dot_product_attention(
        q.detach().transpose(1, 2), k.detach().transpose(1, 2), ref_v.transpose(1, 2), attn_mask=ref_mask, dropout_p=0.0
    ).transpose(1, 2)
    upstream = torch.ones_like(out1)
    (actual_dv,) = torch.autograd.grad(out1, (v,), upstream)
    (expected_dv,) = torch.autograd.grad(ref_out, (ref_v,), upstream)
    torch.testing.assert_close(actual_dv, expected_dv, atol=0, rtol=0)

    _assert_single_warning(caplog, "non-prefix valid mask")


@pytest.mark.parametrize("second_grid", [(2, 4), (1, 3)], ids=["uniform", "padded"])
def test_vision_attn_direct_call_matches_dense_reference(monkeypatch, second_grid):
    cfg = _attention_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        attn = cfg.build().to(torch.bfloat16)
        attn.init_states(buffer_device=torch.device("cpu"))
        torch.nn.init.normal_(attn.wo.weight, std=0.05)

    grids = torch.tensor([(2, 4), second_grid])
    lengths = grids.prod(dim=1).tolist()
    valid = torch.arange(8)[None, :] < torch.tensor(lengths)[:, None]
    expected_lengths = None if lengths[0] == lengths[1] else torch.tensor(lengths, dtype=torch.int32)

    def fake_flash_attn(q, k, v, **kwargs):
        out = _fake_flash_attn_dense_per_image(q, k, v, kwargs["seqused_q"])
        # Simulate a kernel leaving garbage in padded rows before the output projection.
        return out.masked_fill(~valid[:, :, None, None], 999.0), None

    flash_attn = Mock(side_effect=fake_flash_attn)
    metadata = Mock(return_value=torch.ones(4, dtype=torch.int32))
    monkeypatch.setattr(vision_attn_mod, "_is_npu_a5_device", lambda tensor: True)
    monkeypatch.setattr(vision_attn_mod, "_load_flash_attn_ops", lambda: (flash_attn, metadata))

    gen = torch.Generator().manual_seed(19)
    x = torch.randn(2, 8, cfg.dim, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    cos, sin = _vision_rope_batch(grids, 8, attn.head_dim // 2, 10000.0, x.device)
    actual = attn(x, cos, sin, valid)
    expected = _dense_vision_attention_reference(attn, x_ref, cos, sin, lengths)
    for op in (metadata, flash_attn):
        op.assert_called_once()
        for key in ("seqused_q", "seqused_kv"):
            torch.testing.assert_close(op.call_args.kwargs[key], expected_lengths)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    upstream = torch.randn(actual.shape, generator=gen, dtype=torch.bfloat16)
    actual_grads = torch.autograd.grad(actual, (x, attn.wo.weight), upstream)
    expected_grads = torch.autograd.grad(expected, (x_ref, attn.wo.weight), upstream)
    torch.testing.assert_close(actual_grads, expected_grads, atol=2e-2, rtol=2e-2)


def test_vision_attn_missing_flash_attn_ops_fails_fast(monkeypatch):
    cfg = _attention_config()
    attn = cfg.build().to(torch.bfloat16)

    gen = torch.Generator().manual_seed(31)
    x = torch.randn(1, 4, cfg.dim, generator=gen, dtype=torch.bfloat16)
    valid = torch.ones((1, 4), dtype=torch.bool)
    cos, sin = _vision_rope_batch(torch.tensor([[2, 2]]), 4, attn.head_dim // 2, 10000.0, x.device)

    monkeypatch.setattr(vision_attn_mod, "_is_npu_a5_device", lambda tensor: True)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", types.ModuleType("cann_ops_transformer"))
    monkeypatch.setattr(torch, "ops", types.SimpleNamespace(cann_ops_transformer=types.SimpleNamespace()))
    with pytest.raises(RuntimeError, match="flash_attn_metadata"):
        attn(x, cos, sin, valid)
