# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Forward, backward, and sync-elimination tests for vectorized DeepSeek-V4.1 vision paths."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41MultimodalModel
from torchtitan_npu.models.deepseek_v4_1.vision.data import TEXT, build_image_token_layout, scatter_image_features
from torchtitan_npu.models.deepseek_v4_1.vision.encoder import (
    DeepSeekV41VisionEncoder,
    ImageAligner,
    ImageMarkerEmbeddings,
    VisionAttention,
    _vision_rope,
    _vision_rope_batch,
    _vision_rope_from_positions,
)

pytestmark = pytest.mark.cpu


def _init_random_params(module: nn.Module, seed: int, scale: float = 0.1) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * scale)


def _build_seeded(cfg: Any, seed: int, *, scale: float | None = 0.1, init_states: bool = False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        module = cfg.build()
        if init_states:
            module.init_states(buffer_device=torch.device("cpu"))
        for sub in module.modules():
            if hasattr(sub, "inplace_wgrad_accum"):
                sub.inplace_wgrad_accum = False
        if scale is not None:
            _init_random_params(module, seed, scale)
    return module


def _reference_rope_batch(grids: torch.Tensor, max_tokens: int, rope_dim: int, theta: float, device):
    tables = [_vision_rope(int(h), int(w), rope_dim, theta, device) for h, w in grids.tolist()]
    cos = torch.ones((grids.shape[0], max_tokens, 1, rope_dim), device=device, dtype=torch.float32)
    sin = torch.zeros((grids.shape[0], max_tokens, 1, rope_dim), device=device, dtype=torch.float32)
    for idx, ((img_cos, img_sin), (h, w)) in enumerate(zip(tables, grids.tolist(), strict=True)):
        tokens = min(int(h) * int(w), max_tokens)
        cos[idx, :tokens], sin[idx, :tokens] = img_cos[0, :tokens], img_sin[0, :tokens]
    return cos, sin


def _reference_markers(markers: ImageMarkerEmbeddings, hidden: torch.Tensor, token_types: torch.Tensor) -> torch.Tensor:
    out = hidden
    for kind, emb in ((0, markers.image_start), (2, markers.image_newline), (3, markers.image_end)):
        out = torch.where(token_types.unsqueeze(-1) == kind, emb.to(out.dtype), out)
    return out


def _reference_aligner(aligner: ImageAligner, x: torch.Tensor, grids: torch.Tensor) -> torch.Tensor:
    ratio = aligner.downsample_ratio
    if x.shape[0] == 0:
        empty = aligner.w2(F.gelu(aligner.w1(x.new_empty((0, x.shape[-1] * ratio * ratio)))))
        return empty.view(0, 0, aligner.w2.out_features) + x.sum().to(empty.dtype) * 0
    outputs = []
    for sample, (height, width) in zip(x, grids.to(device="cpu").tolist(), strict=True):
        h, w = int(height), int(width)
        sample = sample[: h * w].view(h, w, x.shape[-1]).permute(2, 0, 1)
        pad_h, pad_w = (-h) % ratio, (-w) % ratio
        if pad_h or pad_w:
            sample = F.pad(sample, (0, pad_w, 0, pad_h))
        out_h, out_w = sample.shape[-2] // ratio, sample.shape[-1] // ratio
        sample = sample.view(sample.shape[0], out_h, ratio, out_w, ratio).permute(1, 3, 0, 2, 4)
        outputs.append(aligner.w2(F.gelu(aligner.w1(sample.reshape(out_h * out_w, x.shape[-1] * ratio * ratio)))))
    result = x.new_zeros((len(outputs), max(s.shape[0] for s in outputs), aligner.w2.out_features))
    for idx, sample in enumerate(outputs):
        result[idx, : sample.shape[0]] = sample
    return result


def _reference_encoder_forward(
    encoder: DeepSeekV41VisionEncoder,
    patches: torch.Tensor,
    grids: torch.Tensor,
    *,
    patch_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    rope_dim = encoder.dim // encoder.num_heads // 2
    if patch_indices is not None:
        x = encoder.patch_embed(patches.squeeze(0))
        pos, width = torch.arange(x.shape[0], device=x.device), grids[0, 1]
        cos, sin = _vision_rope_from_positions(pos // width, pos % width, rope_dim, encoder.rope_theta)
        cos, sin, valid = cos.squeeze(0), sin.squeeze(0), torch.ones_like(pos, dtype=torch.bool)
    elif patches.shape[0] == 1:
        height, width = (int(v) for v in grids[0].tolist())
        x = encoder.patch_embed(patches[0, : height * width])
        cos, sin = _vision_rope(height, width, rope_dim, encoder.rope_theta, x.device)
        cos, sin, valid = cos.squeeze(0), sin.squeeze(0), torch.ones(height * width, dtype=torch.bool, device=x.device)
    else:
        x = encoder.patch_embed(patches)
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < (grids[:, 0] * grids[:, 1]).to(torch.long)[:, None]
        cos, sin = _reference_rope_batch(grids, x.shape[1], rope_dim, encoder.rope_theta, x.device)
    for block in encoder.blocks:
        x = block(x, cos, sin, valid)
    normed = encoder.norm(x)
    if patch_indices is not None:
        gathered = normed.index_select(0, patch_indices.clamp_min(0).flatten()).view(*patch_indices.shape, -1)
        gathered = gathered.masked_fill(patch_indices.unsqueeze(-1) < 0, 0)
        return encoder.aligner.w2(F.gelu(encoder.aligner.w1(gathered.transpose(1, 2).flatten(1))))
    return _reference_aligner(encoder.aligner, normed.unsqueeze(0) if patches.shape[0] == 1 else normed, grids)


def _build_encoder(*, dim: int = 16, num_layers: int = 3, num_heads: int = 2, inter_dim: int = 32, text_dim: int = 24):
    cfg = DeepSeekV41VisionEncoder.Config(
        dim=dim,
        num_layers=num_layers,
        num_heads=num_heads,
        inter_dim=inter_dim,
        patch_size=2,
        text_dim=text_dim,
        downsample_ratio=3,
    )
    return _build_seeded(cfg, seed=123)


def _build_patch_indices(height: int, width: int, ratio: int) -> torch.Tensor:
    offsets = torch.arange(ratio)
    rows = torch.arange(0, height, ratio)[:, None] + offsets
    cols = torch.arange(0, width, ratio)[:, None] + offsets
    rows, cols = rows[:, None, :, None], cols[None, :, None, :]
    return (rows * width + cols).masked_fill((rows >= height) | (cols >= width), -1).reshape(-1, ratio * ratio)


def _build_tiny_multimodal(*, dim: int = 16, vocab_size: int = 64, num_layers: int = 2):
    class _Harness(DeepSeekV41MultimodalModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.tok_embeddings = nn.Embedding(vocab_size, dim)
            self.vision_encoder = _build_encoder(dim=dim, num_layers=num_layers, inter_dim=32, text_dim=dim)
            self.image_marker_embeddings = ImageMarkerEmbeddings.Config(dim=dim).build()
            _init_random_params(self, seed=77)

    return _Harness()


def _build_multimodal_batch(
    grids: tuple[tuple[int, int], ...], seed: int, *, use_patch_indices: bool = False
):
    image_ids, image_types, feature_ids = build_image_token_layout(grids, span_start=0, vocab_size=64)
    tokens = torch.cat((torch.tensor([1, 2]), image_ids, torch.tensor([3, 4])))
    types = torch.cat((torch.full((2,), TEXT), image_types, torch.full((2,), TEXT)))
    indices = torch.cat((torch.full((2,), -1), feature_ids, torch.full((2,), -1)))
    if len(grids) > 1:
        boundary = 2 + image_types.tolist().index(3) + 1
        tokens = torch.cat((tokens[:boundary], torch.tensor([5, 6]), tokens[boundary:]))
        types = torch.cat((types[:boundary], torch.full((2,), TEXT), types[boundary:]))
        indices = torch.cat((indices[:boundary], torch.full((2,), -1), indices[boundary:]))
    gen = torch.Generator().manual_seed(seed)
    image_grid = torch.tensor(grids or ((1, 1),), dtype=torch.long)
    patches = pad_sequence(
        [torch.randn(int(h * w), 12, generator=gen) for h, w in image_grid.tolist()], batch_first=True
    )
    patch_indices = _build_patch_indices(*grids[0], ratio=3) if use_patch_indices else None
    return tokens, types, indices, image_grid, patches, patch_indices, gen


def _backward_pair(actual: torch.Tensor, expected: torch.Tensor, gen: torch.Generator) -> None:
    upstream = torch.randn(actual.shape, generator=gen).to(actual.dtype)
    (actual * upstream).sum().backward()
    (expected * upstream).sum().backward()


def _assert_param_grads(
    actual: nn.Module,
    ref: nn.Module,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    require_grad: bool = False,
    zero_prefixes: tuple[str, ...] = (),
) -> None:
    for (name, p_act), (ref_name, p_ref) in zip(actual.named_parameters(), ref.named_parameters(), strict=True):
        assert name == ref_name and (p_act.grad is None) == (p_ref.grad is None), name
        if require_grad:
            assert p_act.grad is not None, name
        if p_act.grad is not None:
            torch.testing.assert_close(p_act.grad, p_ref.grad, atol=atol, rtol=rtol, msg=name)
            if zero_prefixes and (zero_prefixes == ("*",) or name.startswith(zero_prefixes)):
                assert torch.count_nonzero(p_act.grad) == 0, name


class _NoToListTensor(torch.Tensor):
    def tolist(self):
        raise AssertionError("unexpected host-device sync via .tolist()")


@pytest.mark.parametrize(
    ("grids_list", "max_tokens"),
    [
        pytest.param([[7, 5], [2, 3], [1, 1]], 40, id="varying-padded"),
        pytest.param([[5, 5], [2, 2]], 10, id="truncated"),
        pytest.param([[0, 0], [3, 4]], 12, id="mixed-zero"),
        pytest.param([], 0, id="empty-zero"),
    ],
)
def test_vision_rope_batch_matches_reference_without_tolist(grids_list, max_tokens):
    grids = torch.tensor(grids_list, dtype=torch.long).reshape(-1, 2)
    expected_cos, expected_sin = _reference_rope_batch(grids, max_tokens, 8, 10000.0, torch.device("cpu"))
    actual_cos, actual_sin = _vision_rope_batch(
        grids.as_subclass(_NoToListTensor), max_tokens, 8, 10000.0, torch.device("cpu")
    )
    torch.testing.assert_close(actual_cos, expected_cos, rtol=0, atol=0)
    torch.testing.assert_close(actual_sin, expected_sin, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize(
    ("pattern", "raw_types"),
    [
        pytest.param("mixed", [-1, 0, 1, 2, 1, 2, 3, -1, 0, 2, 3, 5], id="mixed"),
        pytest.param("text-only", [-1] * 8, id="text-only"),
        pytest.param("batched-3d", [[-1, 0, 1, 2, 3], [0, 2, -1, 3, 1]], id="batched-3d"),
        pytest.param("empty", [], id="empty"),
    ],
)
def test_image_marker_embeddings_forward_and_backward_parity(dtype, pattern, raw_types):
    markers = _build_seeded(ImageMarkerEmbeddings.Config(dim=16), seed=11, scale=0.2)
    ref, gen = deepcopy(markers), torch.Generator().manual_seed(19)
    token_types = torch.tensor(raw_types, dtype=torch.long)
    hidden = torch.randn((*token_types.shape, 16), generator=gen).to(dtype)

    h_act, h_exp = hidden.clone().requires_grad_(), hidden.clone().requires_grad_()
    actual, expected = markers(h_act, token_types), _reference_markers(ref, h_exp, token_types)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    _backward_pair(actual, expected, gen)
    torch.testing.assert_close(h_act.grad, h_exp.grad, rtol=0, atol=0)
    tol = {"rtol": 1e-6, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 1e-2, "atol": 2e-2}
    _assert_param_grads(
        markers, ref, require_grad=True, zero_prefixes=("*",) if pattern in ("text-only", "empty") else (), **tol
    )


def test_vision_encoder_hoists_attention_mask_and_matches_2d_mask(monkeypatch):
    encoder = _build_encoder(dim=16, num_layers=32, num_heads=2, inter_dim=32, text_dim=24)
    grids = torch.tensor([[3, 4], [2, 3], [4, 2]], dtype=torch.long)
    patches = torch.randn(3, 12, 12, requires_grad=True)
    seen_masks: list[torch.Tensor] = []
    original_sdpa = F.scaled_dot_product_attention

    def spy_sdpa(q, k, v, **kwargs):
        seen_masks.append(kwargs["attn_mask"])
        return original_sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy_sdpa)
    output = encoder(patches, grids)
    assert len(seen_masks) == 32 and all(mask is seen_masks[0] for mask in seen_masks[1:])
    assert seen_masks[0].shape == (3, 1, 12, 12)
    output.sum().backward()
    assert patches.grad is not None and torch.isfinite(patches.grad).all()

    attn = _build_seeded(VisionAttention.Config(dim=16, num_heads=2), seed=42, scale=None, init_states=True)
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(2, 6, 16, generator=gen)
    valid = torch.arange(6)[None, :] < torch.tensor([6, 3])[:, None]
    mask_4d = valid[:, None, :, None] & valid[:, None, None, :]
    cos, sin = _vision_rope_batch(torch.tensor([[2, 3], [1, 3]], dtype=torch.long), 6, 4, 10000.0, x.device)
    x_2d, x_4d = x.clone().requires_grad_(), x.clone().requires_grad_()
    out_2d, out_4d = attn(x_2d, cos, sin, valid), attn(x_4d, cos, sin, mask_4d)
    torch.testing.assert_close(out_4d, out_2d, rtol=0, atol=0)
    up, params = torch.randn(out_2d.shape, generator=gen), tuple(attn.parameters())
    for g4, g2 in zip(
        torch.autograd.grad(out_4d, (x_4d, *params), up), torch.autograd.grad(out_2d, (x_2d, *params), up), strict=True
    ):
        torch.testing.assert_close(g4, g2, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("grids_list", "dtype"),
    [
        pytest.param([[4, 5]], torch.float32, id="single-nondivisible"),
        pytest.param([[6, 6], [6, 6]], torch.float32, id="multi-uniform"),
        pytest.param([[9, 6], [4, 5], [1, 1], [7, 2]], torch.float32, id="multi-varying"),
        pytest.param([[9, 6], [4, 5], [1, 1], [7, 2]], torch.bfloat16, id="multi-varying-bf16"),
        pytest.param([[0, 0], [3, 6]], torch.float32, id="multi-mixed-zero"),
        pytest.param([], torch.float32, id="zero-images"),
    ],
)
def test_image_aligner_vectorized_forward_backward_and_single_gemm(grids_list, dtype):
    aligner = _build_seeded(ImageAligner.Config(dim=12, text_dim=20, downsample_ratio=3), seed=31).to(dtype)
    ref, gen = deepcopy(aligner), torch.Generator().manual_seed(31)
    grids = torch.tensor(grids_list, dtype=torch.long).reshape(-1, 2)
    max_p = max((h * w for h, w in grids_list), default=0) + 4
    x = torch.randn(len(grids_list), max_p, 12, generator=gen).to(dtype)
    x_act, x_ref = x.clone().requires_grad_(), x.clone().requires_grad_()

    w1_calls, w2_calls = [], []
    hooks = (
        aligner.w1.register_forward_hook(lambda *_: w1_calls.append(1)),
        aligner.w2.register_forward_hook(lambda *_: w2_calls.append(1)),
    )
    try:
        actual = aligner(x_act, grids)
    finally:
        for h in hooks:
            h.remove()
    assert len(w1_calls) == 1 and len(w2_calls) == 1

    expected = _reference_aligner(ref, x_ref, grids)
    tol = {"atol": 1e-5, "rtol": 1e-5} if dtype == torch.float32 else {"atol": 2e-2, "rtol": 2e-2}
    param_tol = tol if dtype == torch.float32 else {"atol": 3e-2, "rtol": 3e-2}
    assert actual.shape == expected.shape and actual.dtype == dtype
    torch.testing.assert_close(actual, expected, **tol)

    _backward_pair(actual, expected, gen)
    torch.testing.assert_close(x_act.grad, x_ref.grad, **tol)
    for idx, (h, w) in enumerate(grids_list):
        valid_tokens = h * w
        assert torch.count_nonzero(x_act.grad[idx, valid_tokens:]) == 0
    _assert_param_grads(aligner, ref, require_grad=True, **param_tol)


@pytest.mark.parametrize(
    ("grids_list", "dtype"),
    [
        pytest.param([[7, 5], [3, 4], [2, 2]], torch.bfloat16, id="multi-varying-bf16"),
        pytest.param([], torch.float32, id="zero-images"),
    ],
)
def test_vision_encoder_bf16_and_zero_image_parity(grids_list, dtype):
    encoder = _build_encoder(dim=16, num_layers=4, num_heads=2, inter_dim=32, text_dim=24).to(dtype)
    ref, gen = deepcopy(encoder), torch.Generator().manual_seed(53)
    grids = torch.tensor(grids_list, dtype=torch.long).reshape(-1, 2)
    max_p = max((h * w for h, w in grids_list), default=6)
    patches = torch.randn(len(grids_list), max_p, 12, generator=gen).to(dtype)

    p_act, p_ref = patches.clone().requires_grad_(), patches.clone().requires_grad_()
    actual, expected = encoder(p_act, grids), _reference_encoder_forward(ref, p_ref, grids)
    tol = {"atol": 1e-5, "rtol": 1e-5} if dtype == torch.float32 else {"atol": 2e-2, "rtol": 2e-2}
    param_tol = tol if dtype == torch.float32 else {"atol": 3e-2, "rtol": 3e-2}
    assert actual.shape == expected.shape and actual.dtype == dtype
    torch.testing.assert_close(actual, expected, **tol)
    _backward_pair(actual, expected, gen)
    torch.testing.assert_close(p_act.grad, p_ref.grad, **tol)
    _assert_param_grads(encoder, ref, **param_tol)


@pytest.mark.parametrize(
    ("grids", "use_patch_indices", "extra_batch_dim"),
    [
        pytest.param((), False, False, id="text-dummy"),
        pytest.param(((4, 5),), False, False, id="single-nondivisible"),
        pytest.param(((4, 5),), True, False, id="graph-patch-indices"),
        pytest.param(((6, 6), (3, 3), (4, 5)), False, False, id="multi-varying"),
        pytest.param(((3, 6), (4, 5)), False, True, id="batched-4d-pixels"),
    ],
)
def test_multimodal_scatter_visual_features_forward_and_backward_parity(
    monkeypatch, grids, use_patch_indices, extra_batch_dim
):
    model = _build_tiny_multimodal(dim=16, vocab_size=64, num_layers=2)
    ref = deepcopy(model)
    tokens, types, indices, image_grid, patches, patch_indices, gen = _build_multimodal_batch(
        grids, seed=97, use_patch_indices=use_patch_indices
    )
    pixel_input = patches.unsqueeze(0) if extra_batch_dim else patches
    grid_input = image_grid.unsqueeze(0) if extra_batch_dim else image_grid

    with monkeypatch.context() as mp:
        mp.setattr(torch, "nonzero", lambda *_, **__: (_ for _ in ()).throw(AssertionError("unexpected nonzero sync")))
        actual, image_mask = model._modality_inputs(
            tokens,
            pixel_values=pixel_input,
            image_grid=grid_input,
            image_feature_indices=indices,
            token_types=types,
            image_patch_indices=patch_indices,
        )

    ref_hidden = _reference_markers(ref.image_marker_embeddings, ref.tok_embeddings(tokens), types)
    ref_visual = _reference_encoder_forward(ref.vision_encoder, patches, image_grid, patch_indices=patch_indices)
    if use_patch_indices:
        ref_feats = ref_visual.index_select(0, indices.clamp_min(0)).to(ref_hidden.dtype)
        expected = torch.where(indices.unsqueeze(-1) >= 0, ref_feats, ref_hidden)
    else:
        ratio = ref.vision_encoder.aligner.downsample_ratio
        counts = ((image_grid[:, 0].to(torch.long) + ratio - 1) // ratio) * (
            (image_grid[:, 1].to(torch.long) + ratio - 1) // ratio
        )
        flat_visual = torch.cat([feat[: int(c)] for feat, c in zip(ref_visual, counts.tolist(), strict=True)], dim=0)
        expected = scatter_image_features(ref_hidden, flat_visual, indices)

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(image_mask, types >= 0)
    _backward_pair(actual, expected, gen)
    _assert_param_grads(model, ref, zero_prefixes=() if grids else ("vision_encoder.",))


def test_multimodal_zero_image_empty_batch_preserves_zero_vision_gradients():
    model = _build_tiny_multimodal(dim=16, vocab_size=64, num_layers=2)
    tokens, types, indices = torch.tensor([1, 2, 3, 4]), torch.full((4,), TEXT), torch.full((4,), -1)
    actual, image_mask = model._modality_inputs(
        tokens,
        pixel_values=torch.empty((0, 9, 12)),
        image_grid=torch.empty((0, 2), dtype=torch.long),
        image_feature_indices=indices,
        token_types=types,
    )
    torch.testing.assert_close(actual, model.tok_embeddings(tokens), rtol=0, atol=0)
    assert not image_mask.any()
    actual.square().sum().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        if name.startswith(("vision_encoder.", "image_marker_embeddings.")):
            assert torch.count_nonzero(param.grad) == 0, name


def test_multimodal_graph_symbolic_trace_replays_dynamic_shapes():
    from torch._dynamo.decorators import mark_unbacked
    from torch.fx.experimental.proxy_tensor import make_fx

    model = _build_tiny_multimodal(dim=16, vocab_size=64, num_layers=2)
    model.eval()

    def _run(tokens, pv, grid, idx, tt, pi):
        return model._modality_inputs(
            tokens, pixel_values=pv, image_grid=grid, image_feature_indices=idx, token_types=tt, image_patch_indices=pi
        )[0]

    def _make_sample(h: int, w: int, seed: int):
        image_ids, image_types, feature_ids = build_image_token_layout(((h, w),), span_start=2, vocab_size=64)
        pad, gen = 32 - image_ids.numel(), torch.Generator().manual_seed(seed)
        return (
            F.pad(image_ids, (0, pad), value=1),
            torch.randn(1, h * w, 12, generator=gen),
            torch.tensor([[h, w]], dtype=torch.long),
            F.pad(feature_ids, (0, pad), value=-1),
            F.pad(image_types, (0, pad), value=TEXT),
            _build_patch_indices(h, w, ratio=3),
        )

    sample1 = _make_sample(4, 5, seed=1)
    mark_unbacked(sample1[1], 1)
    mark_unbacked(sample1[5], 0)
    traced = make_fx(_run, tracing_mode="symbolic", _allow_non_fake_inputs=True)(*sample1)
    sample2 = _make_sample(6, 7, seed=2)
    torch.testing.assert_close(traced(*sample2), _run(*sample2), rtol=0, atol=0)
