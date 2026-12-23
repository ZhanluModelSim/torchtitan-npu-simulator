# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for the Qwen context-parallel metadata boundary."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import spmd_types as spmd
import torch
from torchtitan.config import CompileConfig, ParallelismConfig, TrainingConfig
from torchtitan.distributed.parallel_dims import MeshAxisName
from torchtitan.models.common.attention import VarlenMetadata

from torchtitan_npu.models.qwen3_5 import model_registry
from torchtitan_npu.override.qwen3_5 import parallelize
from torchtitan_npu.patches.torchtitan.distributed.varlen_cp import CPVarlenMetadata

pytestmark = pytest.mark.cpu


class _Mesh:
    def __init__(self, size=2, rank=1):
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def get_local_rank(self):
        return self._rank


def test_build_sequence_metadata_caches_cpu_lengths():
    varlen = SimpleNamespace(cu_seq_q=torch.tensor([0, 3, 8], dtype=torch.int32))
    metadata = parallelize.build_sequence_metadata(varlen, _Mesh(), batch=1, length=8)

    assert metadata.cu_seqlens.dtype == torch.int64
    assert metadata.cu_seqlens.device.type == "cpu"
    assert torch.equal(metadata.cu_seqlens, torch.tensor([0, 3, 8], dtype=torch.int64))
    assert torch.equal(metadata.cu_seqlens_cpu, metadata.cu_seqlens)
    assert torch.equal(metadata.actual_seq_qlen, torch.tensor([3, 8], dtype=torch.int64))
    assert metadata.actual_seq_qlen_host == [3, 8]


def test_prepare_sequence_metadata_replaces_varlen_input():
    varlen = SimpleNamespace(cu_seq_q=torch.tensor([0, 2, 5], dtype=torch.int32))
    args = (torch.empty(1, 5, 4),)
    module = SimpleNamespace(context_parallel_mesh=_Mesh(size=1, rank=0))

    returned_args, returned_kwargs = parallelize.prepare_sequence_metadata(module, args, {"attention_masks": varlen})

    assert returned_args is args
    assert isinstance(returned_kwargs["attention_masks"], parallelize.QwenCPMetadata)
    assert torch.equal(returned_kwargs["attention_masks"].actual_seq_qlen, torch.tensor([2, 5]))


def test_shard_local_heads_selects_rank_chunk():
    tensor = torch.arange(8).view(4, 2)
    shard = parallelize.shard_local_heads(tensor, _Mesh(size=2, rank=1))
    assert torch.equal(shard, tensor[2:])


def _dispatcher():
    return SimpleNamespace(
        _cp_shard=lambda inputs, labels, kwargs, **mesh: (inputs, labels, dict(kwargs, dispatched=mesh))
    )


@pytest.mark.parametrize("attention_masks", [None, {}, {"quadratic_attention": None}, object()])
def test_qwen_adapter_preserves_generic_masks_for_pinned_dispatcher(attention_masks):
    model = _dispatcher()
    parallelize._install_qwen_cp_shard(model)
    tokens = torch.arange(8).reshape(1, 8)
    labels = tokens + 1
    mesh = object()
    cfg = ParallelismConfig(context_parallel_load_balancer="headtail")

    result, returned_labels, kwargs = model._cp_shard(
        tokens, labels, {"attention_masks": attention_masks, "other": 3}, cp_mesh=mesh, parallelism=cfg
    )

    assert result is tokens and returned_labels is labels
    assert kwargs["attention_masks"] is attention_masks
    assert kwargs["other"] == 3
    assert kwargs["dispatched"] == {"cp_mesh": mesh, "parallelism": cfg}


@pytest.mark.parametrize("layout", ["ptrr", "doc_chunk", "zigzag"])
def test_varlen_cannot_silently_inherit_a_different_models_layout(layout):
    model = _dispatcher()
    offsets = torch.tensor([0, 8], dtype=torch.int32)
    metadata = VarlenMetadata(offsets, offsets, 8, 8)
    parallelize._install_qwen_cp_shard(model)
    labels = tokens = torch.arange(8).reshape(1, 8)
    parallel = ParallelismConfig(context_parallel_load_balancer=layout)

    with pytest.raises(ValueError, match=layout):
        model._cp_shard(tokens, labels, {"attention_masks": metadata}, cp_mesh=object(), parallelism=parallel)


def test_single_varlen_metadata_keeps_its_type_through_the_adapter():
    model = _dispatcher()
    parallelize._install_qwen_cp_shard(model)
    offsets = torch.tensor([0, 3, 8], dtype=torch.int32)
    original = VarlenMetadata(offsets, offsets, 5, 5)
    mesh = SimpleNamespace(ndim=1, size=lambda: 1, get_local_rank=lambda: 0)
    tokens = torch.arange(8).reshape(1, 8)
    kwargs = {"attention_masks": original, "positions": tokens}

    _, _, forwarded = model._cp_shard(
        tokens,
        tokens,
        kwargs,
        cp_mesh=mesh,
        parallelism=ParallelismConfig(context_parallel_load_balancer=None),
    )

    assert kwargs["attention_masks"] is original
    assert forwarded["positions"] is tokens
    mask = forwarded["attention_masks"]
    assert isinstance(mask, CPVarlenMetadata)
    assert mask.cu_seq_q.tolist() == mask.cu_seq_k.tolist() == [0, 3, 8]
    assert mask.k_global_gather_indices.tolist() == list(range(8))


def test_per_consumer_mask_cache_does_not_conflate_different_boundaries():
    model = _dispatcher()
    parallelize._install_qwen_cp_shard(model)
    mesh = SimpleNamespace(ndim=1, size=lambda: 1, get_local_rank=lambda: 0)
    tokens = torch.arange(8).reshape(1, 8)
    offsets_a = torch.tensor([0, 3, 8], dtype=torch.int32)
    offsets_b = torch.tensor([0, 5, 8], dtype=torch.int32)
    first = VarlenMetadata(offsets_a, offsets_a, 5, 5)
    second = VarlenMetadata(offsets_b, offsets_b, 5, 5)
    input_masks = {"quadratic_attention": first, "deltanet": second, "unused": None}

    _, _, forwarded = model._cp_shard(
        tokens,
        tokens,
        {"attention_masks": input_masks},
        cp_mesh=mesh,
        parallelism=ParallelismConfig(context_parallel_load_balancer=None),
    )

    masks = forwarded["attention_masks"]
    assert masks["quadratic_attention"].cu_seq_q.tolist() == [0, 3, 8]
    assert masks["deltanet"].cu_seq_q.tolist() == [0, 5, 8]
    assert masks["unused"] is None
    assert input_masks["quadratic_attention"] is first
    assert input_masks["deltanet"] is second


def test_forward_metadata_conversion_preserves_other_consumer_entries():
    tokens = torch.arange(8).reshape(1, 8)
    module = SimpleNamespace(context_parallel_mesh=None)
    offsets = torch.tensor([0, 2, 8], dtype=torch.int32)
    mask = VarlenMetadata(offsets, offsets, 6, 6)
    other = object()
    local = parallelize.build_sequence_metadata(mask, None, batch=1, length=8)

    args, kwargs = parallelize.prepare_sequence_metadata(
        module,
        (tokens,),
        {"attention_masks": {"already_local": local, "quadratic_attention": mask, "other": other, "unused": None}},
    )

    assert args[0] is tokens
    assert kwargs["attention_masks"]["already_local"] is local
    assert kwargs["attention_masks"]["other"] is other
    assert kwargs["attention_masks"]["unused"] is None
    assert kwargs["attention_masks"]["quadratic_attention"].actual_seq_qlen.tolist() == [2, 8]


@pytest.fixture
def spmd_annotations(monkeypatch):
    """Record type assertions below the real upstream Qwen validator."""
    from torchtitan.models.qwen3_5 import model as qwen_model
    from torchtitan.models.qwen3_5 import sharding

    calls = []

    def record(tensor, mesh_types):
        calls.append((tensor, mesh_types))

    monkeypatch.setattr(sharding.spmd, "assert_type", record)
    assert qwen_model.annotate_qwen35_input_spmd_types is sharding.annotate_qwen35_input_spmd_types
    return qwen_model.annotate_qwen35_input_spmd_types, calls


def _annotate(annotate, masks, *, positions=None, grid=None):
    annotate(
        attention_masks=masks,
        mrope_positions=positions,
        grid_thw=grid,
        pixel_values=None,
        pixel_values_videos=None,
        grid_thw_videos=None,
    )


@pytest.mark.parametrize("converted", [False, True])
def test_spmd_annotation_accepts_local_masks_without_typing_ragged_offsets(spmd_annotations, converted):
    offsets = torch.tensor([0, 3, 8], dtype=torch.int32)
    global_mask = VarlenMetadata(offsets, offsets, 5, 5)
    if converted:
        local_mask = parallelize.build_sequence_metadata(global_mask, None, batch=1, length=8)
    else:
        mesh = SimpleNamespace(ndim=1, size=lambda: 2, get_local_rank=lambda: 1)
        local_mask = CPVarlenMetadata.from_global(global_mask, mesh, 1, 8)
    masks = {"quadratic_attention": local_mask, "deltanet": local_mask}
    positions = torch.arange(24).reshape(1, 8, 3)
    grid = torch.tensor([[1, 2, 3]])
    annotate, calls = spmd_annotations

    _annotate(annotate, masks, positions=positions, grid=grid)

    [(seen_positions, position_layout), (seen_grid, grid_layout)] = calls
    assert seen_positions is positions
    assert seen_grid is grid
    assert position_layout == {MeshAxisName.DP: spmd.S(0), MeshAxisName.TP: spmd.R}
    assert grid_layout == {MeshAxisName.DP: spmd.V, MeshAxisName.TP: spmd.I}
    assert masks == {"quadratic_attention": local_mask, "deltanet": local_mask}


@pytest.mark.parametrize("local_quadratic", [False, True])
def test_spmd_annotation_keeps_upstream_gdn_varlen_types(spmd_annotations, local_quadratic):
    offsets = torch.tensor([0, 2, 7, 8], dtype=torch.int32)
    global_mask = VarlenMetadata(offsets, offsets, 5, 5)
    quadratic = (
        parallelize.build_sequence_metadata(global_mask, None, batch=1, length=8) if local_quadratic else global_mask
    )
    masks = {"quadratic_attention": quadratic, "deltanet": global_mask}
    annotate, calls = spmd_annotations

    _annotate(annotate, masks)

    [(annotated_offsets, layout)] = calls
    assert annotated_offsets is offsets
    assert layout == {MeshAxisName.DP: spmd.V, MeshAxisName.TP: spmd.R}
    assert masks["deltanet"] is global_mask and masks["quadratic_attention"] is quadratic


@pytest.mark.parametrize(
    "entrypoint",
    [parallelize.parallelize_qwen3_5_npu, parallelize.parallelize_qwen3_5_cp],
    ids=["npu-dispatcher", "cp-entrypoint"],
)
@pytest.mark.parametrize(
    ("ep", "tp", "vision", "error"),
    [
        pytest.param(True, False, False, "Expert Parallel", id="expert-parallel"),
        pytest.param(False, True, False, "Tensor Parallel", id="tensor-parallel"),
        pytest.param(False, False, True, "multimodal attention masks", id="vision"),
    ],
)
def test_unsupported_qwen_cp_modes_fail_before_installing_sharding(entrypoint, ep, tp, vision, error):
    spec = model_registry("debugmodel", attn_backend="varlen")
    with torch.device("meta"):
        model = spec.model.build()
    if not vision:
        model.vision_encoder = None
    original_shard = model._cp_shard
    flags = SimpleNamespace(cp_enabled=True, tp_enabled=tp, ep_enabled=ep)

    with (
        patch.object(parallelize, "apply_fsdp_to_decoder") as fsdp_decoder,
        patch.object(parallelize, "apply_fsdp_to_vision_encoder") as fsdp_vision,
        pytest.raises(NotImplementedError, match=error),
    ):
        entrypoint(
            model,
            parallel_dims=flags,
            training=TrainingConfig(),
            parallelism=ParallelismConfig(spmd_backend="partial_dtensor"),
            compile_config=CompileConfig(),
            ac_config=None,
        )

    fsdp_decoder.assert_not_called()
    fsdp_vision.assert_not_called()
    assert model._cp_shard == original_shard
    assert getattr(model, "context_parallel_mesh", None) is None


@pytest.mark.parametrize("replicate", [False, True])
def test_qwen_non_cp_keeps_vision_replicated_across_pipeline_stages(replicate):
    spec = model_registry("debugmodel", attn_backend="varlen")
    with torch.device("meta"):
        model = spec.model.build()
    mesh_names = ["dp_replicate", "fsdp"] if replicate else ["fsdp"]
    mesh = object()

    def get_mesh(names):
        assert names == mesh_names
        return mesh

    dims = SimpleNamespace(
        cp_enabled=False,
        tp_enabled=False,
        ep_enabled=False,
        ep=1,
        pp_enabled=True,
        dp_replicate_enabled=replicate,
        get_mesh=get_mesh,
    )
    training = TrainingConfig(mixed_precision_param="bfloat16", mixed_precision_reduce="float32")
    with (
        patch.object(parallelize, "apply_fsdp_to_decoder") as fsdp_decoder,
        patch.object(parallelize, "apply_fsdp_to_vision_encoder") as fsdp_vision,
    ):
        result = spec.parallelize_fn(
            model,
            parallel_dims=dims,
            training=training,
            parallelism=ParallelismConfig(spmd_backend="partial_dtensor"),
            compile_config=CompileConfig(),
            ac_config=None,
        )

    assert result is model
    assert model.vision_encoder is not None
    fsdp_decoder.assert_called_once()
    fsdp_vision.assert_called_once()
    assert fsdp_decoder.call_args.args == (model, mesh)
    assert fsdp_vision.call_args.args == (model.vision_encoder, mesh)
    assert fsdp_decoder.call_args.kwargs["pp_enabled"] is True
    assert fsdp_vision.call_args.kwargs["pp_enabled"] is False
    for kwargs in (fsdp_vision.call_args.kwargs, fsdp_decoder.call_args.kwargs):
        assert kwargs["param_dtype"] == torch.bfloat16
        assert kwargs["reduce_dtype"] == torch.float32
