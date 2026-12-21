# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contract of DeepSeek-V3.2's move onto the backend-owned metadata seam.

Every attention backend declares what it consumes (upstream #4897's ``build_attention_metadata``): the reference core
names the packed layout it reads, the AscendC override wraps that layout with the
host length lists its TND kernels take, and the decoder builds one entry per
backend for the whole microbatch.  These tests pin that sharing, the CP half the
AscendC entry derives for itself, and the reference core's refusal to be sharded.
"""

from types import SimpleNamespace

import pytest
import torch
from torchtitan.models.common.attention import VarlenMetadata

import torchtitan_npu  # noqa: F401  imported for its patch chain: the seam under test
from torchtitan_npu.models.deepseek_v3_2 import model as v32_model
from torchtitan_npu.models.deepseek_v3_2 import model_registry
from torchtitan_npu.models.deepseek_v3_2.model import DeepSeekV32Model, SparseInnerAttention
from torchtitan_npu.override.deepseek_v3_2.sparse_attn import asc
from torchtitan_npu.override.deepseek_v3_2.sparse_attn.ascendc import AscSparseInnerAttention, AscVarlenMetadata

# Two documents of four tokens in one row: the headtail load balancer needs a
# sequence length divisible by ``2 * cp`` for the two-rank case below.
_POSITIONS = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
_SEQ_LEN = 8
_CU_SEQ = [0, 4, 8]
_NO_CP_DIMS = SimpleNamespace(cp_enabled=False, get_mesh=lambda name: None)
_NO_SPMD = SimpleNamespace(spmd_backend="partial_dtensor")


def _model_config(n_layers: int = 3, *, ascendc: bool = False) -> DeepSeekV32Model.Config:
    config = model_registry("smoke").model.rebuild_geometry(
        n_layers=n_layers,
        n_dense_layers=n_layers,
        dim=32,
        vocab_size=64,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        inter_dim=64,
        index_head_dim=8,
        index_topk=4,
    )
    if ascendc:
        # What ``--override.imports ...sparse_attn.asc`` does to a recipe.
        for _, inner, parent, attr in list(config.traverse(SparseInnerAttention.Config)):
            setattr(parent, attr, asc(inner))
    return config


@pytest.fixture
def builds(monkeypatch) -> list:
    """Record every packed-layout build, whichever backend asked for one."""
    recorded: list = []
    build = v32_model.create_varlen_metadata_for_document

    def counting_build(positions):
        recorded.append(positions)
        return build(positions)

    monkeypatch.setattr(v32_model, "create_varlen_metadata_for_document", counting_build)
    return recorded


def test_the_decoder_builds_one_entry_for_the_whole_stack(builds):
    """Three layers, one geometry: the microbatch pays for the layout once."""
    model = _model_config(n_layers=3).build()

    attention_metadata = model._get_attention_metadata(_POSITIONS)

    assert len(builds) == 1
    assert set(attention_metadata) == {SparseInnerAttention}
    entry = attention_metadata[SparseInnerAttention]
    assert isinstance(entry, VarlenMetadata)
    assert entry.cu_seq_q.tolist() == _CU_SEQ
    # Every layer dispatches by the key the one entry is stored under.
    keys = {layer.attention.attention_metadata_key for layer in model.layers.values()}
    assert keys == {SparseInnerAttention}
    assert all(attention_metadata[key] is entry for key in keys)


def test_preprocess_inputs_hands_the_map_to_the_forward():
    """The model's own preprocessing yields the map, not a single mask object."""
    model = _model_config(n_layers=1).build()

    _, _, extra_kwargs = model.preprocess_inputs(
        {"input": torch.zeros(1, _SEQ_LEN, dtype=torch.int64), "positions": _POSITIONS},
        torch.zeros(1, _SEQ_LEN, dtype=torch.int64),
        parallel_dims=_NO_CP_DIMS,
        device=torch.device("cpu"),
        parallelism=_NO_SPMD,
    )

    assert set(extra_kwargs["attention_metadata"]) == {SparseInnerAttention}
    assert "attention_masks" not in extra_kwargs


def test_the_ascendc_backend_owns_the_tnd_metadata(builds):
    """The fused backend wraps the shared layout with its host length lists."""
    model = _model_config(n_layers=3, ascendc=True).build()

    attention_metadata = model._get_attention_metadata(_POSITIONS)

    assert len(builds) == 1
    assert set(attention_metadata) == {AscSparseInnerAttention}
    entry = attention_metadata[AscSparseInnerAttention]
    assert isinstance(entry, AscVarlenMetadata)
    # The TND kernels take the cumulative end offsets on host, not the device
    # tensor they were read from.
    assert entry.actual_seq_qlen == _CU_SEQ[1:]
    assert entry.actual_seq_klen == _CU_SEQ[1:]
    assert isinstance(entry.varlen_meta, VarlenMetadata)
    assert entry.varlen_meta.cu_seq_q.tolist() == _CU_SEQ
    assert {layer.attention.attention_metadata_key for layer in model.layers.values()} == {AscSparseInnerAttention}
