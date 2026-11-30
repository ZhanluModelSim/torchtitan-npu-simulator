# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch import nn
from torch.distributed.tensor import DTensor
from torchtitan.components.checkpointer.base import ModelWrapper
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.lora import get_lora_grouped_linear
from torchtitan.models.common.moe.sharding import routed_expert_linear_sharding_config

from torchtitan_npu.extensions.experiment.moe_offload.packed_experts import packed_projection_class
from torchtitan_npu.models.deepseek_v4_1.packed_checkpoint import PackedExpertCheckpoint
from torchtitan_npu.models.deepseek_v4_1.packed_loading import PACKED_KEY


def _checkpoint(root):
    tensors = {}
    for expert in range(4):
        for part, number in (("w1", 1), ("w2", 2), ("w3", 3)):
            name = f"layers.0.ffn.experts.{expert}.{part}"
            marker = 10 * expert + number
            tensors[name + ".weight"] = torch.full((32, 16), marker, dtype=torch.int8)
            tensors[name + ".scale"] = torch.full((32, 1), 100 + marker, dtype=torch.uint8)
    save_file(tensors, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )


@patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
def _ep2_shard_worker(rank, root, world_size, broken=False):
    dist.init_process_group(
        "gloo",
        init_method=(Path(root) / "gloo").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        ctx = ParallelismContext(
            dp_replicate=1,
            dp_shard=world_size,
            cp=1,
            tp=1,
            pp=1,
            ep=2,
            world_size=world_size,
            enable_sequence_parallel=False,
        )
        cls = packed_projection_class(get_lora_grouped_linear(GroupedLinear))
        options = dict(
            group_size=4,
            in_features=32,
            out_features=32,
            rank=4,
            alpha=8,
            sharding_config=routed_expert_linear_sharding_config(enable_ep=True),
        )
        with torch.device("meta"):
            experts = nn.ModuleDict(
                {"w13": cls.Config(**options, num_linears=2).build(), "w2": cls.Config(**options).build()}
            )
        with ctx.activate_spmd():
            for projection in experts.values():
                projection._parallelize(ctx)
        experts.to_empty(device="cpu")
        ffn = nn.ModuleDict({"routed_experts": experts})
        model = nn.ModuleDict({"layers": nn.ModuleList([nn.ModuleDict({"feed_forward": ffn})])})
        wrapped = ModelWrapper(model)
        packed = {name: value for name, value in wrapped.state_dict().items() if PACKED_KEY.fullmatch(name)}
        assert len(packed) == 4
        for name, tensor in packed.items():
            assert not isinstance(tensor, DTensor)
            assert tensor.shape[0] == 2
            assert tensor.data_ptr() == model.get_parameter(name).data_ptr()
        manager = PackedExpertCheckpoint.__new__(PackedExpertCheckpoint)
        if broken:
            for tensor in packed.values():
                tensor.zero_()
            with pytest.raises(ValueError, match=r"experts\.3\.w2\.weight"):
                manager._hf_base_tensors(wrapped, root)
            assert all(not tensor.any() for tensor in packed.values())
            return
        remaining = manager._hf_base_tensors(wrapped, root)
        assert all(not PACKED_KEY.fullmatch(key) for key in remaining)
        for local in range(2):
            expert = 2 * (rank % 2) + local
            for part, number in (("w13", 1), ("w13", 3), ("w2", 2)):
                module = experts[part]
                at = (local, number // 2) if part == "w13" else local
                assert (module.weight[at] == 10 * expert + number).all()
                assert (module.weight_scale[at] == 100 + 10 * expert + number).all()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_ep2_hf_rows_reach_native_model_wrapper(tmp_path, world_size):
    _checkpoint(tmp_path)
    mp.spawn(_ep2_shard_worker, args=(str(tmp_path), world_size), nprocs=world_size)


def test_packed_full_checkpoint_rejected_before_setup(tmp_path):
    config = PackedExpertCheckpoint.Config(
        initial_load_path=str(tmp_path), initial_load_in_hf=True, periodic_save_adapter_only=False
    )
    with pytest.raises(ValueError, match="adapter-only"):
        PackedExpertCheckpoint(config)


def test_broken_hf_shard_preserves_target(tmp_path):
    from torchtitan_npu.models.deepseek_v4_1.packed_loading import load_packed_expert_state

    _checkpoint(tmp_path)
    index = tmp_path / "model.safetensors.index.json"
    content = json.loads(index.read_text())
    del content["weight_map"]["layers.0.ffn.experts.3.w2.weight"]
    index.write_text(json.dumps(content))
    target = torch.zeros((4, 32, 16), dtype=torch.int8)
    with pytest.raises((ValueError, KeyError)):
        load_packed_expert_state({"layers.0.feed_forward.routed_experts.w2.weight": target}, tmp_path)
    assert not target.any()


def test_ep2_rejects_missing_peer_shard_before_either_rank_copies(tmp_path):
    _checkpoint(tmp_path)
    index = tmp_path / "model.safetensors.index.json"
    content = json.loads(index.read_text())
    del content["weight_map"]["layers.0.ffn.experts.3.w2.weight"]
    index.write_text(json.dumps(content))
    mp.spawn(_ep2_shard_worker, args=(str(tmp_path), 2, True), nprocs=2)


def test_external_scale_restore_validates_before_copy():
    cls = packed_projection_class(get_lora_grouped_linear(GroupedLinear))
    with torch.device("meta"):
        projection = cls.Config(group_size=2, in_features=32, out_features=32, rank=4, alpha=8).build()
    projection.to_empty(device="cpu")
    projection.weight_scale.fill_(127)
    with pytest.raises(ValueError, match="E8M0"):
        projection.load_state_dict({"weight_scale": torch.zeros_like(projection.weight_scale)}, strict=False)
    assert (projection.weight_scale == 127).all()
