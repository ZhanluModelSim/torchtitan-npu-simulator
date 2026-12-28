# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Independent expected rows for interleaved and jointly flattened global axes."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torchtitan_simulator.rank_table import build_rank_table


class _Mesh:
    def __init__(self, names, ranks):
        self.mesh_dim_names = names
        self.mesh = ranks

    def __getitem__(self, name):
        return SimpleNamespace(get_group=lambda: SimpleNamespace(group_name=f"pg_{name}"))


def _dims(ranks):
    return SimpleNamespace(
        world_size=8,
        pp=1,
        dp_replicate=1,
        dp_shard=2,
        cp=2,
        tp=2,
        ep=1,
        _global_meshes={
            "dataloading": _Mesh(("batch", "cp", "tp"), ranks),
            "loss": _Mesh(("loss_mesh",), ranks[:, :, 1].flatten()),
            "dense": _Mesh(("dp_shard", "cp", "tp"), ranks),
        },
    )


def test_flattening_preserves_axis_and_slot_order():
    ranks = torch.tensor([[[6, 2], [0, 3]], [[1, 4], [5, 7]]])
    table = build_rank_table(_dims(ranks))
    ranks.zero_()
    assert table.groups["tp"].tolist() == [[6, 2], [0, 3], [1, 4], [5, 7]]
    assert table.groups["cp"].tolist() == [[6, 0], [2, 3], [1, 5], [4, 7]]
    assert table.groups["dp_shard"].tolist() == [[6, 1], [2, 4], [0, 5], [3, 7]]
    assert table.groups["fsdp"].tolist() == [[6, 0, 1, 5], [2, 3, 4, 7]]
    assert table.groups["loss_mesh"].tolist() == [[6, 0, 1, 5], [2, 3, 4, 7]]
    assert table.axes["fsdp"] == ("dp_shard", "cp")
    assert table.axes["loss_mesh"] == ("batch", "cp")
    assert table.dim_by_group_name["pg_loss_mesh"] == "loss_mesh"
    assert table.dim_degrees["dp_shard"] == 2 and "fsdp" not in table.dim_degrees
    assert table.coordinates(4)["loss_mesh"] == 2
    assert table.to_dict()["rank_coordinates"]["4"]["tp"] == 1
    for matrix in table.groups.values():
        assert matrix.dtype == np.int32 and matrix.flags.c_contiguous
        with pytest.raises(ValueError):
            matrix.setflags(write=True)


@pytest.mark.parametrize("last", [-1, 0, 8, 2**32 + 7])
def test_reject_bad_rank_before_int32_conversion(last):
    ranks = torch.arange(8)
    ranks[-1] = last
    with pytest.raises(ValueError, match="mesh"):
        build_rank_table(_dims(ranks.view(2, 2, 2)))
