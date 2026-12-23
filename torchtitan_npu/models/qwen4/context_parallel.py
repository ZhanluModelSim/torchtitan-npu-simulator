# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sequence and head exchanges for Qwen4 context parallelism."""

import torch
from torch.distributed.tensor import DTensor, Shard


def shard_local_heads(tensor, mesh):
    return tensor.chunk(mesh.size(), 0)[mesh.get_local_rank()].contiguous()


def sequence_to_head_shard(tensor, mesh, head_dim):
    tensor = DTensor.from_local(tensor, mesh, (Shard(1),), run_check=False)
    return tensor.redistribute(placements=(Shard(head_dim),)).to_local()


def head_to_sequence_shard(tensor, mesh, head_dim):
    tensor = DTensor.from_local(tensor, mesh, (Shard(head_dim),), run_check=False)
    return tensor.redistribute(placements=(Shard(1),)).to_local()


def exchange_sequence_heads(tensors, mesh, head_dim):
    degree = mesh.size()
    shards = [tensor.chunk(degree, head_dim) for tensor in tensors]
    packed = torch.cat([part[rank] for rank in range(degree) for part in shards], head_dim)
    packed = sequence_to_head_shard(packed, mesh, head_dim)
    return packed.split([part[0].size(head_dim) for part in shards], head_dim)
