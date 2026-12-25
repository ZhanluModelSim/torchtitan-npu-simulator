# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared flat n-gram row storage for both A8 backbones."""

import torch
from torch import nn
from torchtitan.protocols.module import Module

from torchtitan_npu.models.omni100t.host_engram import OmniHostTable


class _DenseTable(nn.Embedding, Module):
    """Dense reference storage for small numerical comparisons."""


def make_table(rows: int, width: int, host_engram: bool, *, std: float = 0.02) -> Module:
    table = (
        OmniHostTable(OmniHostTable.Config(capacity=rows, num_heads=1, head_dim=width))
        if host_engram
        else _DenseTable(rows, width)
    )
    nn.init.normal_(table.weight, std=std)
    return table


def lookup_table(table: Module, flat_ids: torch.Tensor) -> torch.Tensor:
    # Both models apply the per-head offsets before routing the requests.
    return table(flat_ids)
