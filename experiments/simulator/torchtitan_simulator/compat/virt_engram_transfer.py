# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit host-to-device Engram row transfer boundary (``simulator::engram_h2d``).

Replaces bare ``aten._to_copy.default`` on host-resident Engram row buffers so
cross-device ``cpu -> meta`` row transfers record as explicit ``h2d`` transfer
nodes in the captured graph rather than device-compute ``_to_copy`` ops.
"""

import torch


@torch.library.custom_op("simulator::engram_h2d", mutates_args=())
def engram_h2d(host_rows: torch.Tensor, target_device: str, layer: str = "") -> torch.Tensor:
    return host_rows.to(device=target_device)


@engram_h2d.register_fake
def _engram_h2d_meta(host_rows: torch.Tensor, target_device: str, layer: str = "") -> torch.Tensor:
    return torch.empty_like(host_rows, device=target_device)


__all__ = ["engram_h2d"]
