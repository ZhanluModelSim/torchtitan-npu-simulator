# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Keep fixed remote expert rows packed and send trainable LoRA gradients to their owners."""

import torch
import torch.distributed as dist
from torch.distributed._functional_collectives import all_to_all_single_autograd

PROJECTIONS = ("w13", "w2")
ADAPTER_NAMES = tuple(f"{name}.{factor}.weight" for name in PROJECTIONS for factor in ("lora_a", "lora_b"))
PACKED_NAMES = tuple(f"{name}.{field}" for name in PROJECTIONS for field in ("weight", "weight_scale"))


def _local(parameter):
    return parameter.to_local() if hasattr(parameter, "to_local") else parameter


class PackedReplicaBank:
    def __init__(self, layout, group):
        self.layout = layout
        self.group = group
        if layout.world != dist.get_world_size(group):
            raise ValueError("Replica placement must cover the expert-parallel group")
        send, receive, self.out_splits, self.in_splits = layout.transfers(dist.get_rank(group))
        self.send = send
        self.receive = receive
        self._indices = None
        self.packed_revision = None
        self.packed_rows = {}

    def _rows(self, local, *, trainable=False, fill=0):
        layout = self.layout
        if local.shape[0] != layout.local_experts:
            raise ValueError("Replica exchange requires one owner-local expert axis")
        if self._indices is None or self._indices[0].device != local.device:
            self._indices = tuple(
                torch.tensor(rows, dtype=torch.long, device=local.device) for rows in (self.send, self.receive)
            )
        send_index, receive_index = self._indices
        slots = local.new_full((layout.capacity, *local.shape[1:]), fill)
        if not layout.candidates:
            return slots
        outbound = local.index_select(0, send_index).contiguous()
        if trainable:
            incoming = all_to_all_single_autograd(outbound, self.in_splits, self.out_splits, self.group)
        else:
            incoming = local.new_empty((len(self.receive), *local.shape[1:]))
            dist.all_to_all_single(incoming, outbound, self.in_splits, self.out_splits, self.group)
        return slots.index_copy(0, receive_index, incoming)

    def prepare(self, owner, local_counts):
        """Agree on packed-cache refresh in the same collective as routing counts."""
        raw = {key: owner.get_parameter(key) for key in PACKED_NAMES}
        local = {key: _local(value) for key, value in raw.items()}
        revision = tuple(
            (id(value), value._version, local[key]._version, local[key].data_ptr()) for key, value in raw.items()
        )
        counts = local_counts.detach().to(torch.int64)
        report = torch.cat((counts, counts.new_tensor([revision != self.packed_revision])))
        dist.all_reduce(report, group=self.group)
        totals = report.tolist()
        if totals.pop():
            self.packed_rows = {
                key: self._rows(value.detach(), fill=127 if key.endswith("_scale") else 0)
                for key, value in local.items()
            }
            self.packed_revision = revision
        return totals

    def weights(self, owner, active):
        weights = {}
        if active.numel():
            for key in PACKED_NAMES:
                value = owner.get_parameter(key)
                weights[key] = torch.cat((_local(value), self.packed_rows[key])).index_select(0, active)
            for name in PROJECTIONS:
                projection = owner.get_submodule(name)
                weights[name] = projection.decode_frozen_weight(
                    weights.pop(name + ".weight"), weights.pop(name + ".weight_scale")
                )
        factors = [_local(owner.get_parameter(key)) for key in ADAPTER_NAMES]
        flattened = [value.flatten(1) for value in factors]
        local = torch.cat(flattened, dim=1)
        staged = torch.cat((local, self._rows(local, trainable=True))).index_select(0, active)
        for key, original, chunk in zip(
            ADAPTER_NAMES, factors, staged.split([v.shape[1] for v in flattened], 1), strict=True
        ):
            weights[key] = chunk.reshape(active.numel(), *original.shape[1:])
        return weights
