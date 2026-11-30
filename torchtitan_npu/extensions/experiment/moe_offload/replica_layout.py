# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Static replica destinations and per-microbatch routing for standard EP all-to-all."""

import torch

_BUCKETS = 32


class ReplicaLayout:
    def __init__(self, placements, local_experts):
        self.placements = tuple(tuple(row) for row in placements)
        self.local_experts = local_experts
        if not self.placements or local_experts <= 0:
            raise ValueError("Replica placement requires nonempty expert-parallel ranks")
        self.capacity = len(self.placements[0])
        if not 0 < self.capacity <= local_experts:
            raise ValueError("Replica capacity must be between one and the local expert count")
        self.world = len(self.placements)
        self.width = local_experts + self.capacity
        self.candidates = []
        for rank, row in enumerate(self.placements):
            if len(row) != self.capacity:
                raise ValueError("Replica capacity must be the same on each rank")
            used = set()
            for slot, expert in enumerate(row):
                if type(expert) is not int or not -1 <= expert < local_experts * self.world:
                    raise ValueError(f"Invalid logical expert {expert}")
                if expert == -1:
                    continue
                if expert // local_experts == rank or expert in used:
                    raise ValueError("A destination may hold only one copy of each remote expert")
                used.add(expert)
                self.candidates.append((expert, rank, slot))

    def transfers(self, rank):
        send, receive, send_splits, receive_splits = [], [], [], []
        for peer in range(self.world):
            outgoing = []
            for expert in self.placements[peer]:
                if expert >= 0 and expert // self.local_experts == rank:
                    outgoing.append(expert % self.local_experts)
            incoming = [i for i, e in enumerate(self.placements[rank]) if e >= 0 and e // self.local_experts == peer]
            send.extend(outgoing)
            receive.extend(incoming)
            send_splits.append(len(outgoing))
            receive_splits.append(len(incoming))
        return send, receive, send_splits, receive_splits

    def buckets(self, counts, min_transfer, max_active):
        """Split hot logical experts across fixed copies, retaining at least one home bucket."""
        home_count = self.local_experts
        loads, active = [], []
        for start in range(0, len(counts), home_count):
            end = start + home_count
            home = counts[start:end]
            loads.append(sum(home))
            active.append(sum(n > 0 for n in home))
        mean = sum(loads) / self.world
        routes = [[e // home_count * self.width + e % home_count] * _BUCKETS for e in range(len(counts))]
        remaining = [_BUCKETS] * len(counts)
        available = self.candidates.copy()
        while available:
            best: tuple[float, int, int, float] | None = None
            for index, (expert, dest, slot) in enumerate(available):
                source = expert // home_count
                chunk = counts[expert] / _BUCKETS
                if not chunk or active[dest] >= max_active:
                    continue
                slack = min(loads[source] - mean, mean - loads[dest])
                take = min(remaining[expert] - 1, round(slack / max(chunk, 1)))
                moved = chunk * take
                if take <= 0 or moved < min_transfer:
                    continue
                priority = moved * (1 + max(loads[source] - mean, 0) / max(mean, 1))
                if best is None or priority > best[0]:
                    best = (priority, index, take, moved)
            if best is None:
                break
            _, index, take, moved = best
            expert, dest, slot = available.pop(index)
            end = remaining[expert]
            begin = end - take
            routes[expert][begin:end] = [dest * self.width + home_count + slot] * take
            remaining[expert] = begin
            loads[expert // home_count] -= moved
            loads[dest] += moved
            active[dest] += 1
        return routes

    def physical_ids(self, expert_ids, counts, min_transfer, max_active):
        table = self.buckets(counts, min_transfer, max_active)
        device = expert_ids.device
        routes = torch.tensor(table, dtype=expert_ids.dtype, device=device).reshape(-1)
        token = torch.arange(expert_ids.numel(), dtype=torch.int64, device=device).reshape_as(expert_ids)
        bucket = (token ^ (token >> 3) ^ (token >> 7)) & (_BUCKETS - 1)
        return routes[expert_ids.long() * _BUCKETS + bucket]
