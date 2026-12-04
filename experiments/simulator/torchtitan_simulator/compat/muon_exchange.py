# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Observe full-group split geometry from native Muon reshard plans."""

from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING

from torchtitan_simulator.capture.collective_facts import collective_fact_scope
from torchtitan_simulator.capture.dispatch_capture import get_active_capture

if TYPE_CHECKING:
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _RedistributionPlan

    from torchtitan_simulator.compat.patches import PatchScope


def install_muon_exchange_observer(scope: "PatchScope") -> None:
    import torch.distributed as dist
    from torchtitan.distributed.flex_shard import _optimizer_reshard_runtime as runtime
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _RedistributionBucketPlan,
        _RedistributionDirection,
        _resolve_routes_to_transfers,
    )

    active_plans: ContextVar[dict[int, tuple[tuple[_RedistributionPlan, ...], _RedistributionDirection]] | None] = (
        ContextVar("muon_packed_exchange_plans", default=None)
    )
    original_run = runtime._BucketedRedistributionRuntime.run
    original_execute = runtime._execute_packed_all_to_all

    @wraps(original_run)
    def observe_run(self, plans, **kwargs):
        if get_active_capture() is None:
            return original_run(self, plans, **kwargs)
        schedules = {}
        for plan in plans:
            if isinstance(plan, _RedistributionBucketPlan):
                schedules[id(plan.storage_to_compute_schedule)] = (
                    plan.redistribution_plans,
                    _RedistributionDirection.STORAGE_TO_COMPUTE,
                )
                schedules[id(plan.compute_to_storage_schedule)] = (
                    plan.redistribution_plans,
                    _RedistributionDirection.COMPUTE_TO_STORAGE,
                )
        token = active_plans.set(schedules)
        try:
            return original_run(self, plans, **kwargs)
        finally:
            active_plans.reset(token)

    @wraps(original_execute)
    def observe_execute(schedule, *, output, input):
        schedules = active_plans.get()
        native_plan = None if schedules is None else schedules.get(id(schedule))
        if (
            native_plan is None
            or not schedule.has_remote_transfers
            or output.device.type != "meta"
            or input.device.type != "meta"
        ):
            return original_execute(schedule, output=output, input=input)

        plans, direction = native_plan
        participants = schedule.participants
        if participants != tuple(dist.get_process_group_ranks(schedule.process_group)):
            raise RuntimeError("Muon packed schedule rank order disagrees with process group order")
        rank_indices = {rank: index for index, rank in enumerate(participants)}
        send = [[0] * len(participants) for _ in participants]
        for plan in plans:
            for source, target, region, _ in _resolve_routes_to_transfers(direction.routes(plan), participants):
                send[rank_indices[source]][rank_indices[target]] += region.numel
        receive = [list(column) for column in zip(*send, strict=True)]
        local = rank_indices[schedule.local_participant]
        if send[local] != schedule.input_split_sizes or receive[local] != schedule.output_split_sizes:
            raise RuntimeError("Muon packed schedule splits disagree with the native reshard routes")
        facts = {
            "source": "torchtitan_muon_packed_routes_v1",
            "send_rows": send,
            "recv_rows": receive,
            "rank_input_shapes": [[sum(row)] for row in send],
            "rank_output_shapes": [[sum(row)] for row in receive],
        }
        with collective_fact_scope(facts):
            return original_execute(schedule, output=output, input=input)

    scope.replace(runtime._BucketedRedistributionRuntime, "run", observe_run)
    scope.replace(runtime, "_execute_packed_all_to_all", observe_execute)
