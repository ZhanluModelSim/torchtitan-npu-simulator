# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Observe full-group split geometry from native Muon reshard plans."""

from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING

from torchtitan_simulator.capture.collective_facts import collective_fact_scope, op_attribute_scope
from torchtitan_simulator.capture.dispatch_capture import get_active_capture

if TYPE_CHECKING:
    from torchtitan.distributed.flex_shard.dist_muon import _ParameterComputeLayout

    from torchtitan_simulator.compat.patches import PatchScope


def redistribution_axis(layout: "_ParameterComputeLayout") -> str:
    axis = layout.redistribution_storage_mesh_axis
    names = layout.param.device_mesh.mesh_dim_names
    if axis is None or names is None:
        raise RuntimeError(f"Redistributed Muon parameter {layout.fqn!r} has no transport axis")
    return names[axis]


def install_muon_exchange_observer(scope: "PatchScope") -> None:
    import torch.distributed as dist
    from torchtitan.distributed.flex_shard import _optimizer_reshard_runtime as runtime
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _RedistributionBucketPlan,
        _RedistributionDirection,
        _resolve_routes_to_transfers,
    )

    active_plans: ContextVar[dict[int, tuple[_RedistributionBucketPlan, _RedistributionDirection]] | None] = ContextVar(
        "muon_packed_exchange_plans", default=None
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
                    plan,
                    _RedistributionDirection.STORAGE_TO_COMPUTE,
                )
                schedules[id(plan.compute_to_storage_schedule)] = (
                    plan,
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

        bucket, direction = native_plan
        participants = schedule.participants
        if participants != tuple(dist.get_process_group_ranks(schedule.process_group)):
            return original_execute(schedule, output=output, input=input)
        rank_indices = {rank: index for index, rank in enumerate(participants)}
        send = [[0] * len(participants) for _ in participants]
        for plan in bucket.redistribution_plans:
            for source, target, region, _ in _resolve_routes_to_transfers(direction.routes(plan), participants):
                send[rank_indices[source]][rank_indices[target]] += region.numel
        receive = [list(column) for column in zip(*send, strict=True)]
        local = rank_indices[schedule.local_participant]
        if send[local] != schedule.input_split_sizes or receive[local] != schedule.output_split_sizes:
            return original_execute(schedule, output=output, input=input)
        facts = {
            "source": "torchtitan_muon_packed_routes_v1",
            "send_rows": send,
            "recv_rows": receive,
            "rank_input_shapes": [[sum(row)] for row in send],
            "rank_output_shapes": [[sum(row)] for row in receive],
        }
        # FlexShard verifies a single transport axis for every redistributed item in a bucket.
        # The process group can alias WORLD, which alone cannot identify this axis.
        axis = redistribution_axis(bucket.redistributed_items[0])
        with (
            collective_fact_scope(facts),
            op_attribute_scope({"native_spmd_axis": axis}, raw_name="c10d.alltoall_base_.default"),
        ):
            return original_execute(schedule, output=output, input=input)

    scope.replace(runtime._BucketedRedistributionRuntime, "run", observe_run)
    scope.replace(runtime, "_execute_packed_all_to_all", observe_execute)
