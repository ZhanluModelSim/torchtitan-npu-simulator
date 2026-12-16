# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Upstream-PR: https://github.com/pytorch/torchtitan/pull/5468
# Upstream-PR: https://github.com/pytorch/torchtitan/pull/5677

"""Backport balanced compute placement and NS scratch release to TorchTitan 0.4.0.

Remove the corresponding replacements as the dependency absorbs #5468 and #5677.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torchtitan.distributed.flex_shard._optimizer_reshard_runtime
import torchtitan.distributed.flex_shard.dist_muon
from torch.distributed.tensor import Shard
from torch.distributed.tensor._utils import _compute_local_shape_and_global_offset
from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
    _BucketPlanningContext,
    _build_bucket_plans,
    _dtensor_storage_region_for_participant,
    _dtensor_storage_regions,
    _DTensorStorageDomain,
    _LocalBucketPlan,
    _ParticipantPartition,
    _RedistributionGroup,
    _RedistributionPlan,
    _tensor_region_intersection,
    _TensorRegion,
)
from torchtitan.distributed.flex_shard.dist_muon import (
    BlockShard,
    Owned,
    _direction_row_scale,
    _estimate_muon_compute_cost,
    _matrix_batch_views_from_shape,
    _MatrixBatchView,
    _ParameterComputeLayout,
    _ResolvedComputeSharding,
    _row_intervals_by_mesh_axis_coordinate,
)

from ._optimizer_reshard_schedule import _build_region_redistribution_plan, _device_mesh_coordinate

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._optimizer_reshard_schedule import _ComputeRegionMapping


def _matrix_batch_views_for_regions(
    compute_sharding: _ResolvedComputeSharding,
    regions: Sequence[_TensorRegion],
) -> tuple[_MatrixBatchView, ...]:
    """Preserve each chunk's NS batches when packing several chunks on a rank."""
    views = []
    packed_offset = 0
    for region in regions:
        if not region.numel:
            continue
        shape = torch.Size(region.shape)
        if type(compute_sharding) is BlockShard:
            chunk_views = _matrix_batch_views_from_shape(
                shape,
                matrix_row_sizes=compute_sharding.block_sizes,
                logical_row_start=region.offsets[0],
            )
        else:
            chunk_views = (
                _MatrixBatchView(
                    shape=shape,
                    strides=tuple(math.prod(shape[i:]) for i in range(1, len(shape) + 1)),
                    offset=0,
                ),
            )
        views.extend(
            _MatrixBatchView(
                shape=view.shape,
                strides=view.strides,
                offset=packed_offset + view.offset,
            )
            for view in chunk_views
        )
        packed_offset += region.numel
    return tuple(views)


def _resolve_muon_redistribution_plans(
    contexts: tuple[_BucketPlanningContext[_ParameterComputeLayout], ...],
    *,
    ns_steps_by_group: Sequence[int],
) -> tuple[tuple[_RedistributionPlan | None, ...], ...]:
    """Compile fixed compute geometry into rank assignments and exact routes."""
    cumulative_loads_by_participants: dict[tuple[int, ...], tuple[int, ...]] = {}
    plans_by_spec: dict[tuple[Any, ...], _RedistributionPlan] = {}
    bucket_plans = []
    for context in contexts:
        participants = context.group.participants
        initial_loads = cumulative_loads_by_participants.setdefault(participants, (0,) * len(participants))
        domains = tuple(
            None
            if layout.storage_is_compute_ready
            else _dtensor_storage_regions(
                layout.param,
                participants,
                required_storage_mesh_axis=layout.redistribution_storage_mesh_axis,
            )
            for layout in context.items
        )
        compute_regions, cumulative_loads = _assign_balanced_compute_regions(
            context.items,
            domains,
            group=context.group,
            cumulative_loads=initial_loads,
            ns_steps_by_group=ns_steps_by_group,
        )
        cumulative_loads_by_participants[participants] = cumulative_loads
        plans = []
        for domain, regions in zip(domains, compute_regions, strict=True):
            if domain is None:
                plans.append(None)
                continue
            logical_shape, storage_regions = domain
            spec = (participants, domain, regions)
            if spec not in plans_by_spec:
                plans_by_spec[spec] = _build_region_redistribution_plan(
                    storage_regions,
                    regions,
                    participants=participants,
                    logical_shape=logical_shape,
                )
            plans.append(plans_by_spec[spec])
        bucket_plans.append(tuple(plans))
    return tuple(bucket_plans)


@dataclass(frozen=True, slots=True)
class _ComputeJob:
    """An unchanged compute chunk whose execution rank can be selected."""

    cost: int
    num_bytes: int
    item_index: int
    region: _TensorRegion
    stored_numel_by_position: tuple[int, ...]
    stable_key: tuple[str, int]


def _compute_chunk_regions(
    compute_sharding: _ResolvedComputeSharding,
    logical_shape: tuple[int, ...],
    *,
    num_participants: int,
) -> tuple[_TensorRegion, ...]:
    """Keep the original contiguous chunks, independently of their owners."""
    if type(compute_sharding) is Owned:
        intervals = ((0, logical_shape[0]),)
    else:
        assert isinstance(compute_sharding, (Shard, BlockShard))
        intervals = _row_intervals_by_mesh_axis_coordinate(
            logical_shape[0],
            compute_sharding,
            mesh_axis_size=num_participants,
        )
    return tuple(
        _TensorRegion(
            offsets=(start,) + (0,) * (len(logical_shape) - 1),
            shape=(end - start, *logical_shape[1:]),
        )
        for start, end in intervals
        if end > start
    )


def _compute_ready_costs(
    compute_layout: _ParameterComputeLayout,
    participants: tuple[int, ...],
    ns_steps: int,
) -> dict[int, int]:
    """Cost fixed work using DTensor's complete local storage geometry."""
    param = compute_layout.param
    costs = {}
    for participant in participants:
        # DTensor resolves repeated and strided storage shardings, unlike the
        # contiguous-region transport domain used for redistributed parameters.
        local_shape, global_offsets = _compute_local_shape_and_global_offset(
            param.shape,
            param.device_mesh.shape,
            _device_mesh_coordinate(param.device_mesh, participant),
            param.placements,
        )
        views = _matrix_batch_views_for_regions(
            compute_layout.compute_sharding,
            (_TensorRegion(offsets=global_offsets, shape=local_shape),),
        )
        costs[participant] = sum(_estimate_muon_compute_cost(view.shape, ns_steps) for view in views)
    return costs


def _assign_balanced_compute_regions(
    compute_layouts: Sequence[_ParameterComputeLayout],
    domains: Sequence[_DTensorStorageDomain | None],
    *,
    group: _RedistributionGroup,
    cumulative_loads: Sequence[int],
    ns_steps_by_group: Sequence[int],
) -> tuple[tuple[tuple[_ComputeRegionMapping, ...], ...], tuple[int, ...]]:
    """Balance complete compute chunks against fixed work in one bucket.

    Any number of a parameter's chunks can share a participant. Each chunk
    retains its original matrix batches; packing does not merge NS calls.
    Current-bucket cost takes priority, then elements the rank already
    stores, then bytes, then earlier bucket cost. Entirely local buckets
    bypass redistribution planning.
    """
    participants = group.participants
    num_participants = len(participants)
    position_of = {participant: position for position, participant in enumerate(participants)}
    bucket_loads = [0] * num_participants
    jobs = []
    for index, (layout, domain) in enumerate(zip(compute_layouts, domains, strict=True)):
        ns_steps = ns_steps_by_group[layout.group_index]
        if layout.storage_is_compute_ready:
            for participant, cost in _compute_ready_costs(layout, participants, ns_steps).items():
                bucket_loads[position_of[participant]] += cost
            continue
        assert domain is not None
        logical_shape, storage_regions = domain
        for chunk_index, region in enumerate(
            _compute_chunk_regions(
                layout.compute_sharding,
                logical_shape,
                num_participants=num_participants,
            )
        ):
            if not region.numel:
                continue
            views = _matrix_batch_views_for_regions(layout.compute_sharding, (region,))
            stored_numel = [0] * num_participants
            for holders, storage_region in storage_regions:
                intersection = _tensor_region_intersection(storage_region, region)
                if intersection is not None:
                    for holder in holders:
                        stored_numel[position_of[holder]] += intersection.numel
            jobs.append(
                _ComputeJob(
                    cost=sum(_estimate_muon_compute_cost(view.shape, ns_steps) for view in views),
                    num_bytes=region.numel * layout.param.element_size(),
                    item_index=index,
                    region=region,
                    stored_numel_by_position=tuple(stored_numel),
                    stable_key=(layout.fqn, chunk_index),
                )
            )

    loads = [(load, 0, cumulative_loads[position] + load) for position, load in enumerate(bucket_loads)]
    assignments: list[list[_ComputeRegionMapping]] = [[] for _layout in compute_layouts]
    for job in sorted(jobs, key=lambda entry: (-entry.cost, -entry.num_bytes, entry.stable_key)):
        *_key, position = min(
            (load, -stored_numel, num_bytes, cumulative, position)
            for position, ((load, num_bytes, cumulative), stored_numel) in enumerate(
                zip(loads, job.stored_numel_by_position, strict=True)
            )
        )
        assignments[job.item_index].append((participants[position], job.region))
        load, num_bytes, cumulative = loads[position]
        loads[position] = (
            load + job.cost,
            num_bytes + job.num_bytes,
            cumulative + job.cost,
        )

    updated_cumulative_loads = [cumulative for _load, _num_bytes, cumulative in loads]
    return (
        tuple(tuple(sorted(regions, key=lambda entry: entry[1].offsets)) for regions in assignments),
        tuple(updated_cumulative_loads),
    )


def _initialize_plan(
    self,
    compute_layouts: Sequence[_ParameterComputeLayout],
) -> None:
    ns_steps_by_group = tuple(group["ns_steps"] for group in self.param_groups)
    result = _build_bucket_plans(
        compute_layouts,
        self._specs,
        get_fqn=lambda item: item.fqn,
        get_storage_dtensor=lambda item: item.param,
        requires_redistribution=lambda item: not item.storage_is_compute_ready,
        resolve_redistribution_plans=partial(
            _resolve_muon_redistribution_plans,
            ns_steps_by_group=ns_steps_by_group,
        ),
        get_compute_dtype=lambda item: item.compute_dtype,
    )

    def build_views(
        layout: _ParameterComputeLayout,
        compute_partition: _ParticipantPartition | None,
    ) -> tuple[_MatrixBatchView, ...]:
        if compute_partition is not None:
            regions = compute_partition.logical_regions
        elif type(layout.compute_sharding) is BlockShard:
            regions = (_dtensor_storage_region_for_participant(layout.param, layout.param.device_mesh.get_rank()),)
        else:
            local_shape = tuple(layout.param.to_local().shape)
            regions = (
                _TensorRegion(
                    offsets=(0,) * len(local_shape),
                    shape=local_shape,
                ),
            )
        return _matrix_batch_views_for_regions(layout.compute_sharding, regions)

    matrix_views_by_fqn = {}
    direction_row_scale_by_fqn = {}
    for bucket in result.plans:
        if isinstance(bucket, _LocalBucketPlan):
            for item in bucket.items:
                matrix_views_by_fqn[item.fqn] = build_views(item, None)
        else:
            for item in bucket.unredistributed_items:
                matrix_views_by_fqn[item.fqn] = build_views(item, None)
            for item, plan in zip(
                bucket.redistributed_items,
                bucket.redistribution_plans,
                strict=True,
            ):
                matrix_views_by_fqn[item.fqn] = build_views(
                    item, plan.compute_partition(bucket.group.local_participant)
                )
                row_scale = _direction_row_scale(item, adjust_lr_fn=self._group(item)["adjust_lr_fn"])
                if row_scale is not None:
                    direction_row_scale_by_fqn[item.fqn] = row_scale
    self._bucket_plans = result.plans
    self._parameter_compute_layouts = result.ordered_items
    self._matrix_views_by_fqn = matrix_views_by_fqn
    self._direction_row_scale_by_fqn = direction_row_scale_by_fqn


def _zeropower_via_newtonschulz(
    update: torch.Tensor,
    *,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> torch.Tensor:
    """TorchTitan 0.4.0 NS with #5677's shorter intermediate lifetimes."""
    a, b, c = ns_coefficients
    result = update.to(dtype=torch.bfloat16, copy=True)
    transposed = result.shape[-2] > result.shape[-1]
    if transposed:
        result = result.transpose(-2, -1)
    result.div_(result.norm(dim=(-2, -1), keepdim=True).clamp_min(eps))

    if result.ndim == 2:
        for _ in range(ns_steps):
            gram = result @ result.T
            gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
            del gram
            result = torch.addmm(result, gram_update, result, beta=a)
            del gram_update
    else:
        original_shape = result.shape
        matrices = result.reshape(-1, *original_shape[-2:])
        del result
        for _ in range(ns_steps):
            gram = matrices @ matrices.transpose(-2, -1)
            gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            del gram
            matrices = torch.baddbmm(matrices, gram_update, matrices, beta=a)
            del gram_update
        result = matrices.reshape(original_shape)

    return result.transpose(-2, -1) if transposed else result


def apply() -> None:
    if not hasattr(torchtitan.distributed.flex_shard.dist_muon, "_assign_balanced_compute_regions"):
        torchtitan.distributed.flex_shard.dist_muon._resolve_muon_redistribution_plans = (
            _resolve_muon_redistribution_plans
        )
        torchtitan.distributed.flex_shard.dist_muon.DistMuon._initialize_plan = _initialize_plan
    if not hasattr(
        torchtitan.distributed.flex_shard._optimizer_reshard_runtime._BucketedRedistributionRuntime,
        "release_buffers",
    ):
        torchtitan.distributed.flex_shard.dist_muon._zeropower_via_newtonschulz = _zeropower_via_newtonschulz


apply()
