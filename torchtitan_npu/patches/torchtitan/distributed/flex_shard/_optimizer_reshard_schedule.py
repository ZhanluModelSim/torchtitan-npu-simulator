# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Upstream-PR: https://github.com/pytorch/torchtitan/pull/5468

"""Backport the packed-region scheduler from TorchTitan #5468."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
    _device_mesh_ranks,
    _ParticipantPartition,
    _RedistributionPlan,
    _require_valid_plan,
    _RouteEndpoint,
    _tensor_region_intersection,
    _TensorRegion,
    _TensorRegionRoute,
    _validate_tensor_region_partition,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.distributed.device_mesh import DeviceMesh
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import _StorageRegionMapping

_ComputeRegionMapping = tuple[int, _TensorRegion]


def _build_region_redistribution_plan(
    storage_regions: Sequence[_StorageRegionMapping],
    compute_regions: Sequence[_ComputeRegionMapping],
    *,
    participants: tuple[int, ...],
    logical_shape: tuple[int, ...],
) -> _RedistributionPlan:
    """Pack assigned regions along dim 0 in their supplied order.

    Each compute region spans every trailing tensor dimension. Multiple regions
    can share a participant without merging their logical region boundaries.
    """
    participant_set = set(participants)
    _require_valid_plan(bool(logical_shape), "region packing requires a leading tensor dimension")
    storage_by_participant = {}
    for holders, logical_region in storage_regions:
        _require_valid_plan(
            bool(holders) and len(set(holders)) == len(holders) and set(holders) <= participant_set,
            "storage region holders must be unique redistribution participants",
        )
        for holder in holders:
            _require_valid_plan(
                holder not in storage_by_participant,
                "multiple storage regions per participant are not supported",
            )
            storage_by_participant[holder] = logical_region
    _require_valid_plan(
        set(storage_by_participant) == participant_set,
        "storage regions must cover every redistribution participant",
    )
    _validate_tensor_region_partition(
        tuple(region for _holders, region in storage_regions),
        logical_shape,
        direction="storage",
    )
    storage_partitions = tuple(
        _ParticipantPartition(
            participant=participant,
            tensor_shape=storage_by_participant[participant].shape,
            logical_regions=(storage_by_participant[participant],),
        )
        for participant in participants
    )

    regions_by_participant: dict[int, list[_TensorRegion]] = {participant: [] for participant in participants}
    packed_sizes = dict.fromkeys(participants, 0)
    compute_endpoints = []
    for participant, region in compute_regions:
        _require_valid_plan(
            participant in participant_set,
            "compute region owners must be redistribution participants",
        )
        _require_valid_plan(
            len(region.shape) == len(logical_shape)
            and len(region.offsets) == len(logical_shape)
            and region.shape[1:] == logical_shape[1:]
            and region.offsets[1:] == (0,) * (len(logical_shape) - 1),
            "compute regions must span every trailing tensor dimension",
        )
        if not region.numel:
            continue
        packed_offsets = (packed_sizes[participant],) + (0,) * (len(logical_shape) - 1)
        compute_endpoints.append((participant, region, packed_offsets))
        packed_sizes[participant] += region.shape[0]
        regions_by_participant[participant].append(region)
    _validate_tensor_region_partition(
        tuple(region for _participant, region in compute_regions),
        logical_shape,
        direction="compute",
    )
    compute_partitions = tuple(
        _ParticipantPartition(
            participant=participant,
            tensor_shape=(packed_sizes[participant], *logical_shape[1:]),
            logical_regions=tuple(regions_by_participant[participant]),
        )
        for participant in participants
    )

    storage_to_compute_routes = []
    for source_holders, storage_region in storage_regions:
        for destination, compute_region, packed_offsets in compute_endpoints:
            logical_region = _tensor_region_intersection(
                storage_region,
                compute_region,
            )
            if logical_region is None:
                continue
            storage_tensor_region = _TensorRegion(
                offsets=tuple(
                    logical_offset - storage_offset
                    for logical_offset, storage_offset in zip(
                        logical_region.offsets,
                        storage_region.offsets,
                        strict=True,
                    )
                ),
                shape=logical_region.shape,
            )
            compute_tensor_region = _TensorRegion(
                offsets=tuple(
                    packed_offset + logical_offset - compute_offset
                    for packed_offset, logical_offset, compute_offset in zip(
                        packed_offsets,
                        logical_region.offsets,
                        compute_region.offsets,
                        strict=True,
                    )
                ),
                shape=logical_region.shape,
            )
            storage_to_compute_routes.append(
                _TensorRegionRoute(
                    logical_region=logical_region,
                    source=_RouteEndpoint(storage_tensor_region, source_holders),
                    destination=_RouteEndpoint(
                        compute_tensor_region,
                        (destination,),
                    ),
                )
            )

    return _RedistributionPlan(
        participants=participants,
        logical_shape=logical_shape,
        storage_partitions=storage_partitions,
        compute_partitions=compute_partitions,
        storage_to_compute_routes=tuple(storage_to_compute_routes),
    )


def _device_mesh_coordinate(
    mesh: DeviceMesh,
    participant: int,
) -> list[int]:
    mesh_shape = tuple(mesh.shape)
    flat_mesh_index = _device_mesh_ranks(mesh).index(participant)
    mesh_coordinate = [0] * len(mesh_shape)
    for mesh_axis in range(len(mesh_shape) - 1, -1, -1):
        flat_mesh_index, mesh_coordinate[mesh_axis] = divmod(flat_mesh_index, mesh_shape[mesh_axis])
    return mesh_coordinate
