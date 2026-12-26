# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
from torchtitan_simulator.capture.comm_events import CommEvent
from torchtitan_simulator.capture.comm_group_resolver import (
    CommGroupResolver,
    resolve_comm_event_groups,
)
from torchtitan_simulator.rank_table import RankTable


def _rank_table() -> RankTable:
    return RankTable(
        world_size=8,
        dim_degrees={"tp": 2, "ep": 4, "dp_shard": 2},
        groups={
            "tp": np.array([[0, 1], [2, 3], [4, 5], [6, 7]]),
            "ep": np.array([[0, 1, 2, 3], [4, 5, 6, 7]]),
            "dp_shard": np.array([[0, 4], [1, 5], [2, 6], [3, 7]]),
        },
        dim_by_group_name={
            "pg_tp_0": "tp",
            "pg_ep_0": "ep",
            "pg_fsdp_0": "dp_shard",
        },
    )


def _event(
    group_name: str,
    comm_ranks: list[list[int]],
    *,
    op_id: int = 1,
) -> CommEvent:
    return CommEvent(
        event_id="comm_1",
        comm_primitive="allgather",
        group_name=group_name,
        raw_group_name=group_name,
        world_size=len(comm_ranks[0]) if comm_ranks else 1,
        tensor_shape=(8,),
        dtype="bfloat16",
        volume_bytes=16,
        op_id=op_id,
        comm_dim=group_name,
        comm_ranks=comm_ranks,
    )


def test_resolves_framework_group_name_to_semantic_dimension():
    resolver = CommGroupResolver(_rank_table(), capture_rank=0)

    event = _event("pg_tp_0", [[0, 1]])
    resolver.resolve(event)
    assert event.group_name == "tp"
    event = _event("pg_ep_0", [[0, 1, 2, 3]])
    resolver.resolve(event)
    assert event.group_name == "ep"
    event = _event("pg_fsdp_0", [[0, 4]])
    resolver.resolve(event)
    assert event.group_name == "fsdp"


def test_resolves_by_unique_rank_group_when_name_is_unknown(caplog):
    resolver = CommGroupResolver(_rank_table(), capture_rank=5)

    event = _event("opaque_123", [[4, 5, 6, 7]])
    event.comm_primitive = "all_to_all"
    resolver.resolve(event)
    assert event.group_name == "ep"
    assert event.group_key is None
    resolver.resolve(event)
    assert event.group_key is None
    assert len(caplog.records) == 1
    assert "rank=5 op=all_to_all op_id=1 group='opaque_123'" in caplog.text
    assert "unresolved or ambiguous concurrent layout" in caplog.text


def test_falls_back_to_raw_name_when_rank_group_is_ambiguous():
    rank_table = _rank_table()
    rank_table.groups["cp"] = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
    rank_table.dim_degrees["cp"] = 2
    resolver = CommGroupResolver(rank_table, capture_rank=0)

    event = _event("opaque_123", [[0, 1]])
    resolver.resolve(event)
    assert event.group_name == "opaque_123"
    assert event.group_key is None


def test_hsdp_uses_group_name_when_replicate_and_shard_ranks_overlap():
    rank_table = RankTable(
        world_size=4,
        dim_degrees={"dp_replicate": 2, "dp_shard": 2},
        groups={
            "dp_replicate": np.array([[0, 1], [2, 3]]),
            "dp_shard": np.array([[0, 1], [2, 3]]),
        },
        dim_by_group_name={
            "pg_replicate": "dp_replicate",
            "pg_shard": "dp_shard",
        },
    )
    resolver = CommGroupResolver(rank_table, capture_rank=0)

    event = _event("pg_replicate", [[0, 1]])
    resolver.resolve(event)
    assert event.group_name == "dp_replicate"
    event = _event("pg_shard", [[0, 1]])
    resolver.resolve(event)
    assert event.group_name == "fsdp"
    event = _event("opaque_123", [[0, 1]])
    resolver.resolve(event)
    assert event.group_name == "opaque_123"
    assert event.group_key is None


def test_world_sized_fsdp_ignores_non_model_rank_domains():
    rank_table = RankTable(
        world_size=4,
        dim_degrees={"batch": 4, "loss_mesh": 4, "fsdp": 4, "efsdp": 4},
        groups={
            "batch": np.array([[0, 1, 2, 3]]),
            "loss_mesh": np.array([[0, 1, 2, 3]]),
            "fsdp": np.array([[0, 1, 2, 3]]),
            "efsdp": np.array([[0, 1, 2, 3]]),
        },
    )
    resolver = CommGroupResolver(rank_table, capture_rank=0)

    event = _event("0", [[0, 1, 2, 3]])
    resolver.resolve(event)
    assert event.group_name == "fsdp"
    event = _event("0", [[0, 1, 2, 3]])
    event.comm_primitive = "allreduce"
    resolver.resolve(event)
    assert event.group_name == "0"


def test_enrichment_preserves_raw_name_and_updates_l0_mapping():
    event = _event("pg_fsdp_0", [[0, 4]], op_id=17)

    names_by_op_id = resolve_comm_event_groups([event], _rank_table(), capture_rank=0)

    assert event.group_name == "fsdp"
    assert event.raw_group_name == "pg_fsdp_0"
    assert event.comm_dim == "fsdp"
    assert names_by_op_id == {17: event}
    assert event.group_key == "dp_shard"


def test_call_site_fsdp_role_wins_over_shared_loss_group_alias():
    rank_table = RankTable(
        world_size=8,
        dim_degrees={"loss_mesh": 8},
        groups={"loss_mesh": np.arange(8).reshape(1, 8)},
        dim_by_group_name={"10001": "loss_mesh"},
    )
    fsdp_event = _event("10001", [list(range(8))], op_id=17)
    fsdp_event.callsite_dimension = "fsdp"
    loss_event = _event("10001", [list(range(8))], op_id=18)
    loss_event.comm_primitive = "allreduce"

    names = resolve_comm_event_groups([fsdp_event, loss_event], rank_table, capture_rank=0)

    assert names == {17: fsdp_event, 18: loss_event}
    assert fsdp_event.group_key == loss_event.group_key == "loss_mesh"
    assert fsdp_event.raw_group_name == loss_event.raw_group_name == "10001"
    assert (fsdp_event.comm_dim, loss_event.comm_dim) == ("fsdp", "loss_mesh")
    resolve_comm_event_groups([fsdp_event, loss_event], rank_table, capture_rank=0)
    assert (fsdp_event.comm_dim, loss_event.comm_dim) == ("fsdp", "loss_mesh")
    assert fsdp_event.group_key == loss_event.group_key == "loss_mesh"


def test_order_and_membership_conflicts_are_diagnostic(caplog):
    resolver = CommGroupResolver(_rank_table(), capture_rank=0)
    for wrong in ([[1, 0]], [[2, 3]], [[0, 0]], []):
        event = _event("pg_tp_0", wrong)
        resolver.resolve(event)
        assert event.group_key is None
    assert "observed members disagree" in caplog.text
    assert "missing or ambiguous observed group" in caplog.text


def test_default_group_requires_an_ordered_layout_and_does_not_invent_a_role():
    world = np.arange(4).reshape(1, 4)
    table = RankTable(world_size=4, groups={"world": world, "ep": world, "tp": world.reshape(2, 2)})
    resolver = CommGroupResolver(table, capture_rank=3)
    for raw in ("0", "default"):
        event = _event(raw, [[0, 1, 2, 3]])
        resolver.resolve(event)
        assert event.group_key == "world"
        assert event.raw_group_name == event.comm_dim == raw
        event = _event(raw, [[2, 3]])
        resolver.resolve(event)
        assert event.group_key is None
        event.callsite_dimension = "tp"
        resolver.resolve(event)
        assert event.group_key == "tp"
        event.comm_ranks = [[3, 2]]
        resolver.resolve(event)
        assert event.group_key is None


def test_p2p_has_no_layout(caplog):
    event = _event("pg_tp_0", [[0, 1]])
    event.comm_primitive = "p2p_send"
    CommGroupResolver(_rank_table(), capture_rank=0).resolve(event)
    assert event.group_key is None
    assert not caplog.records


def test_repeated_native_observation_does_not_mask_changed_width_or_order(caplog):
    resolver = CommGroupResolver(_rank_table(), capture_rank=0)
    event = _event("pg_tp_0", [[0, 1]])
    event.comm_ranks = ((0, 1),)
    resolver.resolve(event)
    assert event.group_key == "tp"
    event.world_size = 8
    resolver.resolve(event)
    assert event.group_key is None
    assert "observed group width disagrees" in caplog.text
    event.world_size = 2
    event.comm_ranks = ((1, 0),)
    resolver.resolve(event)
    assert event.group_key is None


def test_same_local_shard_cannot_select_between_different_concurrent_rows():
    table = _rank_table()
    table.groups["efsdp"] = np.array([[0, 4], [1, 6], [2, 5], [3, 7]])
    event = _event("flattened", [[0, 4]])
    event.callsite_dimension = "fsdp"
    resolve_comm_event_groups([event], table, capture_rank=0)
    assert event.group_name == "fsdp"
    assert event.group_key is None
