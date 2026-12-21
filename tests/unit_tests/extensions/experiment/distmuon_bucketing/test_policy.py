# Copyright (c) 2026, jiesihu and contributors.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan_npu.extensions.experiment.distmuon_bucketing.policy import (
    Work,
    assign_local,
    greedy_loads,
    pack,
    reference_counts,
)


def test_bucket_backfill_and_fixed_local_vectors():
    work = [Work(f"R{i + 1}", (cost,)) for i, cost in enumerate((100, 90, 80, 70, 60, 50, 20, 10))]

    buckets = pack(work, ranks=2, target=3)
    recipe = assign_local(
        [[p.name for p in bucket] for bucket in buckets],
        {"L1": (40, 0), "L2": (0, 40), "L3": (20, 20)},
        [60, 30, 10],
    )

    assert [greedy_loads(bucket, 2) for bucket in buckets] == [(100, 100), (80, 70), (60, 70)]
    assert recipe == [["R1", "R2", "R8", "L1", "L2"], ["R3", "R4", "L3"], ["R5", "R6", "R7"]]


def test_reference_counts_with_three_domains():
    assert reference_counts(9, 3) == [(18, 6), (9, 3), (6, 2), (5, 2)]
    assert reference_counts(1, 4) == [(2, 1), (1, 1)]
