# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model-owned Smoke cases used by Lite Actions."""

from tests.integration_tests import OverrideDefinitions

SMOKE_DEFAULTS = {
    "worker": "yellow",
    "target_pool": "a3_shared_yellow",
    "docker": "torchtitan_ci_a3_r2",
}

SMOKE_PROFILES = {
    "dispatch_smoke": [
        "worker_os_blue",
        "worker_os_yellow",
        "dispatch_smoke_8p",
        "dispatch_smoke_16p",
        "dispatch_smoke_yellow_a3_8p",
    ],
}


def build_smoke_list() -> list[OverrideDefinitions]:
    return [
        OverrideDefinitions(
            test_name="worker_os_blue",
            test_descr="OS probe on blue",
            ci_kind="worker_probe",
            ci_overrides={"worker": "blue"},
            nnodes=0,
            ngpu=0,
            timeout=90,
            check_loss=False,
        ),
        OverrideDefinitions(
            test_name="worker_os_yellow",
            test_descr="OS probe on yellow",
            ci_kind="worker_probe",
            ci_overrides={"worker": "yellow"},
            nnodes=0,
            ngpu=0,
            timeout=90,
            check_loss=False,
        ),
        OverrideDefinitions(
            test_name="dispatch_smoke_8p",
            test_descr="Lite Actions dispatch smoke: 1 node, 8P HCCL handshake",
            ci_kind="npu_smoke",
            device="a3",
            nnodes=1,
            ngpu=8,
            timeout=75,
            env_vars={"ASCEND_SET_ENV_PATH": "/usr/local/Ascend/ascend-toolkit/set_env.sh"},
            check_loss=False,
        ),
        OverrideDefinitions(
            test_name="dispatch_smoke_16p",
            test_descr="Lite Actions dispatch smoke: 2 nodes, 16P HCCL handshake",
            ci_kind="npu_smoke",
            device="a3",
            nnodes=2,
            ngpu=8,
            timeout=75,
            env_vars={"ASCEND_SET_ENV_PATH": "/usr/local/Ascend/ascend-toolkit/set_env.sh"},
            check_loss=False,
        ),
        OverrideDefinitions(
            test_name="dispatch_smoke_yellow_a3_8p",
            test_descr="Lite Actions dispatch smoke on the Yellow A3 pool",
            ci_kind="npu_smoke",
            device="a3",
            nnodes=1,
            ngpu=8,
            timeout=75,
            ci_overrides={"worker": "yellow", "target_pool": "a3_shared_yellow"},
            env_vars={"ASCEND_SET_ENV_PATH": "/usr/local/Ascend/ascend-toolkit/set_env.sh"},
            check_loss=False,
        ),
    ]


def main() -> None:
    import os
    from datetime import timedelta

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401 - registers the HCCL backend

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl", init_method="env://", timeout=timedelta(seconds=45))
    try:
        value = torch.tensor([rank], dtype=torch.int32, device=f"npu:{local_rank}")
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        expected_sum = world_size * (world_size - 1) // 2
        if int(value.cpu().item()) != expected_sum:
            raise RuntimeError(f"DP all_reduce mismatch: expected {expected_sum}, got {int(value.cpu().item())}")
        dist.barrier()
        if rank == 0:
            print(f"DISPATCH_SMOKE_PASS world_size={world_size} all_reduce_sum={expected_sum}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
