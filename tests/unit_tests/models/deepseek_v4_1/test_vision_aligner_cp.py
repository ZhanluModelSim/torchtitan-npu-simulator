# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""CP-invariant vision aligner: its CP boundary sums gradients across ranks."""

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.cpu


def _run_aligner_cp(rank, init_method):
    import spmd_types as spmd
    from torchtitan.distributed import parallelism_context as parallelism_context_module
    from torchtitan.distributed.parallelism_context import ParallelismContext

    from torchtitan_npu.models.deepseek_v4_1.vision.vision_flavors import vision_aligner_config

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        with patch.object(parallelism_context_module, "device_type", "cpu"):
            context = ParallelismContext(
                dp_replicate=1, dp_shard=1, cp=2, tp=1, pp=1, ep=1, world_size=2, enable_sequence_parallel=False
            )
            context.build_mesh()

        torch.manual_seed(0)
        aligner = vision_aligner_config(vision_dim=8, text_dim=6, downsample_ratio=3).build()
        reference = vision_aligner_config(vision_dim=8, text_dim=6, downsample_ratio=3).build()
        reference.load_state_dict(aligner.state_dict())
        aligner._parallelize(context)

        grid_thw = torch.tensor([[1, 5, 7]], dtype=torch.long)
        torch.manual_seed(1)
        hidden_states = torch.randn(5 * 7, 8)
        # Match the annotations production gives multimodal inputs so typechecking
        # verifies the aligner's CP-invariant out_src and CP-replicated out_dst.
        layout = spmd.SpmdType({"dp": spmd.V, "cp": spmd.I, "tp": spmd.I})
        with context.activate_spmd(typechecking=True):
            spmd.assert_type(hidden_states, layout)
            spmd.assert_type(grid_thw, layout)
            output = aligner(hidden_states, grid_thw=grid_thw)

        # Each rank's loss covers only its own rows; the CP boundary must sum them.
        output.chunk(2)[rank].sum().backward()

        reference(hidden_states, grid_thw=grid_thw).sum().backward()
        reference_grads = {name: parameter.grad for name, parameter in reference.named_parameters()}
        for name, parameter in aligner.named_parameters():
            gradient = parameter.grad
            if hasattr(gradient, "full_tensor"):
                gradient = gradient.full_tensor()
            torch.testing.assert_close(gradient, reference_grads[name], rtol=0, atol=1e-6)
    finally:
        dist.destroy_process_group()


def test_cp_invariant_aligner_sums_gradients_across_cp_ranks(tmp_path, monkeypatch):
    # pytest's importlib mode creates the deepseek_v4_1 package in the parent;
    # spawned processes need its real parent directory to resolve this worker.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    mp.spawn(_run_aligner_cp, args=(f"file://{tmp_path / 'gloo-init'}",), nprocs=2, join=True)
