# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torchtitan.components.optim import AdamW
from torchtitan.config.override import OverrideConfig, apply_overrides

from tests.unit_tests.override.common.test_swap_optimizer import _patch_fake_swap_runtime
from torchtitan_npu.config.configs import OptimConfig, OptimizerConfig


def test_novaswap_fp32_master_resume_matches_adamw(tmp_path, monkeypatch):
    _patch_fake_swap_runtime(monkeypatch)
    root = OptimConfig(optimizer=OptimizerConfig(optimizers=[AdamW.Config(pattern=".*", lr=0.002, weight_decay=0.1)]))
    apply_overrides(OverrideConfig(imports=["torchtitan_npu.override.common.fp32_master_adamw.novaswap"]), root)
    model = torch.nn.Linear(4, 2, dtype=torch.bfloat16)
    container = root.optimizer.build(model_parts=[model])
    reference = copy.deepcopy(model).float()
    expected = torch.optim.AdamW(
        reference.parameters(),
        lr=0.002,
        weight_decay=0.1,
        betas=container.optimizers[0].param_groups[0]["betas"],
        eps=container.optimizers[0].param_groups[0]["eps"],
        foreach=False,
        fused=False,
    )
    for iteration in range(3):
        grad = (iteration + 1) * 0.137
        for weight, ref in zip(model.parameters(), reference.parameters(), strict=True):
            weight.grad = torch.full_like(weight, grad)
            ref.grad = weight.grad.float()
        expected.step()
        container.step()
        state = container.state_dict()
        for (name, weight), ref in zip(model.named_parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(weight, ref.bfloat16(), rtol=0, atol=0)
            for field in ("fp32_master", "exp_avg", "exp_avg_sq", "step"):
                gold = ref if field == "fp32_master" else expected.state[ref][field]
                torch.testing.assert_close(state[f"state.{name}.{field}"], gold, rtol=0, atol=0)
        if iteration == 0:
            dcp.save({"model": model, "optimizer": container}, checkpoint_id=tmp_path)
            model = torch.nn.Linear(4, 2, dtype=torch.bfloat16)
            container = root.optimizer.build(model_parts=[model])
            dcp.load({"model": model, "optimizer": container}, checkpoint_id=tmp_path)
    bad = dict(container.state_dict())
    del bad["state.weight.fp32_master"]
    with pytest.raises(ValueError, match="FP32 checkpoint state"):
        container.load_state_dict(bad)
    for key, value in (("state.weight.step", None), ("param_groups.weight.amsgrad", True)):
        bad = dict(container.state_dict())
        bad[key] = value
        with pytest.raises(ValueError, match=r"step|amsgrad"):
            container.load_state_dict(bad)
