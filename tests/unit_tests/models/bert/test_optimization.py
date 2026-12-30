# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import torch
import torch.distributed.checkpoint as dcp

from torchtitan_npu.config import OptimizerConfig
from torchtitan_npu.models.bert.optimization import BertLRSchedulerConfig, GoogleBertAdam


def test_bert_updates_match_uncorrected_adam_through_warmup_and_decay():
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(2)
        model.bias.fill_(2)
    groups = [
        GoogleBertAdam.Config(pattern=name, lr=0.1, weight_decay=decay)
        for name, decay in (("bias", 0), ("weight", 0.01))
    ]
    optimizer = OptimizerConfig(optimizers=groups).build(model_parts=[model])
    scheduler = BertLRSchedulerConfig(warmup_steps=2, min_lr_factor=0).build(optimizers=optimizer, training_steps=5)
    mean = variance = 0.0
    weight = bias = 2.0
    for grad, lr in zip((0.25, -0.5, 0.1, 0.2, -0.3), (0.0, 0.05, 0.06, 0.04, 0.02), strict=True):
        mean = 0.9 * mean + 0.1 * grad
        variance = 0.999 * variance + 0.001 * grad**2
        update = mean / (variance**0.5 + 1e-6)
        weight -= lr * (update + 0.01 * weight)
        bias -= lr * update
        for param in model.parameters():
            param.grad = torch.full_like(param, grad)
        optimizer.step()
        scheduler.step()
        torch.testing.assert_close(model.weight, torch.full_like(model.weight, weight))
        torch.testing.assert_close(model.bias, torch.full_like(model.bias, bias))
    assert [s.get_last_lr() for s in scheduler] == [[0.0], [0.0]]


def test_optimizer_keeps_fp32_moments_with_bfloat16_parameters():
    model = torch.nn.Linear(1, 1, bias=False).to(dtype=torch.bfloat16)
    with torch.no_grad():
        model.weight.fill_(2)
    group = GoogleBertAdam.Config(pattern=r".*", lr=0.1, weight_decay=0.01)
    optimizer = OptimizerConfig(optimizers=[group]).build(model_parts=[model])
    model.weight.grad = torch.full_like(model.weight, 0.25)
    optimizer.step()

    state = optimizer.optimizers[0].state[model.weight]
    assert state["exp_avg"].dtype == torch.float32
    assert state["exp_avg_sq"].dtype == torch.float32
    expected = 2.0 - 0.1 * (0.025 / ((0.001 * 0.25**2) ** 0.5 + 1e-6) + 0.01 * 2.0)
    torch.testing.assert_close(model.weight.float(), torch.full_like(model.weight.float(), expected), rtol=0, atol=0.01)


def test_optimizer_scales_fp32_update_before_bfloat16_cast():
    model = torch.nn.Linear(1, 1, bias=False).to(dtype=torch.bfloat16)
    with torch.no_grad():
        model.weight.fill_(0.015625)
    group = GoogleBertAdam.Config(pattern=r".*", lr=0.005896814757205261, weight_decay=0.0)
    optimizer = OptimizerConfig(optimizers=[group]).build(model_parts=[model])
    model.weight.grad = torch.full_like(model.weight, -3.757214)

    optimizer.step()

    mean = 0.1 * (-3.757214)
    variance = 0.001 * (-3.757214) ** 2
    update = mean / (variance**0.5 + 1e-6)
    expected = torch.tensor(0.015625 - group.lr * update, dtype=torch.bfloat16)
    torch.testing.assert_close(model.weight, expected.reshape_as(model.weight), rtol=0, atol=0)


def test_dcp_resume_preserves_fp32_moments_and_next_update(tmp_path):
    config = OptimizerConfig(optimizers=[GoogleBertAdam.Config(pattern=r".*", lr=0.05, weight_decay=0.01)])
    model = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
    optimizer = config.build(model_parts=[model])
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1)
    for param in model.parameters():
        param.grad = torch.arange(1, param.numel() + 1).reshape_as(param).to(param) / 3
    optimizer.step()
    dcp.save({"model": model, "optimizer": optimizer}, checkpoint_id=tmp_path, no_dist=True)

    resumed = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
    resumed_optimizer = config.build(model_parts=[resumed])
    dcp.load({"model": resumed, "optimizer": resumed_optimizer}, checkpoint_id=tmp_path, no_dist=True)
    for param, restored in zip(model.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(restored, param, rtol=0, atol=0)
        for key in ("exp_avg", "exp_avg_sq"):
            moment = optimizer.optimizers[0].state[param][key]
            assert moment.dtype == torch.float32 and not torch.equal(moment, moment.bfloat16().float())
            torch.testing.assert_close(resumed_optimizer.optimizers[0].state[restored][key], moment, rtol=0, atol=0)
        param.grad = torch.full_like(param, -0.375)
        restored.grad = param.grad.clone()
    optimizer.step()
    resumed_optimizer.step()
    for param, restored in zip(model.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(restored, param, rtol=0, atol=0)
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                resumed_optimizer.optimizers[0].state[restored][key],
                optimizer.optimizers[0].state[param][key],
                rtol=0,
                atol=0,
            )
