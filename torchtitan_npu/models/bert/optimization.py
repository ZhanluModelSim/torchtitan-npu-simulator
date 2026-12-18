# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Optimizer and learning rate schedule from google-research/bert optimization.py."""

from dataclasses import dataclass

import torch
from torchtitan.components.optim import BaseOptimizer, LRSchedulersContainer


class BertAdamWeightDecay(torch.optim.Optimizer):
    """Google BERT's uncorrected Adam update with decoupled weight decay.

    The original TensorFlow implementation keeps model variables in FP32.  The
    native recipe can run with BF16 parameters, so the moment buffers and the
    elementwise update are kept in FP32 before the result is cast back to the
    parameter dtype.
    """

    def __init__(self, params):
        super().__init__(params, {})
        for group in self.param_groups:
            if group.get("fused") or not group.get("foreach"):
                raise ValueError("BertAdamWeightDecay requires the foreach implementation")
            if not all(0.0 <= beta < 1.0 for beta in group["betas"]) or len(group["betas"]) != 2:
                raise ValueError("BertAdamWeightDecay requires two betas in [0, 1)")
            if group["lr"] < 0 or group["eps"] <= 0 or group["weight_decay"] < 0:
                raise ValueError("Expected a non-negative lr and weight_decay, and a positive eps")
            if any(not p.dtype.is_floating_point for p in group["params"]):
                raise ValueError("BertAdamWeightDecay requires floating-point parameters")

    def load_state_dict(self, state_dict):
        # PyTorch's default loader casts floating optimizer state to the parameter
        # dtype. Keep the original checkpoint tensors out of that conversion.
        state = state_dict["state"].copy()
        moments = []
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            for param_id, param in zip(saved_group["params"], group["params"], strict=True):
                if param_id in state:
                    slots = state[param_id].copy()
                    for key in ("exp_avg", "exp_avg_sq"):
                        if key in slots:
                            value = slots.pop(key).to(device=param.device, dtype=torch.float32)
                            moments.append((param, key, value))
                    state[param_id] = slots
        super().load_state_dict({**state_dict, "state": state})
        for param, key, value in moments:
            self.state[param][key] = value

    @torch.no_grad()
    def step(self, closure=None):  # pyrefly: ignore [bad-override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad.float() for p in params]
            means, variances = [], []
            for param in params:
                state = self.state[param]
                if not state:
                    state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)
                means.append(state["exp_avg"])
                variances.append(state["exp_avg_sq"])

            beta1, beta2 = group["betas"]
            torch._foreach_mul_(means, beta1)
            torch._foreach_add_(means, grads, alpha=1 - beta1)
            torch._foreach_mul_(variances, beta2)
            torch._foreach_addcmul_(variances, grads, grads, value=1 - beta2)
            update = torch._foreach_sqrt(variances)
            torch._foreach_add_(update, group["eps"])
            update = torch._foreach_div(means, update)
            if group["weight_decay"]:
                torch._foreach_add_(update, [param.float() for param in params], alpha=group["weight_decay"])
            # Keep the update in FP32 through learning-rate scaling. The in-place
            # foreach add casts only the final parameter result back to its dtype.
            torch._foreach_add_(params, update, alpha=-group["lr"])
        return loss


@dataclass(kw_only=True, slots=True)
class BertLRSchedulerConfig(LRSchedulersContainer.Config):
    def build(self, *, optimizers, training_steps):
        total = training_steps if self.total_steps is None else self.total_steps
        warmup = self.warmup_steps
        if total <= 0 or not 0 <= warmup <= total:
            raise ValueError("BERT requires 0 <= warmup_steps <= total_steps and total_steps > 0")
        if self.decay_type != "linear" or self.decay_ratio not in (None, 1.0) or self.min_lr_factor != 0:
            raise ValueError("The BERT paper schedule requires full linear decay to zero")

        def factor(step):
            if step < warmup:
                return step / warmup
            return max(0.0, 1.0 - step / total)

        return LRSchedulersContainer(optimizers, factor)


class GoogleBertAdam(BertAdamWeightDecay, BaseOptimizer):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        lr: float
        eps: float = 1e-6
        betas: tuple[float, float] = (0.9, 0.999)
        weight_decay: float = 0.0

    def __init__(self, config, *, params):
        for group in params:
            group.update(
                lr=config.lr, eps=config.eps, betas=config.betas, weight_decay=config.weight_decay, foreach=True
            )
        super().__init__(params)
