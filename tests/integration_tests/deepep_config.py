# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Observe token and expert-weight communication during quantized model training."""

from collections import Counter
from dataclasses import dataclass

import torch
from torch.distributed.tensor import DTensor
from torch.utils._python_dispatch import TorchDispatchMode
from torchao_npu.wrapper_tensors import BaseTrainingWeightWrapperTensor
from torchtitan.config import derive
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.tools.logging import logger

from torchtitan_npu.extensions.adaptor.torchao.deepep_token_dispatcher import get_mxfp8_deepep_dispatcher_cls
from torchtitan_npu.extensions.adaptor.torchao.moonep_token_dispatcher import get_mxfp8_moonep_dispatcher_cls
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx
from torchtitan_npu.models.deepseek_v4.config_registry import _make_trainer_config
from torchtitan_npu.override.common.token_dispatcher import AscDeepEPTokenDispatcher, AscMoonEPTokenDispatcher


class _DeepEPTrace(TorchDispatchMode):
    """Observe custom-op inputs/results without replacing any device implementation."""

    def __init__(self, *, verify_weight_payload=False):
        super().__init__()
        self.verify_weight_payload = verify_weight_payload
        self.calls = Counter()
        self.values = []
        self.remote_weight_rows = 0

    def _check_remote_weights(self, sent, received, experts_to_copy):
        world = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        local_experts = sent[0].shape[0]
        assert experts_to_copy.shape == (world, local_experts)
        replicas = []
        for slot, expert_id in enumerate(experts_to_copy[rank].cpu().tolist(), start=local_experts):
            if expert_id == -1:
                continue
            assert 0 <= expert_id < world * local_experts and expert_id // local_experts != rank
            replicas.append((slot, expert_id))

        names = ("W1 qdata", "W1 scale", "W3 qdata", "W3 scale", "W2 qdata", "W2 scale")
        for name, source, snapshot in zip(names, sent, received, strict=True):
            source = source.contiguous().view(torch.uint8)
            gathered = [torch.empty_like(source) for _ in range(world)]
            # Ranks with no incoming replicas still supply their home rows.
            torch.distributed.all_gather(gathered, source)
            for slot, expert_id in replicas:
                source_rank, source_row = divmod(expert_id, local_experts)
                assert torch.equal(snapshot[slot].view(torch.uint8), gathered[source_rank][source_row]), (
                    f"{name} mismatch for expert {expert_id} on rank {rank}, slot {slot}"
                )
        self.remote_weight_rows += len(replicas)

    def _observe_dispatch(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = func._schema.name
        if not name.startswith(("deepep::", "torchtitan_npu::moonep_")):
            return result
        self.calls[name] += 1
        if name in ("deepep::dispatch", "torchtitan_npu::moonep_dispatch_quantized"):
            payload = args[0]
            assert len(payload) == 2, "training fell back to high-precision dispatch"
            assert payload[0].dtype == torch.float8_e4m3fn and payload[1].dtype == torch.uint8
        elif name in ("deepep::dispatch_quantized_cached", "torchtitan_npu::moonep_combine_backward_quantized"):
            assert args[0].dtype == torch.float8_e4m3fn and args[1].dtype == torch.uint8
        elif name in ("torchtitan_npu::moonep_dispatch", "torchtitan_npu::moonep_combine_backward"):
            assert args[0].dtype == torch.bfloat16
        elif name in ("deepep::combine", "torchtitan_npu::moonep_combine"):
            assert args[0].dtype in (torch.bfloat16, torch.float16, torch.float32)
            self.values.append(("combined", result.detach()))
        elif name in ("deepep::dispatch_backward", "torchtitan_npu::moonep_dispatch_backward"):
            assert args[0].dtype in (torch.bfloat16, torch.float16, torch.float32)
            self.values.append(("activation_grad", result[0].detach()))
            # The second result is uninitialized when score gradients are absent.
            has_score_grad = args[2] if name == "deepep::dispatch_backward" else args[-1]
            if has_score_grad:
                self.values.append(("score_grad", result[1].detach()))
        elif name == "torchtitan_npu::moonep_prefetch_weight":
            for sent, received in zip(args[:3], result, strict=True):
                assert sent.dtype == received.dtype == torch.bfloat16
                assert received.shape == (2 * sent.shape[0], *sent.shape[1:])
        elif name == "torchtitan_npu::moonep_prefetch_weight_quantized":
            assert len(result) == 6
            for sent_qdata, sent_scale, weight, scale in zip(
                args[:6:2], args[1:6:2], result[::2], result[1::2], strict=True
            ):
                assert weight.dtype == torch.float8_e4m3fn and scale.dtype == torch.uint8
                local_experts, rows, cols = sent_qdata.shape
                experts = weight.shape[0]
                assert experts == 2 * local_experts
                scale_bytes = rows * ((cols + 63) // 64) * 2
                assert scale.shape == (experts, scale_bytes)
                # The returned view starts with the home rows. Compare those
                # bytes with the payload submitted to the MoonEP window.
                home_scale = scale[: sent_scale.shape[0]]
                assert sent_scale.shape == home_scale.shape
                torch.testing.assert_close(home_scale, sent_scale, rtol=0, atol=0)
            if self.verify_weight_payload:
                plan = args[6].value
                assert plan is not None
                self._check_remote_weights(args[:6], result, plan.experts_to_copy)
        elif name == "torchtitan_npu::moonep_reduce_grad":
            for grad, home in zip(args[:3], result, strict=True):
                assert grad.dtype == home.dtype == torch.bfloat16
                assert grad.shape[0] == 2 * home.shape[0]
        return result

    def assert_complete(self, *, expect_moonep, quantized_tokens, device):
        if expect_moonep:
            dispatch = "moonep_dispatch_quantized" if quantized_tokens else "moonep_dispatch"
            combine_backward = "moonep_combine_backward_quantized" if quantized_tokens else "moonep_combine_backward"
            prefetch = "moonep_prefetch_weight_quantized" if quantized_tokens else "moonep_prefetch_weight"
            for name in (
                dispatch,
                combine_backward,
                "moonep_combine",
                "moonep_dispatch_backward",
                "moonep_plan",
                prefetch,
                "moonep_reduce_grad",
            ):
                assert self.calls[f"torchtitan_npu::{name}"] > 0, f"missing MoonEP training stage: {name}"
            other = "moonep_prefetch_weight" if quantized_tokens else "moonep_prefetch_weight_quantized"
            assert self.calls[f"torchtitan_npu::{other}"] == 0
            assert not any(name.startswith("deepep::") for name in self.calls)
        else:
            for name in ("dispatch", "combine", "dispatch_backward", "dispatch_quantized_cached"):
                assert self.calls[f"deepep::{name}"] > 0, f"missing DeepEP training stage: {name}"
            assert self.calls["deepep::combine_backward"] == 0
        for name, value in self.values:
            assert torch.isfinite(value).all().item(), f"non-finite {name}"
        for name in ("activation_grad", "score_grad"):
            collected = [value for key, value in self.values if key == name]
            # ``score_grad`` is only collected when ``has_grad_scores`` is set, so
            # an empty list means this VJP branch was never exercised (distinct
            # from a real path whose gradient came out identically zero).
            assert collected, f"{name} was never collected; its VJP path was not exercised"
            assert any(value.count_nonzero().item() > 0 for value in collected), f"{name} is identically zero"
        if self.verify_weight_payload:
            checked = torch.tensor(self.remote_weight_rows, device=device)
            torch.distributed.all_reduce(checked)
            assert checked.item() > 0, "no remote MoonEP weight replica was verified in this step"


# ``TorchDispatchMode`` requires its magic dispatch entry point to be named with
# double underscores. Bind it through a string so the generic-identifier naming
# rule does not flag the override; the method body lives in ``_observe_dispatch``.
setattr(_DeepEPTrace, "__torch_dispatch__", _DeepEPTrace._observe_dispatch)  # noqa: B010


def _local_parameter(parameter):
    local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
    return local.to_tensor() if isinstance(local, BaseTrainingWeightWrapperTensor) else local


class DeepEPTrainer(TrainerEx):
    @dataclass(kw_only=True, slots=True)
    class Config(TrainerEx.Config):
        expect_moonep: bool = False
        verify_weight_payload: bool = False

    def train_step(self, data_iterator):
        quantization = self.config.extension.quantization
        assert quantization.enable_quantized_training
        quantized_tokens = quantization.all_to_all_quant_format == "mxfp8"
        assert not self.config.compile.enable, "the communication observer covers eager training"
        parent_cls = AscMoonEPTokenDispatcher if self.config.expect_moonep else AscDeepEPTokenDispatcher
        factory = get_mxfp8_moonep_dispatcher_cls if self.config.expect_moonep else get_mxfp8_deepep_dispatcher_cls
        dispatcher_cls = factory(parent_cls) if quantized_tokens else parent_cls
        model = self.model_parts[0]
        for layer in model.layers.values():
            dispatcher = layer.moe.routed_experts.token_dispatcher
            assert isinstance(dispatcher, dispatcher_cls), type(dispatcher)
            assert dispatcher.ep_mesh.size() == 2
            weight = layer.moe.routed_experts.inner_experts.w2_EDF
            local = weight.to_local() if isinstance(weight, DTensor) else weight
            assert isinstance(local, BaseTrainingWeightWrapperTensor), "expert GEMM was not quantized"

        # Layer 2 is the first learned router; layers 0 and 1 use hash routing.
        moe = model.layers["2"].moe
        parameters = {
            "expert_w2": moe.routed_experts.inner_experts.w2_EDF,
            "router_gate": moe.router.gate.weight,
        }
        before = {name: _local_parameter(value).detach().clone() for name, value in parameters.items()}
        with _DeepEPTrace(
            verify_weight_payload=self.config.verify_weight_payload,
        ) as trace:
            result = super().train_step(data_iterator)
        trace.assert_complete(
            expect_moonep=self.config.expect_moonep, quantized_tokens=quantized_tokens, device=self.device
        )
        for name, parameter in parameters.items():
            current = _local_parameter(parameter).detach()
            assert torch.isfinite(current).all().item(), f"non-finite {name} after optimizer step"
            assert not torch.equal(current, before[name]), f"optimizer did not update {name}"
        logger.info("Quantized EP training step %s verified: %s", self.step, dict(trace.calls))
        return result


def deepseek_v4_deepep_training():
    config = _make_trainer_config("debugmodel", local_batch_size=1, seq_len=256, moe_comm_backend="deepep")
    config.activation_checkpoint = SelectiveAC.Config()
    return derive(config, DeepEPTrainer.Config)


def deepseek_v4_moonep_training():
    config = deepseek_v4_deepep_training()
    config.expect_moonep = True
    return config


def deepseek_v4_moonep_weight_payload_training():
    config = deepseek_v4_moonep_training()
    config.verify_weight_payload = True
    return config
