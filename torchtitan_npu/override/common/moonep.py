# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MoonEP expert computation with fused W13/W2 replica weights."""

from dataclasses import dataclass, replace
from typing import cast

import torch
import torch_remat as remat
from torch.func import functional_call
from torchtitan.config.transform import ModelConfigTransform, convert_config_type
from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh
from torchtitan.models.base.module import Module
from torchtitan.models.common.moe import RoutedExperts

from torchtitan_npu.override.common.token_dispatcher import AscMoonEPTokenDispatcher


class MoonEPRoutedExperts(RoutedExperts):
    """Compute with the local and replica weights selected by the MoonEP plan."""

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        pass

    def __init__(self, config: Config):
        dispatcher = config.token_dispatcher
        if not isinstance(dispatcher, AscMoonEPTokenDispatcher.Config):
            raise ValueError("MoonEPExpertsTransform requires the asc_moonep dispatcher override.")
        for name in ("w13", "w2"):
            if getattr(getattr(config, name), "_torchao_npu_config", None) is not None:
                raise ValueError(f"MoonEP does not support quantized expert weights; {name} is quantized.")
        dispatcher = replace(
            dispatcher,
            hidden_dim=config.w13.in_features,
            expert_hidden_dim=config.w13.out_features,
        )
        super().__init__(replace(config, token_dispatcher=dispatcher))

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del padding_mask_T
        dispatcher = cast("AscMoonEPTokenDispatcher", self.token_dispatcher)
        routed_input_rd, _, metadata = dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            num_local_tokens_per_expert_E,
            expert_weights=(self.w13.weight, self.w2.weight),
        )
        offsets_e = metadata.cu_seqlens
        w13, w2 = metadata.staged_weights
        with maybe_set_sparse_mesh():
            remat.recompute_needs_tensor(routed_input_rd)
            gate_up_r2f = functional_call(self.w13, {"weight": w13}, (routed_input_rd.bfloat16(), offsets_e))
            remat.recompute_needs_tensor(gate_up_r2f)
            hidden_rf = self.activation_fn(gate_up_r2f, offsets=offsets_e)
            if metadata.routed_scores_R is not None:
                hidden_rf = (hidden_rf.float() * metadata.routed_scores_R.float().reshape(-1, 1)).to(hidden_rf.dtype)
            routed_output_rd = functional_call(self.w2, {"weight": w2}, (hidden_rf, offsets_e))
            if routed_output_rd.dtype != routed_input_rd.dtype or self.output_postprocess is not None:
                remat.recompute_needs_tensor(routed_output_rd)
            routed_output_rd = routed_output_rd.type_as(routed_input_rd)
            if self.output_postprocess is not None:
                routed_output_rd = self.output_postprocess(routed_output_rd)
        return dispatcher.combine(routed_output_rd, metadata, x_TD)


class MoonEPExpertsTransform(ModelConfigTransform):
    """Replace expert configs before the dispatcher and activation overrides run."""

    def transform(self, model: Module.Config) -> Module.Config:
        for _, experts, parent, name in model.traverse(RoutedExperts.Config):
            assert parent is not None and isinstance(name, str)
            setattr(parent, name, convert_config_type(experts, MoonEPRoutedExperts))
        return model
