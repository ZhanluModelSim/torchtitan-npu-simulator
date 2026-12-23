# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""sys2mot bridge onto the shared clamped-SwiGLU virtual boundary.

The reference runs both activation sites (the dense ``SwiGLU`` MLP and the
MoE ``RoutedExperts`` activation, ``model.py`` lines 193-196 and 443) as
``F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)`` eager chains.
The boundary keeps the three projection GEMMs (or grouped GEMMs) eager and
folds the clamp/silu/multiply chain into the shared ``virt.swiglu_clamp``
op (see ``compat/virt_swiglu.py`` for the neutral registration): gate
clamped from above before silu, the multiplied operand clamped on both
sides, product unclamped.  ``limit=0`` disables clamping (dense
``SwiGLU.Config.limit`` default), passed as ``None`` to the shared boundary,
matching the reference ``if self.limit:`` gate.
"""

from __future__ import annotations

import torch

from torchtitan_simulator.compat.virt_swiglu import swiglu_clamp


def _install_swiglu(scope) -> dict[str, str]:
    from torch.distributed.tensor import DTensor

    from torchtitan_npu.models.sys2mot.model import GroupedExperts, SwiGLU

    def swiglu_forward(self, x: torch.Tensor) -> torch.Tensor:
        act = swiglu_clamp(self.up(x), self.gate(x), self.limit or None)
        return self.down(act)

    def routed_forward(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(self.w_gate_EFD, DTensor):
            w_gate_EFD = self.w_gate_EFD.to_local()
            w_up_EFD = self.w_up_EFD.to_local()
            w_down_EDF = self.w_down_EDF.to_local()
        else:
            w_gate_EFD = self.w_gate_EFD
            w_up_EFD = self.w_up_EFD
            w_down_EDF = self.w_down_EDF

        offsets_E = torch.cumsum(num_tokens_per_expert_E, dim=0, dtype=torch.int32)
        gate_RF = self._grouped_mm(A=x_RD.bfloat16(), B_t=w_gate_EFD.bfloat16().transpose(-2, -1), offs=offsets_E)
        up_RF = self._grouped_mm(A=x_RD.bfloat16(), B_t=w_up_EFD.bfloat16().transpose(-2, -1), offs=offsets_E)
        act_RF = swiglu_clamp(up_RF, gate_RF, self.swiglu_limit or None)
        return self._grouped_mm(
            A=act_RF.bfloat16(), B_t=w_down_EDF.bfloat16().transpose(-2, -1), offs=offsets_E
        ).type_as(x_RD)

    scope.replace(SwiGLU, "forward", swiglu_forward)
    scope.replace(GroupedExperts, "forward", routed_forward)
    return {
        "swiglu_capture_boundary": "virt.swiglu_clamp",
        "swiglu_backward_capture_boundary": "virt.swiglu_clamp_backward",
    }


def install_sys2mot_swiglu_meta_support(scope) -> dict[str, str]:
    # The shared virt registration (op, fake impl, autograd, tensor
    # semantics) already ran on ``compat.virt_swiglu`` import.
    return _install_swiglu(scope)


__all__ = ["install_sys2mot_swiglu_meta_support"]
