# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch._inductor.ir


def apply():
    original = torch._inductor.ir.FallbackKernel.get_inputs_that_alias_output

    def get_inputs_that_alias_output(self):
        # Torch 2.15 drops aliases for auto-functionalizable custom ops. After
        # reinplace, reusing the input would overwrite the saved rotated KV.
        rope = getattr(torch.ops.torchtitan_npu, "ascendc_partial_rotary_mul_", None)
        if rope is not None and self.op_overload is rope.default:
            return self.alias_names
        return original(self)

    torch._inductor.ir.FallbackKernel.get_inputs_that_alias_output = get_inputs_that_alias_output


apply()
