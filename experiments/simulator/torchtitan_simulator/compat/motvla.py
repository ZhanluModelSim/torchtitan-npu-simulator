# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Give data-dependent MotVLA selection operators a shape on Meta."""

import torch
from torch import Tensor


@torch.library.custom_op("routing::bincount_with_size", mutates_args=())
def _bincount_with_size(indices: Tensor, size: int) -> Tensor:
    return indices.bincount(minlength=size)


@_bincount_with_size.register_fake
def _bincount_with_size_fake(indices, size):
    return indices.new_empty((size,), dtype=torch.int64)


def install_motvla_meta_routing(scope, *, image_tokens, prefix_tokens):
    from torchtitan_npu.models.motvla.model import MoE

    native_select = MoE._select_expert
    native_count = MoE._count_selected
    native_valid_rows = MoE._valid_rows

    def valid_rows(module, valid):
        if valid.device.type != "meta":
            return native_valid_rows(module, valid)
        return torch.nonzero_static(valid.flatten(), size=valid.numel() - 7).flatten()

    def select(module, ids, valid, expert):
        if ids.device.type != "meta":
            return native_select(module, ids, valid, expert)
        valid_tokens = valid.numel() - 7
        quotient, remainder = divmod(valid_tokens * module.c.topk, module.c.experts)
        mask = (ids == expert) & valid.flatten()[:, None]
        return torch.nonzero_static(mask, size=quotient + (expert < remainder)).unbind(1)

    def count(module, ids, take, *, is_image):
        if ids.device.type != "meta":
            return native_count(module, ids, take, is_image=is_image)
        # The input adapter supplies all visual tokens and seven text pads.
        visual_count = take.numel() // prefix_tokens * image_tokens
        num_tokens = visual_count if is_image else take.numel() - visual_count - 7
        selected_rows = torch.nonzero_static(take, size=num_tokens).flatten()
        return _bincount_with_size(ids[selected_rows].flatten(), module.c.experts).float()

    scope.replace(MoE, "_valid_rows", valid_rows)
    scope.replace(MoE, "_select_expert", select)
    scope.replace(MoE, "_count_selected", count)
