# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch
from torchtitan.config import derive, override

from torchtitan_npu.models.bert.model import BertSelfAttention


class AscBertSelfAttention(BertSelfAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(BertSelfAttention.Config):
        pass

    @staticmethod
    def prepare_attention_bias(attention_bias: torch.Tensor, seq_len: int) -> torch.Tensor:
        # All queries block the same padding keys. CANN requires a contiguous square mask.
        return attention_bias.ne(0).expand(-1, 1, seq_len, -1).contiguous()

    def _attend(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_bias: torch.Tensor
    ) -> torch.Tensor:
        # An attention module can also be called directly with the usual additive bias.
        if (
            attention_bias.dtype != torch.bool
            or attention_bias.size(-2) != query.size(1)
            or not attention_bias.is_contiguous()
        ):
            attention_bias = self.prepare_attention_bias(attention_bias, query.size(1))
        return torch.ops.npu.npu_fusion_attention_v3(
            query,
            key,
            value,
            self.num_attention_heads,
            "BSH",
            atten_mask=attention_bias,
            scale=self.head_dim**-0.5,
            keep_prob=1.0 - self.dropout_prob if self.training else 1.0,
            sparse_mode=1,
        )[0]


@override(target=BertSelfAttention.Config, exact=True, description="Use NPU fused bidirectional BERT attention")
def fused_attention(cfg: BertSelfAttention.Config) -> AscBertSelfAttention.Config:
    return derive(cfg, AscBertSelfAttention.Config)
