# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch

from torchtitan_npu.models.bert.loss import BertQuestionAnsweringLoss


def test_question_answering_loss_sums_start_and_end_cross_entropy():
    loss_fn = BertQuestionAnsweringLoss.Config().build()
    predictions = (torch.tensor([[2.0, 0.0]]), torch.tensor([[0.0, 2.0]]))
    labels = torch.tensor([[0, 1]])
    expected = torch.nn.functional.cross_entropy(predictions[0], labels[:, 0]) + torch.nn.functional.cross_entropy(
        predictions[1], labels[:, 1]
    )
    torch.testing.assert_close(loss_fn(predictions, labels)[0], expected)
