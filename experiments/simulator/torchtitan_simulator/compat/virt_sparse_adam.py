# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared host SparseAdam virtual boundary (``virt.sparse_adam_update``).

One neutral capture boundary records the per-table SparseAdam update for
every model whose host-offload Engram tables train through the sparse
gradient exemption. The native functional coalesces the sparse gradient and
masks the moments through SparseMeta kernels that do not exist, so the
simulator records the update at this declared boundary instead: the same
parameter selection, state materialization and per-table work as production,
executed only in Meta capture. The sparse gradient enters as its dense
index/value rows. Real-device calls fail explicitly.
"""

import torch

from torchtitan_simulator.capture.tensor_semantics import (
    OperatorTensorSemantics,
    TensorMeaning,
    register_tensor_semantics,
)


@torch.library.custom_op("virt::sparse_adam_update", mutates_args=("parameter", "exp_avg", "exp_avg_sq"))
def sparse_adam_update(
    parameter: torch.Tensor,
    grad_indices: torch.Tensor,
    grad_values: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    step: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> None:
    raise RuntimeError("the virtual SparseAdam update is available only for Meta simulation")


@sparse_adam_update.register_fake
def _sparse_adam_update_meta(parameter, grad_indices, grad_values, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps):
    return None


register_tensor_semantics(
    "virt.sparse_adam_update.default",
    OperatorTensorSemantics(
        inputs=(
            ("parameter", TensorMeaning("host_table_weight", ("table_row", "embedding_dim"))),
            ("grad_indices", TensorMeaning("host_sparse_gradient_row_ids", ("sparse_dim", "sparse_entry"))),
            ("grad_values", TensorMeaning("host_sparse_gradient_values", ("sparse_entry", "embedding_dim"))),
            ("exp_avg", TensorMeaning("first_moment", ("table_row", "embedding_dim"))),
            ("exp_avg_sq", TensorMeaning("second_moment", ("table_row", "embedding_dim"))),
        ),
        outputs=(
            TensorMeaning("host_table_weight", ("table_row", "embedding_dim")),
            TensorMeaning("first_moment", ("table_row", "embedding_dim")),
            TensorMeaning("second_moment", ("table_row", "embedding_dim")),
        ),
    ),
)

__all__ = ["sparse_adam_update"]
