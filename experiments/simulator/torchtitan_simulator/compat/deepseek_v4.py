# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Meta-capture and input-seam support for DeepSeek-V4.

Two targeted bridges keep the simulator aligned with the upstream #4897/#4116/#4617
DeepSeek-V4 contract without re-introducing legacy hooks in the model package:

1. ``install_deepseek_v4_input_adapter`` binds the runner's transitional
   ``build_attention_masks`` seam on ``DeepSeekV4Model`` (inherited by FSDP2's
   ``FSDPDeepSeekV4Model``) directly to ``DeepSeekV4Model.preprocess_inputs``,
   exercising the native attention-metadata map, ``doc_chunk`` CP sharding,
   rank-local ``AscV4Metadata.prepare_cp_metadata``, and global MTP batch
   preparation on CPU before lifting to Meta.
2. ``install_deepseek_v4_meta_support`` bridges ``CarryExchange._bounds`` on
   Meta tensors using the host ``cu_seqlens`` values preserved by
   ``to_meta_metadata``, avoiding data-dependent boolean indexing on Meta while
   preserving the exact clipped boundary length.
"""

from __future__ import annotations

from functools import wraps
from types import SimpleNamespace

import torch

from torchtitan_simulator.capture.dispatch_capture import host_only_work


def _build_attention_masks(self, tokens, labels, extra_inputs, *, cp_mesh=None, load_balancer_type=None):
    """Delegate the runner's transitional seam to ``DeepSeekV4Model.preprocess_inputs``.

    The runner invokes this hook on CPU tensors before lifting the inputs and
    metadata to Meta, so ``spmd_backend`` stays ``None`` here; SPMD annotations
    attach later inside ``train_context()`` on the Meta inputs.
    """
    parallel_dims = SimpleNamespace(
        cp_enabled=cp_mesh is not None,
        get_mesh=lambda name: cp_mesh if name == "cp" else None,
    )
    parallelism = SimpleNamespace(
        spmd_backend=None,
        context_parallel_load_balancer=load_balancer_type,
        context_parallel_ptrr_mask_key=None,
    )
    return self.preprocess_inputs(
        {**extra_inputs, "input": tokens},
        labels,
        parallel_dims=parallel_dims,
        device=tokens.device,
        parallelism=parallelism,
    )


def install_deepseek_v4_input_adapter(scope) -> None:
    """Bind the runner's transitional input contract to ``preprocess_inputs``."""
    from torchtitan_npu.models.deepseek_v4.model import DeepSeekV4Model

    scope.replace(DeepSeekV4Model, "build_attention_masks", _build_attention_masks)


def install_deepseek_v4_meta_support(scope) -> None:
    """Bridge ``CarryExchange._bounds`` boolean masking on Meta ``cu_seqlens``."""
    from torchtitan_npu.models.deepseek_v4.cp_compressor import CarryExchange

    original_bounds = CarryExchange._bounds

    @wraps(original_bounds)
    def _meta_carry_bounds(self, cu_seqlens: torch.Tensor, *, first: int, width: int) -> torch.Tensor:
        if cu_seqlens.device.type != "meta":
            return original_bounds(self, cu_seqlens, first=first, width=width)
        host = getattr(cu_seqlens, "_sim_host_attention_values", None)
        if host is None:
            raise RuntimeError("CarryExchange._bounds on Meta requires host cu_seqlens values")
        with host_only_work():
            host_bounds = original_bounds(
                self,
                torch.tensor(host, dtype=cu_seqlens.dtype, device="cpu"),
                first=first,
                width=width,
            )
            host_values = tuple(host_bounds.tolist())
        result = cu_seqlens.new_empty(host_bounds.shape, dtype=torch.int32)
        setattr(result, "_sim_host_attention_values", host_values)  # noqa: B010
        return result

    scope.replace(CarryExchange, "_bounds", _meta_carry_bounds)


__all__ = ["install_deepseek_v4_input_adapter", "install_deepseek_v4_meta_support"]
