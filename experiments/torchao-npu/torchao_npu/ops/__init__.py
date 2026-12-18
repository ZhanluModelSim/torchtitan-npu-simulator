# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Low-precision NPU operators.

Import ops from their concrete submodules; each submodule declares its
public surface via ``__all__``:

- :mod:`torchao_npu.ops.block_mx_ops` — Block MX matmul ops
- :mod:`torchao_npu.ops.float8_ops` — FP8 row-wise fake quantization
- :mod:`torchao_npu.ops.hif8_ops` — Per-tensor HiF8 matmul ops (current/constant tensor scaling)
- :mod:`torchao_npu.ops.int8_ops` — W8A8 integer matmul ops
- :mod:`torchao_npu.ops.mx_ops` — MX (FP8/FP4) matmul and (de)quantization ops
- :mod:`torchao_npu.ops.mxfp8_all_to_all` — Asymmetric MXFP8 all-to-all exchanges
- :mod:`torchao_npu.ops.mxfp8_deepep_payload` — MXFP8 DeepEP payload codec
- :mod:`torchao_npu.ops.mxfp8_wire` — MXFP8 activation wire primitives (quantize/dequantize)
"""
