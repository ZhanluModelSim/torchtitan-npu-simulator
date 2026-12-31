"""Regression coverage for MotVLA fused-operator prediction routes."""

import pytest
from torchtitan_simulator.cost.hardware import npu_910b3
from torchtitan_simulator.cost.op_cost_model import compute_cost
from torchtitan_simulator.ir.tensor_meta import TensorMeta


def _tensor(name: str, shape: tuple[int, ...], dtype: str = "float32") -> TensorMeta:
    return TensorMeta(name, shape, dtype, "meta")


@pytest.mark.parametrize(
    ("op_type", "raw_op_type", "inputs", "outputs", "attrs"),
    [
        (
            "fused_rms_norm",
            "fused.rms_norm.default",
            [_tensor("x", (1, 32, 64)), _tensor("weight", (64,))],
            [_tensor("y", (1, 32, 64)), _tensor("rstd", (1, 32, 1), "float32")],
            {"epsilon": 1e-6},
        ),
        (
            "fused_rms_norm_grad",
            "fused.rms_norm_grad.default",
            [
                _tensor("dy", (1, 32, 64)),
                _tensor("x", (1, 32, 64)),
                _tensor("weight", (64,)),
                _tensor("rstd", (1, 32, 1), "float32"),
            ],
            [_tensor("dx", (1, 32, 64)), _tensor("dweight", (64,))],
            {"epsilon": 1e-6},
        ),
        (
            "fused_gqa_sink_attention",
            "fused.gqa_sink_attention.default",
            [
                _tensor("q", (1, 32, 4, 16)),
                _tensor("k", (1, 32, 2, 16)),
                _tensor("v", (1, 32, 2, 16)),
                _tensor("allowed", (1, 32, 32), "bool"),
                _tensor("sink", (4,)),
            ],
            [_tensor("out", (1, 32, 4, 16))],
            {
                "batch": 1,
                "seq_q": 32,
                "seq_kv": 32,
                "head_num_q": 4,
                "head_num_kv": 2,
                "head_dim_qk": 16,
                "head_dim_v": 16,
                "mask_type": "dense",
                "extra_softmax_slots": 1,
            },
        ),
        (
            "fused_gqa_sink_attention_grad",
            "fused.gqa_sink_attention_grad.default",
            [
                _tensor("q", (1, 32, 4, 16)),
                _tensor("k", (1, 32, 2, 16)),
                _tensor("v", (1, 32, 2, 16)),
                _tensor("allowed", (1, 32, 32), "bool"),
                _tensor("sink", (4,)),
                _tensor("dy", (1, 32, 4, 16)),
            ],
            [
                _tensor("dq", (1, 32, 4, 16)),
                _tensor("dk", (1, 32, 2, 16)),
                _tensor("dv", (1, 32, 2, 16)),
                _tensor("dsink", (4,)),
            ],
            {
                "batch": 1,
                "seq_q": 32,
                "seq_kv": 32,
                "head_num_q": 4,
                "head_num_kv": 2,
                "head_dim_qk": 16,
                "head_dim_v": 16,
                "mask_type": "dense",
                "extra_softmax_slots": 1,
            },
        ),
        (
            "nonzero",
            "aten.nonzero_static.default",
            [_tensor("mask", (32, 32), "int32")],
            [_tensor("indices", (128, 2), "int64")],
            {},
        ),
        (
            "routing_bincount",
            "routing.bincount_with_size.default",
            [_tensor("routes", (128,), "int32")],
            [_tensor("counts", (8,), "int32")],
            {},
        ),
        (
            "comparisons",
            "aten.eq.Scalar",
            [_tensor("routes", (128,), "int32")],
            [_tensor("selected", (128,), "bool")],
            {},
        ),
    ],
)
def test_motvla_operator_routes_are_predictable(
    op_type, raw_op_type, inputs, outputs, attrs
) -> None:
    estimate = compute_cost(
        op_type,
        inputs,
        outputs,
        npu_910b3(),
        raw_op_type=raw_op_type,
        attrs=attrs,
    )
    assert not estimate.unknown
    assert estimate.duration_us is not None and estimate.duration_us > 0
