# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dense Qwen3 CP selection, host sharding, and real Gloo head exchanges."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torchtitan import config as titan_config
from torchtitan.distributed import ParallelDims, utils
from torchtitan.distributed import parallel_dims as parallel_dims_module
from torchtitan.models.common.attention import VarlenAttention, VarlenMetadata
from torchtitan.models.qwen3 import parallelize as upstream_parallelize

from torchtitan_npu.models.qwen3 import model as qwen3_model
from torchtitan_npu.models.qwen3.config_registry import qwen3_32b_smoketest
from torchtitan_npu.override.common import varlen_attention

pytestmark = pytest.mark.cpu

_ASC = "torchtitan_npu.override.common.varlen_attention.asc"
_ASC_CP = "torchtitan_npu.override.common.varlen_attention.asc_cp"
_WIDTH = 16
_Q_HEADS = 4
_KV_HEADS = 2
_HEAD_SIZE = 2


def _cp_config(imports):
    config = qwen3_32b_smoketest()
    config.parallelism.context_parallel_degree = 2
    config.parallelism.data_parallel_shard_degree = 1
    config.parallelism.spmd_backend = "spmd_types"
    config.override.imports = list(imports)
    # This is deliberately before apply_overrides, matching Trainer. The
    # subclass must bypass only the upstream pre-override blanket rejection.
    config.model_spec.model.update_from_config(config=config)
    return config


def _parallelize_without_fsdp(config, model, dims):
    with patch.object(upstream_parallelize, "apply_fsdp_to_decoder") as fsdp:
        result = config.model_spec.parallelize_fn(
            model,
            parallel_dims=dims,
            training=config.training,
            parallelism=config.parallelism,
            compile_config=config.compile,
            ac_config=None,
            dump_folder="",
        )
    assert result is model
    fsdp.assert_called_once()
    return fsdp


def _build_dims(config):
    dims = ParallelDims.from_config(config.parallelism, 2)
    with patch.object(parallel_dims_module, "device_type", "cpu"):
        dims.build_mesh()
    return dims


def test_cp1_delegates_to_upstream_without_installing_dense_cp():
    model = object()
    dims = SimpleNamespace(cp_enabled=False)
    delegated = object()

    with patch.object(qwen3_model, "_parallelize_qwen3", return_value=delegated) as upstream:
        result = qwen3_model.parallelize_qwen3_npu(model, parallel_dims=dims, marked="original")

    assert result is delegated
    upstream.assert_called_once_with(model, parallel_dims=dims, marked="original")


@pytest.mark.parametrize("imports", [[], [_ASC]], ids=["default-varlen", "non-cp-asc"])
def test_cp_rejects_models_without_the_selected_cp_implementation(imports):
    config = _cp_config(imports)
    titan_config.apply_overrides(config.override, config)
    with torch.device("meta"):
        model = config.model_spec.model.build()
    dims = SimpleNamespace(cp_enabled=True, tp_enabled=False, ep_enabled=False)

    with (
        patch.object(qwen3_model, "_parallelize_qwen3") as upstream,
        pytest.raises(NotImplementedError, match="asc_cp"),
    ):
        config.model_spec.parallelize_fn(
            model,
            parallel_dims=dims,
            training=config.training,
            parallelism=config.parallelism,
            compile_config=config.compile,
            ac_config=None,
            dump_folder="",
        )

    upstream.assert_not_called()
    assert not getattr(model, "_qwen3_dense_cp_shard_installed", False)


def test_default_asc_and_asc_cp_cannot_both_claim_dense_attention():
    config = _cp_config([_ASC, _ASC_CP])

    with pytest.raises(ValueError, match="both claim"):
        titan_config.apply_overrides(config.override, config)

    assert all(
        type(layer.attention.inner_attention) is VarlenAttention.Config for layer in config.model_spec.model.layers
    )


def _packed_host_batch():
    tokens = torch.arange(_WIDTH).unsqueeze(0)
    labels = tokens + 20
    positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 7]])
    return tokens, labels, positions


def _host_shard_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=45))
    previous_backend = utils.get_spmd_backend()
    try:
        utils.set_spmd_backend("spmd_types")
        config = _cp_config([_ASC_CP])
        replacements = titan_config.apply_overrides(config.override, config)
        assert len(replacements) == 4
        assert all(
            isinstance(layer.attention.inner_attention, varlen_attention.AscCPVarlenAttention.Config)
            for layer in config.model_spec.model.layers
        )
        with torch.device("meta"):
            model = config.model_spec.model.build()
        dims = _build_dims(config)
        fsdp = _parallelize_without_fsdp(config, model, dims)
        assert fsdp.call_args.kwargs["dp_mesh_dims"].shard == ("dp_shard", "cp")
        cp_mesh = dims.get_mesh("cp")
        assert all(
            type(block.attention.inner_attention) is varlen_attention.AscCPVarlenAttention
            and block.attention.inner_attention.context_parallel_mesh is cp_mesh
            for block in model.layers.values()
        )

        tokens, labels, positions = _packed_host_batch()
        produced = []
        original_get_masks = model.get_attention_masks

        def get_masks(*, positions):
            masks = original_get_masks(positions=positions)
            produced.append(masks)
            return masks

        model.get_attention_masks = get_masks
        local_tokens, local_labels, extra = model.build_attention_masks(
            tokens,
            labels,
            {"positions": positions},
            cp_mesh=cp_mesh,
            load_balancer_type=None,
        )

        shard = slice(rank * (_WIDTH // 2), (rank + 1) * (_WIDTH // 2))
        torch.testing.assert_close(local_tokens, tokens[:, shard])
        torch.testing.assert_close(local_labels, labels[:, shard])
        torch.testing.assert_close(extra["positions"], positions[:, shard])
        assert tokens.tolist() == [list(range(_WIDTH))]
        assert labels.tolist() == [list(range(20, 20 + _WIDTH))]
        assert positions.tolist() == _packed_host_batch()[2].tolist()
        masks = extra["attention_masks"]
        assert masks is produced[0]
        assert isinstance(masks, VarlenMetadata)
        # Local Q rows still attend to global packed documents. These are not
        # recomputed from this rank's reset positions or shifted to zero.
        assert masks.cu_seq_q.tolist() == [0, 3, 8, 16]
        assert masks.cu_seq_k.tolist() == [0, 3, 8, 16]
        assert masks.max_q == masks.max_k == 8
        dist.barrier()
    finally:
        utils.set_spmd_backend(previous_backend)
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires a CPU Gloo process group")
def test_native_cp_parallelize_shards_host_batch_and_preserves_global_documents(tmp_path):
    torch.multiprocessing.spawn(
        _host_shard_worker,
        args=((tmp_path / "qwen3-host-cp").as_uri(),),
        nprocs=2,
        join=True,
    )


def _values(heads, offset):
    count = _WIDTH * heads * _HEAD_SIZE
    return (torch.arange(count, dtype=torch.float32) + offset).reshape(1, _WIDTH, heads, _HEAD_SIZE) / 64


def _reference(query, key, value):
    group = torch.arange(_Q_HEADS) // (_Q_HEADS // _KV_HEADS)
    q = query.to(torch.bfloat16)
    k = key.to(torch.bfloat16).index_select(2, group)
    v = value.to(torch.bfloat16).index_select(2, group)
    return (q + 2 * k - 3 * v).to(query.dtype)


def _global_metadata():
    offsets = torch.tensor([0, 3, 8, 16], dtype=torch.int32)
    return VarlenMetadata(offsets, offsets, 8, 8, (0, 3, 8, 16))


def _kernel_receiver(calls):
    def receive(**kwargs):
        calls.append(kwargs.copy())
        query, key, value = (kwargs[name] for name in ("query", "key", "value"))
        groups = query.size(1) // key.size(1)
        return query + 2 * key.repeat_interleave(groups, 1) - 3 * value.repeat_interleave(groups, 1)

    return receive


def _attention_exchange_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=45))
    try:
        mesh = torch.distributed.device_mesh.init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
        attention = varlen_attention.AscCPVarlenAttention.Config().build()
        attention.context_parallel_mesh = mesh
        full_q = _values(_Q_HEADS, -40).requires_grad_()
        full_k = _values(_KV_HEADS, 17).requires_grad_()
        full_v = _values(_KV_HEADS, -25).requires_grad_()
        token_shard = slice(rank * 8, (rank + 1) * 8)
        local_q = full_q.detach()[:, token_shard].clone().requires_grad_()
        # The real GQA local_map has already all-gathered these inputs over CP.
        local_k = full_k.detach().clone().requires_grad_()
        local_v = full_v.detach().clone().requires_grad_()
        metadata = _global_metadata()
        calls = []

        with patch.object(varlen_attention, "_fusion_attention_v3", _kernel_receiver(calls)):
            actual = attention(
                local_q,
                local_k,
                local_v,
                attention_masks=metadata,
                enable_gqa=True,
                scale=0.25,
            )

            assert len(calls) == 1
            call = calls[0]
            local_q_heads = _Q_HEADS // 2
            q_heads = slice(rank * local_q_heads, (rank + 1) * local_q_heads)
            kv_head = slice(rank, rank + 1)
            for name, source in (
                ("query", full_q[:, :, q_heads]),
                ("key", full_k[:, :, kv_head]),
                ("value", full_v[:, :, kv_head]),
            ):
                expected = source.flatten(0, 1).to(torch.bfloat16)
                assert call[name].shape == (16, expected.size(1), _HEAD_SIZE)
                torch.testing.assert_close(call[name], expected, atol=0, rtol=0)
            assert call["head_num"] == local_q_heads
            assert call["actual_seq"].tolist() == [3, 8, 16]
            assert call["pre_tockens"] == 16
            assert call["host_actual_seq"] == (0, 3, 8, 16)
            assert call["scale"] == pytest.approx(0.25)

            reference = _reference(full_q, full_k, full_v)
            torch.testing.assert_close(actual, reference[:, token_shard], atol=0, rtol=0)

            cotangent = _values(_Q_HEADS, 3).remainder(0.25)
            actual.backward(cotangent[:, token_shard])
            reference.backward(cotangent)

        torch.testing.assert_close(local_q.grad, full_q.grad[:, token_shard], atol=0, rtol=0)
        for actual_kv, global_kv in ((local_k, full_k), (local_v, full_v)):
            # Direct module inputs represent the local_map's replicated K/V.
            # Its declared CP Partial gradients are reduced on the way out.
            gradient = actual_kv.grad.contiguous()
            dist.all_reduce(gradient, group=mesh.get_group())
            torch.testing.assert_close(gradient, global_kv.grad, atol=0, rtol=0)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires a CPU Gloo process group")
def test_cp_attention_uses_full_global_tokens_and_independent_gradients(tmp_path):
    torch.multiprocessing.spawn(
        _attention_exchange_worker,
        args=((tmp_path / "qwen3-attention-cp").as_uri(),),
        nprocs=2,
        join=True,
    )


def test_asc_cp_without_mesh_preserves_the_dense_forward_and_backward():
    attention = varlen_attention.AscCPVarlenAttention.Config().build()
    query = _values(_Q_HEADS, -5).requires_grad_()
    key = _values(_KV_HEADS, 11).requires_grad_()
    value = _values(_KV_HEADS, 23).requires_grad_()
    reference_query = query.detach().clone().requires_grad_()
    reference_key = key.detach().clone().requires_grad_()
    reference_value = value.detach().clone().requires_grad_()
    calls = []

    with patch.object(varlen_attention, "_fusion_attention_v3", _kernel_receiver(calls)):
        actual = attention(query, key, value, attention_masks=_global_metadata(), scale=None)
        expected = _reference(reference_query, reference_key, reference_value)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        cotangent = _values(_Q_HEADS, 7).remainder(0.2)
        actual.backward(cotangent)
        expected.backward(cotangent)

    assert calls[0]["query"].shape == (16, _Q_HEADS, _HEAD_SIZE)
    assert calls[0]["pre_tockens"] == 16
    for actual_leaf, reference_leaf in (
        (query, reference_query),
        (key, reference_key),
        (value, reference_value),
    ):
        torch.testing.assert_close(actual_leaf.grad, reference_leaf.grad, atol=0, rtol=0)
