# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for multimodal encoder FSDP stacked-Linear sharding and precision policy."""

import torch
import torch.distributed as dist
import torchtitan.distributed.fsdp as upstream_fsdp
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.debug import _clear_sharding_prop_cache
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchtitan.models.common.linear import Linear

import torchtitan_npu  # noqa: F401
import torchtitan_npu.patches.torchtitan.distributed.fsdp as fsdp_patch


class _PreservedScale(nn.Module):
    _preserve_dtype_params = ("weight",)

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(8, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(self.weight.dtype) * self.weight


class _EncoderWithPreservedParam(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = Linear.Config(in_features=8, out_features=8, bias=False).build()
        self.scale = _PreservedScale()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale(self.proj(x))


def test_apply_fsdp_to_multimodal_encoder_shards_and_resets_stacked_linear_on_eight_ranks() -> None:
    # Fake PG supplies 8-rank mesh metadata only; no device collectives run.
    assert not dist.is_initialized()
    _clear_sharding_prop_cache()
    dist.init_process_group("fake", store=FakeStore(), rank=3, world_size=8)
    try:
        mesh = DeviceMesh("cpu", torch.arange(8), mesh_dim_names=("dp_shard",))
        with torch.device("meta"):
            encoder = nn.Module()
            encoder.fc1 = Linear.Config(in_features=8, out_features=16, num_linears=2, bias=True).build()
            encoder.fc2 = Linear.Config(in_features=16, out_features=8, num_linears=1, bias=True).build()
            plain = Linear.Config(in_features=8, out_features=16, num_linears=1, bias=True).build()

        upstream_fsdp.apply_fsdp_to_multimodal_encoder(encoder, mesh, torch.bfloat16, torch.float32)
        upstream_fsdp.apply_fsdp_to_multimodal_encoder(plain, mesh, torch.bfloat16, torch.float32)

        for param, expected_dim, expected_local in (
            (encoder.fc1.weight, 1, (2, 2, 8)),
            (encoder.fc1.bias, 1, (2, 2)),
            (encoder.fc2.weight, 0, (1, 16)),
            (encoder.fc2.bias, 0, (1,)),
            (plain.weight, 0, (2, 8)),
            (plain.bias, 0, (2,)),
        ):
            assert isinstance(param, DTensor)
            assert param.placements == (Shard(expected_dim),)
            assert tuple(param.to_local().shape) == expected_local

        # Linear.reset_parameters() flattens dims [0, -2], which previously raised
        # on uneven dim-0 shards when dp_shard > num_linears.
        encoder.to_empty(device="cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            encoder.fc1.reset_parameters()
        assert torch.isfinite(encoder.fc1.weight.to_local()).all()
    finally:
        _clear_sharding_prop_cache()
        dist.destroy_process_group()


def test_apply_fsdp_to_multimodal_encoder_preserves_declared_param_dtype(tmp_path) -> None:
    assert not dist.is_initialized()
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",))
        encoder = _EncoderWithPreservedParam()

        upstream_fsdp.apply_fsdp_to_multimodal_encoder(
            encoder,
            mesh,
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            reshard_after_forward_policy="never",
        )

        observed: dict[str, torch.dtype] = {}
        handles = [
            encoder.proj.register_forward_pre_hook(
                lambda module, _inputs: observed.__setitem__("proj.weight", module.weight.dtype)
            ),
            encoder.scale.register_forward_pre_hook(
                lambda module, _inputs: observed.__setitem__("scale.weight", module.weight.dtype)
            ),
        ]
        try:
            output = encoder(torch.ones(2, 8, dtype=torch.float32))
        finally:
            for handle in handles:
                handle.remove()

        assert observed == {"proj.weight": torch.bfloat16, "scale.weight": torch.float32}
        assert output.dtype is torch.float32
    finally:
        dist.destroy_process_group()


def test_apply_skips_multimodal_encoder_patch_when_upstream_already_shards_stacked_linear(monkeypatch) -> None:
    def upstream_with_stacked_sharding(encoder: nn.Module, *_args, **_kwargs) -> object:
        return upstream_fsdp.linear_param_shard_placements(encoder)

    def upstream_without_stacked_sharding(_encoder: nn.Module, *_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr(upstream_fsdp, "apply_fsdp_to_multimodal_encoder", upstream_with_stacked_sharding)
    fsdp_patch.apply()
    assert upstream_fsdp.apply_fsdp_to_multimodal_encoder is upstream_with_stacked_sharding

    monkeypatch.setattr(upstream_fsdp, "apply_fsdp_to_multimodal_encoder", upstream_without_stacked_sharding)
    fsdp_patch.apply()
    assert upstream_fsdp.apply_fsdp_to_multimodal_encoder is fsdp_patch._apply_fsdp_to_multimodal_encoder
