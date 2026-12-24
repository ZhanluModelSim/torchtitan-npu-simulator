# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native training configuration factories for the Kimi K3 text decoder."""


from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optimizer import default_adamw, register_moe_load_balancing_hook
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.config import derive
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned
from torch.distributed.tensor import Shard
from torchtitan.distributed.parallel_dims import MeshAxisName
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from torchtitan_npu.config import MuonOptimizerProfile, OptimizerConfig

from . import kimi_k3_configs
from .parallelize import parallelize_kimi_k3
from .state_dict_adapter import KimiK3StateDictAdapter


def _kimi_muon_profile(model_config) -> MuonOptimizerProfile:
    """Build the Kimi-owned Muon parameter pattern and DistMuon compute layout.

    Mirrors the DSV4 recipe classes: the 2-D attention projections, the routed
    expert EFD matrices, the router gate and the shared experts compute Muon;
    1-D KDA state (A_log/dt_bias), the depthwise conv1d kernels, norms and the
    embeddings stay on the AdamW fallback group.  The compute layouts follow
    the captured FSDP/EP sharding: attention projections and the router gate
    are Owned, the routed EFD matrices are sharded on the EP/EFSDP axes.
    """
    dense_dp_axes = (
        MeshAxisName.DP_SHARD.value,
        f"{MeshAxisName.DP_SHARD.value}_{MeshAxisName.CP.value}",
        MeshAxisName.FSDP.value,
    )
    owned = ComputeLayout(shardings_by_mesh_axis={axis: Owned() for axis in dense_dp_axes})
    expert_sharding = ComputeLayout(
        shardings_by_mesh_axis={
            **{axis: Shard(0) for axis in dense_dp_axes},
            MeshAxisName.EFSDP.value: Shard(0),
            MeshAxisName.EP.value: Shard(0),
        },
        shard_order_by_tensor_dim={0: (MeshAxisName.EP.value, MeshAxisName.EFSDP.value)},
    )
    attention_projections = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "g_proj",
        "f_a_proj",
        "f_b_proj",
        "b_proj",
    )
    expert_projections = ("w1_EFD", "w2_EDF", "w3_EFD")
    shared_projections = ("w1", "w2", "w3")

    def compute_shardings_for_layer(prefix: str) -> dict[str, ComputeLayout]:
        shardings = {
            f"{prefix}.attention.{projection}.weight": owned for projection in attention_projections
        }
        for projection in expert_projections:
            shardings[f"{prefix}.moe.routed_experts.inner_experts.{projection}"] = expert_sharding
        shardings[f"{prefix}.moe.router.gate.weight"] = owned
        for projection in shared_projections:
            shardings[f"{prefix}.moe.shared_experts.{projection}.weight"] = owned
        return shardings

    per_layer = tuple(
        compute_shardings_for_layer(f"layers.{layer_id}") for layer_id in range(len(model_config.layers))
    )
    compute_sharding_by_fqn = {
        fqn: compute_sharding for layer_shardings in per_layer for fqn, compute_sharding in layer_shardings.items()
    }
    routed_expert_marker = ".moe.routed_experts.inner_experts."

    def bucket_configs_for_layers(prefix: str) -> tuple[BucketConfig, ...]:
        layer_bucket_configs = []
        for layer_id, shardings in enumerate(per_layer):
            layer_name = f"{prefix}.{layer_id}"
            routed_expert_patterns = tuple(fqn for fqn in shardings if routed_expert_marker in fqn)
            dense_patterns = tuple(fqn for fqn in shardings if routed_expert_marker not in fqn)
            layer_bucket_configs.append(BucketConfig(name=layer_name, patterns=dense_patterns))
            layer_bucket_configs.append(
                BucketConfig(
                    name=f"{layer_name}.routed-experts",
                    patterns=routed_expert_patterns,
                )
            )
        return tuple(layer_bucket_configs)

    bucket_configs = bucket_configs_for_layers("layers")
    muon_pattern = (
        r"(?:"
        rf"attention\.(?:{'|'.join(attention_projections)})\.weight|"
        rf"moe\.routed_experts\.inner_experts\.(?:{'|'.join(expert_projections)})|"
        r"moe\.router\.gate\.weight|"
        rf"moe\.shared_experts\.(?:{'|'.join(shared_projections)})\.weight"
        r")$"
    )
    return MuonOptimizerProfile(
        muon_pattern=muon_pattern,
        optimizer_factory_kwargs={
            "DistMuon": {
                "compute_sharding_by_fqn": compute_sharding_by_fqn,
                "bucket_configs": bucket_configs,
            }
        },
    )


def _trainer_config(flavor: str, *, num_mtp_layers: int = 0) -> Trainer.Config:
    if num_mtp_layers:
        raise ValueError("The migrated Kimi K3 text model has no MTP modules")
    model = kimi_k3_configs[flavor]()
    adamw = default_adamw(lr=8e-4)
    optimizer = derive(
        adamw,
        OptimizerConfig,
        name="AdamW",
        _muon_profile=_kimi_muon_profile(model),
    )
    return Trainer.Config(
        model_spec=ModelSpec(
            name="kimi_k3",
            flavor=flavor,
            model=model,
            parallelize_fn=parallelize_kimi_k3,
            pipelining_fn=None,
            post_optimizer_build_fn=register_moe_load_balancing_hook,
            state_dict_adapter=KimiK3StateDictAdapter,
        ),
        loss=ChunkedLossWrapper.Config(loss_fn=CrossEntropyLoss.Config(global_vocab_size=model.vocab_size)),
        optimizer=optimizer,
        parallelism=ParallelismConfig(context_parallel_load_balancer=None),
        training=TrainingConfig(local_batch_size=1, seq_len=128, steps=1, dtype="float32"),
    )


def kimi_k3_debugmodel(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _trainer_config("debug", num_mtp_layers=num_mtp_layers)


def kimi_k3_full(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _trainer_config("full", num_mtp_layers=num_mtp_layers)


def kimi_k3_16layer_reduced(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _trainer_config("16layer_reduced", num_mtp_layers=num_mtp_layers)
