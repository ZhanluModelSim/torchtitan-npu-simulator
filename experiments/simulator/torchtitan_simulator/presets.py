# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Retain the legacy Pro 20T geometry using native config-tree construction."""

from dataclasses import replace

from torch.distributed.tensor import Shard
from torchtitan.config import derive
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned
from torchtitan.distributed.parallel_dims import MeshAxisName

from torchtitan_npu.config import MuonOptimizerProfile, OptimizerConfig


def _qwen3_5_trainer_config(factory_name: str, *, num_mtp_layers: int = 0):
    """Build a native Qwen3.5 Trainer.Config through the upstream factory.

    Importing ``torchtitan_npu.models.qwen3_5`` activates the NPU model
    package: the FLA import shim, the multimodal patches and the NPU
    parallelizer swap on the upstream config registry. Qwen3.5 has no MTP
    modules, so the shared factory argument is rejected explicitly.
    """
    if num_mtp_layers:
        raise ValueError("Qwen3.5 has no MTP modules; num_mtp_layers must be 0")
    from torchtitan_npu.models.qwen3_5._fla_compat import ensure_qwen3_5_importable

    # Import order matters: the FLA placeholders must cover the upstream
    # qwen3_5 import, which binds fla symbols at module level.
    ensure_qwen3_5_importable()
    from torchtitan.models.qwen3_5 import config_registry as upstream_config_registry

    import torchtitan_npu.models.qwen3_5  # noqa: F401
    from torchtitan_npu.override.qwen3_5.parallelize import parallelize_qwen3_5_npu

    def _parallelize_text_capture(model, **kwargs):
        # Text-only synthetic capture never forwards the vision tower; the
        # native text-only SFT recipe detaches it, so mirror that instead of
        # freezing an unused tower's parameters.
        model.vision_encoder = None
        return parallelize_qwen3_5_npu(model, **kwargs)

    factory = getattr(upstream_config_registry, factory_name)
    trainer = factory()
    assert trainer.model_spec is not None
    trainer.model_spec = replace(trainer.model_spec, parallelize_fn=_parallelize_text_capture)

    trainer.optimizer = derive(
        trainer.optimizer,
        OptimizerConfig,
        name="AdamW",
        _muon_profile=_qwen35_muon_profile(trainer.model_spec.model),
    )
    return trainer


def qwen3_5_debugmodel(*, num_mtp_layers: int = 0):
    return _qwen3_5_trainer_config("qwen35_debugmodel", num_mtp_layers=num_mtp_layers)


def qwen3_5_27b_full(*, num_mtp_layers: int = 0):
    """The full 27B 4k-SFT geometry through the NPU capture adapter."""
    if num_mtp_layers:
        raise ValueError("Qwen3.5 has no MTP modules; num_mtp_layers must be 0")
    from torchtitan_npu.models.qwen3_5._fla_compat import ensure_qwen3_5_importable
    from torchtitan_npu.models.qwen3_5.config_registry import qwen35_27b_4k_sft

    ensure_qwen3_5_importable()
    config = qwen35_27b_4k_sft()

    def _parallelize_text_capture(model, **kwargs):
        # The 4k-SFT factory is text-only; the unused multimodal tower would
        # otherwise enter the gradient-validation manifest without gradients.
        model.vision_encoder = None
        from torchtitan_npu.override.qwen3_5.parallelize import parallelize_qwen3_5_npu

        return parallelize_qwen3_5_npu(model, **kwargs)

    config.model_spec = replace(config.model_spec, parallelize_fn=_parallelize_text_capture)
    return config


def _qwen35_muon_profile(model_config) -> MuonOptimizerProfile:
    """Muon recipe for Qwen3.5 following the DSV4/V4.1/Kimi class pattern.

    2-D matrices (GDN in-projections, full-attention wq/wk/wv/wo, routed
    expert EFD matrices, router gate) compute DistMuon; 1-D KDA state
    (A_log/dt_bias), depthwise conv kernels, norms and embeddings stay on
    the AdamW fallback group.  Compute layouts follow the captured FSDP/EP
    sharding: attention projections and the router gate are Owned, the
    routed EFD matrices are sharded on the EP/EFSDP axes.

    The grouping follows the DSV4/V4.1/Kimi class convention; the model
    owner should confirm before production Muon training.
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
    gdn_projections = ("in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
    attn_projections = ("wq", "wk", "wv", "wo")
    expert_projections = ("w1_EFD", "w2_EDF", "w3_EFD")

    def compute_shardings_for_layer(prefix: str, layer_config) -> dict[str, ComputeLayout]:
        attention = layer_config.attention
        projections = gdn_projections if hasattr(attention, "in_proj_q") else attn_projections
        shardings = {f"{prefix}.attention.{projection}.weight": owned for projection in projections}
        for projection in expert_projections:
            shardings[f"{prefix}.moe.routed_experts.inner_experts.{projection}"] = expert_sharding
        shardings[f"{prefix}.moe.router.gate.weight"] = owned
        return shardings

    per_layer = tuple(
        compute_shardings_for_layer(f"layers.{layer_id}", layer_config)
        for layer_id, layer_config in enumerate(model_config.layers)
    )
    compute_sharding_by_fqn = {
        fqn: compute_sharding for layer_shardings in per_layer for fqn, compute_sharding in layer_shardings.items()
    }
    routed_expert_marker = ".moe.routed_experts.inner_experts."

    def bucket_configs_for_layers(prefix: str) -> tuple[BucketConfig, ...]:
        layer_bucket_configs = []
        for layer_id, shardings in enumerate(per_layer):
            layer_name = f"{prefix}.{layer_id}"
            routed = tuple(fqn for fqn in shardings if routed_expert_marker in fqn)
            dense = tuple(fqn for fqn in shardings if routed_expert_marker not in fqn)
            layer_bucket_configs.append(BucketConfig(name=layer_name, patterns=dense))
            layer_bucket_configs.append(BucketConfig(name=f"{layer_name}.routed-experts", patterns=routed))
        return tuple(layer_bucket_configs)

    bucket_configs = bucket_configs_for_layers("layers")
    muon_pattern = (
        r"(?:"
        rf"attention\.(?:{'|'.join((*gdn_projections, *attn_projections))})\.weight|"
        rf"moe\.routed_experts\.inner_experts\.(?:{'|'.join(expert_projections)})|"
        r"moe\.router\.gate\.weight"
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


def qwen3_5_397b_full(*, num_mtp_layers: int = 0):
    """The full 397B-A17B multimodal geometry through text-only NPU capture."""
    return _qwen3_5_trainer_config("qwen35_397b_a17b", num_mtp_layers=num_mtp_layers)


def qwen3_5_debugmodel_moe(*, num_mtp_layers: int = 0):
    return _qwen3_5_trainer_config("qwen35_debugmodel_moe", num_mtp_layers=num_mtp_layers)


def multi_head_moe_debugmodel(*, num_mtp_layers: int = 0):
    """Build the BSA + Multi-Head-MoE debug trainer through the main package.

    The family has no MTP modules, so the shared factory argument is rejected
    explicitly.
    """
    if num_mtp_layers:
        raise ValueError("multi_head_moe has no MTP modules; num_mtp_layers must be 0")
    from torchtitan_npu.models.multi_head_moe.config_registry import multi_head_moe_debugmodel as _factory

    return _factory()


def multi_head_moe_debugmodel_head_parallel(*, num_mtp_layers: int = 0):
    """Head-parallel variant of the BSA + Multi-Head-MoE debug trainer.

    Same debug geometry; the MoE layers swap to ``HeadParallelMultiHeadMoE``
    (static head-ownership all-to-alls instead of token-choice dispatch).
    """
    if num_mtp_layers:
        raise ValueError("multi_head_moe has no MTP modules; num_mtp_layers must be 0")
    from torchtitan_npu.models.multi_head_moe.config_registry import (
        multi_head_moe_debugmodel_head_parallel as _factory,
    )

    return _factory()


def multi_head_moe_magi_extend_1t(*, num_mtp_layers: int = 0):
    """Magi-Extend 1T BSA + Multi-Head-MoE training preset."""
    if num_mtp_layers != 0:
        raise ValueError("multi_head_moe has no MTP modules; num_mtp_layers must be 0")
    from torchtitan_npu.models.multi_head_moe.config_registry import (
        multi_head_moe_magi_extend_1t as _factory,
    )

    return _factory()


def multi_head_moe_magi_extend_1t_head_parallel(*, num_mtp_layers: int = 0):
    """Magi-Extend 1T BSA + Head-Parallel Multi-Head-MoE training preset."""
    if num_mtp_layers != 0:
        raise ValueError("multi_head_moe has no MTP modules; num_mtp_layers must be 0")
    from torchtitan_npu.models.multi_head_moe.config_registry import (
        multi_head_moe_magi_extend_1t_head_parallel as _factory,
    )

    return _factory()


def multi_head_moe_2p5t(*, num_mtp_layers: int = 0):
    """BSA + Multi-Head-MoE trainer at the published 2.5T preview geometry."""
    if num_mtp_layers:
        raise ValueError("multi_head_moe has no MTP modules; num_mtp_layers must be 0")
    from torchtitan_npu.models.multi_head_moe.config_registry import multi_head_moe_2p5t as _factory

    return _factory()


def multi_head_moe_2p5t_head_parallel(*, num_mtp_layers: int = 0):
    """Head-parallel variant of the 2.5T-geometry BSA + Multi-Head-MoE trainer."""
    if num_mtp_layers:
        raise ValueError("multi_head_moe has no MTP modules; num_mtp_layers must be 0")
    from torchtitan_npu.models.multi_head_moe.config_registry import (
        multi_head_moe_2p5t_head_parallel as _factory,
    )

    return _factory()


def _deepseek_v4_1_trainer_config(factory_name: str, *, num_mtp_layers: int = 0):
    """Build a native DeepSeek-V4.1 TrainerEx.Config through the main package.

    DeepSeek-V4.1 has no MTP modules, so the shared factory argument is
    rejected explicitly. The text flavor keeps the vision tower out of the
    capture, matching the text-only dataset the flavor itself selects.
    """
    if num_mtp_layers:
        raise ValueError("DeepSeek-V4.1 has no MTP modules; num_mtp_layers must be 0")
    from torchtitan_npu.models.deepseek_v4_1 import config_registry as v41_registry

    return getattr(v41_registry, factory_name)()


def deepseek_v4_1_debugmodel_text(*, num_mtp_layers: int = 0):
    return _deepseek_v4_1_trainer_config("deepseek_v4_1_debugmodel_text", num_mtp_layers=num_mtp_layers)


def deepseek_v4_1_flash_text(*, num_mtp_layers: int = 0):
    return _deepseek_v4_1_trainer_config("deepseek_v4_1_flash_text", num_mtp_layers=num_mtp_layers)


def deepseek_v4_pro_20t(*, num_mtp_layers=0):
    from torchtitan_npu.models.deepseek_v4 import _make_v4_config
    from torchtitan_npu.models.deepseek_v4.config_registry import _dsv4_optimizer_config, deepseek_v4_pro

    trainer = deepseek_v4_pro(num_mtp_layers=num_mtp_layers)
    model = _make_v4_config(
        dim=12288,
        n_layers=96,
        vocab_size=129280,
        n_heads=192,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=2304,
        o_lora_rank=1536,
        n_groups=16,
        compress_ratios=(128, 4) * 47 + (128, 0),
        window_size=128,
        norm_eps=1e-6,
        index_n_heads=64,
        index_head_dim=128,
        index_topk=1024,
        moe_inter_dim=2752,
        num_experts=2048,
        num_shared_experts=1,
        top_k=23,
        n_hash_layers=3,
        route_norm=True,
        route_scale=1.5,
        load_balance_coeff=1e-3,
        hc_mult=4,
        sinkhorn_iters=24,
        hc_eps=1e-6,
        max_seq_len=4096,
        compress_rope_theta=160000.0,
        original_seq_len=65536,
        rope_theta=10000.0,
        rope_factor=16.0,
        num_mtp_layers=num_mtp_layers,
    )
    assert trainer.model_spec is not None
    model_spec = replace(trainer.model_spec, flavor="legacy_pro_20t_geometry", model=model)
    trainer.model_spec = model_spec
    trainer.optimizer = _dsv4_optimizer_config(model_spec, lr=1e-5)
    return trainer


def _glm5_next_trainer_config(factory_name: str, *, num_mtp_layers: int = 0):
    """Build a native GLM-5.3-Flash TrainerEx.Config through the main package.

    GLM-5.3-Flash has no MTP modules, so the shared factory argument is
    rejected explicitly. The capture flavors run text-only geometry: the
    multimodal flavor keeps its vision tower and consumes the mm inputs the
    loader provides, while the text flavors detach it (native text-only SFT
    recipe) via the flavor itself.
    """
    if num_mtp_layers:
        raise ValueError("GLM-5.3-Flash has no MTP modules; num_mtp_layers must be 0")
    from torchtitan_npu.models.glm5_next import config_registry as glm_registry

    return getattr(glm_registry, factory_name)()


def glm5_next_debugmodel_text(*, num_mtp_layers: int = 0):
    return _glm5_next_trainer_config("glm5_next_debugmodel_text", num_mtp_layers=num_mtp_layers)


def glm5_next_debugmodel_multimodal(*, num_mtp_layers: int = 0):
    """Multimodal model flavor under a text-only capture.

    The packed text loader feeds no pixel_values, so the vision tower would
    run zero steps and its parameters would fail the gradient manifest. The
    native text-only SFT recipe detaches the tower instead of freezing an
    unused tower's parameters — mirror it (qwen3_5 pattern). The tower stays
    in the model config; wiring a real mm loader into the capture is the
    remaining multimodal boundary.
    """
    trainer = _glm5_next_trainer_config("glm5_next_debugmodel_multimodal", num_mtp_layers=num_mtp_layers)
    _original_parallelize = trainer.model_spec.parallelize_fn

    def _parallelize_text_capture(model, **kwargs):
        model.vision_encoder = None
        return _original_parallelize(model, **kwargs)

    assert trainer.model_spec is not None
    trainer.model_spec = replace(trainer.model_spec, parallelize_fn=_parallelize_text_capture)
    return trainer


def glm5_next_reduced_2l(*, num_mtp_layers: int = 0):
    return _glm5_next_trainer_config("glm5_next_reduced_2l", num_mtp_layers=num_mtp_layers)


def glm5_next(*, num_mtp_layers: int = 0):
    return _glm5_next_trainer_config("glm5_next", num_mtp_layers=num_mtp_layers)


def glm5_next_910b_test(*, num_mtp_layers: int = 0):
    return _glm5_next_trainer_config("glm5_next_910b_test", num_mtp_layers=num_mtp_layers)


def _host_table_trainer(trainer, *, pattern: str):
    from torchtitan.components.optimizer import ParamGroupConfig

    from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import HostSparseOptimizersContainer

    model = trainer.model_spec.model
    model.geometry = replace(model.geometry, host_engram=True)
    adamw = trainer.optimizer
    tables = ParamGroupConfig(
        pattern=pattern,
        optimizer_name="SparseAdam",
        optimizer_kwargs={"lr": 8e-4},
    )
    trainer.optimizer = HostSparseOptimizersContainer.Config(
        name="AdamW",
        param_groups=[tables, *adamw.param_groups],
        implementation=adamw.implementation,
        optimizer_factory_kwargs_by_name=adamw.optimizer_factory_kwargs_by_name,
    )
    return trainer


def _omni_host_trainer(trainer):
    return _host_table_trainer(trainer, pattern=r".*\.mem\.table\.weight$")


def omni100t_dsa_tiny_host(*, num_mtp_layers: int = 0):
    from torchtitan_npu.models.omni100t.config_registry import omni100t_dsa_tiny

    return _omni_host_trainer(omni100t_dsa_tiny(num_mtp_layers=num_mtp_layers))


def omni100t_dsa_host(*, num_mtp_layers: int = 0):
    from torchtitan_npu.models.omni100t.config_registry import omni100t_dsa

    return _omni_host_trainer(omni100t_dsa(num_mtp_layers=num_mtp_layers))


def modelb_omni100t_dsa(*, num_mtp_layers: int = 0):
    """A8 ModelB config using the manually accepted Omni host-table recipe.

    ModelB has no distinct block implementation. Keeping this alias at the
    preset boundary makes that reuse explicit and prevents future drift from
    the accepted Omni Engram, DSA and fusion configuration.
    """
    from torchtitan_npu.models.omni100t.config_registry import omni100t_modelb

    return _omni_host_trainer(omni100t_modelb(num_mtp_layers=num_mtp_layers))
