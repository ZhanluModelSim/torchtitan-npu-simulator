from dataclasses import dataclass

from torchtitan.components.loss import BaseLoss
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned
from torchtitan.distributed.parallel_dims import MeshAxisName
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from torchtitan_npu.config.configs import MuonOptimizerProfile, OptimizerConfig

from .gemini_scenario import hybrid_10t
from .model import BlockDiffusionTrainingModel, parallelize_block_diffusion
from .reference import ModelArgs


class BlockDiffusionLoss(BaseLoss):
    """The root forward owns diffusion targets, the head, and the two source means."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseLoss.Config):
        pass

    def __init__(self, config, *, compile_config=None):
        pass

    def set_lm_head(self, head):
        pass

    def __call__(self, pred, labels, global_valid_tokens=None, **kwargs):
        if global_valid_tokens is None:
            return pred, {}
        return pred * (labels.numel() / global_valid_tokens), {}


def _config(args, flavor, num_mtp_layers):
    if num_mtp_layers:
        raise ValueError("Block Diffusion has no MTP modules")
    return Trainer.Config(
        model_spec=ModelSpec(
            name="block_diffusion",
            flavor=flavor,
            model=BlockDiffusionTrainingModel.Config(args=args),
            parallelize_fn=parallelize_block_diffusion,
            pipelining_fn=None,
            post_optimizer_build_fn=None,
            state_dict_adapter=None,
        ),
        parallelism=ParallelismConfig(spmd_backend="partial_dtensor"),
        training=TrainingConfig(local_batch_size=1, seq_len=128, steps=10, mixed_precision_param="bfloat16"),
        loss=BlockDiffusionLoss.Config(),
        optimizer=_make_optimizer(args, lr=8e-4),
    )


def _make_optimizer(args: ModelArgs, *, lr: float) -> OptimizerConfig:
    """AdamW-default schema carrying the Block Diffusion Muon profile.

    ``name`` stays ``AdamW`` until ``--optimizer.name Muon`` selects the
    DistMuon path; the profile is the only model-owned wiring.
    """
    adamw = default_adamw(lr=lr)
    return OptimizerConfig(
        lr=lr,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        muon_momentum=0.95,
        muon_enable_nesterov=True,
        muon_ns_steps=10,
        muon_adjust_lr_fn="match_rms_adamw",
        _muon_profile=_bd_muon_profile(args),
        param_groups=adamw.param_groups,
        implementation=adamw.implementation,
        optimizer_factory_kwargs_by_name=adamw.optimizer_factory_kwargs_by_name,
    )


def _bd_muon_profile(args: ModelArgs) -> MuonOptimizerProfile:
    """Muon owns the 2D attention/router hidden weights; the retrieval index
    projections and stacked experts stay on AdamW.

    Two deliberate exclusions: (1) the routed-expert ``gate_up_proj``/
    ``down_proj`` tensors are 3D stacked weights whose Muon pricing needs the
    routed-expert FlexShard layouts (EFD) that DSV4 ships, which the Block
    Diffusion capture does not provide yet; (2) the ``index_q``/``index_k``
    retrieval projections have no loss path at delivery geometries shorter
    than ``sliding_window + block_size`` — DistMuon requires every configured
    gradient while AdamW tolerates the inactive parameters.
    """
    dense_dp_axes = (
        MeshAxisName.DP_SHARD.value,
        f"{MeshAxisName.DP_SHARD.value}_{MeshAxisName.CP.value}",
        MeshAxisName.FSDP.value,
    )
    owned = ComputeLayout(shardings_by_mesh_axis={axis: Owned() for axis in dense_dp_axes})

    compute_sharding_by_fqn: dict[str, ComputeLayout] = {}
    bucket_configs: tuple[BucketConfig, ...] = ()
    for layer_id, kind in enumerate(args.layer_types or ()):
        projections = ("q_proj", "k_proj", "v_proj", "o_proj")
        if kind == "topk_linear":
            projections = tuple(f"attn.{name}" for name in projections)
        for name in projections:
            compute_sharding_by_fqn[f"layers.{layer_id}.self_attn.{name}.weight"] = owned
        compute_sharding_by_fqn[f"layers.{layer_id}.moe.router.weight"] = owned
        layer_patterns = tuple(
            fqn for fqn in compute_sharding_by_fqn if fqn.startswith(f"layers.{layer_id}.")
        )
        bucket_configs += (BucketConfig(name=f"layers.{layer_id}", patterns=layer_patterns),)

    return MuonOptimizerProfile(
        muon_pattern=(
            r"self_attn\.(?:(?:attn\.)?(?:q|k|v|o)_proj)\.weight|"
            r"moe\.router\.weight"
        ),
        optimizer_factory_kwargs={
            "DistMuon": {
                "compute_sharding_by_fqn": compute_sharding_by_fqn,
                "bucket_configs": bucket_configs,
            }
        },
    )


def block_diffusion_debugmodel(*, num_mtp_layers=0):
    return _config(
        ModelArgs(
            num_hidden_layers=3,
            layer_types=("linear", "full", "topk_linear"),
            num_experts=4,
            sliding_window=4,
            retrieval_top_k=2,
            retrieval_index_dim=8,
            linear_feature_dim=16,
        ),
        "debugmodel",
        num_mtp_layers,
    )


def block_diffusion_hybrid_10t(*, num_mtp_layers=0):
    return _config(hybrid_10t(), "hybrid-10t", num_mtp_layers)


def block_diffusion_hybrid_10t_batched(*, num_mtp_layers=0):
    """Explicit experimental workload with source-equivalent tiled retrieval."""
    from dataclasses import replace

    return _config(replace(hybrid_10t(), batch_training_retrieval=True), "hybrid-10t-batched", num_mtp_layers)
