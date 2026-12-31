"""Native training configurations for the ETD-100T A8 reference."""

from __future__ import annotations

from dataclasses import dataclass, field

from torch.distributed.fsdp import MixedPrecisionPolicy
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optimizer import ParamGroupConfig, default_adamw
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.models.common.config_utils import make_ffn_config, make_routed_experts_config
from torchtitan.models.common.embedding import Embedding
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.moe import MoE, TokenChoiceTopKRouter
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import HostSparseOptimizersContainer

from .model import (
    MODALITY_ORDER,
    DSAAttention,
    EngramMemory,
    ETD100TModel,
    ETDBlock,
    EtdEngramHostTable,
    ETDSharedExperts,
    KDAAttention,
    MoDLayer,
    RMSNorm,
)


@dataclass(frozen=True, slots=True)
class Geometry:
    vocab_size: int = 262_144
    dim: int = 10_240
    encoder_layers: int = 8
    think_layers: int = 80
    decoder_layers: int = 8
    heads: int = 80
    head_dim: int = 128
    kda_rank: int = 64
    dsa_heads: int = 384
    dsa_head_dim: int = 128
    dsa_index_dim: int = 64
    dsa_top_k: int = 4_096
    num_experts: int = 4_096
    top_k: int = 18
    moe_dim: int = 4_096
    shared_dim: int = 4_096
    shared_experts: int = 2
    engram_dim: int = 256
    engram_heads: int = 8
    engram_rows: int = 21_513_493_971
    engram_orders: tuple[int, ...] = (2, 3, 4)
    engram_layers: tuple[int, ...] = (1, 27, 54, 80)
    # Production C uses two Think passes as its fixed training hyperparameter.
    max_loops: int = 2
    mod_capacity: float = 0.5
    modality_dims: dict[str, int] = field(
        default_factory=lambda: {
            "image": 1_024,
            "audio": 1_024,
            "video": 2_048,
            "3d": 1_024,
            "physics": 512,
        }
    )


DEBUG_GEOMETRY = Geometry(
    vocab_size=256,
    dim=64,
    encoder_layers=2,
    think_layers=4,
    decoder_layers=2,
    heads=2,
    head_dim=32,
    kda_rank=8,
    dsa_heads=4,
    dsa_head_dim=16,
    dsa_index_dim=8,
    dsa_top_k=4,
    num_experts=8,
    top_k=2,
    moe_dim=64,
    shared_dim=64,
    shared_experts=2,
    engram_dim=16,
    engram_heads=2,
    engram_rows=64,
    engram_orders=(2,),
    engram_layers=(1,),
    max_loops=2,
    modality_dims={"image": 8, "audio": 8, "video": 8, "3d": 8, "physics": 8},
)


def _norm(dim: int) -> RMSNorm.Config:
    return RMSNorm.Config(dim=dim)


def _linear(in_features: int, out_features: int) -> Linear.Config:
    return Linear.Config(in_features=in_features, out_features=out_features, bias=False)


def _moe_config(g: Geometry) -> MoE.Config:
    shared_expert_configs = [
        make_ffn_config(
            dim=g.dim,
            hidden_dim=g.shared_dim,
            w1_param_init={},
            w2w3_param_init={},
        )
        for _ in range(g.shared_experts)
    ]
    return MoE.Config(
        num_experts=g.num_experts,
        router=TokenChoiceTopKRouter.Config(
            num_experts=g.num_experts,
            gate=Linear.Config(in_features=g.dim, out_features=g.num_experts, bias=True),
            top_k=g.top_k,
            score_func="softmax",
            route_norm=True,
            route_scale=1.0,
            _debug_force_load_balance=True,
        ),
        routed_experts=make_routed_experts_config(
            dim=g.dim,
            hidden_dim=g.moe_dim,
            num_experts=g.num_experts,
            top_k=g.top_k,
            param_init={},
            comm_backend="standard",
        ),
        shared_experts=ETDSharedExperts.Config(
            w1=shared_expert_configs[0].w1,
            w2=shared_expert_configs[0].w2,
            w3=shared_expert_configs[0].w3,
            experts=shared_expert_configs,
        ),
        load_balance_coeff=1e-3,
    )


def _attention_config(g: Geometry, layer_index: int):
    if layer_index % 4 != 3:
        return KDAAttention.Config(
            dim=g.dim,
            num_heads=g.heads,
            head_dim=g.head_dim,
            rank=g.kda_rank,
        )
    return DSAAttention.Config(
        dim=g.dim,
        num_heads=g.dsa_heads,
        head_dim=g.dsa_head_dim,
        index_dim=g.dsa_index_dim,
        top_k=g.dsa_top_k,
    )


def _block_config(g: Geometry, layer_id: int) -> ETDBlock.Config:
    attention = _attention_config(g, layer_id)
    engram = None
    if (
        layer_id >= g.encoder_layers
        and layer_id - g.encoder_layers + 1 in g.engram_layers
    ):
        engram = EngramMemory.Config(
            rows=g.engram_rows,
            dim=g.engram_dim,
            output_dim=g.dim,
            heads=g.engram_heads,
            orders=g.engram_orders,
            layer_id=layer_id - g.encoder_layers + 1,
        )
    return ETDBlock.Config(
        layer_id=layer_id,
        attention=attention,
        moe=_moe_config(g),
        attention_norm=_norm(g.dim),
        moe_norm=_norm(g.dim),
        engram=engram,
    )


def _model_config(g: Geometry) -> ETD100TModel.Config:
    total = g.encoder_layers + g.think_layers + g.decoder_layers
    layers: list[MoDLayer.Config | ETDBlock.Config] = []
    for layer_id in range(total):
        block = _block_config(g, layer_id)
        layers.append(
            MoDLayer.Config(block=block, dim=g.dim, capacity=g.mod_capacity)
            if g.encoder_layers <= layer_id < g.encoder_layers + g.think_layers
            else block
        )
    return ETD100TModel.Config(
        tok_embeddings=Embedding.Config(num_embeddings=g.vocab_size, embedding_dim=g.dim),
        layers=layers,
        norm=_norm(g.dim),
        lm_head=_linear(g.dim, g.vocab_size),
        think_start=g.encoder_layers,
        think_end=g.encoder_layers + g.think_layers,
        max_loops=g.max_loops,
        mod_capacity=g.mod_capacity,
        dim=g.dim,
        vocab_size=g.vocab_size,
        modality_dims=g.modality_dims,
    )


def parallelize_etd100t(model, *, parallel_dims, training, parallelism, compile_config, ac_config, dump_folder):
    if parallelism.spmd_backend != "spmd_types":
        raise ValueError("ETD100T currently requires the native spmd_types backend")
    if compile_config.enable:
        raise ValueError("ETD100T compile adaptation is not implemented")
    if parallel_dims.world_size == 1:
        model.parallelize(parallel_dims)
        if ac_config is not None:
            ac_config.build(dump_folder=dump_folder).apply(model)
        return model
    if not model.tok_embeddings.weight.is_meta:
        raise ValueError("ETD100T distributed capture requires Meta parameters")
    if not parallel_dims.ep_enabled:
        raise ValueError("ETD100T distributed capture requires EP")
    if parallel_dims.tp != 1 or parallel_dims.pp != 1 or parallel_dims.cp != 1:
        raise ValueError("ETD100T distributed capture requires TP=PP=CP=1")

    import spmd_types as spmd
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo, ShardPlacementResult
    from torch.distributed.fsdp._fully_shard._fsdp_init import _get_mesh_info
    from torch.distributed.tensor import Shard
    from torchtitan.config import TORCH_DTYPE_MAP
    from torchtitan.distributed.fsdp import disable_fsdp_gradient_division
    from torchtitan.distributed.full_dtensor import resolve_fsdp_mesh, resolve_sparse_fsdp_mesh
    from torchtitan.distributed.spmd_types import set_current_spmd_mesh
    from torchtitan.models.common.decoder_sharding import dense_param_placement
    from torchtitan.protocols.sharding import ShardingConfig

    # _spmd_distribute_state re-registers parameters, which would split the
    # tied embedding/LM-head weight into two objects. Annotate it in place
    # first and keep both owning modules out of the generic replicate pass.
    engram_tables: list[EtdEngramHostTable] = []
    seen_tables: set[int] = set()
    for module in model.modules():
        if isinstance(module, EtdEngramHostTable) and id(module) not in seen_tables:
            seen_tables.add(id(module))
            engram_tables.append(module)
    for table in engram_tables:
        # A8 follows the DSV4.1 host-table recipe.  Keep the complete table
        # off device and move only owner-local rows for each lookup.  Calling
        # use_device_rows() here silently removed the host transfers from the
        # trace and duplicated the intended memory residency contract.
        table.shard_meta_rows(parallel_dims)

    tie_layout = dense_param_placement(tp=spmd.R)
    tie_mesh = parallel_dims.get_optional_mesh(
        [axis.value for axis in tie_layout.axes()], include_singleton_axes=True
    )
    assert tie_mesh is not None
    with set_current_spmd_mesh(tie_mesh):
        spmd.assert_type(
            model.tok_embeddings.weight,
            tie_layout.axis_types,
            tie_layout.partition_spec,
        )

    # The FSDP spmd path requires every parameter to be a DTensor on the
    # dense storage mesh. MoE modules carry their EP layouts from
    # set_moe_sharding_config; every other plain module is replicated.
    tied_owner_ids = {id(model.tok_embeddings), id(model.lm_head)}
    for module in model.modules():
        if id(module) in tied_owner_ids or isinstance(module, EtdEngramHostTable):
            continue
        direct_params = dict(module.named_parameters(recurse=False))
        if not direct_params or module._sharding_config is not None:
            continue
        module._sharding_config = ShardingConfig(
            state_shardings={name: dense_param_placement(tp=spmd.R) for name in direct_params}
        )

    model.parallelize(parallel_dims)
    # _spmd_distribute_state re-registers parameters with requires_grad=True,
    # which would resurrect the non-differentiable DSA indexer weights.
    for module in model.modules():
        if isinstance(module, DSAAttention):
            module.index_q.weight.requires_grad_(False)
            module.index_k.weight.requires_grad_(False)
    if ac_config is not None:
        # Kimi's order: AC wraps the parallelized tree before FSDP, so the
        # checkpoint recompute runs inside the sharded module boundary.
        ac_config.build(dump_folder=dump_folder).apply(model)
    mesh, dp_mesh_dims = resolve_fsdp_mesh(parallel_dims)
    expert_mesh, expert_mesh_dims = resolve_sparse_fsdp_mesh(parallel_dims)
    mp_policy = MixedPrecisionPolicy(
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        cast_forward_inputs=False,
    )
    fsdp_config = {"mesh": mesh, "mp_policy": mp_policy, "dp_mesh_dims": dp_mesh_dims}
    if engram_tables:
        # The shared table shards itself over the sparse mesh; FSDP must not
        # manage its weight.
        fsdp_config["ignored_params"] = {table.weight for table in engram_tables}
        for table in engram_tables:
            table.wire_sparse_grad_replicas(edp_mesh=expert_mesh, edp_mesh_dims=expert_mesh_dims)

    # Tied embedding/LM head share one parameter: keep them in one FSDP unit.
    fully_shard([model.tok_embeddings, model.norm, model.lm_head], **fsdp_config)

    edp_mesh_info = _get_mesh_info(expert_mesh, expert_mesh_dims)
    assert isinstance(edp_mesh_info, FSDPMeshInfo)
    dp_mesh_info = _get_mesh_info(mesh, dp_mesh_dims)
    assert isinstance(dp_mesh_info, FSDPMeshInfo)
    for layer in model.layers:
        block = next((m for m in layer.modules() if isinstance(m, ETDBlock)), None)
        assert block is not None, "ETD layer is missing its ETDBlock under the AC wrapper"
        expert_params = set(block.moe.routed_experts.inner_experts.parameters())

        def _shard_placement(
            param,
            _expert_params: frozenset = frozenset(expert_params),
            _edp: FSDPMeshInfo = edp_mesh_info,
            _dp: FSDPMeshInfo = dp_mesh_info,
        ) -> ShardPlacementResult:
            if param in _expert_params:
                return ShardPlacementResult(placement=Shard(0), mesh_info=_edp)
            return ShardPlacementResult(placement=Shard(0), mesh_info=_dp)

        fully_shard(layer, **fsdp_config, shard_placement_fn=_shard_placement)
    fully_shard(model, **fsdp_config)
    disable_fsdp_gradient_division(model)
    return model


def _etd_optimizer_config():
    """Official sparse-Engram paradigm: SparseAdam for the shared table.

    The table trains through owner-local sparse gradients accumulated by the
    host-table protocol; every other parameter keeps the reference AdamW
    recipe.
    """
    adamw = default_adamw(lr=8e-4)
    groups = [
        ParamGroupConfig(
            pattern=r".*engram\.table\.weight$",
            optimizer_name="SparseAdam",
            optimizer_kwargs={"lr": 8e-4},
        ),
        *adamw.param_groups,
    ]
    return HostSparseOptimizersContainer.Config(
        name="AdamW",
        param_groups=groups,
        implementation=adamw.implementation,
        optimizer_factory_kwargs_by_name=adamw.optimizer_factory_kwargs_by_name,
    )


def _trainer_config(geometry: Geometry, *, num_mtp_layers: int = 0) -> Trainer.Config:
    if num_mtp_layers:
        raise ValueError("The A8 ETD reference has no separate MTP modules")
    model = _model_config(geometry)
    return Trainer.Config(
        model_spec=ModelSpec(
            name="etd100t",
            flavor="debugmodel" if geometry is DEBUG_GEOMETRY else "full",
            model=model,
            parallelize_fn=parallelize_etd100t,
            pipelining_fn=None,
            post_optimizer_build_fn=None,
            state_dict_adapter=None,
        ),
        loss=CrossEntropyLoss.Config(global_vocab_size=model.vocab_size),
        optimizer=_etd_optimizer_config(),
        parallelism=ParallelismConfig(context_parallel_load_balancer=None),
        training=TrainingConfig(
            local_batch_size=1,
            seq_len=32,
            steps=1,
            dtype="float32",
        ),
    )


def etd100t_debugmodel(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _trainer_config(DEBUG_GEOMETRY, num_mtp_layers=num_mtp_layers)


def etd100t_full(*, num_mtp_layers: int = 0) -> Trainer.Config:
    return _trainer_config(Geometry(), num_mtp_layers=num_mtp_layers)


def estimate_parameters(geometry: Geometry = Geometry()) -> dict[str, int]:
    """Independent geometry accounting for the C-spec parameter checks."""
    d = geometry.dim
    kda_width = geometry.heads * geometry.head_dim
    dsa_width = geometry.dsa_heads * geometry.dsa_head_dim
    expert = 3 * d * geometry.moe_dim
    routed = geometry.num_experts * expert
    shared = geometry.shared_experts * 3 * d * geometry.shared_dim
    router = d * geometry.num_experts + geometry.num_experts
    kda = 5 * d * kda_width + 2 * d * geometry.kda_rank + 2 * (d * geometry.heads + geometry.heads)
    dsa = 5 * d * dsa_width + 2 * d * geometry.dsa_index_dim
    norm = 2 * d
    mod_scorer = d + 1

    def stage(layers: int, think: bool) -> int:
        total = 0
        for index in range(layers):
            attention = dsa if index % 4 == 3 else kda
            total += attention + routed + shared + router + norm
            if think:
                total += mod_scorer
        return total

    encoder = stage(geometry.encoder_layers, False)
    decoder = stage(geometry.decoder_layers, False)
    think_core = stage(geometry.think_layers, True)
    engram_table = geometry.engram_rows * geometry.engram_dim
    engram_projection = len(geometry.engram_layers) * (geometry.engram_dim * d + d + d)
    embedding = geometry.vocab_size * d
    other = d + geometry.max_loops * d + d + 1
    other += len(MODALITY_ORDER) * d
    other += sum((feature_dim + 1) * d for feature_dim in geometry.modality_dims.values())
    static = encoder + decoder + think_core + engram_table + engram_projection + embedding + other
    think_total = think_core + engram_table + engram_projection
    return {
        "static_parameters": static,
        "think_parameters": think_total,
        "loop_1_equivalent": static,
        "loop_2_equivalent": static + think_total,
        "loop_3_equivalent": static + 2 * think_total,
    }
