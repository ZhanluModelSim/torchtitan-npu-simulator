# Override 扩展

`torchtitan_npu.override` 基于 TorchTitan 的配置级 override 机制替换
`Configurable.Config` 节点，用于接入 NPU 兼容实现、AscendC 融合算子和模型数值参考。
它不是算子级 override API；PyTorch backend 缺口及必须随包导入生效的临时适配放在
`torchtitan_npu.patches`。

DeepSeek-V4 的训练示例 wrapper（`examples/deepseek_v4/*.sh`）会按 `USE_GOLDEN`
组装具体的 `--override.imports` 组合；`scripts/run_train.sh` 只是通用单节点 launcher，
负责参数透传，不提供 `TEST_OVERRIDES` 或 `GOLDEN_OVERRIDES`。

## 启用方式

`override.imports` 中的每个条目必须是完整的 `module.function` 路径。一个条目只会启用
对应的工厂函数，不会启用同一模块中的其他 override。

```bash
python -m torchtitan_npu.train \
  --module torchtitan_npu.models.deepseek_v4 \
  --config deepseek_v4_debugmodel \
  --override.imports \
    torchtitan_npu.override.common.rope.workaround
```

多个无参数条目可以用空格或逗号分隔。工厂函数需要关键字参数时，使用
`target=<JSON object>`，并将整个条目作为一个 shell 参数：

```bash
--override.imports \
  'torchtitan_npu.override.deepseek_v4.sparse_attn.asc={"num_heads":128}'
```

也可以直接设置配置：

```python
cfg.override.imports = [
    "torchtitan_npu.override.common.rope.workaround",
]
```

## 应用过程

TorchTitan 在模型配置执行 `update_from_config()` 后、任何组件执行 `build()` 前应用
override：

1. 导入条目对应的模块，触发 `@override` 注册。
2. 按 `module.function` 解析本次启用的工厂函数。
3. 遍历原始 `Trainer.Config` 树，按 `target`、`exact` 和 `fqns` 收集匹配节点。
4. 在修改配置前检查同节点和祖先、后代节点之间的冲突。
5. 调用工厂函数生成 replacement config，再由后续 `build()` 构造组件。

所有匹配都基于修改前的配置树收集。replacement 不会被再次遍历，因此条目顺序不会改变
匹配结果。包加载的配置观察扩展会将工厂名、替换前后配置类名及入口 `kwargs` 相同的逐节点
`[Override]` 成功日志合并为一条（列出 `matched` 命中数与 `fqns`，其中连续/离散数字索引段会无损折叠为 `{start..end}` / `{a,b}`，按具体层号检索日志时需留意折叠区间），并保留
`Applied N override(s)` 汇总。`[Override zero match]` 提供类型、FQN 筛选条件及候选配置；
`[Override configured]` 按节点最终实现与几何参数汇总（仅表示构建前选定实现，不证明设备
kernel 已执行）；`[Override quantization]` 记录量化配置；`[Override resolution failed]`
与 `[Override conflict]` 分别标记解析失败和节点冲突。诊断接口或配置汇总不可用时会记录
`[Override diagnostics unavailable]` 告警并回退到上游 `apply_overrides`，配置校验、冲突
检查和工厂异常仍按上游规则执行。

## 目录规则

```text
torchtitan_npu/override/
├── __init__.py
├── a3_workaround.py
├── common/
│   ├── __init__.py
│   ├── activation_checkpoint.py
│   ├── optimizer.py
│   ├── rms_norm.py
│   ├── rope.py
│   ├── token_dispatcher.py
│   └── swiglu_group/
│       ├── __init__.py
│       └── ascendc.py
├── deepseek_v3_2/
│   ├── __init__.py
│   └── sparse_attn/
│       ├── __init__.py
│       └── ascendc.py
├── deepseek_v4/
│   ├── __init__.py
│   ├── chat_dataloader.py
│   ├── compressor/
│   │   ├── __init__.py
│   │   └── ascendc.py
│   ├── lightning_indexer/
│   │   ├── __init__.py
│   │   ├── ascendc.py
│   │   ├── pypto.py
│   │   └── pypto_pro.py
│   ├── asc_metadata.py
│   ├── mhc/
│   │   ├── __init__.py
│   │   ├── ascendc.py
│   │   ├── tilelang.py
│   │   └── triton.py
│   ├── moe.py
│   ├── moe_router.py
│   └── sparse_attn/
│       ├── __init__.py
│       └── ascendc.py
└── qwen3_5/
    ├── fla.py
    ├── gated_delta.py
    ├── parallelize.py
    └── varlen_attention.py
```

`deepseek_v4_1/` 按 target 拆分，且不带 `__init__.py`（见
[DeepSeek-V4.1](#deepseek-v41)）：

```text
torchtitan_npu/override/deepseek_v4_1/
├── chat_dataloader.py
├── compressor/
│   ├── __init__.py
│   └── ascendc.py
├── engram/
│   ├── __init__.py
│   ├── ascendc.py
│   ├── compile.py
│   └── mxfp8.py
├── lightning_indexer/
│   ├── __init__.py
│   └── ascendc.py
├── mhc.py
├── sparse_attn/
│   ├── __init__.py
│   └── ascendc.py
├── tilelang.py
├── vision_attn.py
└── vision_language_dataloader.py
```

- `common/` 存放只依赖 TorchTitan 公共组件、不依赖具体模型配置或元数据契约的实现。
- `<model>/` 存放依赖模型专属 target、配置字段、张量布局或元数据契约的实现。
- 模型专属实现不得跨模型目录引用。可复用部分应先下移到 `common/` 或其他公共模块。
- 简单 target 使用单文件，文件名采用 target 的 snake_case 语义，例如
  `RMSNorm -> rms_norm.py`。
- 同一 target 同时包含较大的多后端实现时使用 package。package 名仍表示 target；
  `__init__.py` 只定义稳定的注册入口，具体实现按 `ascendc.py`、`triton.py`
  等拆分。
- 各层 `__init__.py` 不批量导入无关注册模块，避免仅导入上层 package 就注册无关
  target。

## 命名规则

稳定入口格式为：

```text
torchtitan_npu.override.<scope>.<target>.<variant>
```

其中 `scope` 为 `common` 或模型名，`target` 表示被替换对象，`variant` 表示实现
或行为：

| Variant | 含义 |
| --- | --- |
| `asc` | 调用 CANN 或 `torch_npu` 的融合计算能力 |
| `cann` | 调用 CANN 或 `torch_npu` API 的非融合能力 |
| `npu` | NPU runtime 级能力；仅在不能用具体 CANN、Torch 或行为名称表达时使用 |
| `torch` | 完全由标准 PyTorch 算子组成的独立实现 |
| `triton` | Triton kernel 实现 |
| `tilelang` | TileLang 融合 kernel 实现 |
| `workaround` | 保持原计算语义、仅绕过当前后端兼容问题 |
| 行为名称 | 与计算后端无关的能力，例如 `optimizer.virtual` |

同一 target family 中存在多个同类实现时，在 variant 后增加对象或职责限定，例如
`rope.asc_complex`、`rope.asc_cossin`。不要添加
`_override` 后缀，也不要使用无法说明实现边界的 `ascend` 等泛化名称。

Replacement 类采用「variant + target」命名，并保留标准缩写的大小写：

| 类型 | 示例 |
| --- | --- |
| AscendC 实现 | `AscRMSNorm`、`AscComplexRoPE` |
| Workaround 实现 | `WorkaroundComplexRoPE` |
| 行为实现 | `VirtualOptimizersContainer` |
| 后端协议或元数据 | `AscV4Metadata`、`AicpuMetadata` |

不作为公开 override 入口的内部函数和类使用前导下划线。

## 编写 override

最小实现由 replacement 组件和配置变换工厂组成：

```python
from dataclasses import dataclass

import torch
import torch_npu
from torchtitan.config import derive, override
from torchtitan.models.common.nn_modules import RMSNorm


class AscRMSNorm(RMSNorm):
    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch_npu.npu_rms_norm(x, self.weight, self.eps)[0]


@override(
    target=RMSNorm.Config,
    description="AscendC fused RMSNorm via torch_npu.npu_rms_norm",
)
def asc(cfg: RMSNorm.Config) -> AscRMSNorm.Config:
    return derive(cfg, AscRMSNorm.Config)
```

实现需满足以下约定：

- `target` 必须是 `Configurable.Config` 子类，并优先选择最小且稳定的组件边界。
- replacement 通常继承 target config，并使用 `derive()` 保留共有字段。只有明确改变配置
  契约时才直接构造新配置。
- 默认匹配 target 及其子类；replacement 仅支持具体类型时使用 `exact=True`。
- `fqns` 使用 glob 限定具体配置节点。当前仓库中的入口暂未使用 `fqns`。
- 不同 override 不能同时声明同一节点或互为祖先、后代的节点。
- replacement 必须自行保持输入输出、DTensor、sharding、checkpoint 和
  `torch.compile` 语义。
- 自定义内核应通过 `torch.library` 注册 schema、fake/meta 和 Autograd，再由
  replacement module 调用。

Float8、LoRA 等 converter 在 override 前执行。两者可能修改同一节点时，需要根据
converter 处理后的实际配置类型和 FQN 核对匹配结果。

## 当前入口

### Checkpoint 完整性校验（已迁移至 extensions）

Checkpoint manager 的 NPU 替换与文件级 SHA-256 manifest 校验不再是 override 入口：该能力
已迁移到 extensions 侧的
[`torchtitan_npu/extensions/torchtitan/components/checkpoint.py`](../extensions/torchtitan/components/checkpoint.py)
（NPU `CheckpointManager`，`TrainerEx` 的默认 checkpoint 配置节点）与
[`torchtitan_npu/extensions/components/validation.py`](../extensions/components/validation.py)
（manifest 的写入与校验）。

校验经 checkpoint 配置的 `extensions` 字段启用，不经过 `--override.imports`：

```bash
--checkpoint.extensions.verify-hash-manifest
```

开启后保存会生成 `_checkpoint_hash_manifest.json`，加载会在物化 checkpoint state 前验证
清单。校验启用时，缺少清单会抛出 `FileNotFoundError`；存在
`_checkpoint_hash_manifest.pending` 标记时会抛出 `CheckpointManifestError`，
不会继续加载该 checkpoint。

数据流与限制见
[Virtual Optimizer 特性说明](../../docs/feature_guides/virtual_optimizer.md)。

### Common

以下入口省略 `torchtitan_npu.override.common.` 前缀：

| 入口 | Target | Replacement | 说明 |
| --- | --- | --- | --- |
| `activation_checkpoint.update_save_ops` | `SelectiveAC.Config` | `SelectiveACWithSaveOpEdits.Config` | 定制 selective activation checkpointing 保存策略：`edits` 在默认保存集合上按 `+`/`-` 增删算子；`save_mm_shapes_by_fqns` 按 `nn.Linear` FQN 子串推导权重形状并强制保存（属于附加白名单规则，若需跳过默认保存的 `aten.mm`/`aten.linear` 仍须配合 `edits` 移除，且与 `force_recompute_mm_shapes_by_fqns` 命中同一形状时抛 `ValueError`）；`save_moe_gmm_w1_w3` 开启后每层保存前两次 MoE grouped-matmul（`aten._grouped_mm` 或 HiF8 `npu.npu_grouped_matmul`）输出（W1/W3）；`skip_last_layers` 跳过 `model.layers` 尾部 N 层的重算（以零重算透传 `CheckpointWrapper` 保持激活卸载层对齐，不误伤外部扩展块），可与前三者组合使用。参数均默认关闭（安装即 no-op），需与 `activation-checkpoint:selective` 子命令同时使用 |
| `optimizer.virtual` | `OptimizersContainer.Config` | `VirtualOptimizersContainer.Config` | 将 Adam/AdamW 的 `exp_avg` 和 `exp_avg_sq` 放入 NPU swap memory |
| `optimizer.cpu_offload` | `OptimizersContainer.Config` | `CpuOffloadOptimizersContainer.Config` | optimizer 规范状态保留在 CPU，更新在 NPU 上执行；要求 `--training.enable-cpu-offload` |
| `optimizer.swap_optimizer` | `OptimizersContainer.Config` | `OptimizerStateSwapContainer.Config` | 统一 offload 策略入口：已设 `--training.enable-cpu-offload` 时转发 `cpu_offload`，否则将 optimizer state 放入 NPU swap memory |
| `rms_norm.asc` | `RMSNorm.Config` | `AscRMSNorm.Config` | 使用 `torch_npu.npu_rms_norm` |
| `rms_norm.tilelang` | `RMSNorm.Config` | `TilelangRMSNorm.Config` | 使用 TileKernels `norm_forward` / `norm_backward`；编译模式只支持 ND 输入，详见 [RMSNorm](#rmsnorm) |
| `rope.workaround` | `ComplexRoPE.Config` | `WorkaroundComplexRoPE.Config` | 预展开 cos/sin cache，并使用 PyTorch 小算子计算 interleaved RoPE；仅精确匹配 `ComplexRoPE.Config` |
| `rope.asc_complex` | `ComplexRoPE.Config` | `AscComplexRoPE.Config` | 使用 interleave 模式的 `torch_npu.npu_rotary_mul`；仅精确匹配 |
| `rope.asc_cossin` | `CosSinRoPE.Config` | `AscCosSinRoPE.Config` | 使用 half 模式的 `torch_npu.npu_rotary_mul` |
| `rope.asc_partial` | `SplitComplexRoPEConfig`（精确匹配） | `AscPartialComplexRoPE.Config` | 整宽（prefix + rotary）partial-RoPE 站点的 query/key 各收敛为一次 `cann_ops_transformer` 融合原地旋转；CANN 依赖在首次调用时惰性加载 |
| `rope.asc_half_rotation` | `HalfRotation.Config`（精确匹配） | `AscHalfRotation.Config` | 使用 half 模式的 `torch_npu.npu_rotary_mul` 处理 external half-width cos/sin 表（拼接为整宽后一次旋转）；V4.1 视觉侧 RoPE 使用 |
| `token_dispatcher.asc` | `AllToAllTokenDispatcher.Config` | `AscAllToAllTokenDispatcher.Config` | 使用 `torch_npu.npu_moe_token_permute` `npu_moe_token_unpermute` 融合 MoE dispatch/combine |
| `token_dispatcher.asc_deepep` | `DeepEPTokenDispatcher.Config` | `AscDeepEPTokenDispatcher.Config` | 使用 `cann_ops_transformer.ElasticBuffer` 实现训练路径的 MoE DeepEP dispatch/combine；当前要求 `expert_parallel_degree > 1` |
| `swiglu_group.asc` | `GroupedExperts.Config` | `AscGroupedExperts.Config` | 使用 `cann_ops_nn.swiglu_group` 完成路由专家的 SwiGLU 激活及可选路由分数乘法 |
| `swiglu_group.asc_shared_experts` | `FeedForward.Config` | `AscFeedForward.Config` | 使用 `cann_ops_nn.swiglu_group` 完成共享专家的 SwiGLU 激活 |

`rope.workaround` 与 `rope.asc_complex` 会声明同一 target，不能同时启用。
`rope.asc_partial` 精确匹配 split-aware 的 `SplitComplexRoPEConfig`，与其他 rope
入口作用于同一组件，同一站点只能启用其一；其 `cann_ops_transformer` 依赖在首次调用时
惰性加载，导入 `override.common` 或构造 RoPE 模块不需要 NPU 算子包。
`rope.asc_half_rotation` 精确匹配 `HalfRotation.Config`，与上述 rope 入口分属不同
target，可以在同一 recipe 中并用（V4.1 A3 脚本即视觉 `asc_half_rotation` + 文本
`asc_complex`）。
`AscComplexRoPE` 保留逐行 positions，并在位置表携带独立 batch 行时将 batch 折入 sequence 轴后调用融合算子。
`AscCosSinRoPE` 当前要求同一 batch 内各行的位置布局一致，并使用第一行位置构造 batch 共享的 cosine/sine 表。

`token_dispatcher.asc` / `token_dispatcher.asc_deepep` 不能同时启用；DeepEP 路径的 dispatch/combine见[DeepEP 特性说明](../../docs/feature_guides/deepep.md)。

#### RMSNorm

`rms_norm.asc` 和 `rms_norm.tilelang` 声明同一 `RMSNorm.Config` 节点，只能启用其一。
`rms_norm.tilelang` 使用可选依赖 TileKernels 2.2.0（`tile_kernels`）。激活须为本地非空 NPU 2D/3D 张量
（非 `DTensor`），末维满足 `0 < hidden <= 7168` 且 `hidden % 128 == 0`。
激活和权重可以分别使用 `bfloat16` 或 `float32`；权重为 `DTensor` 时取本地视图。

**`torch.compile` 模式只支持 ND 格式输入。** 编译时不检查物理格式，调用方须保证输入为 ND，
不能依赖非 ND 输入自动回退。eager 模式检测到非 ND 输入时会回退到 AscendC（`torch_npu.npu_rms_norm`）。
其他输入检查未通过，或无法导入 TileKernels 前反向入口及其 Ascend 后端时，也会回退到 AscendC。
每个进程对每种回退原因只告警一次。

### Common SwiGLU

入口前缀为 `torchtitan_npu.override.common.swiglu_group.`，适用于采用公共专家配置和下述 FQN 布局的模型。

`swiglu_group.asc` 和 `swiglu_group.asc_shared_experts` 分别直接匹配
`routed_experts.inner_experts` 与 `shared_experts`，不会声明整个 `MoE.Config` 已被替换，
因此可以和 MoE 中其他子模块的 override 并存。两者只替换 FFN 中间的 gate/up + SwiGLU
激活桥接，路由选择、token dispatch 以及前后分组矩阵乘仍复用现有路径；路由分数作为
`weight` 传给 `SwigluGroup`，由融合算子完成激活阶段的 score absorption。CANN 实现位于
`common/swiglu_group/ascendc.py`。

在 `TrainerEx` 中，低精配置转换先于 override 执行：选中的标准 `GroupedExperts.Config` 或
`AscGroupedExperts.Config` 会转换为 `NpuQuantizedAscGroupedExpertsModule.Config`，复用融合前向，
无需额外启用 `swiglu_group.asc`；显式启用时保留已有量化配置。
其他专家子类保留原有实现；共享专家使用融合激活仍需启用 `swiglu_group.asc_shared_experts`。

启用两个 expert override：

```bash
--override.imports \
  torchtitan_npu.override.common.swiglu_group.asc \
  torchtitan_npu.override.common.swiglu_group.asc_shared_experts
```

### Virtual Optimizer 与 checkpoint

Virtual Optimizer 使用 NPU swap memory 保存 Adam/AdamW 的 `exp_avg` 和
`exp_avg_sq`，只启用一个入口：

```bash
--override.imports \
  torchtitan_npu.override.common.optimizer.virtual
```

`optimizer.virtual` 负责创建 swap-backed optimizer state。checkpoint 保存兼容已由
extension `CheckpointManager`（`torchtitan_npu/extensions/torchtitan/components/checkpoint.py`）
提供，对同步 native DCP 保存关闭 writer copy-ahead，无需额外的 checkpoint override。
完整的数据流、支持范围和限制见
[Virtual Optimizer 特性说明](../../docs/feature_guides/virtual_optimizer.md)。

### DeepSeek-V3.2

以下入口省略 `torchtitan_npu.override.deepseek_v3_2.` 前缀：

| 入口 | Target | Replacement |
| --- | --- | --- |
| `sparse_attn.asc` | `SparseInnerAttention.Config` | `AscSparseInnerAttention.Config` |

TND 稀疏注意力只需要 `sparse_attn.asc`：注意力内核与它消费的 TND metadata 同属一个
backend，metadata 由被替换的 `AscSparseInnerAttention.Config.build_attention_metadata`
直接构建（upstream PR #4897 的 backend-owned 接缝），不再有单独的 metadata 入口。

```text
torchtitan_npu.override.deepseek_v3_2.sparse_attn.asc
```

`sparse_attn.asc` 会同时把嵌套的 `SparseIndexerLoss.Config` 派生为
`AscSparseIndexerLoss.Config`。

### DeepSeek-V4

配置更新阶段会检查 teacher 端口：`sparse_attn.asc` 必须与 `lightning_indexer.asc`、`lightning_indexer.pypto` 或 `lightning_indexer.pypto_pro` 中的一项一起请求，也可两侧都不启用。单边配置会在模型构建前抛出 `ValueError`。量化配方仍声明这对端口；converter 接管 exact BF16 节点导致的零命中不作为 teacher 缺失判据。

以下入口省略 `torchtitan_npu.override.deepseek_v4.` 前缀：

| 入口 | Target | Replacement | 说明 |
| --- | --- | --- | --- |
| `sparse_attn.asc` | `CompressedSparseInnerAttention.Config` | `AscCompressedSparseInnerAttention.Config` | SMLA/SMLAG；SMLAG 反向在 `topk_scores` 梯度上产出 indexer teacher |
| `compressor.asc` | `CompressorImplementation.Config` | `AscCompressor.Config` | 使用 CANN 融合 DeepSeek-V4 compressor；A5 示例脚本默认启用 |
| `lightning_indexer.asc` | `InnerIndexer.Config` | `AscInnerIndexer.Config` | 融合 LI 选分与 SLIKG 反向；消费 `topk_scores` 上的 teacher |
| `lightning_indexer.pypto` | `InnerIndexer.Config` | `PyPTOInnerIndexer.Config` | 与 `lightning_indexer.asc` 同一契约的 PyPTO 实现；需额外安装与当前 CANN 匹配的 `pypto` runtime |
| `lightning_indexer.pypto_pro` | `InnerIndexer.Config` | `PyPTOProInnerIndexer.Config` | PyPTO-Pro 实现的 LI 选分与 SLIKG 反向。需要支持原生混合 SIMT 启动与新版 VF API 的 `pypto_pro` 运行时。使用 `pypto==0.2.1` 旧 ABI 的环境需升级运行时 |
| `mhc.asc_hc_pre` | `HcPre.Config` | `AscHcPre.Config` | 使用融合算子 `cann_ops_transformer.mhc_pre_sinkhorn`（A3/A5 统一） |
| `mhc.tilelang_hc_pre` | `HcPre.Config` | `TilelangHcPre.Config` | 使用外部 TileKernels Split/Apply 与 `torch_npu.npu_mhc_sinkhorn` |
| `mhc.asc_hc_post` | `HcPost.Config` | `AscHcPost.Config` | 使用 `cann_ops_transformer.ops.mhc_post` |
| `mhc.triton_hc_pre` | `HcPre.Config` | `TritonHcPre.Config` | 使用 `mhc_pre_sinkhorn_op` + `mhc_pre_bmm_op` |
| `mhc.triton_hc_post` | `HcPost.Config` | `TritonHcPost.Config` | 使用 `mhc_post_bmm1_op` + `mhc_post_bmm2_op` |
| `mhc.tilelang_hc_post` | `HcPost.Config` | `TilelangHcPost.Config` | 通过 compile-safe wrapper 延迟调用外部 TileKernels `mhc_post` |
| `mhc.triton_hc_head` | `HcHead.Config` | `TritonHcHead.Config` | 使用 `mhc_pre_only_sinkhorn_op` + `mhc_pre_bmm_op` |
| `mhc.tilelang_hc_head` | `HcHead.Config` | `TilelangHcHead.Config` | 使用 `mhc_head_compute_mix_tilelang` (TileLang 融合 kernel) |
| `moe.tilelang_swiglu_grouped` | `GroupedExperts.Config` | `TilelangGroupedExperts.Config` | 使用外部 `tile_kernels` SwiGLU forward/backward |
| `moe.tilelang_swiglu_shared` | `FeedForward.Config` | `TilelangFeedForward.Config` | 使用外部 `tile_kernels` SwiGLU forward/backward |
| `moe_router.tilelang` | `HashRouter.Config`（精确匹配） | `TilelangHashRouter.Config` | 非 hash 层在满足融合配方时使用 TileKernels `moe_topk_gate`（前向+反向），否则回退 `topk_gate` 并发出 warning；hash 层保持原逻辑；可用 `fused_moe_topk_gate=False` 关闭融合。0.3.0 的 DeepSeek-V4 配方未声明 `sorted_topk=True`，启用后 V4 非 hash 层仅回退并告警，融合当前仅对 V4.1 配方生效；融合路径不计算 `scores` 梯度，依赖其梯度会显式报错 |
| `chat_dataloader.sft` | `AlignedHuggingfaceDataloader.Config`（`fqns=["dataloader"]`，精确匹配） | `DeepSeekV4ChatDataLoader.Config` | 使用结构化 DeepSeek-V4 chat 数据做 SFT（按文档对齐）；要求 `--dataloader.dataset-path` 指向 JSONL/JSON |

`moe_router.tilelang` 的融合分支要求：非 hash 层、`score_func="sqrtsoftplus"`、`route_norm=True`、
未配置 `num_expert_groups`、未开启 `_debug_force_load_balance`、显式声明降序选择（`sorted_topk=True`）
且 `top_k <= 32`。不满足条件的非 hash 层回退到独立 `tilelang_topk_gate`，两条选择路径在同一层一次
forward 中互斥；`fused_moe_topk_gate=False` 可显式关闭融合且不发出回退 warning。V4 hash 层保持 hash
查表路由。注意 0.3.0 的 DeepSeek-V4 配方未声明 `sorted_topk=True`，因此当前启用该入口时 V4 的
非 hash 层全部回退并发出 warning，只有 V4.1 配方会走融合；若后续要让 V4 融合，需要在模型配方中
显式设置 `sorted_topk=True` 并完成对应数值验证。

融合路径不计算 `scores` 的梯度，反向只根据 `grad_topk_weights` 将梯度回传到 `logits`，choice bias
同样不接收梯度。`scores` 保留可导输出身份，未参与 loss 时梯度为 `None`；一旦下游对 `scores` 构造
依赖梯度的 loss，反向会显式抛出 `NotImplementedError`，不会静默丢弃该部分梯度。参考 router 路径的
`scores` 保持普通可导语义。若后续引入依赖 `scores` 梯度的 aux-loss / load-balance 项，融合路径
不支持，需要关闭融合走参考路径或扩展算子反向。

该入口只接受 `fused_moe_topk_gate` 一个 keyword-only 参数；`hash`、`score_func`、
`route_norm`、`sorted_topk`、`vision_enabled`、`top_k` 等 router 字段由模型 recipe 统一配置，
不支持通过 `override.imports` 的 kwargs 覆写。

`sparse_attn.asc` 支持记录几何参数（`num_heads`/`head_dim`/`index_num_heads`/`index_head_dim`
默认 `64`/`512`/`64`/`128`，即 V4-Flash 的发布形状；debug/pro 等其它宽度在同一个入口上给出，例如
`sparse_attn.asc={"num_heads":16,"index_num_heads":8}`）。四者是 port config 自己的必需
字段、无默认值——记录由它们定尺寸，未声明就无法构建；`head_dim` 恒为 `512`，因此任何
recipe 都不需要重复它。`window_size` 与 `index_topk` 不在这里：它们是层自己的 model config
字段，由模型声明一次，port 读取即可。teacher 的强度固定：SMLAG 反向把 raw marginal `p`
写到 `topk_scores` 的梯度上（`-1` 槽位清零，并乘一次 `softmax_scale`），没有关闭开关。

`sparse_attn.asc` 与 `lightning_indexer.asc` / `lightning_indexer.pypto` 是两组独立的配置节点，
训练 indexer 时必须成对启用（CANN 侧配 CANN，PyPTO 侧配 PyPTO）：前者产出 teacher，
后者在 `_InnerIndexerTND.backward` 用 `sparse_lightning_indexer_kl_loss_grad` 消费这条边。

metadata 不再是独立入口：每个 microbatch、每个几何一份 entry，由被替换的
`AscCompressedSparseInnerAttention.Config.build_attention_metadata` 直接构建
（upstream PR #4897 的 backend-owned 接缝）：模型目录的 `DeepSeekV4Metadata.from_positions` 给出整行的
document 边界、按 ratio 折好的池网格与三个 kernel frame（`q`/`swa_k`/`cmp_k`），
port 在其上补四个算子的记录。map key 是 `(端口类, compress_ratio)`，每层只读自己 ratio 的
entry，因此没有跨几何查找、也没有 `plan_for` 之类的守卫。LI record 属于 selector：BF16 的
由 port 在同一入口按 `AicpuGeometry` 构建；量化的 selector 是**另一个 backend**
（`torchao_npu.quantized_modules.deepseek_v4.QuantizedV4SparseAttention`），它替换融合核的
config、用 `quant_lightning_indexer_metadata` 构建自己的 entry（其记录契约不属于本 port，CP
下由它自己的 `prepare_cp_metadata` 按 rank-local frames 重建）。`override/` 与 `models/` 都不知道
量化存在。CP 下由 `AscV4Metadata.prepare_cp_metadata` 调
`attention_metadata.rebuild_cp_metadata` 按 rank-local 行重建 plan，再在其上重填记录
（upstream PR #4617）；参考契约的 hook 直接拒绝 CP。
compressor 的状态表由**融合 attention 的 metadata 构建器**在 eager 边界写进 plan（表宽随 batch 的
文档走，不能在建图时构），因此选 `sparse_attn.asc` 就带上了它，不再有独立的 compressor 状态表入口。非融合的 attention backend（参考核）不建表，压缩器在 forward 里按当前 batch 自行构表（eager 下逐
batch 正确；只有「参考 attention + 融合 compressor + 图训练」这一组合目前没有 recipe 使用）。CV 的 metadata 重切不再是一个配置节点：启用
`batch_chunk_token_dispatcher.asc_dispatcher` 即激活实验，`cv_parallel` 的 post-init hook 在每一步的
`_make_fx_forward_backward_step` 入口把 map 的每条 entry 重切成 full + 两个 chunk。
MHC 的 `asc_hc_pre` / `asc_hc_post` 与 `triton_hc_pre` / `triton_hc_post` / `triton_hc_head` / `tilelang_hc_head` 是可选入口（`deepseek_v4/__init__.py`
默认只导入 `sparse_attn`），需要时显式加入 `override.imports`。`triton_hc_head` 与 `tilelang_hc_head` 声明同一 `HcHead.Config` 节点，两者互斥，只能启用其一；二者均可与 `asc_hc_pre` / `asc_hc_post` 共存。

`tilelang_hc_post` 与 `asc_hc_post` 声明同一 `HcPost.Config` 节点，两者互斥，只能启用其一；二者均可与 `asc_hc_pre` 共存。
`tilelang_hc_pre` 与 `asc_hc_pre`、`triton_hc_pre` 作用于同一 `HcPre.Config` 节点，只能选择一个；它可以与作用于 `HcPost.Config` 的 `asc_hc_post` 同时启用。

依赖的 `tilelang` 运行时与 `tile_kernels` 算子包均已开源，但仍属可选依赖：默认 requirements 不包含它们，需按目标机的 CANN 版本自行安装匹配版本。
推荐直接使用 `examples/deepseek_v4/*.sh` wrapper；单机调试可使用
[deepseek_v4_mini_1p_cpt_2k_a3.sh](../../examples/deepseek_v4/debug/deepseek_v4_mini_1p_cpt_2k_a3.sh)，
它会组装 `--override.imports` 并调用 `scripts/run_train.sh`：

```bash
bash examples/deepseek_v4/debug/deepseek_v4_mini_1p_cpt_2k_a3.sh
USE_GOLDEN=1 bash examples/deepseek_v4/debug/deepseek_v4_mini_1p_cpt_2k_a3.sh
```

默认路径启用以下组合：

```text
torchtitan_npu.override.common.rms_norm.asc
torchtitan_npu.override.common.rope.asc_complex
torchtitan_npu.override.deepseek_v4.sparse_attn.asc
torchtitan_npu.override.deepseek_v4.lightning_indexer.asc
torchtitan_npu.override.common.swiglu_group.asc
torchtitan_npu.override.common.swiglu_group.asc_shared_experts
```

`USE_GOLDEN=1` 启用以下数值参考组合：

```text
torchtitan_npu.override.common.rope.workaround
```

参考 recipe 只替换 RoPE：RMSNorm 使用模型配置中的 Torch 实现，MoE 使用当前模型
路径中经过 package patch 修正的 BF16 实现，attention 使用模型目录默认内核
（Attention Gym 的 `gather_attn`，逐文档 FP32），不再有独立的 attention 数值基线
入口。

DeepSeek-V4 当前采用单行 packed container，要求 `local_batch_size == 1`；增加每步
token 数时应调整 `seq_len`。参考 recipe（模型目录默认内核）使用公共的
`DeepSeekV4Metadata`（每个几何一份：整行边界、该 ratio 的池网格、三个 kernel frame 与查询
位置），当前仅支持无 context parallel 的连续文档布局。AscendC 路径的 entry（`AscV4Metadata`）
在它之上只加按 kernel 分组的预计算记录。

TND 数据约定见 [DeepSeek-V4 TND 适配](../../docs/feature_guides/deepseek_v4_tnd.md)。

PyPTO selector（`torchtitan_npu.override.deepseek_v4.lightning_indexer.pypto`）是同一契约的
独立实现：输入准备、排序、teacher 边与反向都在它自己的模块里，只使用 PyPTO 的 LI/SLIKG 两个
kernel；使用它需要额外安装与当前 CANN 匹配的 `pypto` runtime，安装方法参见
[PyPTO 安装文档](https://gitcode.com/cann/pypto/blob/master/docs/zh/install/build_and_install.md)，
安装后可用 `python3 -c "import pypto"` 检查。

### DeepSeek-V4.1

以下入口省略 `torchtitan_npu.override.deepseek_v4_1.` 前缀：

| 入口 | Target | Replacement | 说明 |
| --- | --- | --- | --- |
| `sparse_attn.asc` | `CompressedSparseInnerAttention2.Config`（精确匹配） | `AscV41SparseAttention.Config` | AscendC attention 前后向；`topk_scores` 作为教师边。该 config 按**自己的 `compress_ratio`** 预计算 attention 与 indexer 的 metadata（每个几何每 microbatch 一次，全层共享同一份 entry），因此没有单独的 metadata 入口；kernel geometry 是该 config 自己的必需字段，由 override 参数一次写入，默认值为 V4.1-Flash 形状。本入口不声明任何量化：量化 selector 的 metadata 属于量化后的 attention backend，它替换本节点并自建 entry（见下文），本入口在那条路径上不生效 |
| `lightning_indexer.asc` | `InnerIndexer.Config`（精确匹配） | `AscInnerIndexer.Config` | 融合 LI 选分与 SLIKG 反向；它的两条 AI_CPU metadata 由 `sparse_attn.asc` 的几何一并预计算，随同一份 map entry 下发 |
| `mhc.asc_sinkhorn` | `HcPre.Config`（精确匹配） | `AscV41HcPre.Config` | 仅融合 Sinkhorn，保留调用方的 pre mix |
| `mhc.asc_hc_premix` | `HcPre.Config`（精确匹配） | `AscV41HcPrePremix.Config` | 融合 Sinkhorn 与压流。（前向 `mhc_pre_sinkhorn`，反向 `mhc_pre_sinkhorn_backward_v2`）。**约束**：`hc_mult=4`、`sinkhorn_iters=20`，且 `c` 需 128 对齐、取值范围 [1, 100000]。与 `asc_sinkhorn` 同 target，互斥。 |
| `mhc.asc_hc_post` | `HcPost.Config`（精确匹配） | `AscV41HcPost.Config` | `cann_ops_transformer.ops.mhc_post` |
| `tilelang.tilelang_hc_pre` | `HcPre.Config`（精确匹配） | `TilelangV41HcPre.Config` | 第一层前展开残差分支，各层使用 TileKernels Reduce/RMSNorm、Split、Sinkhorn 和 Apply。要求连续的本地 NPU `bfloat16` 输入、`hc_mult=4`、`hidden % 64 == 0`、本地 token 数（`B*S`）为 64 的倍数。归一化范围和分支展开的额外对齐条件见[融合算子指南](../../docs/feature_guides/fused_ops.md) |
| `tilelang.tilelang_hc_post` | `HcPost.Config`（精确匹配） | `TilelangV41HcPost.Config` | 由外部 TileKernels `mhc_post` 算子完成 mHC post；与 `mhc.asc_hc_post` 同 target，互斥 |
| `engram.host_offload` | `HostEngramTable.Config`（精确匹配） | `HostOffloadEngramTable.Config` | CANN EngramFetch/EngramFetchGrad |
| `engram.host_offload_mxfp8` | `HostEngramTable.Config`（精确匹配） | `MXFP8HostOffloadEngramTable.Config` | MXFP8 数据与 E8M0 scale |
| `engram.shard_over_efsdp` | `HostEngramTable.Config`（精确匹配） | `HostEngramTable.Config` | 将 Host Engram 表与 SparseAdam 状态按 EFSDP 与 EP 联合分片 |
| `vision_attn.asc` | `VisionInnerAttention.Config`（精确匹配） | `AscVisionInnerAttention.Config` | Ascend 950 ViT 注意力（`cann_ops_transformer.flash_attn`，全层共享一份 `flash_attn_metadata`） |
| `chat_dataloader.sft` | `AlignedHuggingfaceDataloader.Config`（`fqns=["dataloader"]`，精确匹配） | `DeepSeekV41ChatDataLoader.Config` | 纯文本 SFT，复用 CPT packing 和文档对齐；`--dataloader.dataset-path` 指向 JSON/JSONL/Parquet |
| `vision_language_dataloader.sft` | `DeepSeekV41DataLoader.Config`（`fqns=["dataloader"]`） | V4.1 结构化多模态 SFT dataloader | 数据行不覆盖 `thinking_mode` 等策略字段 |
| `compressor.asc` | `CompressorImplementation.Config`（精确匹配） | `AscV41CompressorImplementation.Config` | 使用 CANN `compressor_v2` 完成压缩比 2 的投影、池化及反向计算 |

```text
torchtitan_npu.override.deepseek_v4_1.compressor.asc
torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc
torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc
torchtitan_npu.override.deepseek_v4_1.mhc.asc_sinkhorn
```

将 `torchtitan_npu.override.deepseek_v4_1.compressor.asc` 加入 `override.imports` 可启用融合池化。
默认使用 PyTorch 实现。仅压缩比为 2 的源层调用融合算子，压缩比 1 的直接投影和非源层的 KV 复用保持原逻辑。
Norm 和 RoPE 仍由各自的配置决定。训练环境需提供带 autograd 的 `cann_ops_transformer.ops.attention.compressor.compressor_v2`。

- 输入为本地 BF16 张量 `[B, L, H]`，B 为正数，L 为正偶数，H 在 1024 到 10240 之间且为 512 的倍数。
  两组权重均为同设备 BF16 张量 `[D, H]`，D 为 128 或 512。宽度 512、头维 64 的 debug 模型不适用。
- 仅支持无偏置的普通 `Linear`。融合路径直接读取 `wkv.weight` 和 `wgate.weight`，不会执行投影模块的
  `forward` 或其 hooks，不能用于依赖这些 hooks 的实现、LoRA 或量化投影替换。
- 使用 `spmd_types` 和 TP=1。融合路径不接受 DTensor（包括全复制布局），即使 TP=1 也不能配合
  `full_dtensor` 使用。需要该后端时移除 `compressor.asc`，保留默认实现。

`tilelang.tilelang_hc_pre` 与 `tilelang.tilelang_hc_post` 分别替换 `HcPre.Config` 与 `HcPost.Config`。
同节点互斥关系：pre 侧 `tilelang_hc_pre` 与 `mhc.asc_sinkhorn` / `mhc.asc_hc_premix` 三者互斥；post 侧
`tilelang_hc_post` 与 `mhc.asc_hc_post` 互斥。依赖外部 `tile_kernels`：V4.1 的这两个入口只用开源仓的 raw kernel
（`tile_kernels.mhc` 下的 `expand_kernel`、`norm_fn_kernel`、`pre_split_mixes_kernel`、`pre_apply_mix_kernel`、`sinkhorn_kernel` 和 `post_kernel`）。
`tilelang_hc_pre` 要求 `norm_fn_kernel` 提供 `mhc_reduce_partials_and_rmsnorm_fwd` 和 `mhc_reduce_partials_and_rmsnorm_bwd`。
V4.0 的 `mhc.tilelang_hc_pre` 仍走旧布局 `tile_kernels.modeling.mhc.ops`，`mhc.tilelang_hc_head`
只在 A5 分支依赖该布局（A3 用仓内 `head_compute_mix.py`，不需要 `tile_kernels`），因此只启用 V4.1 的入口时
无需旧布局。安装方式见开源仓 <https://github.com/deepseek-ai/TileKernels>（包名 `tile_kernels`，
`requires-python >= 3.12`，`tilelang>=0.1.15`）。

`deepseek_v4_1/` 没有 `__init__.py`：导入该 package 不注册任何 V4.1 override，每个入口
只在 `override.imports` 按完整 `module.function` 列名导入时注册。`mhc` 下的入口中，
`asc_sinkhorn` 只替换 Sinkhorn 一个阶段，`asc_hc_premix` 替换整个 `HcPre.forward`
（`asc_sinkhorn` 与 `asc_hc_premix` 同 target，互斥），`HcPost` 的 kernel
调用因此要求显式的 `[B, T, D]` 流；`engram` 下的两个
入口都要求 `num_max_tokens_per_rank`，取值需覆盖该次运行的最大 batch。启用方式见
[V4.1 独立训练基线](../../examples/deepseek_v4_1/readme.md)。

#### `sparse_attn.asc` 的 kernel geometry 是 override 的参数

SMLA 与 indexer 的 metadata 都是 AI_CPU 算子，只依赖本次 forward 的 frames 与静态几何，
所以它们在 `build_attention_metadata`（每 microbatch 一次的 eager 边界）里预计算，随 map entry
下发、全层共享。这份几何**不在参考 config 上**：参考核只读整行的 document 边界，以及后端在
同一处按自己的 `compress_ratio` 折好的 `cmp_k` frame（池化轴），因此 kernel 几何属于端口，由
override 参数声明：

```text
# 默认值就是已发布的 V4.1-Flash 形状，Flash 配方不需要写参数
torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc
# 其他宽度（debug / 自研 config）在这里声明五个数
torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc={"num_heads":8,"head_dim":64,"index_topk":32,"index_num_heads":8,"index_head_dim":32}
```

参数默认值为 `num_heads=64, head_dim=512, index_topk=512, index_num_heads=32, index_head_dim=128`，
即 V4.1-Flash 的发布形状；端口自己的 config 顶层则是**必填、无默认值**，所以一层一定会读到
按它自己那五个数构建的 metadata。**没有 inline 回退**：这些 metadata 是内核的唯一来源，因此

- config 上的五个数是必需的，缺一个就 `TypeError`，不存在「依赖默认值静默按发布形状构建」的
  情况，也不会在层里补一次 AI_CPU 调用；
- metadata 挂在 entry 的 `aicpu_metadata` 上，**按消费它的 kernel 分组、按方向取值**：

  ```text
  aicpu_metadata
  + sparse_attn
    + fwd   -> sparse_flash_mla_metadata
    + bwd   -> sparse_flash_mla_grad_metadata
  + lightning_indexer
    + fwd   -> lightning_indexer_metadata
    + bwd   -> sparse_lightning_indexer_kl_loss_grad_metadata
  ```

  消费者直接读字段（`aicpu_metadata.sparse_attn.fwd`），一条 entry 就是一个几何，没有按 topk
  或按几何查表的步骤；
- 默认值与 config 字段的对应由 `tests/unit_tests/override/deepseek_v4_1/test_fused_geometry.py`
  对着模型自己的取值核对（debug flavor 与默认形状不同，因此它的配方必须显式声明）。

每个 `(config 类, compress_ratio)` 是 map 里的一个 entry，所以一个 40 层、三个几何的栈只建三份
metadata（不是四十份），也不需要任何一层知道整个栈的 ratio 表；CP 下由该 entry 自己的
`prepare_cp_metadata` 按 rank-local frames 重建。

#### 量化路径是另一个 backend：它自己建自己的 entry

量化后的 sparse attention（`torchao_npu` 里 fused AscendC attention 的拷贝）不是这一版的包装，
而是**另一个 backend**，因此它自己拥有 entry：量化适配层在 converter 里安装
`QuantV41SparseAttention.Config`，它覆写 `build_attention_metadata`，用参考 row 与本几何的三个
frame 建出四份 metadata（SMLA 前后向、量化 selector 的两条 schedule）。入口没有量化词汇：`asc`
的参数列表不变，量化与否只决定「哪个 config 类被安装」。

两条路径的 entry 接口是同一个：

```text
lightning_indexer
+ fwd            -> 打分层的 QLI schedule（建池与 pool-free 共用；与池宽度无关，宽度是 launch 参数）
+ fwd_sparse     -> 搜候选池的 QSLI schedule（V4.1 独有；非量化路径暂空，等带 candidate 的非量化算子）
+ sparse_length  -> QSLI 的 per-row 候选数（V4.1 独有，同上）
+ bwd            -> sparse_lightning_indexer_kl_loss_grad（教师边，两条精度路径共用）
```

- 候选池的两个数来自模型 config（每一层 selector 自己的字段），只出现在 launch 参数与候选数推导里；
- 量化 selector 与量化 sparse attention **必须同开**：非量化 attention 的 entry 装的是 BF16
  的 schedule，量化 kernel 读它不是「稍差一点」而是垃圾索引；
- 没有池（`candidate_topk_blocks <= 0`）时 `fwd` 仍然是量化 QLI 的那份（pool-free 层也要跑 QLI），
  只有 `fwd_sparse` / `sparse_length` 为空；
- CP：非量化 entry 由 port 的 `prepare_cp_metadata` 按 rank-local frames 重建；量化 entry 由量化
  backend 自己的 `prepare_cp_metadata` 重建——V4 只换量化 selector 的 forward 记录，V4.1 重建整套。

#### indexer 只在两个 override 同开时学习

`sparse_attn.asc` 与 `lightning_indexer.asc` 各自替换独立的配置节点，但**必须同时启用**：
配置阶段（`update_from_config`）会检查这一对，只开其中一个直接报 `ValueError`，不会进入
训练。检查按本次运行**请求的 override 列表**判定——该阶段在 `apply_overrides` 之前，能看到的
就是请求本身；两个名字写在 `torchtitan_npu/models/deepseek_v4_1/model.py` 的
`_FUSED_ATTENTION_OVERRIDES` 中，改名需要同步。

原因是 indexer 的训练目标只存在于两个 kernel 反向之间：

- `sparse_attn.asc` 的 SMLAG 反向按每个 key 产生 attention 自身的完整 softmax
  边际质量 `p`（窗口 + 选中压缩条目 + sink），写在 `topk_scores` 的梯度上。
- `lightning_indexer.asc` 的 SLIKG 反向把该梯度当作教师：`dI = Z·Y - p` 由 kernel
  自己施加，据此产出 indexer 的 `q`/`k`/`w` 梯度。
- `topk_scores` 不参与任务损失，除这条边之外没有任何消费者。只开
  `lightning_indexer.asc` 时该梯度为 `None`，SLIKG 反向直接返回零梯度，indexer
  全程拿不到更新。
- 只开 `sparse_attn.asc` 时 reference selector 会接住这条边，但它把
  attention 级别的边际质量加到按 head 求和的 indexer logits 上，两侧不是同一个
  量，得到的训练信号是错的而不是「另一种」。这条组合当前不做修复，由上面的
  构造期检查拦住，使该路径不可达。

V4.1 的 `index_source_layers` 都落在 `compress_ratio` 为 1 或 2 的层上，纯窗口层
不携带 indexer，也不参与这条边。

两个 override 覆盖同一份文档局部 index 坐标：SMLAG 的教师按文档局部位置散布回
`topk_scores`，SLIKG 也按文档局部 index 计算，所以两侧都不做坐标转换。不要用其他
来源写入 `topk_scores` 的梯度：该边被约定为原始 `p`，写入带符号的值会被 SLIKG
当作教师并翻转 indexer 的梯度方向。

CPU 测试用 eager 替身覆盖这条边：整模型前反向跑通后逐个断言 indexer 参数都有有限
梯度，并覆盖只开一侧被拒绝、两侧同开可构建
（`tests/unit_tests/override/deepseek_v4_1/test_lightning_indexer_fused.py`）。替身验证的
是模型侧的搬运契约，SMLAG、SLIKG 和 LI 算子本身没有在 CPU 上执行过；NPU 上的数值和
是否真的产生非零梯度仍需在设备上确认。

### Qwen3.5

以下入口省略 `torchtitan_npu.override.qwen3_5.` 前缀：

| 入口 | Target | Replacement | 说明 |
| --- | --- | --- | --- |
| `fla.operators` | `GatedDeltaNet.Config`（精确匹配） | `FLAGatedDeltaNet.Config` / `ContextParallelGatedDeltaNet.Config` / `FLAConvContextParallelGatedDeltaNet.Config` | 使用官方 FLA 的 GDN 与可选卷积；`context_parallel` / `causal_conv1d` / `force_fp32` 三个关键字参数决定落到哪个 replacement。`force_fp32` 只提升算子输入的 dtype，参数与返回激活保持配置 dtype |
| `gated_delta.triton` | `GatedDeltaKernel.Config`（精确匹配） | `TritonGatedDeltaKernel.Config` | 使用 Triton-Ascend GDN kernel |
| `gated_delta.npu` | `GatedDeltaKernel.Config`（精确匹配） | `TritonGatedDeltaKernel.Config` | 不依赖 FLA 的 NPU GDN kernel，卷积换成 NPU 实现；replacement 与 `gated_delta.triton` 同类，二者按 kernel 二选一 |
| `gated_delta.context_parallel` | `GatedDeltaNet.Config`（精确匹配） | `ContextParallelGatedDeltaNet.Config` | Triton GDN + Context Parallel；同时把 kernel 派生为 `TritonGatedDeltaKernel.Config` |
| `varlen_attention.asc_cp` | `VarlenAttention.Config`（`fqns=["model_spec.model.layers.*.attention.inner_attention"]`，精确匹配） | `AscVarlenAttention.Config` | 使用 CANN TND attention 支持 Qwen3.5/3.6 Context Parallel |

`gated_delta.triton` 与 `gated_delta.npu` 声明同一个 `GatedDeltaKernel.Config` 节点，不能同时启用。

## Override 与 package patch

| 维度 | 配置级 override | Package patch |
| --- | --- | --- |
| 激活方式 | 写入 `override.imports` | 导入 `torchtitan_npu` |
| 目标 | `Configurable.Config` 节点 | PyTorch backend 或上游 Python 符号 |
| 生效时机 | 配置构造后、组件构建前 | 包导入时 |
| 冲突检查 | 检查同节点及嵌套节点 | 不经过 override registry |

导入任意 `torchtitan_npu.override.*` 子模块时，Python 会先执行
`torchtitan_npu.__init__`，因此 package patch 也会生效。当前 patch 包含
`torch_npu` 算子适配、pinned TorchTitan 的功能回补及少量后端 workaround；详情见
[patches/torchtitan/README.md](../patches/torchtitan/README.md)。导入过程要求运行环境已经
安装匹配版本的 PyTorch、`torch_npu` 和 CANN 依赖。

新增组件替换时优先使用 override。只有配置树无法表达的 backend 缺口，或随上游合入后可
整体删除的临时适配，才放入 `patches/`。

## 常见问题

| 现象 | 检查项 |
| --- | --- |
| 模块导入失败 | 完整入口路径、Python 依赖及 NPU/CANN 环境 |
| target 未注册 | `override.imports` 是否使用准确的 `module.function` |
| 没有匹配节点 | `target`、`exact`、`fqns` 及 converter 后的配置类型 |
| 同节点或嵌套冲突 | 移除互斥入口，或通过 `fqns` 缩小范围 |
| 训练继续但替换未生效 | 检查 `[Override]` 日志和 `Applied N override(s)` |
| V4.1 构建报 `must be enabled together` | `sparse_attn.asc` 与 `lightning_indexer.asc` 必须同开（见 [DeepSeek-V4.1](#deepseek-v41)） |

TorchTitan override 机制、per-entry kwargs、checkpoint 和并行相关的完整说明见上游
`torchtitan/overrides/README.md`。
