# Override 扩展

`torchtitan_npu.override` 基于 TorchTitan 的配置级 override 机制替换
`Configurable.Config` 节点，用于接入 NPU 兼容实现、AscendC 融合算子和模型数值参考。
它不是算子级 override API；PyTorch backend 缺口及必须随包导入生效的临时适配放在
`torchtitan_npu.patches`。

DeepSeek-V4 与 DeepSeek-V4.1 的 Flash 生产及测试配方在 Python 配置的 `config.override.imports`
中显式声明各自启用的 override（V4.1 Flash CPT/SFT/QAT 与 4K LoRA 通过
`torchtitan_npu_recipes/tests/models/deepseek_v4_1.py` 的 `_flash_overrides()` 按硬件与任务组合；
A3 64K Packed LoRA 在 recipe 构建期将模型 override 直接应用到 `config.model`，最终
`config.override.imports` 仅保留 `common.fp32_master_adamw.novaswap`；debugmodel 等调试基线仅保留
`common.rope.workaround`）。`scripts/run_train.sh` 负责进程启动与原生参数透传。

## 启用方式

CLI 上经 `--override` 传入（TorchTitan `0.4.0` 的 `ConfigLoader` 参数，可重复给出，
条目会追加进 `config.override.imports`），或在 Python recipe 中直接设置。
`override.imports` 中的每个条目必须是完整的 `module.function` 路径。一个条目只会启用
对应的工厂函数，不会启用同一模块中的其他 override。

```bash
python -m torchtitan_npu.train \
  --module torchtitan_npu_recipes.tests.models.deepseek_v4 \
  --config deepseek_v4_debugmodel \
  --override \
    torchtitan_npu.override.common.rms_norm.asc
```

`--override` 可重复传入以启用多个入口；多个无参数条目也可以写在一个 token 里用逗号
分隔。工厂函数需要关键字参数时，使用
`target=<JSON object>`，并将整个条目作为一个 shell 参数：

```bash
--override \
  'torchtitan_npu.override.deepseek_v4.sparse_attn.asc={"num_heads":128}'
```

也可以直接设置配置：

```python
cfg.override.imports = [
    "torchtitan_npu.override.common.rms_norm.asc",
]
```

## 应用过程

recipe 在模型 registry 中完成分片声明，并应用配置变换。上游 Trainer 复制模型配置后、
任何组件执行 `build()` 前应用 override；转换与替换必须保留分片声明和精度字段：

1. 导入条目对应的模块，触发 `@override` 注册。
2. 按 `module.function` 解析本次启用的工厂函数。
3. 遍历原始 `Trainer.Config` 树，按 `target`、`exact` 和 `fqns` 收集匹配节点。
4. 在修改配置前检查同节点和祖先、后代节点之间的冲突。
5. 调用工厂函数生成 replacement config，再由后续 `build()` 构造组件。

所有匹配都基于修改前的配置树收集。replacement 不会被再次遍历，因此条目顺序不会改变
匹配结果。成功替换后，日志会记录工厂函数、配置节点 FQN 及替换前后的配置类型。

## 目录规则

```text
torchtitan_npu/override/
├── __init__.py
├── a3_workaround.py
├── common/
│   ├── __init__.py
│   ├── fp32_master_adamw.py
│   ├── mega_moe/
│   │   ├── __init__.py
│   │   ├── _asc.py
│   │   └── _hmc.py
│   ├── optimizer.py
│   ├── rms_norm.py
│   ├── rope.py
│   ├── token_dispatcher.py
│   └── swiglu_group/
│       ├── __init__.py
│       └── ascendc.py
├── deepseek_v4/
│   ├── __init__.py
│   ├── chat_dataloader.py
│   ├── common.py
│   ├── compressor/
│   │   ├── __init__.py
│   │   └── ascendc.py
│   ├── context_parallel.py
│   ├── cp_metadata.py
│   ├── lightning_indexer/
│   │   ├── __init__.py
│   │   ├── ascendc.py
│   │   ├── pypto.py
│   │   └── pypto_pro.py
│   ├── metadata.py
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
├── engram/
│   ├── __init__.py
│   ├── ascendc.py
│   ├── compile.py
│   └── mxfp8.py
├── lightning_indexer/
│   ├── __init__.py
│   └── ascendc.py
├── metadata.py
├── mhc.py
├── sparse_attn/
│   ├── __init__.py
│   ├── a3_csa.py
│   └── ascendc.py
├── tilelang.py
└── vision.py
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
- `fqns` 使用 glob 限定具体配置节点；当前仓库中的部分入口依赖它缩小匹配范围（例如
  `common.swiglu_group.*`、`deepseek_v4.common.*` 与 `qwen3_5.*` 下的入口）。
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
（NPU `CheckpointManager`，`TrainerEx` 的默认 checkpointer 配置节点）与
[`torchtitan_npu/extensions/components/validation.py`](../extensions/components/validation.py)
（manifest 的写入与校验）。

校验经 checkpoint 配置的 `extensions` 字段启用，不经过 `--override`。TorchTitan `0.4.0`
的 `ConfigLoader` 不接受扁平配置 CLI 参数，在 Python recipe 中设置：

```python
config.checkpointer.extensions.verify_hash_manifest = True
```

开启后保存会生成 `_checkpoint_hash_manifest.json`，加载会在物化 checkpoint state 前验证
清单。校验启用时，缺少清单会抛出 `FileNotFoundError`；存在
`_checkpoint_hash_manifest.pending` 标记时会抛出 `CheckpointManifestError`，
不会继续加载该 checkpoint；未开启校验时不读取清单，checkpoint 按旧格式加载。
清单只接受 checkpoint 目录中的单层普通文件，不读取绝对路径、
父目录、符号链接或其他非普通文件。

### Common

以下入口省略 `torchtitan_npu.override.common.` 前缀：

| 入口 | Target | Replacement | 说明 |
| --- | --- | --- | --- |
| `fp32_master_adamw.novaswap` | `OptimizerConfig`（精确匹配） | `FP32MasterOptimizers.Config` | 为设备驻留的标准 AdamW 参数启用 FP32 master weights 的 NovaSwap 优化器（如 A3 64K Packed LoRA 使用）；要求 optimizer 组非空且全部为标准 AdamW（`moment_dtype="parameter"`），且未启用 `enable_cpu_offload` |
| `optimizer.virtual` | `OptimizersContainer.Config` | `VirtualOptimizersContainer.Config` / `VirtualHostSparseOptimizersContainer.Config` | 将 Adam/AdamW 的 `exp_avg` 和 `exp_avg_sq` 放入 NPU swap memory；HostSparse 输入派生 `VirtualHostSparseOptimizersContainer.Config` |
| `optimizer.cpu_offload` | `OptimizersContainer.Config` | `CpuOffloadOptimizersContainer.Config` / `CpuOffloadHostSparseOptimizersContainer.Config` | optimizer 规范状态保留在 CPU，更新在 NPU 上执行；要求在 Python recipe 中设置 `config.training.enable_cpu_offload = True`（HostSparse 输入派生 `CpuOffloadHostSparseOptimizersContainer.Config`） |
| `optimizer.swap_optimizer` | `OptimizersContainer.Config` | `OptimizerStateSwapContainer.Config` / `HostSparseOptimizerStateSwapContainer.Config` | 统一 offload 策略入口：已设 `config.training.enable_cpu_offload = True` 时转发 `cpu_offload`，否则将 optimizer state 放入 NPU swap memory |
| `rms_norm.asc` | `RMSNorm.Config` | `AscRMSNorm.Config` | 使用 `torch_npu.npu_rms_norm` |
| `rope.workaround` | `ComplexRoPE.Config` | `WorkaroundComplexRoPE.Config` | 预展开 cos/sin cache，并使用 PyTorch 小算子计算 interleaved RoPE；仅精确匹配 `ComplexRoPE.Config` |
| `rope.asc_complex` | `ComplexRoPE.Config` | `AscComplexRoPE.Config` | 使用 interleave 模式的 `torch_npu.npu_rotary_mul`；仅精确匹配 |
| `rope.asc_cossin` | `CosSinRoPE.Config` | `AscCosSinRoPE.Config` | 使用 half 模式的 `torch_npu.npu_rotary_mul`；仅精确匹配 |
| `rope.asc_partial` | `SplitComplexRoPEConfig`（精确匹配） | `AscPartialComplexRoPE.Config` | 整宽（prefix + rotary）partial-RoPE 站点的 query/key 各收敛为一次 `cann_ops_transformer` 融合原地旋转；CANN 依赖在首次调用时惰性加载 |
| `token_dispatcher.asc` | `AllToAllTokenDispatcher.Config` | `AscAllToAllTokenDispatcher.Config` | 使用 `torch_npu.npu_moe_token_permute` `npu_moe_token_unpermute` 融合 MoE dispatch/combine |
| `token_dispatcher.asc_deepep` | `DeepEPTokenDispatcher.Config` | `AscDeepEPTokenDispatcher.Config` | 使用 `cann_ops_transformer.ElasticBuffer` 实现训练路径的 MoE DeepEP dispatch/combine；当前要求 `expert_parallel_degree > 1`；详见 [DeepEP](../../docs/feature_guides/deepep.md) |
| `token_dispatcher.asc_moonep` | `DeepEPTokenDispatcher.Config` | `AscMoonEPTokenDispatcher.Config` | 使用 CANN MoonEP Buffer 规划并预取专家副本，执行 dispatch/combine；需与 `MoonEPExpertsTransform` 配对且 `expert_parallel_degree > 1`。普通 BF16 专家使用 BF16 通信；TorchAO-NPU 量化专家使用 MXFP8 token/activation 通信，权重格式由 recipe 决定，见 [MoonEP](../../docs/feature_guides/moonep.md) |
| `mega_moe.asc` | `MoE.Config` | `MegaMoE.Config` | 将 routed + shared experts 的 dispatch、专家 FFN 与 combine 融合为一次 `torchtitan_npu::npu_mega_moe` 调用；需要 `num_max_tokens_per_rank`，要求 `expert_parallel_degree > 1` 且 `tensor_parallel_degree == 1` |
| `mega_moe.hmc` | `RoutedExperts.Config` | `MegaMoeRoutedExperts.Config` | 使用 HyperMulticore 融合路由专家的分发、计算和合并。默认 BF16 eager，通过 `precision` 和 `use_fx` 选择 [Block FP8 和 FX 路径](../../docs/feature_guides/hmc_megamoe.md#配置路由专家) |
| `swiglu_group.asc` | `SwiGLU.Config`（`fqns=["*.feed_forward.routed_experts.activation_fn"]`） | `AscSwiGLU.Config` | 使用 `cann_ops_nn.swiglu_group` 完成路由专家的 SwiGLU 激活 |
| `swiglu_group.asc_shared_experts` | `SwiGLU.Config`（`fqns=["*.feed_forward.shared_experts.activation_fn"]`） | `AscSwiGLU.Config` | 使用 `cann_ops_nn.swiglu_group` 完成共享专家的 SwiGLU 激活 |

扩展层（extensions）入口，完整包路径如下：

| 入口 | Target | Replacement | 说明 |
| --- | --- | --- | --- |
| `torchtitan_npu.extensions.adaptor.torchao.mx_mega_moe.asc` | `MoE.Config` | `MXMegaMoE.Config` | A8W8/MXFP8 量化专家入口（`mega_moe_fwd`/`mega_moe_bwd`）；要求已启用 `enable_quantized_training` 并使用 E4M3 MX/Block MX 专家权重；需要 `num_max_tokens_per_rank`、`expert_parallel_degree > 1` 且 `tensor_parallel_degree == 1`；与 `token_dispatcher.*`、`swiglu_group.*` 及 BF16 `mega_moe.asc` 互斥；依赖单独安装的 `torchao_npu`；见 [CANN MegaMoE](#cann-megamoe) |

`rope.workaround` 与 `rope.asc_complex` 会声明同一 target，不能同时启用。
`rope.asc_partial` 精确匹配 split-aware 的 `SplitComplexRoPEConfig`，与其他 rope
入口作用于同一组件，同一站点只能启用其一；其 `cann_ops_transformer` 依赖在首次调用时
惰性加载，导入 `override.common` 或构造 RoPE 模块不需要 NPU 算子包。

`AscComplexRoPE` 和 `AscCosSinRoPE` 接收折叠后的三维输入 `[T, H, D]`，其中 `T` 为总 token 数。
若提供 `positions`，请将其按相同顺序展平为 `[T]`，为每个 token 指定位置。
配置 `split` 时，`D = split + dim`，仅对末尾的 `dim` 个通道执行旋转。
调用 `torch_npu.npu_rotary_mul` 前，模块为待旋转的张量和位置表添加长度为 1 的 batch 轴，
计算后移除该轴，输出形状与输入一致。

### Common SwiGLU

入口前缀为 `torchtitan_npu.override.common.swiglu_group.`，适用于采用公共专家配置和下述 FQN 布局的模型。

`swiglu_group.asc` 和 `swiglu_group.asc_shared_experts` 均按 `SwiGLU.Config`（非精确
匹配）经 `fqns` 分别限定到 `routed_experts` 与 `shared_experts` 的 `activation_fn`
节点，只替换
FFN 中间的 gate/up + SwiGLU 激活桥接；`w13`、`w2` 和 dispatcher 配置保留，可与这些组件的
override 并存。CANN 激活消费 gate/up，并保留配方的 `swiglu_limit`；路由专家在激活后、`w2`
之前单独执行 FP32 路由分数乘法，再转回激活 dtype。该分数乘法当前没有与 CANN 激活融合。
CANN 实现位于 `common/swiglu_group/ascendc.py`。

低精转换作用于独立的 `Linear.Config`、`GroupedLinear.Config` 及其参数包装；融合激活
仍通过上述两个 override 显式选择。参数包装与 `activation_fn` 分别保留各自配置。

启用两个 expert override：

```bash
--override torchtitan_npu.override.common.swiglu_group.asc \
  --override torchtitan_npu.override.common.swiglu_group.asc_shared_experts
```

### CANN MegaMoE

同一 MoE 层只能选择一种实现。`mega_moe.asc` 替换整个 MoE，`mega_moe.hmc` 替换其中的 `routed_experts`，同时配置会触发嵌套 override 冲突。

入口为 `torchtitan_npu.override.common.mega_moe.asc`，target 为 `MoE.Config`。它把
routed experts 与 shared experts 的 token dispatch、专家 FFN 和 combine 合并为一次
`torchtitan_npu::npu_mega_moe` 融合调用；router 仍执行原配置，用于
`tokens_per_expert_E` 统计和负载均衡。工厂需要 `num_max_tokens_per_rank`（每个 rank
在一次 forward 中的最大输入 token 数，即 `local_batch_size * seq_len / CP / TP`），
用于确定 vendor `SymmBuffer` 容量。在 Python recipe 中启用：

```python
from torchtitan_npu.models.common.moe import dispatcher_capacity

config.override.imports.append(
    (
        "torchtitan_npu.override.common.mega_moe.asc",
        {
            "num_max_tokens_per_rank": dispatcher_capacity(
                num_tokens=config.training.num_tokens_per_microbatch_per_dp_rank,
                parallelism=config.parallelism,
            )
        },
    )
)
```

约束与行为：

- 要求 `expert_parallel_degree > 1`、`tensor_parallel_degree == 1`，且
  `num_experts` 能被 EP 整除。
- 仅支持原生专家投影：路由专家的 `w13`/`w2` 必须是 `GroupedLinear`，共享专家的
  `w13`/`w2` 必须是普通 `Linear`（含 `ColumnParallelLinear`/`RowParallelLinear`）且
  `bias=False`。LoRA、低精度量化 converter 生成的子类会把额外参数或计算放在 fused op
  不会执行的 forward 里，`asc` 直接报错。
- 共享专家只支持单个，其模型维度和中间维度都必须与路由专家一致
  （`shared.w13.in_features == routed.w13.in_features` 且
  `shared.w13.out_features == routed.w13.out_features`）。
- 共享专家的输入/输出布局必须与路由专家一致：融合算子用路由专家的输入计算共享专家
  FFN，并在两者的边界重分布之前求和，因此共享专家不能声明不同的输入或输出布局。
- A3 与 A5 均支持，但 forward 与 backward 使用不同的 EP 通信组：forward 的融合
  算子始终使用初始化时新建的专有 HCCL 通信组和新的 vendor `SymmBuffer`；
  backward 的通信使用最初分配给 token dispatcher 的默认 EP 组。两种平台的差异
  只在该新建组的通信窗口来源：A2/A3 走 KFC 后端，使用专有组的 CCL buffer，因此
  创建组时需要用 `hccl_buffer_size` 手动计算并指定容量；A5 走 channel 后端，由
  vendor 在 `SymmBuffer` 内自行分配通信窗口。
- 与 `token_dispatcher.*`、`swiglu_group.*` 互斥：融合算子自己完成 dispatch、SwiGLU
  和 combine，而这些入口作用于 `MoE.Config` 的子节点，override 装载器会拒绝祖先与
  后代节点同时被替换。
- 专家权重保持原生布局：routed `GroupedLinear.w13` 为 `(E, 2, F, D)`、`w2` 为
  `(E, D, F)`；shared `Linear.w13` 为 `(2, F, D)`、`w2` 为 `(D, F)`。因此初始化、
  EP/FSDP 分片和 checkpoint 与普通 MoE 完全一致，无需额外 hook。
  `torchtitan_npu::npu_mega_moe` 直接接受这些原生布局：权重方向按平台处理，A2/A3
  在 forward 内为 vendor 算子构造 `(..., in, out)` 的 contiguous 权重，其余平台
  直接使用原生布局；backward 的全部 GEMM 和权重梯度都直接在原生布局上计算，不再
  保存转置副本，也就没有额外的权重常驻内存。
- 融合调用声明为 `torch_remat` 的 `recompute=False` region：forward 构造的 vendor
  权重副本和融合调用整体在重算时跳过（重算会重放 dispatch all-to-all），其 saved
  tensors 在 backward 保留。

#### A8W8 / MXFP8 路径

A5 低精度训练可使用独立入口
`torchtitan_npu.extensions.adaptor.torchao.mx_mega_moe.asc`（target 仍为
`MoE.Config`）。它保留相同权重命名和 checkpoint 布局，把量化后的 routed/shared
experts 交给 `mega_moe_fwd`/`mega_moe_bwd` 融合训练正反向；正向保存的设备 Plan 供
同一微批次的反向消费。实现位于
`torchtitan_npu/extensions/adaptor/torchao/mx_mega_moe.py`，算子包装见
`experiments/torchao-npu/torchao_npu/ops/mx_mega_moe.py`。

前置条件与限制：

- 需要按安装说明准备可导入的 `torchao_npu`（仓内 `experiments/torchao-npu`）；仅在启用该入口时需要。
- 必须启用低精度训练（`config.extension.quantization.enable_quantized_training = True`）
  并经 TorchAO-NPU converter 生成量化专家投影；权重须使用 E4M3 MX 或 Block MX 配置
  （`elem_dtype=torch.float8_e4m3fn`，`block_size=32`），activation 须使用
  `MXQuantizeConfig`（E4M3、`block_size=32`、`round_mode="rint"`、`scale_alg` 为 0 或 1、
  `dst_type_max=0.0`）。routed `w13`/`w2` 须共享同一 activation 配置，shared 投影的
  weight/activation 配置须分别匹配对应的 routed 投影。
- 与 `token_dispatcher.*`、`swiglu_group.*` 互斥：融合算子自行完成 dispatch 和
  SwiGLU。启用前需要从 `config.override.imports` 移除这些入口；也不能与 BF16
  `mega_moe.asc` 同时启用。
- 沿用 `mega_moe.asc` 的基本约束：要求 `expert_parallel_degree > 1`、
  `tensor_parallel_degree == 1`；shared experts 可选，启用时须与 routed experts
  使用兼容的维度、分片布局和量化配置。
- 通过 `num_max_tokens_per_rank` 指定每个 rank 单次 forward 的容量。
- 通信缓冲区是进程级单例：首个执行 `_parallelize` 的 `MXMegaMoE` 模块根据 EP group、几何、
  `num_max_tokens_per_rank` 和 shared experts 数量创建（并行化遍历顺序不保证按层号）；同一进程
  内后续模块只有在签名一致时复用；同进程多模型或不同几何/容量的重新配置不属于支持范围。常规
  训练不显式释放缓冲区，由进程退出回收。`destroy_mx_mega_moe_context()` 仅作为测试和直接调用方
  的底层集合关闭接口，须由所有相关 EP rank 在销毁借用的 EP group 之前共同调用，且不会销毁该
  EP group。
- 显存提醒：`quantize_payload()` 在 `recompute=False` 区域外运行。若 FSDP 未提供可直接复用的
  预量化 payload（未开启预量化、未命中 `fsdp_prequantize_fqns` 或预量化回退）、将 MXFP4
  `MXTensor` 转为 Block MX，或把高精度 MX 权重转为 `DualAxisMXTensor`，会新分配量化 payload；
  `_MXMegaMoE` 将该权重包装保存到反向，因此 FSDP reshard 无法回收这部分新增的每层专家量化
  权重显存，直到反向完成。通过 FSDP 预量化直接提供且无需上述转换的 `BaseQuantizedTensor`
  payload 会原地复用，不产生这部分额外常驻。该行为只影响显存生命周期，不改变数值结果。

`MXMegaMoECompute.Config` 还定义以下字段；当前 override 工厂只接收
`num_max_tokens_per_rank`，这些字段使用默认值，其中部分字段仅支持单一有效取值：

- `enable_deterministic_algorithm`：预留接口，默认 `None`；为 `None` 时读取
  `torch.are_deterministic_algorithms_enabled()`，即跟随 TorchTitan 的
  `--debug.deterministic`（由 `torch.use_deterministic_algorithms` 设置）；当前
  kernel 实现始终使用确定性算法。
- `save_quantized_activations`：默认 `False`。
- `recompute_l1`：默认 `True`；当前 vendor 训练接口仅支持 `True`。
- `recompute_shared_l1`：默认 `None`，跟随 `recompute_l1`；启用 shared experts 时
  仅支持 `True` 或 `None`（均为重算）。

参考配方：

- A16W16 BF16：`torchtitan_npu_recipes/tests/models/deepseek_v4.py` 的
  `deepseek_v4_flash_43layers_16experts_mega_moe_bf16`，以及
  `torchtitan_npu_recipes/tests/models/deepseek_v4_1.py` 的
  `deepseek_v4_1_flash_40layers_16experts_text_mega_moe`。
- A8W8 MXFP8：`torchtitan_npu_recipes/tests/models/deepseek_v4.py` 的
  `deepseek_v4_flash_43layers_16experts_mega_moe_block_fp8_compile`，以及
  `torchtitan_npu_recipes/tests/models/deepseek_v4_1.py` 的
  `deepseek_v4_1_flash_40layers_24experts_multimodal_mega_moe_block_fp8`。

推荐直接使用上述参考配方；它们已包含量化、标准 AllToAll dispatcher、remat/offload 与
override 配置。

若要从基础配方手动启用，必须先保持标准 `AllToAllTokenDispatcher.Config`：融合算子自行
dispatch，DeepEP/MoonEP 等 dispatcher 配置会被 `asc` 拒绝，且只从
`config.override.imports` 删除 `token_dispatcher.*` 不会撤销配方构建阶段已经完成的
dispatcher 转换。下面的 V4 示例通过 `use_deepep=False` 从标准 AllToAll 配置开始：

```python
from torchtitan_npu.models.common.moe import dispatcher_capacity
from torchtitan_npu_recipes.tests.models.deepseek_v4 import (
    deepseek_v4_flash_43layers_16experts_eager_fp8,
)

config = deepseek_v4_flash_43layers_16experts_eager_fp8(use_deepep=False)
config.override.imports = [
    entry
    for entry in config.override.imports
    if not (isinstance(entry, str) and ("token_dispatcher" in entry or "swiglu_group" in entry))
]
config.override.imports.append(
    (
        "torchtitan_npu.extensions.adaptor.torchao.mx_mega_moe.asc",
        {
            "num_max_tokens_per_rank": dispatcher_capacity(
                num_tokens=config.training.num_tokens_per_microbatch_per_dp_rank,
                parallelism=config.parallelism,
            )
        },
    )
)
```

V4.1 基础配方默认安装 DeepEP dispatcher；手动启用时需先像
`deepseek_v4_1_flash_40layers_24experts_multimodal_mega_moe_block_fp8` 一样将
`DeepEPTokenDispatcher.Config` 替换为 `AllToAllTokenDispatcher.Config`，保留
`absorb_router_scores=True`（`asc` 要求 pre-W2 路由分数吸收，默认的 `False` 会被拒绝），
再执行上述 override 替换。

### Virtual Optimizer 与 checkpoint

Virtual Optimizer 使用 NPU swap memory 保存 Adam/AdamW 的 `exp_avg` 和
`exp_avg_sq`，只启用一个入口：

```bash
--override \
  torchtitan_npu.override.common.optimizer.virtual
```

`optimizer.virtual` 负责创建 swap-backed optimizer state。checkpoint 保存兼容已由
extension `CheckpointManager`（`torchtitan_npu/extensions/torchtitan/components/checkpoint.py`）
提供，对同步 native DCP 保存关闭 writer copy-ahead，无需额外的 checkpoint override。
完整的数据流、支持范围和限制见
[Virtual Optimizer 特性说明](../../docs/feature_guides/virtual_optimizer.md)。

### DeepSeek-V4

以下入口省略 `torchtitan_npu.override.deepseek_v4.` 前缀：

| 入口 | Target | Replacement | 说明 |
| --- | --- | --- | --- |
| `common.rms_norm` | `RMSNorm.Config`（`fqns` 限定 compressor 子树之外的 norm 节点，含 `*.kv_norm.norm`） | `AscRMSNorm.Config` | 对 DeepSeek-V4 各 norm 节点（含 `KVNormFakeQuantConverter` 包装节点）统一启用 `common.rms_norm.asc` 的融合实现 |
| `common.rope` | `ComplexRoPE.Config`（精确匹配） | `AscComplexRoPE.Config` | 配置非零 `split` 时，先切出尾部通道，调用 `torch_npu.npu_rotary_mul` 旋转后再与前缀拼接 |
| `common.rope_partial` | `SplitComplexRoPEConfig`（精确匹配） | `AscPartialComplexRoPE.Config` | 将全宽张量传给 `inplace_partial_rotary_mul`，只旋转 `split` 之后的尾部通道，省去显式切分和拼接 |
| `chat_dataloader.sft` | `GrainDataLoader.Config`（`fqns=["dataloader"]`，精确匹配） | `GrainDataLoader.Config` | 使用结构化 DeepSeek-V4 chat 数据做 SFT（`thinking_mode` / `drop_thinking` / `add_default_bos_token` / `reasoning_effort` 可配）；要求 CPT 文本数据 recipe 打底 |
| `sparse_attn.asc` | `DSV4InnerAttention.Config` | `AscCompressedSparseInnerAttention.Config` | SWA、CSA 和 HCA 的 SMLA 前向与 SMLAG 反向。CSA 使用外层传入的 TopK |
| `lightning_indexer.asc` | `InnerIndexer.Config`（精确匹配） | `AscInnerIndexer.Config` | CANN LI 选分与 SLIKG 反向，通过 `topk_scores.grad` 接收 teacher |
| `lightning_indexer.pypto` | `InnerIndexer.Config`（精确匹配） | `PyPTOInnerIndexer.Config` | PyPTO 的 LI 与 SLIKG，需要与 CANN 匹配的 `pypto` runtime |
| `lightning_indexer.pypto_pro` | `InnerIndexer.Config`（精确匹配） | `PyPTOProInnerIndexer.Config` | PyPTO-Pro 的 LI 与 SLIKG，需要支持原生混合 SIMT 启动与新版 VF API 的 `pypto_pro` 运行时。使用 `pypto==0.2.1` 旧 ABI 的环境需升级运行时。预处理时按几何校验 query/key 的累计边界与有效长度，每个文档均须紧凑 |
| `compressor.asc` | `Compressor.Config`（含 CP 子类） | `AscCompressor.Config` | 使用 CANN 压缩，默认 `fused_rope=True`，内部使用 `AscComplexRoPE`。`fused_norm`、`fused_rope` 和 `fused_pooling` 可分别关闭 |
| `mhc.asc_hc_pre` | `HcPre.Config` | `AscHcPre.Config` | A3/A5 均使用融合算子 `cann_ops_transformer.mhc_pre_sinkhorn` |
| `mhc.tilelang_hc_pre` | `HcPre.Config` | `TilelangHcPre.Config` | 使用外部 TileKernels Split/Apply 与 `torch_npu.npu_mhc_sinkhorn` |
| `mhc.asc_hc_post` | `HcPost.Config` | `AscHcPost.Config` | 使用 `cann_ops_transformer.ops.mhc_post` |
| `mhc.triton_hc_pre` | `HcPre.Config` | `TritonHcPre.Config` | 使用 `mhc_pre_sinkhorn_op` + `mhc_pre_bmm_op` |
| `mhc.triton_hc_post` | `HcPost.Config` | `TritonHcPost.Config` | 使用 `mhc_post_bmm1_op` + `mhc_post_bmm2_op` |
| `mhc.tilelang_hc_post` | `HcPost.Config` | `TilelangHcPost.Config` | 通过 compile-safe wrapper 延迟调用外部 TileKernels `mhc_post` |
| `mhc.triton_hc_head` | `HcHead.Config` | `TritonHcHead.Config` | 使用 `mhc_pre_only_sinkhorn_op` + `mhc_pre_bmm_op` |
| `mhc.tilelang_hc_head` | `HcHead.Config` | `TilelangHcHead.Config` | 使用 `mhc_head_compute_mix_tilelang` (TileLang 融合 kernel) |
| `moe.tilelang_swiglu_grouped` | `RoutedExperts.Config` | `activation_fn=TilelangSwiGLU.Config` | 使用 TileLang SwiGLU forward/backward |
| `moe.tilelang_swiglu_shared` | `FeedForward.Config` | `activation_fn=TilelangSwiGLU.Config` | 使用 TileLang SwiGLU forward/backward |
| `moe_router.tilelang` | `TokenChoiceTopKRouter.Config`（精确匹配） | `TilelangRouter.Config` | 动态路由使用 TileKernels `topk_gate` |
| `moe_router.tilelang_v4` | `DeepSeekV4Router.Config`（精确匹配） | `TilelangV4Router.Config` | V4 非 hash 层使用 TileKernels `topk_gate`；hash 层保持原逻辑 |
| `moe_router.tilelang_v41` | `DeepSeekV41Router.Config`（精确匹配） | `TilelangV41Router.Config` | V4.1 动态路由使用 TileKernels `topk_gate` |

**DeepSeek-V4 的 RoPE 选择**

`common.rope` 和 `common.rope_partial` 互斥，
都只替换 `*.attention.rope` 和 `*.attention.indexer.rope`，不影响 compressor 内部的 RoPE。
两者保留相同的非旋转前缀，区别在于如何处理尾部旋转通道。

例如，`deepseek_v4_flash_cpt_4k_a5` 配方同时启用 `common.rope_partial` 和 `compressor.asc`。
attention 和 indexer 使用 partial RoPE，compressor 先切出尾部通道，再将三维输入
`[T, 1, rope_head_dim]` 交给 `AscComplexRoPE`，因此也会用到该模块的三维转四维适配。

如需关闭 compressor 内部的融合 RoPE（`fused_rope=False`），将配方中 `override.imports` 的 `compressor.asc` 条目替换为
`("torchtitan_npu.override.deepseek_v4.compressor.asc", {"fused_rope": False})`。
此时 compressor 仍使用原有的 RoPE 实现执行位置旋转，其他融合项保持默认设置。

DeepSeek-V4 的既有 `moe_router.tilelang` 配置需要改为 `moe_router.tilelang_v4`；V4.1 改用 `moe_router.tilelang_v41`，通用动态 router 使用 `moe_router.tilelang`。

`sparse_attn.asc` 支持记录几何参数（`num_heads`/`head_dim`/`index_num_heads`/`index_head_dim`
默认 `64`/`512`/`64`/`128`，即 V4-Flash 的发布形状；debug/pro 等其它宽度在同一个入口上给出，例如
`sparse_attn.asc={"num_heads":16,"index_num_heads":8}`）。四者是 port config 自己的必需
字段、无默认值——记录由它们定尺寸，未声明就无法构建；`head_dim` 恒为 `512`，因此任何
recipe 都不需要重复它。`window_size` 与 `index_topk` 不在这里：它们是层自己的 model config
字段，由模型声明一次，port 读取即可。teacher 的强度固定：SMLAG 反向把 raw marginal `p`
写到 `topk_scores` 的梯度上（`-1` 槽位清零，并乘一次 `softmax_scale`），没有关闭开关。

CSA 层的 `attention.indexer` 计算查询、压缩键和权重，交给 `indexer.inner_indexer` 选择文档内的槽位。
`attention.inner_attention` 接收返回的 `(topk_indices, topk_scores)`。要使用融合蒸馏目标，配方同时启用
`sparse_attn.asc` 和 `lightning_indexer.asc`。SMLAG 反向通过 `topk_scores` 的梯度传递 teacher，
SLIKG 用它计算 indexer 的参数梯度。融合路径复用 `SparseIndexerLoss(mass_weighted=True)`。

融合 attention 的 `AscCompressedSparseInnerAttention.Config.build_attention_metadata` 按压缩比构建
每个 microbatch 的文档边界和核记录。投影读取文档偏移，CANN 核读取去掉空段后的
`q`、`swa_k`、`cmp_k` frame。量化配方用 `QuantizedV4SparseAttention` 构建对应的量化选分记录。

MHC 的 `asc_hc_pre` / `asc_hc_post` 与 `triton_hc_pre` / `triton_hc_post` / `triton_hc_head` / `tilelang_hc_head` 是可选入口（`deepseek_v4/__init__.py`
默认只导入 `compressor`、`lightning_indexer` 与 `sparse_attn`），需要时显式加入
`override.imports`。`triton_hc_head` 与 `tilelang_hc_head` 声明同一 `HcHead.Config` 节点，两者互斥，只能启用其一；二者均可与 `asc_hc_pre` / `asc_hc_post` 共存。

`tilelang_hc_post` 与 `asc_hc_post` 声明同一 `HcPost.Config` 节点，两者互斥，只能启用其一；二者均可与 `asc_hc_pre` 共存。
`tilelang_hc_pre` 与 `asc_hc_pre`、`triton_hc_pre` 作用于同一 `HcPre.Config` 节点，只能选择一个；它可以与作用于 `HcPost.Config` 的 `asc_hc_post` 同时启用。

依赖的 `tilelang` 运行时与 `tile_kernels` 算子包均已开源，但仍属可选依赖：默认 requirements 不包含它们，需按目标机的 CANN 版本自行安装匹配版本。
单卡调试使用 [DeepSeek-V4 配方](../../torchtitan_npu_recipes/tests/models/deepseek_v4.py)，先在配方中设置资产路径，再运行：

```bash
MODULE=torchtitan_npu_recipes.tests.models.deepseek_v4 \
CONFIG=deepseek_v4_flash_1p_2k NGPU=1 bash scripts/run_train.sh
```

DeepSeek-V4 的 Flash 生产与测试配方在 Python 中显式声明融合组合（A3/A5 与 BF16/FP8/QAT 各自声明；
`deepseek_v4_debugmodel` 等调试配方仅保留 `common.rope.workaround`）；
`deepseek_v4_flash_43layers_16experts_eager_bf16` / `deepseek_v4_flash_1p_2k` 默认启用：

```text
torchtitan_npu.override.common.rms_norm.asc
torchtitan_npu.override.common.rope.asc_complex
torchtitan_npu.override.deepseek_v4.sparse_attn.asc
torchtitan_npu.override.deepseek_v4.lightning_indexer.asc
torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre
torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post
torchtitan_npu.override.common.token_dispatcher.asc
torchtitan_npu.override.common.optimizer.swap_optimizer
```

DeepSeek-V4.1 的 Flash CPT/SFT/QAT 与 4K LoRA 配方（`torchtitan_npu_recipes/models/deepseek_v4_1.py`、
`torchtitan_npu_recipes/tests/models/deepseek_v4_1.py`）通过 `_flash_overrides()` 在 Python 中显式组合
融合入口，不再依赖 `USE_GOLDEN` / `USE_TILELANG` 环境变量：公开 A3 4K CPT/SFT 默认关闭 V4.1 fused
attention/LI 与 `mhc.asc_hc_premix`，A5 4K/1M CPT 及 A5 4K SFT 默认开启（A5 4K QAT 仅开启 fused
attention/LI，关闭 `mhc.asc_hc_premix`）；4K LoRA 配方（`deepseek_v4_1_flash_lora_4k_a3`）
经该入口显式关闭 `swap_optimizer`。

其他 V4.1 配方不调用 `_flash_overrides()`：

- packed LoRA（`deepseek_v4_1_flash_text_lora_packed`、`deepseek_v4_1_flash_text_lora_legacy_packed`）
  继承 `_make_trainer_config` 默认的 `common.rope.workaround`（`legacy_packed` 另追加
  `common.fp32_master_adamw.novaswap`，传入的 `model_overrides` 在 LoRA 之前直接应用到 `config.model`）；
- A3 64K Packed LoRA（`torchtitan_npu_recipes/models/deepseek_v4_1_packed_64k.py`）在构建期将
  `_MODEL_OVERRIDES` 直接应用到 `config.model`，最终 `config.override.imports` 仅保留
  `common.fp32_master_adamw.novaswap`；
- 2K 文本 LoRA（`deepseek_v4_1_flash_40layers_16experts_text_lora`）与 4K 多模态 LoRA
  （`deepseek_v4_1_flash_40layers_24experts_multimodal_lora`）同样仅保留 `common.rope.workaround`；
- 调试与数值对照基线配方（如 `deepseek_v4_1_debugmodel_*`）仅保留：

```text
torchtitan_npu.override.common.rope.workaround
```

参考 recipe 只替换 RoPE：RMSNorm 使用模型配置中的 Torch 实现，MoE 使用当前模型
路径中经过 package patch 修正的 BF16 实现，attention 使用模型目录默认内核
（Attention Gym 的 `gather_attn`，逐文档 FP32），不再有独立的 attention 数值基线
入口。

DeepSeek-V4 当前采用单行 packed container，要求 `local_batch_size == 1`。参考配方的
投影和选分共用上游提供的文档边界。融合配方通过 `AscV4Metadata` 将文档边界和核记录传给同一层。

TND 数据约定见 [DeepSeek-V4 TND 适配](../../docs/feature_guides/deepseek_v4_tnd.md)。

PyPTO `inner_indexer`（`torchtitan_npu.override.deepseek_v4.lightning_indexer.pypto`）是同一契约的
独立实现：输入准备、排序、teacher 边与反向都在它自己的模块里，只使用 PyPTO 的 LI/SLIKG 两个
kernel；使用它需要额外安装与当前 CANN 匹配的 `pypto` runtime，安装方法参见
[PyPTO 安装文档](https://gitcode.com/cann/pypto/blob/master/docs/zh/install/build_and_install.md)，
安装后可用 `python3 -c "import pypto"` 检查。

### DeepSeek-V4.1

以下入口省略 `torchtitan_npu.override.deepseek_v4_1.` 前缀：

| 入口 | Target | Replacement | 说明 |
| --- | --- | --- | --- |
| `sparse_attn.asc` | `CompressedSparseInnerAttention2.Config`（精确匹配） | `AscV41SparseAttention.Config` | AscendC attention 前后向；`topk_scores` 作为教师边。该 config 按**自己的 `compress_ratio`** 预计算 attention 与 indexer 的 metadata（每个几何每 microbatch 一次，全层共享同一份 entry），因此没有单独的 metadata 入口；kernel geometry 是该 config 自己的必需字段，由 override 参数一次写入，默认值为 V4.1-Flash 形状。本入口不声明任何量化：量化 selector 的 metadata 属于量化后的 attention backend，它替换本节点并自建 entry（见下文），本入口在那条路径上不生效 |
| `sparse_attn.pypto` | `CompressedSparseInnerAttention2.Config`（精确匹配） | `PyPTOV41SparseAttention.Config`（A3 CSA）或 `AscV41SparseAttention.Config` | [A3 Packed LoRA 的 PyPTO CSA](#a3-pypto-csa)，与 `sparse_attn.asc` 二选一 |
| `lightning_indexer.asc` | `InnerIndexer.Config`（精确匹配） | `AscInnerIndexer.Config` | 融合 LI 选分与 SLIKG 反向；它的两条 AI_CPU metadata 由 `sparse_attn.asc` 的几何一并预计算，随同一份 map entry 下发 |
| `mhc.asc_sinkhorn` | `HcPre.Config`（精确匹配） | `AscV41HcPre.Config` | 仅融合 Sinkhorn，保留调用方的 pre mix |
| `mhc.asc_hc_premix` | `HcPre.Config`（精确匹配） | `AscV41HcPrePremix.Config` | 单趟完成系数推导、Sinkhorn 与压流：前向走统一算子的 `pre_mix` 路径，反向走 `mhc_pre_sinkhorn_backward_v2` 取回 `gradPremix`。**约束**：`hc_mult=4`、`sinkhorn_iters=20`，`c` 需 128 对齐且取值 [1, 100000]；工厂在 build 前校验算子可用性。与 `mhc.asc_sinkhorn` 同 target，互斥 |
| `mhc.asc_hc_post` | `HcPost.Config`（精确匹配） | `AscV41HcPost.Config` | `cann_ops_transformer.ops.mhc_post` |
| `tilelang.tilelang_hc_pre` | `HcPre.Config`（精确匹配） | `TilelangV41HcPre.Config` | 单趟 mHC pre，由 TileKernels 的 `mhc_pre_split_mixes_fwd` / `mhc_pre_apply_mix_fwd` 与 `torch_npu.npu_mhc_sinkhorn` 完成；与 `mhc.asc_sinkhorn` / `mhc.asc_hc_premix` 同 target，互斥 |
| `tilelang.tilelang_hc_post` | `HcPost.Config`（精确匹配） | `TilelangV41HcPost.Config` | 由外部 TileKernels `mhc_post` 算子完成 mHC post；与 `mhc.asc_hc_post` 同 target，互斥 |
| `engram.host_offload` | `HostEngramTable.Config`（精确匹配） | `HostOffloadEngramTable.Config` | CANN EngramFetch/EngramFetchGrad |
| `engram.host_offload_mxfp8` | `HostEngramTable.Config`（精确匹配） | `MXFP8HostOffloadEngramTable.Config` | MXFP8 数据与 E8M0 scale |
| `engram.shard_over_efsdp` | `HostEngramTable.Config`（精确匹配） | `HostEngramTable.Config` | 将 Host Engram 表与 SparseAdam 状态按 EFSDP 与 EP 联合分片 |
| `vision.asc_attn` | `FlexInnerAttention.Config`（`fqns=model.vision_encoder.block.attn.inner_attention`） | `AscVisionInnerAttention.Config` | `cann_ops_transformer.flash_attn` 的 TND 变长路径：canonical `segment_lengths` 变成 int32 `cu_seqlens`，`flash_attn_metadata` 在 `build_vision_attention_metadata` 里按 `num_heads`/`head_dim`（override 参数，默认 16/64；`num_heads` 是每 rank 本地头数，TP=1 时即 `vision_heads`）预计算一次，每张图只关注自身 patch；只接受 vision 的纯全注意力调用，只用于 eager。`head_dim` 仅支持 (64,64)/(72,72)/(128,128)/(256,256)/(192,128)；`FlashAttnGrad` 的 tilingKey 分片 bug 要求 CANN weekly 20261223.01 及以后（release 9.3.0 反向报 `Cannot find tilingKey`） |
| `vision.asc_rope` | `VisionRoPE.Config`（`fqns=model.vision_encoder.block.attn.rope`） | `AscVisionRoPE.Config` | 与文本 `common.rope.asc_cossin` 同型：`VisionRoPE` 是 `CosSinRoPE` 子类、由 `DeepSeekVisionAttention` 自己持有，`apply_rotary_emb` 改用 `torch_npu.npu_rotary_mul` 的 half 模式 |

`vision.asc_attn` / `vision.asc_rope` 不加入 `_flash_overrides()` 的默认列表，按需通过 `--override` 启用。vision RoPE 已按 torchtitan 的 RoPE module 方式统一：`DeepSeekVisionAttention` 持有 `self.rope`（`VisionRoPE`，`CosSinRoPE` 子类），encoder 由 `grid_thw` 生成 `(num_tokens, 2)` 的 row/col `positions`，`rope(q, k, positions)` 走 `RoPE.forward -> _reshape_cache -> apply_rotary_emb`；不再有 encoder 侧的 `rope_cache`/`rope_apply` seam。`VisionRoPE.Config.max_context_length` 是 patch 网格最大边长（`vision_encoder_config(max_hw=4096)`）。

```text
torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc
torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc
torchtitan_npu.override.deepseek_v4_1.mhc.asc_sinkhorn
```

`mhc.asc_hc_premix` 是 A5 非 QAT 配方的默认 pre 入口；`mhc.asc_sinkhorn` 保留作回退。

`tilelang.tilelang_hc_pre` / `tilelang.tilelang_hc_post` 直接调用开源
 [`TileKernels`](https://github.com/deepseek-ai/TileKernels)（`tile_kernels`，版本与依赖要求见其
 [`README.md` 的 Requirements 章节](https://github.com/deepseek-ai/TileKernels/blob/main/README.md#requirements)）的
 raw kernel，不依赖 V4.0 旧包布局。TileKernels（TileLang）的 Ascend 实现只支持 `hc_mult=4`、仅 Ascend 950、要求
 `bfloat16` 输入、`hidden % 64 == 0`，split 还要求本地 token 数为 64 的倍数；在 Flash 配方中启用需替换
 `_flash_overrides()` 中互斥的 `mhc.asc_hc_premix` / `mhc.asc_hc_post`。

`deepseek_v4_1/` 没有 `__init__.py`：导入该 package 不注册任何 V4.1 override，每个入口
只在 `override.imports` 按完整 `module.function` 列名导入时注册。`mhc` 下的
`asc_sinkhorn` 只替换 Sinkhorn 阶段，`asc_hc_premix` 直接替换整段 pre 前向；
`HcPost` 的 kernel 调用因此要求显式的 `[B, T, D]` 流；`engram` 下的
`host_offload` / `host_offload_mxfp8` 两个入口要求 `num_max_tokens_per_rank`，取值需覆盖
该次运行的最大 batch，`shard_over_efsdp` 只置分片开关、不要求该参数。启用方式见
[V4.1 独立训练基线](../../torchtitan_npu_recipes/README.md)。

#### `sparse_attn.asc` 的 kernel geometry 是 override 的参数

SMLA 与 indexer 的 metadata 都是 AI_CPU 算子，只依赖本次 forward 的 frames 与静态几何，
所以它们在 `build_attention_metadata`（每 microbatch 一次的 eager 边界）里预计算，随 map entry
下发、全层共享。这份几何**不在参考 config 上**：参考核只读整行的 document 边界，以及后端在
同一处按自己的 `compress_ratio` 折好的 `cu_seq_k`（池化轴），因此 kernel 几何属于端口，由
override 参数声明：

```text
# 默认值就是已发布的 V4.1-Flash 形状，Flash 配方不需要写参数
torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc
# 其他宽度（debug / 自研 config）在这里声明五个数
torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc={"num_heads":8,"head_dim":64,"index_topk":32,"index_num_heads":8,"index_head_dim":32}
```

参数默认值为 `num_heads=64, head_dim=512, index_topk=512, index_num_heads=32, index_head_dim=128`（另支持可选参数 `a3_csa_reference: bool = False` 与 `a3_query_tile: int = 32`，用于在 A3 64K Packed LoRA 等场景下将 CSA 切换为分块重算参考路径 `a3_csa.py`），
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
metadata（不是四十份），也不需要任何一层知道整个栈的 ratio 表；CP 下由 `context_parallel` 的
`CPAttention.prepare_cp_metadata` 按 rank-local frames 重建 entry。

#### A3 PyPTO CSA

A3 64K Packed LoRA 默认使用分块 CSA。要启用 PyPTO，请安装与 CANN 匹配的 [PyPTO 运行时](https://gitcode.com/cann/pypto/blob/master/docs/zh/install/build_and_install.md)，
并将配方 `_MODEL_OVERRIDES` 中的 `sparse_attn.asc` 元组整体替换为以下字符串：

```python
"torchtitan_npu.override.deepseek_v4_1.sparse_attn.pypto",
```

该入口沿用 Packed LoRA 的窗口层和索引器配置，仅在 A3 上为压缩比 1 和 2 的 CSA 选择 PyPTO。
融合核要求 BF16 输入、64 个头、头维度 512，窗口和 top-k 均为 16 的正整数倍，两者之和为 128 的倍数。
不满足条件时使用原分块实现（每块 128 个 query）。无法加载 PyPTO 时发出警告并使用分块实现。
A5 沿用 AscendC 路径。

PyPTO 将键收集与矩阵乘法融合。前向和反向都将 sink 与选中的键放入同一次 FP32 softmax，
保持与分块实现相同的归一化顺序。反向按最多 512 个 query 一块重算概率并累加键梯度，
每 128 个 query 归约一次 sink 梯度。索引器冻结时仍记录 KL 损失。
矩阵乘法使用 FP32 输入和结果，注意力输出和返回的 query、键梯度为 BF16。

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
+ fwd_sparse     -> 搜候选池的 QSLI schedule（按几何建；非量化路径暂空，等带 candidate 的非量化算子）
+ sparse_length  -> QSLI 的 per-row 候选数（同上，按几何建）
+ bwd            -> sparse_lightning_indexer_kl_loss_grad（教师边，两条精度路径共用）
```

- 候选池的两个数来自模型 config（每一层 selector 自己的字段），只出现在 launch 参数与候选数推导里；
- 量化 selector 与量化 sparse attention **必须同开**：非量化 attention 的 entry 装的是 BF16
  的 schedule，量化 kernel 读它不是「稍差一点」而是垃圾索引；
- 没有池（`candidate_topk_blocks <= 0`）时 `fwd` 仍然是量化 QLI 的那份（pool-free 层也要跑 QLI），
  只有 `fwd_sparse` / `sparse_length` 为空；
- CP 下，非量化后端直接根据 rank-local frame 构建记录。量化 entry 使用 CP=1。

#### 融合 Indexer 训练

使用融合 Indexer 蒸馏时，配方或启动脚本需同时启用配套的 `sparse_attn.asc` 和
`lightning_indexer.asc`，使两个反向算子对 `topk_scores` 使用同一 teacher 契约。

- `sparse_attn.asc` 的 SMLAG 反向按每个 key 产生 attention 自身的完整 softmax
  边际质量 `p`（窗口 + 选中压缩条目 + sink），写在 `topk_scores` 的梯度上。
- `lightning_indexer.asc` 的 SLIKG 反向把该梯度当作教师：`dI = Z·Y - p` 由 kernel
  自己施加，据此产出 indexer 的 `q`/`k`/`w` 梯度。

参考训练配方使用参考 Attention 和 Indexer，在前向通过 `SparseIndexerLoss` 计算蒸馏损失。

V4.1 的 `index_source_layers` 都落在 `compress_ratio` 为 1 或 2 的层上，纯窗口层
不携带 indexer，也不参与这条边。

两个 override 覆盖同一份文档局部 index 坐标：SMLAG 的教师按文档局部位置散布回
`topk_scores`，SLIKG 也按文档局部 index 计算，所以两侧都不做坐标转换。不要用其他
来源写入 `topk_scores` 的梯度：该边被约定为原始 `p`，写入带符号的值会被 SLIKG
当作教师并翻转 indexer 的梯度方向。

CPU 测试使用 eager 替身检查成对启用的配置和 teacher 的梯度传递
（`tests/unit_tests/override/deepseek_v4_1/test_lightning_indexer_fused.py`）。SMLAG、SLIKG
和 LI 的算子数值由 NPU 测试验证。

### Qwen3.5

以下入口省略 `torchtitan_npu.override.qwen3_5.` 前缀：

| 入口 | Target | Replacement | 说明 |
| --- | --- | --- | --- |
| `fla.operators` | `InnerGDN.Config`（`fqns=["model.layers.*.attention.inner_attention"]`） | `FLAInnerGDN.Config` / `FLAContextParallelInnerGDN.Config` | 使用官方 FLA 的 GDN 与可选卷积；`context_parallel` / `causal_conv1d` / `force_fp32` 三个关键字参数决定落到哪个 replacement，`context_parallel` 必须与 Qwen 配方的 GDN 布局一致 |
| `fla.context_parallel` | `InnerGDN.Config`（`fqns=["model.layers.*.attention.inner_attention"]`） | `FLAContextParallelInnerGDN.Config` | 官方 FLA GDN + 卷积，带 Qwen CP head exchange；要求 context-parallel GDN 配方 |
| `gated_delta.triton` | `GDNKernel.Config`（精确匹配） | `TritonGatedDeltaKernel.Config` | 使用 Triton-Ascend GDN kernel |
| `gated_delta.npu` | `InnerGDN.Config`（`fqns=["model.layers.*.attention.inner_attention"]`，精确匹配） | `AscInnerGDN.Config` | 使用内置 Triton GDN kernel，卷积换成 NPU 实现；`kernel` 字段与 `gated_delta.triton` 同为 `TritonGatedDeltaKernel.Config` |
| `gated_delta.context_parallel` | `AscContextParallelInnerGDN.Config`（`fqns=["model.layers.*.attention.inner_attention"]`，精确匹配） | `AscContextParallelInnerGDN.Config` | NPU GDN 的全序列 head exchange 形态 |
| `gated_delta.qwen_sft` | `GatedRMSNorm.Config`（`fqns=["model.layers.*.attention.norm"]`，精确匹配） | `QwenSFTGatedRMSNorm.Config` | 保持 Qwen SFT 的 norm 与 gating 精度 |
| `varlen_attention.asc` | `VarlenInnerAttention.Config`（`fqns=["model.layers.*.attention.inner_attention"]`，精确匹配） | `AscVarlenInnerAttention.Config` | 使用 CANN TND attention |
| `varlen_attention.asc_cp` | `UlyssesVarlenInnerAttention.Config`（`fqns=["model.layers.*.attention.inner_attention"]`，精确匹配） | `AscCPVarlenInnerAttention.Config` | 使用 CANN TND attention，带 Qwen CP head exchange |

Qwen 配方默认启用 `gated_delta.npu`；MoE 路径可再叠加
`torchtitan_npu.override.common.token_dispatcher.asc`（见
`torchtitan_npu_recipes/tests/models/qwen3_5.py`）。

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
