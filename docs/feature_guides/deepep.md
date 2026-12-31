# DeepEP

## 背景与挑战

MoE 的专家并行（EP）把 token 按路由结果发送到持有目标专家的 rank，再把各专家的输出还原到原 token 顺序。dispatch 和 combine 同时承担数据重排、跨 rank 通信以及 routing score 的传递，任一处的张量顺序或 metadata 不一致都可能导致输出错位。

仓库已有标准 all-to-all 路径：dispatch 先使用 `npu_moe_token_permute` 重排 token，交换 token 计数并执行 token all-to-all，再使用 `npu_moe_re_routing` 将收到的 rank-major 布局重排为 expert-major；EP>1 时，combine 依次执行两次 `npu_moe_token_unpermute`，中间执行一次返回方向的 all-to-all。标准路径语义完整，在中小 EP 或通信阶段不构成瓶颈时足够使用，也是默认路径。DeepEP 要解决的是标准路径在每层都要付出的通信与 host 侧准备成本：

| 维度 | 标准 all-to-all | DeepEP / ElasticBuffer |
| --- | --- | --- |
| token 计数与 split | 每层先交换 token 计数，再通过阻塞 D2H 得到 `input_splits`/`output_splits` 两个 host 列表，据此执行 token all-to-all | 由 CANN `ElasticBuffer` 协议完成计数；host 只等待接收 token 数，不生成两个 split 列表 |
| forward 通信（EP>1） | dispatch 执行计数和 token all-to-all；开启 score absorption 时再单独执行 score all-to-all。combine 在两次 `npu_moe_token_unpermute` 之间执行一次 all-to-all，将专家输出传回 token 所在 rank；关闭 score absorption 时在 token 所在 rank 使用本地保留的 score 加权 | 一次 `deepep::dispatch` 将 token 与 score 发送到专家所在 rank，一次 `deepep::combine` 将专家输出传回 token 所在 rank |
| backward 通信（EP>1） | combine 的梯度经 all-to-all 传向专家所在 rank；dispatch 的 token 梯度经 all-to-all 传回 token 所在 rank。开启 score absorption 且 score 需要求导时，再经单独的 score 梯度 all-to-all 传回；关闭时 score 梯度在 token 所在 rank 本地计算 | `deepep::combine_backward` 调用 cached dispatch 向专家所在 rank 发送梯度；`deepep::dispatch_backward` 调用 cached combine 传回 token 梯度及所需的 score 梯度。cached handle 复用路由和接收计数等 metadata |
| 接收容量 | 根据本层路由结果动态确定接收 token 数，运行时构造接收 token tensor 并生成 split 列表 | 使用 `num_max_tokens_per_rank` 约定每 rank 的输入 token 上限，作为 `ElasticBuffer` 申请 buffer 空间的入参；本仓不另行分配 HCCL 通信 buffer |
| 选择方式 | `AscAllToAllTokenDispatcher` 配合 `asc` override | `DeepEPTokenDispatcher.Config` 配合 `asc_deepep` override |

这些成本在大 EP、token 数大、每层重复计数与 split 准备以及 score 通信时累积。DeepEP 将计数、score 传递和 token 交换收进带容量上限的 CANN `ElasticBuffer`：dispatch 直接携带 topk score 发出，combine 执行 reduction，backward 复用同一 handle 中的 metadata 完成梯度通信。代价是需要提供 `num_max_tokens_per_rank` 上限、依赖 `cann_ops_transformer.ElasticBuffer`，并接受进程级 buffer 生命周期与容量配置约束。

上游 TorchTitan 的 `DeepEPTokenDispatcher` 通过 CUDA DeepEP 包创建通信 buffer，这条初始化路径不能在 Ascend NPU 上直接复用。NPU 适配以 CANN `cann_ops_transformer.ElasticBuffer` 替换 buffer 和通信算子，同时保留上游 `DeepEPTokenDispatcher` 约定的 dispatch/combine metadata，以接入现有 MoE 和反向路径。

## 特性概述

DeepEP 是 MoE 专家并行训练中的 token dispatch/combine 路径。TorchTitan 0.4.0 通过模型配置中的 `token_dispatcher` 节点选择 `DeepEPTokenDispatcher.Config`，再由 `torchtitan_npu.override.common.token_dispatcher.asc_deepep` 将配置转换为 `AscDeepEPTokenDispatcher.Config`。`AscDeepEPTokenDispatcher` 使用 `cann_ops_transformer.ElasticBuffer`，由 `deepep::dispatch`、`deepep::combine` 及其反向自定义算子完成 NPU 侧 token 收发交换。

- **CANN ElasticBuffer 实现**：`AscDeepEPTokenDispatcher` 在进程级单例 `ElasticBuffer` 上执行 compact（非缓存、可反向）训练 dispatch/combine。
- **Pre-W2 score absorption**：默认 `absorb_router_scores=True`，routed experts 在 SwiGLU 之后、W2 之前乘 routing score，combine 不再重复加权。
- **专用 EP 通信域**：`get_deepep_group()` 为 DeepEP 创建独立 HCCL group，并与其他通信域隔离；详见 [EP 通信域分离](ep_process_group.md)。
- **MXFP8 通信**：`all_to_all_quant_format="mxfp8"` 时，TorchAO-NPU converter 可选择支持 MXFP8 的 CANN DeepEP dispatcher；详见 [低精度训练](low_precision_training.md#moe-专家激活-mxfp8-通信)。
- **MoonEP 关系**：MoonEP dispatcher 复用 `get_deepep_group()` 创建的 EP 通信域；MoonEP 的 token dispatch/combine 由 CANN MoonEP `Buffer` 自己的实现完成，还提供专家副本规划、权重预取和梯度归并；详见 [MoonEP](moonep.md)。
- **训练 recipe**：DeepSeek-V4 的 A5 完整配方 `deepseek_v4_flash_cpt_4k_a5`（含 `deepseek_v4_flash_qat_4k_a5`、`deepseek_v4_flash_cpt_1024k_a5` 派生）和 8 卡 A5 调试配方 `deepseek_v4_flash_43layers_16experts_eager_fp8` 选择 DeepEP；`deepseek_v4_flash_43layers_16experts_mega_moe_block_fp8_compile` 通过 `use_deepep=False` 避免标准 all-to-all dispatcher 被替换。DeepSeek-V4.1 的 8 卡 A5 配方 `deepseek_v4_1_flash_40layers_24experts_multimodal_bf16`（及其 `block_fp8`、`block_fp8_compile`、`qat`、`sft` 派生；不含改用 MegaMoE 自带 dispatch、替换为标准 all-to-all 的 `*_hmc_megamoe` 与 `*_mega_moe_block_fp8` 派生）、`deepseek_v4_1_flash_4layers_24experts_text_a5` 通过 `TokenDispatcherTransform` 选择 DeepEP。A3 的 `deepseek_v4_flash_43layers_16experts_eager_bf16` 和 `deepseek_v4_1_flash_40layers_16experts_text` 等默认走标准 all-to-all dispatcher。

## 启用方式

DeepEP 由模型 dispatcher 配置和 override 两处共同选择：

| 配置 | 作用 |
| --- | --- |
| `DeepEPTokenDispatcher.Config` | 通过 `TokenDispatcherTransform(dispatcher=DeepEPTokenDispatcher, num_max_tokens_per_rank=..., kwargs={"absorb_router_scores": True})` 写入各层 `RoutedExperts.Config`，或在 recipe 中直接构造该配置 |
| `torchtitan_npu.override.common.token_dispatcher.asc_deepep` | 将 `DeepEPTokenDispatcher.Config` 替换为 `AscDeepEPTokenDispatcher.Config`；未启用时保留上游配置，NPU 上无法使用 CUDA DeepEP 初始化 |

DeepEP 要求 `expert_parallel_degree > 1`。`hidden_dim` 取 routed experts 的 `w13.in_features`，`num_max_tokens_per_rank` 取 `training.num_tokens_per_microbatch_per_dp_rank // (context_parallel_degree * tensor_parallel_degree)`；`torchtitan_npu_recipes/tests/models/deepseek_v4_1.py::_apply_dispatcher_transforms` 计算该容量并构造 `TokenDispatcherTransform`，手工构造 `DeepEPTokenDispatcher.Config` 时必须自行提供。token budget 必须能被 `CP × TP` 整除；容量不足会在并行化前的配置校验中报错，规则见下文「通信域与容量」。

模型配置默认选择的标准 all-to-all dispatcher 不需要 `asc_deepep`。要切换到 DeepEP，在 recipe 中对 routed experts 应用 DeepEP 的 `TokenDispatcherTransform`（或直接设置 `DeepEPTokenDispatcher.Config`），并把 `asc_deepep` 加入 `config.override.imports`；CLI 上可通过 `--override` 显式启用：

```bash
--override \
  torchtitan_npu.override.common.token_dispatcher.asc_deepep
```

启动日志中的 `[Override] torchtitan_npu.override.common.token_dispatcher.asc_deepep: DeepEPTokenDispatcher.Config -> AscDeepEPTokenDispatcher.Config` 表示 override 命中；配置打印中 `token_dispatcher.__class__` 为 `AscDeepEPTokenDispatcher.Config`。

## 架构

```text
TokenDispatcherTransform(dispatcher=DeepEPTokenDispatcher,
                         num_max_tokens_per_rank=capacity,
                         kwargs={"absorb_router_scores": True})
  → DeepEPTokenDispatcher.Config
      ├─ absorb_router_scores（当前 recipe 默认 True）
      ├─ hidden_dim 由 routed experts.w13.in_features 填入
      └─ num_max_tokens_per_rank / EP>1 由 recipe 与并行化前校验保证
  → asc_deepep override
  → AscDeepEPTokenDispatcher
      ├─ get_deepep_group(ep_mesh) ── 独立 HCCL group（按源 group 缓存）
      ├─ ElasticBuffer(group, num_max_tokens_per_rank=..., hidden=..., num_topk=...)
      ├─ dispatch → deepep::dispatch ── hidden_states / recv_scores / counts / DispatchHandle
      ├─ routed experts ── SwiGLU 后、W2 前乘 score（absorb_router_scores=True）
      └─ combine → deepep::combine ── 纯 reduction
```

`AscDeepEPTokenDispatcher` 不调用上游 `DeepEPTokenDispatcher.__init__`（该构造函数会导入 CUDA DeepEP 包），而是直接初始化 `BaseEPTokenDispatcher`，设置 `_uses_custom_ep_process_group = True`，并通过 `ElasticBuffer` 接入 CANN 通信路径。`deepep::*` 的反向复用 ElasticBuffer 的 cached dispatch/combine。

## 组件清单

| 模块 | 职责 |
| --- | --- |
| `override/common/token_dispatcher.py` | `AscDeepEPTokenDispatcher`、`DispatchState`、进程级 `ElasticBuffer` 生命周期、`asc_deepep`；同时承载标准 all-to-all 和 MoonEP 派生类 |
| `patches/torchtitan/models/common/token_dispatcher.py` | 为 Local/AllToAll/DeepEP 配置增加 `absorb_router_scores`；扩展 metadata 的 `routed_scores_R`；缓存 EP submesh |
| `patches/torchtitan/models/common/moe.py` | `_RouterScoreAbsorbingRoutedExperts`（pre-W2 score 乘法）、`make_routed_experts_config` 的 score absorption 与 SwiGLU clamp 包装 |
| `ops/ascendc/deepep.py` | `deepep::dispatch`、`dispatch_quantized`、`dispatch_quantized_cached`、`combine`、`dispatch_backward`、`combine_backward`、opaque handles、fake/meta 与 autograd |
| `extensions/torchtitan/ep_process_group.py` | `get_deepep_group()`、独立 EP 通信组的创建与缓存 |
| `extensions/adaptor/torchao/token_dispatcher.py` | `all_to_all_quant_format="mxfp8"` 时的 `MXFP8DeepEPTokenDispatcher` 选择与量化 payload 通信 |
| `torchtitan_npu_recipes/models/deepseek_v4.py`、`torchtitan_npu_recipes/tests/models/deepseek_v4.py`、`torchtitan_npu_recipes/tests/models/deepseek_v4_1.py`、`tests/integration_tests/v4_optional_recipes.py` | 选择 DeepEP 的 V4/V4.1 recipe 与集成配置 |

## 数据路径与 score absorption

**dispatch**：`AscDeepEPTokenDispatcher.dispatch` 将 top-k expert ids 转为 `int32`、top-k scores 转为 `float32`，调用 `dispatch_activation_exchange` → `torch.ops.deepep.dispatch`。算子调用 `ElasticBuffer.dispatch(..., do_cpu_sync=True)` 的 compact 非缓存路径：在 host 上等待接收 token 数，再分配接收 token tensor，返回 `hidden_states_RD`、`recv_scores`、每专家 token 数和 `DispatchHandle`。实现额外 clone `handle.num_recv_tokens_per_expert`，避免 Inductor 的 dead-buffer reuse 覆盖 EPHandle 持有的计数。`DispatchState` 保存 `recv_scores`、`handle`，并在 `absorb_router_scores=True` 时将 `recv_scores` 放入 `routed_scores_R` 传给专家。

**score absorption**：当前模型配置和 recipe 默认 `absorb_router_scores=True`，`_RouterScoreAbsorbingRoutedExperts` 把 `routed_scores_R` 在 SwiGLU 之后、W2 之前乘到激活上。`AscDeepEPTokenDispatcher.combine` 在吸收模式下只调用 `deepep::combine` 做纯 reduction（`topk_weights=None`），不再重复加权；`recv_scores` 复用 dispatch 已收到的数据，不增加额外通信或拷贝。`absorb_router_scores=False` 时保留在 combine 前按 `recv_scores` 加权的路径。

**反向路径**：`deepep::dispatch` 和 `deepep::combine` 均注册 fake/meta 与 autograd，并复用同一个 handle。`deepep::combine_backward` 调用 `ElasticBuffer.dispatch(..., handle=..., do_cpu_sync=False)` 的 cached dispatch，把 combine 梯度送回专家所在 rank；`deepep::dispatch_backward` 调用 `ElasticBuffer.combine(..., topk_weights=...)`，传回 token 梯度和所需的 score 梯度。cached 路径复用路由与接收计数 metadata，并跳过非缓存 dispatch 中等待接收计数的 host 同步。`deepep::combine` 额外接收 `num_permuted_tokens_src`（当前传入 `metadata.recv_scores`），仅用于反向恢复 routed 行数，combine 前向 kernel 不读取其值。

**MXFP8 通信路径**：当 `config.extension.quantization.all_to_all_quant_format="mxfp8"` 且训练启用量化时，TorchAO-NPU converter 通过 `resolve_mxfp8_deepep_dispatcher_factory` 解析 `asc_deepep` 并生成 `MXFP8DeepEPTokenDispatcher`。dispatch 前向量化激活并调用 `deepep::dispatch_quantized` 传输 E4M3 数据与 E8M0 scale；combine 前向和 dispatch 反向保持高精度；combine 反向量化梯度后调用 `deepep::dispatch_quantized_cached`。该路径要求 `torchao_npu` 及支持 tuple `(qdata, scale)` 普通/cached dispatch 的 CANN 环境，详见 [低精度训练](low_precision_training.md#moe-专家激活-mxfp8-通信)。

## 通信域与容量

`get_deepep_group(ep_mesh)` 为 DeepEP 创建独立 HCCL group：要求 EP>1，使用与源 EP group 相同的 ranks，设置 `group_desc="asc_deepep"`、`use_local_synchronization=True`，并按源 group 的 `group_name` 缓存。`AscDeepEPTokenDispatcher` 设置 `_uses_custom_ep_process_group = True`，避免通用 EP wiring 在获取 buffer 前替换该 group。详见 [EP 通信域分离](ep_process_group.md)。

`ElasticBuffer` 按进程级单例复用：`AscDeepEPTokenDispatcher.get_buffer_and_group()` 在 `ClassVar` `_buffer` 为空时根据首次 dispatcher 的 `ep_mesh`、`hidden_dim`、`num_max_tokens_per_rank` 和 `top_k` 创建 `ElasticBuffer`，后续 dispatcher 实例复用已有 buffer。当前 trainer 为一进程一模型、一个 EP mesh；同进程多模型、多 EP mesh 或不同容量配置不属于当前支持范围。构造参数 `hidden`、`num_topk`、`num_max_tokens_per_rank` 传给底层算子，用于计算并申请 buffer 空间；本仓不另行分配通信 buffer，`HCCL_BUFFSIZE`/`hccl_buffer_size` 不是这条路径的容量入口，`get_moe_ep_ccl_buffer_size()` 的默认值也不代表实际窗口大小。

`num_max_tokens_per_rank` 的当前赋值链为：

```text
training.num_tokens_per_microbatch_per_dp_rank
  + parallelism.context_parallel_degree / tensor_parallel_degree
  → dispatcher_capacity(num_tokens=..., parallelism=...)
  → capacity = num_tokens // (CP * TP)
  → TokenDispatcherTransform(dispatcher=DeepEPTokenDispatcher,
                             num_max_tokens_per_rank=capacity,
                             kwargs={"absorb_router_scores": True})
  → RoutedExperts.Config.token_dispatcher.num_max_tokens_per_rank
  → validate_dispatcher_capacity()（并行化前校验）
```

`dispatcher_capacity` 要求 token budget 为正且能被 `CP × TP` 整除；`validate_dispatcher_capacity` 在模型并行化前重新计算所需容量，要求 DeepEP 配置的 `num_max_tokens_per_rank >= required` 且 `expert_parallel_degree > 1`。例如：

- A5 8 卡 V4.1 `deepseek_v4_1_flash_40layers_24experts_multimodal_bf16`：`seq_len=4096`、`num_tokens=4096`、CP=TP=1 → 容量 4096

## 支持组合

| 组合 | 状态 | 说明 |
| --- | --- | --- |
| DP shard + EP（EP>1） | 已实现并测试 | 8 卡 V4/V4.1 recipe 使用 EP8/DP8 |
| GraphTrainer + DeepEP | 配置入口提供 | `graph_trainer_deepseek_v4_flash_cpt_4k_a5` 复用 V4 的 DeepEP 配置。[V4.1 A5 八卡普通配方](deepseek_v4_1_graph_trainer.md#启动训练)的纯文本和多模态入口默认使用 DeepEP，EP overlap 独立配置。 |
| TP > 1 / PP > 1 | 不支持 | 当前 DeepSeek-V4/V4.1 模型并行化路径要求 TP=PP=1 |
| `torch.compile` | 支持 | `deepep::*` 提供 fake/meta 与 autograd |
| `absorb_router_scores` | 支持 | 保留 combine 前按 `recv_scores` 加权的路径；当前 recipe 默认 `True` |
| MXFP8 all-to-all 通信 | 已实现（需额外依赖） | 依赖 `torchao_npu` 和对应 CANN ops；`all_to_all_quant_format="mxfp8"` 仅支持 Standard AllToAll 与 CANN DeepEP |

## 与其他特性的关系

| 特性 | 关系 |
| --- | --- |
| EP 通信域分离 | DeepEP 使用 `get_deepep_group` 创建的独立 HCCL group；见 [EP 通信域分离](ep_process_group.md) |
| MoonEP | 仅复用 `get_deepep_group` 创建的 EP 通信域；MoonEP 使用 CANN MoonEP `Buffer` 自己的 dispatch/combine，并提供专家副本规划、权重预取和副本梯度归并；见 [MoonEP](moonep.md) |
| 低精度训练 | `all_to_all_quant_format="mxfp8"` 时为 DeepEP 选择 MXFP8 dispatcher 和量化 payload 通信；见 [低精度训练](low_precision_training.md#moe-专家激活-mxfp8-通信) |
| 标准 all-to-all | A3 普通配方和显式选择 `asc` 的配方使用 `AscAllToAllTokenDispatcher`。 |
| GraphTrainer / EP overlap | DeepEP ops 可用于图捕获并提供 fake/meta；具体并行与重叠配置见 [GraphTrainer EP overlap](graph_trainer_ep_overlap.md) |

## 限制

- 需要 Ascend 950、`torch_npu` 和 CANN `cann_ops_transformer`（`ElasticBuffer`、`EPHandle`）；缺失时导入失败，A3 配方默认走标准 all-to-all，暂不支持。
- 要求 `expert_parallel_degree > 1`；`num_tokens_per_microbatch_per_dp_rank` 必须能被 CP×TP 整除；`num_max_tokens_per_rank` 不足会在并行化前报错。
- 只实现 compact 训练 dispatch/combine；不支持上游 expand / CUDA Graph inference 布局。
- `ElasticBuffer` 按进程级单例复用，要求同一进程内 EP group、device、`hidden_dim`、`num_max_tokens_per_rank` 和 `top_k` 一致；同进程多模型或多配置不在当前支持范围。
- compact 非缓存 dispatch 需要 host 等待接收 token 数（`do_cpu_sync=True`），存在 host 同步开销。
