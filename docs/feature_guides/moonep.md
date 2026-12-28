# MoonEP

MoonEP 是 DeepEP token dispatch 路径上的专家副本扩展。它在 EP 组内按路由计数为各 rank 规划
远程专家副本（虚拟专家空间为 2E），把副本权重预取到消费 rank，使部分 token 在本地副本上
完成专家计算；副本产生的权重梯度在反向归并回 home rank。该路径用于专家路由倾斜明显、
跨 rank token 流量集中在少数专家时的 EP 训练。

MoonEP 不改变 router、SwiGLU 和专家 GEMM 的数学定义，只改变 token 与专家权重的放置和传输
方式；专家计算仍由 PyTorch 侧的 grouped experts 完成。当前实现直接使用 CANN
`cann_ops_transformer.ops.mc2.moonep.Buffer` 作为传输后端：plan、权重预取、**MoonEP 自己的
dispatch/combine** 和梯度归并都由该后端提供（其内部使用 ElasticBuffer），不再复用 DeepEP
dispatcher 的 `deepep::dispatch/combine`。

## 背景与挑战

EP 把每个 token 按路由结果发送到持有目标专家的 rank。路由倾斜时，持有热门专家的 rank 会同时
成为 token 接收、专家计算和通信的热点，EP 组的步进时间由最慢的 rank 决定。仅靠 token
all-to-all 无法消除这种结构性不均衡。

一种处理方式是把热门专家复制到消费 rank：如果某个 rank 本来就要接收大量发往同一远程专家的
token，就让该 rank 持有一份该专家的副本，token 直接落到本地虚拟专家上，减少跨 rank token
流量。这个方案引入三类额外工作：

- 需要根据全局每专家 token 计数决定「每个 rank 复制哪些远程专家」，并让所有 rank 得到一致的
  虚拟专家 id 映射；
- 副本权重需要从 home rank 传输到消费 rank；
- 副本行产生的权重梯度需要归并回 home rank，否则专家权重更新会丢梯度。

MoonEP 把这三部分封装为 `moonep_plan`、`moonep_prefetch_weight`、`moonep_reduce_grad` 三个
算子；token 分发与回收使用 CANN MoonEP Buffer 自身的 `dispatch` / `combine`（底层复用
ElasticBuffer，但不再经过 DeepEP dispatcher 的虚拟专家参数拼接）。

## 特性概述

- **虚拟专家规划**：`moonep_plan` 输入每专家 token 计数和 top-k 专家 id，输出虚拟专家 id
  （扩展空间 2E）、接收区累计偏移 `cu_seqlens` 和副本清单 `experts_to_copy`。
- **权重预取**：`moonep_prefetch_weight` 将本地专家和副本专家的 W13、W2 权重写入 Buffer 的
  私有 window，返回 `2 × 本地专家数` 行的权重快照；快照是独立存储，后续层可以复用同一个
  通信槽。
- **副本梯度归并**：预取算子的反向调用 `moonep_reduce_grad`，把副本行的梯度跨 rank 加回
  home 行，返回原始本地专家形状的权重梯度。
- **MoonEP 自有 token 传输**：dispatch/combine 走 `Buffer.dispatch` / `Buffer._combine_cached`，
  使用 `plan.vtopk` 与虚拟专家空间 `2E`；不再把 `num_experts=2E` 塞进 DeepEP dispatcher。
- **score absorption 兼容**：保留 `absorb_router_scores` 开关，pre-W2 和 post-W2 两条路径
  都可用。

## 启用方式

在 `override.imports` 中为同一组专家选择一个 dispatcher。MoonEP 使用 `asc_moonep`，DeepEP 使用
`asc_deepep`。两个 override 独立启用，共用上游的 `DeepEPTokenDispatcher.Config`。

| 配置 / override | 作用 |
| --- | --- |
| `TokenDispatcherTransform(dispatcher=DeepEPTokenDispatcher, ...)` | 为各层专家生成 `DeepEPTokenDispatcher.Config`，由所选 override 决定通信实现 |
| `MoonEPExpertsTransform()` | 将各层 `RoutedExperts.Config` 转为 `MoonEPRoutedExperts.Config`，保留原有投影和激活配置 |
| `torchtitan_npu.override.common.token_dispatcher.asc_moonep` | 把 dispatcher 换成使用 CANN MoonEP Buffer 的 `AscMoonEPTokenDispatcher` |
| `expert_hidden_dim` | 专家 FFN 宽度，用于 Buffer 的权重视图/梯度区定型；`MoonEPRoutedExperts` 在构建 dispatcher 时从 `w13.out_features` 填入 |
| `absorb_router_scores` | 沿用 DeepEP 语义；MoonEP 不修改该开关 |
| `hidden_dim`、`num_max_tokens_per_rank`、`top_k` | 由 recipe（或 `TokenDispatcherTransform`）按模型宽度和 token budget 填写；`S`/`H`/`Hp`/`K`/`E`/`R` 一起决定 Buffer 形状 |

0.4.0 的 8 卡 BF16 recipe：

```bash
MODULE=torchtitan_npu_recipes.tests.models.deepseek_v4_1 \
CONFIG=deepseek_v4_1_flash_40layers_24experts_multimodal_bf16_moonep \
NGPU=8 bash scripts/run_train.sh
```

要验证 8 卡 BF16 分块编译，请将 `CONFIG` 改为
`deepseek_v4_1_flash_40layers_24experts_multimodal_bf16_moonep_compile`。
该配置使用 Inductor 编译 Transformer block，运行 10 步，其中前 2 步预热学习率。

这些 MoonEP recipe 都通过 `apply_transforms` 依次应用 `TokenDispatcherTransform` 和
`MoonEPExpertsTransform`，再分别对 dispatcher 和激活函数应用 override。
自定义 recipe 需同时选择 `MoonEPExpertsTransform` 和 `asc_moonep`。
`dispatcher_capacity` 根据每个 DP rank 的微批 token 数和并行配置计算 `num_max_tokens_per_rank`。
DeepSeek-V4.1 通过 `kwargs={"absorb_router_scores": True}` 保留 W2 投影前的路由分数加权。
MoonEP 要求 `expert_parallel_degree > 1`，不满足时 `init_buffer()` 会抛出 `ValueError`。

### 量化训练和通信精度

在使用上述两个 transform 和 `asc_moonep` 的 recipe 中，安装配套的
[TorchAO-NPU](../../experiments/torchao-npu/)，并在返回 `config` 前设置：

```python
quant = config.extension.quantization
quant.enable_quantized_training = True
quant.recipe = "all_block_fp8"
quant.all_to_all_quant_format = "mxfp8"
```

| 训练方式 | `all_to_all_quant_format` | dispatch 前向、combine 反向 | W13、W2 预取 |
| --- | --- | --- | --- |
| 普通 BF16 | `None` | BF16 | 普通 BF16 权重 |
| TorchAO 量化专家 | `None` | BF16 | 以 BF16 传输，接收端恢复计算用的量化包装 |
| `all_block_fp8` 或 `mix` | `"mxfp8"` | MXFP8 | Block FP8 数据和一份 scale |
| `all_mxfp8` | `"mxfp8"` | MXFP8 | 沿输入轴量化的 MXFP8 数据和 scale |

启用 MXFP8 通信时，两组投影需使用相同的 E4M3 激活量化配置，通信的 block size 为 32。combine 前向、dispatch
反向保持高精度，副本权重梯度以 BF16 归并。FSDP 预量化由 `enable_fsdp_prequantize`
单独控制，不能替代 MoonEP 通信开关。

要在 DeepSeek-V4.1 上对比两种通信格式，可沿用上面的 8 卡命令，按表替换 `CONFIG`。
两种配方均基于 `deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile`，

| 通信格式 | `CONFIG` |
| --- | --- |
| BF16 | `deepseek_v4_1_flash_40layers_24experts_multimodal_all_block_fp8_moonep_no_all_to_all_compile` |
| MXFP8 | `deepseek_v4_1_flash_40layers_24experts_multimodal_all_block_fp8_moonep_all_to_all_compile` |


## 架构

```text
TokenDispatcherTransform → DeepEPTokenDispatcher.Config
  → MoonEPExpertsTransform → MoonEPRoutedExperts.Config
  → asc_moonep override
  → AscMoonEPTokenDispatcher
      ├─ init_buffer()
      │    ├─ get_deepep_group(ep_mesh) → 专用 EP HCCL group
      │    └─ moonep.Buffer(S=..., H=..., Hp=..., K=..., E=..., num_ep_ranks=R,
      │                     group=..., weight_dtype=..., grad_dtype="bf16")
      │         （进程级单例；含 MoonEP context 与 ElasticBuffer）
      ├─ dispatch()
      │    ├─ moonep.plan(...) → vtopk / cu_seqlens / experts_to_copy
      │    ├─ prefetch_expert_weights(...) → staged_weights（2×本地专家行快照）
      │    └─ moonep.dispatch(...) → recv / recv_scores / dispatch handle
      ├─ MoonEPRoutedExperts（w13/w2 使用 functional_call 替换为 staged_weights）
      └─ combine() → moonep.combine(...)（MoonEP 自己的 combine）
```

0.4.0 的 `RoutedExperts` 保留融合的 gate/up 投影。MoonEP 将 `w13.weight` 和
`w2.weight` 作为两组权重传输。各层串行复用进程级 `Buffer`，每次调用单独保存
plan 和 dispatch handle。

## 组件清单

| 模块 | 职责 |
| --- | --- |
| `override/common/token_dispatcher.py` | `AscMoonEPTokenDispatcher`、`MoonEPDispatchState`、`asc_moonep` override、Buffer 进程级单例 |
| `ops/ascendc/moonep.py` | `torchtitan_npu::moonep_plan` / `moonep_dispatch` / `moonep_combine` / `moonep_prefetch_weight` / `moonep_reduce_grad`、`MoonEPBufferHandle`、`MoonEPPlanHandle`、`MoonEPDispatchHandle`、fake/meta 与反向。低精度通信还使用 `moonep_prefetch_weight_quantized`（预取 W13、W2 量化权重及 scale）、`moonep_dispatch_quantized`（前向分发 MXFP8 激活）和 `moonep_combine_backward_quantized`（反向分发 MXFP8 梯度） |
| `override/common/moonep.py` | `MoonEPExpertsTransform` 选择专家子类。`MoonEPRoutedExperts` 从 `w13` 提取权重维度，向 dispatcher 传递 W13/W2，并用 `functional_call` 执行副本计算 |
| `torchtitan_npu_recipes/tests/models/deepseek_v4_1.py` | 8 卡 24 专家 BF16 MoonEP recipe |

## 数据路径

### 1. plan

`moonep.plan(counts, ids, num_ranks, buffer)` 调用 `Buffer._plan`，在 Buffer 的 context 上执行
跨 rank 的每专家计数交换和贪心副本分配，返回：

- `vtopk`：与输入 top-k id 同 shape 的 int32 张量，值落在扩展空间 `[0, 2E)`；
- `cu_seqlens`：虚拟专家升序的接收区累计偏移，长度为 `2 × 本地专家数`；
- `experts_to_copy`：`[num_ranks, num_local_experts]` 的副本清单，`-1` 表示空槽。

算子内部把后端返回的视图 `reshape_as`/`clone` 成独立张量，避免 graph 持有的结果被后续调用
覆盖；同时把未克隆的原始 `MoonepPlan` 放进 `MoonEPPlanHandle`，供 `prefetch_weight` /
`reduce_grad` 使用（CANN `reduce_grad` 要求 `experts_to_copy` 必须是 `_plan` 返回的同一
view）。CANN `_plan` 每次调用分配独立 `gm_io`，`plan_ws_slots` 也按 plan 保留独立 `gm_ws`，
因此 handle 跨层保存不会与后续层覆盖。`Buffer._plan` 仍记录 `context.last_plan_shape` 与延迟
溢出检查；`MoonEPDispatchState` 保存三个 clone 结果、plan handle 以及本次分发状态。

### 2. prefetch_weight

`prefetch_expert_weights` 对 DTensor 调用 `to_local()`。算子从 `MoonEPPlanHandle`
取出原始 plan，将连续的本地权重传给 `Buffer.prefetch_weight`。设 `L` 为本地专家数、
`F` 为专家中间维度、`D` 为模型隐藏维度。

| 权重 | CANN 参数 | 本地形状 | 预取快照形状 |
| --- | --- | --- | --- |
| `w13.weight` | `local_gate_up_weight` | `[L, 2, F, D]` | `[2L, 2, F, D]` |
| `w2.weight` | `local_down_weight` | `[L, D, F]` | `[2L, D, F]` |

CANN 按专家展平每行。算子恢复各组的尾部维度并调用 `clone()`，防止下一层复用通信槽时
覆盖快照。前 `L` 行存放本地权重，后 `L` 行预留给副本。`functional_call` 直接使用两组
快照执行专家计算，保留 W13 的 gate/up 顺序。

`moonep_prefetch_weight_quantized` 按专家展平 E8M0 scale，以 `uint8` 保存原始字节，
只在 CANN 边界对齐至 32 字节并按 E8M0 解释。BlockMX 接收端从每个 32×32 块的共享指数
还原第二个量化轴的 scale。MXFP4 QAT 权重先转换为 Block FP8 再预取。`all_mxfp8` 的
输入梯度计算则将前向权重解码后沿另一轴量化，不等同于从原始权重独立量化。

### 3. dispatch 与专家计算

`AscMoonEPTokenDispatcher.dispatch` 用 plan 结果调用 `moonep.dispatch`，后者走
`Buffer.dispatch(..., plan=...)`（MoonEP 自己的传输，虚拟专家空间 `2E`）。返回：

- `recv`：按虚拟专家槽位排列的接收 token；
- `recv_scores`：每接收行的路由权重（float32）；
- dispatch handle：供 combine 与其反向复用。

`Buffer` 返回 `cu_seqlens`（累计偏移），dispatcher 直接把它交给配对的 grouped experts 作为
cumulative offsets，避免每层 counts/cumsum 往返；`MoonEPDispatchState` 保留 plan 三件套、handle 和
staged weights。

启用 MXFP8 通信时，`moonep_dispatch_quantized` 同时传输 E4M3 数据和 E8M0 scale。
接收端将它们包装为 `MXTensor`，由 W13 的分组矩阵乘直接消费。反向调用
`moonep_dispatch_backward`，将激活梯度和路由分数梯度传回发送端。

专家计算仍走现有 routed experts：`routed_scores_R` 在 `absorb_router_scores=True` 时于
SwiGLU 之后、W2 之前乘 score，否则由 combine 前加权。

### 4. combine

`AscMoonEPTokenDispatcher.combine` 在非 absorb 模式下先乘 `recv_scores`，再调用
`moonep.combine`；后者走 `Buffer._combine_cached`（显式 handle，纯 gather，不在传输层重复
加权）。BF16 反向通过 `Buffer._dispatch_cached` 把 combined 梯度按同一 handle 散回接收行。
MXFP8 反向使用 `moonep_combine_backward_quantized`，按保存的 plan 调用
`Buffer.dispatch(..., do_cpu_sync=False)`，将数据和 scale 一起裁剪到有效接收行数。
combine 同时保存 dispatch 返回的 `recv_scores`，仅从其 shape 恢复反向接收行数，不依赖重算的
专家中间结果，也不在 combine 内读取其数值。

### 5. reduce_grad

普通和量化预取的反向都调用 `moonep_reduce_grad`。算子将 W13 和 W2 的 BF16 梯度
分别复制到独立的连续存储，通过 `local_gate_up_grad` 和 `local_down_grad` 传给
`Buffer.reduce_grad`。CANN 按原始 plan 将副本梯度原位归并到对应的本地行。
算子将返回的前 `L` 行恢复为原始权重形状。某组没有本地梯度时，该 rank 以零梯度参与归并。

### 6. 激活重算

0.4.0 使用 `torch_remat` 与 recipe 的 `activation_remat` 策略（例如
`FullActivationRematConfig`），不使用 0.3.0 的 `SelectiveAC` save-op 编辑。MoonEP 的
plan/dispatch/combine 是带 autograd 的 custom op，遵循 recipe 的激活重算策略；重放会重新执行
跨 rank 通信，需要与 recipe 的重算策略一起评估。

## 通信域与容量

MoonEP 使用一个专用 EP HCCL group（`get_deepep_group(ep_mesh)`）。`Buffer` 的 MoonEP
context（私有 workspace/UbMem 连接）和其内部 ElasticBuffer 共用该 group；这是 CANN 新接口
的明确设计（token 传输与权重预取各自使用独立的内存区域，不共享 heap）。

- `Buffer` 构造时按 `(S, H, Hp, K, E, R, weight_dtype, grad_dtype, slots)` 精算 workspace；
  `weight_dtype` 由通信格式决定（BF16 或 E4M3），`grad_dtype=bf16`、`slots=1`，两组权重对应 W13 和 W2。
  首次预取后，Buffer 固定组数和每组行宽，后续各层须保持一致。
- workspace 是本 rank 私有的注册内存，不受 `HCCL_BUFFSIZE` / `hccl_buffer_size` 约束；
  容量不足由 `check_heap_capacity()` 在初始化阶段报错。
- `Buffer` 按进程级单例复用（`_moonep_buffer_cache`）：同一进程内的 `deepep_group`、
  device、`S`、`H`、`Hp`、`K`、`E` 必须一致。当前 Trainer/HSDP 的一进程一模型、
  一个 EP group 拓扑满足该条件；同进程多模型或多 EP mesh 不属于当前支持范围。
- `grad_dtype="bf16"` 与模型专家梯度一致；重构前 grad-slot view 也使用 `grad.dtype`
  （`grad_bytes_per_elem=4` 只用于 heap 预留），`Buffer.reduce_grad` 内部以 fp32 累加后写回。
- plan 约束：`E <= 1024`、`R <= 128`、`E % R == 0`，且 `2 * R * E * 4 <= 192 KiB`
  （dem/order 的 UB 预算）。
- 权重行宽 `W = H × Hp` 须为 64 的倍数（reduce 尾块约束）。

## 支持组合

| 组合 | 状态 | 说明 |
| --- | --- | --- |
| DP shard + EP（EP>1） | 支持 | DeepSeek-V4/V4.1 8 卡 recipe 可启用 `asc_moonep` |
| AC / activation remat | 支持 | 遵循 recipe 的 `activation_remat` 策略；重放会重复通信 |
| fused SwiGLU | 支持 | 与 MoonEP 是独立的 override，recipe 同时启用 |
| torch.compile | 支持 | ops 提供 fake/meta；dispatch 接收行数保持动态符号 |
| PP / TP | 不支持 | 当前没有 PP/TP 组合的验证路径 |
| 量化权重 / 量化通信 | 支持 | 量化专家可选择 BF16 或 MXFP8 通信，见[量化训练和通信精度](#量化训练和通信精度) |
| A3 | 不支持 | 仅 Ascend 950 支持 |

## 与其他特性的关系

| 特性 | 关系 |
| --- | --- |
| DeepEP | MoonEP 使用 CANN MoonEP Buffer 的 `dispatch/combine`（内部 ElasticBuffer），不再复用 DeepEP dispatcher 的 token 传输；见 [EP 通信域分离](ep_process_group.md) |
| EP 通信域分离 | Buffer 与 DeepEP 共用 `get_deepep_group()` 创建的专用 EP group；见 [EP 通信域分离](ep_process_group.md) |
| fused SwiGLU | 独立 override，需要和 `asc_moonep` 同时选择；见 [融合算子](fused_ops.md) |
| score absorption | 沿用 `absorb_router_scores`，两种模式均可运行 |
| 激活重算 | 遵循 0.4.0 recipe 的 `activation_remat` 策略，重放时重新执行 MoonEP 通信 |

## 限制

- 需要 Ascend 950 和提供 `cann_ops_transformer.ops.mc2.moonep.Buffer/MoonepPlan` 的
  `cann_ops_transformer`；接口按 CANN 9.3.0 适配，使用 `Buffer._plan`、`_combine_cached`、
  `_dispatch_cached` 等私有接口。缺少 `EPHandle` 或 `ops.mc2.moonep` 时在
  `AscMoonEPTokenDispatcher.__init__` 导入 `torchtitan_npu.ops.ascendc.moonep` 处失败。
- 同进程多配置不支持：`Buffer` 按进程级单例复用，要求 EP group、device、S/H/Hp/K/E
  一致；详见「通信域与容量」。
- 要求 `expert_parallel_degree > 1`。不支持 PP、TP。
- MXFP8 通信需配套的 TorchAO-NPU 和支持量化权重与 scale 预取的 CANN。当前 `GraphTrainer` 不接受 MXFP8 all-to-all。
- 权重传输只有一个可复用通信槽，下一层的预取会覆盖该槽；快照必须 clone。
- plan/dispatch/combine 重放会重复跨 rank 通信；使用 activation remat 时需评估通信开销。
