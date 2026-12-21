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
- **权重预取**：`moonep_prefetch_weight` 把本 rank 的 gate/up/down 权重和副本行写入 Buffer 的
  私有 window，返回 `2 × 本地专家数` 行的 BF16 快照；快照是独立存储，后续层可以复用同一个
  通信槽。
- **副本梯度归并**：预取算子的反向调用 `moonep_reduce_grad`，把副本行的梯度跨 rank 加回
  home 行，返回原始本地专家形状的权重梯度。
- **MoonEP 自有 token 传输**：dispatch/combine 走 `Buffer.dispatch` / `Buffer.combine`，
  使用 `plan.vtopk` 与虚拟专家空间 `2E`；不再把 `num_experts=2E` 塞进 DeepEP dispatcher。
- **score absorption 兼容**：保留 `absorb_router_scores` 开关，pre-W2 和 post-W2 两条路径
  都可用。

## 启用方式

MoonEP 由模型配置和 override 两处共同选择：

| 配置 | 作用 |
| --- | --- |
| `moe_comm_backend="deepep"` | 让模型工厂生成 `DeepEPTokenDispatcher.Config`；`asc_moonep` 只匹配这个目标 |
| `asc_moonep` override | 把 dispatcher 换成使用 CANN MoonEP Buffer 的 `AscMoonEPTokenDispatcher` |
| `expert_hidden_dim` | 专家 FFN 宽度，用于 Buffer 的权重视图/梯度区定型；模型工厂的 `make_routed_experts_config()` 会自动填入 `inner_experts.hidden_dim`，手工构造配置时必须提供 |
| `absorb_router_scores` | 沿用 DeepEP 语义；MoonEP 不修改该开关 |
| `hidden_dim`、`num_max_tokens_per_rank`、`top_k` | 由配置阶段的 `update_from_config()` 填写；`S`/`H`/`K`/`E`/`R` 一起决定 Buffer 形状 |

override 名称：

```text
torchtitan_npu.override.common.token_dispatcher.asc_moonep
```

MoonEP override 只负责替换 dispatcher；fused SwiGLU 由单独的 override 选择，脚本同时启用
两者，例如 `torchtitan_npu.override.common.swiglu_group.asc` 和
`torchtitan_npu.override.common.swiglu_group.asc_shared_experts`。

A5 MoonEP 入口在默认的 `AC_MODE=selective` 下会一并配置 SelectiveAC 的 save-op 编辑，
缓存规划结果并禁止激活重算重跑 token 通信：

```text
torchtitan_npu.override.common.activation_checkpoint.update_save_ops={"edits":"+torch.ops.torchtitan_npu.moonep_plan.default,+torch.ops.torchtitan_npu.moonep_dispatch.default,+torch.ops.torchtitan_npu.moonep_dispatch_quantized.default,+torch.ops.torchtitan_npu.moonep_combine.default"}
```

启动脚本：

```bash
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a5_moonep.sh
```

该脚本默认：

- `CONFIG=deepseek_v4_flash_43layers_16experts_deepep`；
- `CLI_OVERRIDES` 包含 `asc_moonep`、fused RoPE/SwiGLU/compressor override；
- `AC_MODE=selective`，并自动追加上面的 plan/dispatch/combine save-op 编辑。

`USE_GOLDEN=1` 时脚本回到非 deepep recipe，且不启用上述 override，MoonEP 不生效。


MoonEP 要求 `expert_parallel_degree > 1`，不满足时 `init_buffer()` 会抛出 `ValueError`。
专家权重传输支持 BF16 快照，也支持传 E4M3 MXFP8 或 BlockMX 量化后权重。
MoonEP 低精通信还需单独安装仓内的 `experiments/torchao-npu` 包。在上述 MoonEP 配置下，用以下参数启用 MXFP8 token 通信和量化专家权重传输。示例选择 BlockMX 权重：

```bash
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a5_moonep.sh \
    --extension.quantization.enable-quantized-training \
    --extension.quantization.recipe=all_block_fp8 \
    --extension.quantization.all-to-all-quant-format mxfp8
```

不启用 `all-to-all-quant-format` 时，已包装的专家权重以 BF16 快照搬运。启用时，对于如上命令，权重按照Block MX量化后传输，激活则通过mxfp8量化后传输。

## 架构

```text
model config (moe_comm_backend="deepep")
  → DeepEPTokenDispatcher.Config（expert_hidden_dim 由 make_routed_experts_config 填入）
  → asc_moonep override
  → AscMoonEPTokenDispatcher
      ├─ init_buffer()
      │    ├─ get_deepep_group(ep_mesh) → 专用 EP HCCL group
      │    └─ moonep.Buffer(S=..., H=..., Hp=..., K=..., E=..., num_ep_ranks=R,
      │                     group=..., weight_dtype=self._weight_dtype, grad_dtype="bf16")
      │         （按 weight_dtype 缓存；含 MoonEP context 与 ElasticBuffer）
      ├─ dispatch()
      │    ├─ moonep.plan(...) → vtopk / cu_seqlens / experts_to_copy / plan handle
      │    ├─ prefetch_expert_weights(...) → staged_weights（2×本地专家行快照）
      │    └─ moonep.dispatch(...) → recv / recv_scores / dispatch handle
      ├─ routed experts（functional_call 使用 staged_weights）
      └─ combine() → moonep.combine(...)（MoonEP 自己的 combine）
```

同一 `weight_dtype` 的层共享一个 `Buffer`（单飞行使用，与旧实现共享 ElasticBuffer 的方式一致；
进程级缓存的配置约束见「通信域与容量」）。plan 和 dispatch handle 随每次调用携带，不放在
共享对象上。

## 组件清单

| 模块 | 职责 |
| --- | --- |
| `override/common/token_dispatcher.py` | `AscMoonEPTokenDispatcher`、`MoonEPDispatchState`、`asc_moonep` override、按 `weight_dtype` 分键的 Buffer 进程级缓存 |
| `ops/ascendc/moonep.py` | `torchtitan_npu::moonep_plan` / `moonep_dispatch` / `moonep_dispatch_quantized` / `moonep_combine` / `moonep_combine_backward_quantized` / `moonep_prefetch_weight` / `moonep_prefetch_weight_quantized` / `moonep_reduce_grad`、`MoonEPBufferHandle`、`MoonEPDispatchHandle`、fake/meta 与反向 |
| `extensions/adaptor/torchao/moonep_token_dispatcher.py` | TorchAO MXFP8 token dispatch/combine 与 MoonEP dispatcher 适配 |
| `extensions/adaptor/torchao/moonep_weights.py` | BF16、MXFP8 和 BlockMX 专家权重预取、快照封装与梯度归并 |
| `patches/torchtitan/models/common/moe.py` | 给 dispatcher 传专家权重；有 `staged_weights` 时用 `functional_call` 替换 W1/W3/W2；填充 `expert_hidden_dim` |
| `patches/torchtitan/models/common/token_dispatcher.py` | DeepEP dispatcher 配置增加 `expert_hidden_dim` 字段 |
| `override/common/activation_checkpoint.py` | `update_save_ops`，用于把 plan/dispatch/combine 加入 SelectiveAC 保存集合 |
| `examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a5_moonep.sh` | A5 MoonEP 入口 |
| `tests/unit_tests/ops/ascendc/test_moonep_fake.py` | custom-op schema、fake/meta、autograd 接线与 save-op 契约 |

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
view）。CANN `_plan` 每次调用分配独立 `gm_io`，`plan_ws_slots` 也按 plan 保留独立
`gm_ws`，因此 handle 跨层保存不会与后续层覆盖。`Buffer._plan` 仍记录
`context.last_plan_shape` 与延迟溢出检查；`MoonEPDispatchState` 保存三个 clone 结果、
plan handle 以及本次分发状态。

### 2. prefetch_weight

`prefetch_expert_weights` 把 `w1_EFD`、`w3_EFD`、`w2_EDF`（DTensor 先 `to_local()`）和
`plan_handle` 交给 `moonep_prefetch_weight`；算子从 handle 取原始 plan，调用
`Buffer.prefetch_weight`：

- Buffer 按 3 个权重组、1 个可复用通信槽维护 window；
- home rank 把副本行写入目标 rank 的预取槽；
- 返回 3 个 `2 × num_local_experts` 行的 BF16 快照，前半是本地行，后半是副本行；
- 在算子边界内完成 `clone`，使快照不随通信槽被下一层覆盖。

快照通过 `functional_call` 替换 routed experts 的 `w1_EFD`/`w3_EFD`/`w2_EDF`，使 grouped
experts 按虚拟专家 id 和 `2 × 本地专家数` 的权重布局计算。

### 3. dispatch 与专家计算

`AscMoonEPTokenDispatcher.dispatch` 用 plan 结果调用 `moonep.dispatch`，后者走
`Buffer.dispatch(..., plan=...)`（MoonEP 自己的传输，虚拟专家空间 `2E`）。返回：

- `recv`：按虚拟专家槽位排列的接收 token；
- `recv_scores`：每接收行的路由权重（float32）；
- dispatch handle：供 combine 与其反向复用。

`Buffer` 返回 `cu_seqlens`（累计偏移），dispatcher 用 `counts_from_cu_seqlens()` 还原
每虚拟专家计数后交给 grouped experts；`MoonEPDispatchState` 保留 plan 三件套、handle 和
staged weights。

专家计算仍走现有 routed experts：`routed_scores_R` 在 `absorb_router_scores=True` 时于
SwiGLU 之后、W2 之前乘 score，否则由 combine 前加权。

### 4. combine

`AscMoonEPTokenDispatcher.combine` 在非 absorb 模式下先乘 `recv_scores`，再调用
`moonep.combine`；后者走 `Buffer._combine_cached`（显式 handle，纯 gather，不在传输层重复
加权）。反向通过 `Buffer._dispatch_cached` 把 combined 梯度按同一 handle 散回接收行。

### 5. reduce_grad

`moonep_prefetch_weight` 的反向调用 `moonep_reduce_grad`。算子把三组
`[2 × num_local_experts, ...]` 梯度交给 `Buffer.reduce_grad`，由 CANN 把副本行梯度跨 rank
归并回 home 行；算子先把输入 clone 成独立连续副本，避免通信算子原位改写 autograd 持有的
梯度张量。

### 6. 激活检查点

`moonep_prefetch_weight` 的返回值是独立快照，因此反向可以在任意时刻重建；`moonep_plan`
和 MoonEP dispatch/combine 都包含跨 rank 通信，重放会重复通信。A5 脚本在 SelectiveAC 下把
`moonep_plan`、`moonep_dispatch`、`moonep_dispatch_quantized`、`moonep_combine` 加入保存集合：缓存规划结果与 token
传输输出，让预取权重在重算时重建。

## 通信域与容量

MoonEP 使用一个专用 EP HCCL group（`get_deepep_group(ep_mesh)`）。`Buffer` 的 MoonEP
context（私有 workspace/UbMem 连接）和其内部 ElasticBuffer 共用该 group；这是 CANN 新接口
的明确设计（token 传输与权重预取各自使用独立的内存区域，不共享 heap）。

- `Buffer` 构造时按 `(S, H, Hp, K, E, R, weight_dtype, grad_dtype, slots)` 精算 workspace；
  BF16 路径使用 `weight_dtype=torch.bfloat16`，量化路径使用
  `weight_dtype=torch.float8_e4m3fn`，两者的 Buffer 按 dtype 分开缓存；
  `grad_dtype=bf16`、`slots=1`，3 个权重组对应 gate/up/down。
- workspace 是本 rank 私有的注册内存，不受 `HCCL_BUFFSIZE` / `hccl_buffer_size` 约束；
  容量不足由 `check_heap_capacity()` 在初始化阶段报错。
- `Buffer` 按进程级单例复用（`_moonep_buffer_cache`），并按 `weight_dtype` 分键；
  同一 dtype 的缓存要求进程内 `deepep_group`、device、`S`、`H`、`Hp`、`K`、`E` 一致。
  当前 Trainer/HSDP 的一进程一模型、一个 EP group 拓扑满足该条件；同进程多模型或多 EP mesh
  不属于当前支持范围。
- `grad_dtype="bf16"` 与模型专家梯度一致；重构前 grad-slot view 也使用 `grad.dtype`
  （`grad_bytes_per_elem=4` 只用于 heap 预留），`Buffer.reduce_grad` 内部以 fp32 累加后写回。
- plan 约束：`E <= 1024`、`R <= 128`、`E % R == 0`，且 `2 * R * E * 4 <= 192 KiB`
  （dem/order 的 UB 预算）。
- 权重行宽 `W = H × Hp` 须为 64 的倍数（reduce 尾块约束）。

## 支持组合

| 组合 | 状态 | 说明 |
| --- | --- | --- |
| DP shard + EP（EP>1） | 支持 | DeepSeek V4/V4.1 可使能 asc_moonep |
| AC none / full / selective | 支持 | 集成套件三种 policy；selective 由脚本缓存 plan/dispatch/combine |
| fused SwiGLU | 支持 | 与 MoonEP 是独立的 override，脚本同时启用 |
| torch.compile | 支持 | ops 提供 fake/meta；dispatch 接收行数保持动态符号，集成 case 覆盖 `aot_eager` 配置 |
| PP / TP | 不支持 | 当前没有 PP/TP 组合的验证路径 |
| 量化权重 | 支持 | 支持 MX/BlockMX 格式量化 |
| A3 | 不支持 | 仅 Ascend 950 支持 |

## 与其他特性的关系

| 特性 | 关系 |
| --- | --- |
| DeepEP | MoonEP 使用 CANN MoonEP Buffer 的 `dispatch/combine`（内部 ElasticBuffer），不再复用 DeepEP dispatcher 的 token 传输；见 [DeepEP](deepep.md) |
| EP 通信域分离 | Buffer 与 DeepEP 共用 `get_deepep_group()` 创建的专用 EP group；见 [EP 通信域分离](ep_process_group.md) |
| fused SwiGLU | 独立 override，需要和 `asc_moonep` 同时选择；见 [融合算子](fused_ops.md) |
| score absorption | 沿用 `absorb_router_scores`，两种模式均可运行 |
| 激活检查点 | SelectiveAC 缓存 plan 与 MoonEP dispatch/combine；预取快照支持重算 |
| 低精度训练 | 支持token和专家权重量化传输 |

## 限制

- 需要 Ascend 950 和提供 `cann_ops_transformer.ops.mc2.moonep.Buffer/MoonepPlan` 的
  `cann_ops_transformer`；接口按 CANN 9.3.0 适配，使用 `Buffer._plan`、`_handle_fwd`、
  `_combine_cached`、`_dispatch_cached` 等私有接口。缺少 `EPHandle` 或 `ops.mc2.moonep`
  时在 `AscMoonEPTokenDispatcher.__init__` 导入 `torchtitan_npu.ops.ascendc.moonep` 处失败。
- 同进程多配置不支持：`Buffer` 按进程级单例复用，要求 EP group、device、S/H/Hp/K/E
  一致；详见「通信域与容量」。
- 要求 `moe_comm_backend="deepep"` 且 `expert_parallel_degree > 1`。不支持 PP、TP。
- 权重传输只有一个可复用通信槽，下一层的预取会覆盖该槽；快照必须 clone。
- plan/dispatch/combine 重放会重复跨 rank 通信；SelectiveAC 下须按脚本把三个算子加入
  保存集合。
