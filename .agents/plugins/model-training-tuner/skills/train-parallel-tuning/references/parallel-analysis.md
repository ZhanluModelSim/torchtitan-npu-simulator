# 训练并行策略分析

输入为有效配置、模型清单、设备/节点/拓扑、真实 batch/sequence、峰值与通信 profile。本阶段只分析方案，选定后按 [并行实施](parallel-implementation.md)接入；具体支持的并行维度、通信后端与重叠能力均以目标分支代码与 [仓库能力](../../../references/repository-capabilities.md)为准，不预设固定分支版本。

## 1. 核实当前布局与分支能力

先在目标分支搜索当前模型的并行约束、FSDP/EP/CP 入口及可用的通信重叠与分桶能力，避免提出当前实现不支持的维度组合：

```bash
rg -n 'parallel_dims|ParallelismConfig|NotImplementedError|disable_expert_replication|reshard_after_forward|keep_unsharded_across_ga|reshard_after_backward' torchtitan_npu/config torchtitan_npu/models torchtitan_npu/override torchtitan_npu/extensions
rg -n 'token_dispatcher|deepep|moonep|mega_moe|auto_overlap|ep_overlap|bucket_configs|prefetch|all_to_all_quant|prequantize' torchtitan_npu/override torchtitan_npu/extensions docs/feature_guides
```

从 `parallel_dims`、device mesh、rank group、DTensor placements 与实际参数/梯度分片核对当前 DP/FSDP/EP/CP/TP/PP。world size 因子关系按当前代码校验，EP/FSDP 可能共享或分解维度，不照搬简单相乘公式。

核对 global batch、MBS、GA、DP 实际数据分组与 loss 归约。参数 Owned/Shard/Replicate、expert placement 和 compute/storage layout 都记录，不只看启动 flag。

## 2. 估算资源与通信

- 参数、梯度、optimizer state：按实际 dtype、分片和驻留策略估算，不能全部按同一元素字节数；稳态显存峰值必须以 **Step ≥ 2（AdamW 等优化器懒分配 FP32 `m/v` 状态完成后）叠加真实非均匀路由尖峰** 为准，禁止用 Step 1 显存外推不 OOM。
- 激活、重算和 workspace：使用实际峰值，注明 sequence、tokens/expert 与并发上界。
- FSDP：all-gather/reduce-scatter、reshard、prefetch、recompute 期间的参数使用，以及 `GA > 1` 场景下是否每微批重复触发归约与重切。
- EP：dispatch/combine、专家数、真实 token 分布、capacity/drop 语义、空 expert、split D2H 同步和 topology。
- CP/TP/PP：attention/activation 通信、动态 metadata、reduce 顺序、pipeline bubble 和微批次。

用于比较的预测需注明未知 workspace 和 overlap；不把总传输字节直接当暴露时间。

在给出候选方案前，先按 collective 类型（`all_to_all` / `all_gather` / `reduce_scatter` / `all_reduce` / `p2p`）形成逐类通信账单：列出 group size、logical payload、调用次数、累计耗时、与计算的重叠率（`overlap%`）、实际裸露耗时（`exposed_ms`）及源码调用栈。可用 `latency + bytes / effective_bandwidth` 估算单次诊断成本，但要注明带宽/延迟来源、collective 算法与消息条件；不拿链路峰值作已达到带宽，也不跨 collective 混用 bus bandwidth 定义。每个候选都须直接锚定账单中的具体裸露项，写明预期减少哪类调用次数或拉升多少掩盖率。

overlap 的收益上界由能与独立计算重叠的暴露区间决定，还要扣除新增同步、copy 和峰值引起的代价。等步长的同步训练中各 rank 总 step 可能相近，仍须比较入通信前的计算到达时刻，不能据总 step 相近否定 straggler。

NPU 的具体判定按 [通信等待与 MoE 诊断](npu-communication.md)：先还原同一通信实例与 rank 映射，再关联晚到的计算链；传输异常需有匹配消息/链路对照。对 overlap 增大而 GEMM 与通信同时变慢的情况，先验证资源争抢；不直接增加通信并发。

分析 optimizer 通信时，读取实际 runtime plan 的类型与执行顺序，并查预取停止条件。逻辑桶合并可能减少 plan 数，但本地桶穿插在通信桶之间仍可能中断双缓冲预取。记录每种 plan 的数量、连续区间与边界，再提出聚合或重排方案；配置中的 bucket 数不能代替这些证据。

## 3. 路径 A（同布局通信与重叠）与路径 B（并行切分调整）

先区分**路径 A：同布局通信/重叠优化**与**路径 B：并行维度调整**。默认优先路径 A，直接对着逐类通信账单里最大的裸露项选手段；只有现有并行维度本身造成显存受限、跨节点通信放大或单轴失衡无法靠重叠掩盖时，才升级路径 B。MoE 的 EP/FSDP 是候选启发式，dense 不强制 EP。

### 路径 A：同布局消除冗余通信与拉升重叠率

按当前分支 `rg` 确认能力边界后，对照暴露通信特征选择候选：

| 逐类拆账中的暴露特征 | 优先评估的同布局手段 | 作用机制与必须核对的边界 |
| --- | --- | --- |
| `all_to_all` 掩盖率极低，且存在逐层 split D2H 同步（如 `.tolist()`） | 按分支能力择一评估：① 去同步 EP 后端（如 `DeepEP` / CANN `ElasticBuffer`）；② 目标分支经 `rg` 核实支持的 EP 融合算子或通信后端（如 MoonEP 或支持分支的 MegaMoE 等，以实查源码为准）；③ 图级或双流 EP 重叠（`ep_overlap` / `auto_overlap`） | 消除阻塞 D2H 同步或将 EP 通信与独立计算流水重叠；**注意互斥关系**：`DeepEP` 与 `compile.ep_overlap` / `npu_auto_overlap` 互斥（启用 `DeepEP` 时 guard 会自动关闭 `ep_overlap` 并回退 `auto_overlap`，重叠由融合 kernel 内部完成）；同时核对专用 EP 通信域、最大单卡 token 容量、共享专家结构与编译限制，不把仅融合本地 permute/unpermute 的 dispatcher 误判为通信重叠 |
| `GA > 1` 时 `reduce_scatter` / `all_gather` 随微批成倍重复 | GA 跨微批保持未分片或延迟梯度归约（如本仓 `fsdp_keep_unsharded_across_ga`、上游 TorchTitan 的延迟归约开关，或 FSDP2 原生 `set_requires_gradient_sync` + `set_reshard_after_backward`），必要时配合 `reshard_after_forward` | 仅在最后微批执行梯度归约与重切，理论上把微批间 RS 与 AG 降为 `1/GA`；核对完整梯度驻留显存增量、chunked loss 边界与图捕获兼容 |
| 计算占比高但 FSDP `all_gather`/`reduce_scatter` 掩盖率偏低（如 `< 50%`） | 排查显式 `forward_prefetch`/`backward_prefetch`、EP 内 D2H 同步打断预取、AC 包裹粒度及 `reorder_for_peak_memory` 提前 RS wait | 恢复计算对通信的掩盖；核对预取窗口对显存峰值与访存争抢的影响 |
| 零重叠同步小 `all_reduce` 高频触发（如逐层 load-balance 计数/指标） | 异步化（`async_op` 与后继计算重叠）、跨层聚合或移出关键路径 | 消除逐层硬屏障并抑制卡间到达偏斜放大；保持梯度、路由与 loss 语义等价，不得静默删改算法定义 |
| 大消息传输慢或带宽受限（已排除等待偏斜） | 低精度通信（如 FP8/MXFP8 all-to-all、FSDP 预量化）、通信桶合并/重排与拓扑映射 | 直接压缩传输字节或降低小 collective 启动开销；核对分片对齐（如 64B/block）、双缓冲预取中断与精度门槛 |

### 路径 B：并行切分维度权衡

确需调整并行切分时，先核对目标模型在当前分支的维度约束（互斥、整除、多模态/编译限制），再按瓶颈做维度权衡：

| 主要瓶颈 | 可评估的切分方向 | 收益与代价权衡 | 必须联动核对的约束 |
| --- | --- | --- | --- |
| 长序列激活或 attention 显存/算力受限 | 启用或调整 `CP`（及支持的序列负载均衡布局） | 降低单卡激活显存与长序列 attention 耗时；增加 ring/all-to-all attention 通信 | 目标模型是否允许 `CP` 与 `EP`/`TP`/多模态同开；`dp_shard × cp` 折叠切分对量化分片对齐的影响 |
| MoE 专家权重显存高或冗余复制 | 调整 `EP` 与专家分片/去复制策略（如 `EFSDP`） | 降低单卡专家参数与 optimizer 状态占用；改变 all-to-all 域大小与负载偏斜敏感度 | 专家数/路由表整除 `EP`；`EFSDP=1` 时注意 FSDP 预量化无通信收益反增峰值 |
| FSDP 参数 all-gather 跨机暴露或峰值过高 | 权衡 HSDP（`dp_replicate × dp_shard`）、`reshard_after_forward` 与 wrap 粒度 | 收窄 all-gather 通信域或减少重复聚散；可能增加参数驻留显存或跨 replica 梯度归约 | 有效 DP 样本分组、loss 归约与单卡显存峰值红线（`≤ 90%`） |
| 单卡层内权重/激活宽度超限或跨机扩展受限 | 评估 `TP` 或 `PP`（含微批 schedule） | 分摊层内或层间显存；引入层内同步通信或 pipeline bubble | 先确认目标模型 `parallelize.py` 是否原生支持 `TP`/`PP` 及编译/量化组合 |

对少数可行方案列 mesh、预期内存、暴露通信机制、checkpoint 兼容、编译/量化/AC 冲突与成本。若卡数或维度变化影响量化 scale packing、计算 layout 或样本分组，单列重新验证要求。

## 4. 交付实施方案

在 `plans/<ID>.md` 与 `attempts/<ID>/parallel-plan.md` 中写明选定方案的代码位置、初始化/通信组、参数与梯度 placement、有效 batch 公式、checkpoint load/save、optimizer compute/storage layout、动态输入和各 rank 验证。

固定数据和更新语义；禁止为适配增加强制均衡、丢 token、变更辅助 loss 或 optimizer。布局变更常改变输入分组，当前通用 batch hash 不支持时先补专用等价性验证，不能忽略 hash 放行。

当前 CLI 自动执行仅单节点；多节点方案可分析，实施自动运行能力不足时 deferred，不用单节点测量宣称多节点通过。
