---
name: train-parallel-tuning
description: 根据未掩盖通信、rank 到达偏斜、负载不均与显存峰值证据，分析并实施训练的 FSDP/EP/CP/TP/PP 并行切分、通信桶、prefetch 与计算通信重叠优化，核对拓扑、跨 rank 梯度、动态输入、峰值显存及 checkpoint 恢复语义。用户提到 FSDP、EP、CP、TP、PP、device mesh、HCCL、collective wait、通信暴露、通信桶、prefetch、overlap、MoE 负载不均/dispatch/combine，或并行布局与通信调优时使用。
---

# 训练并行与通信优化

本技能经 `.agents/skills/train-parallel-tuning` 符号链接发布；文中的相对链接以本文件在 `.agents/plugins/model-training-tuner/skills/train-parallel-tuning/` 下的真实位置为基准。

## 进入条件与分流

输入为实际模型与有效配置、设备/节点拓扑、通信 profile 和当前优化方案。本技能覆盖**同布局下的通信与重叠优化**与**并行切分策略调整**两条路径，默认优先前者：先区分「rank 迟到导致的等待」「真实传输慢」「小 collective 启动开销」与「overlap 争抢」，在不改变并行维度的前提下消除暴露通信；仅当现有切分本身导致显存受限、跨节点通信放大或单轴负载失衡无法靠重叠掩盖时，再升级调整并行维度。

- **仅分析**：完成第 1、2 步，交付关键路径通信等待链、布局与资源估算、候选方案（明确属于同布局通信优化还是切分调整）及其前提与风险后停止，保持训练代码只读。
- **完整调优**：按第 3、4 步实施单项改动，验证跨 rank 语义、动态输入、精度与无 profiler 收益，并重采匹配 profile 复查，保留或回退交由主流程判定。
- **多 Agent**：通信实例回溯、并行布局估算与独立验收可分路调查，结果按[多 Agent 调度](../train-performance-tuning-workflow/references/agent-orchestration.md)汇总；同一组设备上的训练、采集与 HCCL 微基准串行。
- **多节点受限**：当前 CLI 自动执行仅支持单节点；多节点并行方案可完成分析并写入 `plans/<ID>.md`，自动实施能力不足时标为 `deferred`，不以单节点结果外推多节点收益。

## 参考加载时机

正文在首次用到某份参考时给出链接；标注「按需」的参考只在满足条件时读取。

| 参考 | 读取时机 |
| --- | --- |
| [仓库能力](../../references/repository-capabilities.md) | 第 1、2 步核对当前分支的并行、通信与执行入口边界 |
| [NPU 诊断入口](../../references/npu-training-diagnosis.md) | 第 1 步核对测量环境与通信采集条件 |
| [NPU 通信与 MoE 诊断](references/npu-communication.md) | 第 1 步关联通信等待、传输、overlap 争抢与 MoE 负载，始终读取 |
| [并行分析](references/parallel-analysis.md) | 第 2 步发现当前分支能力、核实 mesh/placement、权衡切分与通信并形成方案，始终读取 |
| [并行实施](references/parallel-implementation.md) | 第 3 步实施通信组、分片、overlap 与保存恢复，实施时读取 |
| [PR 经验卡](../../references/pr-experience.md) | 第 2 步形成候选后，查阅“通信重叠”“并行布局”方向的条目 |
| [msprof-analyze](../train-profile-analysis/references/msprof-analyze.md) | 按需：采集和解读多 rank HCCL 集群通信分析 |
| [测量与精度](../../references/measurement-precision.md) | 第 3、4 步确定 20 步测量窗口、精度对比与重复次数 |
| [验收与报告](../train-performance-tuning-workflow/references/validation-report.md) | 第 4 步执行三项保留判定（吞吐、峰值显存、精度与语义） |
| `train-debugging`（运行故障诊断 / 精度诊断） | 按需：出现跨 rank 挂起、HCCL 超时、精度漂移或运行失败时按该技能排查（若尚未合入当前仓库，先按本技能排障项与仓内 [numerics-debugging](../../../../skills/numerics-debugging/SKILL.md) 定位） |

## 1. 从通信证据定界瓶颈

按 [NPU 诊断入口](../../references/npu-training-diagnosis.md)核对测量与采集环境，先按 collective 类型（`all_to_all` / `all_gather` / `reduce_scatter` / `all_reduce` / `p2p`）拆出各自的**调用次数、累计耗时、计算掩盖率（overlap%）与实际裸露耗时（exposed_ms）**并溯源到源码调用点，再按证据定界优先方向，禁止只看通信总量拍脑袋或停留在单一表层开关：

| 证据 | 优先分析 | 不足时补什么 |
| --- | --- | --- |
| collective wait 高，rank 到达时间不同 | 拆晚到卡的 `Free` 气泡（Host 下发碎片 vs D2H 同步 vs 计算/路由偏斜） | 同一 step 各 rank 的计算完成、入通信时刻与 gap 分布 |
| `all_to_all` 掩盖率极低或伴随逐层 D2H 同步 | 按分支能力择一评估去同步 EP 后端（如 DeepEP）、目标分支经 `rg` 核实支持的 EP 融合算子/后端，或图级 EP 重叠（与 DeepEP 互斥） | dispatch/combine 阻塞拷贝点、路由分布、互斥边界与重叠调度条件 |
| `GA > 1` 重复聚散、FSDP 掩盖率偏低或峰值受限 | GA 跨微批保持未分片或延迟归约（如 `fsdp_keep_unsharded_across_ga` 或 FSDP2 `set_requires_gradient_sync`/`set_reshard_after_backward`）、`reshard`、显式 prefetch 与 AC 边界 | 各微批 AG/RS 次数、参数生命周期与预取打断点 |
| 零重叠小 `all_reduce` 或小 collective 频发 | 同步小通信异步化/跨层聚合、通信桶与预取计划 | 调用栈、次数、就绪时间、语义等价性与 buffer 预算 |
| 大消息传输慢，同类链路带宽异常 | rank 映射、拓扑、通信路径与低精度通信压缩 | 消息大小、链路类型、带宽及设备占用 |
| PP bubble 或 CP/TP 负载失衡 | schedule、微批与分片切分 | stage 关键路径、mask/loss 归约和显存峰值 |

若逐类拆账显示未掩盖通信占比显著（如 `≥ 5%` 或主力 collective 掩盖率极低），必须沿裸露占比最高的 1–2 类 collective 逐项落实优化动作，不因计算占比更高就草率判定通信上限很窄；仅当可优化暴露通信经拆账确认确属次要瓶颈时，给出通信上界并建议主流程优先转交算子或图编译技能。

NPU 通信分析优先按 [msprof-analyze](../train-profile-analysis/references/msprof-analyze.md)采集和解读，再按 [NPU 通信与 MoE 诊断](references/npu-communication.md)关联同一 collective 实例的到达、等待、传输与前序计算。检查采集级别（Level0/Level1）、Ascend 950 CCU 等能力限制以及少 rank 在线解析触发 HCCL 超时的风险；扩大 overlap 前先验证是否引入共享 HBM/片上资源争抢，MoE 按真实 token 分布下钻到 expert/rank。

## 2. 分析并行布局、通信与显存

按 [仓库能力](../../references/repository-capabilities.md)与 [并行分析](references/parallel-analysis.md)先在当前分支核对可用能力与硬约束，再核实实际 `parallel_dims`、device mesh、rank group、参数与梯度 placement、有效 global batch 和 loss 归约。按实际 dtype、分片、状态驻留与峰值估算显存和通信；EP 与 FSDP 的维度关系按当前代码核对，不套简单相乘公式。

- **先通信后切分、按裸露大头选方案**：优先按[并行分析](references/parallel-analysis.md)第 3 节路径 A 在现有 mesh 内消除冗余通信、打掉 D2H 同步并拉升掩盖率（如 GA 延迟归约、去同步 EP 后端/通算融合、FSDP 预取修复、计算通信重叠、小通信聚合与通信压缩），避免把仅替换本地重排的算子误当成通信重叠方案；只有现有并行维度本身导致显存受限、跨机通信放大或单轴失衡无法通过重叠掩盖时，才升级路径 B 调整并行维度。首轮只改变一个可解释因素，并先明确各 rank 的 mesh/placement、样本分组等价性与 checkpoint 兼容方案。
- **核对历史经验**：形成候选后查阅 [PR 经验卡](../../references/pr-experience.md)中“通信重叠”和“并行布局”方向的条目，把其中的“限制与边界”和“应避免”写入前置检查与回退条件，避开已知问题（如 bucket 重排影响双缓冲预取、重排后破坏编译/量化约束等）。
- **明确方案与证伪条件**：在 `plans/<ID>.md` 写明关键路径证据、预期缩短的通信/等待区间、证伪条件、修改位置、编译/量化/重计算限制、精度要求与回退办法；实际尝试前在 `attempts/<ID>/parallel-plan.md` 记录原/候选对照（rank→mesh/group、参数/梯度/状态 placement、有效 DP 组、估算与实测 bytes/峰值、collective 顺序与 checkpoint 方案；只调桶或预取时同样记录原/候选计划，不能只写参数值）。

## 3. 实施并逐层验证

按 [并行实施](references/parallel-implementation.md)接入通信组、分片、配置与保存恢复。记录各 rank 的实际布局及 collective 执行顺序；配置中的 constructor bucket 数不能代替实际 communication plan 或 collective 调用次数。

按阶梯推进验证：

1. **群组、placement 与单次更新**：验证各 rank 的 world/group、参数与梯度 shape/placement 及一次完整 fwd/bwd/update，确认实际切分与通信计划生效。
2. **动态输入与并发安全**：验证真实不均匀路由、空 expert/分片、连续不同 batch、动态 metadata 及 overlap 的 buffer/event/stream 生命周期。保持有效 global batch、每次更新的样本集合、loss 归一化与 optimizer 算法不变；布局变动引起跨输入分组变化时，补齐专用样本等价性验证，不能忽略输入指纹差异。
3. **精度验证**：按 [测量与精度](../../references/measurement-precision.md#精度验证)验证完整未截断 `loss`/`grad_norm`（必要时核对激活、梯度与参数更新），单 collective 微基准只用于定位，不替代整网训练。
4. **保存与恢复**：覆盖参数、optimizer、scheduler、RNG 和 sampler 的保存与恢复验证；尚未覆盖时明确标为 `UNVERIFIED`。

## 4. 测量、复查与保留判定

关闭 profiler 按主流程阶段次数执行整网训练，运行 `compare` 并按 [单项保留判定](../train-performance-tuning-workflow/references/validation-report.md#2-单项保留判定)核对三项条件（相对 reference 稳态吞吐提升 `≥ 1%` 且通过噪声筛查、全卡设备侧 `npu-smi` 峰值占比 `≤ 90%`、精度与训练语义通过）。

| 观察 | 处理 |
| --- | --- |
| 跨 rank 挂起或 HCCL 超时 | 立即定位最早异常 rank、collective 序号与形状，再查 buffer/event；禁止通过调大 timeout 掩盖 |
| 精度漂移或运行失败 | 停止性能测量，回退并按 `train-debugging` 技能排查（若尚未合入当前仓库，先按仓内 [numerics-debugging](../../../../skills/numerics-debugging/SKILL.md) 与通信排障项定位） |
| 通信累计时间下降，但 step 不变或峰值超限 | 拆暴露关键路径与资源争抢，桶更大但延后 ready time 或阻断 overlap 时回退 |
| mesh 更优但无法证明样本/更新等价 | 保持 `deferred`，不绕过输入与更新语义校验 |
| 性能与精度通过但 resume 未覆盖 | 仅报告已验证范围，resume 标 `UNVERIFIED` |

候选保留后，重新采集匹配新布局或新通信策略的 profiling，核对目标暴露区间是否缩短、是否出现新的 straggler 或显存/计算瓶颈。与图编译、低精度或重计算组合时重新验证分片对齐、scale packing 与 overlap 生命周期。

## 交付

按 [交付件与存储约定](../train-performance-tuning-workflow/references/deliverables.md)保存本专项的记录：

- `analysis/parallel-topology.md`：当前 mesh/group 映射、关键路径暴露通信实例、等待链与 MoE 负载分布证据。
- `plans/<ID>.md`：逐项优化方案，写明改动机制、预期缩短区间、证伪条件、前置约束与回退办法。
- `attempts/<ID>/`：`parallel-plan.md`（原/候选布局、placement、collective 顺序、字节/峰值估算与实测对照及 checkpoint 方案）、`verification.md` 和 `result.md`，分列通信累计时间、暴露关键路径、整网收益与未覆盖的恢复范围，并链接原始通信 profile 与逐 rank 布局证据。

专项记录随实际进度填写；尚未执行的验证标未执行并写原因。`verification.md` 从首次实际验证起建立，失败验证也记录，不为填满交付件虚构结果。

## 完成条件

- **仅分析**：当前 mesh/group、暴露通信实例等待链与资源估算有源码和 profile 依据；每项候选写明改动机制、证伪条件、前置约束与下一动作，不适用项附依据。
- **已实施**：有各 rank 实际布局/collective 顺序证据、动态输入与更新语义核验、无 profiler 整网比较及三项保留判定结论；通过项附优化后匹配通信 profile 复查结果，未覆盖的 resume 或多节点范围明确标注。
- **多节点受限**：完成布局与通信方案分析并登记为 `deferred`，未以单节点数据外推多节点结论。
- **可复现性**：原始通信 profile、逐 rank 布局日志、配置与 compare 产物均可通过交付件中的路径复现。
