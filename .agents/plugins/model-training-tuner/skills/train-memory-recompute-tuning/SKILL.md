---
name: train-memory-recompute-tuning
description: 围绕显存预算权衡重计算、MBS/GA、optimizer 状态驻留与内存生命周期，在安全峰值红线内消除 OOM、回收冗余峰值或将显存余量转化为更高训练吞吐（保持有效 global batch 与更新语义）；用于显存峰值超限、重算/状态传输开销或存在显存余量可换吞吐的场景。
---

# 训练显存与重算调优

输入为阶段峰值与 Full/SAC、MBS/GA、offload 现状。首先读取 [仓库能力](../../references/repository-capabilities.md)，策略入口和配置类型以目标版本的实现为准。

本技能经 `.agents/skills/train-memory-recompute-tuning` 符号链接发布；文中的相对链接以本文件在 `.agents/plugins/model-training-tuner/skills/train-memory-recompute-tuning/` 下的真实位置为基准。

按 [交付约定](../train-performance-tuning-workflow/references/deliverables.md) 建立尝试。先明确目标是避免 OOM、降低内存还是用余量换吞吐；仅降低峰值的结果可满足内存目标，但不能写成性能收益。

| 峰值/开销发生位置 | 需要区分的对象 | 优先候选 |
| --- | --- | --- |
| forward 结束或 backward 开始 | 保存激活、参数 all-gather、重算临时张量 | AC 边界/保存集合、参数生命周期 |
| optimizer 阶段 | master weights、moment/momentum、更新 workspace | 分级驻留、分桶或预取深度 |
| collective/overlap 阶段 | 在途通信、双缓冲、prefetch 参数 | 并发深度与复用时机，联合并行技能 |
| checkpoint/恢复 | staging、CPU view、异步未完成请求 | 生命周期与完成时机 |
| 连续 step 内存上涨 | 活 tensor、autograd 引用、graph/cache | 先定位增长来源，不能直接称为碎片 |

## 1. 分析显存峰值

按 forward、backward/recompute、optimizer、checkpoint 分别记录 allocated/reserved、activation、参数、梯度、momentum/moments、workspace、临时通信 buffer、碎片和 host pinned pool。不能把总 reserved 减去参数估算值后的差额直接视为碎片。

确认 OOM 时的实际 allocation/stack 和同阶段并发 tensor，不由训练结束显存推断剩余空间。

按 [内存预算与策略实验](references/memory-budget.md) 记录 storage 去重后的近似预算、同时存活集合及未知项。分别观察稳定峰值、首次编译/optimizer 状态初始化峰值和保存峰值；CPU 内存、pinned pool 与设备外部分配同样记录。

NPU 上先区分框架 allocator、HCCL 通信域 buffer/scratch 与 CANN 外部分配；新 group 首次通信后的占用跳增不直接判为 tensor 泄漏。重算方案同时核对 replay 引起的参数 all-gather、MoE 通信和预取峰值，具体对照见内存预算参考。

## 2. 选择保存与重算

从当前 AC 的保存操作集合和 wrap 边界分析昂贵 GEMM、通信和便宜 pointwise。保存大矩阵会增加显存占用，需结合 bytes、重算次数、反向依赖、RNG、alias 和 mutation 评估收益。

分别试 Full/SAC/具体保存集合，不同时改变 MBS。当前 recipe 可能使用 Tyro 子命令而非旧 mode 字段，先查目标调用方。编译后的融合/重算路径需重新检查，不能沿用 eager 的操作成本。

对每个候选保存项估计新增活跃 bytes、可避免的重放时间、额外通信和生命周期；按可恢复关键路径时间与新增峰值的关系排序。保存 outputs 不必等于保存整个 GEMM 的全部输入/输出，需读实际策略和 backward 使用。更大的保存集合也可能因 mutation、alias 或 RNG 不成立而不可用。

## 3. MBS/GA 与状态策略

MBS/GA 调整核对实际 DP 分组、有效 batch、loss 除数、样本顺序与每个 optimizer step。通用采集不能证明跨微批次输入等价时先补适配或 deferred。

状态驻留先估算 moment/momentum、prefetch 并发和 workspace，再逐类/逐桶增加；不从全量驻留失败推导所有驻留方案无效。保留原 optimizer 算法、NS 次数、系数、状态 dtype 和更新时序。

聚合、双缓冲、prefetch 需要 lifecycle/event 证据；checkpoint CPU view、flush/load 和缺失梯度行为一起检查。需要改变 mesh 时使用 [并行与通信优化](../train-parallel-tuning/SKILL.md)，先分析再实施；若该技能文件尚未合入当前仓库，则先记录缺少并行调优依赖并停止 mesh 调整，不自行臆测并行切分流程。

MBS/GA 搜索先列满足 global batch 和实际数据并行组约束的可行点，从当前点做小范围试验。非均匀 token/图像批次按真实工作量核对，不能套固定样本公式。状态传输按「完全保留基线 → 一类状态/一组桶驻留 → 增加并发」推进，每轮核实更高峰值与新增 exposed copy。

## 4. 验证与退回

完整训练核对 loss/grad_norm 与输入，记录峰值及真实动态 expert 分布，并按 [训练任务接入与基线](../train-performance-tuning-workflow/references/training-baseline.md) 与 [单项保留判定](../train-performance-tuning-workflow/references/validation-report.md#2-单项保留判定) 区分两类目标的保留与回退条件：

- **性能候选**：沿用主流程三项判定——相对 reference 的稳态吞吐提升 `≥ 1%` 且通过噪声筛查、全卡设备侧 `npu-smi` 峰值占比 `≤ 90%`（设备采集不全标 `UNVERIFIED`，不能仅以框架 `reserved` 替代）、精度与训练语义合格；OOM、NaN、设备峰值超限、吞吐下降或保存成本超过重算收益时回退并记录具体峰值。
- **容量恢复/降峰准备动作**：用于消除 OOM 或为后续吞吐方案回收显存余量，按用户约定的容量目标与吞吐下限单列记录，不计为性能收益，也不直接套用「降速即回退」；若出现 OOM、NaN 或超出约定吞吐/精度底线则回退。

通过的内存策略与 kernel/compile 组合仍须实测，不自动叠加收益。相关经验见 [PR 经验卡](../../references/pr-experience.md) 中「显存」「Offload」和「Optimizer」方向的条目。

交付 `attempts/<ID>/memory-budget.md`，包含阶段峰值表、内存组成与余量、保存/重算或驻留选择、异步生命周期、预测与实测差异；同步 `verification.md`、`result.md` 和原始 snapshot/trace/更新证据。allocator 参数调整仅在证实分配行为是问题后试验，不能用反复清 cache 掩盖活 tensor 增长。

专项记录随实际进度填写；尚未执行的验证标未执行并写原因。`verification.md` 从首次实际验证起建立，失败验证也记录，不能为填满交付件虚构结果。
