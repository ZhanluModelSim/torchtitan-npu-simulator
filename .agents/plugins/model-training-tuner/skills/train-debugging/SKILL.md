---
name: train-debugging
description: 排查训练优化后的数值偏差、NaN/Inf、Inductor/AutoFuse 编译精度问题、OOM/Device oom、编译或 HCCL 通信挂起及 SSH 断线，核实远程 worker 身份并安全恢复或回退。用户提到精度漂移、loss/grad_norm 不一致、NaN、Inf、OOM、Device oom、HCCL 挂起/超时、编译报错、AutoFuse 偏差、SSH 断线、worker 残留、session 恢复或回退时使用。
---

# 训练优化故障诊断

本技能经 `.agents/skills/train-debugging` 符号链接发布；文中的相对链接以本文件在 `.agents/plugins/model-training-tuner/skills/train-debugging/` 下的真实位置为基准。

## 进入条件与分流

输入为首次原始错误、未截断训练指标、全 rank 日志、实际源码与有效配置、本任务 `process.json` 及设备占用情况。本技能定位为**调优故障的分诊、远程恢复与路由中心**：负责失败定性、首个异常 rank 与差异隔离、无 Python 异常的 CANN 设备故障排查及远程 session 安全恢复/回退；涉及逐算子精度定位、OOM 分配器快照拆解、双日志曲线可视化或各优化方向专项排障时，直接路由到仓内已有专用 skill，不重复实现底层定位流程，也不通过更换算法、缩减网络或放宽精度要求掩盖故障。

- **仅定界与离线诊断**：基于已有日志、指标、CANN 日志与源码/配置差异表定位首个异常点或分歧层，输出假设、排除项与下一步复现动作，不启动新训练或终止进程。
- **恢复中断 session 与远程排障**：先通过 `status` / `resume` 核实已保存的 worker 身份与退出状态，安全清理确认归属本 session 的残留进程，或用 `collect` / `baseline --resume` 回收产物并补齐重复，不盲目重跑。
- **完整故障定位与修复回退**：构造最小区分复现，定位首个分歧或根因，形成修复候选或执行回退并按原契约重新验证。
- **多 Agent**：日志收集、配置差异核对与 CANN 日志排查可分路只读分析，结果按[多 Agent 调度](../train-performance-tuning-workflow/references/agent-orchestration.md)汇总；停止进程、重跑复现和设备验证由主 Agent 串行执行。

## 参考加载时机

正文在首次用到某份参考时给出链接；标注「按需」的参考只在满足条件时读取。

| 参考 / 仓内路由 | 读取或路由时机 |
| --- | --- |
| [训练精度分歧诊断](references/precision-debugging.md) | 出现 `loss`/`grad_norm` 偏差、激活/梯度分歧、NaN/Inf 或 Inductor/AutoFuse 偏差时读取（负责前提排错、验收红线、Inductor 三路定界与工具路由） |
| [训练运行时诊断与恢复](references/runtime-debugging.md) | 出现初始化/API/JIT 报错、OOM/Device oom、HCCL 挂起、SSH 断线或回传失败时读取 |
| [numerics-debugging](../../../../skills/numerics-debugging/SKILL.md) | **路由**：排除比较前提后，需要逐层/逐算子激活捕获与对比定位首个分歧时直接转入（遵守不改上游 checkout 规则） |
| [memory-snapshot-analysis](../../../../skills/memory-snapshot-analysis/SKILL.md) | **路由**：确认 OOM 或显存异常后，解析 `.pickle` 分配器快照拆解权重/梯度/优化器/激活/通信/等待释放块与 OOM 现场 |
| [training-log-visualization](../../../../skills/training-log-visualization/SKILL.md) | **路由**：需要从两份训练日志绘制 `loss`/`grad_norm`/绝对与相对误差或 `memory`/`tps` 对比曲线时直接转入 |
| [PR 经验卡](../../references/pr-experience.md) | 按问题方向查阅“正确性”“验证工具”“图编译”或“显存”条目 |
| [测量与精度](../../references/measurement-precision.md) | 核对确定性训练、20 步比对口径与日志曲线归档要求 |
| [CLI 参考](../../references/cli-contract.md) | 按需：执行 `status`、`resume`、`stop`、`collect` 或 `baseline --resume` |
| [低精度数值实验](../train-low-precision-training/references/numerical-validation.md) | 按需：量化训练出现首步或更新后数值偏差 |
| [图编译诊断](../train-graph-optimization/references/compiler-diagnosis.md) | 按需：图捕获、重编译、lowering 或 replay 异常 |
| [显存与重算调优](../train-memory-recompute-tuning/SKILL.md) | 按需：经快照定位显存根因后，实施容量恢复与重算策略 |
| `train-parallel-tuning`（`references/npu-communication.md`） | 按需：排除设备故障与在线解析超时后，定位 HCCL 挂起、collective 序错位或通信等待链（合入后按同级技能路径衔接） |

## 1. 判定失败类型与差异隔离

先保存原始现场，再决定恢复实验还是继续定位：

1. **区分失败类别**：明确区分执行未完成、执行失败、回传失败、精度失败与测量不可分辨，保存 CLI 原始状态；不能将它们笼统归类为「训练失败」。
2. **先核实 worker 状态**：确认远程或本地 worker 是否仍在运行，再开展只读检查；确需重跑诊断时，从独立副本和明确初始状态开始。
3. **建立差异表**：对照 reference 与失败 run 的源码 commit/补丁、有效配置、依赖包来源、输入与初始状态、设备及编译缓存，优先排除前提不一致再查代码路径。
4. **构造最小区分复现**：保留触发失败所需的 dtype/shape/stride、动态 metadata、分片、AC 与更新语义；缩小规模的诊断只用于定界，不替代完整验收。

| 症状 | 分诊入口与下游技能路由 | 关键交付 |
| --- | --- | --- |
| `loss`/`grad_norm` 曲线或双日志偏差，NaN/Inf | 先按[精度诊断](references/precision-debugging.md)排除前提差异 → 日志误差曲线路由 [training-log-visualization](../../../../skills/training-log-visualization/SKILL.md)，逐算子首个分歧定位路由 [numerics-debugging](../../../../skills/numerics-debugging/SKILL.md) | 前提核对、首个分歧、最小复现、修复或回退证据 |
| Inductor/AutoFuse 编译后精度问题 | 先按[精度诊断第 5 节](references/precision-debugging.md#5-inductor-ascendc-编译后的偏差)做三路定界，再路由 [numerics-debugging](../../../../skills/numerics-debugging/SKILL.md) 与 [图编译诊断](../train-graph-optimization/references/compiler-diagnosis.md) | 首个偏离融合子图/算子与收窄边界证据 |
| OOM / 无 traceback 的 CANN `Device oom` | 先按[运行故障诊断](references/runtime-debugging.md)确认真实设备 OOM → 快照拆解路由 [memory-snapshot-analysis](../../../../skills/memory-snapshot-analysis/SKILL.md) → 容量调整交 [显存与重算调优](../train-memory-recompute-tuning/SKILL.md) | CANN 日志副本、快照归因与容量恢复方案 |
| 初始化/API/JIT 报错、HCCL 挂起/超时或 SSH 中断 | 按[运行故障诊断](references/runtime-debugging.md)确认首个失败 rank 与进程身份；通信等待链衔接 `train-parallel-tuning` | 首个根因、各 rank 状态、任务身份与恢复动作 |

## 2. 数值偏差与 NaN/Inf 分诊与路由

按 [精度诊断](references/precision-debugging.md)先排除比较前提差异，再把具体定位路由给仓内专用工具/技能：

- **严格守住精度门槛**：比较未截断 JSON/TensorBoard 指标；固定 seed 或 stdout 同值不能证明训练状态一致。要求逐位一致时任何差异都不通过；允许改变数值路径时按[测量与精度](../../references/measurement-precision.md#精度验证)与仓内精度对齐指南判定，NaN/Inf 一律失败，禁止用 `warn_only` 放行。
- **路由仓内专用工具与专项路径**：步级误差曲线交 [training-log-visualization](../../../../skills/training-log-visualization/SKILL.md)，层/算子级首个分歧定位直接路由 [numerics-debugging](../../../../skills/numerics-debugging/SKILL.md)；低精度偏差结合[低精度数值实验](../train-low-precision-training/references/numerical-validation.md)；图编译偏差先在[精度诊断第 5 节](references/precision-debugging.md#5-inductor-ascendc-编译后的偏差)完成 `eager → aot_eager → inductor` 三路定界并结合[图编译诊断](../train-graph-optimization/references/compiler-diagnosis.md)。
- **遵守仓库观测边界**：诊断观测从 NPU 侧接入，不修改上游 checkout；同步、打印和额外张量保存必须在正式性能测量前撤销。
- **查阅历史经验**：按方向查阅 [PR 经验卡](../../references/pr-experience.md)的“正确性”“验证工具”与“图编译”条目，核对已知成因与修复限制。

## 3. 运行故障、设备 OOM 与远程恢复

按 [运行故障诊断](references/runtime-debugging.md)定位首个异常 rank 与根因。最后的 `ChildFailedError`、`SIGTERM` 或同步报错往往只是其他 rank 失败后的连锁结果，不作为根因。

- **无 Python 异常的设备 OOM / 挂起**：进程存活或停在 synchronize/HCCL 时，优先结合 worker PID 映射与 CANN `plog`/`device` 日志排查 `Device oom` 等设备错误（注意区分 Step 1 正常、Step 2 优化器懒分配导致的延迟 OOM，以及少 rank 在线解析触发的伪 HCCL 超时）；确认真实 OOM 后，先路由 [memory-snapshot-analysis](../../../../skills/memory-snapshot-analysis/SKILL.md) 拆解分配现场，再转入 [显存与重算调优](../train-memory-recompute-tuning/SKILL.md) 制定容量策略。
- **远程进程身份与安全恢复**：SSH 断线不代表 worker 已退出。先用 `status --record` / `resume` 核实保存的 PID/start_time/PGID/UID；身份未知时暂停新任务。`stop` 仅停止本 session 身份匹配的任务；设备占用在宿主核实，仅释放确认归属本任务的进程。成功退出但回传中断的 profile 可用 `collect` 取回，不重启训练。
- **基线与候选恢复原则**：基线本身无效、依赖/环境或固定训练条件变化时重建基线；仅候选实现修订且原基线仍满足同一契约时，复用原基线并用新候选 ID 验证修复。恢复已有 session 不自动重启 worker，未完成验证的结果保持 `UNVERIFIED`。

## 4. 根因确认、修复与回退

根因结论必须关联首次异常、可复现条件、区分实验与修复后复测；「升级后没复现」或仅消除最后一个连锁报错不能证明根因。资源不足或复现不稳定时，明确保留假设、已排除项与下一动作。

修复后的改动必须使用新候选 ID，保留原失败产物；不通过缩短序列、更换 optimizer、强制均衡路由或调大 timeout 来掩盖故障。故障修复后重新完成精度与性能验证，不把「从失败修到跑通」算作吞吐收益。

## 交付

按 [交付约定](../train-performance-tuning-workflow/references/deliverables.md)保存诊断与恢复记录：

- **候选故障**：写入 `attempts/<ID>/diagnosis.md`，包含时间线、全 rank 状态、差异表、假设与区分实验、首个分歧/故障点、修复或回退动作及剩余验证，并链接 `evidence/`、`verification.md` 和 `result.md`。
- **基线故障（无候选 ID）**：写入 `analysis/diagnostics/<run-id>/diagnosis.md`，并关联阶段 00 报告 `stages/00-task-baseline-rNN.md`。

失败复现、修复代码与最终验收分别保留记录，避免覆盖原始失败证据；尚未执行的复验标未执行并写原因，不为填满交付件虚构结论。

## 完成条件

- **仅定界**：首次异常或分歧点、全 rank 状态、差异表及原始日志/指标路径齐备；无法确认根因时列出竞争假设、已排除项与最小补证动作。
- **已恢复或已修复**：已确认残留 worker 退出与设备释放，修复通过新候选 ID 完成回测或已干净回退至原基线，原失败产物完整保留。
- **可复现性**：原始错误日志、CANN 日志副本、差异表、复现命令与 `process.json` 均可通过交付件路径复现。
