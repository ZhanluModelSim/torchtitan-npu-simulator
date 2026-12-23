---
name: train-profile-analysis
description: 结合训练 profiling、有效模型结构与源码，沿 step、模块、算子序列和调用点定位计算、通信、内存与 host 瓶颈，提出可证伪的代码级优化方案；用于训练性能诊断及优化后的关键路径复查。
---

# 训练 Profiling 分析

根据训练配置、源码和 profiling 数据定位单步训练的关键瓶颈，给出可验证的优化方向。已有目标配置的 profiling 数据时，从第 2 步校验开始。仅做离线分析时，只使用已有产物。

本技能经 `.agents/skills/train-profile-analysis` 符号链接发布；文中的相对链接以本文件在 `.agents/plugins/model-training-tuner/skills/train-profile-analysis/` 下的真实位置为基准。

本技能的执行命令依赖插件的会话命令行 `scripts/tune.py`，它由主流程系列的会话 CLI 部分提供。该命令不存在时，记录缺少的依赖并停止依赖它的步骤（第 3 步、5.1 节），不自行拼装替代命令。运行前按下表设置变量，各参考页用到的其他变量在对应页面中说明。

| 变量 | 含义 |
| --- | --- |
| `TUNER_PLUGIN` | 插件根目录的绝对路径，即仓库内的 `.agents/plugins/model-training-tuner`，与主流程的[命令位置与变量](../train-performance-tuning-workflow/references/workflow.md#命令位置与变量)一致 |
| `TUNER_TRACE` | profiling 产物的绝对路径：单个 rank 的 `*_ascend_pt` 目录，或包含多个 rank 目录的上级目录 |

## 参考加载时机

正文在首次用到某份参考时给出链接；标注「按需」的参考只在满足条件时读取。

| 参考 | 读取时机 |
| --- | --- |
| [NPU 诊断入口](../../references/npu-training-diagnosis.md) | 第 1 步采集前核对测量环境 |
| [Profiling 完整性与恢复](references/profile-validation.md) | 第 2 步校验与修复，始终读取 |
| [证据核对与冲突处理](references/evidence-reconciliation.md) | 按需：使用历史采集或裁剪导出，或各类产物的结论不一致 |
| [msprof-analyze 调用指南](references/msprof-analyze.md) | 第 4 步运行官方工具，始终读取 |
| [msagent 方法](references/msagent-methods.md) | 按需：只有 DB，或复用 msagent 拆解脚本 |
| [深度分析](references/deep-analysis.md) | 第 5 步解读脚本输出，始终读取 |
| [模型与源码联合归因](references/source-attribution.md) | 第 5 步定位计算热点，始终读取 |
| [Host、数据与 I/O](references/host-data-io.md) | 按需：涉及数据、H2D、CPU/NUMA、保存等待或运行时参数 |
| [优化方向对照表](references/candidate-taxonomy.md) | 第 6 步提出方案后核对常见方向是否遗漏 |
| [PR 经验卡](../../references/pr-experience.md) | 第 6 步提出方案时，按方案涉及的方向查阅对应条目 |

## 1. 采集 profiling 数据

先按 [NPU 诊断入口](../../references/npu-training-diagnosis.md)核对测量环境。默认单独运行 10 步，仅采集第 6 个训练步；本协议是各阶段采集窗口的唯一来源。从 checkpoint 续训时，将总步数和采集窗口都加上已完成的训练步数。

根据要回答的问题选择采集内容。检查通信等待时覆盖慢 rank 和同一通信组；分析设备空闲时保留 host 调用、下发和设备事件；定位显存峰值时采集分配与释放记录。按分析需要开启调用栈（stack）、输入形状（shape）或内存（memory）记录。若开启 profiler 后，相同配置和工作量下的单步耗时明显增加，关闭本次分析用不到的采集选项后重新采集，检查原先发现的通信等待或 Free 是否仍然存在。

已有调优 session 且需要新采数据时，可用 `tune.py profile` 按任务中的采集配置启动一次训练。复查优化后的组合时，指定该组合的候选配置，并核对实际提交、输入、rank 和采集窗口。命令示例见 [CLI 参考](../../references/cli-contract.md#命令)。

## 2. 校验采集数据，修复缺失产物

先按 [Profiling 完整性与恢复](references/profile-validation.md) 确认采集正常结束，目标训练步和 rank 已覆盖，所需文件可读且包含完整事件。rank 从事件属性或 `profiler_info` 确认，缺失或冲突时保留未知，trace 的 PID 不等于 rank；profiler 步与训练日志逐步对齐。历史采集或裁剪包按[证据核对与冲突处理](references/evidence-reconciliation.md)核对源码版本和导出范围。

- **数据可用**：进入第 3 步统计单步耗时。
- **回传或解析不全**：先取回已有产物，或用训练仓的 `scripts/parse_profiling_data.py` 对原始采集的工作副本离线解析，随后重新校验。
- **缺少原始数据或关键事件**：原始产物无法恢复，或缺少定位问题所需的 rank、训练步或事件时，按第 1 步补采，再校验新数据。仅要求离线分析时，在可用范围内继续，并记录缺失的证据和受影响的结论。

## 3. 整体分析

量化单步耗时的构成，按训练阶段拆解，并把每类耗时在时间线上定位到具体区间，作为第 5 步原因分析的输入；本步不判断原因。先对解析目录运行内置分析，一次解析各 rank 的 trace、`kernel_details.csv`、`step_trace_time.csv` 和 `communication.json`，后续步骤直接复用其输出：

    python "$TUNER_PLUGIN/scripts/tune.py" analyze --path "$TUNER_TRACE"

该命令只读、不启动训练，输出启发式汇总。`trace_view.json` 常达 GB 级，不整文件读入；需要原始事件时按目标 step/rank/stream 用脚本定向抽取并写入 `analysis/`，只把抽取结果和统计读入上下文。用输出的 `step_diagnostics` 填写下表，并检查其中的无效行和重复行；重复的 device-step 已整步排除，设备和步号列在 `excluded_duplicate_steps` 和警告中。只有 `step_trace_time.xlsx` 时按表头定位工作表和列读取同名字段。对每个目标设备、每个采集步分别写入 `analysis/bottlenecks.md`：

| 单步指标 | 原始列 | 统计口径 |
| --- | --- | --- |
| 端到端耗时 | `Stage` | 当前设备上该 profiling 步的总耗时，作为占比分母 |
| 计算耗时 | `Computing` | 包含与通信重叠的计算时间 |
| 未掩盖通信耗时 | `Communication(Not Overlapped)` | 通信中未被计算覆盖的时间 |
| 空闲耗时 | `Free` | 该步内计算与通信都未覆盖的时间 |

保留文件路径、`Device_id`、`Step` 和原始单位（µs），同时列出三项占 `Stage` 的百分比。`Communication` 含重叠区间，`Overlapped`、`Preparing` 等列不加到总耗时中。与训练日志对照时先核对 profiler 步和训练步的映射。占比显著的每类耗时都按下面的方法定位；三类都不突出时，时间分散在多个贡献者，同样按计算路径进入第 5.2 节的序列分析。

- **计算耗时**。从输出的 `kernel_diagnostics`（按名称、类型、设备、shape、dtype 聚合，取前 30 项）或 `op_statistic.csv` 取累计耗时靠前的算子类型和名称，作为第 5.2 节的下钻对象。累计耗时可能跨流重叠，只用于选择对象，不代表关键路径。
- **未掩盖通信**。在时间线上找到对应的集合通信、通信组和未重叠区间，记录区间起止、所在训练阶段，以及同一通信组各 rank 的到达时间与传输时长。
- **Free**。参考输出 `lanes` 中各 stream 的未覆盖时长确定重点 stream，再在时间线上定位主要空闲区间的起止事件，记录区间长度和所在位置（Preparation、中段或尾部）。

三类设备耗时之外，再按训练阶段拆解整个 step：用 trace 的阶段 scope 或 kernel 明细的 Step/scope 归因，建立 step → 阶段 → 层/子模块 → 算子序列 → 源码调用点的对应关系，并逐一核对下表。每个区间记录耗时、依据的事件和未覆盖的部分；生命周期区间单列，不计入稳态 step。

| 区间 | 需要定位的证据 | 避免的误判 |
| --- | --- | --- |
| 数据、packing、H2D | batch 生成时间、传输 stream 与计算依赖 | 将 host 等待全部归为数据 |
| forward、backward、recompute | 层/模块 scope、实际算子、保存/重算路径 | 只看 forward 热点 |
| optimizer 与 offload | NS/AdamW、H2D/D2H、状态峰值、同步 | 仅凭 CPU scope 与通信区间相交就判定两者有因果关系 |
| 通信 | group、rank、调用次序、计算重叠、暴露区间 | 将各 stream/plane 累计求和 |
| host 下发 | kernel 间隙、同步、CPU 栈和线程 | 低 AICore 利用率自动等于 host bound |
| 生命周期 | 初始化、编译、加载、save/flush/resume | 发起保存即认为保存完成 |

每类耗时和每个区间分别记录已定位的部分和尚未定位的部分；原因与改动后预期缩短的范围在第 5、6 步补充。

## 4. msprof-analyze 分析

对采集的 profiling 使用 [msprof-analyze](references/msprof-analyze.md) 的 `advisor all`，多 rank 通信问题按需运行 `cluster`，优化前后同条件采集用 `compare`。工具缺失时在已授权的分析环境安装并核对版本；只读环境使用现有工具并记录分析限制。只有 DB 时按 [msagent 方法](references/msagent-methods.md) 核对实际 schema 和事件关系。

记录工具报告中的主要结论、涉及的 rank、通信组或事件。将结论按证据等级归类：当前运行测量、当前代码能力、历史 PR 描述（出处见 [PR 经验卡](../../references/pr-experience.md)）、外部方法，冲突时前两者优先。逐条与第 3 步的耗时分解及同一训练步的原始事件核对，在报告中写明哪些判断得到证据支持、哪些与观测冲突、哪些需要第 5 步的时间线证据才能确认；后者留到第 6 步回接。工具没有发现时，继续检查整体分析中尚未解释的耗时。

## 5. 深入定位瓶颈

本步的入口由第 3 步定位的区间决定，每类占比显著的耗时都要在这里下钻：未掩盖通信进入 5.3 比较各 rank 的到达时刻；Free 进入 5.4 回查空隙的起止事件；计算进入 5.2 从累计耗时靠前的算子下钻。第 4 步有待确认的结论时，作为假设一并验证；第 4 步没有发现不影响本步执行。缺少 `step_trace_time` 时记录该缺口，改用 trace 的 `ProfilerStep#` 窗口和 kernel 统计作为入口。

无论从哪类耗时入手，都在同一训练步内关联 host 调用、设备 stream、通信事件和模型调用点，找出延长关键路径的依赖。

### 5.1 读取内置诊断

沿用第 3 步 `tune.py analyze` 的输出，不重复运行：`host_timeline_diagnostics` 用于 5.4 的空隙关联，`communication_details` 用于 5.3，`deep_analysis` 的 findings 作为待验证假设，按[诊断字段](references/deep-analysis.md)核对；`status` 取任何值都只反映规则命中情况。需要原始事件时沿用第 3 步的定向抽取方式。

### 5.2 计算热点与源码归因

先定位耗时所在的前向、反向、重计算或优化器阶段，再按[模型与源码联合归因](references/source-attribution.md)追到实际模块、函数和生效分支。首次分析时按该页第 1 节的表创建 `analysis/modules.md`，记录实际执行的模块清单；主要热点迁移后更新。沿训练入口核对模型构建、并行化、编译与 override，记录输入输出 shape、dtype、layout、调用次数和数据依赖。对 MoE 等模型进一步区分路由、dispatch、专家计算与 combine。

同时分析单算子和序列：按 rank/step/stream 分组，核实 producer-consumer 数据依赖，查 Cast/Transpose/TransData、物化与拷贝、短向量算子和小 M 矩阵乘。聚合排名只反映累计耗时，序列相邻需由同一 stream 的时间顺序证明。融合方案需说明减少的是 launch、HBM 中间结果还是重复计算，并检查反向及其他消费者；步骤见该页「融合与布局分析」。

### 5.3 未掩盖通信

对第 3 步定位的每个未重叠区间，比较同一通信组各 rank 到达该 collective 的时间与传输时长。某个 rank 到达较晚时，回查它之前的计算、重算或拷贝，等待的 rank 通常不是根因；各 rank 同时到达时，检查传输带宽、消息大小和通信依赖。据此决定验证负载均衡、分桶还是计算通信重叠，并区分等待来自 rank 迟到、同步还是传输，核对方法见深度分析第 3 节。

### 5.4 Host 下发与设备空闲

对第 3 步定位的空隙，沿设备队列回查 CPU 下发、数据准备、H2D、同步和前序依赖。小算子下发压力优先检查融合/批处理，`.item()` 等同步优先检查代码依赖；有线程抢占、NUMA 或分配器证据时才进入环境调优。再根据证据选择验证手段，例如缩短数据等待、移除冗余同步或减少小算子下发。内置 `host_timeline_diagnostics` 用显式 `HostToDevice` flow 把设备空隙关联到 CANN launch，并区分提前提交、同步重叠与未关联情况。`host_bound=true` 仅支持局部下发假设，且要求迟到的下发空隙达到[判定门槛](references/deep-analysis.md#5-host-launch-vs-device-bound时间线关联)；缺证或未达门槛时为 `null`，`Free` 占比只作背景信息。各分类的证据要求与判定边界见[时间线判定](references/deep-analysis.md#5-host-launch-vs-device-bound时间线关联)。

### 5.5 区分证据与收益估算

每条主要假设至少寻找一种区分证据：例如 host launch 与空隙对时、各 rank 到达同一 collective 的差异、AC 重放调用或实际 copy。需要干预实验时只改变一个诊断因素，保存原条件与影响；诊断中关闭组件所得结果只用于归因，不作为有效训练性能。

估算收益时区分单步耗时、设备区间并集、算子累计时间和关键路径上的暴露时间。重叠的 stream、嵌套 scope 与重计算重放按实际依赖去重。涉及初始化、编译或存档时单列对应区间，并核对异步操作的完成时刻。

### 5.6 按需检查显存和编译

记录 allocated/reserved、阶段峰值、activation、参数/梯度、optimizer state、workspace、碎片和 host pinned pool。npu-smi 结束值不能替代训练峰值。用 active experts/token distribution 判断峰值代表性。

图编译记录 graph break、unique graphs、动态 metadata、cold/warm cache；Dynamo 计数不覆盖 Triton/TileLang 外部 JIT，需要对应缓存或编译日志。

## 6. 交付瓶颈分析

更新 `analysis/modules.md`、`analysis/bottlenecks.md` 和原始产物索引。每条主要发现使用稳定 ID，按[瓶颈分析模板](../../templates/bottlenecks.md)写清四件事：

1. **时间花在哪里**。给出代码版本、run、step、rank、训练阶段、耗时和单位，将时间线事件定位到实际执行的模块、函数和分支。标明重叠区间及尚未归因的部分。
2. **为什么影响单步耗时**。用原始事件支持原因判断，记录 `derived_from` 和可节省单步时间的上界 `gain_upper_bound_fraction`。证据不足时写明缺口。内置脚本未计算的关键路径覆盖率保持未知；MFU 需有可核实的 FLOPs 和硬件峰值。
3. **提出什么方案**。先根据第 5 步确认的机制，从当前事件和源码出发提出改动假设；再用[优化方向对照表](references/candidate-taxonomy.md)核对常见方向是否有遗漏。表中方向是检查清单，不限制候选范围，机制指向表外改动时照常提出。方案涉及的方向在 [PR 经验卡](../../references/pr-experience.md)中有条目时，核对其“限制与边界”和“应避免”；历史上已回退或在目标设备上不支持的改动，不作为可实施方案提出。逐个记录各方向保留或排除的证据，再写出具体改动：修改的文件与符号、生效入口、数据流和依赖如何变化、需要的前置改造，具体到实施人员可以开始修改的程度。涉及数据、H2D、CPU/NUMA 或保存等待时，参考 [Host、数据与 I/O](references/host-data-io.md)。只有环境配置方案时，写明对模型调用与源码的检查结果。
4. **如何验证**。写出方案实施后预期的 trace 变化、能推翻假设的观测，以及验收方式；局部正确性、匹配 profile 的机制复查和无 profiler 的整网收益分别列出。

每条主导发现的方案都关联一个候选 ID；没有可实施方案时，记录有证据的排除或 deferred 原因。完整调优中，选定方案由主流程整理为 `plans/<候选ID>.md` 并排序；仅做分析时，方案以本文件的 `proposal` 字段交付，不开始实施。

第 4 步的官方工具结论在此回接：有时间线证据支持的建议并入对应发现，其余保持未确认并记录原因，做法见 msprof-analyze 页第 4 节。

索引中保留分析命令、版本、输入范围、日志和报告路径。优化后复查时，说明原瓶颈是否缓解、新的关键路径在哪里，以及是否有可实施的改动，供主流程安排下一轮实验。

## 完成条件

- 每条主导发现都有稳定 ID、源码映射、原因判断、具体方案、验证方式和 `derived_from`；收益上界有匹配窗口证据，或明确记为未知并附补证动作。
- 每条方案关联候选 ID，或记录了有证据的排除/deferred 原因。
- 第 3 步耗时中尚未解释的部分、第 4 步未确认的工具结论均已列出。
- 原始产物索引完整，可按其中的命令和路径复现分析。

主导问题有可检验假设后即可进入实验；补采不可行、方法穷尽或预算到限时，交付当前结论和 deferred 项。没有可实施方案时，同样交付耗时分解释、已检查的范围和证据缺口，不写「没有优化空间」。
