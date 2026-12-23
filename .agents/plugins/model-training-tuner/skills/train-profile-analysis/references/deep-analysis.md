# 深度性能分析（根因级）

目标是把慢 step 归因到模块/阶段，估算可恢复上界，并写明 profiler 字段及统计范围。`tune.py analyze` 的 `deep_analysis` 块输出启发式诊断线索；字段名含 `bound` 或状态为 `deep` 均不代表根因已确认。本页说明如何复核并补全脚本无法自动得到的部分。文中以 `scripts/` 开头的路径相对于插件根目录 `.agents/plugins/model-training-tuner/`，Markdown 链接相对于本文件。

`deep_analysis.status` 区分三种结果：`deep` 表示命中诊断规则；`no_findings` 表示已有有效 step、kernel、host 窗口或通信数值，但未命中规则；`insufficient_artifacts` 表示没有可用诊断数据。空文件或全部无效的记录不算可用数据。`no_findings` 不表示没有瓶颈，任何状态都不是采集完整性认证，仍需检查来源、窗口、字段覆盖和警告。输出中取值为 `null`、`indeterminate` 或 `unverified` 的字段表示脚本未给出判断；字段含义以输出内的 `status_note`、`limitations` 和 `communication_detail_scope` 为准。

step-trace / 通信 / kernel-statistics 的归一化字段集中在 `scripts/tuner/deep_profiling.py` 的 `VENDOR_PROFILES` 表（当前含 `ascend_msprof`）。Host 下发关联由同目录 `host_profiling.py` 的 Ascend trace 适配器提供；新增后端需要匹配其事件域、flow 和时间单位，不能只改 CSV 字段表就宣称支持。其他 Ascend/NPU 专属解读见本页末尾。

## 1. 每条发现的强制字段

`analysis/bottlenecks.md` 中每条瓶颈都必须写以下字段，条目结构见[瓶颈分析模板](../../../templates/bottlenecks.md)：

- `statement`：瓶颈是什么、在 step 时间线的哪个阶段（fwd / bwd / recompute / optimizer / 通信）。
- `id` 与 `source_mapping`：稳定的发现 ID；事件 → 框架调用/scope → 模型实例 → 源码版本、文件、符号及生效分支。记录关联证据和置信度，不能只有 kernel 名称。具体方法见 [模型与源码联合归因](source-attribution.md)。脚本生成的 ID 只由来源序号、设备或 collective 名称组成，不含本机路径，产物换目录后保持不变。
- `mechanism` 与 `alternatives`：源码中的计算、数据布局、同步或生命周期为何产生该开销；列支持/反对证据与竞争假设，不能把「通信慢」「小算子多」当作根因。
- `proposal` 与 `falsification`：拟修改位置、生效入口、数据流/依赖如何变化、前置约束；预期哪些事件或指标改变、什么结果会推翻假设。证据不足时记录最小补证动作。
- `gain_upper_bound_fraction`：若该瓶颈被完全消除，最多能省下 step 时间的百分比（关键路径上界）。缺乏匹配窗口或关键路径证据时填未知，并提出补采动作；可以生成诊断候选，但不能用虚构数字给收益排序。脚本部分发现的该字段为 `null`。
- `derived_from`：推导所用的具体 profiler 字段（例如 `step_trace_time.csv: Communication(Not Overlapped)/Stage`、`communication.json: reduce_scatter wait/elapse`）。
- `evidence` 与 `next`：原始证据路径、采样 step/rank、统计单位、置信程度（已观测/估计/待验证）与下一步确认动作。上界需用匹配窗口时间线复核，实际收益必须用无 profiler 测量确认。

上界之间可能重叠，**不可相加**；用于按期望价值排序候选，不作为收益承诺。

上述补充字段由 Agent 写入 Markdown，不是 `tune.py analyze` 新增的 JSON 字段，也不自动转换为候选。每个主导发现要关联候选 ID 或有证据的排除/deferred 原因；结构优化方向尚未检查时，不能以环境试验结束代替归因完成。

## 2. 关键路径 / step 时间线分解

不要停在聚合占比。按 device step 把 `Stage` 拆成 computing / exposed-communication / free 的中位占比（`deep_analysis.step_timeline`），并进一步定位：

- 暴露通信落在 step 的哪一段、与哪一类计算**没有**重叠、为什么没重叠（依赖、桶穿插、预取被本地桶打断）。
- fwd / bwd / recompute / optimizer 各阶段的时间占比：用 step trace/timeline 的 scope 或 kernel 的 Step/scope 归因，不能只看 forward 热点。
- recompute 代价：FullAC 下 backward 重放 forward，量化重放 kernel 的累计时间占比（注意累计 kernel 时间跨流重叠，不是 step 时间，只能作为对应流上的上界）。

`step_timeline.devices` 按「来源路径 + 本地 device」索引，保留 `path/device/rank/capture_group/steps`，避免不同文件的同号设备互相覆盖。各 component/Stage 先在同一 step 内计算，再取中位；重复 device-step、负数、非有限值和不合理区间被排除并报告，不让异常行支撑结论。重复的 device-step 整步排除，与 `step_diagnostics` 报告同一集合的步；被排除的设备和步号列在 `excluded_duplicate_steps`，并写入整体分析和深度分析两层的警告。

## 3. 通信：逐 collective 的体积、带宽与观测范围

对每类 collective（reduce_scatter / all_gather / all_to_all / all_reduce / …）保留次数、elapse、wait、transit、单次最大和字段覆盖。`communication_details` 按文件分别输出，单来源时兼容字段 `communication_detail` 才有值；各 rank 的通信时间分别记录，不相加。文件内可能跨 step/group，先按 [NPU 通信诊断](../../train-parallel-tuning/references/npu-communication.md)选择实例，再匹配暴露区间。

`field_coverage` 记录实际读取到的字段，缺字段记为未知而非零；`wait_ratio` 要求 elapse/wait 完整有效。链路的 transit bytes 含协议传输；逻辑 tensor 消息大小和总线带宽当前没有计算，输出不提供这两个量。流量和带宽只统计 `Transit Size` 大于 0 的链路：未使用的链路不参与平均；`SDMA` 条目是 HCCS、PCIE、SIO 的合计，只在没有单独链路时使用。引用 `observed_link_transit_mb`、`mean_link_transit_mb_per_op` 和 `mean_reported_link_bandwidth_gbps`，后者是所用链路上报速率的未加权均值，不等同于算法或总线带宽。

`event_reconciliation.status=unverified` 表示内置汇总尚未把 JSON 的操作数量、名称和时间戳与设备事件核对。此时 `observation` 只描述报告内容，按[证据核对参考](evidence-reconciliation.md)对齐设备事件后再解释原因：

| `observation` | 可以陈述 | 仍需核实 |
| --- | --- | --- |
| `reported_wait_dominated`（`wait_ratio >= 0.5`） | 报告的等待比例 | 等待来自 rank 迟到、同步还是传输；时间是否实际用于传输 |
| `reported_bandwidth` | 报告的带宽观测值 | collective、group、消息大小、拓扑及字段口径是否可比；带宽存在不等于带宽受限 |
| `missing_bandwidth` / `insufficient_fields` | 字段不足以形成完整描述 | 设备和采集版本能否提供该字段；按[完整性校验](profile-validation.md)决定是否补采 |

高等待 finding 保留原始观测与来源，下一步要求对齐设备事件；对齐前不从该 finding 直接建议合并消息或重叠通信。每类 collective 的收益上界保持未知，直到得到同一来源、step/group 的暴露关键路径。聚合 elapse 比例不分摊为可恢复时间：同一通信可能已被计算隐藏，等待也可能来自前序 rank 迟到。

## 4. per-rank skew / straggler 与负载不均

脚本对共同有效 Step ID 逐步计算 `skew_fraction = (max-min)/max`，再取这些比例的中位数，并保留最大值及逐 step 结果；超过 5% 仅给出差异线索。先分别取各 rank 中位数再比较会漏掉交替变慢的 rank，不能采用这种算法。

例如两个 rank 在 step 11/12 的 Stage 分别为 `[100, 200]` 和 `[200, 100]` ms：各自中位数同为 150 ms，但逐 step 的差异都是 50%，应追查交替晚到的原因，而不是报告无偏斜。

多个文件须来自同一采集父目录且有唯一、已知的元信息 rank；未知/冲突 rank、重复采集或无共同 step 时 `skew_detected=null`。单文件中的多设备可作来源内比较，但未知 rank 仍不冒充全局 rank。父目录与 Step ID 不是同次运行的充分证明，人工仍需校验 run 和训练步映射。

`gain_upper_bound_fraction=null`：时长差异不等于可恢复收益。同步可能让各 rank 的完整 step 时长接近，因而 Stage 接近也不能排除偏斜；继续比较同一 collective 的到达时刻和之前的计算、真实 MoE token 分布、样本、频率和链路。

## 5. host-launch vs device-bound（时间线关联）

`analyze` 的 `host_timeline_diagnostics` 按 trace 独立分析 Ascend 单设备时间线：从实际 process metadata 识别 `Ascend Hardware`、`Communication` 和 `CANN`，合并设备各 stream 的活动区间，在不重复、不重叠的 `ProfilerStep#` 窗口内找空隙。Preparation 和尾部单列，不用于确认下发受限；窗口是 host step，不能与 CSV `Stage` 混为同一分母。

仅通过显式 `HostToDevice` flow ID，将设备事件起点对应到源线程的唯一 CANN launch 区间；不跨 trace/rank 配对，不以时间接近或 `async_npu` 框架箭头代替 runtime 下发关系。目标起点允许 1 微秒序列化误差，不作为调度延迟阈值。重复 flow、嵌套 launch 歧义、跨设备/冲突 rank、无完整 step 或截断事件数组均不形成肯定判定。

每段空隙按以下证据分类：

| 分类 | 证据 | 含义与下一步 |
| --- | --- | --- |
| `late_host_launch` | 空隙后设备任务有明确 flow，关联 launch 在空隙开始后才发起且在设备任务开始前结束；未观测到已提交的后续任务或同段 synchronize 重叠 | 支持局部下发迟到假设 |
| `queued_work_or_dependency` | 至少一项后续设备任务已在空隙前提交 | 检查设备依赖或通信等待，不归为纯 host 下发 |
| `synchronization_overlap` | CANN synchronize 与空隙相交 | 仅说明同时出现；回查等待的对象、线程和调用栈 |
| `launch_already_started` / `unlinked_gap` | launch 已开始，或关联缺失 | 原因保持待确认 |

逐 step 输出区间、分类耗时、Preparation/尾部以及匹配 launch/flow/stream 的例子，并保留 flow 匹配与歧义数量。`deep_analysis.host_bound` 汇总这些发现：`host_bound=true` / `classification=host_dispatch_supported` 表示存在局部关联证据，不能解释为整个训练已确诊 Host Bound。判定要求 `late_host_launch` 空隙合计不少于 100 µs，且占已评估 host step 窗口总和的比例不低于 1%，阈值见输出的 `support_thresholds`；有此类空隙但未达到门槛时保持 `null`，并在 `reason` 中说明，`late_launch_gap_fraction` 给出实际比例。无支持证据返回 `null` 和 `inconclusive`，不返回无瓶颈结论。未知/未记录的依赖、未匹配任务仍需人工复核。

`flow_matching.rejection_counts` 按每个 flow 的首个失败条件计数，用于区分端点缺失、launch 歧义和时间顺序冲突；`source_after_device_us` 记录源 flow 晚于设备端点的数量与偏差分布。Host 时间线与顶层 `warnings` 会提示这类 flow，可能涉及跨时钟对齐或标记语义。被拒绝的 flow 不提供下发支持证据：全部拒绝时保持 `null`，即使 `Free/Stage` 很高；混合有效/冲突 flow 时保留警告，匹配部分只作局部线索。保持时间戳原样，不平移时间戳或放宽容差来取得肯定判定。

`max_free_fraction` 仅是 CSV 背景信息，不用于判定 Host Bound；仅有 CSV、DB 或不支持的 trace metadata 时同样不能确认。`gain_upper_bound_fraction` 始终为 `null`：关联空隙不自动换算成可消除收益。后续结合 host 栈、输入队列和单因素实验验证具体原因，按 [Host 优化](host-data-io.md) 或图/融合技能实施，并用无 profiler 训练测量验收。

## 6. 小算子 / 融合机会量化

脚本从每份 kernel CSV 的 Top-30 shape 统计中筛选「次数 ≥ 5000 且平均 ≤ 50us」的项，可能漏掉短采集和长尾小算子；无候选不表示无融合机会。列出来源、名称、类型、次数、观测 step 和累计耗时，并回查完整统计。累计时间可能跨多个 step/rank，也可能跨流重叠，不能直接除以单 step 中位时长。`gain_upper_bound_fraction_of_step` 固定为 `null`，发现仍可用于源码/下发诊断；只有按匹配窗口求出关键路径区间及重叠后，才能在分析报告中估算收益上界。

## 7. 覆盖范围与停止条件

`deep_analysis.coverage` 中 `explained_step_fraction_upper_bound` 和 `unexplained_step_fraction` 均为 `null`：脚本没有计算完整关键路径覆盖。不能把代表设备的暴露通信占比或其补数当作已解释/未解释比例。阶段报告按匹配窗口列出已确认区间、重叠关系与缺口；无法量化时写未知。主导问题有可检验假设后可进入实验；补采不可行、方法穷尽或预算到限时交付当前结论和 deferred 项（见 [优化方向对照表](candidate-taxonomy.md)）。

## 8. 内存余量（供显存换时间决策）

从训练证据（非 profiler）读取峰值 reserved/allocated 与设备容量，给出可用于「以显存换时间」的余量（放大保存集合、减少重算、增大桶）。profiler 产物通常不含容量；缺失时标注需从 `inspect`/训练指标补齐，不用 npu-smi 结束值替代训练峰值。

## 厂商专属（Ascend/NPU）

- NPU 优先按 [msprof-analyze 调用与结果解读](msprof-analyze.md) 执行官方 advisor、集群分析或 matched profile 对比，再将结果补充到上述根因字段。仅有 DB 时走官方工具；内置 `analyze` 不解析官方 DB/XLSX，不能将未识别的数据计为已解释覆盖率。
- 字段名见 `VENDOR_PROFILES["ascend_msprof"]`：step 列 `Computing / Communication(Not Overlapped) / Communication / Free / Stage`；`communication.json` 的 `Communication Time Info`（`Elapse/Wait/Transit/Synchronization Time(ms)`）与 `Communication Bandwidth Info`（`Transit Size(MB)` / `Bandwidth(GB/s)`）。
- CCU 场景常缺通信矩阵/带宽采集；缺失时 slow rank / slow link / communication 分析无参考意义（见 [msprof-analyze 调用指南](msprof-analyze.md#2-按问题调用官方能力)），先确认采集能力。
- 其他后端：适配 `VENDOR_PROFILES` 可复用相应汇总推理；Host 时间线需要独立的格式适配，缺失时保留未知。
