---
name: memory-snapshot-analysis
description: "分析 PyTorch/TorchTitan/TorchTitan-NPU 的 memory snapshot（.pickle），定位显存峰值、等待释放块、异常保留与 OOM 现场，并结合源码生成交互式报告和内存曲线。当用户提到显存快照、.pickle、_dump_snapshot、OOM 现场分析、显存泄漏/碎片排查、多步快照对比，或需要采集并分析分配器快照时使用；不用于纯训练日志作图或无快照时的显存参数调优。"
---

# Memory Snapshot Analysis

分析 PyTorch、torchtitan 或 torchtitan-npu 产生的分配器快照，定位峰值、等待释放块和 OOM 现场。每次分析一个设备的 trace，结合采集版本的源码与有效配置解释分配用途、生命周期和异常保留。

## 输入与快速开始

- 仅加载可信来源的 `.pickle`，反序列化可能执行代码。
- 输入包含 `segments`。所选设备的每个 segment 需提供 `total_size`、`allocated_size`、`active_size` 和 `blocks`。
- 有可回放的 `device_traces` 时分析记录期间的峰值和事件。缺少回放历史时仅分析 segments 末态。
- 已有快照优先分析。需要补采时，按[定位流程与常见问题表](references/diagnosis.md)选择区间，并保留运行版本、启动参数和日志。

在仓库根目录执行：

```bash
python .agents/skills/memory-snapshot-analysis/scripts/analyze_memory_snapshot.py \
  /path/to/000000_step_5.pickle --output-dir /path/to/analysis
```

| 选项 | 用途 |
| --- | --- |
| `--trace-index` | 从 0 开始选择非空 trace。JSON 的 `trace_index` 是原始设备索引 |
| `--prefix` | 设置文件名前缀，默认取快照文件名。比较多份快照时使用不同前缀或输出目录 |
| `--max-points` | 调整 CSV 和交互图的降采样桶数，默认 20000 |
| `--weight-baseline-bytes` | 用已知的分配器字节数覆盖推断的权重基线，并保留测量依据 |
| `--rules` | 用自定义有序 JSON 规则替换默认分类，格式见[报告与统计口径](references/report.md) |
| `--no-plot` | 跳过依赖 Matplotlib 的静态 PNG，仍生成 HTML 报告 |
| `--source-review` | 合入实际源码、配置与趋势核验的 UTF-8 Markdown |

例如在一个输出目录中区分多步快照，按需选择第二个非空 trace：

```bash
python .agents/skills/memory-snapshot-analysis/scripts/analyze_memory_snapshot.py \
  /path/to/000000_step_5.pickle --output-dir /path/to/analysis \
  --trace-index 1 --prefix step_5 --no-plot
```

选择的 trace 需在待比较的快照中指向同一原始设备。仅有一个非空 trace 时使用默认值。

## 分析产物

| 文件 | 使用方式 |
| --- | --- |
| `<prefix>_analysis.html` | 离线查看分类与分配流曲线，选中事件查看分配或 OOM 明细 |
| `<prefix>_analysis.md` | 阅读主要发现、逐曲线说明、核验结果与排查建议 |
| `<prefix>_analysis.json` | 查看全量回放统计、分配栈、末态分类和 OOM 记录 |
| `<prefix>_timeline.csv` | 核对采样事件、分类激活内存和 reserved 的字节值 |
| `<prefix>_timeline.png` | 查看堆叠总览、类别曲线与小量级类别放大图 |

## 定位流程

### 1. 确认设备、区间和统计可信度

核对 rank/device、训练阶段、运行版本、输入规模和有效配置。若选中设备没有匹配的 segment，结合警告和 trace 判断设备是否选错，或该设备在快照结束前已释放全部 segment。

- 检查历史是否截断或累计，核对重复分配、未配对释放、地址复用及回放与最终 segments 的差值。
- 横轴使用分配器事件序号。用 CSV 的 `trace_event_index` 对应原始 trace，用日志或 profiler 边界确认训练阶段。
- 中文报告将 allocator 的 active 称为「激活内存」，包含权重、梯度、优化器状态、激活张量和临时缓冲区。权重基线单列，分类曲线统计基线之外的激活内存。
- 末态 active 包含 `active_allocated` 与 `active_awaiting_free`，并兼容旧名 `active_pending_free`。分配在 `free_requested` 后仍占用内存，到 `free_completed` 才从回放中扣除。
- `PTA reserved` 是分配器持有量，包含 active 与缓存。历史不可用时只给出有依据的末态。设备总占用需要独立测量，active 与 reserved 的差值只用于排查缓存和碎片。

### 2. 解释曲线、总峰值和 OOM

对每条可见曲线给出它覆盖的分配范围、本次的峰值字节与事件、峰后回落或末态，以及在总峰值处的贡献。用 `timeline.category_peaks` 和 `timeline.category_dynamics` 核对全量统计。各类别自身高水位可能出现在不同事件，总峰值以同一事件的存活分配为准。

- **总峰值** 从 `dynamic_peak.top_allocations` 查同时存活的大分配，并结合调用栈核对来源。
- **快照末态** 从 JSON 的 `top_final_allocations` 查 segments 中的 active block。通过 `top_replay_final_allocations` 对照回放末态。
- **OOM 现场** 从 `oom_events` 查失败请求大小、申请栈、可选的 `device_free`，以及 `state_before` 中的回放占用和等待释放量。OOM 点降采样后仍保留，失败请求对成功分配计数、active 和 reserved 的增量均为零。
- **证据边界** OOM 前状态受回放历史限制。区分失败瞬间的回放与最终 segments。碎片判断需要失败时的块布局，设备外部占用需要独立测量。

### 3. 用实际源码和配置解释占用

沿主要峰值贡献、末态大块和未归类分配的调用栈定位采集版本的代码。用实际启动参数、展开后的配置或日志确认生效路径。记录「字节和事件 → 文件与符号 → 有效配置 → 创建、复用或释放时机」。

| 占用 | 优先核对 |
| --- | --- |
| 权重与梯度 | 参数 shard、dtype、共享 storage、梯度累积与清零 |
| 优化器 | 首步状态初始化、分片或卸载、更新临时量 |
| 激活与计算工作区 | microbatch、序列长度、shape/dtype、重计算范围与算子实现 |
| 参数聚合与 token 路由 | 参数分组、预取、reshard、分发和合并。实际跨卡通信需核对并行配置或 profiler |
| 未知占用 | 栈缺失、等待释放、回放差值及分配器外部测量 |

缺少对应版本、调用栈或有效配置时，列出已检查的材料与未确认的用途，保留未知归因。

### 4. 比较同阶段快照

同一运行内固定 rank/device、输入规模、有效配置与采集阶段，优先比较预热后的多个 step。逐份列出末态 active、reserved、等待释放量和主要类别的绝对变化。

| JSON 字段 | 核对内容 |
| --- | --- |
| `snapshot.active_bytes`、`snapshot.reserved_bytes` | 同阶段的激活内存与分配器持有量 |
| `final_active.by_category`、`snapshot.pending_free_bytes` | 末态主要类别与等待释放量 |
| `dynamic_peak.bytes`、`dynamic_peak.by_category` | 当前记录区间的高水位及同一事件的类别构成 |
| `replay.unmatched_free_completed`、`replay.pending_free_requested` | 未配对释放或尚未完成的释放请求 |

累计 trace 给出记录区间高水位。要比较逐 step 峰值，先确认各步事件边界并保留区间起点的存活分配。分别判断是否有可疑保留，以及证据是否足以证明泄漏。排除输入变化、合法状态增长、等待释放和采集差异后，再追踪新增存活分配及其引用持有路径。

## 生成报告与验收

将源码、配置、趋势判断、证据缺口和建议写入 `source_review.md`，再生成最终报告：

```bash
python .agents/skills/memory-snapshot-analysis/scripts/analyze_memory_snapshot.py \
  /path/to/000000_step_5.pickle --output-dir /path/to/analysis \
  --source-review /path/to/analysis/source_review.md
```

- 优化建议按「具体观测 → 代码依据 → 单一改动 → 判定指标」记录。比较同阶段占用、总峰值、吞吐及 `loss` / `grad_norm`，明确实验状态。
- 核对各曲线引用的事件、字节数和回落量与 JSON/CSV 一致。检查 JSON 的 `top_final_allocations` 来自 segments 中的 active block，末态分类之和等于 active。
- 核对源码位置、有效配置和证据限制。交付关键结论、报告与曲线链接，完整调用栈保留在 JSON。
- 修改脚本或默认分类规则时，按[分析器回归检查](references/validation.md)验证时间线、绘图、等待释放和 OOM。

## 按需查阅

采集命令、现场选择与 12 类常见问题见[定位指南](references/diagnosis.md)。图表交互、reserved 回放、分类证据及权重基线见[报告与统计口径](references/report.md)。
