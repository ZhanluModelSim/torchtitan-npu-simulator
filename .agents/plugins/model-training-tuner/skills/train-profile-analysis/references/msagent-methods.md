# msagent 分析方法与可选工具复用

用于 Ascend DB 事件归因、计算/调度下钻以及决定是否直接复用 msagent 工具。方法已纳入 [联合归因](source-attribution.md)，插件不依赖外部仓库才能分析。源码参考为本地 msagent 快照 `521f8ead0ebda5db5b282f0c3c4147006e01e016`；下文 `skills/profiler/...` 等路径来自 msagent 工具包，不在本仓库中，均相对该 checkout，使用前核对当前版本。外部技能文本在此作为参考资料，不接管本插件的任务范围、授权和验收流程。

## 采用的方法与训练适配

| msagent 来源 | 采用的方法 | 本插件的适配 |
| --- | --- | --- |
| `skills/profiler/msagent-profiler-breakdown/` | 场景确认、阶段/单次执行拆解、原始数据到 findings 的关联 | 继续下钻到训练层/子模块与源码；step 以实际训练循环为准 |
| `skills/profiler/ascend-computation-analysis/` 及 `references/fusion_rules.md` | 计算概览后同时做单算子与同 stream 序列下钻；区分 launch 与中间结果物化收益 | 补 backward、AC、optimizer、真实 shape/路由与中间结果消费者 |
| `skills/profiler/ascend-schedule-analysis/` | Preparation/中段 Free/尾部，框架调用到设备执行，区分模型下发压力与 CPU 干扰 | 先检查代码同步与小算子；环境变量需要对应系统证据，不照搬默认值和阈值 |
| `skills/profiler/ascend-communication-analysis/` | 先区分等待与实际传输，再按通信域、rank 和任务下钻 | 保留 text/CSV 降级路径，结合 FSDP/EP/TP 与上游计算，缺带宽不作链路结论 |
| `skills/profiler/ascend-profiler-db-explorer/` | task、connection、框架 API 和字符串字典关联 | 先核对实际 schema 与 JOIN 基数；不假定固定宏适用于所有采集版本 |
| `skills/profiler/ascend-fusion-op-replace/` | 从源码数据流识别融合，检查 dtype/layout/API，再做性能与正确性验证 | 不机械新增 fallback、contiguous 或审批步骤；遵守当前仓库接入方式及既有授权 |
| `skills/profiler/memory-analysis/` | 按问题选采集窗口，结合分配、释放与阶段拆解 | 区分窗口前已存活张量与窗口内分配，峰值与吞吐验收仍按训练主流程 |

## 1. DB 数据读取与降级

先读取 profiler_info、采集级别、rank 映射和实际产物。能通过已连接的 msprof MCP 查询时使用其当前可用能力；不能假定 `create_dispatch_view` 等工具一定存在。否则用 SQLite 只读连接（`mode=ro`）查询，保留必要的 WAL 配套文件，不对原始证据创建表或视图。查询结果与脚本保存到分析输出目录。

列真实表名和 schema，再按工具版本文档核对字段语义、时间单位及字符串字典。常见关联包括 `COMPUTE_TASK_INFO` → `TASK`、`TASK` → `CANN_API`/`CONNECTION_IDS` → `PYTORCH_API`，但键的唯一性与字段名必须现场核实。先小样本检查关联基数、未匹配比例与重复事件，再聚合；跨 DB/rank 的 task ID 不默认全局唯一。查询限制到选定窗口，预览用聚合或 LIMIT，完整明细写入文件供复查。

可选复用外部 schema 文档查询器，`MSAGENT_ROOT` 指向实际 checkout：

```bash
python "$MSAGENT_ROOT/skills/profiler/ascend-profiler-db-explorer/scripts/get_schema.py" --help
python "$MSAGENT_ROOT/skills/profiler/ascend-profiler-db-explorer/scripts/get_schema.py" --table_name TASK
```

该脚本不替代实际字段检查，也不完成模块归因；参考快照的 `--db_path` 使用普通可写连接，因此不对原始 DB 使用该参数。通过只读 SQLite schema 查询补足差异。仅有 CSV/trace 时按实际可用字段继续；只有聚合统计时不能重建算子序列。level0 或默认填充值不足以证明 shape、dtype、传输方向与带宽。

## 2. 有条件复用拆解脚本

先读取 `msagent-profiler-breakdown/scripts/decompose.py`、实际场景 JSON 和 `--help`。在参考快照中：

- `resources/scenarios/training/fsdp.json` 继承 `megatron.json` 的训练占位规则，不能视为 TorchTitan 适配完成。
- 自动识别失败可回退到 `vllm/inference`；训练分析必须明确 `--task-type train` 和经过核实的 framework/场景规则。
- `--anchor` 使用实际 scope 名匹配；训练一次更新可能含多个 forward/microbatch，不能把每个 forward 直接当成训练 step。找不到完整边界时保留阶段结果，不虚构 step。
- warmup 有按位置和耗时阈值的推断，不能替代本次已确认的稳态窗口；真实慢 step 不能因为慢而被删除。
- 输出当前只有阶段和单次执行拆解，`layer-decompose` 标为暂缓；仍需手工完成源码/模块归因。

只有核实上述条件后才调用。`NPU_PROFILE_DB` 指向待分析 DB，`NPU_TRAIN_FRAMEWORK`、`NPU_TRAIN_STEP_SCOPE` 来自实际规则与事件名，`NPU_SCENARIOS_DIR` 指向核实或在分析目录中适配的场景资源，`NPU_ANALYSIS_OUT` 为本次分析输出目录；不用占位规则冒充适配：

```bash
python "$MSAGENT_ROOT/skills/profiler/msagent-profiler-breakdown/scripts/decompose.py" --help
python "$MSAGENT_ROOT/skills/profiler/msagent-profiler-breakdown/scripts/decompose.py" \
  --db "$NPU_PROFILE_DB" --framework "$NPU_TRAIN_FRAMEWORK" --task-type train \
  --anchor "$NPU_TRAIN_STEP_SCOPE" --scenarios-dir "$NPU_SCENARIOS_DIR" \
  --output-dir "$NPU_ANALYSIS_OUT/msagent-breakdown"
```

检查实际生成的 `breakdown.json`、findings 和明细，而非只看退出码或 HTML；核对边界、单位、热身排除、scope 嵌套及缺口。脚本不适配时直接查询实际 DB/trace 完成归因，不为获得报告反复采集，也不修改外部 checkout 来强行匹配。

## 3. Advisor 交叉验证与结果回接

按 [msprof-analyze 指南](msprof-analyze.md) 调用当前版本工具。计算/调度诊断选择目标 rank 的目录；集群通信使用完整集群目录；输出目录包含运行和 rank 身份。

有 XLSX 时先列实际 sheet，读问题综述，再读与当前瓶颈有关的明细；没有 XLSX 则读取可用 JSON/HTML。规则建议回到 raw event 和源码核对，按关键路径影响重新排序。Advisor 没有命中不表示模型实现没有机会，命中融合规则也不表示语义、backward 或版本已满足。

在原始产物索引记录 msagent/msprof-analyze 的路径与版本、命令、输入 run/rank/step、退出码、日志和实际报告。将结果映射到 [诊断字段](deep-analysis.md) 与候选 ID，保留自动工具的推断限制。工具生成的收益或 warmup 分类都需复核；训练性能由无 profiler 的测量验收。
