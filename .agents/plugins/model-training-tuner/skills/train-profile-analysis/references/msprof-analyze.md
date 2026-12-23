# 调用 msprof-analyze

[msprof-analyze](https://gitcode.com/Ascend/msprof-analyze) 提供 Ascend profiling 的专家诊断、集群分析和性能对比。NPU 数据优先复用其 CLI 或上游脚本，插件内置分析补充统一诊断字段。

## 1. 确认工具和输入

先按 [完整性与恢复](profile-validation.md) 检查输入。`msprof-analyze` 消费已解析数据；安装它不能替代 TorchNPU/CANN 原始数据解析。先检查分析环境，不要求在训练环境中安装工具，也不因离线分析重启训练：

```bash
msprof-analyze -V
msprof-analyze advisor all --help
msprof-analyze cluster --help
msprof-analyze compare --help
```

工具缺失时先执行安装，再继续分析，不能把「未安装」直接当作跳过理由。激活本任务的分析环境，确认 `python` 与 pip 属于该环境；必要时使用独立虚拟环境，避免更改训练依赖。执行：

```bash
python -m pip install msprof-analyze
python -m pip show msprof-analyze
msprof-analyze -V
msprof-analyze advisor all --help
msprof-analyze cluster --help
msprof-analyze compare --help
```

`python -m pip install msprof-analyze` 等价于在该解释器环境下执行 `pip install msprof-analyze`。安装后命令仍找不到时检查虚拟环境激活和 scripts/bin 的 PATH，不重复向其他 Python 环境安装。记录安装命令、退出码、日志、实际版本和 CLI 路径；安装成功也需核实目标子命令可运行。

如包版本与输入格式不兼容，按官方安装指南与实际错误选择有依据的兼容版本；已有可用版本不盲目升级，源码方式记录 commit。不要为分析升级训练环境中的 torch、torch-npu 或 CANN。网络、权限、依赖或版本原因导致安装失败时，保存具体失败证据，使用可读 trace/CSV 做明确范围的降级分析，不能声称已执行官方分析。

根据任务设置以下变量，路径均指向实际采集产物；输出放在本次 session 的 `analysis/msprof-analyze/` 等独立目录中，避免覆盖原始数据：

| 变量 | 含义 |
| --- | --- |
| `NPU_PROFILE` | 单 rank 的 `*_ascend_pt` 目录；advisor 多 rank 分析可用同次采集的父目录 |
| `NPU_CLUSTER_PROFILE` | 同一次采集的各 rank 目录的共同父目录 |
| `NPU_BASE_PROFILE` / `NPU_CANDIDATE_PROFILE` | 优化前后相同 rank、等价稳态窗口的单 rank 目录 |
| `NPU_ANALYSIS_OUT` | 本次分析结果的保存目录 |

保留原目录层级与 `profiler_info_*.json`，不要把各 rank 的同名 CSV/JSON 平铺覆盖。按元数据核对 rank、step 和采集批次；不混合不同 run，也不把只含 rank0 的数据作为完整集群。

| 输入 | 需要保留的产物与分析边界 |
| --- | --- |
| TorchNPU text | `*_ascend_pt/ASCEND_PROFILER_OUTPUT/` 下按任务保留 `trace_view.json`、`kernel_details.csv`、`op_statistic.csv`；集群通信分析还需 `step_trace_time.csv`、`communication.json`、`communication_matrix.json`，以及 rank 目录下的 `profiler_info_*.json` |
| TorchNPU db | 保留 `ASCEND_PROFILER_OUTPUT/analysis.db`、`ascend_pytorch_profiler_{rank_id}.db` 和 `profiler_info_*.json`；DB 用官方工具分析 |
| 集群通信的精简回传 | 官方允许仅保留原层级下的 `analysis.db` 与 `profiler_info_*.json` 做 cluster 分析；这不满足完整 advisor、算子对比或 timeline 归因的输入需求 |
| 单独回传的 trace/CSV | 可继续用内置 `tune.py analyze`；缺少官方所需文件时明确缺口，不伪造目录或元数据 |

通信带宽与矩阵通常需要采集时使用 `ProfilerLevel.Level1` 或更高；Level0 只能支持集群 step 耗时汇总，不能据此定位慢链路。CANN 8.0.RC1 之前的 advisor 仅支持 text；其他版本配套按工具文档核对，不用猜测的 `-cv` / `-tv` 值掩盖不兼容。

## 2. 按问题调用官方能力

### 总体诊断与计算、调度专项

先执行总体诊断，再根据现有结果选择专项，避免无目的地重复全量分析：

```bash
msprof-analyze advisor all -d "$NPU_PROFILE" -o "$NPU_ANALYSIS_OUT/advisor"
```

计算问题可使用 `advisor computation`，检查 AICPU、动态 shape、Block Dim、算子与融合机会；host 下发问题可使用 `advisor schedule`，检查 GC、编译、同步和可融合序列。两者均使用 `-d`、`-o`，不支持 `-bp`；有标杆数据时使用 `advisor all -bp "$NPU_BASE_PROFILE"`，并核对双方输入范围一致。

普通模式保存 HTML 与 XLSX；文件名通常含 `mstt_advisor_<timestamp>`，具体子目录按实际产物定位，不能只收集终端 Top 条目。先看总体方向，再读算子/API 明细，并回到对应模块和 fwd/bwd/recompute/optimizer 阶段核实。

### 多 rank 通信与慢卡、慢链路

```bash
msprof-analyze cluster -d "$NPU_CLUSTER_PROFILE" -m all -o "$NPU_ANALYSIS_OUT/cluster"
```

结果位于指定输出路径下的 `cluster_analysis_output/`。按版本与导出格式读取 `cluster_analysis.db`，或 `cluster_step_trace_time.csv`、`cluster_communication.json`、`cluster_communication_matrix.json`、`communication_group.json`；可将结果目录导入 MindStudio Insight 查看。不要假定每次同时生成全部格式。

比较同一 step 的 rank/stage 计算、通信、空闲与 bubble，再定位通信域、collective、消息大小、wait/transit 和 LOCAL/HCCS/PCIE/RDMA 链路。仅在相同链路类型与可比消息条件下比较带宽。缺 rank 或 rank 映射 warning 必须保留，受影响结果不能用于完整集群结论。

Ascend 950PR/950DT 的 CCU 场景缺少通信矩阵与通信算子带宽采集能力，官方说明 slow rank、slow link、communication 诊断不具有参考意义。此时使用可用的逐 rank timeline/step 证据，通信根因保持未确认；反复执行 cluster 无法补出未采集字段。

### 优化前后性能对比

```bash
msprof-analyze compare -bp "$NPU_BASE_PROFILE" -d "$NPU_CANDIDATE_PROFILE" -o "$NPU_ANALYSIS_OUT/compare"
```

`-bp` 为基线，`-d` 为待比较数据。双方需匹配输入、配置、rank、profiler 设置与稳态窗口。多 step 数据默认全量比较，需按实际存在的 ID 同时设置 `--base_step` 和 `--comparison_step`；具体开关和格式限制按该版本帮助核对，尤其 text 总体 E2E 不能假定已按 step 裁剪。不要把 profile 内的 step ID 直接当作训练器绝对 step。

读取 `performance_comparison_result_*.xlsx`：先看 `OverallMetrics`，再按差异选择 `OperatorCompareStatistic` / `OperatorCompare`、`KernelCompare`、`CommunicationCompare` 或 `MemoryCompareStatistic`。实际 sheet 取决于输入与开关。融合、图编译或 layout 改变可能导致算子无法一一匹配，需核实同一模块完成的工作，不能把未匹配项直接当作消除的开销。

compare 用于解释差异，收益仍由主流程的无 profiler 重复训练测量确认；内存申请明细也不等于训练峰值 reserved/allocated。

## 3. Agent 输出与源码脚本

已核对的版本中，`advisor all` 和 `cluster` 支持 `--agent`。仅在该版本帮助确认支持后使用，例如：

```bash
mkdir -p "$NPU_ANALYSIS_OUT"
msprof-analyze advisor all -d "$NPU_PROFILE" --agent > "$NPU_ANALYSIS_OUT/advisor-agent.json" 2> "$NPU_ANALYSIS_OUT/advisor-agent.stderr.log"
```

Agent 模式按结构化输出工作，不假设同时生成 HTML/XLSX；需要可视化报告时使用普通模式。检查退出码、JSON 的 `status` / `code` / `message`、实际分析项和 `log_path`，将日志一并归档。部分 advisor 入口会捕获异常并仅记日志，不能只凭退出码 0 判定分析成功。已核对的 compare CLI 没有 `--agent`，不要给所有子命令统一追加该参数。

需要直接调用脚本时，先在独立分析环境安装所选源码版本及依赖，设置 `MSPROF_ANALYZE_SOURCE` 为其 checkout 根目录，再使用实际存在的入口：

```bash
python "$MSPROF_ANALYZE_SOURCE/msprof_analyze/cluster_analyse/cluster_analysis.py" -d "$NPU_CLUSTER_PROFILE" -m all -o "$NPU_ANALYSIS_OUT/cluster"
python "$MSPROF_ANALYZE_SOURCE/msprof_analyze/compare_tools/performance_compare.py" "$NPU_BASE_PROFILE" "$NPU_CANDIDATE_PROFILE" --output_path "$NPU_ANALYSIS_OUT/compare"
```

compare 脚本使用「基线、待比较数据」两个位置参数，不能照搬 CLI 的 `-bp` / `-d`。优先使用正式 CLI；升级后重新核对入口与参数。不要把上游源码复制进插件，也不默认添加 `--force` 绕过工具检查。

## 4. 回接插件诊断

本节在 [Profiling 分析](../SKILL.md) 第 5 步完成时间线定位后执行。在原始产物索引记录工具版本/commit、完整 argv、输入 run/step/rank/格式、退出码、stdout/stderr、报告及日志实际路径。普通模式也需检查 warning、错误和报告内容；缺输入、规则跳过、未匹配项均不等于无瓶颈。

把官方发现写入 `analysis/bottlenecks.md`，按[瓶颈分析模板](../../../templates/bottlenecks.md)的字段补齐。官方原始测量作为当前运行证据，规则推荐作为待验证假设：得到时间线证据支持的建议并入对应发现，其余保持未确认并记录原因，不直接变成已排序的优化候选。

按 [证据核对](evidence-reconciliation.md) 检查规则版本与输入版本是否匹配、数据库实际表和 rank/step 行是否齐全。API 规则可能仍显示 CLI 默认的旧 CANN/Torch 版本，`--agent` 的表清单也不一定列出所有已生成表；都需读取原产物核实。累计融合序列和 AI CPU 任务耗时可能相互重叠，不能将它们相加为整网收益或直接执行「避免所有 AI CPU 算子」之类通用建议。

内置 `tune.py analyze` 不读取官方生成的 DB/XLSX，也不把上述输出自动转换成 `deep_analysis`。对其支持的原始 text 产物可继续运行；官方报告中的补充证据需在诊断中显式引用。两者结论不一致时先核对采样窗口、rank 映射、单位、重叠计算和缺失字段。

## 官方依据

- [Advisor 使用指南](https://github.com/Ascend/msprof-analyze/blob/639eb8702c1884813dfab59ddb371f7838caab6d/docs/zh/user_guide/advisor_instruct.md)
- [集群分析使用指南](https://github.com/Ascend/msprof-analyze/blob/639eb8702c1884813dfab59ddb371f7838caab6d/docs/zh/user_guide/cluster_analyse_instruct.md)
- [性能比对使用指南](https://github.com/Ascend/msprof-analyze/blob/639eb8702c1884813dfab59ddb371f7838caab6d/docs/zh/user_guide/compare_tool_instruct.md)
- [CLI 注册与参数源码](https://github.com/Ascend/msprof-analyze/tree/639eb8702c1884813dfab59ddb371f7838caab6d/msprof_analyze/cli)
