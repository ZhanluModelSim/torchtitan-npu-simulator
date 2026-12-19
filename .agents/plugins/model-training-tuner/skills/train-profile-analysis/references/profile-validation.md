# Profiling 完整性校验与恢复

所有 profiling 深入分析的前置步骤。按目标分析范围判断可用性，不要求所有导出格式同时存在，也不把单 rank 抽查通过当作整个集群完整。

## 1. 校验采集、身份与解析内容

先定位真实采集根目录和同次运行的各 rank。`*_ascend_pt` 是 TorchNPU 框架采集，内部的 `PROF_*` 是其原始设备数据，不能因此误判成独立 msprof 采集；`*_ascend_ms` 和独立 `PROF_*` 使用对应框架或 CANN 解析器，不交给 PyTorch 脚本。

| 检查项 | 需要核对的证据 | 缺失或异常时 |
| --- | --- | --- |
| 采集完成 | 进程/日志、profiler stop/flush、框架 `profiler_info.json` 或 `profiler_info_<rank>.json`；独立 msprof 的设备 `end_info.*` | 先确认是否仍在写入或回传不全。缺元信息是未正常结束的线索，不单凭文件缺失断言训练中断；已确认未完成的窗口不可用于完整 step 结论 |
| 运行身份与覆盖 | run/源码、预期 rank 集合、元信息 rank/device 映射、训练绝对 step 与 profiler step 的对应、稳态窗口 | 查缺 rank、重复 rank、混入旧批次和截断 step；集群分析逐 rank 校验目录与必要文件，只有有效子集时明确范围 |
| 采集能力 | export_type、profiler level、活动设备、record_shapes、with_stack/modules、profile_memory 及实际字段 | 区分未采集与未解析；不能靠重解析生成未采集的栈、内存或通信带宽 |
| Text 产物 | `ASCEND_PROFILER_OUTPUT/trace_view.json`、`kernel_details.csv` 及目标问题所需的 step/通信文件 | 检查 JSON 可解析、CSV 表头与有效事件行、时间单位、目标 step 的事件范围；空文件、只有表头或缺设备事件不算通过 |
| DB 产物 | `ascend_pytorch_profiler_*.db`、按任务需要的 `analysis.db`；保留相关 WAL 文件 | 只读打开，检查数据库完整性、真实 schema、关键表非空及目标窗口事件。只读可打开不等于满足分析需求 |
| 分析范围 | 计算需设备事件，源码归因需框架关联，通信需对应组/rank/step，内存需相应记录 | 分别标明可用范围；独立 msprof 通常缺框架事件，不能伪造源码关联。缺某种导出格式不等于另一格式无效 |

`op_statistic.csv` 等聚合表不能证明 timeline 完整。已导出的 step/事件需与采集计划和日志交叉核对，不把 warmup、解析尾部开销或半个 step 纳入稳态分析。校验新产物时也要排除旧解析结果残留造成的假完整。

对经过筛选或裁剪的导出，按 [跨产物核对](evidence-reconciliation.md) 检查 manifest、训练/原生 step 映射、边界裁剪和缺失 flow。每类文件分别记覆盖范围；通信 JSON 的事件数量、时间与 DB/时间线冲突时，不以 JSON 汇总排名生成收益假设。先查冲突在原始文件中是否已存在。

训练长时间无进展、只剩同步等待或 profile 未正常结束时，先按 [运行故障诊断](../../train-debugging/references/runtime-debugging.md)检查本次各 rank 的 CANN 日志。设备 OOM 可能没有 Python traceback，却让其他 rank 持续等待；故障后的 Free、通信等待和不完整 step 不能用于性能根因或收益判断。离线解析只能恢复已有采集，不能补全故障中未执行的 step，也不能仅因缺 profile 自动重启同一失败训练。

### 完整不代表具有代表性

将 profiler step、训练 optimizer step、GA microstep 和 resume 偏移的对应写清。多机本地 `Device_id=0` 不代表同一个设备；保留采集来源、全局 rank、同次 run 和通信组，不能把多个文件中的同号设备覆盖或按各自不同窗口的中位数判断快慢卡。跨主机绝对时间需时钟校准证据；没有校准时只比较可匹配 step 的时长与有依据的 collective 顺序，不直接相减时间戳。

将 profile 窗口与无 profiler 的同工作量窗口比较，记录 step 分布、CPU 下发和 Free 是否因采集显著变化。官方记录了 Level2 采集造成通信下发阻塞和大段 Free 的情况；发现这种差异时，优先用满足问题所需的较低采集级别复核，再对局部热点补 shape/stack 或硬件计数器。[MindStudio 采集膨胀说明](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/practicalcases/GeneralPerformanceIssue/toolsample6_046.html)

若低开销窗口无法重现 host 空隙，原结论标为「受采集扰动，待确认」，不能直接建议绑核/图化。反之，较低级别可能根本没有采集通信细节；默认填充的 0 不等于真实无等待或无限带宽。根据采集能力核实缺省字段，再按目标问题决定补采。完整性、代表性、可归因范围分别记录。

## 2. 先恢复已有数据，再决定重采

| 情况 | 下一动作 |
| --- | --- |
| 采集或解析仍在运行 | 核实任务身份并等待完成，不对正在写入的文件重解析或判缺失 |
| 原端文件齐全，只是回传缺失 | 使用已有 collect/文件回传机制恢复原层级，复核大小、校验信息与可读性，不重启训练 |
| 原始数据完整，但没有解析目录、导出不全或解析报错 | 修复解析环境后，对工作副本运行离线解析，再执行完整性校验 |
| 采集未正常结束、原始数据损坏/丢失，或必需 rank/step/字段从未采集 | 记录不可恢复范围，修正采集设置后重采所需窗口 |
| 硬件/版本本身不支持某字段 | 保留能力限制，选其他证据或缩小结论范围，不循环重采 |

一次修复后仍失败，先依据错误区分路径发现、版本、CANN 环境、磁盘空间和原始数据问题。有具体修复才重试同一解析；没有新条件时不无限重跑，也不自动把解析失败归因于模型。

若存在 `analyse.done`、外层退出码为 0，但时间线未闭合或没有设备事件，继续检查 `msprof` 子进程的输出。实际遇到过 `msprof_analysis.so` 缺少 `libsqlite3.so`，子进程失败却未向外层传递错误的情况。按当前 CANN 安装位置检查动态库依赖，在独立分析进程中修正库搜索路径，再从原始数据副本重新导出；不要仅补上 JSON 结束符，或把残留的框架事件当成完整时间线。训练环境保持原样。

## 3. 使用本仓脚本离线解析 TorchNPU 数据

使用与采集数据兼容的 TorchNPU/CANN 环境，按实际 launcher 加载 CANN 环境，并确认所需 `msprof` 可用。`msprof` 是原始数据解析所需的 CANN 工具，`msprof-analyze` 是后续诊断工具，两者不可互相替代。

`TUNER_TRAIN_REPO` 指向包含 `scripts/parse_profiling_data.py` 的训练仓，不是插件安装根目录；`TUNER_PARSE_PYTHON` 是该解析环境的解释器。该脚本在输入目录内生成解析结果，没有独立输出参数，因此先保存原始证据及已有导出，将所需完整 rank 目录复制到本次 session 的独立工作目录，令 `TUNER_PROFILE_WORKCOPY` 指向该副本。保留原始 `PROF_*`、框架数据、元信息与目录层级；只有 CSV/DB 导出而无原始数据时不能借此重建采集。

```bash
"$TUNER_PARSE_PYTHON" "$TUNER_TRAIN_REPO/scripts/parse_profiling_data.py" "$TUNER_PROFILE_WORKCOPY"
```

已核对脚本接受一个位置路径：单个 `*_ascend_pt`、其直接父目录，或含 `profiling_data/*_ascend_pt` 的目录。它不递归搜索任意深度；报未找到时先定位真实目录。脚本导入 `torch_npu` 后逐目录调用 `torch_npu.profiler.profiler.analyse(profiler_path=...)`，不要把 `--help` 当成无依赖的帮助检查，也不传入不存在的输出参数。

保存解释器、包版本、输入来源/副本位置、命令、退出码、stdout/stderr 和输出清单。逐 rank 核对实际完成情况，异常退出可能留下部分产物；退出码 0 也必须重新执行第 1 节的内容与窗口检查，再把后续分析输入指向已验证的新产物。脚本缺失时可定位匹配仓库中的同一实现或已核实的框架解析入口，不声称插件自带该脚本。

## 4. 必要时重新采集并交付状态

重采前明确缺的是什么以及对应设置：所需 rank、稳态完整 step、导出格式、profiler level、shape/stack/memory。保持训练语义与学习率总步数等基线条件，使用新的 profile run/输出目录；不能将旧、新运行的 rank 拼成一次完整集群。

完整调优已授权采集且资源、目标环境明确时继续重采；仅离线分析、缺训练入口、目标服务器未指定或预算不足时，按现有任务边界交付补采条件，不擅自启动训练。远程目标与 NPU 占用检查遵守仓库规则。重采后重新校验，而不是直接进入 Advisor。

在已有原始产物索引与阶段报告中记录类型、run/rank/step、采集配置、完成证据、缺失项、修复/重采动作及日志，按范围标注「可分析」「待解析」「采集不完整」或「有限分析」。这些是人工诊断记录，不是 CLI 新增状态或自动校验结果。阻断某一分析的缺口解决前，不输出该范围的完整根因或收益结论。
