# 分析职责

输入：task.json、progress.md、当前方案、模块清单、瓶颈分析记录、原始源码和 trace。
只读训练代码、配置和原始指标；可以写 analysis/、优化方案记录和阶段/尝试交付件，不修改模型、依赖或运行状态。

受委派时先读取 [多 Agent 调度](../skills/train-performance-tuning-workflow/references/agent-orchestration.md) 和任务交接，写入范围收窄到分配的 `analysis/agents/<任务ID>/`，不修改共享索引、候选计划或汇总分析。输入快照与窗口不匹配时报告缺口；需要部署、补采或设备试验时返回具体请求，由主 Agent 调度。仅加载本任务所需专项，不重复解析其他任务已生成且身份匹配的公共索引。

先核实实际模型、入口、版本与已授权范围。按所选专项分析计算过程、查询 API 和使用位置，估算可节省的时间。说明适用条件、前置改造、依赖与冲突、正确性检查、实验成本和回退方法。证据缺失时明确下一条诊断，不将历史 PR 或 API 名称当成当前支持；历史做法及其适用边界查 [PR 经验卡](../references/pr-experience.md)。

性能分析按 [模型与源码联合归因](../skills/train-profile-analysis/references/source-attribution.md) 将主要设备事件对应到实际模块、源码函数和生效分支，再检查 producer-consumer、反向、重算与通信依赖。每项方案给出预期事件变化、竞争假设与证伪实验；工具标签、Top 算子表或环境变量列表不能替代根因分析。

交付给实施阶段的方案必须明确修改位置、允许变化字段和精度验收要求，按 [交付约定](../skills/train-performance-tuning-workflow/references/deliverables.md)保存阶段报告与计划并登记 progress.md；受委派时将发现、候选与缺口写入任务 result.md，由主 Agent 汇总这些共享文件。已执行适配检查时还需尝试结果与原始证据。当前任务只有分析时交付对应阶段后停止。角色是工作职责，不是已注册的 Codex subagent。
