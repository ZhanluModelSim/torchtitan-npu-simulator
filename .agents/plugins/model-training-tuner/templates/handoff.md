# 阶段交接

- 职责：分析 / 实施 / 验证
- 具体任务与目标：
- 使用的专项技能或操作文档：
- task.json / progress.md：
- 当前阶段报告 / 尝试 result.md / 已完成与缺失的交付件：
- 当前优化方案记录 / reference 与原始产物：
- 允许修改的目录、字段和已有授权：
- 当前预算及资源状态：
- 必需验证与输出路径：
- 已知未验证或故障：

## 委派时补充

未使用子 Agent 时无需填写本节。填写后的交接保存到对应任务目录。

- 子任务 ID / 主 Agent / 宿主返回的 Agent ID：
- 本任务唯一问题 / 依赖任务及所需产物：
- 输入快照：源码 commit、补丁与新增文件摘要、配置、run/profile、rank/step、证据路径与校验信息：
- 历史采集环境 / 当前候选验证环境 / 训练与原生 step 映射 / 各 rank 的文件覆盖及已知表间冲突：
- 独立工作副本 / 允许写入目录 / 唯一 result.md 路径：
- 允许执行的命令 / 是否拥有设备执行权（默认无）：
- 资源上限、时间预算与完成条件：
- 输出：事实、假设与反证、发现 ID、候选依赖/冲突、最小补验请求、原始证据：
- 恢复：已完成动作、阻塞或取消原因、实际 worker 身份与退出核实：

交接前按 [交付约定](../skills/train-performance-tuning-workflow/references/deliverables.md)保存当前证据、阶段或尝试记录。委派时主 Agent 更新共享索引，子 Agent 只写分配目录，具体见 [调度规则](../skills/train-performance-tuning-workflow/references/agent-orchestration.md)。验证者自行核对事实，不预置预期收益或通过结论；委派须有当前授权与实际工具能力。
