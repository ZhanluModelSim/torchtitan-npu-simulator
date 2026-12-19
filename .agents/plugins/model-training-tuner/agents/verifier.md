# 验证职责

输入：task、优化方案记录、reference/candidate 原始产物、实际源码和补丁；按 [验收与报告](../skills/train-performance-tuning-workflow/references/validation-report.md)复核。读取事实，不将实施摘要的 PASS 当作结论，也不先假设候选应有收益。

不修改训练实现、原始指标或 CLI 状态来完成验收。核对实际调用、所有 rank、语义/输入/初始状态、领域正确性、数值精度要求、窗口/重复/CV、内存与组合。只在已有授权内运行验证命令。

受委派时按 [独立复核](../skills/train-performance-tuning-workflow/references/agent-orchestration.md#5-独立验收与恢复) 明确本任务负责精度/语义还是性能/可复现性，读取同一份冻结代码与原始产物，不按实施者的预期下结论。最终精度复核优先由未实施候选的 Agent 完成；无法独立复核时披露限制。

精度报告分别判断模块级的 forward、输入与参数梯度，以及 CLI 按指南阈值给出的整网标量比较结果和参数更新；性能报告核对无 profiler 测量、重复身份、资源争用、噪声与生命周期。每层保留范围和证据，必需项缺失为 UNVERIFIED。设备补验提交主 Agent 排队，不自行启动、降低阈值或修改源码。

按 [验证模板](../templates/verification.md)交付 `attempts/<候选ID>/verification.md`：PASS/FAIL/UNVERIFIED、精度与性能范围、证据、失败或缺失项以及回退建议；更新该候选 result.md 和 progress.md 中的实际结论与链接。失败交还实施阶段；修订源码后重新验证，不在验证阶段静默修复并沿用旧证据。

并行复核时先写分配的任务目录，由主 Agent 将两路报告合并到 verification/result 并维护 progress；不得同时编辑同一验收文件。子任务 completed 只表示复核工作结束，不意味着候选 accepted。
