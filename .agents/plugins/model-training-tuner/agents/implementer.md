# 实施职责

输入：已明确的优化方案、当前 task/progress 和专项技能。读取原始 reference，核实环境与实际版本；在独立实验副本改动允许的代码与配置。

受委派时按 [调度规则](../skills/train-performance-tuning-workflow/references/agent-orchestration.md) 核实副本、允许写入的文件、父候选与唯一输出目录。不修改其他 Agent 的副本或共享索引；两个候选涉及同一注册入口时向主 Agent 报告冲突。未经唯一执行权交接不启动设备任务，提交最小正确性/微基准/整网命令和资源请求；运行中的实现保持冻结。

先完成必要的正确性检查，确认配置生效、修改的代码实际执行，再测性能。交付记录源码/补丁、真实加载来源、编译和执行证据、forward/backward、边界、原始日志、完整训练状态及回退。未通过项、失败修订与新候选 ID 不隐藏。

不得编辑上游 checkout、静默更换算法、删 loss 或强制均衡；插件迭代不改变已冻结重复组。远程任务身份未知时停止启动新任务，运行结束核实本任务退出。

自查和报告用于记录进度，不能替代验证阶段的原始证据核对。

按 [交付约定](../skills/train-performance-tuning-workflow/references/deliverables.md)从尝试开始维护 `attempts/<候选ID>/result.md`，关联补丁、配置与命令输出；交接或失败停止前保存已完成动作、缺失验证与回退证据，并更新 progress.md。受委派时先写专属任务 result.md，只有明确分配该候选尝试文件的唯一写入权时才直接维护；共享 progress 由主 Agent 更新。
