# 优化方案记录

保存到 `plans/<候选ID>.md`；开始实际尝试时建立 `attempts/<候选ID>/result.md`。此处保存计划，实际执行和验证详情引用尝试交付件。

## 假设与适用性

- 不可变候选 ID / 派生来源：
- 阶段报告 / 尝试结果 / 验证记录路径（未尝试时写原因）：
- 主瓶颈 / profile 的 run、step、rank、代码版本：
- 发现 ID / 设备事件到框架 scope、模块实例与源码的关联证据：
- 模块、forward/backward/recompute/optimizer 路径：
- 当前耗时、可优化区间 / 重叠限制：
- 对应瓶颈 / [可选优化方向](../skills/train-profile-analysis/references/candidate-taxonomy.md)：
- 预期机制 / 局部可节省时间 / gain 上界估算及未知项：
- 竞争假设 / 最小区分实验 / 推翻当前假设的结果：
- 风险与数值影响 / 实现成本 / 验收标准：
- 适用 shape、dtype、stride、layout、动态 metadata：
- API/源码能力证据 / 当前设备与版本：
- 算子候选的 torch_npu/CANN 检索范围、缺失或截断 / operator-search.md：
- Python 入口、注册、底层接口及反向路径 / 需前置改造：
- 依赖 / 互斥 / 当前最佳组合：
- 来源子任务与汇总发现 ID（如适用）/ 同一瓶颈的替代方案 / 已去重的关键路径区间：

## 实施方案

- 修改文件与接入方式：
- 具体函数与生效分支 / 原数据流与目标数据流 / 必须保留的依赖：
- 预期 trace 变化（调用次数、物化、重放、暴露等待等）/ 新增开销：
- candidate.json / reference / allowed_changes：
- 必须保持不变的训练设置：
- 数值路径是否变化 / 事先约定的验收：
- 使用中间张量的其他模块 / backward / alias / RNG：
- 实际生效证据与回退方法：
- 准备、算子微基准测试、整网和回传预算：
- 最低成本的淘汰检查 / 已知失败约束与重新尝试条件 / 为最终重复预留的预算：

## 验证记录

| 运行或诊断 | 来源与实际配置 | 精度级别 | 性能范围 | 内存 | 原始证据 |
| --- | --- | --- | --- | --- | --- |

## 结论

- measurement_stage：screen（单次初筛）/ final（新 ID，独立 3 次，reference=baseline）
- pending / diagnosing / implemented / screened / accepted / rejected / deferred：
- CLI compare 输出：
- 尝试结果与原始产物索引 / 未尝试原因：
- 保留或拒绝原因：
- 回退是否完成 / 远程 worker 是否核实退出：
- 派生候选与下一动作：
