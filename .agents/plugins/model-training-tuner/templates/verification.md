# 训练候选验证记录

已执行验证时保存到 `attempts/<候选ID>/verification.md`，每轮追加检查与证据，保留历史失败；未执行项写明原因。结果同时链接到该候选的 result.md 和 progress.md。

- 验证时间（带时区）/ 对应阶段报告与尝试结果：
- 复核者与分工 / 是否独立于实施者 / 子任务报告与输入快照（未委派时注明）：
- 候选 / reference / 源码与配置证据：
- 修改路径是否实际执行 / 具体调用证据：
- 全 rank、实际 optimizer / AC / 并行组：
- 模型、目标、样本、初始状态与有效 batch 是否与基线一致：
- 算子 forward/backward / dtype、stride、边界 / 梯度传递与使用位置：
- 未截断 loss、grad_norm、样本与输入指纹 / 精度等级：
- 数值近似指标及结果（改变数值路径时，mean_ae、max_re、mean_re）：
- 精度对比曲线图片路径 / 参与比较的运行 ID / step 范围：
- 无 profiler 的重复数、窗口、缓存与编译稳定证据：
- 吞吐均值、CV、接受门槛、峰值显存 / 原始与最佳参考：
- 固定工作量端到端 / 编译、数据、optimizer、checkpoint 完成：
- 组合、关键消融、dynamic batch、真实路由、resume：
- PASS / FAIL / UNVERIFIED（限定所验证范围）：
- 失败原因、回退、未知项与下一动作：

| 验证层 | reference / candidate 原始证据 | 判据 / 覆盖范围 | PASS / FAIL / UNVERIFIED，或不适用原因 |
| --- | --- | --- | --- |
| 算子 forward / 输入与参数梯度 | | | |
| 整网未截断 loss、grad_norm / 参数更新 | | | |
| 无 profiler 性能 / 固定工作量 | | | |

并行复核先写各自任务目录，主 Agent 汇总此文件。必需层 FAIL 或 UNVERIFIED 不得由另一层 PASS 覆盖；缺失设备验证统一排队。

记录固定 rank、第 11–20 步每个打屏 tps、窗口均值和原始日志；组平均、基线 CV、实际重复次数及性能判定另列。单次初筛可标 screened 并继续组合；只有最终集成独立 3 次、专项正确性检查和 CLI compare 均通过，才能标为 accepted。单次、smoke、算子微基准测试或 exact_scalars 不代表全部中间张量、生产收敛及完整生命周期通过。
