# NPU 训练诊断入口

用于 Ascend 训练基线和第一轮 profiling 分析。先确认环境与观测可信，再按主导区间进入专项；不将经验阈值、历史收益或一组环境变量作为默认优化方案。执行前按目标 SoC、TorchNPU/CANN 和工具版本核对。

## 基线前排除测量条件变化

将下列证据写入已有基线报告，不额外创建重复清单：

| 核对项 | 具体证据与处理 |
| --- | --- |
| 软件与硬件身份 | SoC 型号、卡数、driver/firmware、CANN runtime/OPP、Torch/TorchNPU、实际导入的扩展和编译 backend；不能只看 wheel 版本。软件配套调整作为独立实验，调整后重建基线 |
| 调试与采集残留 | 实际 worker 的 `ASCEND_LAUNCH_BLOCKING`、profiler、dump、数值 tracing 和同步设置；记录必要的确定性设置。移除诊断开销后重新测基线，不能把取消调试当作模型优化收益 |
| 资源与拓扑 | 设备占用、设备状态/温度/频率、NPU 到 CPU/NUMA 的映射、容器允许的 CPU 集合与 CPU 配额、线程实际亲和性、host 内存压力；按进程核对，不能仅凭机器总 CPU 空闲判断资源充足 |
| 任务与工作量 | 模型、真实路由、有效 batch/token、padding、aux loss、更新次数、checkpoint/数据缓存；强制 MoE 均衡、synthetic data 只能用于定位，不能冒充真实训练对照 |
| 观测开销 | 逐 step 打屏、标量/输入采集、stack/shape/memory profiler 和诊断 hook 对各组一致；诊断 profile 与无 profiler 性能运行分开 |

`ASCEND_LAUNCH_BLOCKING=1` 强制同步且关闭 task queue；在这种状态下调 `TASK_QUEUE_ENABLE` 不会验证队列收益。恢复异步后的内存峰值也要复测。[TorchNPU 官方说明](https://github.com/Ascend/pytorch/blob/master/docs/zh/api/environment_variable/op_execution/ASCEND_LAUNCH_BLOCKING.md)

## 从证据选择下一步

| 观测 | 能区分原因的检查 | 后续动作 |
| --- | --- | --- |
| Free 多、短 kernel 间有空隙 | 是否是采集膨胀、launch 迟到、已排队依赖、同步还是输入未就绪 | [完整性与扰动校验](../skills/train-profile-analysis/references/profile-validation.md)，再做 [Host 归因](../skills/train-profile-analysis/references/host-data-io.md)；不以 Free 百分比判根因 |
| 设备持续忙但计算慢 | 精确 shape/stride/dtype、Cube/Vector/AI CPU、转换与搬运、真实反向和重算 | [NPU 算子与布局诊断](../skills/train-operator-replacement/references/npu-device-analysis.md)，再检索融合或改数据流 |
| 通信长或慢 rank | 同次运行、同组、同 step 和 collective 的到达、等待、传输；通信前的计算/拷贝/重算与 token skew | [并行分析](../skills/train-parallel-tuning/references/parallel-analysis.md)；先消除上游迟到，再判断链路或 overlap |
| OOM 或为省显存付出重算 | 峰值时刻存活 tensor、allocator 与设备总量差、通信 buffer、预取和 offload 生命周期 | [显存预算](../skills/train-memory-recompute-tuning/references/memory-budget.md)；比较保存/重算/传输的完整成本 |
| eager 下发开销或重编译 | 具体 backend 的训练能力、break/guard、动态路由和外部 JIT | [图诊断](../skills/train-graph-optimization/references/compiler-diagnosis.md)；选择最小训练可用 region |
| 低精度 GEMM 潜在收益 | 硬件支持、实际 fwd/dgrad/wgrad dtype、scale/layout/通信开销和数值近似阈值 | [精度策略](../skills/train-low-precision-training/references/recipe-selection.md)；先确认完整训练链路 |

官方 [MindSpeed-LLM FSDP2 调优实践](https://github.com/Ascend/MindSpeed-LLM/blob/master/docs/zh/pytorch/tuning/fsdp2_backend_performance_optimization.md)可作为 NPU 计算、下发和通信排查入口；其中参数与示例阈值依赖框架和部署版本。迁移的是诊断方法，不将 MindSpeed 参数直接传给 TorchTitan。

## 验证一个机制，而不是一组开关

候选至少给出「具体调用点 → 观测到的依赖/数据流 → 单项改动 → 应消失或缩短的事件 → 完整训练验收」。例如移除重复格式转换，应同时看到对应转换次数下降、生产者/消费者耗时无抵消退化，以及无 profiler step 改善；只见到少一个 kernel 不足以接受。

先保留各 rank/step 的分布，再选代表性窗口；本地 device ID、进程 PID 和全局 rank 不能互换。原始统计无法提供关键路径、配对窗口或全局身份时，将收益上界和覆盖率留为未知。时间线相关性是候选依据，具体可恢复收益由干预实验和无 profiler 重复决定。

若最有价值的候选需要服务器才能确认，只验证对应 API、反向、动态边界或小规模训练，不为补知识重新跑全网。先遵守目标仓的服务器、容器和资源约定；文档/源码核对与本地 CLI 回归不标成 NPU 实测。
