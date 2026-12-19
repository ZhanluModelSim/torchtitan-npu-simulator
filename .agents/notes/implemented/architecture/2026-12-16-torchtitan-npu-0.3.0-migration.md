# TorchTitan-NPU 0.3.0 训练仿真基线

Status: implemented（仿真集成，未发布镜像）\
Created: 2026-12-16\
Last updated: 2026-12-20\
Tracking: [训练 #58](https://github.com/ZhanluModelSim/torchtitan-npu-simulator/pull/58)、
[算子 #128](https://github.com/ZhanluModelSim/operator-performance-models/pull/128)、
[平台 #141](https://github.com/ZhanluModelSim/sim-platform/pull/141)

## Context

TorchTitan 已固定为 0.3.0。本次对齐仓内 TorchTitan-NPU、TorchAO-NPU 和训练 sidecar。
迁移时上游提供的是 [0.3.0 分支快照](https://gitcode.com/cann/torchtitan-npu/commit/938033c7d15224f9b7058e90e3c7bf0e831fd8cf)，
没有同名发布标签。固定提交可避免原生模型、并行算法和算子签名随主线一起变化。
迁移前的冲突分析和分阶段依据见[原始计划](https://github.com/ZhanluModelSim/torchtitan-npu-simulator/blob/f64cb7098a4855a0f4360c166a55c9be83bcc825/.agents/notes/proposed/architecture/2026-12-16-torchtitan-npu-0.3.0-migration.md)。

## Decision

- 模型、分片、量化和重算由原生执行路径决定。sidecar 负责 Meta 适配和图事实交付。
  GLM 的 Meta 注册随捕获作用域释放，防止后续模型复用错误的 attention 契约。
- DeepSeek V4 和 V4.1 复用原生文档排列。每次绑定排列时重建统计缓存，用原生本地 split 校验全组收发矩阵。
  观察器只在对应交换期间绑定事实，CPU 统计留在设备图外。
- Qwen3 在本仓补齐 dense CP，保留原生 K/V 聚合及 Q 和输出的头交换。Qwen3.5 保留原生 reset AllGather
  及其消费依赖。CPU 只替代 Meta 无法读取的文档边界值。通信组以实际有序 ranks 为准，不能用 CP 上下文覆盖 FSDP 或 DP。
- 普通权重沿用 gate/up 融合。TorchAO 包装权重分别调用 w1、w3，避开拼接丢失量化分发的问题。
  对比旧基线时需先核对 GMM 身份、保存张量和工作量，再解释时延变化。

## Acceptance criteria

- [x] M0–M6 固定旧版对照，完成原生基线迁移、存量模型回归、DeepSeek 与 Qwen 文本 CP 验证。
- [x] M7 候选全量回归、M0 回退演练、三仓 PR 合入和合入版 wheel 复验。

复验使用训练 `f64cb709`、算子 `fd5cf58e`、平台 `6bb7ad17`。
从合入提交构建 wheel，在源码外普通安装。重点复查原始 A5 量化任务、V4/V4.1 CP、Qwen 混合并行和存量模型。
Qwen3.5 的 4096 token 对照已确认非 v3 TND sparse7 前向、重算及反向均有预测。
原生 2048×2048 压缩模板的物理尺寸不能限制逻辑序列长度。

## Consequences

模型与并行支持范围见[能力矩阵](../../../../experiments/simulator/docs/capability-matrix.md)，
通信和存储契约见[捕获说明](../../../../experiments/simulator/docs/capture-runtime.md)。
新增模型或扩展并行组合需独立验证。评估时分别报告预测缺失、静态内存和设备时延。
Meta、CPU 和 Gloo 只覆盖相应的结构与逻辑。真实 NPU 训练、HCCL 和性能校准仍待验证。
