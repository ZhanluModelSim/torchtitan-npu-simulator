# NPU 算子、布局与设备执行诊断

用于设备计算主导、格式转换频繁或热点 kernel 效率异常的训练。先按 [源码归因](../../train-profile-analysis/references/source-attribution.md)关联模块、阶段和调用点，再评估已有融合算子能覆盖哪些调用、需要哪些布局转换；低 AICore 利用率本身不能区分计算、访存、下发和等待。

## 1. 先确定实际执行了什么

从目标 step 的 kernel 明细与 timeline 核对 task type、stream、输入输出 shape/dtype/format、调用次数、单次分布，分别保留 forward、dgrad、wgrad、recompute、optimizer。AI CPU 位于设备侧，不能把 AI CPU 算子时间当成 host Python 时间；定位其前后等待与替代实现需要单独证据。[Ascend AI CPU 说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920beta2/programug/Ascendcopdevg/asc-devkit/docs/zh/guide/programming_guide/compilation_and_execution/operator_compilation/bisheng_compiler.md)

对照实际输入分布，比较同名同 shape 的快慢调用。若相同 kernel 只在 overlap、另一个 stream 或某些 rank 上变慢，先查资源竞争与输入准备；不要立即改 tiling。融合算子缺少框架 scope 时，沿注册/调用及 flow 补关联，不能从名称推断具体模型层。

## 2. 核算融合替换的布局与搬运成本

追踪热点生产者 → 中间转换 → 消费者，包括 `TransData`、`Transpose`、`Cast`、`contiguous`、copy、pack/unpack。框架 view 可能免费，也可能在后续消费时物化；统计实际设备事件和分配，不按 Python API 名称计成本。

| 证据 | 可实施方向 | 验证中的反例 |
| --- | --- | --- |
| 同一 tensor 在两个格式间反复转换 | 延长消费者可用布局的生命周期，消除重复转换或直接产生目标布局 | 下游 GEMM/Vector 退化、额外保存 tensor、alias 或梯度路径改变 |
| 小 M GEMM/GMM、expert 极不均匀 | 在真实语义下批量/分组，评估现有 grouped API 和输入布局 | padding 工作量、空 expert、pack/unpack 和 dispatch 抵消收益 |
| 高频短 Vector 链 | 合并 launch，避免 HBM 中间读写；先查已有融合 API | backward 仍未融合，增加 workspace 或中间值被其他消费者需要 |
| 同一布局/索引元数据重复生成 | 明确不变量后外提或复用，记录失效条件 | sequence、rank 分片、路由、设备或 dtype 改变后复用旧值 |

TorchNPU 的私有格式和 ND 格式选择要按生产者与消费者一起评估。`allow_internal_format=False` 或 `npu_format_cast` 不是通用修复：既可能减少转换，也可能损失算子所需的高效格式。官方 [格式转换调优案例](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/modeldevpt/ptmigr/CANN%207.0.0%20PyTorch%E6%A8%A1%E5%9E%8B%E8%BF%81%E7%A7%BB%E5%92%8C%E8%AE%AD%E7%BB%83%E6%8C%87%E5%8D%97%2001.pdf)仅用于理解机制；具体 API、默认值与 SoC 约束按部署版本确认。

布局优化、padding 或索引位宽变化必须保留 mask、离散选择、原舍入边界与所有梯度。算子微基准包含完整转换链，不把 padding 后 FLOPs 的增长写成有效模型计算增长。

## 3. 用硬件证据区分计算、搬运与流水限制

关键 kernel 仍慢且通用 timeline 无法区分原因时，才在隔离微基准采集目标硬件计数器。先查询已安装 `msprof op --help` 或对应版本的 msOpProf 入口，确认 SoC、采集模式、指标和支持限制；不将模拟器结果当实机耗时，也不默认与整网 profiler 同时开启。

官方 [msOpProf 指南](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_user_guide.md)提供 Roofline、Cube/Vector、MTE、缓存及流水观测。按可用字段区分计算饱和、搬运、流水空洞和资源冲突；单个 ratio 不是端到端收益，也不在缺字段时填零。不同代际的字段、峰值与工具经验阈值不通用。

对 GEMM 可按实际 M/N/K 与 batch 计算 FLOPs（乘加按 2 次计），用同一调用的设备时间估计 achieved FLOP/s。峰值必须匹配精确 SoC、dtype 和稠密/稀疏模式；不从 A2/A3 简称猜值。MoE 按实际激活 expert/token 计算，Attention 与特殊模块需对应公式。算子硬件利用率与整网 MFU 分开；重算和 padding 计入实际硬件工作量时不能同时冒充有效模型 FLOPs。

每项发现交付原始 shape/stride/dtype、模块/阶段、原始事件或计数器字段、修改位置、转换/反向/重算成本及证伪条件。进入实现后沿用 [融合替换验证](fusion-replacement.md#4-逐项替换与对照验证)，不能从 Roofline 分类直接承诺训练收益。
