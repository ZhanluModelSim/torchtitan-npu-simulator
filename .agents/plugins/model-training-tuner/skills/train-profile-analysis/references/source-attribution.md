# 模型与源码联合归因

首次分析和主要热点迁移后读取本页。以当前运行的实现为准，将 profiling 线索转成可实施、可证伪的方案。模型映射写入 `analysis/modules.md`，逐项诊断写入 `analysis/bottlenecks.md`；不另建一套与主流程重复的报告。

## 1. 从入口恢复实际模型

从 launcher 的解释器、配置合并与 CLI 覆盖开始，找到模型构建及训练循环，继续查并行化、activation checkpointing（AC）、编译、override 和自定义 autograd。核对 profile 的代码指纹与所读 checkout；不一致时保留差异，不能用当前行号解释旧运行。

按实际执行顺序记录模块清单：

| 内容 | 要回答的问题 |
| --- | --- |
| 实例与生效路径 | 哪一层、哪个子模块，配置选中了哪个实现？注册或导入后是否真正被调用？ |
| 张量契约 | 实际 shape、stride、dtype、layout、shard/placement；哪些维度随 batch、rank、expert 改变？ |
| 计算与数据流 | producer → 当前计算 → consumers；有无 alias、物化、重复转置/转换或中间结果复用？ |
| 次数与训练阶段 | 每层、每 microbatch、每 step 调用多少次？forward、backward、AC 重放和 optimizer 如何区分？ |
| 并行与生命周期 | mesh/group、collective、预取/释放、保存激活、buffer/workspace 的存活范围是什么？ |

例如实际模型含稀疏 Attention 时，沿 Q/K/V 投影、RoPE、indexer/compressor、索引选择、gather、Attention、输出投影检查；MoE 沿 router、排列、dispatch、expert GEMM、combine、还原检查。只展开存在的模块，分别核实前向、反向和重放；不能因为某模块已用融合 API 就跳过其前后布局与小算子。

先用 `rg` 定位符号和调用者，再读热点函数及上下游代码。使用仓内能力与 [算子检索](../../train-operator-replacement/references/operator-discovery.md) 核实当前版本 API、注册、backward 和限制；API 名称或历史案例不证明本次可用。

## 2. 把事件映射回源码

优先从设备事件的关联标识回溯 launch/API、框架算子、scope/调用栈和模块；trace 的 flow/correlation 信息或 DB 的 task/connection 关系需按实际 schema 核实。关联可能一对多，检查重复行和遗漏，不能把 JOIN 放大的耗时当作真实计算量。按以下证据强度记录映射：

1. **已关联**：设备事件与框架事件存在显式关联，scope/栈能定位具体模块与源码符号，shape 和阶段一致。
2. **交叉支持**：没有完整关联，但 scope、shape、调用次数、同 stream 序列和源码数据依赖相互吻合；注明推断与可能的其他调用点。
3. **待确认**：只有 kernel 名或聚合统计，只能形成模块假设。提出最小补证：热点范围的 stack/shape、已有模块打点，或在授权的诊断副本中增加 `record_function`/MSTX。

CPU scope 包围某个时间段不保证异步设备任务也在该段执行；不要仅按时间包含关系归属 kernel。反向优先使用 autograd 关联、反向 scope 与对应 shape；同名 kernel 的重复出现不能自动视为 AC 重放。

保留可复查的事件定位信息：产物路径、run、rank/device、step/microbatch、stream、时间戳及单位、事件 ID 或查询条件、源码版本及 `文件:符号/行号`。只缺某项时标未知，不编造精确关联。

## 3. 建立耗时拆解并解释原因

选稳态完整 step，沿「阶段 → 层 → 子模块 → 算子/序列」逐级下钻主导区间。展示各级的统计口径：wall time、设备执行并集、累计 kernel time、调用次数和关键路径暴露时间不能混用。跨 step 先分别统计再比较分布；汇总同时保留未归因区间，不能强行把各阶段凑成 100%。

计算概览按 op type、执行核心类别、shape、stream 统计，再选择下钻对象；多 rank 中按问题选计算最重、Free 最长或通信暴露最明显的 rank，并用同一步的代表 rank 作对照。全 step 时长相近不代表层内分布一致。

| 观测 | 必须继续查的原因 | 有证据后的实现方向 | 证伪观测 |
| --- | --- | --- | --- |
| 同 stream 重复 Cast/Transpose/TransData/Copy | 哪个 producer 产生了不合适布局？consumer 是否真需物化？反向是否再次转换？ | 让 producer 直接输出消费布局、复用转换结果、融合转换与消费算子 | 转换次数/字节未减，或新增 contiguous/copy 抵消收益 |
| 高频短向量算子与设备饥饿同时出现 | 同模块数据依赖、launch 数量、主线程/下发线程耗时 | 融合、批处理、移出循环的不变量、合适范围的图捕获 | launch 减少但关键空隙不变，说明主因仍未解释 |
| 小 M GEMM 或 expert 循环 | 本地 token/shape 分布、权重重复读取、padding、负载不均 | 已有 grouped GEMM、调整打包/布局；必要时评估 MBS 与切分 | padding/重排/通信增加超过局部收益，慢 rank 未改善 |
| bwd 中重复重放昂贵路径 | AC 边界、保存集合、RNG 和 activation 生存期 | 选择性保存高代价结果、缩小重算范围 | 重放未减少或峰值显存超预算 |
| collective wait 高 | 同组同次调用的到达差、上游路由/计算/H2D，stream wait 与 ready 时刻 | 先消除上游迟到；确有独立工作时调整预取、桶或 overlap | 通信提早但更早等待数据，或争用导致整步更慢 |
| device Free 高 | Preparation/中段/尾部，host launch、同步、输入队列、CPU 调度 | 移除热路径标量同步、缓存控制信息、减少 Python 工作；系统证据支持时调环境 | API 变快而设备空隙不变，或设备原本有排队工作 |
| 峰值显存限制吞吐 | 峰值时存活张量、保存激活/状态/workspace、并发预取 | 缩短存活、复用 workspace、调整保存集合与预取深度 | 峰值没有下降，或重算/传输代价抵消吞吐收益 |

本表是待检验方向，不能凭一条观测直接选择实现。shape/格式/PMU 缺失时不宣称 compute-bound 或 memory-bound；小 M 算子不能只按 FLOPs 评价。若做 FLOPs/bytes 估算，写清实际 local shape、dtype、读写次数、cache 假设与硬件依据，作为交叉检查而非实测值。

### 融合与布局分析

按同一 rank/step/stream 的时间序列找重复模式，再由源码确认 producer-consumer。跨 stream 只在有显式数据/同步依赖时组成方案，时间相邻不等于可融合。

区分两类收益：减少 host launch 的封装/图化，以及让 producer-consumer 在 kernel 内传递数据、避免中间结果写回的融合。列出会消失的 launch、张量物化与读写；若下游或 backward 仍需中间结果，要计入保存或重建成本。多个 API 包成一次调用不自动消除设备访存。

检查 mask、索引 tie/边界、动态 shape、空 expert、非连续输入、autocast、alias/mutation、RNG、反向保存量和 checkpoint 兼容性。融合前新增的 concat/contiguous、额外 workspace 与反向成本必须计入方案。将匹配的已有融合接口交给算子专项验证。现有 API 不满足训练约束时，记录具体限制。

### 调度与通信分析

用「框架调用 → launch → 设备执行」判断设备是否等待 host。launch 后长时间才运行也可能是设备忙；慢 API 本身不能证明下发受限。比较同类 API 的分布和异常时间点，而非把不同 API 的最大耗时混合比较。嵌套的 launch/Dequeue 时间不重复相加。

通信按 group、collective 次序、消息大小和真实 rank 映射匹配。等待者往往不是根因 rank，沿最晚到达者向前查模型计算与数据准备；跨设备时间戳未同步时，不能直接相减推导到达偏差。对确实暴露的传输再查可比带宽、拓扑和争用。提出 overlap 时列出可独立执行的计算、buffer/event 生命周期和不可跨越的依赖，不能仅建议「开启 overlap」。

## 4. 从原因到可验证的改动

每个主导发现形成以下内容，字段定义见 [深度分析](deep-analysis.md)：

- 观测与定位：范围、关键路径影响、具体事件和源码映射。
- 竞争假设：可能原因、支持/反对证据，以及能区分它们的一项最小诊断。
- 实现机制：文件/符号、生效入口、数据流改变、API 约束与前置改造；写到实施人员能开始修改的程度。
- 预期变化：哪些事件次数、读写量、重放、等待或内存存活会改变；什么结果会推翻假设。
- 验证：局部 forward/backward 正确性、匹配 profile 的机制复查、无 profiler 的整网收益与既定精度验收。

只对明确位于串行关键路径的可消除区间估算 `gain_upper_bound_fraction = removable_critical_time / matched_step_wall_time`。重叠区间去重；例如一段关键路径完全消除只能形成上界，不能假定真实实现耗时为零。缺依赖证据时上界保持未知。

完整调优时，主要瓶颈的实现方向应进入具体候选或留下有证据的排除/deferred 理由。环境试验有收益也需复查剩余瓶颈；无收益时回到竞争假设，不连续扫描无对应证据的变量。仅请求分析时交付方案与缺口后结束，不擅自开始实施。

## 5. 具体程度示例

例如，布尔 mask 沿最后一维重复展开的热点对应 indexer 的候选块处理。可实施方案不是「优化小算子」，而是核对最后一维等次数重复及所有消费者后，用 `unsqueeze → expand → flatten` 表达同一复制逻辑，检查物化成本、非连续输入、尾块和不可达位置；预期慢的 RepeatInterleave 路径被替换，mask 值、shape 和 dtype 不变。若新增物化抵消设备耗时，或整步关键路径未改善，则不能据微基准接受候选。

这个例子用于说明归因与方案应具体到什么程度。当前运行必须重新核实分支、shape 和热点，不能沿用历史耗时、收益或默认替换。
