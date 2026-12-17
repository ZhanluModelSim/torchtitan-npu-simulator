# 动态输入、状态与图性能验收

保存 `attempts/<ID>/dynamic-matrix.md`，每行写输入变化、预期捕图/重编译行为、数值检查、实际结果与证据。只覆盖任务声明支持的范围，但同 shape 不同内容、连续参数更新和真实路由是训练验证的基本要求。

## 1. 动态矩阵

| 维度 | 最小代表变化 | 要排除的问题 |
| --- | --- | --- |
| 输入内容 | 相同 shape 的连续不同 batch，改变 mask/offset | 首批内容或 metadata 被常量化 |
| shape | 允许的 sequence/MBS、尾批、变长输入 | guard 范围不完整、无限重编译；固定范围外应明确拒绝或 fallback |
| stride/layout | 实际出现的 contiguous 与 view/transpose | 错误 shape 推断、隐藏 copy、alias |
| MoE | 不均匀 token counts、空 expert、允许的极端路由 | split 被固化、零尺寸分支遗漏、token 丢失 |
| 并行 | 相同世界大小下变动通信长度、CP metadata | collective 顺序和 shape 不一致 |
| AC | forward 与 backward replay，真实 dropout/RNG | 状态重复推进、保存值变化、缓存副作用 |
| 累积与更新 | 多微批、连续 optimizer step、缺失梯度的合法分支 | stale grad、少更新/重复更新、step counter 固化 |
| 状态与恢复 | scale/amax、optimizer/scheduler、checkpoint resume | 捕图状态泄漏、重放未加载新值、恢复只加载 model |

矩阵不以随机张量替代真实训练输入。MBS>1 或动态 shape 不属于任务支持范围时标不适用并注明约束；不能为了通过把原任务范围缩小。

每个用例同时记录编译计数：完成首次捕获并更换输入后 `unique_graphs` 应保持不变，各 rank 的数值一致；`unique_graphs` 增加表示出现新增图捕获（可能源于首次走到新路径或 guard 失效重编译），真实重编译需结合日志中的 `Recompiling function` 或 Dynamo `recompiles` 计数确认。CLI 运行用 [compile_evidence.py](../scripts/compile_evidence.py) 汇总各 rank 的变化；CLI 之外的诊断运行在训练进程内读取 Dynamo 的 `unique_graphs`，或从 `TORCH_LOGS=recompiles` 的日志确认。GraphTrainer 的 FX 捕图按它自己的重新 trace 记录核对。

## 2. 捕图与 replay 状态

捕图和预热可能执行真实的 forward/backward/update，记录其是否消费数据、推进 RNG、更新参数/optimizer/scale。候选正式运行从与基线相同的状态开始；新进程重新加载或按完整状态快照恢复，不只恢复模型权重。

对需要静态 buffer 的图重放记录 input/output/grad/optimizer 状态的生命周期：每次 replay 前数据如何复制、哪些地址要求稳定、谁拥有 storage、何时允许复用、异步写入如何等待。返回值正确但参数未更新仍属于失败。device graph、compiler graph cache 与外部 kernel JIT cache 分开记录。

共享/tied 参数、in-place 更新和 AC 存储别名要在实际路径验证。重排或融合可能改变舍入/归约顺序，按事先约定的精度层级验收；要求 exact 时不能事后改为 tolerance。

编译还可能改变梯度的累加方式，例如被追踪的反向不再原地累加权重梯度，而 FSDP 下的梯度精度可能与输入精度不同。loss 和 grad_norm 对这类差异不敏感，实测中出现过前 30 步标量逐位一致、之后才超出阈值的情况。因此改动区域先做逐张量的输出和梯度对比，再运行整网的标量比较；20 步的标量一致不覆盖更晚出现的偏差，判定规则见[测量与精度](../../../references/measurement-precision.md)。

## 3. 冷启动与稳态

逐次运行保存：

- 编译和运行环境/代码指纹、backend/pass、图数、guard/recompile 原因。
- 初始化、首轮捕图、编译/自动调优、首次执行及稳定窗口的实际耗时；并行发生的成本不简单累加。
- 各层缓存位置、是否新建/命中、输入签名、版本/设备/配置依赖，是否在新进程或 resume 后仍可复用。
- 各 rank 完成时刻、稳态分布、峰值 allocated/reserved、外部 JIT 计数或日志。

CLI 运行的逐步耗时和编译计数由 wrapper 记录在 `metrics-rank*.json`，用 `compile_evidence.py` 得到首步耗时、稳态耗时中位数和预热额外耗时。首步耗时只覆盖第一个 optimizer step，其中包含该步内发生的编译；进程启动、模型构建和数据准备在它之外，端到端耗时另行记录。需要拆分首步内的各个阶段时，在诊断运行中记录各阶段的时刻。

每个重复明确 cold 或 warm 条件，并与基线保持可比。不能把第一次运行当冷启动、其余重复当暖启动后求一个平均数。只使用本 session 的独立 cache；新空 cache 也要确认后端没有从共享层命中。导入缓存成功不等于 runtime 真正复用。

设额外启动/编译成本为 `C_extra`，可重复的每 step 节省为 `delta_t > 0`，可作诊断估计 `N_break_even = ceil(C_extra / delta_t)`。说明 C_extra 相对哪个基线/缓存状态，避免重复计算初始化时间；delta_t 无法超过噪声时上界不可可靠估计。给定 N 的端到端结果仍需实测，尤其存在 shape 变化、重编译、checkpoint 或保存等待时。

## 4. 接受、回退与组合

先用固定输入比较 forward、梯度与更新，再执行动态矩阵和按阶段次数执行的完整无 profiler 测量，按[测量与精度](../../../references/measurement-precision.md)判定。图日志和 profiler 仅解释变化，不能代替训练吞吐。

图中断变少但更慢、峰值超预算、连续输入失败或质量不通过时保留 evidence 并退回原边界。缓存不能摊销时可限定已验证的长任务范围，同时说明短任务下的代价。与 SAC、低精度或通信重叠组合时重新检查保存值、scale 状态、调度依赖和峰值；最终 `result.md` 分列正确性、动态覆盖、冷启动、稳态、恢复与组合结果。
