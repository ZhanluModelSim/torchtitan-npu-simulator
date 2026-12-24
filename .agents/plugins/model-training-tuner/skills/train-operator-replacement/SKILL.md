---
name: train-operator-replacement
description: 从训练模型的实际调用中识别可融合的计算，检索仓内、torch_npu 和 CANN 已有融合算子，评估适配条件，逐项替换并验证前向、反向和整网收益。
---

# 融合算子分析与替换

本技能经 `.agents/skills/train-operator-replacement` 符号链接发布；文中的相对链接以本文件在 `.agents/plugins/model-training-tuner/skills/train-operator-replacement/` 下的真实位置为基准。

## 进入条件与分流

输入为实际执行的模型源码与配置、热点 shape/dtype/stride、forward/backward/recompute 调用和目标环境。有 profiling 数据时按关键路径排序候选，缺少性能数据时将收益标为待测。

- **仅分析**：完成第 1、2 步，交付候选接口、适配条件和检索依据后停止，不进入代码替换。
- **完整调优**：先核对基线和精度要求，再按第 3、4 步逐项实施替换，验证前向、反向和整网收益。
- **多 Agent**：独立模块可分开检索，由主 Agent 汇总候选并安排设备实验，分工见 [多 Agent 调度](../train-performance-tuning-workflow/references/agent-orchestration.md)。

## 参考加载时机

正文在首次用到某份参考时给出链接；标注「按需」的参考只在满足条件时读取。

| 参考 | 读取时机 |
| --- | --- |
| [融合替换实践](references/fusion-replacement.md) | 第 1 步核对常用模式、第 2 步形成识别报告、第 3 步实施与验证，始终读取 |
| [torch_npu 与 CANN 算子检索](references/operator-discovery.md) | 第 2 步检索已有算子并形成适配结论，始终读取 |
| [NPU 算子与布局诊断](references/npu-device-analysis.md) | 按需：设备计算或格式转换主导，或热点 kernel 效率异常 |

## 1. 检查可融合的算子组合

Ascend 设备计算或转换主导时，先读取 [NPU 算子与布局诊断](references/npu-device-analysis.md)，区分 Cube/Vector/AI CPU、数据转换、真实 shape 分布及硬件流水限制。结合关键路径估算替换后可能节省的时间。

先找到实际被导入的模型实现；存在 modular/生成代码时，区分维护源文件与运行文件。按下表覆盖模型中实际存在的计算，再对热点子图深入分析。各类模式的参数顺序、舍入、mask 与路由检查见 [融合替换实践](references/fusion-replacement.md#2-按语义核对常用模式)。已经融合、无对应模式和不适配都要有源码依据，不能照抄通用推荐表。

| 模块 | 需要逐项检查的计算步骤 | 训练特有约束 |
| --- | --- | --- |
| Attention | Norm、Q/K/V 投影、RoPE、mask、attention、O 投影 | dropout/RNG、causal 语义、训练 backward；不用 decode KVCache 替换训练 |
| 线性注意力/GDN（Qwen3.5） | Q/K/V 投影、因果卷积、gate 与 beta 的计算、状态更新、输出门控归一化 | 文档边界处的卷积屏蔽与状态重置、FP32 状态、全部输入的梯度 |
| Indexer/compressor | score、TopK、排序、可见性、无效项、布局 | tie、整数边界、量化、真实 stride、选择结果及辅助 loss |
| Dense FFN | 投影、split、SwiGLU/激活、权重、输出投影 | clamp/alpha/beta、BF16 舍入、grad 输入与参数 |
| MoE | gate、TopK、dispatch、GMM、combine、shared expert | 路由真实性、token counts、空 expert、跨 rank 梯度与 scale |
| Norm/残差/特殊模块 | 残差加、统计、归一化、mHC 循环 | epsilon、FP32 reduction、使用中间结果的其他模块、backward 保存值 |
| loss/optimizer | CE、归约、更新中的连续算子 | 忽略标签、loss 归一化、更新次数与状态 dtype |

一段计算链同时满足以下三个条件，才记为融合候选，进入第 2 步检索：

- **算子之间有真实的数据依赖**：前一个算子的输出是后一个算子的输入，时间上相邻不算。
- **中间结果没有别的使用者**：融合后不能删掉 debug、aux loss、hook 或另一个分支使用的中间值。
- **训练特有约束能保留**：上表第三列的约束在替换后仍需成立，例如反向传播、dropout 的随机数、因果 mask 和辅助损失。

同时追踪辅助输出的实际消费者。依赖库可能固定计算调用方没有请求的输出；只省去明确未被请求或消费的计算，保留 API 校验和请求该输出的路径，并核对全部输入及参数梯度。模型训练的辅助损失仍按原设置执行。并行 metadata、layout 与 dtype 在优化方案记录中明确。

## 2. 检索已有融合算子

先用 rg 搜索 torchtitan_npu/ops、override、模型及相关测试，记录已有实现覆盖与未覆盖的子链路。某个 Attention/GMM 算子已融合，仍需检查投影、Norm、RoPE、激活、量化、布局和通信的其他组合；不能按模块名跳过。

按 [torch_npu 与 CANN 算子检索](references/operator-discovery.md)核对目标环境的包路径与版本，依次检查 wheel 文档和注册、CANN Python 扩展、SDK/OPP 头文件及元数据；需要时追到匹配版本的 op-plugin 和 CANN 算子源码。所有进入候选清单的接口都需核对详情与实际调用关系，不只查询记忆中的 API 名称。

从仓库根目录查询当前 Python 环境中的 wheel 文档：

    python .agents/plugins/model-training-tuner/skills/train-operator-replacement/scripts/query_ops.py show npu_swiglu

`show`、`search`、`list` 查询 wheel 文档，`scan` 搜索注册、Python 扩展和 CANN 头文件；完整命令见[检查安装包、注册与底层实现](references/operator-discovery.md#3-检查安装包注册与底层实现)。

查询不导入 torch_npu、执行文档或初始化设备。文档和源码结果记录路径、hash 与行号；缺失包、未检索目录或结果截断须写入 analysis/operator-search.md。没有 docstring 或 Python 封装时继续检查注册及 CANN 接口，不能据此认定没有现成算子。

每项候选核实签名、SoC、dtype、stride、layout、autograd/backward、量化、图模式、workspace 和动态 shape。记录 Python API → 注册/封装 → CANN 接口或内核的实际路径；若只能找到源码，标为待部署核实。已有 aclnn 接口缺少 Python 入口时，核实调用约束后再封装。

按 [识别报告](references/fusion-replacement.md#3-形成可审阅的替换报告) 输出模块覆盖表和候选适配结论：可直接验证、需布局/metadata/封装改造、有硬约束不适配，或证据不足。已确认没有合适实现或缺少训练所需反向时，记录原因并结束该候选；仅有文档线索、部署版本尚未核实的标为待验证。推荐项附原始代码位置、API 查询依据、具体替换片段或待解决的接入问题、验证顺序；性能优先级与语义可行性分开。前置改造要计入整网成本；跳过项附具体证据。API 或 backward 符号存在不证明可训练，实施前仍先验证最小 forward，再验证输入/参数梯度。

确定候选后，查阅 [PR 经验卡](../../references/pr-experience.md)中“算子”方向的条目，核对各项改动的限制与边界，并避开其中列出的已知问题。

若任务仅要求候选分析，在检索与适配报告完成后停止，不进入代码替换。

## 3. 替换已有算子并逐项验证

接入已有算子时可适配输入布局、元数据、Python 封装或已有反向接口。完成必要的前置改造，将改动放 NPU ops/model/override，不改上游 checkout。override 不假定串接替换；检查最终运行类型、实际函数来源与调用标记。

复用已有配置或显式 override 控制替换，不开新环境变量代替已有接入方式。每轮只替换一组算子，保留可复现的原实现对照与回退办法。

按 [逐项替换与对照验证](references/fusion-replacement.md#4-逐项替换与对照验证) 依次完成固定 reference、局部正确性、实际生效和全链路测量：

- **局部正确性**。梯度需要同时覆盖输入、权重和被融合计算中涉及的其他参数。离散输出不需要虚构 autograd，但检查其下游训练语义和边界。在方案记录中列出要覆盖的 case：小尺寸、真实尺寸、非连续、空输入、单 token、奇数尾部、低精度或分片相关。
- **实际生效**。融合后核对 saved tensors、view/alias、in-place、副输出、autograd 和 checkpoint replay；编译路径还需核对 schema/fake/meta 与 lowering。避免包装层仍调用旧 kernel，或者只 forward 更快而 wgrad/dgrad 回退。

## 4. 测量结果与后续处理

微基准以训练捕获的 shape/stride/dtype 及频率分布为依据，分别测 fwd、dgrad/wgrad 或完整 backward，以及必要转换的全链路；不要只用均衡 contiguous 张量。记录同步方式、warmup、workspace、forward/backward 范围及真实输入。设备事件仅在目标 runtime 支持时用，墙钟计时须等待异步工作完成；对照采用相同同步与缓存条件。记录编译/调优、重复次数和分位数，不只报告最佳一次或预热后单个大 shape。

微基准通过后，关闭 profiler 运行整网筛选，再用 `compare` 按主流程的[单项保留判定](../train-performance-tuning-workflow/references/validation-report.md#2-单项保留判定)检查性能、显存和精度与语义；测量步数、重复次数和初始状态沿用[替换验证](references/fusion-replacement.md#4-逐项替换与对照验证)。

诊断性加权估计可用各 shape 频率乘单次差异，但并发、AC、融合和重叠改变后必须用整网 profile 复核。若 kernel 时间下降而 step 不变，检查新增 copy/保存内存、反向与通信是否成为关键路径。

- 精度失败：回退，使用 [精度诊断](../train-debugging/references/precision-debugging.md)，不能事后放宽精度验收要求。
- SoC/接口错误：使用 [运行故障诊断](../train-debugging/references/runtime-debugging.md)，区分当前部署包与硬件一般能力。
- 明确退化或成本大于可恢复收益：保留证据并回退；差异落在噪声内时按测量约定补证或暂缓，不把未分辨结果写成无收益。
- 通过：更新最佳组合并重新检查通信、host 或反向瓶颈。

按 [交付约定](../train-performance-tuning-workflow/references/deliverables.md)保存本专项的记录：

- `analysis/operator-search.md`：检索范围、原始结果和适配结论表。
- `plans/<ID>.md`：逐项方案，写明原始代码位置、API 查询依据、替换片段或待解决的接入问题、验证顺序和回退办法。
- `attempts/<ID>/`：`operator-contract.md`（输入输出、消费者、梯度、边界、回退）、`benchmark.md`（实际测量方法与结果）、`verification.md` 和 `result.md`，并链接检索报告、补丁及原始训练证据。

## 完成条件

- 仅分析：模块覆盖表对已融合、可替换、不适配和证据不足的子链路分别给出结论和源码依据；候选有 API 查询依据、适配条件和下一步，跳过项附具体证据。
- 已实施：每项尝试有实际生效证据、覆盖输入和全部相关参数的梯度验证、微基准与整网比较结果，以及保留或回退结论和原始证据链接。
- 专项记录随实际进度填写：尚未执行的验证标未执行并写原因，`verification.md` 从首次实际验证起建立，失败验证也记录，不为填满交付件虚构结果或指标。
