---
name: train-graph-optimization
description: 根据 host 下发、graph break、重编译和图内调度证据优化训练图，确定编译范围与后端，并验证动态输入、反向、重算、通信、状态更新及冷暖启动成本。普通 torch.compile 先用 aot_eager 验证训练，再用 inductor 实测性能；GraphTrainer 按其执行栈选择范围与 pass。用户提到 torch.compile、aot_eager、inductor、AutoFuse、GraphTrainer、graph break、重编译、编译报错，或编译后变慢、出现 NaN 时使用。
---

# 训练图编译优化

本技能经 `.agents/skills/train-graph-optimization` 符号链接发布；文中的相对链接以本文件在 `.agents/plugins/model-training-tuner/skills/train-graph-optimization/` 下的真实位置为基准。

## 进入条件与分流

输入为瓶颈证据（host 下发、设备空隙、graph break、重编译计数）、实际训练入口与有效配置、目标编译栈和任务约束。编译通过减少 host 下发和中间张量读写来缩短单步耗时，因此先确认单步耗时有能被编译消除的部分，再决定投入。

- **仅分析**：完成第 1、2 步，交付执行栈、有效配置和候选编译区域及其前提与风险后停止，不启动编译训练。
- **完整调优**：按第 3～5 步打通、验证并测量每个候选，保留或回退交由主流程判定。
- **多 Agent**：执行栈核对和动态矩阵可以分路调查，结果按[多 Agent 调度](../train-performance-tuning-workflow/references/agent-orchestration.md)汇总；训练、采集和微基准在同一组设备上串行。
- **任务要求关闭 compile**：只分析已有 eager 路径的下发开销，记录不适用依据，不登记编译候选。

## 参考加载时机

正文在首次用到某份参考时给出链接；标注「按需」的参考只在满足条件时读取。

| 参考 | 读取时机 |
| --- | --- |
| [NPU 诊断入口](../../references/npu-training-diagnosis.md) | 第 1 步核对测量环境和遗留的诊断设置 |
| [捕图、编译与后端诊断](references/compiler-diagnosis.md) | 第 2 步确认执行栈与配置、第 3 步定位失败层，始终读取 |
| [动态输入、状态与图性能验收](references/dynamic-validation.md) | 第 4 步建立动态矩阵、第 5 步核算冷启动，始终读取 |
| [PR 经验卡](../../references/pr-experience.md) | 第 2 步形成候选后，查阅“图编译”方向的条目 |
| [测量与精度](../../references/measurement-precision.md) | 第 5 步确定测量窗口、重复次数和精度判定 |
| [CLI 参考](../../references/cli-contract.md) | 按需：通过 CLI 登记编译候选或读取 run 产物 |
| [运行故障诊断](../train-debugging/references/runtime-debugging.md) | 按需：Inductor 运行环境缺失或训练启动失败（若该文件尚未合入当前仓库，先记录依赖缺失并保留启动日志与环境预检输出排查，不自行臆测排障流程） |
| [精度诊断](../train-debugging/references/precision-debugging.md) | 按需：出现精度漂移或 NaN 时读取；`inductor` 后端下按其第 5 节使用 AutoFuse 精度定位技能（若该文件尚未合入当前仓库，先记录依赖缺失并改用 eager、`aot_eager`、`inductor` 逐张量对比） |

## 1. 从证据确定要解决的问题

按 [NPU 诊断入口](../../references/npu-training-diagnosis.md)核对测量环境，并确认参考运行没有遗留 `TORCH_LOGS`、`TORCH_COMPILE_DEBUG` 等改变编译行为的诊断设置。结合 profiling 和训练日志，把耗时对应到能被编译改善的开销，再选一个最小候选：

| 观察 | 先检查 | 最小候选 |
| --- | --- | --- |
| Python/launch 位于关键路径，短 kernel 间隙明显 | host 与设备依赖、当前编译覆盖的范围 | 对重复执行且稳定的 block 开启编译 |
| 多个 kernel 之间有冗余访存/layout | FX/后端图与实际 kernel | 一个有证据的融合或布局改动：Inductor 子图，或 GraphTrainer pass |
| graph break 多但影响不明 | break 原因、发生频率、是否位于关键路径 | 修正一个昂贵断点，或明确保留 eager 边界 |
| 连续 batch 频繁重编译 | guard、shape/stride、Python 值与 metadata | 修正动态输入的表示，或缩小编译范围 |
| GraphTrainer 图内通信暴露 | collective 依赖、split/concat、pass 输出 | 保持语义的重排/overlap，并转[并行技能](../train-parallel-tuning/SKILL.md)核对生命周期（若该文件尚未合入当前仓库，先记录缺少并行调优依赖并停止跨 rank 切分调整，不自行臆测并行流程） |
| 稳态好而短任务变慢 | 编译与缓存成本、总步数 | 调整范围或复用有效缓存，按训练长度分别报告 |

graph break 数量、图节点减少或缓存命中都不能单独证明收益。每项候选写明预期缩短的关键路径区间、收益上界和能推翻假设的观测；不为捕获整张图删除数据依赖或改变真实 MoE 路由。

## 2. 确认执行栈、有效配置与候选范围

先分清本次走哪条路径。两者的配置字段、入口和支持范围不能互换：

| 路径 | 识别方式 | 范围与后端由谁决定 |
| --- | --- | --- |
| 普通 `torch.compile` | 有效配置 `compile.enable=true`，没有 `compile.mode` | `compile.components` 选择 `model` 和/或 `loss`，`compile.backend` 选择 Dynamo 后端。上游对每个 TransformerBlock 调用 `compile(backend, fullgraph=True)`；个别模型在自己的 `parallelize` 中另行处理动态 shape 和 eager 边界 |
| GraphTrainer | 配置名以 `graph_trainer_` 开头，或 `compile.mode=aot_fx_trace` | `pass_pipeline`、`passes`/`disable_passes`、`memory_policy`、`inductor_compilation` 等字段决定整步图的捕获、pass 和调度 |

按 [捕图、编译与后端诊断](references/compiler-diagnosis.md)第 1～3 节记录实际 Trainer → 编译范围 → tracer → backward/重算 → backend/pass → runtime 的执行链，以及运行后的有效配置、Inductor 运行环境和已有的编译计数，写入 `analysis/compile-stack.md`。配置开启不等于实际捕图：以运行后的 `runtime_config-rank*.json`、编译入口日志和 `unique_graphs` 计数为准，三者不一致时先查启动脚本的参数覆盖顺序。

选择候选范围时，从形状和控制流稳定、每步重复执行的区域开始，例如 TransformerBlock 或其中的 FFN。含数据依赖路由、动态文档边界或变长 metadata 的区域单独列为候选，先解决动态表示再编译。不确定边界时，先用最小区域打通，再逐步扩大。

使用 Inductor 的候选在计划中登记 `aot_eager` 和 `inductor` 两个后端，沿用同一模型、输入、编译范围和训练配置。只做 GraphTrainer 时，改为登记默认 pass pipeline 和一项有证据的 pass 改动。

确定候选后，查阅 [PR 经验卡](../../references/pr-experience.md)中“图编译”方向的条目：借鉴已有机制，把“限制与边界”和“应避免”写进方案的前置检查与回退条件，并按“验证证据要求”列出本次需要取得的证据。历史上已回退或在目标设备上不支持的改动，不作为可实施方案。

## 3. 打通最小完整训练段

每轮只改变 backend、范围、pass 或输入表示中的一项。先确认 eager 对照可以运行，再依次切换后端：

1. **用 `aot_eager` 验证捕图和反向**。以 `--compile.enable --compile.backend aot_eager` 启动；示例脚本已带编译参数时在命令末尾追加，后出现的参数覆盖前值，结果仍以运行后的有效配置为准。确认目标区域被捕获：日志出现 `Compiling each ... with torch.compile`，`unique_graphs` 大于 0。随后完成 forward、loss、backward 和一次真实的 optimizer 更新，再以不同 batch 继续训练；同配置下已有这些证据时可以直接复用。目标区域已执行而 `unique_graphs` 始终为 0 时，检查编译入口、包装顺序和 graph break，不把配置开启写成编译生效。

   模型含 FlexAttention 时核对实际后端。上游在 `aot_eager` 下会把前后向编译器换成 regional Inductor（日志出现 `regional_inductor is enabled`）：只有 FlexAttention 区域交给 Inductor，其余算子仍按 aot_eager 执行。因此该区域的报错来自代码生成，而不是捕图；需要单独验证捕图时，缩小到不含 FlexAttention 的区域。
2. **用 `inductor` 实测**。改用 `--compile.backend inductor`，并确认 `TORCHINDUCTOR_NPU_BACKEND=ascendc` 在导入 torch 之前生效、容器具备 Inductor 的 NPU 运行时。不满足时预检会报告问题，或 Inductor 报缺少模块，按环境限制记录。每轮核对解析后的 `compile.enable`、`backend` 和 `components`，与计划不符的运行不能作为对照。保留编译日志；在独立的诊断运行中用 `TORCH_COMPILE_DEBUG=1` 查看 lowered/fallback 摘要，并在 profiling 中确认 `autofused_*` kernel。训练跑通只说明路径可执行，不证明目标区域已经融合。
3. **按层定位失败**。编译或后端失败时，按下表找到首个失败点，保留 IR 和日志，修复后重测；受限时记录失败证据、受影响范围和恢复条件。

| 首个失败点 | 典型证据 | 处理方向 |
| --- | --- | --- |
| Dynamo tracing | graph break、非 primitive metadata、数据依赖 guard | 按[最小修复](references/compiler-diagnosis.md#4-按原因选择最小修复)移动观测、修正输入表示或保留 eager 边界 |
| backward/重算 | 只支持 forward、AC 重放不一致、mutation | 核对自定义 op 的 autograd 和保存值，审计 AC 重算是否依赖 Python 副作用 |
| backend/lowering | `BackendCompilerFailed` / `InductorError` / `LoweringException` / `CompileError`、unsupported op、fake/meta 不完整 | 修正 op 契约，并对照[常见失败签名](references/compiler-diagnosis.md#5-常见失败签名与处理) |
| runtime/replay | 第二批出错、静态 buffer 未更新、NaN | 回到第 4 步检查输入和状态是否被固化；出现 NaN 时停止，不换到其他后端继续测 |

修正 graph break 前先判断它的语义：日志和标量观测可以移到编译边界或降低频率；数据依赖控制流、动态通信计数和副作用需要保持正确的执行。forward 内随每步变化的 Python 值（例如调用次数累加）会触发 guard 特化，正式对照的各组都移除这类观测。自定义 op 核对 schema、fake/meta、autograd、mutation/alias 和后端 lowering，不用“允许入图”掩盖缺失的实现。

## 4. 验证动态输入与状态

按 [动态输入、状态与图性能验收](references/dynamic-validation.md)为本模型建立矩阵，覆盖连续不同内容、支持的 shape/stride、真实不均匀路由、空 expert/分片、变动的通信 split、AC replay、梯度累积与 optimizer 更新、checkpoint resume。声明固定输入的边界，也要验证同 shape 不同内容。

每个用例除了比较数值，还核对编译计数：更换一批输入后 `unique_graphs` 不应增加，各 rank 的计数一致。首批捕图成功不能替代第二批、第二次更新和恢复后的验证。

捕图和预热可能执行真实的 forward、backward 和更新。确认它们是否消费数据、推进 RNG、更新参数或 scale；正式对照从与基线相同的初始状态开始。设备图重放时检查静态 buffer 更新、地址生命周期和 event 依赖。

编译可能改变梯度的累加方式或舍入顺序，而 loss 和 grad_norm 对小差异不敏感。标量比较通过但仍怀疑梯度时，对改动区域做逐张量的输出和梯度对比；精度按事先约定的层级验收，不事后放宽。出现偏差时按[精度诊断](../train-debugging/references/precision-debugging.md)定位首个分歧；`inductor` 后端下使用其中的 AutoFuse 精度定位技能，先确认偏差由捕图和反向，还是由 AscendC 的融合或代码生成引入（若该文件尚未合入当前仓库，先记录缺少精度诊断依赖，改用 eager、`aot_eager`、`inductor` 逐张量对比定位首个分歧）。

## 5. 测量、归因与保留判定

1. **读取每次运行的编译证据**。关闭诊断日志和 profiler，按主流程以 `measurement_stage=screen` 运行，然后汇总该次运行：

    ```bash
    python "$TUNER_PLUGIN/skills/train-graph-optimization/scripts/compile_evidence.py" \
      --run-dir "$TUNER_SESSION/runs/<运行 ID>" --log "$TUNER_SESSION/runs/<运行 ID>/torchrun"
    ```

    输出各 rank 的 `compile.*` 运行期配置（优先读取 `runtime_config-rank*.json`，缺失时回退到 `effective_config-rank*.json`）、全 rank 完整性校验、`unique_graphs` 的新增图捕获事件（含首次捕获标记）与按 `checkpoint_step + warmup_steps` 计算的预热后新增图捕获次数、首步耗时和预热额外耗时，并在日志中定位编译入口、regional Inductor、`recompile_limit` 命中、`Recompiling function`、graph break 和后端失败签名所在的行。脚本只读取已有产物，`unique_graphs` 只覆盖 Dynamo（含首次捕获与新路径首次触发，真实重编译需结合日志 `Recompiling function` 或 Dynamo `recompiles` 计数确认）；外部 Triton、TileLang、CANN JIT 的编译稳定性和成本另取编译日志或 timeline 证据。CLI 之外的诊断运行可以只传 `--log`。
2. **比较后端**。以相同窗口比较 eager、`aot_eager`、`inductor` 的稳态单步时间和吞吐。叠加[融合算子](../train-operator-replacement/SKILL.md)时，用同一份融合实现的 eager 作为编译基线，分别报告相对原始 eager 的总收益、相对融合 eager 的编译收益，以及 `inductor` 相对 `aot_eager` 的增量。
3. **单列编译成本**。每次重复注明冷缓存或暖缓存，记录首次编译耗时、缓存位置和是否命中。额外启动和编译成本为 `C_extra`、每步节省为 `delta_t` 时，收支平衡步数约为 `ceil(C_extra / delta_t)`；`delta_t` 小于噪声时无法可靠估算。给定训练长度下的端到端耗时需要实测，稳态有收益但冷启动未摊销的候选只对已验证的训练长度报告。
4. **判定保留或回退**。运行 `compare`，按[单项保留判定](../train-performance-tuning-workflow/references/validation-report.md#2-单项保留判定)检查性能、显存和精度。测量窗口内仍有重编译的运行不能作为稳态证据，也不能靠删除慢 step 规避；需要调整预热窗口时，重新建立同条件的基线和候选。图变大后重编译、内存或单步耗时变差时，退回较小的编译范围再比较。

| 结果 | 处理 |
| --- | --- |
| 编译或后端失败 | 按 tracer → backward → lowering → runtime 分层复现，保留 IR 和日志 |
| 新 batch、更新或恢复后失败 | 先定位输入或状态固化，再决定动态修复或保留 eager 边界 |
| 精度漂移或 NaN | 核对融合重排、累积精度、RNG、AC 与 mutation；`inductor` 后端下按[精度诊断](../train-debugging/references/precision-debugging.md#5-inductor-ascendc-编译后的偏差)用 AutoFuse 精度定位技能逐层定位（若该文件尚未合入当前仓库，先记录依赖缺失，改用 eager、`aot_eager`、`inductor` 逐张量对比） |
| 图更大但重编译、内存或单步耗时变差 | 退回较小边界，比较真实的端到端成本 |
| 稳态有收益但冷启动未摊销 | 只报告对应训练长度的条件，不宣称短任务更快 |

候选保留后，对优化前后相同步骤做配对 profiling，沿关键路径查看图外的 loss、optimizer、host 下发和暴露通信，判断是否还有入图空间，再选择一个有可恢复时间的边界作为下一项候选。组合 kernel、量化、AC 或 overlap 改动后重新验证。

## 交付

按[交付约定](../train-performance-tuning-workflow/references/deliverables.md)保存本专项的记录：

- `analysis/compile-stack.md`：执行链、有效配置与环境证据、候选区域表（范围、前提、风险和优先级）。
- `plans/<ID>.md`：逐项方案，写明改动机制、预期缩短的区间、证伪条件和回退办法。
- `attempts/<ID>/`：`compile-plan.md`（栈、范围、break/guard、pass 与机制）、`dynamic-matrix.md`（用例、预期行为、实际结果）、`verification.md` 和 `result.md`，并链接原始 IR、日志、`compile_evidence.py` 输出和匹配的 profile。

专项记录随实际进度填写；尚未执行的验证标未执行并写原因。`verification.md` 从首次实际验证起建立，失败验证也记录，不为填满交付件虚构结果。

## 完成条件

- 仅分析：执行链对应到实际入口和配置字段，Inductor 运行环境的结论有证据；每个候选区域写明范围、前提、风险和下一动作，不适用项附依据。
- 已实施：每个后端都有实际生效的证据（编译入口日志和各 rank 的 `unique_graphs`），动态矩阵逐项给出结果或未执行的原因，冷启动和稳态数据分列，并有保留或回退的结论。
- 任务要求关闭 compile：记录不适用依据和对 eager 路径的分析结论。
- 原始 IR、日志、计数输出和 profile 可以通过交付件中的路径复现。
