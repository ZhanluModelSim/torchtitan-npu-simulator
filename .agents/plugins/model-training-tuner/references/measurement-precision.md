# 测量与精度验收要求

## 保持训练语义

模型结构、损失（含辅助损失及归一化）、数据/样本顺序、tokenizer、checkpoint step、有效 global batch、优化器及学习率调度、随机种子属于必须保持不变的训练设置。固定 Python、NumPy、torch 与 NPU 随机状态，恢复 checkpoint 时一并检查 optimizer、scheduler、dataloader 和 RNG 状态。

MBS/GA 可以变化，但 effective global batch 必须保持；并行维度变化需核对数据并行度及每个 optimizer step 的实际样本数。禁止减少层数、跳过参数更新、改路由、关闭辅助损失或缩短序列获得收益。调整 layout、分片或量化时重新核对 DTensor mesh、placement、shape 和 stride。

## 性能指标与统计窗口

默认 `warmup_steps=10`、`measure_steps=10`，每次训练运行 20 个 optimizer step。排除前 10 步，统计第 11–20 步打屏 tps 的算术平均值；从 checkpoint step K 恢复时，对应绝对 step K+11 至 K+20。窗口固定且连续，不挑最快 step，也不删除慢 step。训练总步数影响学习率调度，基线和候选必须使用相同设置；这是一组短程性能实验，不代表生产收敛。

主指标为 `measurement.metric=log_tps_mean`，默认 `log_tps_rank=0`。原生 wrapper 捕获该 rank 实际输出的 step/tps 日志消息，保存打屏原值和原文到 `metrics-rank*.json`，汇总到 `metrics.json.log_tps`；按日志显示精度计算，不用高精度结构化 tps 冒充打屏值。每步打印一次（`metrics.log_freq=1`），缺少、重复、非有限或非正 tps 时拒绝比较。选定 rank 不打印时明确指定实际输出 rank 并重建基线，不混入其他 rank 或静默改用另一指标。

日志 tps 沿用训练器口径，可能是单卡、包含 padding 的吞吐，报告注明口径；卡数、输出 rank、数据、序列、有效 batch 及 padding 等条件保持一致。`tokens/seconds` 的全局有效吞吐、step 时间与峰值显存作为辅助数据继续保存，不能与日志均值混称。精度始终使用未截断 JSON/TensorBoard 的 loss/grad_norm，stdout 精度不足以证明数值一致。

正式性能测量关闭 profiler，profile 独立用于诊断。编译或外部 JIT 在第 11 步仍未稳定时，该运行无效；不能把编译污染的窗口写成稳态收益。需要改变预热或统计窗口时建立新的同条件基线和候选实验。

### 证据采集自身的开销

关闭 profiler 不等于完全无观测开销。原生 `training_entry` 会对 CPU 输入计算内容指纹，并在训练过程中写逐 rank 指标；这些工作可能增加 CPU、内存和 I/O 压力。先保证参考与候选使用同一采集实现，尤其不能仅在候选关闭 hash 或降低日志频率来获得收益。

分析 Host Bound、数据管线或小幅收益时，补做相同模型、数据、窗口和日志口径的原生入口对照，区分 wrapper 开销与真实训练瓶颈。原生对照的性能记录与完整输入/数值验证分开关联，不能伪造 CLI 要求的缺失字段。如果收益仅在 wrapper 下存在，报告为带观测开销的结果，不能宣称原生训练已加速；CLI 不自动估计或扣除这项开销。

打屏 tps 的算术平均与「总有效工作量 / 总时间」不同，抖动或变长 batch 下尤其不能互相替代。保留既定主指标，同时报告窗口总耗时、有效 token 和逐 step 分布；若要更换正式指标，先建新 session，不按结果选择更有利的算法。

## 分阶段次数与判定

| 阶段 | 配置与默认次数 | 结果 |
| --- | --- | --- |
| 基线 | `measurement.repeats=3` | 从相同初始状态独立运行 3 次，得到各次窗口均值、组平均与 CV |
| 中间优化 | `trial_repeats=1`；candidate 的 `measurement_stage=screen`（默认） | 运行一次即可 compare；通过为 `screened=true`、`accepted=false`，允许继续组合 |
| 最终集成 | `final_repeats=3`；新 candidate ID 设置 `measurement_stage=final` | 将完整组合与原始 baseline 对比，独立运行 3 次后才能 accepted |

每次运行得分为窗口内 10 个打屏 tps 的平均值；重复组得分为各次得分的算术平均值。收益为「候选组得分 / 参考组得分 − 1」。CV 使用独立运行得分的样本标准差除以均值；单次候选无法估计重复波动，报告标未估计，不能将程序计算占位的 CV=0 解读为稳定。

初筛门槛为 `max(min_gain, 2 × max(基线CV, 参考组CV))`，默认 `min_gain=2%`。它是决定是否继续的启发式规则，不作统计验收。先通过输入、配置与精度检查，收益超过门槛才标 screened；未超过时为 inconclusive，结合幅度和成本回退或按需补测。默认不为每个候选补齐 3 次。基线必须完整有效，不能基线只跑一次就开始筛选。

接受较小收益时可设 `min_gain=0`，取消固定收益门槛；测量波动检查和最终独立重复仍保留。

初筛通过的候选可作为下一项的 reference/dependency；报告同时记录原始基线收益与相对当前组合的增量。最终集成必须新建 ID、声明 `measurement_stage=final`、`reference=baseline`，提供完整组合的代码/配置/argv，不仅写最后一项增量。dependencies 仅记录已初筛通过的组成项，不自动合并代码。最终的 3 次是独立的新运行，不复用中间筛选的一次；重复内实现保持不变。

最终接受要求收益超过 `max(min_gain, MDE)`，其中 `MDE = 2 × sqrt(CV基线²/n基线 + CV最终²/n最终)`。MDE 是独立重复近似下的启发式门槛，不是严格的统计显著性保证。低于门槛保持 inconclusive 或 unresolvable_noise，保留收益正负号，不能用状态名称掩盖退化。精度失败优先报告，预算不足不降低最终重复要求。

同一组重复还必须保持实际 `effective_config`（排除运行输出位置）和完整 `run_spec` 一致；`allowed_changes` 允许候选相对基线变化，不允许候选在自己的重复组内漂移，也不能解除 workload bindings 或训练语义字段的锁定。修订配置、argv 或 env 后使用新候选 ID，不能将不同实现的运行凑成 3 次。

### 异常和按需补测

`max_cv=0.03` 是咨询阈值，不自动增加次数。基线或最终结果波动高时先检查争用、频率、缓存、数据和编译；单次收益接近噪声或出现异常时才补测。`--max-new-runs` 仅限制本次新增运行数，不能增加组的计划次数。需要额外重复时在新 task/session 预先提高 `trial_repeats` 或相应重复数，保留原 session，不改历史证据。

`min_repeats/max_repeats`、`paired` 和 `drift_control` 仅保存规划信息，不自动调度自适应重复、交错或重基线。需要交错 A/B 时由 Agent 分次调用并记录顺序与 run ID；`compare` 仍使用独立组统计。逐 step 不能冒充独立训练重复。

## 精度验证

精度验证按仓内的[精度对齐开发指南](../../../../docs/developer_guides/numerical_alignment.md)执行，沿用指南定义的对齐目标和精度指标，不另行约定容差：

- 不改变计算的改动，例如非计算性重构、重计算调整或 layout 变化，要求与修改前 `比特一致`。
- 改变计算或数值路径的改动，例如融合算子、低精度、不同的归约顺序或并行策略，要求满足指南中 `loss` 和 `grad_norm` 的 `数值近似` 阈值。

调优 session 中，CLI 的 `compare` 直接比较候选运行与参考运行的逐 step `loss` 和 `grad_norm`。两侧来自同一初始状态，开启确定性训练，各运行 20 步；结果等级为 `exact_scalars`（逐位一致）或 `tolerance_scalars`（满足数值近似阈值）。

任务配置用 `precision.mode` 选择规则：`exact` 模式下所有候选都要求逐位一致；`tolerance` 模式下，声明了 `numerical_change=true` 的候选按数值近似阈值判定，其余候选仍要求逐位一致。两种模式都要求 `deterministic=true`。

比较完成后，用仓内的[日志曲线绘制技能](../../../../.agents/skills/training-log-visualization/SKILL.md)绘制参考与候选的对比曲线，并归档到该候选的验证记录。参考组取第一个完成的运行，候选组每个完成的运行各绘制一张：

    python .agents/skills/training-log-visualization/scripts/plot_training_logs.py \
      --log-a "$TUNER_SESSION/runs/<参考运行ID>/stdout.log" \
      --log-b "$TUNER_SESSION/runs/<候选运行ID>/stdout.log" \
      --output "$TUNER_SESSION/attempts/<候选ID>/evidence/precision-curves-<候选运行ID>.png" \
      --no-show

脚本需要 matplotlib，两份日志的 step 必须一致。图片保存到尝试目录的 `evidence/`，并在 `attempts/<候选ID>/verification.md` 中链接图片、记录参与比较的两个运行 ID 和解析到的 step 范围。曲线用于展示差异，通过与否仍以 CLI 的比较结果为准。

需要在 session 之外单独验证一次改动时，使用指南配套的 `scripts/numerical_alignment/loss_compare.py`。它在独立的 worktree 中运行修改前后的两个提交，开启确定性训练，并逐 step 比较 `loss` 和 `grad_norm`：

    python3 scripts/numerical_alignment/loss_compare.py <修改前的提交> <修改后的提交> --steps 20 --mode close

不改变计算时使用 `--mode bitwise`，改变计算时使用 `--mode close`。两个指标都为 `PASS` 才算通过；缺少 step、出现 NaN 或 Inf、任一指标为 `FAIL` 都不通过。运行前提和其余参数见[脚本说明](../../../../scripts/numerical_alignment/README.md)。

替换单个算子或模块的候选，可以先按指南 3.2 节对改动的模块做前向和反向对比，再运行整网对比。

指南要求训练精度对比至少运行 100 步。调优实验为了快速筛选，统一只运行 20 步，与性能测量的训练长度一致；通过表示这 20 步内的数值一致，不代表长期收敛。

smoke 或配置运行成功只说明运行可行，不能表示精度验证通过。精度不通过时保留原始产物并回退该候选。

## 端到端与历史兼容

最终默认验收上述打屏 tps。涉及编译、初始化、offload 或 checkpoint 的策略，同时记录固定工作量的完整墙钟时间、冷启动/缓存和保存完成情况；稳态改善不能自动宣称完整任务更快。需要正式端到端验收时另建 `measurement.mode=end_to_end` 的同条件实验，以生命周期有效 token 数除以完整墙钟时间评分，异步 checkpoint 必须 flush/wait。该指标与打屏 tps 分开报告。

最终组合复测并按需做关键消融，单项收益不能相加；未做消融时不拆分贡献。

已有 session 保留其原始窗口、指标和次数：缺少新阶段字段时 CLI 沿用旧重复策略；缺少 metric 时沿用有效 token/s。不能为历史结果补造打屏值。采用新协议须建新 session 并重新建立基线。新 task 默认使用新协议，示例同步为 20 步。
