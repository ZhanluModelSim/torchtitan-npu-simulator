# 训练优化验收与报告

输入为优化方案记录、原始 reference 与试验产物。先读 [测量与精度](../../../references/measurement-precision.md)和 [验证模板](../../../templates/verification.md)。验证阶段先复核事实，不用实施者的成功摘要代替证据。

每项已执行的候选验证交付 `attempts/<候选ID>/verification.md`，并在同目录 result.md 汇总实际结论和证据。失败、未生效、无收益和中断按 [交付约定](deliverables.md)保留，不因未达到接受门槛省略报告。

具备已授权的委派能力时，按 [独立复核](agent-orchestration.md#5-独立验收与恢复) 将最终精度/语义复核交给未实施该候选的 Agent，性能复核可并行读取同一组已完成产物。两路先写各自任务目录，由主 Agent 合并统一 verification；无需为独立审查重复启动已有合格实验。必需层缺证时为 UNVERIFIED，向主 Agent 提交具体补验请求；子 Agent 不自行占用设备、调整阈值或改写实现。

## 1. 生效、语义与精度

核对实际代码来源、调用分支、optimizer/AC 类型、runtime_config、所有 rank 与完整训练步数。配置未生效、旧库被加载、动态分支未走或指标缺失均为未验证。

比较模型/目标/数据/checkpoint/RNG、样本与 CPU 输入、有效 batch、更新与调度。检查未截断 loss/grad_norm，必要时 activation、grad 与参数更新。精度按[测量与精度](../../../references/measurement-precision.md#精度验证)的规则判定，不另行约定容差。

`exact_scalars` 和 `tolerance_scalars` 只描述逐 step 标量的比较结果，不扩展为全部 tensor 一致。smoke、算子微基准测试、profile 与模型 ST 分开报告。

每项候选记录 CLI 给出的精度等级、覆盖的 step 和原始指标文件，并按[测量与精度](../../../references/measurement-precision.md#精度验证)的要求附上参考与候选的对比曲线；改变数值路径的候选另按指南 3.2 节记录模块级前向、反向对比的 reference、指标和 PASS/FAIL，不适用时写原因。发现漂移先定位第一个发生差异的 step、模块或操作，进入 [精度诊断](../../train-debugging/references/precision-debugging.md)，不以最终 loss 接近掩盖中间错误。

## 2. 单项保留判定

关闭 profiler，以固定 rank 第 11–20 步打屏 tps 的算术平均值评分；有效 token/s 为辅助指标，不挑选最快 step。检查独立重复、CV、warmup/缓存/编译稳定、全 rank、缺失/重复指标、NaN/Inf、OOM 和超时。

    python "$TUNER_PLUGIN/scripts/tune.py" compare --session "$TUNER_SESSION" --candidate "$TUNER_CANDIDATE_ID" --reference "$TUNER_REFERENCE_ID"

每项修改完成后立即核对下表。三项均通过才进入 [本地提交](workflow.md#提交与回退)，各项证据分别记录到 `verification.md`。

| 检查 | 通过条件 |
| --- | --- |
| 性能 | 相对最近保留提交的实测吞吐提升 ≥1%，按未舍入的 `候选吞吐 / reference 吞吐 − 1` 判定，同时满足 CLI 的噪声筛查。单次初筛通过允许继续下一轮，最终统计验收仍使用独立重复。 |
| 显存 | 基线与候选采用同一采集口径，逐设备记录容量、峰值及采集窗口。以设备峰值使用量除以该设备容量，取所有目标设备的最大占比，须 ≤90%。覆盖启动和可能出现峰值的训练阶段。框架的 `memory_gib` 来自 allocator 的峰值保留量，需结合设备侧记录核对 HCCL 或外部工作区等占用。缺采、缺少峰值阶段或缺失值被填为 0 时记为 UNVERIFIED。 |
| 精度与语义 | 同一初始状态下按第 1 节完成精度对齐，并核实业务 GBS、实际每次更新样本、loss 归约及 optimizer/scheduler 更新。改变 MBS 或并行布局导致按 micro-batch 计算的指纹变化时，核对逐次更新的样本顺序和语义。现有 CLI 若因分组指纹变化拒绝对比，保留失败结果并补齐逐次更新的等价证据及相应验证接入。缺少可比较证据时暂缓。 |

新任务将 `measurement.min_gain` 显式设为 0。CLI 仍使用严格大于的噪声比较，Agent 用上表执行含等号的保留条件。噪声覆盖观测收益时先补证，预算内无法确认则记录暂缓并回退。独立重复和 MDE 的计算见 [测量与精度](../../../references/measurement-precision.md)。

## 3. 最终组合与消融

最终代码由逐轮保留的提交构成。使用新的 `measurement_stage=final` 候选提交完整组合，以原始合格 baseline 为 reference 独立运行 3 次，并复核收益、峰值显存和精度。对相同固定工作量复测，记录初始化、数据、forward/backward/recompute、optimizer、编译和 checkpoint completion；save 异步发起必须 wait/flush。冷启动与 warm cache 分开。

关键策略消融用于区分各自贡献；未运行时写明组合收益不可拆分。相关 dynamic batch、真实不均匀 MoE、跨 rank 与完整 checkpoint resume 按改动范围验证，不能从小测试数据外推。

稳态更快但生命周期更慢时不宣称端到端成功；预算不足时仅报告已验证范围和 deferred。

## 4. 报告与 PR 草稿

    python "$TUNER_PLUGIN/scripts/tune.py" report --session "$TUNER_SESSION"

CLI 汇总运行 JSON 并生成 session 根目录的 report.md、pr_draft.md，再次执行会覆盖这两个生成文件。Agent 按 [报告模板](../../../templates/optimization-report.md)补充瓶颈机制、每轮决策、领域验证、复现/回退与未知任务，保存到 `reports/optimization-report-rNN.md`。用户要求准备 PR 时，将脱敏草稿保存到 `reports/pr-draft-rNN.md`。逐行核对原始证据，不改历史数值或缺失字段。

在 `stages/04-final-rNN.md` 登记验收结论和完整报告路径，在报告中关联各阶段与尝试记录，并完成 [交付检查](deliverables.md#4-索引决策与最终检查)。缺少必需证据时写明 blocked/deferred 与下一动作。

当前仓使用 .gitcode/PULL_REQUEST_TEMPLATE/PULL_REQUEST_TEMPLATE.md；类型/Checklist 只勾选真实完成项，记录完整 Lint 失败与未执行项。推送/创建 PR 依据具体授权，默认草稿。

## 5. 本机工具验收

插件不新增 UT。使用真实产物的 CLI 调用、技能 frontmatter/链接/命令静态检查、原生安装与技能发现；模型/算子实现另遵守仓规。

完整 Lint 和插件脚本的显式类型检查使用约定 Conda 和 /tmp/torchtitan。隐藏目录要显式 Ruff/Pyrefly；不能将默认排除当通过。完整 Lint 失败如实报告。

每项结果记录相对上一保留提交的增量收益和相对原始基线的累计收益。最终报告关联各项提交、回退记录及完整组合的独立验收结果。
