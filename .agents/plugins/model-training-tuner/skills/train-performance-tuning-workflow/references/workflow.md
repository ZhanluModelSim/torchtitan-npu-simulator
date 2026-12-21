# 实验执行与恢复

## 命令位置与变量

从本仓库的 `.agents/plugins/model-training-tuner/` 读取插件脚本和参考资料。经符号链接打开技能时，以实际的 `skills/<技能名>/SKILL.md` 文件位置解析相对引用。将以下变量替换为实际路径。

    TUNER_PLUGIN=/absolute/path/to/model-training-tuner
    TUNER_TASK=/absolute/path/to/task.json
    TUNER_SESSION=/absolute/path/to/git-ignored/session

TUNER_TRACE、TUNER_DOCS_FILE、TUNER_CANDIDATE_ID、TUNER_REFERENCE_ID 在对应步骤从真实产物或优化方案记录赋值。训练入口的 PYTHONPATH 与 wrapper 按 CLI 文档接入。`guide` 返回仓内的技能文件路径。

## 提交与回退

开始前用 `git status --short` 确认专用实验工作树和暂存区干净，记录 `git rev-parse HEAD`、reference run ID 及预期改动文件。原工作区有用户改动时，在独立工作树开展实验。实验日志、报告、补丁和输出保存到 session 目录。

- 三项检查确认通过后，核对待提交的代码、配置和必要复现材料与实际测试的快照一致。对本项文件执行 `git add -- <候选文件>`，检查 `git diff --cached`，立即执行 `git commit`。每项优化单独提交，包含从检出该提交到复现实验所需的仓内变更。记录提交 SHA、父 SHA、验证 run ID 及启动配置位置。下一项从该提交开始。
- 任一项失败或在预算内无法确认时，先保存结果、日志和所需补丁，再在实验工作树中按记录清除本项修改和新增文件，恢复到本轮开始的 reference。保护用户文件、其他任务改动和已保留提交。已提交项经最终复验判定需要撤销时，使用独立 revert 提交，并重验受影响的后续依赖。
- 提交或回退后再检查 `git status --short`。工作树尚有本轮残留时先核实归属并清理，再选择下一项。CLI 负责记录和比较，Git 操作由主 Agent 执行。

## 候选状态与验收等级

方案状态使用 pending（待分析）、diagnosing（诊断中）、implemented（已实现）、screened（初步筛选通过）、accepted（验收通过）、rejected（不采纳）、deferred（暂缓）。这些状态记录在方案文档中，不改动 CLI 的运行状态。

| 条件 | 结论与下一动作 |
| --- | --- |
| 只有源码、文档或微基准 | 仍是候选；局部收益不证明训练收益 |
| 配置未生效或修改分支未执行 | diagnosing；检查入口/override/加载路径，修订后用新 ID |
| NaN/Inf、OOM、精度不合格 | rejected 或修复后派生新候选；保留失败证据并回退 |
| 单项未达到保留条件 | 回退。确认失败记为 rejected，缺证且无法补齐记为 deferred，记录实际判定范围 |
| 单项性能、显存和精度均通过 | 立即做本地提交，保留单项初筛状态及证据，作为下一轮 reference |
| 最终集成的 3 次独立运行通过三项检查 | 新 ID、`measurement_stage=final`、`reference=baseline`。经 CLI compare 和显存、精度复核后记录最终验收 |
| 时间、数据、设备或连接不足 | deferred；精度等级不自动降低，不写成 accepted |

性能收益以关闭 profiler 后的训练测量结果判断，profile 用于定位瓶颈和解释变化。保留条件见 [三项检查](validation-report.md#2-单项保留判定)，CLI 统计口径见 [测量与精度](../../../references/measurement-precision.md)。改变数值路径的候选按同一页的数值近似阈值判定，不能在失败后临时放宽。

## 继续、重采与停止

优化影响 dtype、layout、通信时序、图结构或下一候选依赖的阶段时，重新采集对应 profile。优化后瓶颈不变且已有证据仍能定位下一候选时，可复用，但记录来源与有效范围。

每次状态转换立即更新当前阶段报告、优化方案记录、尝试结果、progress.md 和 decisions.jsonl；完成或中止一项尝试后，先交付已有证据与结论，再开始下一候选。长任务定期使用 status --record 保存真实进度，至少记录各 rank 均已完成的最后一个 step、rank 日志是否齐全，以及运行中出现的失败。不能只在最终报告补写成功尝试。

预算须覆盖准备、warmup、训练、产物回传和验收。无法在剩余预算内完成最小验证时不启动新候选。失败修复次数从实际剩余预算决定，不无限重试。

SSH 失败先使用 [故障诊断](../../train-debugging/SKILL.md)中的运行故障步骤。远程 worker 未核实退出前不重复启动，不因客户端退出推断设备已释放。保留进程身份与停止失败证据。
