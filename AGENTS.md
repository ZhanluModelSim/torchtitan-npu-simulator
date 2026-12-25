# torchtitan-npu 仓库规则

本文件是跨平台可读的仓库入口。通用开发流程、测试和验证要求见[完整开发指南](.agents/AGENTS.md)；目录级规则优先于本文件。

## 代码归属

| 路径 | 职责 |
| --- | --- |
| `torchtitan_npu/config/` | 配置 schema、转换器和注册 API |
| `torchtitan_npu/patches/` | 上游或 runtime compatibility patch |
| `torchtitan_npu/extensions/` | 永久扩展、可选 adaptor 和组件集成 |
| `torchtitan_npu/override/` | 由 `override.imports` 显式启用的组件替换 |
| `torchtitan_npu/models/` | 模型配置、实现、并行化和 checkpoint 适配 |
| `torchtitan_npu/ops/` | NPU 专属算子与后端注册 |
| `torchtitan_npu/tools/` | 随 package 分发的转换和导出工具 |
| `scripts/` | 仓库维护、训练和合规脚本 |
| `tests/` | CPU UT、NPU smoke/ST 与 tooling 自测 |

新增或迁移代码先读取[架构边界](docs/architecture.md)及目标目录的 `AGENTS.md`。当前自动导入顺序为 `patches → config → extensions → ops`；`patches → extensions` 是后续收敛目标。extensions 可以依赖 patches；patches 不得新增对 extensions 的依赖。

TorchFT 遗言 service 与 worker 控制实现归入对应 extension；仓库 launcher 使用普通 torchrun，不承担进程监督或重新拉起。集成测试通过标准 runner 注册，验证机专用审计工具留在仓库外。

`extensions/torchtitan/config/override.py` 是 `apply_overrides` 配置观察包装的唯一 owner，在 EP process-group 扩展之后、trainer 扩展之前激活，并刷新已加载的 config、trainer、TorchFT 同名捕获绑定。它委托 `patches/torchtitan/config/override.py` 中的 TorchTitan v0.3.0 补丁执行替换并合并 `[Override]` 成功日志，在扩展里保留零命中候选、解析失败/冲突分类以及最终 Config owner、量化和几何汇总。`[Override configured]` 仅表示构建前选定实现，不表示设备 kernel 已执行；不修改工厂执行次数或张量计算。

## 上游与验证

`requirements.txt` 声明 torchtitan 版本，`.ci/setup_torchtitan.sh` 从该版本推导对应 tag。更新版本时同步核对 patch 目标、接口和测试。

完整 lint、测试分层和数值验证要求见[完整开发指南](.agents/AGENTS.md)及[测试规则](tests/AGENTS.md)。创建或更新 GitCode PR 使用 `.agents/skills/submit-pr/`；如果同时安装 `gitcode-pr`，以 `.agents/skills/submit-pr/` 的模板和流程为准。`gitcode-pipeline` 是已安装时的可选流水线 workflow。

## 工作区公共开发建议

参与 SimWorkspace 跨仓开发时参考[Python 开发与验收规范](https://github.com/ZhanluModelSim/sim-workspace/blob/main/.agents/standards/python-development.md)，统一明确类型、窄接口、必要注释、边界校验、分层测试与独立审查习惯。本仓仍以本地开发指南和目录规则为准，保留现有 120 列 Ruff 与 pre-commit 工具链，不套用新仓的 100 列配置或强制迁移工程布局。公共规范不构成安装或运行依赖。

## 多 worktree 会话卫生（2026-12-08）

- 共享仓的多 worktree **禁用 `git stash`**（stash 栈跨 worktree 共享，并行会话会互相吞掉改动）；用独立分支。
- 多后台 `docker exec` 必须逐条内联 env（`VAR=x cmd1 & cmd2 &` 会把赋值困进第一个子 shell，后续作业拿空 PYTHONPATH，editable finder 会解析到 -sys2 旧 checkout——用 traceback 路径与 config.py 行号判别）。
- 交付 run 记录模块解析溯源：`python3 -c "import torchtitan_simulator; print(torchtitan_simulator.__file__)"` 等三仓实际路径。

## 算子融合规则（用户 2026-12-14 指令，取代旧"禁止未经批准融合"）

- 已是融合版本的实现不要随便更改融合粒度；如有更优融合方案，先反馈经确认再改。
- 纯 eager 实现的小算子版本应执行融合：不需要保真，但必须记录（融合内容、依据、预期收益）。
- 融合依据只能来自：算子建模仓（OPM）已有融合算子建模、CANN 算子包、权威公开技术报告/论文；不得臆想瞎融。
- 融合流程：修改模型代码构造融合算子 → 捕获融合版本 → 在算子仓建模适配或匹配已有算子模型（参考既有模型做法）。

## 融合算子命名与分类(用户 2026-12-15 指令,高优先级,历史上反复违反)

- 融合边界算子统一命名为 `fused::<算子名>`,**不得出现"模型名+sim+算子名"形式**
  (如 `BlockDiffusionSimXxx` / `block_diffusion_sim::xxx` / `xxx_sim::yyy`):去掉模型名与 sim,
  只保留算子本身;捕获规范名随 raw op 自动为 `FusedXxx`。
- 算子仓(OPM)侧 family/adaptor/model 注册名同步用 `fused_*`(family)与 `fused-xxx`(显示名);
  mask 比例来源标签统一 `fused_structure`。
- **混合 cube+vec 的融合边界(attention/检索/扫描族)必须同步注册进平台分类表**
  (sim-platform `graph/operators.py` 的 `_MIX`),分类为 mix;禁止落到默认 vec。
  新增融合算子时,模型 op、OPM 注册、平台分类三处一次改齐,缺一不可。
- 纯向量融合(如 `fused::rms_norm`)分类为 vec 是正确语义;`models/roofline/mix/` 这类
  目录名不等于分类,不要按目录猜分类,按算子是否含 cube 工作量判断。
