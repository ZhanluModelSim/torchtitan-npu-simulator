# Model Training Tuner

用于 TorchTitan-NPU 模型训练性能调优的插件，提供性能分析、优化实验、精度验证和结果报告。

## 执行流程

```mermaid
flowchart TD
    A[明确训练任务与资源限制] --> B[核对训练配置并建立基线]
    B --> C[采集 profiling，定位瓶颈]
    C --> C1[计算、布局与融合分析]
    C --> C2[通信与慢 rank 分析]
    C --> C3[host、显存与重算分析]
    C1 --> D[合并证据、去重区间并选择方案]
    C2 --> D
    C3 --> D
    D --> E[先验证瓶颈方案，再依次做融合、低精度、图编译和显存与重算调优，按需做并行优化]
    E --> F[验证精度与单次整网性能]
    F --> G{判断是否保留}
    G -->|通过| H[更新最佳组合并复查瓶颈]
    H -->|继续调优| C
    G -->|失败| I[精度或运行时诊断、记录并回退]
    I -->|还有待验证方案| D
    I -->|全部专项已核实| P
    G -->|预算或资源不足| J[记录暂缓方案（deferred）]
    H -->|全部专项已核实| P[对当前组合重新采集 profiling 并分析瓶颈]
    P -->|有可实施的优化点| D
    P -->|无待验证方案| K[冻结最终组合，独立重复3次与必要消融]
    P -->|受限暂缓| J
    K --> V1[精度与语义复核]
    K --> V2[性能与可复现性复核]
    V1 --> R[汇总验收与报告]
    V2 --> R
    J --> R
```

## 技能目录

| 用途 | 技能 | 输入与交付 |
| --- | --- | --- |
| 端到端优化流程编排 | [train-performance-tuning-workflow](skills/train-performance-tuning-workflow/SKILL.md) | 训练任务 → 基线、优化方案、逐轮验收与报告 |
| profiling 分析 | [train-profile-analysis](skills/train-profile-analysis/SKILL.md) | 代表性窗口 → 关键路径与瓶颈证据 |
| 融合算子分析与替换 | [train-operator-replacement](skills/train-operator-replacement/SKILL.md) | 模型调用 → 已有融合算子分析、替换方案与验证结果 |
| 显存与重算调优 | [train-memory-recompute-tuning](skills/train-memory-recompute-tuning/SKILL.md) | 显存预算与重算开销 → SAC、MBS/GA、状态驻留方案 |
| 并行与通信 | [train-parallel-tuning](skills/train-parallel-tuning/SKILL.md) | 模型、mesh、拓扑 → 切分与通信方案、实施及验证 |
| 图编译 | [train-graph-optimization](skills/train-graph-optimization/SKILL.md) | 下发/编译证据 → 图执行方案及动态输入验证 |
| 低精度训练 | [train-low-precision-training](skills/train-low-precision-training/SKILL.md) | 硬件与精度要求 → 计算/通信量化及数值验证 |
| 故障诊断 | [train-debugging](skills/train-debugging/SKILL.md) | 精度或运行失败 → 原因、恢复与回退证据 |

## 触发方式

检出仓库后，直接在 Codex、Claude Code 或 OpenCode 中打开本仓库即可使用。可根据任务描述匹配技能，也可以明确指定技能名。

各技能经 `.agents/skills/<技能名>` 下的符号链接暴露。技能文档中的相对链接以文件在 `.agents/plugins/model-training-tuner/` 下的真实位置为基准。

### 场景一：端到端性能调优

```text
对xx模型进行端到端训练性能优化，基于xx配置，目标是端到端tps提升xx%，未掩盖通信占比低于xx%,free时间低于xx%。
```

### 场景二：指定阶段性能调优
```text
使用 train-operator-replacement，检查xx模型中哪些计算可以用已有融合算子替换。
```

## 实践案例

| 案例 | 说明 |
| --- | --- |
| [Qwen3.5 训练性能调优](best_practice/qwen3.5/README.md) | 昇腾 A5 单机 8 卡裁剪 MoE 模型与完整 27B 模型的算子优化、图编译、显存/重算及 MXFP8 实测记录 |
| [Qwen4-35B-A3B 训练性能调优](best_practice/qwen4/README.md) | 昇腾 A5 单机 8 卡（3.44 倍提速、逐位一致）与双机 16 卡强/弱扩展及 BlockFP8 预量化实测记录 |
