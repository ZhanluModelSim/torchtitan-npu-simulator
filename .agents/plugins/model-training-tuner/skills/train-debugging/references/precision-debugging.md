# 训练精度分歧诊断

输入为相同实验条件下的 reference 与失败候选、完整未截断指标及补丁。输出首个分歧、最小复现与修复/回退记录；诊断沿用[精度对齐开发指南](../../../../../../docs/developer_guides/numerical_alignment.md)与[测量与精度](../../../references/measurement-precision.md#精度验证)的原有精度验收要求。

## 1. 先排除比较前提不同

逐项核对 checkpoint 与 step、optimizer/scheduler/RNG/sampler、完整样本/图像/mask、global batch 与 loss 归一化、路由/辅助损失、实际有效配置、代码版本和 runtime。重点排除两类常见伪偏移：

- **改并行切分未同 checkpoint 加载**：变更 `EP`/`DP`/`CP` 等切分维度后若从零初始化，DTensor 初始化分片 RNG 变化会从 Step 1 起引入固有偏移，不代表算子或通信实现有误；
- **跨运行总步数或 `lr_scheduler` 衰减区间不一致**：总步数不同（如 8 步 vs 6 步）会改变 warmup/decay 拐点，表现为前若干步一致、中段突然漂移。

input schema 或已导入依赖指纹不同时先重建基线，不能忽略输入哈希。stdout 同值不说明逐位一致；读取未截断 JSON/TensorBoard。固定 seed 不等于所有随机与并行状态相同。

## 2. 找首个分歧

先按步级指标定位首个偏离的 step，再结合偏离阶段锁定排查方向，具体逐层/逐算子捕获与 diff 交由下节路由的仓内 `numerics-debugging` 完成，不手工编写临时全网 dump 脚本：

| 首个偏差位置 | 优先检查 |
| --- | --- |
| 输入或第一层 forward | tokenizer、packing、dtype/layout、权重/RNG |
| indexer/routing | TopK/tie、mask、整数范围、空 expert、强制均衡 |
| backward/重算后 | autograd、保存值、dropout RNG、alias/mutation、梯度归约 |
| optimizer 更新后 | NS 次数/系数、counter、missing grad、moment/state、offload 同步 |
| checkpoint resume 后 | 状态加载与分片、scale、scheduler、RNG/sampler |

误差报告保留 dtype/shape、`mean_ae`/`max_re`/`mean_re`/`cos`、非有限数（NaN/Inf）位置和逐 rank 来源；摘要 hash 只证明同编码一致，不替代不同 dtype 的数值比较。

## 3. 接入观测

按粒度直接路由至目标仓已有工具与专用 skill，避免重复造轮子：

- **整网步级数值判据**：session 内使用 CLI `compare`，session 外使用 `scripts/numerical_alignment/loss_compare.py` 做未截断逐 step `loss`/`grad_norm` 判定。
- **双日志曲线与误差可视化**：直接路由至仓内 [training-log-visualization](../../../../../skills/training-log-visualization/SKILL.md)（`plot_training_logs.py`）绘制 `loss`/`grad_norm` 及绝对/相对误差曲线并归档到 `evidence/`。
- **层/算子级首个分歧定位**：直接路由至仓内 [numerics-debugging](../../../../../skills/numerics-debugging/SKILL.md)（`activation_tracer.py` / `compare_numerics.py`）。接入时须遵守不修改上游 checkout 的仓库规则——从 NPU trainer/profiler 扩展点挂载观测，不直接编辑上游 TorchTitan；注意该工具要求两次对比运行保持相同 dtype 与 seed，跨精度偏差先按低精度专项参考定位。

同步、额外保存与逐算子打印仅用于诊断，正式性能测量前必须撤销；大量张量采集先限定 step、层和 rank，避免诊断 OOM。

## 4. 修复与重新验收

要求逐位一致时，任何差异都不能判为通过。允许改变数值路径时，按实验前约定的数值近似阈值验收；出现 NaN/Inf 一律判为失败。修复使用新候选 ID 与独立源码副本，重新执行局部 forward/backward、完整训练和重复验证，原失败记录保留。

原始任务不支持确定性，或缺少逐 step 的 `loss`/`grad_norm` 时必须保持 `UNVERIFIED` 并拒绝通过，禁止启用 `warn_only` 放行或宣称通过。修改数值算法前，须确认该改动已获任务允许并在候选中声明 `numerical_change=true`，不能静默减少 NS 步数、修改 loss 或更换 optimizer。

## 5. Inductor (AscendC) 编译后的偏差

当 `--compile.backend inductor`（`TORCHINDUCTOR_NPU_BACKEND=ascendc`）下出现 `loss`/梯度漂移或 NaN 时，按以下顺序将问题定界到捕图/反向还是 AscendC 融合与代码生成：

1. **三路对照定界（`eager` → `aot_eager` → `inductor`）**：在相同权重、输入、seed、确定性设置与编译范围下依次对照：
   - 若 `aot_eager` 与 `eager` 即已偏离，问题位于 Dynamo 捕图、AOTAutograd 反向、AC 重算或自定义 op autograd/mutation 契约（含模型开启 FlexAttention 时 `aot_eager` 自动触发的 `regional_inductor`，需先缩小到不含 FlexAttention 的区域验证捕图）。
   - 若 `aot_eager` 通过而仅 `inductor` 偏离，问题位于 Inductor lowering、融合重排或 AscendC AutoFuse 代码生成。
2. **核对梯度累加与重算副作用**：检查被追踪反向是否改变了权重梯度原地累加方式、FSDP 梯度精度与输入精度是否一致，以及 `save_block_ops_level` 或融合重排导致的非逐位一致；标量前若干步一致时仍须对改动区域做逐张量输出与梯度比对。
3. **定位首个偏离融合子图/算子**：在独立诊断进程中开启 `TORCH_COMPILE_DEBUG=1` 并结合当前 `torch_npu` 版本的调试选项（`TORCHINDUCTOR_ASCENDC_DEBUG` 或旧版 `TORCHINDUCTOR_NPU_EXT_DEBUG`）导出 lowered/fallback 摘要与生成核；如目标环境配有 AutoFuse 精度定位技能或仓内 `numerics-debugging` tracer，按子图/融合算子二分定位首个产生超阈值误差或非有限值的 `autofused_*` kernel。
4. **收窄范围或修复后重验**：保留触发偏差的 IR、日志与最小复现；出现 NaN 时立即停止，不换到其他后端继续测性能。撤销全部诊断环境变量后，以收窄编译边界或修复 lowering/算子契约的新候选 ID 重新验证。
