# 低精度数值实验与故障定位

先将本页决策写入 `attempts/<ID>/precision-plan.md`。精度验收按仓内的[精度对齐开发指南](../../../../../../docs/developer_guides/numerical_alignment.md)执行，阈值和训练长度沿用[测量与精度](../../../references/measurement-precision.md#精度验证)的约定，不另行设定。量化特有的统计只用于定位问题，不作为验收标准。

## 1. 验收层次与辅助诊断

| 层次 | 对照与输入 | 需要保存的证据 | 通过不能证明的事项 |
| --- | --- | --- | --- |
| 模块与更新（指南 3.2 节） | 原实现与候选，同输入/权重/上游梯度 | forward、dgrad、wgrad 的指南指标（`mean_ae`、`max_re`、`mean_re`、`cos`）及一次参数更新 | 长程累积误差 |
| 整网多步（指南 3.4 节，调优筛选 20 步） | 相同初始状态/checkpoint、数据/RNG、确定性训练与更新次数 | CLI `compare` 给出的逐 step `loss`/`grad_norm` 比较结果（`tolerance_scalars`）及对比曲线图 | 100 步及以上长期收敛 |

量化原语的 scale 分布、饱和/零化率、非有限值，以及关键激活、路由和 aux loss 的变化作为辅助证据保存，用来解释上面两层出现的差异，本身不构成验收层次。

量化误差用真实激活和梯度分布验证，补充全零、近零、离群值、大动态范围、尾块、非连续、空 expert 与极不均匀路由；正态随机输入只作为补充。FP64 gradcheck 仅在接口支持且算法适合时使用，不能套用到离散量化/STE 并把不支持写成训练梯度错误。

相对误差的分母沿用指南的定义，下限为 `1e-4`；不能仅挑平均值掩盖少量严重错误。NaN/Inf 单独列出，不被 `nanmean` 或容差过滤（对齐工具直接判 `non_finite` 失败）。离散 TopK/路由（含 V4/V4.1 量化 LI/QLI/QSLI）记录命中、tie 和下游影响，不能仅用 score 误差证明索引语义等价。

## 2. 实验阶梯

1. **冻结参考与实际配置**：记录参考路径的模块清单、所有 dtype 与实际生效配置；若基线已有量化，只比较本轮单因素变化。
2. **局部模块与单次更新**：对目标 FQN 执行原语/模块 fwd、dgrad、wgrad 与一次真实 optimizer 更新，确认反向未回退到高精度慢路径且更新后权重/缓存状态正确；记录模块级 reference、指标和 PASS/FAIL 到 `verification.md`。
3. **跨步与动态边界**：连续不同 batch 运行，跨越梯度累积边界、scale/DTS 刷新点、AC replay 与 checkpoint 恢复，记录首个分歧位置。
4. **真实分片与多 rank**：覆盖全部被替换参数的梯度与对应通信（FSDP 预量化或 MoE MXFP8 all-to-all），核对各 rank 对齐与有效配置一致。单模块微基准只用于候选排序，不替代整网测量。
5. **20 步整网数值对比与曲线归档**：
   - 在调优 session 中，确认任务 `precision.mode=tolerance` 与 `deterministic=true`，在候选中声明 `numerical_change=true`（判定规则见[CLI 契约](../../../references/cli-contract.md#精度比较)）。
   - 核对 `effective_config-rank*.json` 与启动日志确认量化摘要和白名单生效后，运行 `compare` 核对 20 步 `loss` 和 `grad_norm`。
   - 按[测量与精度](../../../references/measurement-precision.md#精度验证)调用日志曲线绘制脚本生成对比图，归档到 `attempts/<ID>/evidence/precision-curves-<候选运行ID>.png` 并在 `verification.md` 链接。
   - 在 session 外单独验证一次改动时，可使用 `python3 scripts/numerical_alignment/loss_compare.py <修改前提交> <修改后提交> --steps 20 --mode close`（不改变计算时用 `--mode bitwise`；长程收敛核验可提高 `--steps` 至 100 及以上）。
6. **无 profiler 性能测量与范围变更**：数值通过后按主流程阶段次数执行无 profiler 测量。扩大 FQN、调整 `dst_type_max`/`hif8_scale_interval`、叠加通信预量化或结合图编译/AC 后，派生新候选重新验证，不复用旧候选的通过结论。

## 3. AMP 与梯度缩放（适用时）

先确认 backend 的 autocast/GradScaler 支持及 recipe 所需 dtype。梯度累积期间保持缩放语义一致，完成有效 batch 后再 unscale 和 clip；核实 optimizer step 是否被 overflow 跳过，以及 scheduler/step counter 如何推进。保存 scaler 状态并检查恢复。参考 [PyTorch AMP 示例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)，API 和设备支持需按部署版本确认。

低精度候选如果出现更多跳过更新，性能比较须标注工作量不等价；不能把跳过更新的时间计为同工作量收益。损失缩放无法替代对量化 scale、饱和或 `dst_type_max` 截断的检查。

## 4. 诊断分流

| 现象 | 首轮区分实验 | 需要保留的证据 |
| --- | --- | --- |
| 启动报 `ValueError` / `RuntimeError` | 核对启动日志中的量化摘要、recipe 兼容性、白名单匹配与 `Cannot quantize sharded weight before FSDP`（`dim0 % (64 × dp_shard × cp)` 对齐） | 报错栈、有效配置、各层权重全局/本地 shape 与 mesh |
| 首步误差大或饱和严重 | 同一捕获输入分别验证 quant、matmul、输出转换与 `dst_type_max` | scale 轴/范围、饱和率、pack/unpack、accumulation dtype |
| dgrad 正常、wgrad 异常 | 单独比较 wgrad 的输入、转置路径与反向重量化 | 保存的量化 operands、transpose 后 scale、反向算子签名 |
| 前几步正常，多步更新后恶化 | 每次更新与 DTS 窗口前后检查量化缓存、amax history 与 master weights | 更新计数、缓存版本、amax history 与跨 rank 归约结果 |
| AC 或 `save_block_ops_level` 开启后恶化 | 同 recipe 分别记录 forward 与 replay 状态，并单因素对照 `save_block_ops_level=0` | RNG、scale 更新时机、保存 tensor/mutation 与编译核差异 |
| 只在多 rank 或 EP/CP 下出错 | 固定输入查每 rank shard/scale、DTS 归约组与 all-to-all 通信编码 | group、local shape、真实长度、归约/拼接顺序 |
| 只在图重放或 resume 后出错 | 比较首轮与下一轮实际读写的状态及编译计数 | 静态输入 buffer、wrapper 对象身份、scale、optimizer/scaler、checkpoint |
| 精度通过但整网更慢或显存升高 | 对照原/新完整量化计算通信链，并检查 `EFSDP=1` 预量化与 BF16 回退 | quant/dequant、packing、workspace、暴露关键路径与 `npu-smi` 峰值 |

不能根据上表直接宣布根因。每次只改变一个诊断因素，真实偏差按 `train-debugging` 技能的精度诊断流程（若尚未合入当前仓库，可先复用仓内 [numerics-debugging](../../../../../skills/numerics-debugging/SKILL.md) 从 NPU 扩展点接入观测）定位到首个分歧。诊断打印、统计与同步在正式性能测量前撤销。

## 5. 保留判定、结果与回退

按[单项保留判定](../../train-performance-tuning-workflow/references/validation-report.md#2-单项保留判定)汇总三项检查（性能 `≥ 1%` 且通过噪声筛查、全卡 `npu-smi` 峰值占比 `≤ 90%`、精度与训练语义通过）：

- `attempts/<ID>/verification.md` 分别列出模块级对比、20 步整网标量与曲线、组合与恢复、性能与峰值显存的 `PASS` / `FAIL` / `UNVERIFIED` 及原始产物路径。
- `attempts/<ID>/result.md` 给出保留、拒绝或暂缓结论，并写明尚未覆盖的范围（如 100 步以上长程收敛、checkpoint resume 或其他并行度）及下一次验证所需预算。
- 回退需恢复原 converter、FQN、量化配置/状态与启动参数，从相同初始状态复跑，不能沿用被候选训练更新过的权重或缓存作为原基线。
