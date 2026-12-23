---
name: train-low-precision-training
description: 根据算力、通信和显存证据设计并验证混合精度、FP8/MXFP8/Block FP8/HiF8、MXFP4 QAT、W4A8/W8A8 及低精度通信（FSDP 预量化、MoE all-to-all）候选；核对目标 SoC/依赖、实际 converter/FQN 命中、scale 与缓存生命周期、分片对齐和反向路径，按仓内精度对齐指南验证数值并结合整网性能判定保留或回退。用户提到低精度训练、量化训练、FP8、MXFP8、Block FP8、HiF8、HiFloat8、MXFP4、QAT、W4A8、W8A8、FSDP 预量化、all-to-all 量化通信、LI/稀疏 attention 量化，或量化后出现精度漂移、NaN、对齐报错或未提速时使用。
---

# 低精度训练与通信

本技能经 `.agents/skills/train-low-precision-training` 符号链接发布；文中的相对链接以本文件在 `.agents/plugins/model-training-tuner/skills/train-low-precision-training/` 下的真实位置为基准。

## 进入条件与分流

输入为当前基线、瓶颈证据（GEMM/GMM 计算、暴露通信、权重/状态搬运或已有量化的转换开销）、目标 SoC 与运行环境、实际数值路径及任务允许的精度模式（`precision.mode`）。低精度优化会改变数值路径，因此必须先确认任务允许近似精度且目标瓶颈确实可被低精度计算或通信缩短，再决定投入。

- **仅分析**：完成第 1、2 步，交付目标环境的低精度能力矩阵、有效配置与 FQN 覆盖、候选范围及其前提与风险后停止，不修改训练配置或启动量化训练。
- **完整调优**：先确认 `precision.mode=tolerance`，再按第 3～5 步冻结数值验收、按最小范围实施、逐层验证数值与组合状态，并完成无 profiler 测量，保留或回退交由主流程判定。
- **多 Agent**：目标环境/算子检索、配置 FQN 追踪与精度独立复核可分路调查，结果按[多 Agent 调度](../train-performance-tuning-workflow/references/agent-orchestration.md)汇总；训练、微基准和精度对齐在同一组设备上串行。
- **任务 `precision.mode` 非 `tolerance` 或未允许改变数值路径**：仅完成能力与成本分析，记录不适用依据，不进入量化训练实施。

## 参考加载时机

正文在首次用到某份参考时给出链接；标注「按需」的参考只在满足条件时读取。

| 参考 | 读取时机 |
| --- | --- |
| [NPU 诊断入口](../../references/npu-training-diagnosis.md) | 第 1 步核对测量环境与基线状态 |
| [低精度 recipe、范围与部署检查](references/recipe-selection.md) | 第 2 步追踪执行链、recipe/FQN 命中、scale 生命周期与通信分片，始终读取 |
| [低精度数值实验与故障定位](references/numerical-validation.md) | 第 3～5 步冻结数值验收、执行实验阶梯与故障分流，始终读取 |
| [PR 经验卡](../../references/pr-experience.md) | 第 2、3 步形成候选后，查阅“低精度通信”“显存”“算子”等方向的相关条目 |
| [测量与精度](../../references/measurement-precision.md) | 第 3、5 步确定 20 步测量窗口、精度判定与对比曲线绘制要求 |
| [算子检索](../train-operator-replacement/references/operator-discovery.md) | 按需：核对目标环境的 `torch_npu`、CANN 或 `torchao_npu` 算子注册与签名 |
| [CLI 参考](../../references/cli-contract.md) | 按需：通过 CLI 登记低精度候选（`numerical_change=true`）或读取 run/compare 产物 |
| `train-debugging`（运行故障诊断 / 精度诊断） | 按需：缺少 `torchao_npu`/自定义算子、对齐校验报错、启动失败，或出现精度漂移、NaN/Inf 时按该技能排查（若尚未合入当前仓库，先按本技能参考页与仓内 `numerics-debugging` 定位） |

## 1. 从证据区分目标并选择策略

按 [NPU 诊断入口](../../references/npu-training-diagnosis.md)核对测量环境，确认参考运行未遗留改变数值或同步行为的调试开关。结合 profiling 与基线配置，将耗时对应到具体的低精度可优化环节，再选择最小候选：

| 当前证据与目标 | 可检查的方向 | 成本与能力门槛 |
| --- | --- | --- |
| GEMM/GMM 位于关键路径，实际使用较高精度 | 支持目标模型与 shape 的量化计算 recipe（如 MXFP8/Block FP8/HiF8/W8A8/W4A8） | fwd、dgrad、wgrad 的真实 kernel 与 accumulation dtype，不能只看权重 dtype |
| 大消息通信暴露、带宽有测量依据 | FSDP 权重预量化（`enable_fsdp_prequantize`）或 MoE all-to-all 量化通信（`all_to_all_quant_format=mxfp8`） | payload、scale、padding、packing、量化及同步总成本；不同 collective 分开验证 |
| 权重/状态搬运或驻留限制训练 | 压缩存储、延迟缩放或已支持的低精度状态策略 | 解码、master weights、误差与更新；先区分存储压缩与原生低精度计算 |
| 已量化但 quant/dequant/layout 成为热点 | 复用有效量化结果（如预量化复用、DTS）、融合转换或调整范围 | 更新、AC 重放或图重放后缓存仍正确，不能保留过期 scale/权重 |
| 目标是适应部署量化误差 | QAT/fake quant（如 routed expert MXFP4 QAT、W4A8_MXFP、KV norm/LI/稀疏 attention 量化） | 训练质量与部署对齐任务；不预设位宽更低就能提高训练吞吐 |
| 只有小 kernel 下发或路由等待 | 先做 [算子替换](../train-operator-replacement/SKILL.md) / [图优化](../train-graph-optimization/SKILL.md) | 低精度硬件峰值算力不是瓶颈证据 |

计算、通信、存储与 fake quant 可以同时存在，但首轮只改变一个可解释因素。已有混合量化基线按实际 recipe 和开启字段描述，不标成纯 BF16，也不能为了构造对照而擅自关闭基线已启用的量化。

## 2. 建立执行链、有效配置与能力清单

按 [低精度 recipe、范围与部署检查](references/recipe-selection.md)第 1、2 节追踪完整执行链：launcher/有效配置 → `QuantizationExtensionConfig` → `apply_quantization_converter` / `_recipe_converters` / FQN 匹配 → 实际模块与 tensor wrapper → fwd/dgrad/wgrad kernel → optimizer/通信，并将环境、源码入口、命中与未命中的 FQN 及例外层原因写入 `analysis/quantization-stack.md`。

- **核对运行环境与依赖**：按 [recipe 参考](references/recipe-selection.md)第 1 节在训练实际使用的容器与解释器中执行只读包检查（不导入 `torch`），并结合 [算子检索](../train-operator-replacement/references/operator-discovery.md) 核对 SoC、CANN、`torch_npu`、`torchao`、`torchao_npu` 及算子包（如 `cann_ops_transformer` 的 V4.1 QLI/QSLI、`kv_compress_epilog`）的实际导入来源与版本。配置枚举存在或包能导入不等于算子可训练；当前仓低精度路径面向 A5（Ascend 950），不能凭 A3 的 BF16 经验外推。依赖不匹配时先定位适配版本，不自动升级共享环境。
- **建立精确 dtype 与 scale 清单**：在 `attempts/<ID>/dtype-map.md` 中明确权重存储、master weight、activation、输出、梯度、accumulation、optimizer state、通信 payload 与 scale 的 dtype；记录量化格式、粒度、轴、scale 编码与更新时机（current scaling vs HiF8 DTS）、舍入、饱和、padding、transpose 和保存值。MXFP8、Block FP8、HiF8、MXFP4 QAT、`W4A8_MXFP`、`W8A8_MXFP8` 与 `W4A8_W8A8_MIX` 不能互换名称或参数。
- **区分模型与开关边界**：DeepSeek-V4/V4.1 使用 `all_mxfp8`、`all_hif8`、`mix`、`all_block_fp8`，Qwen3.5 dense 使用 `W4A8_MXFP`、`W8A8_MXFP8`、`W4A8_W8A8_MIX`（不支持 Qwen3.5 MoE）；`save_block_ops_level` 属于选择性重计算保存策略而非位宽切换，且开启后不保证逐位一致。
- **查阅历史经验**：形成候选后查阅 [PR 经验卡](../../references/pr-experience.md)中“低精度通信”“显存”和“算子”方向的条目，把“限制与边界”和“应避免”写入前置检查与回退条件，避开已知问题（如 `EFSDP=1` 预量化抬高显存、分片未按 `block_size×2` 对齐、wrapper 引用替换触发重编译等）。

## 3. 冻结数值验收与最小实施范围

按 [低精度数值实验与故障定位](references/numerical-validation.md)第 1、2 节在修改前冻结对比对象、数据、初始状态和预算，写入 `attempts/<ID>/precision-plan.md`。阈值与训练长度沿用仓内精度对齐指南与[测量与精度](../../references/measurement-precision.md#精度验证)的约定，不事后放宽。

- **从最小可解释范围开始**：优先选择有瓶颈证据的模块族或明确 FQN（例如通过 `w4a8_fqns`/`w8a8_fqns` 或 `fsdp_prequantize_fqns` 显式划定）。先验证一次完整参数更新，再覆盖连续不同输入；扩大范围、切换 recipe 或将敏感层回退为高精度时，均派生新候选 ID 并记录依据，不静默修改原候选以通过验收。
- **声明数值变化**：在 `precision.mode=tolerance` 的任务下，通过 CLI 登记候选时显式声明 `numerical_change=true` 并保持 `deterministic=true`，使 `compare` 按数值近似阈值核对 20 步 `loss` 和 `grad_norm`。
- **AMP 与梯度缩放（适用时）**：按实际 dtype 与 backend 支持决定是否启用 scaler，不默认 BF16 需要 scaler。启用时验证梯度累积完成后再 unscale/clip、溢出 skip/update 与 scheduler 步进的关系，以及 scaler checkpoint 状态；不能通过更多跳过更新换取吞吐收益。

## 4. 分片、通信、重算、图与恢复

- **逐 rank 核对分片与对齐**：检查 local shard、切分轴、量化块（block/tile）、scale 布局、padding 与真实长度。全局维度可整除不代表 local shard 可整除：例如 FSDP `fp8` 预量化要求本地分片末两维均为 `block_size×2`（默认 64）的倍数，dense `Shard(0)` 需满足 `dim0 % (64 × dp_shard × cp) == 0` 且 `dim1 % 64 == 0`（CP 与 `dp_shard` 折叠切分）；`mxfp4` 要求末维满足对齐。对齐失败会直接抛 `RuntimeError`；改变卡数、mesh、CP 或白名单后必须重新验证。
- **计算与通信分开验证**：先验证计算量化，再单独验证 FSDP 权重预量化（`enable_fsdp_prequantize`）或 MoE all-to-all 量化通信（`all_to_all_quant_format=mxfp8`）。确认通信方向与归约语义：all-gather 预量化只改变参数通信，不改变梯度 `reduce_dtype`；MoE MXFP8 all-to-all 仅用于正向 dispatch 与反向 combine，且 `qdata` 与 `scale` 分开传输；`EFSDP=1` 时开启 FSDP 预量化没有通信收益，只会提前量化并抬高峰值显存。
- **核对状态生命周期与组合路径**：AC replay、梯度累积、optimizer 更新、HiF8 延迟缩放（`hif8_scale_interval > 1` 的跨 rank amax MAX-all-reduce）、图捕图/重放与 checkpoint resume 都可能影响 amax、scale 或量化缓存。核实每类状态的 owner、更新点、失效条件和保存恢复语义；组合验收覆盖真实不均匀 MoE、空 expert、尾块、动态 metadata 与连续 batch，细节见 [recipe 参考](references/recipe-selection.md)第 4 节。

## 5. 验证顺序、证据汇总与保留判定

按「原路径对照 → 模块级 fwd/dgrad/wgrad 与一次更新 → 20 步整网数值对齐 → 按主流程阶段次数执行的无 profiler 性能与峰值显存测量 → 组合及 resume」推进；每步记录通过范围，尚未覆盖的环节保持 `UNVERIFIED`。量化、scale、pack/unpack、layout、通信与 workspace 开销全部计入测量。

1. **核对量化生效证据**：每次运行结束后，按 [recipe 参考](references/recipe-selection.md)第 3 节检查 `effective_config-rank*.json` 中各 rank 的 `extension.quantization.*` 一致性，并用 `rg` 核对启动日志中的 `Applied TorchAO-NPU quantization summary`、`[Converter]` 命中 FQN、`fsdp_prequantize whitelist` 来源及配置/对齐告警。
2. **完成数值对齐与对比曲线**：通过 CLI `compare`（或在 session 外使用 `python3 scripts/numerical_alignment/loss_compare.py <修改前提交> <修改后提交> --steps 20 --mode close`；不改变计算时用 `--mode bitwise`）核对 20 步 `loss` 和 `grad_norm`，并按[测量与精度](../../references/measurement-precision.md#精度验证)调用日志曲线绘制脚本将对比图归档到 `attempts/<ID>/evidence/precision-curves-<候选运行ID>.png`。
3. **按三项检查判定保留或回退**：结合 `compare` 结果按[单项保留判定](../train-performance-tuning-workflow/references/validation-report.md#2-单项保留判定)检查性能（相对 reference 提升 `≥ 1%` 且通过噪声筛查）、显存（全卡设备侧 `npu-smi` 峰值占比 `≤ 90%`）与精度和训练语义。未通过或证据不足时回退并保留原始产物。

| 观察 | 下一步 |
| --- | --- |
| 某层误差集中、饱和或零化明显 | 核对 scale/轴/输入分布与 `dst_type_max`，收窄范围或更换已支持 recipe，派生新候选 |
| 首步正常，多步更新后偏差扩大 | 查 scale/DTS 更新时机、量化缓存失效、AC replay、optimizer/scaler 状态 |
| shard/packing 对齐报错或白名单零命中 | 按并行度代入判定式收窄 `fsdp_prequantize_fqns` 或评估语义正确的 padding，不静默回退 |
| 局部算子更快、整网不快或峰值升高 | 拆 quant/dequant/layout/通信开销与重叠，检查 `EFSDP=1` 提前量化等副作用，未达门槛则回退 |
| 性能与 20 步对齐通过，但 resume/长训未覆盖 | 仅报告已验证范围，未覆盖项标 `UNVERIFIED`，不宣称完整长程训练可用 |
| 出现 NaN/Inf 或不明偏差 | 立即停止性能测量，按 `train-debugging` 技能的精度诊断流程（若尚未合入当前仓库，先按[数值实验参考](references/numerical-validation.md)第 4 节与仓内 [numerics-debugging](../../../../skills/numerics-debugging/SKILL.md)）定位首个分歧 |

## 交付

按[交付约定](../train-performance-tuning-workflow/references/deliverables.md)保存本专项的记录：

- `analysis/quantization-stack.md`：目标 SoC/依赖与导入来源、配置到 converter/FQN 的实际执行链、命中与未命中清单、候选范围表（前提、风险和优先级）。
- `plans/<ID>.md`：逐项方案，写明量化格式与范围、scale/通信机制、数值验收口径、预期缩短区间、证伪条件与回退办法。
- `attempts/<ID>/`：`precision-plan.md`（模块级与整网对照设计）、`dtype-map.md`（计算/通信/状态 dtype 与 scale 生命周期）、`verification.md`（含模块级指标、20 步整网对比、对比曲线路径、组合与恢复状态）和 `result.md`，并链接原始日志、有效配置与匹配 profile。

专项记录随实际进度填写；尚未执行的验证标未执行并写原因。`verification.md` 从首次实际验证起建立，失败验证也记录，不为填满交付件虚构结果。

## 完成条件

- **仅分析**：SoC/依赖版本与导入路径有实测或只读检查依据，配置到 converter/FQN 的映射核对到当前源码，候选清单写明范围、前提、风险与下一动作，不适用项附依据。
- **已实施**：每个候选有实际生效证据（有效配置、量化摘要与 converter/白名单日志），模块级对比、一次更新、20 步整网对比（含对比曲线）及无 profiler 性能与峰值显存结果完整记录，并给出保留或回退结论；未覆盖的组合、resume 或长程收敛明确标注。
- **非 `tolerance` 模式或不允许改变数值路径**：记录不适用依据与能力/成本分析结论，未改动数值路径。
- **可复现性**：原始日志、有效配置、对比曲线和 profile 均可通过交付件中的路径复现。
