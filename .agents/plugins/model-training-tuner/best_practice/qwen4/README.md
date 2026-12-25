# Qwen4-35B-A3B 在昇腾 A5 上的训练性能调优

在 8 张昇腾 A5（Ascend 950DT，单卡 96 GiB HBM）上训练完整 40 层的 Qwen4-35B-A3B 纯文本续训（CPT）任务时，原始 `CP=2 × FSDP=4, MBS=1, GA=4` 配置的单步中位耗时达 **5.517 秒**，单卡稳态吞吐仅 **737.8 tokens/s**，模型算力利用率（MFU）只有 **3.58%**。性能分析显示，未掩盖通信占比达 **30.7%–36.7%**，单步下发 **102,014** 个小算子，通信与 Host 侧下发同时成为瓶颈。

本次基于 `torchtitan-npu`（`0.3.0` 分支）开展全流程调优。在严格确定性（`--debug.deterministic`、禁用 `warn_only`）和单卡显存峰值不超过 90% 的约束下，先通过调整并行切分与微批大小建立新的单机 8 卡基线（**2,026.2 tokens/s**），再叠加 7 项与基线逐位一致的代码级优化，将单机 8 卡稳态吞吐提升至 **2,538.6 tokens/s**（三次独立复测均值，单步中位耗时 **1.583 秒**，MFU **12.31%**，整机 **20,309 tokens/s**），达到原始基线的 **3.44 倍**。同时补充了按需启用的 Qwen4 低精度训练支持，并在双机 16 卡上完成固定全局批量扩卡（强扩展）与保持单卡微批扩卡（弱扩展）验证：在保持单卡微批不变（`MBS=2, GBS=32`）时，BF16 达到 **98.19%** 的弱扩展效率（**2,492.6 tokens/s/卡**）；启用 `BlockFP8` 与 FSDP 权重预量化后进一步达到 **2,632.9 tokens/s/卡**（16 卡 **42,126 tokens/s**，较双机 BF16 再提高 **5.63%**，单卡显存峰值降至 **60.95%**）。

## 实验环境与调优耗时

本次调优由 Agent 结合仓内 `model-training-tuner` 插件在两台 8 卡昇腾 A5 节点上自动完成（主节点串行执行正式评测，辅节点并行开展算子微基准与方案验证）。

| 项目 | 记录值 |
|---|---|
| Agent Harness | Antigravity + 仓内 `model-training-tuner` 插件（`/goal` 无人值守迭代） |
| 驱动模型 | Gemini Neon（高推理模式） |
| 目标模型与任务 | 完整 40 层 Qwen4-35B-A3B（30 层 GDN + 10 层 QSA，256 专家 Top-8，55.5B 总参数（含大词表与 PLE）），纯文本 CPT，`seq_len=2,048`，`GBS=16`，`c4_test`，随机初始化 |
| 软件环境 | CANN `9.3.0-beta.1`、PyTorch `2.14.0`、`torch_npu 2.14.0`、`triton-ascend 3.6.0.post2`、`fla 0.6.0` |
| 起止时间 | 2026-12-23 20:14 至 2026-12-24 05:20（端到端总耗时约 **9 小时 6 分钟**） |
| 阶段耗时拆解 | 容器配置与 Ascend 950DT FLA 确定性适配约 **1 小时 10 分钟**；基线 3 次复测与 profiling 采集约 **13 分钟**；基线双 rank 408 万事件离线 trace 解析约 **5 小时 9 分钟**；全部优化迭代、复采 profiling、单机 3 次验收、双机 16 卡验证与报告整理约 **2 小时 34 分钟** |

剔除基线离线 trace 解析的等待时间后，实际调优与验证总耗时约 **3 小时 57 分钟**，其中优化实验迭代、复测验收与双机验证合计约 **2 小时 34 分钟**。

## 优化项说明

图 1 中，单机 8 卡的演进分为「并行与批量调整」和「七项无精度损失的代码优化」两个阶段，另有一项按需启用的低精度训练能力。下表中涉及的 `skip_last_layers`、`FusedLMHeadChunkedLossWrapper`、`MemEffQwen4RMSNorm`、三项 Ascend Triton 算子及 `--extension.quantization.enable-fsdp-prequantize` 完整代码实现位于关联 PR [!1655](https://gitcode.com/cann/torchtitan-npu/merge_requests/1655)。以下按实施顺序简要说明每一项改动的做法与实测效果。

| 优化项目 | 做法与原理 | 单卡实测吞吐 | 精度对齐 |
|---|---|---|---|
| 调整为 `CP=1 × FSDP=8`（`GA=2`） | 在 `seq_len=2,048` 下取消 2 路上下文并行，消除 30 层 GDN 产生的 728 次 `AllToAll` 通信，并将 55.5B 总参数与优化器状态扩展为 8 路分片，释放约 25 GiB 显存。 | 737.8 → 1,435.1 tokens/s（`+94.5%`） | 重建基线 |
| 增大微批至 `MBS=2, GA=1` | 消除梯度累积，使每步 FSDP 权重收集、梯度规约与 Host 侧算子下发次数减半，同时将矩阵乘 `M` 维从 2,048 扩大到 4,096，单专家有效 token 数翻倍。 | 1,435.1 → 2,039.1 tokens/s（新基线 3 次均值 **2,026.2**） | 重建基线 |
| 2 层 FSDP2 前向与反向预取 | 在 `parallelize.py` 为全部 40 层配置显式 2 层 forward/backward prefetch，使权重 `AllGather` 与前一层计算重叠，通信掩盖率从 27.4% 提升至 89.3%。 | 2,026.2 → 2,149.9 tokens/s（`+6.1%`） | `exact_scalars` |
| 尾部层关闭全量激活重算（`skip_last_layers`） | 在 `override/common/activation_checkpoint.py` 增加无 `TorchDispatchMode` 额外开销的 `skip_last_layers` 选项，`FSDP>=8` 时先对末尾 8 层关闭全量激活重算，用显存余量换取计算时间。 | 2,149.9 → 2,202.5 tokens/s（`+2.5%`） | `exact_scalars` |
| FP32 融合分块 Loss（`FusedLMHeadChunkedLossWrapper`） | 通过 `override.imports` 启用 32 分块融合 `lm_head` 与交叉熵反向，精确匹配 `[model.norm, model.lm_head]` 组的 `FSDPParam` 并以 FP32 累加到 `unsharded_accumulated_grad`，减少逐块中间回写并降低 0.90 GiB 显存占用。 | 2,202.5 → 2,261.0 tokens/s（`+2.7%`） | `exact_scalars` |
| 显存优化 RMSNorm、2D PLE 与 14 层关重算 | 新增反向重算 FP32 归一化的 `MemEffQwen4RMSNorm` 以省去 FP32 激活保存，将 PLE scatter/gather 改为 2D 索引消除高维转置，并用释放的显存将关闭全量重算的层数增至 14 层。 | 2,261.0 → 2,329.8 tokens/s（`+3.0%`） | `exact_scalars` |
| Triton 超连接加权融合（`HCMix`） | 将 81 处 4 路残差超连接（Hyper-Connection）加权融合改写为固定二叉树求和的 Ascend Triton 算子（单算子加速 3.32 倍），单步 `Transpose` 总耗时从 71.75 ms 降至 24.65 ms。 | 2,329.8 → 2,377.4 tokens/s（`+2.0%`） | `exact_scalars` |
| Triton 逐元素融合 `Qwen4RMSNorm` | 针对复采 profiling 暴露的 187 ms 细碎归一化算子，将规约留在 PyTorch 以保持浮点结果逐位一致，将其余逐元素转换与 `(1 + weight)` 缩放融合进 Triton 算子（单算子加速 2.62 倍）。 | 2,377.4 → 2,491.7 tokens/s（`+4.8%`） | `exact_scalars` |
| Triton 门控归一化 `Qwen4GatedNorm` 与 16 层关重算 | 针对 Qwen4-35B-A3B 的 `sigmoid` 门控归一化，复用 `torch.ops.aten.sigmoid_backward` 并将其余逐元素计算融合进 Triton 算子（单算子加速 2.45 倍），再释放约 2.06 GiB 激活显存，将关闭全量重算的层数扩至 16 层。 | 2,491.7 → 2,539.8 tokens/s（3 次验收均值 **2,538.6**，`+1.9%`） | `exact_scalars` |
| Qwen4 低精度训练支持（按需启用） | 新增 `torchao` 的 Qwen4 量化配置，支持 `BlockFP8`、`MXFP8`、`HiF8`、`MXFP4` 及 `--extension.quantization.enable-fsdp-prequantize`，将 32.2B MoE 专家权重的 FSDP `AllGather` 通信量减半。 | 单机 `+0.29%`（显存 `-3.80 GiB`）；双机 `GBS=32` **`+5.63%`**（显存 `-4.01 GiB`） | Loss 对齐（按需启用） |

![Qwen4-35B-A3B 单机八卡与双机十六卡的单卡吞吐瀑布图](../../../../../docs/assets/qwen4_tuning_throughput.png)

*图 1　每增加一项改动后的单卡稳态吞吐。统一取 rank 0 第 11–20 步日志吞吐均值，标签取整。上图虚线上方为相对原始基线的并行与批量调整，虚线下方以新基线 3 次复测均值（2,026.2 tokens/s）为对照逐项叠加，末项为最终组合 3 次复测均值（2,538.6 tokens/s，相对新基线 +25.29%，达到原始基线的 3.44 倍）。下图为双机 16 卡强扩展（GBS=16）与弱扩展（GBS=32）下 BF16 与 BlockFP8 预量化的对照。两幅图共用相同横轴，画法参考 [PyTorch 与 TorchTitan 的万亿参数 MoE 训练报告，图 1](https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/)。*

## 算子融合与图编译方案选型

在 256 专家 Top-8 的随机初始化 MoE 训练中，我们依次验证了三类常见加速方案，均观察到明确的精度或编译成本边界：

1. **CANN 融合算子（`npu_rms_norm`、`npu_rotary_mul`、`npu_swiglu`、TND FlashAttention）**。整网吞吐虽然可达 2,102–2,319 tokens/s，但任意 `1e-6` 量级的 FP32 规约顺序差异都会在第 13–20 步翻转 1–3 个边界 token 的 Top-8 路由选择，导致 `loss` 相对误差虽小于 0.05%，`grad_norm` 最大相对误差却放大至 2.7%–4.6%，未满足严格数值对齐要求。
2. **整网与区域 `torch.compile`**。由于模型包含变长序列打包分支、FLA 变长 `cu_seqlens` 算子和 32 块手动反向，`parallelize_qwen4` 已对整网编译设置了限制检查。针对非变长高频子模块（`Qwen4GatedResidual` 和 `Qwen4MLP`）做区域编译实测后，`aot_eager` 呈负收益（`0.94×` / `0.66×`）；`inductor`（AscendC AutoFuse）稳态虽达 `2.06×`，但首次编译耗时达 **239.2 秒**，且权重梯度最大绝对误差达 `0.125`。
3. **PyTorch 规约 + Triton 逐元素融合**。将规约运算（`mean`、`sum`）和超越函数（`sigmoid`、`aten.sigmoid_backward`）留在 PyTorch，确保浮点规约顺序与基线完全一致；将其余访存密集的逐元素计算、类型转换与缩放融合进 Ascend Triton 算子。三项自研算子均通过 `0 / 16,777,216` 逐元素精度比对，首次编译低于 2 秒，单算子稳态加速 **2.45–3.32 倍**，在数值精度和编译开销上均优于区域图编译。

## 显存占用与双机 16 卡扩展性分析

![Qwen4-35B-A3B 单机八卡与双机十六卡的单卡显存峰值](../../../../../docs/assets/qwen4_tuning_memory.png)

*图 2　单卡显存峰值取训练全程每 2 秒轮询一次的 `npu-smi` 实测最大值（单卡 HBM 总容量 96.00 GiB）。上图为单机 8 卡中的全卡最大值，虚线标出 90% 显存上限（86.40 GiB）；下图为双机 16 卡中十六张卡的最大值。两幅图使用独立横轴。*

单机 8 卡的显存调整遵循「先释放空间，再以显存换吞吐」的思路：调整并行与批量建立新基线后，显存峰值从 **81.26 GiB（84.65%）** 降至 **74.67 GiB（77.78%）**；开启 2 层预取和对尾部 8 层关闭全量重算后，峰值升至 **82.45 GiB（85.88%）**；随后融合分块 Loss、`MemEffQwen4RMSNorm` 与 Triton 门控归一化累计释放约 **5.5 GiB** 激活显存，使关闭全量重算的层数得以在 90% 上限内增至 16 层，最终 3 次复测稳定在 **86.23 GiB（89.82%）**。两类更激进的显存方案均被放弃：对尾部 12 层关闭 `reshard_after_forward` 会将显存推高至 **92.41%** 且吞吐提升不足 1.1%；对 160 个子模块启用细粒度选择性重算因内存池碎片与抖动反而造成吞吐下降且超出 90% 显存上限。

扩展到双机 16 卡后，强扩展与弱扩展呈现出明显差异（见下表）：

| 双机 16 卡配置 | 精度模式 | 单卡稳态吞吐 | 16 卡整集群吞吐 | 稳态 MFU | 十六卡中的最高显存峰值 | 相对对比 |
|---|---|---:|---:|---:|---|---|
| `DP=16, MBS=1, GA=1, GBS=16` | BF16 | 1,137.7 tokens/s | 18,203 tokens/s | 5.52% | 53.08 GiB（55.29%） | 低于单机 8 卡最优（20,309） |
| `DP=16, MBS=1, GA=1, GBS=16` | `BlockFP8` + 预量化 | 1,090.2 tokens/s | 17,443 tokens/s | 5.29% | 49.21 GiB（51.26%） | 较同配 BF16 `-4.18%` |
| `DP=16, MBS=2, GA=1, GBS=32` | BF16 | **2,492.6 tokens/s** | **39,882 tokens/s** | **12.09%** | 62.52 GiB（65.13%） | 8→16 卡弱扩展效率 **98.19%** |
| `DP=16, MBS=2, GA=1, GBS=32` | `BlockFP8` + 预量化 | **2,632.9 tokens/s** | **42,126 tokens/s** | **12.77%** | **58.51 GiB（60.95%）** | 较双机 BF16 **`+5.63%`**，较单机 BF16 **`103.71%`** |

1. **固定小批量（`GBS=16`）应停留在单机 8 卡**。拆到 16 卡后单卡 `MBS` 降至 1（每专家平均仅 64 个 token），计算密度减半且跨机通信无法被掩盖，整集群吞吐低于单机 8 卡；低精度在该批量下也因动态量化开销高于通信收益而下降 4.18%。
2. **保持 `MBS=2`（`GBS=32`）时，双机单卡吞吐反超单机并充分放大低精度通信收益**。主要原因有三点：一是 55.5B 总参数的 `ApplyAdamWV2` 优化器更新在 `FSDP=8` 时单步耗时 **188.0 ms**，切分到 16 路后每卡分片减半，优化器耗时减少约 **94 ms**；二是 `MBS=2` 配合 2 层预取保持了足够的计算掩盖窗口，使 BF16 达成 **98.19%** 的弱扩展效率（稳态常规步可达 2,551–2,597 tokens/s）；三是双机下跨机 `AllGather` 成为更突出的通信瓶颈，启用 `BlockFP8` 与 `enable_fsdp_prequantize` 将 32.2B 专家权重跨机通信量减半后，加速比从单机的 `+0.29%` 扩大到 **`+5.63%`**，同时显存峰值降至 **60.95%**，每卡仍留有约 **37.5 GiB** 余量可用于进一步减少重算或增大微批。
