# CPU Offload - 权重与梯度 CPU 常驻，优化器状态可选 CPU/NPU 驻留面

## 背景与挑战

在大规模分布式训练中，模型参数、梯度和优化器状态全部驻留 NPU HBM，显存占用为三者的总和。对于 MoE 模型（如 DeepSeek-V4），仅参数和梯度就可达数百 GB，远超单卡 HBM 容量。

Virtual Optimizer（见 [virtual_optimizer.md](virtual_optimizer.md)）已将优化器 moments 移到 Host 内存，但参数和梯度仍在 NPU 上。当参数+梯度的规模本身成为瓶颈时，需要更彻底的方案：**将三者全部常驻 CPU，仅在计算时按需搬到 NPU**。

## 特性概述

CPU Offload 是一套"CPU 常驻 + NPU 计算"的显存优化方案：

- **参数（权重）**：CPU pinned 存储，forward 前异步预取到 NPU
- **梯度**：backward 后 reduce-scatter 结果直接落 CPU（pinned），第二个 microbatch 起在 NPU 上做分块累加
- **优化器状态**：两种驻留面——默认 **NPU 常驻、step 原地更新**（无逐 step 往返）；
  列出 `swap_optimizer` override 时退回 CPU 常驻 + 每 step 在 NPU 上执行更新计算

**核心思想**：PyTorch FSDP2 的 `CPUOffloadPolicy` 负责参数/梯度的 CPU offload 基础设施；本仓在其上补齐 NPU 侧的性能关键路径（异步预取、NPU 梯度累加、NPU 侧 clip、CPU 常驻优化器），使全 offload 训练达到可用的吞吐。

## 启用方式

单一开关，通过命令行：

```bash
# 命令行
--training.enable-cpu-offload
```

优化器状态的驻留面由是否列出 `torchtitan_npu.override.common.optimizer.swap_optimizer`
的 override 决定（数据面始终 offload）：

| 配置 | 参数/梯度 | 优化器状态 |
|------|------|------|
| 仅 `--training.enable-cpu-offload`（无需列 override） | CPU 常驻 | **NPU 常驻**，step 原地更新，无逐 step H2D/D2H 往返 |
| 再列出 `swap_optimizer` override | CPU 常驻 | CPU 常驻（历史行为），每 step H2D → NPU 计算 → D2H |

该开关同时驱动两条路径：

| 路径 | 机制 |
|------|------|
| FSDP 数据面 | `parallelize_fn` 读取 flag → `CPUOffloadPolicy()` → FSDPParam 的 `offload_to_cpu=True` |
| 优化器容器 | `TrainerEx` 默认派生 `CpuOffloadNpuStateOptimizersContainer`；列出 `swap_optimizer` 时 override 再派生 `CpuOffloadOptimizersContainer`（两者都安装 FSDP/grad-clip 补丁） |

未开启时，相关补丁模块**不被 import**，训练行为与上游完全一致。

## 架构

```
--training.enable-cpu-offload
├── parallelize_fn → CPUOffloadPolicy → FSDPParam.offload_to_cpu = True
│   ├── forward: unshard 时 CPU pinned 参数 → NPU（多 rank 亦由本仓批量 copy-in 补丁覆盖，单 rank 走 copy-only 预取补丁）
│   └── backward: foreach_reduce → 梯度 reduce-scatter → D2H 落 CPU pinned
│                                    → 第二个 microbatch 起在 NPU 分块累加（本仓补丁）
│
├── TrainerEx 默认派生 → CpuOffloadNpuStateOptimizersContainer（列出 swap_optimizer 时
│   override 再派生 → CpuOffloadOptimizersContainer）
│   ├── 安装 grad_accum.install() + grad_clip.install()（显式、幂等）
│   ├── clip: NPU 侧范数计算 + 系数发布 → 优化器直接消费已缓存的 NPU 梯度
│   └── optimizer: CpuOffloadAdamW / CpuOffloadDistributedMuon
│       ├── 状态 CPU 常驻: 每 step CPU 参数/状态 H2D → 有界 batch work buffer → 计算 → D2H 回 CPU
│       └── 状态 NPU 常驻: 仅 CPU 参数 H2D，状态在 NPU 原地更新，D2H 仅回写参数
│
└── TrainerEx → cpu_dtensor_init.install()
    └── init_weights 时 CPU DTensor 参数在 NPU 上初始化后拷回
```

## 批量传输与显存上界

`CpuStaging` 提供 `submit_h2d_batch` 和 `submit_d2h_batch`。同一批次会按 dtype、设备和存储兼容性拆分 copy group，每个 group 使用一次 `torch._foreach_copy_` 和一个完成 event；pageable CPU tensor 仍通过 pinned bounce buffer 完成异步传输。调用 `wait()` 会等待批次 event 并释放 bounce buffer。

优化器路径按以下方式使用批量传输：

- AdamW 将有梯度的参数组织成多个有界子 batch。每个子 batch 完成参数、梯度和 CPU optimizer state 的 H2D、NPU 更新与 D2H 后再处理下一个子 batch，work buffer 总量受内部字节阈值限制。clip 已缓存的 NPU gradient 会直接复用，不会再次申请梯度 work buffer。
- Muon 按 FlexShard bucket 预取权重和 momentum。权重预取使用独立的准备 lane，参数和 momentum 的 D2H 在 step 尾部按 dtype 和 producer stream 合并提交。
- 梯度累积按 dtype 分组，并继续按 `_CHUNK_BYTES = 64 MiB` 切分。批量路径不会因为 reduce group 较大而申请整组大小的 NPU slab。

cached clip 模式会让工作梯度在 NPU 上保持到 optimizer 消费完成，因此峰值显存仍与全部参与 clip 的梯度规模相关；AdamW 和梯度累积的临时工作区则分别受子 batch 和 64 MiB chunk 限制。

## 组件清单

| 模块 | 职责 |
|------|------|
| `extensions/cpu_offload/staging.py` | `CpuStaging`：有界 pinned 传输环（owner/wait/close 协议） |
| `extensions/cpu_offload/runtime.py` | `GradientClipChannel`：clip→optimizer 显式交接 + `stage_gradient` |
| `extensions/cpu_offload/cpu_offload_adamw.py` | `CpuOffloadAdamW`：公开算子实现，状态驻留面可选（CPU 常驻 / NPU 常驻原地更新）+ NPU 计算 |
| `extensions/cpu_offload/cpu_offload_muon.py` | `CpuOffloadDistributedMuon`：FlexShard 双路径（local + redistribution），momentum 驻留面同上 |
| `extensions/distributed/grad_accum.py` | 梯度累加 + 参数批量 copy-in 预取（单 rank 与多 rank）与批量 D2H |
| `extensions/distributed/grad_clip.py` | clip 补丁：NPU 侧范数计算（cached / bounded 双模式） |
| `patches/torch_npu/cpu_dtensor_init.py` | `Module._init_param` 包装：CPU DTensor 参数 NPU 初始化 |
| `override/common/optimizer.py` | `CpuOffload*OptimizersContainer`：唯一 owner，显式安装/关闭；NPU-state 默认与 CPU-state（含 HostSparse）变体按 `swap_optimizer` 选择 |

## 支持组合

| 并行模式 | 支持 | 说明 |
|----------|------|------|
| DP shard (FSDP) | ✅ | 主路径 |
| HSDP (shard + replicate) | ✅ | 单 rank AG 组走预取补丁 |
| EP (expert parallel) | ✅ | clip 支持跨 EP mesh 的范数归约 |
| CP (context parallel) | ✅ | CP 维度参与范数归约 |
| PP | ✅ | pp_mesh 参与 clip 总范数 all_reduce |
| TP | ❌ | 未测试 |
| 量化训练（Block MX wrapper） | ✅ 部分 | 需保留量化 wrapper 类型；FSDP = 1 走批量 copy-in，FSDP > 1 批量搬运高精度分片、量化 payload 仍逐参数 staging |

## 与量化训练的组合

CPU offload 可与 Block MX 等量化训练同时启用。量化权重在模型中以特殊的张量包装类型保存，CPU offload 需要保证其 pin、拷贝、切分与重建过程都不丢失量化信息和并行语义。

### 基本要求

1. **pin 时保留量化包装类型**：把参数固定到 CPU 内存池时，需要重建同类型的量化权重对象，只替换其底层数据为 pinned 副本，并保留量化配置和 FSDP 扩展信息。未适配池化协议的类型回退原生 `pin_memory`，普通 Tensor 行为不变。
2. **FSDP = 1 时保证设备一致**：当参与参数 all-gather 的 FSDP 分片通信组大小为 1（专家 FSDP 轴 `efsdp = dp_shard × cp × tp / ep == 1`）时，没有参数 all-gather，完整权重由本地分片重建。开启 offload 后本地分片位于 CPU，因此重建时需要把数据搬到设备端，并由 FSDP 管理重建后的存储以便 reshard 时释放；关闭 offload 时该步骤不产生额外搬运。
3. **批量 H2D 准入**：
   - 普通高精度参数可直接进入批量 copy-in。
   - FSDP = 1 时，量化权重以 tensor 子类包装。上游快速路径默认在 pre-all-gather 返回空 payload，再由 post-all-gather 在设备端从本地完整分片重建并量化。量化包装若要在 CPU offload 下进入批量 copy-in，需要显式声明支持这一 size-1 空 payload 契约；批量路径实际会把完整本地高精度分片送到设备，作为 post-all-gather 的输入，因此 post-all-gather 需要能基于该分片重建权重、执行量化并保持 master dtype。
   - FSDP > 1 时，量化包装不进入上述批量 copy-in；CPU offload 会先把高精度分片批量搬到设备端 staging，再逐参数执行 pre-all-gather 量化和通信。
   - 未声明 size-1 契约的量化 wrapper 继续回退上游逐参数路径。

### FSDP > 1 与 FSDP = 1 的路径差异

这里 FSDP > 1 / FSDP = 1 指参与参数 all-gather 的 FSDP 分片通信组大小。两种场景使用不同的执行路径，这是上游 FSDP2 的分片快速路径与 CPU offload 预取需求共同决定的：

| 场景 | FSDP > 1 | FSDP = 1 |
| --- | --- | --- |
| 通信方式 | 需要跨 rank 的 all-gather collective | 无通信，仅本地拷贝 |
| 触发入口 | 参数 all-gather 阶段 | FSDP 单分片快速路径，参数 unshard 与 copy-out 阶段 |
| 权重形态 | 各 rank 先量化本地分片，再 all-gather 量化权重与 scale | 本地完整权重；上游 pre-all-gather 默认返回空 payload，由 post-all-gather 在设备端重建/量化；进入批量 copy-in 时直接以完整本地分片作为 post-all-gather 输入 |
| CPU offload 批量搬运 | 高精度本地分片批量 H2D 到设备端 staging，再按参数执行预量化与 all-gather；量化 payload 本身仍逐参数处理 | 完整本地高精度分片批量 H2D 到设备，作为 post-all-gather 输入并重建/量化 |
| 回退条件 | 参数组少于 2 个、非 `SHARDED`、或参数未适配 staging 时逐参数 H2D | 不支持 size-1 空 payload 契约的量化 wrapper 回退上游逐参数路径 |

两条路径共享批量 copy-in plan 与 H2D 实现，但 collective 与非 collective 的输出 buffer、等待事件、存储管理和量化 payload 契约不同，因此不能简单合并为同一条路径。

限制：

- FSDP > 1 的量化参数组：高精度 CPU 分片先批量 H2D 到设备端 staging；随后每个参数仍需独立执行 pre-all-gather 量化、记录 padding 元数据，并将量化 payload（FP8 数据与多组 scale）逐参数送入 all-gather staging。这里的“逐参数”不包含高精度分片的批量 H2D，量化 payload 本身不进入通用批量 copy-in。
- 路由专家的 `fsdp_prequantize` 关闭时，权重在计算时量化；offload 的 H2D 传输的是高精度分片，批量 copy-in 只减少拷贝份数，不减少字节数。
- `all-to-all` 低精通信（`--extension.quantization.all-to-all-quant-format`）面向 EP token 通信，与参数 all-gather 无关，且当前不支持 DeepEP。

## 显存与带宽权衡

**cached clip 模式**（默认，有 consumer 时）：clip 时全量梯度 H2D 一次，NPU 上算范数后**驻留**，优化器直接消费——每个梯度每 step 只 H2D 一次，代价是 NPU 峰值显存 `O(全部梯度)`。

AdamW 和梯度累积的临时工作区使用有界子 batch 和 64 MiB chunk；cached clip 的工作梯度仍按参与 clip 的梯度总量增长，实际可用显存需要结合模型规模和 clip 配置评估。

**bounded fallback**（无 consumer 时自动退化）：64MB 分块算范数，NPU 峰值 `O(64MB)` 常数，代价是梯度 H2D 两次（clip 一次 + 优化器一次）。实测性能下降明显（全量梯度二次 H2D 为每步秒级），故未暴露为用户选项；如未来超大模型确有需求，可低成本启用。

Chunk 大小（64 MiB）为内部调优常量，非用户配置。

## 与其他特性的关系

| 特性 | 关系 |
|------|------|
| OptimizerStateSwapContainer | 在优化器部分会swap权重和梯度 |
| CpuOffloadOptimizersContainer | 在优化器部分仅swap权重 |
| FullAC (全激活检查点) | 正交：AC 管激活，offload 管参数/梯度/状态；可组合使用 |

## 限制

- 优化器固定支持 `CpuOffloadAdamW` 和 `CpuOffloadDistributedMuon`（Muon）
- `CpuOffloadAdamW` 支持 `fused`、`foreach`、`for-loop`（`fused` 与 `foreach` 不可同时为 `True`）；不支持 `amsgrad`、`capturable`、`differentiable`、复数张量
- 梯度 clip 仅支持 L2 和 inf 范数
- DistMuon 需要 DTensor 参数 + FlexShard compute layout 配置
