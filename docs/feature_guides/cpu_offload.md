# CPU Offload - 权重与梯度 CPU 常驻，优化器状态可选 CPU/NPU 驻留面

> **启动接口说明：** 本文保留旧字段 CLI 的配置示例，不能直接追加到 TorchTitan 0.4.0 启动命令。当前训练参数在 Python recipe 中设置，见 [Python 配置指南](../developer_guides/python_recipes.md)。下文历史命令及支持记录不代表当前依赖下的对应组合已经完成验证。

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

`CpuStaging` 提供 `submit_h2d_batch` 和 `submit_d2h_batch`。同一批次会按 dtype、设备和存储兼容性拆分 copy group，每个 group 使用一次 `torch._foreach_copy_` 和一个完成 event；pageable CPU tensor 仍通过 pinned bounce buffer 完成异步传输。调用 `wait()` 只等待 `track=True` 的批次 handle 并释放对应 bounce buffer；`track=False` 的批次由调用方自行 `wait()`，或在 `close()` / 4 槽环满时回收。

数据面与优化器路径按以下方式使用批量传输：

- 前向 FSDP unshard（单 rank 与多 rank）对全 CPU pinned 参数组直接 copy-in：跳过逐参数 `.to(device)` 临时张量与 `all_gather_copy_in` 二次拷贝，同 dtype 参数直接异步 H2D 写入通信缓冲，需要 storage→compute dtype 转换的参数先异步 H2D 至按流隔离的 NPU `_CAST_SCRATCH`，再在 NPU 侧按 `(src.dtype, dst.dtype)` 批量 `torch._foreach_copy_` 转换（混合目标 dtype 下对齐切片直接转入通信缓冲，仅未对齐切片经输出 scratch + byte-pack）；`_CAST_SCRATCH` 为按 `(device, stream)` 只增不减缓存（常规/对齐路径上界约等于单组最大待转换源参数字节数 + 对齐填充；含未对齐混合目标切片时需额外容纳对应转换后输出张量，均乘以活跃 copy-in 流数），在 `grad_accum.clear()` 时释放。
- AdamW 将有梯度的参数组织成多个有界子 batch，并通过两个乒乓 work 槽复用显存：计算当前子 batch 前先提交下一子 batch 的 H2D，当前子 batch 计算后将 D2H 提交到独立流（`_d2h_stream`），实现下一批 H2D、当前批计算与上一批 D2H 重叠；work buffer 总量上限约为 `2 * _BATCH_BYTES`（单个超过阈值的 entry 会更大）。clip 已缓存的 NPU gradient 会直接复用，不会再次申请梯度 work buffer。
- Muon 按 FlexShard bucket 预取权重和 momentum：准备、通信、本地项与收尾拆分独立流（`_prep_stream` / `transfer_stream` / `_local_stream` / `_finalize_stream`），参数与 momentum 的 D2H 在每个 bucket finalize 末尾按 `(dtype, producer_stream)` 合并提交（`step()` 尾部仅做兜底收尾 flush）；CPU 常驻 `momentum_buffer` 分配在 `PinnedFlatPool("muon-momentum")`（最小 chunk 256 MiB），跳过 pageable bounce 拷贝。
- 梯度累积按 dtype 分组批量执行 H2D/D2H（双流分离，`_BATCH_ACCUM_CHUNK_BYTES = 256 MiB`，每 dtype 维护 2 个只增不减 slab，上界约为 `2 * 256 MiB = 512 MiB` 乘以活跃梯度 dtype 数，在 `grad_accum.clear()` 时释放；pinned 源走 `assume_pinned=True`），首 microbatch 满足 pinned/连续条件的槽位批量 D2H 落 CPU。
- 梯度裁剪（cached 模式）按 dtype 与 pin 状态分批提交 H2D（pinned 批上限 `_CLIP_BATCH_BYTES = 256 MiB` / `_CLIP_BATCH_MAX_TENSORS = 128`，走 `assume_pinned=True`；小 pageable 批按 `_CHUNK_BYTES = 64 MiB` 分批、大 pageable 张量按 `64 MiB` 单张量分片，均以 `track=True` 在 `_cached_local_norm` 退出时回收 bounce）。

cached clip 模式会让工作梯度在 NPU 上保持到 optimizer 消费完成，因此峰值显存仍与全部参与 clip 的梯度规模相关；AdamW、梯度累积（回退路径每 `(dtype, chunk)` 约 `2 * 64 MiB`，批量路径每 dtype 约 `2 * 256 MiB`）与 bounded clip（`64 MiB` chunk）的临时工作区则分别受对应上限约束。

## 组件清单

| 模块 | 职责 |
|------|------|
| `extensions/cpu_offload/staging.py` | `CpuStaging`：有界 pinned 传输环（owner/wait/close 协议） |
| `extensions/cpu_offload/runtime.py` | `GradientClipChannel`：clip→optimizer 显式交接 + `stage_gradient` |
| `extensions/cpu_offload/cpu_offload_adamw.py` | `CpuOffloadAdamW`：公开算子实现，状态驻留面可选（CPU 常驻 / NPU 常驻原地更新）+ NPU 计算 |
| `extensions/cpu_offload/cpu_offload_muon.py` | `CpuOffloadDistributedMuon`：FlexShard 双路径（local + redistribution），momentum 驻留面同上 |
| `extensions/distributed/grad_accum.py` | 批量双流梯度累加 + 参数批量 copy-in 预取（单 rank 与多 rank）与批量 D2H |
| `extensions/distributed/grad_clip.py` | clip 补丁：批量 H2D 与 NPU 侧范数计算（cached / bounded 双模式） |
| `patches/torch_npu/cpu_dtensor_init.py` | `Module._init_param` 包装：CPU DTensor 参数 NPU 初始化 |
| `override/common/optimizer.py` | `CpuOffload*OptimizersContainer`：唯一 owner，显式安装/关闭；NPU-state 默认与 CPU-state（含 HostSparse）变体按 `swap_optimizer` 选择 |

## 支持组合

| 并行模式 | 支持 | 说明 |
|----------|------|------|
| DP shard (FSDP) | ✅ | 主路径 |
| HSDP (shard + replicate) | ✅ | 单 rank AG 组走 copy-only 预取，多 rank AG 组走批量 copy-in 补丁 |
| EP (expert parallel) | ✅ | clip 支持跨 EP mesh 的范数归约 |
| CP (context parallel) | ✅ | CP 维度参与范数归约 |
| PP | ✅ | pp_mesh 参与 clip 总范数 all_reduce |
| TP | ❌ | 未测试 |
| 量化训练（Block MX wrapper） | ✅ 部分 | 需保留量化 wrapper 类型；FSDP = 1 声明 size-1 空 payload 契约后可走批量 copy-in，FSDP > 1 批量搬运高精度分片、量化 payload 仍逐参数 staging |

## 与量化训练的组合

CPU offload 可与 Block MX 等量化训练同时启用。量化权重在模型中以 tensor 包装子类（如
`BlockMXTrainingWeightWrapperTensor`）保存，CPU offload 的 pin、拷贝、切分与重建过程都必须
保留量化配置、FSDP pre/post all-gather 扩展和量化后的存储管理语义，否则会退化为高精度计算或
触发形状/存储错误。

### 基本要求

1. **pin 时保留量化包装类型**：FSDP 将量化权重 offload 到 CPU 并用固定内存保存时，只替换权重
   底层的存储，外层仍保持原来的量化权重类型和量化配置，不能退化成普通张量。这样量化计算和
   FSDP 的分片、通信、重建逻辑都能继续生效，避免前向悄悄按高精度计算。普通参数保持原有处理
   方式；不在 CPU 上、内存不连续、已经固定在内存中，或无法按这种方式处理的特殊参数，继续
   使用原有逻辑。
2. **FSDP = 1 时保证设备一致与形状恢复**：当参与参数 all-gather 的 FSDP 分片通信组大小为 1
   （例如专家 FSDP 轴 `efsdp = dp_shard × cp × tp / ep == 1`）时没有跨 rank all-gather，
   完整权重由本地分片在设备端重建并量化。开启 offload 后本地分片位于 CPU，重建时需要把数据搬到
   设备端并保持 master dtype；重建/量化产生的内部张量交给 FSDP 管理，处理 uneven shard 的
   padding/裁剪与非 dim-0 分片的本地形状恢复，后续 step 复用 `out` 存储并在 reshard 时释放，
   避免 HBM 泄漏或 autograd 版本错误。
3. **批量 H2D 准入**：
   - 普通高精度参数可直接进入批量 copy-in。
   - FSDP = 1 时，量化权重以 tensor 子类包装。上游快速路径默认在 pre-all-gather 返回空 payload，
     再由 post-all-gather 在设备端基于完整本地高精度分片重建并量化。量化包装通过
     `fsdp_singleton_payload_is_empty(mesh)` 显式声明支持该 size-1 空 payload 契约后，可进入
     批量 copy-in；批量路径会把完整本地高精度分片送到设备作为 post-all-gather 输入，post-all-gather
     需要能基于该分片重建权重、执行量化并保持 master dtype。
   - FSDP > 1 时，量化包装不直接进入批量 copy-in：先按 dtype 将高精度 CPU 分片批量 H2D 到
     设备端 staging，再逐参数重建 wrapper 并在设备端执行 `fsdp_pre_all_gather` 预量化与
     all-gather；量化 payload 本身仍逐参数处理。
   - 未声明 size-1 契约的量化 wrapper 继续回退上游逐参数路径。

### FSDP > 1 与 FSDP = 1 的路径差异

这里 FSDP > 1 / FSDP = 1 指参与参数 all-gather 的 FSDP 分片通信组大小。两种场景使用不同的
执行路径，这是上游 FSDP2 的分片快速路径与 CPU offload 预取需求共同决定的：

| 场景 | FSDP > 1 | FSDP = 1 |
| --- | --- | --- |
| 通信方式 | 需要跨 rank 的 all-gather collective | 无通信，仅本地拷贝 |
| 触发入口 | 参数 all-gather 阶段 | FSDP 单分片 copy-only 快速路径，参数 unshard 阶段 |
| 权重形态 | 各 rank 先量化本地分片，再 all-gather 量化权重与 scale | 本地完整权重；上游 pre-all-gather 默认返回空 payload，由 post-all-gather 在设备端重建/量化；进入批量 copy-in 时直接以完整本地分片作为 post-all-gather 输入 |
| CPU offload 批量搬运 | 高精度本地分片按 dtype 批量 H2D 到设备端 staging，随后逐参数重建 wrapper、预量化与 all-gather；量化 payload 本身仍逐参数处理 | 完整本地高精度分片批量 H2D 到设备，作为 post-all-gather 输入并重建/量化 |
| 回退条件 | 参数组少于 2 个、非 `SHARDED`、混合 offload，或 wrapper 未实现 `_rebuild_with_data` 时逐参数 H2D | 不支持 size-1 空 payload 契约的量化 wrapper、非 `SHARDED` 或批量 copy-in plan 不可用时回退上游逐参数路径 |

两条路径共享批量 copy-in plan 与 H2D 实现，但 collective 与非 collective 的输出 buffer、等待
事件、存储管理和量化 payload 契约不同，因此不能简单合并为同一条路径。

限制：

- FSDP > 1 的量化参数组：高精度 CPU 分片按 dtype 批量 H2D 到设备端 staging；随后每个参数仍需
  独立执行 pre-all-gather 量化、记录 padding 元数据，并将量化 payload（FP8 数据与多组 scale）
  逐参数送入 all-gather staging。这里的“逐参数”不包含高精度分片的批量 H2D，量化 payload 本身
  不进入通用批量 copy-in。
- 路由专家的 `fsdp_prequantize` 关闭时，权重在计算时量化；offload 的 H2D 传输的是高精度分片，
  批量 copy-in 只减少拷贝次数，不减少字节数。
- FSDP = 1 的逐参数回退路径仍存在；关闭量化时走普通高精度路径，不受上述 wrapper 契约影响。
- `all-to-all` 低精通信（`--extension.quantization.all-to-all-quant-format`）面向 EP token
  通信，与参数 all-gather 无关。

## 显存与带宽权衡

**cached clip 模式**（默认，有 consumer 时）：clip 时全量梯度 H2D 一次，NPU 上算范数后**驻留**，优化器直接消费——每个梯度每 step 只 H2D 一次，代价是 NPU 峰值显存 `O(全部梯度)`。

AdamW（`64 MiB` 子 batch）与梯度累积（批量路径每 dtype 双槽 `2 * 256 MiB`，逐参数回退 `2 * 64 MiB`）的临时工作区均受有界上限约束；cached clip 的工作梯度仍按参与 clip 的梯度总量增长，实际可用显存需要结合模型规模和 clip 配置评估。

**bounded fallback**（无 consumer 时自动退化）：64MB 分块算范数，NPU 峰值 `O(64MB)` 常数，代价是梯度 H2D 两次（clip 一次 + 优化器一次）。实测性能下降明显（全量梯度二次 H2D 为每步秒级），故未暴露为用户选项；如未来超大模型确有需求，可低成本启用。

内部调优常量按模块划分：`64 MiB` 用于 AdamW 子 batch（`_BATCH_BYTES`）、梯度累积逐参数回退（`_CHUNK_BYTES`）及 bounded/pageable clip 分片；`256 MiB` 用于批量梯度累积（`_BATCH_ACCUM_CHUNK_BYTES`）与 pinned clip 批次上限（`_CLIP_BATCH_BYTES`），均为内部常量，非用户配置。

## 与其他特性的关系

| 特性 | 关系 |
|------|------|
| OptimizerStateSwapContainer | 在优化器部分会swap权重和梯度 |
| CpuOffloadOptimizersContainer | 在优化器部分仅swap权重 |
| FullAC (全激活检查点) | 正交：AC 管激活，offload 管参数/梯度/状态；可组合使用 |

## 限制

- 优化器固定支持 `CpuOffloadAdamW` 和 `CpuOffloadDistributedMuon`（Muon）
- AdamW 通过配置中的 `fused` 选择更新实现：`True` 在 NPU 工作张量上调用 fused AdamW，`False` 或 `None` 使用非融合更新。两种实现之间不保证逐位一致。
- AdamW 的 fused 选择适用于 moments CPU 常驻和 NPU 常驻两种状态驻留方式；参数和梯度仍以 CPU 张量为准。CPU 常驻状态每步搬运，NPU 常驻状态原地更新。CPU 参数组日志中的 `fused=False` 用于父类状态管理，实际 NPU 更新由 `_npu_fused` 控制。
- 已验证范围：PyTorch 2.15.0+cpu / torch_npu 2.15.0.dev20261105 环境下，FP32 参数、梯度和 moments，fused 开关与两种状态驻留方式的固定输入优化器比较，共 72 次参数和 moments 比较逐位一致；该记录不代表所有并行或 checkpoint 组合均已验证。
- AdamW 不支持 `amsgrad`、`capturable`、`differentiable`、`foreach=True` 和复数张量
- 梯度 clip 仅支持 L2 和 inf 范数
- DistMuon 需要 DTensor 参数 + FlexShard compute layout 配置
