# DeepSeek-V4.1 Benchmark（性能与显存跟踪）

本文件用于持续跟踪 `examples/deepseek_v4_1/` 下各训练脚本的实测吞吐与显存基线。

## 统计口径

- **稳态性能**：`稳态步时`、`tps`、`MFU` 统一统计 **Step 10~20 的均值**，保持三者严格对应（默认 profiling 采集窗口在第 6 步，取 10~20 步可完整避开首步冷编译与 profiling 干扰）。
- **显存指标**：取日志 `memory` 字段。
- **MoE 路由模式**：区分 **自然路由**（正常训练默认，Inductor `fullgraph=False`）与 **负载均衡**（`--debug.moe-force-load-balance`，Inductor `fullgraph=True`，仅用于性能评测）。

## 当前基线

| 脚本 | 硬件与规模 | 路由模式 | 稳态步时 (s) | `tps` (tok/s/card) | `MFU` | 峰值显存 | 软件版本 / Commit | 测试日期 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `debug/deepseek_v4_1_flash_8p_cpt_4k_a3.sh` | A3 1×8P | 自然路由 | **94.532** | **347** | **10.29%** | **53.09 GiB** (86.65%) | CANN 9.3.0 (`20261209`) / torch_npu 2.14.0 / PR #1666 | 2026-12-26 |
| `debug/deepseek_v4_1_flash_8p_cpt_4k_a5.sh` | A5 1×8P | 自然路由 | **16.641** | **1,969** | **47.87%** | **78.62 GiB** (85.69%) | CANN 9.3.0 (`20261209`) / torch_npu 2.14.0 / PR #1666 | 2026-12-26 |
| `debug/deepseek_v4_1_flash_8p_cpt_64k_a5_perf.sh` | A5 1×8P | 负载均衡 | **35.923** | **1,824** | **43.19%** | **73.23 GiB** (79.89%) | CANN 9.3.0 (`20261209`) / torch_npu 2.14.0 / PR #1546 | 2026-12-12 |
| `debug/deepseek_v4_1_flash_8p_cpt_4k_a5_perf.sh` | A5 1×8P | 负载均衡 | **14.434** | **2,270** | **55.19%** | **76.40 GiB** (83.27%) | CANN 9.3.0 (`20261209`) / torch_npu 2.14.0 / PR #1666 | 2026-12-26 |
| `debug/deepseek_v4_1_flash_8p_qat_4k_a5.sh` | A5 1×8P | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
| `deepseek_v4_1_flash_cpt_4k_a5.sh` | A5 16×8P (128P) | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
| `deepseek_v4_1_flash_cpt_1m_a5.sh` | A5 16×8P (128P) | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |

## 性能优化跟踪

用于记录各 PR 在 `examples/deepseek_v4_1/` 下重点脚本引入的单项优化及其消融收益，方便后续迭代持续追踪。

### PR #1658 — 自然路由 `debug/deepseek_v4_1_flash_8p_cpt_4k_a5.sh`（`23.930 s → 16.017 s`，`-7.913 s` / `tps +49.5%` / `MFU +16.45 pct` / `HBM -4.60 GiB`）

| 优化项 | 核心机制 / 配置 | 单点步时 / TPS 收益 | HBM 显存影响 | 实测消融与说明 |
| --- | --- | ---: | ---: | --- |
| **1. `MBS=2` + 显存优化 + 异步 DataLoader** | `MBS=2`（`GA=4`）+ `swap_optimizer(2, 512 MiB)` + FSDP 计算流分配 + `MULTI_STREAM_MEMORY_REUSE=2` + 精简 SelectiveAC + 异步 DataLoader | **`~-3.0 s`** *(`+192 ~ +203 tps`)* | **`-5.70 GiB`** *(`82.48 → 76.78 GiB`)* | 步时由 `23.930 s` 降至 `~20.9 s`；关闭 `swap_optimizer` 显存 `+21.36 GiB` 仅快 `44 ms` |
| **2. DeepEP 切换为 MoonEP（缓解路由热点）** | `token_dispatcher.asc_moonep` 动态为热门专家建副本（数学等价自然路由） | **`~-4.0 s`** *(`+365 ~ +376 tps`)* | 配合卸载压至 **`62.07 GiB`** | 自然路由 token 倾斜近 `100×`，原 `MoeEpCombineEpilogue` 等待达 `6.15 s`；切 MoonEP 后降至 `16.913 s`，抖动 `< 80 ms` |
| **3. 激活卸载（NovaSwap）与范围调整** | 开启 `--training.enable-activation-offload`，`min=200 MiB, skip_last=2, prefetch_depth=2`（每层卸 4 个大张量共 `992 MiB`） | `min 32M→200M`: **`-324 ms`** *(`+40.9 tps`)*<br>`skip_last 0→2`: **`-135 ms`** *(`+17.2 tps`)* | 单微批卸载 **`37.88 GiB`**；`min=200M` `-0.18 GiB`；`skip_last=2` `+0.06 GiB` | `min=200M` 过滤小张量避免阻塞异步 D2H 队列；`skip_last=2` 为步尾留出 D2H 排空窗口 |
| **4. FSDP 跨 GA 权重常驻（KGA）** | `fsdp_reshard_after_forward=never` + `--training.fsdp-keep-unsharded-across-ga`（保留 `fsdp-prequantize`） | **`-433 ms`** *(`+51.0 tps` / `+1.24 pct MFU`)* | **`+12.40 GiB`** *(`62.07 → 74.47 GiB`)* | 4 个微批复用解分片权重，省去 3/4 AllGather 与重复预量化（关闭 `fsdp-prequantize` 反增 `+4.38 GiB` 且 `-9.2 tps`） |
| **5. MoonEP 开启 MXFP8 通信量化** | `--extension.quantization.all-to-all-quant-format mxfp8`（保持 `AC skip_last_layers=0`） | **`-89 ms`** *(`+10.7 tps` / `+0.26 pct MFU`)* | **`-4.13 GiB`** *(`74.47 → 70.34 GiB`)* | All-to-All 通信与副本权重减半，`moonep_dispatch` 卸载体积由 `480` 降至 `240 MiB/层` |
| **6. SelectiveAC 保留算子调整** | 开启 `save_moe_gmm_w1_w3=true`；移除低性价比 `attention.wo_b`（保留 `attention.wq_a,attention.wkv`） | `gmm_w1_w3`: **`-326 ms`** *(`+38.9 tps`)*<br>去 `wo_b`: **`+145 ms`** *(`-18.5 tps`)* | `gmm_w1_w3`: **`+7.11 GiB`**<br>去 `wo_b`: **`-3.63 GiB`** *(`81.35 → 77.72 GiB`)* | `gmm_w1_w3` 免 40 层路由专家重算；移除 `wo_b`（`3.125 GiB`）将峰值压回 `80 GiB` 内 |

> 注：计算流、通信流与 D2H/H2D 流存在异步重叠，端到端提速（`-7.913 s`）不等同于单项收益的简单加和；已排除项包括 `+bmm` / `+mhc_pre_sinkhorn` 叠加 KGA 触发显存抖动、`AC skip_last_layers > 0` 在 `fullgraph=False` 下报错（改用 `offload_skip_last=2`）、关闭 `swap_optimizer` 或 `fsdp-prequantize` 显著增加显存，以及 `vision_attn.asc` 在 CANN `20261209` 上触发内核异常。后续优化 PR 可按同样格式在此节下追加子表持续追踪。

### PR #1666 — Engram 128P 1:1 等效裁减（`TORCHTITAN_ENGRAM_TABLE_ROWS=1000000`）与单卡 Host ≤ 80 GiB 调优

为对齐 128P 全量部署（`16,000,000` 行/head，EP=128 单卡分片 `~3,000,016` 行/层），将 4K 单机公共入口 `debug/deepseek_v4_1_flash_8p_cpt_4k_a3.sh`（被 `4k_a5.sh`、`_perf`、`qat`、`sft` 及 `USE_GOLDEN=1` 统一复用）的默认 `TORCHTITAN_ENGRAM_TABLE_ROWS` 由 `100000` 调整为 `1000000`（单卡两层权重 + `SparseAdam` 占用由 `1.72 GiB` 增至 `17.17 GiB`；A3 1×8P 20 步实测单卡 Host 约 `39.8 GiB`、峰值 HBM `53.09 GiB`），并按单卡真实 Host 内存 ≤ 80 GiB（上限 96 GiB）与 HBM < 80 GiB 约束重新平衡 A5 `4k_a5.sh` 的激活卸载与 SelectiveAC 策略：

| 调整项 | 核心机制 / 配置 | 单卡真实 Host 内存 | 8 卡峰值 HBM | 实测吞吐与说明 |
| --- | --- | ---: | ---: | --- |
| **1. 关闭 `save_moe_gmm_w1_w3`** | 关闭路由专家 W1/W3 卸载（每层激活卸载由 `992 MiB` 降至 `560 MiB`，单微批 `36.8 → 20.8 GiB`） | `~86 GiB → 68.62 GiB` *(`-17.4 GiB/卡`)* | 释放约 `7.1 GiB` HBM 空间 | 原 `gmm_w1_w3=true` 叠加 1M Engram 达 `~86 GiB/卡`（超 `80 GiB` 目标且易触发 `207001` 锁页分配失败） |
| **2. 零 Host 增量 SAC 补回算力** | 保留 `attention.wo_b,attention.wq_a,attention.wkv,moe.shared_experts.w1,moe.shared_experts.w3`（均 `< 200 MiB/层`，驻留 HBM） | **`+0.0 GiB`** | **`78.62 GiB`** *(20 步全程 `< 80 GiB`)* | 利用释放的 HBM 免除 40 层 `wo_b` 与 39 层共享专家 gate/up 重算；20 步实测 Step 10~20 稳态均值达 **`1,969 tps` / `16.641 s` / `47.87% MFU`** |
| **3. 精准收敛锁页池缓存上限** | `--training.novaswap-pinned-cache-gb 52`（有效锁页峰值 `41.52 GiB` = `20.74 GiB` 常驻优化器 + `20.78 GiB` 激活卸载，叠加固定 `1 GiB` slab 跨块对齐与碎片开销 `6.48 GiB` 后实测占 `48 × 1 GiB = 48.0 GiB` 总 slab 池，留 `4 GiB` 余量） | `VmHWM 20.62 + Slab 48.0 =` **`68.62 GiB/卡`** | 不变 | 避免 `cache_gb < 总 slab 池` 导致每微批反复释放/锁页；20 步实测 `evictions=0`、复用率 **`99.39%`**；同步复测 `4k_a5_perf.sh`（继承 1M Engram）20 步均值 **`2,270 tps` / `14.434 s` / `55.19% MFU`**（`76.40 GiB` HBM） |
