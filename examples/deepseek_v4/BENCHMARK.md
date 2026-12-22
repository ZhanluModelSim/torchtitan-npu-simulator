# DeepSeek-V4 Benchmark（性能与显存跟踪）

本文件用于持续跟踪 `examples/deepseek_v4/` 下各训练脚本的实测吞吐与显存基线。

## 统计口径

- **稳态性能**：`稳态步时`、`tps`、`MFU` 统一统计避开首步冷编译与 profiling 窗口后的稳态均值，取 Step 10~20 均值。
- **显存指标**：取日志 `memory` 字段（峰值已分配显存）。
- **MoE 路由模式**：区分 **自然路由**（正常训练默认，Inductor `fullgraph=False`）与 **负载均衡**（`--debug.moe-force-load-balance`，Inductor `fullgraph=True`，仅用于性能评测）。

## 当前基线

| 脚本 | 硬件与规模 | 路由模式 | 稳态步时 (s) | `tps` (tok/s/card) | `MFU` | 峰值显存 | 软件版本 / Commit | 测试日期 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `debug/deepseek_v4_flash_8p_cpt_4k_a3.sh` | A3 1×8P | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
| `debug/deepseek_v4_flash_8p_cpt_4k_a5.sh` | A5 1×8P | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
| `debug/deepseek_v4_flash_8p_cpt_4k_a5_perf.sh` | A5 1×8P | 负载均衡 | **10.996** *(峰值 `10.879`)* | **2,980** *(峰值 `3,012`)* | **56.92%** *(峰值 `57.38%`)* | **81.67 GiB** (89.02%) | CANN 9.3.0 (`20261209`) / torch_npu 2.14.0 / PR #1592 | 2026-12-18 |
| `debug/deepseek_v4_flash_8p_qat_4k_a5.sh` | A5 1×8P | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
| `deepseek_v4_flash_cpt_4k_a5.sh` | A5 16×8P (128P) | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
| `deepseek_v4_flash_cpt_1024k_a5.sh` | A5 16×8P (128P) | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
| `deepseek_v4_pro_cpt_4k_a5.sh` | A5 多机 | 负载均衡 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |

## 性能优化跟踪

用于记录各 PR 在 `debug/deepseek_v4_flash_8p_cpt_4k_a5_perf.sh` 上引入的单项优化及其消融收益，方便后续迭代持续追踪。

### PR #1592（`12.658 s → 10.996 s`，`-1.662 s` / `tps +15.1%` / `MFU +7.51 pct`）

| 优化项 | 核心机制 / 配置 | 单点步时收益 | HBM 显存影响 | Profiling 核销与说明 |
| --- | --- | ---: | ---: | --- |
| **1. 高 ROI SelectiveAC** | `update_save_ops` 保存 `5FQN + save_moe_gmm_w1_w3 + LI + mhc_pre + compressor` | **`-562 ~ -702 ms`** | `+7.0 GiB` *(配合卸载收敛)* | `GroupedMatmul -329.5 ms`、`QuantBatchMatmulV3 -258.1 ms`、`MhcPreSinkhorn -216.6 ms`、`Compressor -58.0 ms` |
| **2. 显存赋能组合** | `FSDP AG/RS` 计算流分配 + `MULTI_STREAM_MEMORY_REUSE=2` + `swap_optimizer(2, 512 MiB)` | **`-270 ~ -330 ms`** *(解锁后续项净收益)* | **`-7 ~ -11 GiB`** | 多流复用降碎片 `-1.2 ~ -1.7 GiB` 消除 remap；`swap_optimizer` 腾出 HBM 解锁尾 6 层免重算与跨 GA 常驻 |
| **3. 尾层免重算 + 编译态激活卸载** | `skip_last_layers=6`（前 37 层 SAC + 尾 6 层零重算）+ NovaSwap 卸载（`≥128 MiB`, `prefetch=2`） | **`-146 ms`** *(相对 43 层全 SAC)* | 控在 **`81.67 GiB`** *(Host 卸载 `23.1 GiB/卡`)* | 尾 6 层重算归零且不经 Host 卸载，反向零等待 |
| **4. 编译态卸载热路径优化** | `activation_offload.py` 逐层静态参数指针缓存 + `O(T+O)` 输出别名判定 | **`-127 ms`** *(严格单变量 A/B)* | `0` | 消除每步 ~152 次进层参数指针遍历（原 Python 空转 `~231 ms`） |
| **5. FSDP 跨 GA 权重常驻** | `fsdp_reshard_after_forward=never` + `--training.fsdp-keep-unsharded-across-ga` | **`-103 ~ -141 ms`** *(相对仅 `reshard=never`)* | `0` 额外峰值 *(配合 `swap_optimizer`)* | `hcom_allGather` `368 → 60` 次（`-83.7%`，`-185.3 ms`），并消除 `GA1~3_Fwd` 三轮 FSDP 预量化约 `~650 ms` 断流 Free |
| **6. 异步 DataLoader 预取** | `--dataloader.num-workers 1 --dataloader.prefetch-factor 8 --dataloader.pin-memory` | **`-89.9 ms`** | `0` | 步首独立 `Preparing` 阶段由 `98.2 ms` 降至 `8.3 ms` |
| **7. 稳态跳过 Dynamo Guard** | `--training.skip-guard-eval-after-step 2`（`with` 作用域收窄至单步 `train_step`） | **`-43 ms`** *(严格单变量 A/B)* | `0` | Dynamo Guard 查表耗时由 `154.6 ms` 降至 `53.2 ms`（`-101.4 ms`），显著降低步间抖动 |

> 注：由于计算流、通信流、H2D/D2H 卸载流与 Host 调度存在异步流水重叠，端到端总提速（`-1.662 s`）小于各单点收益的简单算术加和；后续优化 PR 可按同样格式在此节下追加子表持续追踪。
