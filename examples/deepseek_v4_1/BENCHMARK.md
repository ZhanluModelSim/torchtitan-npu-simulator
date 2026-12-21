# DeepSeek-V4.1 Benchmark（性能与显存跟踪）

本文件用于持续跟踪 `examples/deepseek_v4_1/` 下各训练脚本的实测吞吐与显存基线。

## 统计口径

- **稳态性能**：`稳态步时`、`tps`、`MFU` 统一统计 **Step 10~20 的均值**，保持三者严格对应（默认 profiling 采集窗口在第 6 步，取 10~20 步可完整避开首步冷编译与 profiling 干扰）。
- **显存指标**：取日志 `memory` 字段。
- **MoE 路由模式**：区分 **自然路由**（正常训练默认，Inductor `fullgraph=False`）与 **负载均衡**（`--debug.moe-force-load-balance`，Inductor `fullgraph=True`，仅用于性能评测）。

## 当前基线

| 脚本 | 硬件与规模 | 路由模式 | 稳态步时 (s) | `tps` (tok/s/card) | `MFU` | 峰值显存 | 软件版本 / Commit | 测试日期 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `debug/deepseek_v4_1_flash_8p_cpt_4k_a3.sh` | A3 1×8P | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
| `debug/deepseek_v4_1_flash_8p_cpt_4k_a5.sh` | A5 1×8P | 自然路由 | **24.419** | **1,342** | **32.62%** | **82.48 GiB** (89.90%) | CANN 9.3.0 (`20261209`) / torch_npu 2.14.0 / PR #1546 | 2026-12-14 |
| `debug/deepseek_v4_1_flash_8p_cpt_64k_a5_perf.sh` | A5 1×8P | 负载均衡 | **35.923** | **1,824** | **43.19%** | **73.23 GiB** (79.89%) | CANN 9.3.0 (`20261209`) / torch_npu 2.14.0 / PR #1546 | 2026-12-12 |
| `debug/deepseek_v4_1_flash_8p_cpt_4k_a5_perf.sh` | A5 1×8P | 负载均衡 | **15.216** | **2,154** | **52.35%** | **79.59 GiB** (86.84%) | CANN 9.3.0 (`20261209`) / torch_npu 2.14.0 / PR #1546 | 2026-12-14 |
| `debug/deepseek_v4_1_flash_8p_qat_4k_a5.sh` | A5 1×8P | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
| `deepseek_v4_1_flash_cpt_4k_a5.sh` | A5 16×8P (128P) | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
| `deepseek_v4_1_flash_cpt_1m_a5.sh` | A5 16×8P (128P) | 自然路由 | *TBD* | *TBD* | *TBD* | *TBD* | — | — |
