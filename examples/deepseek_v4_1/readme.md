# DeepSeek-V4.1 训练示例

本目录提供 DeepSeek-V4.1 Flash（40 层、隐藏维度 5120、384 路由专家 + 1 共享专家、ViT + Engram）的多机完整模型及单机裁剪调试启动脚本。所有脚本支持在命令末尾追加标准 TorchTitan CLI 参数覆盖默认配置；性能与显存实测台账见 [BENCHMARK.md](BENCHMARK.md)。

> `debug/` 目录仅表示小规模裁剪或性能调优配置，不代表完整规模的数值或性能验收；带 `_perf` 后缀的脚本面向性能评测，正常训练与精度对齐请优先使用常规入口。

## 脚本一览

### 多机完整模型（40 层 / 384 专家）

| 脚本 | 硬件 / 默认规模 | 模型与数据 | 序列 / Batch | 并行配置 | 默认精度、编译与关键特性 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| [`deepseek_v4_1_flash_cpt_4k_a3.sh`](deepseek_v4_1_flash_cpt_4k_a3.sh) | A3, 8×16P (128P) | `deepseek_v4_1_flash` (图文), `cc12m-test` | 4K, MBS=1 / GBS=1024 | DP128 / EP128 / CP1 | BF16, Inductor, FullAC, `swap_optimizer`, A3 融合栈 (`asc_complex`, `token_dispatcher.asc`) | 多机 4K CPT 公共基线（支持 `USE_GOLDEN=1`） |
| [`deepseek_v4_1_flash_cpt_4k_a5.sh`](deepseek_v4_1_flash_cpt_4k_a5.sh) | A5, 16×8P (128P) | `deepseek_v4_1_flash_deepep` (图文), `cc12m-test` | 4K, MBS=1 / GBS=1024 | DP128 / EP128 / CP1 | `all_block_fp8` + FSDP 预量化(`wq_b,wo_a`), Inductor, FullAC, 无 swap, A5 融合栈 (`asc_partial`, `asc_deepep`, `asc_sinkhorn`, `sparse_attn`, `lightning_indexer`) | 多机 4K A5 CPT（复用 A3 入口，支持 `USE_GOLDEN=1` / `USE_TILELANG=1`） |
| [`deepseek_v4_1_flash_cpt_1m_a5.sh`](deepseek_v4_1_flash_cpt_1m_a5.sh) | A5, 16×8P (128P) | `deepseek_v4_1_flash_text_deepep` (纯文本), `c4_test` | 1M, MBS=1 / GBS=8 | DP1 / EP128 / CP128 (`doc_chunk`) | BF16, Inductor, SelectiveAC (`update_save_ops`) + NovaSwap 激活卸载, `swap_optimizer`, `asc_hc_premix`, `engram.host_offload`, `asc_deepep` | 多机 1M 长序列 CPT（8192 tokens/card，3 experts/card） |
| [`deepseek_v4_1_flash_sft_4k_a3.sh`](deepseek_v4_1_flash_sft_4k_a3.sh) | A3, 8×16P (128P) | 同 `cpt_4k_a3` + SFT loader | 4K, MBS=1 / GBS=1024 | DP128 / EP128 / CP1 | 复用 `cpt_4k_a3.sh` + `vision_language_dataloader.sft`（JSON/JSONL/Parquet） | 多机 4K A3 图文/文本 SFT |
| [`deepseek_v4_1_flash_sft_4k_a5.sh`](deepseek_v4_1_flash_sft_4k_a5.sh) | A5, 16×8P (128P) | 同 `cpt_4k_a5` + SFT loader | 4K, MBS=1 / GBS=1024 | DP128 / EP128 / CP1 | 复用 `cpt_4k_a5.sh` + `vision_language_dataloader.sft` | 多机 4K A5 图文/文本 SFT |
| [`deepseek_v4_1_flash_lora_4k_a3.sh`](deepseek_v4_1_flash_lora_4k_a3.sh) | A3, 8×16P (128P) | `deepseek_v4_1_flash_lora` (`*_text_lora` 可选), `cc12m-test` | 4K, MBS=1 / GBS=1024 | DP128 / EP128 / CP1 | BF16, Eager, `USE_GOLDEN=1`, 无 swap, 默认保存 checkpoint | 多机 4K LoRA 微调（rank=16, alpha=32） |

### 单机裁剪 / 调试 / 性能脚本（`debug/`）

| 脚本 | 硬件 / 默认规模 | 模型与数据 | 序列 / Batch | 并行配置 | 默认精度、编译与关键特性 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| [`debug/deepseek_v4_1_flash_8p_cpt_4k_a3.sh`](debug/deepseek_v4_1_flash_8p_cpt_4k_a3.sh) | A3, 1×8P | `40layers_16experts_multimodal`, `cc12m-test` | 4K, MBS=1 / GBS=64 | DP8 / EP8 / CP1 | BF16, Inductor, FullAC, `1M` 行 128P 等效 Host Engram, `swap_optimizer`, A3 融合栈 | 单机 8P 4K A3 公共基线 |
| [`debug/deepseek_v4_1_flash_8p_cpt_4k_a5.sh`](debug/deepseek_v4_1_flash_8p_cpt_4k_a5.sh) | A5, 1×8P | `40layers_24experts_multimodal_deepep`, `cc12m-test` | 4K, MBS=2 / GBS=64 | DP8 / EP8 / CP1 | `all_block_fp8` + FSDP 预量化(7 项) + MXFP8 MoonEP (`asc_moonep`), Inductor, `1M` 行 128P 等效 Host Engram, SelectiveAC (`wo_b,wq_a,wkv,shared_experts.w1/w3`) + NovaSwap 激活卸载 (`cache=52 GiB`), KGA, `swap_optimizer(2×512 MiB)`, A5 融合栈（自然路由，单卡 Host ≤ 80 GiB） | 单机 8P 4K A5 正常训练入口（不开启负载均衡） |
| [`debug/deepseek_v4_1_flash_8p_cpt_4k_a5_perf.sh`](debug/deepseek_v4_1_flash_8p_cpt_4k_a5_perf.sh) | A5, 1×8P | `40layers_24experts_multimodal_deepep`, `cc12m-test` | 4K, MBS=2 / GBS=64 | DP8 / EP8 / CP1 | 复用 `8p_cpt_4k_a5.sh`，开启负载均衡、`engram.host_offload`、MXFP8 DeepEP 通信、纯 HBM SelectiveAC 与 `swap_optimizer` | 单机 8P 4K A5 性能调优入口 |
| [`debug/deepseek_v4_1_flash_8p_cpt_64k_a5_perf.sh`](debug/deepseek_v4_1_flash_8p_cpt_64k_a5_perf.sh) | A5, 1×8P | `40layers_24experts_text_deepep`, `c4_test` | 64K, MBS=1 / GBS=8 | DP1 / EP8 / CP8 (`doc_chunk`) | BF16, Inductor, 负载均衡, SelectiveAC (`update_save_ops`) + NovaSwap 激活卸载, `swap_optimizer`, `asc_hc_premix`, `engram.host_offload` | `cpt_1m_a5.sh` 单机 1/16 等效性能入口（同为 8192 tokens/card） |
| [`debug/deepseek_v4_1_flash_8p_qat_4k_a5.sh`](debug/deepseek_v4_1_flash_8p_qat_4k_a5.sh) | A5, 1×8P | 同 `8p_cpt_4k_a5` | 4K, MBS=1 / GBS=64 | DP8 / EP8 / CP1 | 复用 `8p_cpt_4k_a5.sh`，追加 MXFP4 QAT、QLI (`mxfp4`) 与量化 sparse attention | 单机 8P 4K A5 QAT 入口 |
| [`debug/deepseek_v4_1_flash_8p_sft_4k_a3.sh`](debug/deepseek_v4_1_flash_8p_sft_4k_a3.sh) | A3, 1×8P | 同 `8p_cpt_4k_a3` + SFT loader | 4K, MBS=1 / GBS=64 | DP8 / EP8 / CP1 | 复用 `8p_cpt_4k_a3.sh` + `vision_language_dataloader.sft` | 单机 8P 4K A3 图文 SFT |
| [`debug/deepseek_v4_1_flash_8p_sft_4k_a5.sh`](debug/deepseek_v4_1_flash_8p_sft_4k_a5.sh) | A5, 1×8P | 同 `8p_cpt_4k_a5` + SFT loader | 4K, MBS=1 / GBS=64 | DP8 / EP8 / CP1 | 复用 `8p_cpt_4k_a5.sh` + `vision_language_dataloader.sft` | 单机 8P 4K A5 图文 SFT |
| [`debug/deepseek_v4_1_stripped_1p_a5.sh`](debug/deepseek_v4_1_stripped_1p_a5.sh) | A5, 1×1P | `deepseek_v4_1_stripped` (3 层 / 4 专家), `c4_test` | 2K, MBS=1 / GBS=1 | DP1 / EP1 / CP1 | Eager, 量化 sparse attention + QLI (`mxfp4`)，依赖 `cann_ops_transformer` 的量化算子 | 单卡最小冒烟入口 |

> 说明：多模态脚本（A3/A5）均依赖与 PyTorch 匹配的 `torchvision`；4K 单机公共入口（`8p_cpt_4k_a3.sh` 及复用该入口的 A3/A5 `cpt` / `_perf` / `qat` / `sft` 与 `USE_GOLDEN=1`）默认通过 `TORCHTITAN_ENGRAM_TABLE_ROWS=1000000` 与 128P 16M 全量表保持单卡 1:1 等效，其余单机脚本默认 `100000`（均可通过同名环境变量覆盖）。

## 如何运行

纯文本长序列 SFT 复用 1M CPT 配方，数据文件为包含 `messages` 的 JSON、JSONL 或 Parquet；编码采用对应模型目录的 `encoding/encoding.py`。

```bash
DATASET_PATH=/path/to/train.jsonl \
CLI_OVERRIDES=torchtitan_npu.override.deepseek_v4_1.chat_dataloader.sft \
bash examples/deepseek_v4_1/deepseek_v4_1_flash_cpt_1m_a5.sh
```

以下所有命令均在仓库根目录执行。

### 1. 单机 8 卡（CPT / 性能调优 / QAT / SFT）

```bash
# A5 4K 正常训练（自然路由，不开负载均衡）
HF_ASSETS_PATH=/path/to/DeepSeek-V4.1-Flash \
bash examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_cpt_4k_a5.sh \
  --training.steps 10 --lr-scheduler.total-steps 10

# A5 4K 性能调优入口（默认开启负载均衡与最优性能栈）
HF_ASSETS_PATH=/path/to/DeepSeek-V4.1-Flash \
bash examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_cpt_4k_a5_perf.sh \
  --training.steps 10 --lr-scheduler.total-steps 10

# A5 64K 长序列性能入口（CP=EP=8，默认开启负载均衡；关闭可追加 --debug.no-moe-force-load-balance）
HF_ASSETS_PATH=/path/to/DeepSeek-V4.1-Flash \
bash examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_cpt_64k_a5_perf.sh \
  --training.steps 10 --lr-scheduler.total-steps 10

# A3 4K 调试 / 纯 reference 对照（USE_GOLDEN=1）
HF_ASSETS_PATH=/path/to/DeepSeek-V4.1-Flash \
bash examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_cpt_4k_a3.sh --training.steps 5

USE_GOLDEN=1 HF_ASSETS_PATH=/path/to/DeepSeek-V4.1-Flash \
bash examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_cpt_4k_a3.sh --training.steps 5

# A5 4K 图文 SFT（支持 LLaVA conversations / OpenAI messages / Alpaca JSONL/Parquet）
DATASET_PATH=/path/to/train.jsonl \
HF_ASSETS_PATH=/path/to/DeepSeek-V4.1-Flash \
bash examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_sft_4k_a5.sh --training.steps 10

# A5 1P 最小冒烟
bash examples/deepseek_v4_1/debug/deepseek_v4_1_stripped_1p_a5.sh --training.steps 5
```

### 2. 多机完整模型（4K CPT / 1M CPT / SFT / LoRA）

在每台参与节点导出相同的 `NODE_IPS` 列表后启动：

```bash
export NODE_IPS="192.0.2.1,192.0.2.2,...,192.0.2.16"
export HF_ASSETS_PATH=/path/to/DeepSeek-V4.1-Flash
export DATASET_PATH=/path/to/dataset_dir        # 可选；未设置时使用默认测试数据
export CKPT_INIT_LOAD_PATH=/path/to/hf_ckpt     # 可选；加载初始权重时指定
export CKPT_SAVE_LOAD_PATH=/path/to/save_ckpt

# A5 16×8P 4K 多模态 CPT
bash examples/deepseek_v4_1/deepseek_v4_1_flash_cpt_4k_a5.sh --training.steps 20

# A5 16×8P 1M 纯文本 CPT（CP=EP=128）
bash examples/deepseek_v4_1/deepseek_v4_1_flash_cpt_1m_a5.sh --training.steps 10

# A5 16×8P 4K 图文 SFT
DATASET_PATH=/path/to/sft/train.jsonl \
bash examples/deepseek_v4_1/deepseek_v4_1_flash_sft_4k_a5.sh --training.steps 100

# A3 8×16P 4K LoRA（纯文本可设 CONFIG=deepseek_v4_1_flash_text_lora）
bash examples/deepseek_v4_1/deepseek_v4_1_flash_lora_4k_a3.sh --training.steps 100
```

### 3. 常用覆盖参数

| 场景 | 追加参数 / 环境变量 |
| --- | --- |
| 性能评测开启 MoE 负载均衡 | `--debug.moe-force-load-balance`（同时使 Inductor 保持 `fullgraph=True`） |
| 关闭量化、回退 BF16 | `--extension.quantization.no-enable-quantized-training`（`4k_a5_perf.sh` 需同时追加 `--extension.quantization.all-to-all-quant-format None` 关闭通信量化） |
| 切换激活重算模式（4K Perf / 64K / 1M） | 设置环境变量 `AC_MODE=<selective\|full\|memory-budget\|none>`（Tyro 子命令固定置于末尾，与 `deepseek_v4` 脚本一致） |
| 关闭编译、切换 Eager | `--compile.no-enable` |
| 关闭 Engram | `--no-engram-enabled` |
| 确定性精度对照 | `--debug.seed 42 --debug.deterministic` |
| 采集 Profiling | `--profiler.enable-profiling` |
| 保存 / 加载 Checkpoint | 保存：`--checkpoint.enable --checkpoint.no-load-only --checkpoint.folder <dir>`<br>HF 权重冷启动：`--checkpoint.enable --checkpoint.initial-load-path <hf_dir> --checkpoint.initial-load-in-hf --checkpoint.initial-load-model-only`（MXFP8 官方权重另加 `--checkpoint.initial-load-in-hf-quantized`） |
| 切换纯 reference 算子 | `USE_GOLDEN=1` |

> 注意：`sparse_attn.asc` 与 `lightning_indexer.asc` 存在反向教师信号契约，须同时开启；使用 `--optimizer.name Muon` 时，学习率等超参请通过顶层 `--optimizer.lr` / `--optimizer.weight-decay` 传入。

## 性能与显存跟踪

各脚本当前实测性能（Step 10~20 稳态步时、`tps`、`MFU`）与峰值显存统一记录并持续跟踪在 **[BENCHMARK.md](BENCHMARK.md)**。

## 相关文档

- 融合算子契约与清单：[torchtitan_npu/override/README.md](../../torchtitan_npu/override/README.md#deepseek-v41)
- 低精度量化与 FSDP 预量化 / MXFP8 通信：[docs/feature_guides/low_precision_training.md](../../docs/feature_guides/low_precision_training.md)
- 编译态激活卸载（NovaSwap）：[docs/feature_guides/activation_offload.md](../../docs/feature_guides/activation_offload.md)
- V4.1 LoRA 微调与导出：[docs/feature_guides/deepseek_v4_1_lora.md](../../docs/feature_guides/deepseek_v4_1_lora.md)
