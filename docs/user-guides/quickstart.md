# 快速上手

参考 [软件安装](./installation.md) 准备环境后，进入 `torchtitan-npu` 仓库根目录。除另有说明外，本文中的相对路径和命令均以仓库根目录为基准。本文先以 DeepSeek V3 说明通用启动方式，再给出 DeepSeek-V4/V4.1 多卡训练和 TorchAO-NPU 低精度训练入口。

## 数据准备

1. 使用仓库预置的 DeepSeek V3 Tokenizer，目录为 `tests/assets/deepseek_v3/`，单卡默认命令会直接使用该目录，无需额外下载。

```text
tests/assets/deepseek_v3/
├── tokenizer.json
└── tokenizer_config.json
```

如需使用其他 Tokenizer，修改单卡命令中的 `--hf-assets-path`。

2. 准备数据集。

已在 `tests/assets/c4_test/` 中预置 `c4_test` 测试数据集，单卡命令直接使用该目录，无需额外下载。

使用其他数据集时，需同时修改单卡命令中的 `--dataloader.dataset` 和 `--dataloader.dataset-path`。

## 配置 CANN 环境变量

当 CANN 安装在其他目录时，推荐通过 `ASCEND_SET_ENV_PATH` 指定 `set_env.sh` 的路径，并将其传给脚本：

```bash
ASCEND_SET_ENV_PATH=/path/to/ascend-toolkit/set_env.sh \
  bash scripts/run_train.sh
```

未设置该变量时，`scripts/run_train.sh` 会自动按以下顺序查找可用的 `set_env.sh`：

```text
/usr/local/Ascend/cann/set_env.sh
/usr/local/Ascend/ascend-toolkit/set_env.sh
/home/developer/Ascend/ascend-toolkit/set_env.sh
```

无需在当前 shell 中重复执行 `source`。

## 启动训练任务

DeepSeek V3 单卡训练任务可直接使用 `scripts/run_train.sh` 启动。`scripts/run_train.sh` 默认使用 1 张 NPU 和 `deepseek_v3_debugmodel` 配置，并把额外命令行参数原样透传给训练入口。

使用 DeepSeek-V4 Flash TorchFT 遗言功能时，先独立启动 Lighthouse 与遗言 service，再为各 replica 配置凭据及 `--fault-tolerance.last-words.enable`。训练入口仍使用普通 torchrun，`NGPU` 表示当前节点为该 replica 启动的进程数；配置见 [TorchFT 遗言指南](../feature_guides/torchft_last_words.md#启动方式)。

每个 replica 的 FSDP/EP 分片跨机器时，在该 replica 的每个节点分别启动 `run_train_multinodes.sh`，在各节点设置相同的 `NODE_IPS`（仅列出该 replica 的节点 IP，按节点顺序排列）和 `MASTER_PORT`。脚本按本机 IP 在列表中的位置计算 `NODE_RANK`，默认以首节点为 `MASTER_ADDR`。遗言 service 只协调一次保存，不托管节点进程、不重新拉起训练或替换失败的 writer；拓扑示例见同一指南。

### 单卡训练任务

以下示例在默认配置上显式启用实数 RoPE 兼容实现，避免对复数 RoPE cache 进行位置索引：

```bash
NGPU=1 \
bash scripts/run_train.sh \
  --hf-assets-path tests/assets/deepseek_v3 \
  --dataloader.dataset c4_test \
  --dataloader.dataset-path tests/assets/c4_test \
  --training.local-batch-size 1 \
  --training.seq-len 2048 \
  --training.steps 5 \
  --override.imports torchtitan_npu.override.common.rope.workaround
```

该 override 使用预展开的实数 cos/sin cache 和 PyTorch 算子完成 RoPE，适用于复数位置索引受限的 NPU 环境。它与 `torchtitan_npu.override.common.rope.asc_complex` 不能同时启用；切换到其他模型或已有 override 组合时，需先核对匹配的配置类型与冲突条件，见 [RoPE override 说明](../../torchtitan_npu/override/README.md#common)。

> [!NOTE]
> 通用 launcher 配置项说明：
> - `ASCEND_SET_ENV_PATH`：可选，自定义 CANN `set_env.sh` 路径；设置后优先加载该文件。
> - `MODULE`：模型 Python 模块，默认为 `torchtitan.models.deepseek_v3`。
> - `CONFIG`：`torchtitan/models/deepseek_v3/config_registry.py` 中注册的配置函数，默认为 `deepseek_v3_debugmodel`。
> - `NGPU`：当前节点参与训练的 NPU 数量，默认为 `1`。
> - Tokenizer 和数据集由上述命令中的 CLI 参数指定；`scripts/run_train.sh` 不读取 `HF_ASSETS_PATH`、`DATASET` 或 `DATASET_PATH` 环境变量。
> - 脚本后的其他参数会原样传给 `torchtitan_npu.train`，可用于覆盖配置函数中的训练和并行参数。


### 单机 8 卡 EP8 训练任务

直接复用 DeepSeek-V4 单机 8 卡示例脚本。该脚本默认使用 8 卡、EP8/DP8 并行配置和 `deepseek_v4_flash_43layers_16experts` 模型配置，并读取仓库预置的 `tests/assets/c4_test` 数据集。

运行前需准备与 DeepSeek-V4 配套的 Tokenizer。[DeepSeek-V4-Flash 官方发布版本](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/commit/a7aaed80dd2df27620eb534454253ea25eb11c7a) 提供了该入口所需的 `tokenizer.json` 和 `tokenizer_config.json`。先按 [Hugging Face CLI 安装说明](https://huggingface.co/docs/huggingface_hub/guides/cli#getting-started) 准备 `hf` 命令，再从仓库根目录执行以下命令，仅下载这两个文件，不下载模型权重：

```bash
export HF_ASSETS_PATH="$PWD/downloads/DeepSeek-V4-Flash-tokenizer"
hf download deepseek-ai/DeepSeek-V4-Flash \
  tokenizer.json tokenizer_config.json \
  --revision a7aaed80dd2df27620eb534454253ea25eb11c7a \
  --local-dir "$HF_ASSETS_PATH"
```

`HF_ASSETS_PATH` 指向直接包含这两个文件的目录；使用已有下载时，将其设为实际目录。目录路径不要包含空格。保持该环境变量已导出，在同一 shell 中启动：

```bash
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a3.sh \
  --training.steps 5
```

如仅需检查启动流程，可从仓库根目录使用预置的测试 Tokenizer，无需下载：

```bash
HF_ASSETS_PATH=tests/assets/deepseek_v3 \
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a3.sh \
  --training.steps 5
```

> [!WARNING]
> 此替代命令仅用于 smoke 检查。`tests/assets/deepseek_v3` 是测试用 Tokenizer，其词表和文本编码不代表 DeepSeek-V4，不能用于正式训练。即使 8 张设备可见、进程退出码为 `0`，或 rank 0 输出 `aux_loss`，也不能据此证明 V4 资产兼容、训练有效、模型质量或 checkpoint 有效性。

DeepSeek-V4 的 SMLA 融合路径和 TND 数据约定见 [DeepSeek-V4 TND 适配](../feature_guides/deepseek_v4_tnd.md)。

### DeepSeek-V4 TorchAO-NPU 低精度训练

先按[软件安装](./installation.md#4-安装-torchao-npu可选)安装仓内适配包，或将
`torchao_npu` 源码的父目录加入 `PYTHONPATH`。随后在普通训练命令后显式增加量化 CLI：

> [!NOTE]
> 当前低精度训练仅支持 A5（Ascend 950）硬件。

```bash
HF_ASSETS_PATH=/path/to/DeepSeek-V4-Flash \
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a3.sh \
  --training.steps 5 \
  --extension.quantization.enable-quantized-training \
  --extension.quantization.recipe all_block_fp8
```

源码方式示例：

```bash
python3 -m pip install torchao==0.17.0
export PYTHONPATH="/path/to/custom/parent${PYTHONPATH:+:${PYTHONPATH}}"
```

自定义目录必须直接包含 `torchao_npu/__init__.py`；使用仓内源码时，对应目录为
`<torchtitan-npu>/experiments/torchao-npu`。单机和多机示例分别调用
`scripts/run_train.sh` 和 `scripts/run_train_multinodes.sh`，脚本只透传量化 CLI。
未设置
`--extension.quantization.enable-quantized-training` 时，仍使用高精度训练。

该入口复用 torchtitan 的预训练/续训练循环，并不表示已经提供 SFT 专用数据处理或训练入口。

启用低精度训练时，每个节点需使用
A5（Ascend 950）硬件，安装相同版本的 `torchao_npu` 及其依赖，并执行相同命令；
`NODE_IPS` 的顺序决定节点 rank：

```bash
NODE_IPS=your_ip1,your_ip2,... \
HF_ASSETS_PATH=/path/to/DeepSeekV4_tokenizer \
CKPT_SAVE_LOAD_PATH=/path/to/save_ckpt \
CKPT_INIT_LOAD_PATH=/path/to/init_load_ckpt \
bash examples/deepseek_v4/deepseek_v4_flash_cpt_4k_a3.sh \
  --extension.quantization.enable-quantized-training \
  --extension.quantization.recipe all_block_fp8 \
  --training.steps 5
```

常用低精度配置如下，均位于 `--extension.quantization` 下；表中参数和布尔开关省略该公共前缀：

| 参数 | 选项 | 用途 |
| --- | --- | --- |
| `enable-quantized-training` | `--enable-quantized-training` / `--no-enable-quantized-training` | 启用或关闭低精度训练，默认关闭。 |
| `recipe` | DeepSeek: `all_mxfp8`、`mix`、`all_block_fp8`、`all_hif8`；Qwen3.5: `W4A8_MXFP`、`W8A8_MXFP8` | DeepSeek 选择 MXFP8/Block FP8/HiF8 recipe；Qwen3.5 两个 recipe 仅支持 dense 模型，不支持 MoE 模型或 shared experts，也不量化视觉编码器；激活为 MXFP8，`W4A8_MXFP` 权重带 MXFP4 fake quant，`W8A8_MXFP8` 权重为 Block FP8。 |
| `all-to-all-quant-format` | `--all-to-all-quant-format mxfp8` | 默认未设置。指定 `mxfp8` 时，对 EP dispatcher 的正向 dispatch 和 combine 反向启用 MXFP8 token 通信。要求低精度训练和 MX 兼容 recipe，支持 DeepEP 和 standard 两种通信方式，启用该配置时自动跟随高精度的通信方式。开启示例及限制见[MoE all-to-all 低精度通信](../feature_guides/low_precision_training.md#moe-all-to-all-低精度通信)。 |
| `enable-mxfp4-qat` | `--enable-mxfp4-qat` / `--no-enable-mxfp4-qat` | 为 DeepSeek routed expert 启用或关闭 MXFP4 QAT 约束，默认关闭；Qwen3.5 `W4A8_MXFP` 的 dense 权重不依赖该开关。 |
| `li-quantization` | `fp8`、`mxfp8`、`mxfp4`、`hif8` | 选择 LI Q/K 的量化类型，默认不启用；DeepSeek-V4.1 仅支持 `mxfp4`。 |
| `kv-norm-quantization.format` | `mxfp8` | 启用 DeepSeek-V4 KV Cache 的 MXFP8 量化。 |
| `enable-fsdp-prequantize` | `--enable-fsdp-prequantize` / `--no-enable-fsdp-prequantize` | 在 FSDP all-gather 前预量化 Block FP8 权重，减少通信量，默认关闭。 |
| `fsdp-prequantize-fqns` | 模块 FQN 后缀列表（默认 `None`） | 仅在启用预量化时生效。未设置或输入为空时使用 recipe 默认范围；非空列表（如 `.attention.wq_b,.attention.wo_a`）只保留有效匹配。INFO 打印筛选结果，WARNING 逐项提示被跳过的用户配置。未选中任何权重时额外告警，不启用预量化。分片不对齐时告警并回退到高精度通信，不改变计算量化。详见 [FSDP 权重预量化](../feature_guides/low_precision_training.md#fsdp-权重预量化)。 |
| `enable-save-quant-codes` | `--enable-save-quant-codes` / `--no-enable-save-quant-codes` | 把量化矩乘算子（如 HiF8 路径上的 `npu_grouped_matmul`）的结果保留在 selective activation checkpointing 的保存边界内，backward 不再重新推导；具体算子列表见 `torchtitan_npu/extensions/adaptor/torchao/param_swaps.py` 的 `_QUANT_CODE_SAVE_OPS`。默认关闭，目前仅 `recipe=all_hif8` 接入了该开关。 |
| `save-block-ops-level` | `0`-`3`（默认 `0`） | 按等级把 NPU 自定义算子逐层加入 selective activation checkpointing 的 MUST_SAVE 列表，用显存换取 backward 更少重复计算；等级累加：`1` 为 MoE-routing，`2` 再加 attention，`3` 再加 mHC。 |

### DeepSeek-V4.1 TorchAO-NPU 低精度训练

DeepSeek-V4.1 复用上述 TorchAO-NPU 低精度入口，当前面向 A5（Ascend 950）硬件。Lightning Indexer 与稀疏 attention 量化的配置、组合、依赖和限制见[低精度训练特性指南](../feature_guides/low_precision_training.md#deepseek-v41-li-与稀疏-attention-量化)。

DeepSeek-V4.1 使用 `li-quantization=mxfp4` 启用 Lightning Indexer 量化，使用
`enable-sparse-attention-quantization` 启用 KV source Compressor 与稀疏 attention 量化。
稀疏 attention 量化可单独启用；启用 Lightning Indexer 量化时必须同时启用稀疏 attention
量化。标准 A5 融合路径提供 BF16 fallback，`USE_GOLDEN=1` 不提供这些 fallback。启动日志中出现
`Applied TorchAO-NPU quantization summary: {...}` 表示 recipe 已应用（`recipe` 字段为实际 recipe）。

DeepSeek-V4.1 模型做 Block FP8 低精度预训练可运行以下脚本：

```bash
HF_ASSETS_PATH=/path/to/DeepSeek-V41_tokenizer \
bash examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_cpt_4k_a5.sh
```

DeepSeek-V4.1 模型做 QAT 训练可运行以下脚本。该入口同时启用 routed expert MXFP4
fake quant、Lightning Indexer 和稀疏 attention/KV source Compressor 量化：

```bash
HF_ASSETS_PATH=/path/to/DeepSeek-V41_tokenizer \
bash examples/deepseek_v4_1/debug/deepseek_v4_1_flash_8p_qat_4k_a5.sh
```

### 排查启动报错：查看更多 rank 日志

> [!TIP]
> `scripts/run_train.sh` 默认只在控制台打印 `LOG_RANK=0`，即 rank 0 的日志。多卡任务异常退出但控制台没有具体 Python 报错时，可指定需要打印的 rank 后重新运行：
>
> ```bash
> export LOG_RANK=0,1,2,3
> ```
>
> 排查完成后，可执行 `unset LOG_RANK` 恢复默认设置。
