# 快速上手

先按[安装指南](installation.md)准备 TorchTitan 0.4.0 环境并加载 CANN。从仓库根目录选择以下示例。如需指定 CANN 环境脚本，设置 `ASCEND_SET_ENV_PATH`。

<a id="deepseek-v4-flash"></a>

## DeepSeek-V4-Flash 单卡训练

单卡配方随机初始化 DeepSeek-V4 调试模型，不加载官方权重。首次短测使用仓内的 `tests/assets/c4_test/data.json` 和测试词表，无需额外下载。

在[配置函数 `deepseek_v4_flash_1p_2k`](../../torchtitan_npu_recipes/tests/models/deepseek_v4.py) 的参数列表中修改两个默认值。

- 将 `hf_assets_path` 设为 `"tests/assets/deepseek_v3"`，使用[仓内测试词表](../../tests/assets/deepseek_v3)。
- 将 `steps` 从 `100` 改为 `2`。

测试词表仅用于调试。若使用其他配方加载 DeepSeek-V4-Flash 官方权重，需在[官方模型仓库](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/60d8d70770c6776ff598c94bb586a859a38244f1)选择与权重相同的版本，下载 `tokenizer.json` 和 `tokenizer_config.json`。

先确认 `tests/assets/deepseek_v3` 下有 `tokenizer.json` 和 `tokenizer_config.json`。在仓库根目录运行以下命令，检查打印的 `hf_assets_path` 指向该目录、`training.max_context_length` 为 `2048`、`training.steps` 为 `2`。确认后保留三个环境变量，去掉 `--print-config` 再运行一次以启动训练。

```bash
MODULE=torchtitan_npu_recipes.tests.models.deepseek_v4 \
CONFIG=deepseek_v4_flash_1p_2k NGPU=1 \
  bash scripts/run_train.sh --print-config
```

### 验证训练结果

首次运行会编译算子扩展，随后在终端和 `logs/` 中的本次训练日志输出每步的 `loss` 和 `grad_norm`。确认第 1、2 步均出现，两项指标均为有限值，训练命令以状态码 0 退出。自定义训练配置见[配置组合指南](../developer_guides/python_recipes.md)。

<a id="qwen-27b-sft"></a>

## Qwen 27B 文本 SFT

以 Qwen3.5-27B 为例，使用 8 张 Atlas A3 物理卡，每卡提供 2 个逻辑 NPU。启动脚本默认设置 `NGPU=16`，每个逻辑 NPU 对应一个训练进程。

先按[安装指南](installation.md)完成基础安装，再按 [Qwen README 的安装说明](../../torchtitan_npu/models/qwen3_5/README.md#1-安装训练环境)补装依赖并配置编译器。装好 Qwen 依赖后，请勿在同一环境中重复安装仓库默认的 [requirements.txt](../../requirements.txt)。其中固定的 `tokenizers` 与部分版本的 `transformers` 对 `huggingface-hub` 的版本要求互不兼容。

本例无需安装 Flash Linear Attention（FLA）。若使用 FLA 配方，其要求的 `triton-ascend` 版本与仓库默认版本冲突，请按 Qwen README 在独立环境中安装。

将 `/models/Qwen3.5-27B` 替换为包含官方权重、tokenizer 和 chat template 的本地 HF 目录。以下命令使用[仓内对话样本](../../tests/assets/qwen3_5/alpaca.jsonl)，输出目录请选择本次短测的新目录。

```bash
bash examples/qwen3_5/run_qwen_sft.sh \
  --hf-assets-path /models/Qwen3.5-27B \
  --dataset-path tests/assets/qwen3_5/alpaca.jsonl \
  --output-dir ./outputs/qwen-alpaca-smoke \
  --smoke-test
```

`--smoke-test` 执行一个优化步。确认日志中第 1 步的 loss 为有限值，且命令以状态码 0 退出。Qwen3.6 和 Qwen3.8 的模板、loss mask 及长上下文配置见 [Qwen 模型指南](../../torchtitan_npu/models/qwen3_5/README.md)。

<a id="deepseek-v41-config"></a>

## 查看 DeepSeek-V4.1-Flash 多模态配置

将 `HF_ASSETS_PATH` 指向实际的 DeepSeek-V4.1-Flash 模型资产目录。

```bash
HF_ASSETS_PATH=/path/to/deepseek-v4.1-tokenizer \
MODULE=torchtitan_npu_recipes.tests.models.deepseek_v4_1 \
CONFIG=deepseek_v4_1_debugmodel_multimodal NGPU=1 \
  bash scripts/run_train.sh --print-config
```

命令打印配置后退出。检查 `hf_assets_path` 指向所选资产目录；需要启动训练时，去掉 `--print-config`。

## DeepSeek-V4 Flash 的 TorchFT 故障保存

DeepSeek-V4 Flash 的同步 TorchFT 作业可在 Python recipe 中开启遗言保存。启动 Lighthouse、遗言 service 和各 replica 的步骤见[TorchFT 遗言指南](../feature_guides/torchft_last_words.md#启动方式)。

## 集成和数值验证

集成测试入口及用例定义见[集成测试指南](../../tests/integration_tests/README.md)。训练组合的验证状态以实际执行结果为准；按[数值验证要求](../developer_guides/numerical_alignment.md)比较固定 checkpoint 下未截断的 loss 与 grad_norm。
