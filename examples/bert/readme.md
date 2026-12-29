# BERT-Base SQuAD NPU 示例

以下命令从仓库根目录执行。固定脚本按名称选择仓库内的 SQuAD v1 或 v2 样本。

## 1. 准备模型权重及tokenizer.json

将 BERT-Base Uncased 的 `config.json`、`tokenizer.json` 和 `model.safetensors` 放入 `./assets/hf/bert-base-uncased/`。

- [config.json](https://huggingface.co/google-bert/bert-base-uncased/blob/main/config.json)
- [tokenizer.json](https://huggingface.co/google-bert/bert-base-uncased/blob/main/tokenizer.json)
- [model.safetensors](https://huggingface.co/google-bert/bert-base-uncased/blob/main/model.safetensors)

仓库在 `tests/assets/squad_v1/` 和 `tests/assets/squad_v2/` 下提供 SQuAD 格式的合成训练集和验证集，供冒烟测试使用。评估正式 SQuAD 的 EM/F1 时，将对应版本的官方训练和验证 JSON 文件路径依次传给脚本。

## 2. BF16 一键运行

### 微调参数

Base 固定入口的默认训练总步数为 SQuAD v1 的 14598 步和 v2 的 21719 步，BF16 与 W8A8 使用相同设置。可用 `BERT_STEPS` 覆盖。

通过通用脚本运行 W8A8 时，同时设置 `BERT_QUANTIZED_TRAINING=1` 和 `BERT_QUANTIZATION_RECIPE=W8A8_INT`。

| 参数 | 作用 |
| --- | --- |
| `HF_ASSETS_PATH` | 预训练权重加载目录 |
| `DATASET_PATH` | SQuAD 训练 JSON 文件，例如 `tests/assets/squad_v1/train.json` |
| `BERT_VALIDATION_PATH` | SQuAD 验证 JSON 文件，例如 `tests/assets/squad_v1/dev.json` |
| `BERT_OUTPUT_DIR` | 训练权重保存目录 |
| `NGPU` |  使用的 NPU 数量 |
| `BERT_GLOBAL_BATCH_SIZE` | 全局 batch size |
| `BERT_LR` | Adam 学习率 |
| `BERT_WARMUP_STEPS` | 线性 warmup 步数 |
| `BERT_STEPS` | 训练总步数 |
| `BERT_DETERMINISTIC` | 默认 `0`，允许使用非确定性算子，相同种子的两次训练也可能产生数值差异。设为 `1` 启用确定性算法。 |
| `BERT_SEED` | 训练随机数的基础种子，默认 `42`。每轮用 `BERT_SEED + epoch` 打乱训练样本。 |
| `BERT_VALIDATION_FREQ` | 每隔多少个训练步验证一次，默认等于训练总步数 |
| `BERT_VALIDATION_STEPS` | 默认 `-1` 评估全部问题。正整数按全局验证 batch 计算窗口预算，截止处的问题会补齐所有窗口 |
| `BERT_CHECKPOINT_INTERVAL` | 默认每 1000 步保存一次训练断点，正常训练结束时也会保存最后一步。 |

固定入口接受训练和验证 JSON 的路径，并透传 checkpoint 环境变量。使用通用入口 `bash examples/bert/bert_1p_squad.sh train.json` 时，默认只训练。提供第二个参数 `dev.json` 或设置 `BERT_VALIDATION_PATH` 后会开启验证。训练在达到 `BERT_STEPS` 时结束。

训练时按字符偏移核对答案与原文。文本不匹配的标注会记入日志并跳过，一道题仍有有效答案时继续用于训练。验证保留原始答案文本用于 EM/F1。可答题找不到有效偏移时，仅将该题的窗口排除在验证 loss 之外。

SQuAD v1 按重合 token 数计算 F1。例如预测和参考答案都是 `.` 时，归一化后 EM 为 1、F1 为 0。SQuAD v2 会过滤归一化后为空的参考答案。如果还有有效答案，空预测得 0 分。如果没有剩余参考答案，则按空答案评分。候选片段分数相同时，两个版本都保留最先枚举的候选。

输出目录已有训练 checkpoint 时会自动恢复最新一步。要从第 1 步重新微调，使用新的输出目录。下面的命令从 Hugging Face 权重启动 4 卡 BF16 训练，保留之前的训练结果。

```bash
mkdir -p outputs
run_dir="$(mktemp -d ./outputs/bert_base_squad_v1_bf16.XXXXXX)"
HF_ASSETS_PATH=./assets/hf/bert-base-uncased \
NGPU=4 BERT_STEPS=100 BERT_WARMUP_STEPS=10 \
BERT_OUTPUT_DIR="$run_dir" \
bash examples/bert/bert_base_squad_v1.sh
```

默认的 `BERT_LOAD_MODE=hf` 可加载 Encoder 或标准 `BertForQuestionAnswering` 权重。前者随机初始化问答头，后者加载已保存的问答头。`BERT_LOAD_MODE=dcp` 配合 `BERT_INITIAL_LOAD_PATH` 加载 native DCP 模型权重。`BERT_LOAD_MODE=resume` 自动恢复当前输出目录的最新训练断点；当前目录没有训练断点时，从 `BERT_RESUME_PATH` 指定的训练输出目录恢复。`BERT_LOAD_ONLY=1` 关闭 checkpoint 写入。

完整续训会恢复 checkpoint 中的隐藏层和注意力 dropout、GELU 和 LayerNorm epsilon。延长训练时，将 `BERT_STEPS` 设为新的总步数。从恢复后的第一步起，优化器使用新日程在已完成步数处对应的学习率。需要保持原 warmup 长度时，显式设置原来的 `BERT_WARMUP_STEPS`。

加载 BERT 原生 DCP 时会核对 token 到 ID 的映射摘要，缺少摘要或映射不同会报错。使用 `BERT_LOAD_MODE=dcp` 从已保存的权重开始一轮新训练时，将 `BERT_INITIAL_LOAD_PATH` 指向 `checkpoint/step-N`，并使用新的输出目录。完整续训还会核对清洗后各题的窗口顺序、模型输入和起止标签。通用入口 `examples/bert/bert_train.sh` 的 `CONFIG` 默认为 `bert_base_squad_v1`，也支持 `--checkpoint.resume-path 训练输出目录`，传入后会选择完整续训。

## 3. W8A8 一键运行

```bash
mkdir -p outputs
run_dir="$(mktemp -d ./outputs/bert_base_squad_v1_w8a8.XXXXXX)"
HF_ASSETS_PATH=./assets/hf/bert-base-uncased \
NGPU=4 BERT_STEPS=100 BERT_WARMUP_STEPS=10 \
BERT_OUTPUT_DIR="$run_dir" \
bash examples/bert/bert_base_squad_v1_w8a8.sh
```

这条命令与上面的 BF16 示例都从预训练权重开始，在相同样本上以 eager 模式跑 100 步，各自使用新的输出目录。

### W8A8 量化方式

对比 W8A8 与 BF16 的 loss 或稳态耗时时，两次运行应使用相同的模型权重、数据、batch、学习率、随机种子和执行模式。需要复现实验时，在两条启动命令前都加上 `BERT_DETERMINISTIC=1 BERT_SEED=42`。

- `BERT_QUANTIZED_TRAINING=1` 开启量化训练。
- `BERT_QUANTIZATION_RECIPE=W8A8_INT` 选择 INT8 方案。
- 每个 Encoder 层的两个 FFN Linear 参与量化，注意力投影和问答头保持 BF16/FP32 路径。
- 激活使用 per-token INT8 动态量化，权重使用 per-output-channel INT8 量化。
- 默认配置下，NPU 量化矩阵乘接收 INT8 激活和权重，输出 BF16。反向使用反量化后的 BF16 操作数计算 STE 梯度。
- `BERT_TRAINING_DTYPE=float32` 保留 FP32 参数和优化器主状态，`BERT_MIXED_PRECISION_PARAM=bfloat16` 用于前向和参数BF16通信。
