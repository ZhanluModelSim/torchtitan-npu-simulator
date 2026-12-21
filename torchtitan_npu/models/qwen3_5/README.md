# Qwen3.5 系列模型

Qwen3.5 系列包括 Qwen3.5、Qwen3.6 和 Qwen3.8。同架构的官方权重共用文本训练入口。训练从各自的 HF 目录读取权重和 tokenizer，SFT 还会读取 chat template。以下用 27B 配方演示。

> **未安装 Flash Linear Attention（FLA）时的功能调测**
>
> [`torchtitan_npu_recipes.tests.models.qwen3_5`](../../../torchtitan_npu_recipes/tests/models/qwen3_5.py) 中的 `debugmodel` 配方仅用于检查模型初始化、数据加载、前反向计算和优化器更新。**这些配方不属于仓库提供的性能配置，不适合作为性能基线或用于大规模长训。**

## 1. 安装训练环境

完成[基础安装](../../../docs/user-guides/installation.md)并加载 CANN 环境。在仓库根目录执行：

```bash
python -m pip install 'jinja2>=3.1' 'transformers>=5.13,<6'
export CC="$ASCEND_HOME_PATH/tools/ccec_compiler/bin/bisheng" CCC_OVERRIDE_OPTIONS="# +-std=c++20"
```

默认训练使用原生 Triton-Ascend GDN 和 CANN varlen attention。需要 FLA 时，按 [master 的安装指南](https://gitcode.com/cann/torchtitan-npu/blob/3734a27ed73012a0b190d394f23067147fc3dc07/torchtitan_npu/models/qwen3_5/README.md)在独立环境安装配套版本：

```bash
python -m pip install --only-binary=:all: \
  'flash-linear-attention==0.6.0' 'fla-core==0.6.0' \
  'triton==3.6.0' 'triton-ascend==3.6.0.post2' 'transformers==5.22.1' 'tokenizers==0.23.2' \
  --extra-index-url=https://triton-ascend.osinfra.cn/pypi/simple
```

## 2. 快速上手

样本取自 Stanford Alpaca 2023 发布版的前 16 条。转换时将 `instruction` 和非空的 `input` 合并为 user 消息，将 `output` 写为 assistant 消息。该样本按 CC BY-NC 4.0 提供。[JSONL 样本](../../../tests/assets/qwen3_5/alpaca.jsonl) · [Stanford Alpaca 原始数据](https://github.com/tatsu-lab/stanford_alpaca/blob/f13496211289def0ff88ae673389ae14a818b4b3/alpaca_data.json) · [数据许可](https://creativecommons.org/licenses/by-nc/4.0/)

在仓库根目录执行下面的命令，将模型路径换成官方 HF 权重所在目录，并用 `--output-dir` 指定本次短测的新输出目录。`--smoke-test` 执行一个优化步。

```bash
bash examples/qwen3_5/run_qwen_sft.sh \
  --hf-assets-path /models/Qwen3.5-27B \
  --dataset-path tests/assets/qwen3_5/alpaca.jsonl \
  --output-dir ./outputs/qwen-alpaca-smoke \
  --smoke-test
```

## 3. 启动训练并选择 loss mask

```bash
bash examples/qwen3_5/run_qwen_sft.sh \
  --hf-assets-path /models/Qwen3.5-27B \
  --dataset-path /data/train.jsonl \
  --output-dir /outputs/qwen-sft \
  --loss-mask ignore_empty_think
```

`ignore_empty_think` 可以直接配置，是 `default+ignore_empty_think` 的简写，也是省略 `--loss-mask` 时的行为。空 thinking 指模板生成的 `<think>\n\n</think>\n\n` 一类只有空白的块。处理器将屏蔽位置的标签设为 `-100`，对应内容作为输入上下文。

- `--loss-mask ignore_empty_think` 选择所有有监督的 assistant 轮次，屏蔽空 thinking，监督真实推理、工具调用、答复及对应的 EOS。
- `--loss-mask last_round+ignore_empty_think` 把范围收至最后一条 user 后的 assistant 轮次。消息上的 `"loss": true` 或 `false` 可以覆盖轮次选择。
- `--loss-mask ignore_think_prefix` 只屏蔽 thinking 开始标签及其紧随的换行，推理正文与结束标签参与 loss。
- `--loss-mask ignore_think` 将整个 thinking 块作为上下文，监督工具调用、答复和 EOS。也可使用 `last_round+ignore_think`。

下例包含多轮对话、推理和工具调用。用 `"loss": false` 将第一轮 assistant 消息保留为上下文。工具回执通过 `tool_call_id` 对应 `tool_calls` 中的调用。选择 `ignore_think` 时，`reasoning_content` 作为上下文，两次工具调用和最终答复参与 loss。

```jsonl
{"tools":[{"type":"function","function":{"name":"get_temperature","description":"查询城市示例气温","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"messages":[{"role":"user","content":"报气温用什么单位？"},{"role":"assistant","content":"用摄氏度。","loss":false},{"role":"user","content":"查询上海和深圳的示例气温。"},{"role":"assistant","content":"","reasoning_content":"两个城市可以并行查询。","tool_calls":[{"id":"sh","type":"function","function":{"name":"get_temperature","arguments":{"city":"上海"}}},{"id":"sz","type":"function","function":{"name":"get_temperature","arguments":{"city":"深圳"}}}]},{"role":"tool","content":"上海测站返回 21 ℃","tool_call_id":"sh"},{"role":"tool","content":"深圳测站返回 29 ℃","tool_call_id":"sz"},{"role":"assistant","content":"上海 21 ℃，深圳 29 ℃。"}]}
```

普通配方启用已安装的 FLA 时，追加 `--override torchtitan_npu.override.qwen3_5.fla.operators`。名称以 `_fla` 结尾的配方已启用 FLA，无需追加该参数。运行 `bash examples/qwen3_5/run_qwen_sft.sh --help` 查看配置列表。

## 4. 定制模板、短测和导出

自定义模板用 `--chat-template /data/team.jinja --loss-mask template`，在要监督的内容周围加 `{% generation %}…{% endgeneration %}`。只训练推理时标记非空推理正文，混训时给无推理的样本保留答复监督。使用模型自带 generation 标记时，移动边界即可。团队自定义工具格式应配套推理模板和解析器。

已验证的 Qwen3.5 模板渲染最后一条 user 后的推理。需要较早轮次的推理时，复制该模板，将 assistant 分支条件改为 `loop.index0 > ns.last_query_index or reasoning_content`。已验证的 Qwen3.6 和 Qwen3.8 模板支持 `preserve_thinking`，训练用它保留历史推理。

- 续训沿用原输出目录、训练配置、数据、模板和运行环境，使用 `--resume-step N` 指定步数。`--max-steps M` 截短时保存完整 DCP，目标步数必须大于已恢复步数。旧版本游标请使用原提交续训。
- 自定义 Python 配方用 `--module /jobs/config_registry.py --config train`。可导入的模型配方也能通过 `scripts/run_train.sh --module torchtitan_npu_recipes.models.qwen3_5 --config run_qwen3_5_4k` 启动。
- 正常训练结束时，配方可用 `checkpointer.last_save_in_hf = True`、`checkpointer.last_save_model_only = True` 和 `checkpointer.export_dtype = "bfloat16"` 导出。保留初始化所用的 HF 权重目录，续训后的导出也从该目录补齐未训练的辅助权重。推理目录使用同一步的 safetensors 及其索引，配上同源模型配置、tokenizer 和处理器文件。

Dense 文本 LoRA 选择 `--config qwen35_9b_lora_sft` 或 `--config qwen35_27b_lora_sft`，沿用同一 SFT 启动器和数据格式。通过 `LORA_RANK`、`LORA_ALPHA` 指定适配器配置。Qwen3.6/3.8 的兼容 27B Dense HF 基座使用对应的 27B 配方。在最终的 `checkpoint/step-N/peft` 目录发布标准 PEFT 权重，新任务通过 `LORA_ADAPTER_PATH` 初始化。PEFT 热启动允许同一基座重新分片，仍校验适配器配置、参数名和形状。DCP 续训要求基座身份和分片布局一致。原训练目录的原生 DCP 包含 adapter、优化器、调度器和数据游标并用于续训。

## 5. CP8 长上下文 FLA 配方

安装上面的官方 FLA 后，在 16 个逻辑 NPU 上通过 `--config` 选择配方。所有 `_fla` 配方均采用 CP8 和两个数据副本，使用 BF16 梯度归约，交叉熵分 4 块。前两个 GDN 层保留注意力激活，只重算前馈网络，其余层整块重算。BF16 归约可能改变梯度舍入结果。

| SFT 配方 | 训练方式 |
| --- | --- |
| `run_qwen3_5_32k_cp8_fla`、`run_qwen3_5_64k_cp8_fla` | 27B 全参数，32K 或 64K |
| `qwen35_9b_lora_128k_cp8_fla`、`qwen35_27b_lora_128k_cp8_fla` | 9B 或 27B LoRA，128K |

64K 全参数和 128K LoRA 配方合并 GDN 投影通信，并与独立 gate 投影计算重叠。64K 全参数配方使用 CANN 混合精度 RMSNorm，只裁剪批次末尾标记为填充的部分，按 256 个 token 对齐。全注意力使用紧凑 KV 头、合并 QKV 通信和 CANN RoPE。

首次运行可用以下命令检查初始化和一个优化步。

```bash
bash examples/qwen3_5/run_qwen_sft.sh \
  --config run_qwen3_5_64k_cp8_fla \
  --hf-assets-path /models/Qwen3.6-27B \
  --dataset-path /data/train.jsonl \
  --output-dir ./outputs/qwen-64k-fla-smoke \
  --smoke-test
```

## 6. 继续预训练（CPT）

每行 JSONL 提供一篇文档，例如 `{"text":"一篇完整的训练文档。"}`。CPT 使用 TorchTitan 原生文本处理和拼接逻辑，按文档生成下一词标签。仅使用 `text` 字段，不读取预分词标签，不应用对话模板或 SFT 的 `--loss-mask`。

| 配方 | 全参数 CPT | LoRA CPT |
| --- | --- | --- |
| 9B，默认 4K | `qwen35_9b_cpt` | `qwen35_9b_lora_cpt` |
| 27B，默认 4K | `qwen35_27b_cpt` | `qwen35_27b_lora_cpt` |
| 9B，FLA | — | `qwen35_9b_lora_cpt_128k_cp8_fla` |
| 27B，FLA | `qwen35_27b_cpt_64k_cp8_fla` | `qwen35_27b_lora_cpt_128k_cp8_fla` |

下例使用 27B 全参数配方。切换 LoRA 时选用表中对应的配置并更换输出目录，适配器设置和恢复方式见第 4 节。

```bash
bash examples/qwen3_5/run_qwen_sft.sh \
  --config qwen35_27b_cpt_64k_cp8_fla \
  --hf-assets-path /models/Qwen3.6-27B \
  --dataset-path /data/text.jsonl \
  --output-dir ./outputs/qwen-64k-cpt
```
