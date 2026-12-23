# Qwen4 安装与训练

本指南适用于 TorchTitan `0.3.0`。训练入口 `qwen4_35b_a3b` 从本地检查点读取模型配置，恢复文本主干、输出头和逐层嵌入（PLE）。复合检查点的训练结果保存为 DCP。 [官方 35B-A3B 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/config.json)

## 安装

使用准备好 Ascend 驱动、固件、CANN 和 Python 3.12 的环境，先按仓库指南安装基础依赖。 [Ascend 基础安装](../../../docs/user-guides/installation.md)

### 可选安装 Qwen4 训练依赖

启用 Qwen4 训练时，在专用 Python 环境安装配套的 FLA 和 Triton Ascend。多轮对话训练还需安装 tiktoken。

```bash
source /usr/local/Ascend/cann/set_env.sh
export CC="$ASCEND_HOME_PATH/tools/ccec_compiler/bin/bisheng" CCC_OVERRIDE_OPTIONS="# +-std=c++20"

python -m pip uninstall -y flash-linear-attention fla-core triton-ascend triton
python -m pip install --only-binary=:all: \
  'flash-linear-attention==0.6.0' 'fla-core==0.6.0' \
  'triton==3.6.0' 'triton-ascend==3.6.0.post2' \
  --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple
python -m pip install tiktoken
```

训练直接使用官方 FLA 的 GDN 和 SiLU 因果卷积。示例脚本在启动前检查 FLA、fla-core、Triton 和 Triton Ascend。包缺失或版本不匹配时，脚本会退出并指向本安装指南。 [Qwen4 启动脚本](../../../examples/qwen4/run_qwen4_35b_a3b.sh)

## 下载权重

```bash
python -m pip install modelscope
export HF_ASSETS_PATH=./assets/hf/Qwen4
modelscope download --model Qwen/Qwen4-35B-A3B --local_dir "$HF_ASSETS_PATH"
```

35B-A3B 使用 33 个权重分片，下载目录需容纳约 114 GB 权重和临时文件。保留配置、权重索引、全部 safetensors、`tokenizer-compat/` 及原生聊天资产 `encoding_qwen4.py`、`tiktoken.model` 和 `tokenizer_config.json`。 [ModelScope 检查点](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B) · [官方 tokenizer 说明](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/README-tokenizer.md)

## 纯文本训练

省略 `DATA_FILES` 时使用 TorchTitan 的纯文本数据加载器，默认数据集为 C4。以下命令使用 8 个逻辑 NPU、CP2 × FSDP4，从正式检查点启动两步短跑。续训时沿用同一输出目录。

```bash
bash examples/qwen4/run_qwen4_35b_a3b.sh
```

默认路径使用 BF16、官方 FLA、昇腾融合专家路由与 SwiGLU、分组专家矩阵乘和 fused AdamW。GDN 的衰减项按 FP32 计算。FSDP2 和逐层激活重计算控制显存占用。CP 度数须整除序列长度和 GDN 的 key/value 头数。 [Ascend PyTorch 算子接口](https://ascend.github.io/docs/sources/pytorch/api_doc.html)

QSA 每个文档只池化一次。完整块数超过预算后才批量打分和选块，保留未满的因果尾块。同分块按文档内位置排序。Ascend 路径将本 rank 的查询与文档内的 K/V 前缀送入 SDPA。 [TorchTitan Qwen3.8 Flash-Next](https://github.com/pytorch/torchtitan/pull/6047)

## 聊天训练

用 `DATA_FILES` 指定 JSON 或 JSONL 文件，每条记录包含 `messages` 数组，可附带 `tools`。官方编码器直接生成 token ID 和监督标签，区分协议控制符与消息原文中的同名字符串。输出头只对有监督的 token 做词表投影，交叉熵按全局有效 token 数归一化。 [官方聊天编码说明](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/README-tokenizer.md)

聊天 SFT 冻结 QSA 选块器和 PLE n-gram 查表权重，训练 PLE 投影、归一化、短卷积和其余文本主干。继续预训练时，PLE 表可训练。FSDP2 按行将表常驻在各 rank 的 HBM，只交换查表请求和命中的向量。35B-A3B 的 BF16 表共 38.15 GiB，八路分片后每 rank 约 4.77 GiB。 [Megatron Bridge 的冻结策略](https://docs.nvidia.com/nemo/megatron-bridge/nightly/models/qwen/qwen3.8-flash-next.html#frozen-ple-table-sharding) · [TorchTitan 的 PLE 行分片](https://github.com/pytorch/torchtitan/pull/6052)

```bash
export DATA_FILES=/path/to/chat.jsonl
bash examples/qwen4/run_qwen4_35b_a3b.sh \
    --training.steps 100 \
    --dump-folder ./outputs/qwen4-chat
```

单机八卡训练 64K 时，设置 `--training.seq-len 65536 --parallelism.context-parallel-degree 8 --parallelism.data-parallel-shard-degree 1`。用 `--loss.num-chunks` 调整交叉熵分块。聊天训练默认 8 块，纯文本训练默认 32 块。

## 导出推理权重

训练 DCP 保存文本主干和输出头。TorchTitan 的 `--checkpoint.last-save-in-hf` 只接收训练模型的权重，Qwen4 复合检查点会在配置阶段拒绝该选项。离线导出将更新后的文本权重写回原始 Hugging Face 分片，按原始索引复制基础模型的视觉和 MTP 权重，并保留 tokenizer 与 processor 文件。输出目录应为新路径。

```bash
python scripts/checkpoint_conversion/export_qwen4_hf.py \
    --checkpoint ./outputs/qwen4-chat/checkpoint/step-100 \
    --base-model "$HF_ASSETS_PATH" \
    --output ./outputs/qwen4-chat-hf
```

导出时逐分片核对张量形状和 dtype，在 `export_manifest.json` 记录 SHA-256。

## 可选安装 Transformers 推理依赖

在独立的 PyTorch 推理环境中安装以下依赖。使用模型随附的聊天模板加载和解码导出的检查点。

```bash
python -m pip install 'transformers==5.26.0' tiktoken
```

导出的第 8 步训练权重已在 CPU 上通过 Transformers `5.26.0` 文本解码验证。截至 2026-12-04，`vllm-ascend` 的 Qwen4-35B-A3B 支持尚未发布。 CUDA 服务可使用官方 Qwen4 vLLM 配方。 [Transformers 模型说明](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [vLLM Ascend 发布说明](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/release_notes.html) · [CUDA vLLM 配方](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)
