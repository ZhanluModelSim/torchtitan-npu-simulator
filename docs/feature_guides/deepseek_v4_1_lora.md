# DeepSeek-V4.1 LoRA

本指南介绍 4K LoRA 训练、8 卡纯文本示例和 A3 单机 64K Packed LoRA，并说明如何恢复训练、导出和合并 PEFT 适配器。

## A3 单机 64K 快速启动

准备好[运行环境与输入](#ascend-a3-单机-64k-packed-lora-运行方法)后，从仓库根目录执行。确认第二条命令输出 16，将第三条命令中的四个路径换成实际路径。

```sh
npu-smi info
python -c 'import torch, torch_npu; print(torch.npu.device_count())'

HF_ASSETS_PATH=/path/to/v41-flash-hf \
TRAIN_DATA_FILES=/path/to/train.jsonl \
EXPERT_PLACEMENT_PATH=/path/to/placement.json \
CKPT_SAVE_LOAD_PATH=/path/to/run/checkpoint \
TORCHTITAN_NPU_MX_CPU_DEQUANT=1 \
TORCHTITAN_NPU_PACKED_EXPERT_DECODER=triton \
STEPS=1 NGPU=16 \
MODULE=torchtitan_npu_recipes.models.deepseek_v4_1_packed_64k \
CONFIG=five_replicas \
bash scripts/run_train.sh
```

日志显示第 1 步完成，即已完成一次优化器更新。

### 使用自己的数据验证 10 步

```sh
HF_ASSETS_PATH=/path/to/v41-flash-hf \
TRAIN_DATA_FILES=/path/to/train.jsonl \
EXPERT_PLACEMENT_PATH=/path/to/placement-40x16x5.json \
CKPT_SAVE_LOAD_PATH=/path/to/empty-checkpoint-dir \
TORCHTITAN_NPU_MX_CPU_DEQUANT=1 \
TORCHTITAN_NPU_PACKED_EXPERT_DECODER=triton \
STEPS=10 NGPU=16 \
MODULE=torchtitan_npu_recipes.models.deepseek_v4_1_packed_64k \
CONFIG=five_replicas \
bash scripts/run_train.sh
```

从仓库根目录运行。替换示例路径，使用含 `text` 字段的训练 JSONL、按训练数据调优的 [40 层专家布局](#专家副本布局)（每层每个 EP rank 填 5 个有效槽位）和空的 checkpoint 目录。

启用过多副本槽位可能导致 NPU 显存不足（OOM）。显存不足时，可将部分槽位设为 `-1`，减少有效副本数并保留每行 5 项。

## 训练

### 基本运行方法

- **默认配方** `deepseek_v4_1_flash_lora_4k_a3` 使用 128 卡、4K、eager 和 Muon。LoRA rank 16、alpha 32，专家 rank 16。
- **模型** 复用 dense、batched 和 routed-expert LoRA。冻结基座和 Engram 表，保留查表。Muon 使用逐头布局和独立的专家 gate/up 因子，AdamW 处理其余匹配参数。
- **训练与保存** 在 `torchtitan_npu_recipes/models/deepseek_v4_1.py` 的配方函数中设置路径，确保基座、tokenizer 和 Engram 映射匹配。下例训练 150 步，每 50 步保存一次。

```python
config.training.steps = 150
config.checkpointer.initial_load_path = "/path/to/v41-hf-base"
config.checkpointer.folder = "/path/to/run/checkpoint"
config.checkpointer.interval = 50
```

将 `NODE_IPS` 设为节点地址列表，每节点启动 8 个进程。

```sh
HF_ASSETS_PATH=/path/to/tokenizer \
NODE_IPS="${NODE_IPS}" NGPU=8 \
MODULE=torchtitan_npu_recipes.models.deepseek_v4_1 \
CONFIG=deepseek_v4_1_flash_lora_4k_a3 \
bash scripts/run_train_multinodes.sh
```

- **8 卡纯文本** 使用 `MODULE=torchtitan_npu_recipes.tests.models.deepseek_v4_1` 和 `CONFIG=deepseek_v4_1_flash_40layers_16experts_text_lora`。显存需求取决于模型与并行配置。
- **AdamW** 在 4K 配方返回配置前，用纯 AdamW 容器替换默认优化器：`config.optim.optimizer = OptimizerConfig(optimizers=[AdamW.Config(pattern=r".*", lr=1e-5, eps=1e-6)])`。
- **BF16 LoRA 与 FP32 AdamW** 先按上一步设置纯 AdamW 容器，再将 `torchtitan_npu.override.common.fp32_master_adamw.novaswap` 加入 `config.override.imports`。eager 路径沿用参数匹配规则，CPU 保存主权重和一、二阶矩，按桶传输状态，在设备上逐个更新桶内参数。续训 checkpoint 须包含主权重、矩和步数。
- **DCP** 从 native DCP 基座初始化时设置 `config.checkpointer.initial_load_in_hf = False`。续训时追加 `--resume-step 50`，保持原 checkpoint 路径、EP 度数、Engram 结构、tokenizer 映射及 LoRA 配置。

### Ascend A3 单机 64K Packed LoRA 运行方法

按[安装指南](../user-guides/installation.md)准备 A3 环境和仓内 TorchAO-NPU。CANN 安装在自定义位置时设置 `ASCEND_SET_ENV_PATH`。

| 环境变量 | 输入 |
| --- | --- |
| `HF_ASSETS_PATH` | 匹配的 V4.1 Flash HF 基座、tokenizer 和模型资产，含冻结的 MXFP4 专家权重。 |
| `TRAIN_DATA_FILES` | 含 `text` 字段的 JSON/JSONL。内置加载器负责分词与文档对齐，数据须足够填充一次更新。 |
| `EXPERT_PLACEMENT_PATH` | 专家布局 JSON。首次运行可用[单层示例](#专家副本布局)，测速使用按数据调优的布局。 |
| `CKPT_SAVE_LOAD_PATH` | 新训练指定空目录，续训指定 checkpoint 的父目录。 |

- **步数** `STEPS` 为目标总步数，未设置时默认为 1041。快速启动使用 `STEPS=1`。
- **保存** 默认 `load_only=True`。在自定义配方中调用 `owner(load_only=False)` 或 `five_replicas(load_only=False)` 并设置保存间隔。两者均要求固定 HF 基座并保持 `config.checkpointer.periodic_save_adapter_only = True`。
- **续训** `--resume-step N` 需要含 `.metadata` 和训练状态的 `step-N` DCP，且基座、数据和并行配置须与保存时一致。默认在末步导出 PEFT：即使 `interval=1`，单步训练生成的 `step-1` 也不能用于续训。若需从末步续训，将 `config.checkpointer.last_save_in_peft` 和 `config.checkpointer.last_save_model_only` 均设为 `False`。旧格式实测见[测量方法](#测量方法)。

#### 优化配方

| 项目 | 设置 |
| --- | --- |
| 拓扑 | 16 个逻辑 NPU，DP 分片 2 / 复制 1，CP 8，EP 16，TP 1，PP 1。FSDP 前向后重新分片。 |
| 模型 | 40 层 Flash 纯文本，384 个 routed experts。BF16 eager，冻结专家 MXFP4，LoRA rank 64 / alpha 128。 |
| 更新 | 每个 DP rank 每个 microbatch 65,536 token，梯度累积 4 次，全局 batch 8，每次更新 524,288 token。 |
| 专家分发 | A3 all-to-all，每个 EP rank 拥有 24 个专家；启用副本的层在每个 rank 另设 5 个副本槽位。`min_transfer=512`，`max_active=26`。 |
| 注意力 | 逐文档 CP，CSA 默认按 128 个 query 分块，滑动窗口仅处理有效 query 行。可在模型 override 中[启用 PyPTO CSA](../../torchtitan_npu/override/README.md#a3-pypto-csa)。 |
| 激活与优化器 | FullAC、CPU 激活卸载、NovaSwap FP32 AdamW。固定学习率 `1e-7`，无学习率预热。 |

- **计算时解码** `TORCHTITAN_NPU_PACKED_EXPERT_DECODER=triton` 选择 NPU Triton，默认 `eager`。[解码实现](../../torchtitan_npu/extensions/experiment/moe_offload/packed_dequant.py)
- **加载时解码** `TORCHTITAN_NPU_MX_CPU_DEQUANT=1` 在 CPU 上解码 MX 权重。[加载实现](../../torchtitan_npu/extensions/mx_storage_reader/mx_dequant_backend.py)
- **配方差异** `five_replicas` 在 `owner` 上启用专家副本，沿用并行、注意力、卸载和优化器设置。[配方源码](../../torchtitan_npu_recipes/models/deepseek_v4_1_packed_64k.py)

#### 专家副本布局

- **层** JSON 按模型顺序含 40 项。每层填 `[]` 表示仅用 owner，启用副本的层填 16 行 × 5 槽。
- **槽** 按 EP rank 排行。填远端专家 ID（0–383），空槽填 `-1`。同一行的有效 ID 不重复。所有 rank 读同一文件，至少启用一个副本。
- **启动检查** 下例只在最后一层复制前一个 rank 的首个专家。将生成的 `placement-smoke.json` 用作 `EXPERT_PLACEMENT_PATH`。实际分流取决于 microbatch 负载。

```sh
python3 - <<'PY'
import json
from pathlib import Path

ep_size = 16
experts_per_rank = 384 // ep_size
placement = [[] for _ in range(40)]
placement[-1] = [
    [((rank - 1) % ep_size) * experts_per_rank, -1, -1, -1, -1]
    for rank in range(ep_size)
]
Path('placement-smoke.json').write_text(json.dumps(placement) + '\n', encoding='utf-8')
PY
```

**布局调优** 用代表性样本统计每层专家 token 数，将高负载 owner 的热点专家复制到空闲 rank。固定输入序列比较 `owner` 与 `five_replicas`，记录最慢 rank 的更新时间和峰值保留显存。

### 64K 优化记录与方法

- **专家负载** 每个 microbatch 按 token 数把热点专家的部分计算分给副本。A3 all-to-all 分发与合并，LoRA 梯度经可微 all-to-all 返回 owner 更新。
- **专家权重** 基座和副本缓存使用 MXFP4 与 E8M0 scale。启用副本路由的层在分发后选出有 token 的专家槽位，仅解码这些槽位的权重，再执行 BF16 grouped GEMM。`owner` 配方和 `five_replicas` 中布局为 `[]` 的层会解码整个本地专家分片。
- **64K 激活** 文档按压缩粒度对齐，注意力分块处理。FullAC 在反向重算，激活卸载通过独立双流（D2H/H2D）异步将选定的层边界激活卸载到 CPU 并在反向按层预取（下方历史 64K 测量数据基于早期 NovaSwap 方案采集）。[激活卸载](activation_offload.md)
- **AdamW 状态** CPU 保存 FP32 主权重和一、二阶矩。NovaSwap 按桶将状态从 CPU 传到设备，逐个更新桶内参数，再将该桶状态传回 CPU。一个桶可以包含多个参数的状态，复制前校验字节数。

#### 测量方法

- **环境** DeepSeek-V4.1 Flash，使用上表的 16 NPU / 64K 配置。TorchTitan 0.4.0、PyTorch `2.15.0+cpu`、torch-npu `2.15.0.dev20261105`、CANN 9.2.0、Triton Ascend 3.2.1。
- **输入** 从旧格式第 1030 步以 `deepseek_v4_1_flash_text_lora_legacy_packed` 恢复。固定 HF 基座、checkpoint、样本顺序和布局，恢复原始数据游标。
- **计时** 第 1031–1032 步预热。第 1033–1041 步逐步取 16 个 rank 中最慢的完整更新时间，再对 9 步取均值。显存取同一窗口所有 rank 的峰值。

#### 测量结果

| 配置 | 平均秒/更新 | 最大保留显存/NPU |
| --- | ---: | ---: |
| Owner-only 基线 | 263.759 | 59.15 GiB |
| 五个副本槽位 | 173.594 | 50.46 GiB |
| 五个副本槽位 + NovaSwap | 156.263 | 50.38 GiB |

表中数据来自不同开发阶段的 A3 实测。当前公开配方 `owner` 和 `five_replicas` 均启用 NovaSwap。

## Checkpoint 与导出

- **保存** 初始化固定 HF 基座时保留新建 adapter。周期 DCP 默认保存 adapter、持久化模型 buffer 和训练状态。普通 4K LoRA 配方可设置 `config.checkpointer.periodic_save_adapter_only = False`，同时保存基座和 Engram 分片。A3 64K packed 配方要求此项为 `True`。
- **恢复** 先加载 `initial_load_path` 指定的基座，再恢复含 adapter 的 checkpoint。旧格式 DCP 的加载器须恢复 `cursor`、`order_hash` 和 `dp_world_size`。
- **文档对齐** 自定义加载器按 `document_alignment(model.compress_ratios, parallelism)` 对齐每篇文档。旧格式续训配方 `deepseek_v4_1_flash_text_lora_legacy_packed` 优先读取处理器的 `per_doc_alignment`；若处理器没有该属性，可通过该配方专用的 `dataloader_document_alignment` 指定对齐粒度。
- **PEFT 导出** 保存 `adapter_model.safetensors` 和 `adapter_config.json`，Engram 保留在基座。LoRA checkpointer 不支持全模型 `last_save_in_hf`。
- **可训练的非 LoRA 参数** 如 24 专家多模态配方的视觉参数，将 `config.checkpointer.last_save_in_peft` 和 `config.checkpointer.last_save_model_only` 均设为 `False`，末步保存可续训的 native DCP。

将 adapter 合并到浮点 V4.1 HF 基座。

```sh
python -m scripts.lora.merge_adapter \
  --base-model /path/to/v41-floating-point-base \
  --adapter /path/to/run/checkpoint/step-150 \
  --output /path/to/v41-merged
```

- **输出** 指定两个输入目录之外的新目录。保留基座 dtype、分片索引、Engram 映射和模型配置，Engram 权重不参与增量合并。
- **量化** 合并前用对应后端解码为 FP16/BF16/FP32。训练可组合 TorchAO-NPU 配方，adapter 保持浮点，基座冻结。block-FP8 需在支持的硬件与运行时单独验证。

测试入口见[集成测试指南](../../tests/integration_tests/README.md)和 [V4.1 LoRA CPU 单元测试](../../tests/unit_tests/models/deepseek_v4_1/test_v41_lora.py)。
