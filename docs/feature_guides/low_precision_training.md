# 低精度训练

torchtitan-npu 通过 TorchAO-NPU 为 DeepSeek-V4、DeepSeek-V4.1 和 Qwen3.5 提供低精度训练。DeepSeek-V4/V4.1 支持 MXFP8、Block FP8 及 routed expert MXFP4 量化感知训练（QAT）；Qwen3.5 额外提供仅作用于 dense 线性层的 `W4A8_MXFP`、`W8A8_MXFP8` 和 `W4A8_W8A8_MIX` recipe。

## 环境要求

- 当前低精度训练面向 A5（Ascend 950）硬件，需要配套的 torch_npu、CANN、HCCL 和融合算子环境。
- 按[软件安装](../user-guides/installation.md)准备基础环境，并安装其中的可选依赖 TorchAO-NPU。仓内适配包依赖 `torchao==0.17.0`，也可按安装文档通过 `PYTHONPATH` 加载源码。
- 数据集、Tokenizer、CANN 环境变量及单机启动命令见[快速上手](../user-guides/quickstart.md)。本文中的参数组合用于追加到对应训练命令。

配置默认关闭量化训练，DeepSeek-V4/DeepSeek-V4.1 的 A5 示例脚本会显式启用量化。

## 当前支持的数据格式

当前实现中的量化数据和 scale 表示如下。不同量化路径分别使用低精度计算或 fake quant，并通过对应的反向实现传递梯度。

| 路径 | 量化数据 | scale 表示 | 分组方式 |
| --- | --- | --- | --- |
| MXFP4 | FP4（e2m1，pack uint8） | E8M0 | 每 32 个元素一个 scale |
| MXFP8 | FP8（E4M3） | E8M0 | 每 32 个元素一个 scale |
| Block FP8 | FP8（E4M3） | E8M0（二维 block 路径保存两组 scale） | 每 32×32 block 一个 scale |

Block FP8 的二维 block 路径中，两组 scale 分别覆盖最后一维和倒数第二维，scale 张量采用带 pack-2 末维的 E8M0 布局。MXFP4 此处主要用在 SFT-QAT 训练中， MXFP4 是训练时的 fake quant 约束，参数和 matmul 数据仍由 Block FP8 wrapper 保存和计算。

## MXFP8 与 Block FP8

`--extension.quantization.recipe` 决定匹配模块的量化方式：

| recipe | attention linear、shared expert（含 MTP 层）和 MTP 的 `e_proj` / `h_proj` | routed grouped experts |
| --- | --- | --- |
| `all_mxfp8` | MXFP8 | MXFP8 |
| `all_hif8` | HiF8 | HiF8 |
| `mix` | MXFP8 | Block FP8 |
| `all_block_fp8` | Block FP8 | Block FP8 |

recipe 按模型配置中的模块路径匹配 Attention linear、shared expert 和 routed expert，将匹配上的模块转化为对应的量化实现；MTP 层（`mtp_layers.N`）下的 attention、shared expert 和 routed expert 按同样的后缀命中，MTP 独有的 `e_proj` / `h_proj` 也在量化范围内。MXFP8 路径对权重和激活使用 MX 量化；Block FP8 路径对权重使用 Block FP8 量化，激活使用 MX 量化。

`W4A8_MXFP` 和 `W8A8_MXFP8` 仅用于 Qwen3.5 dense 模型。两者匹配 full-attention、DeltaNet 和 dense FFN 投影，但保留 DeltaNet 门控投影 `in_proj_a`、`in_proj_b` 为 BF16，以避免窄 FSDP shard 进入 Block FP8 预量化路径；不支持 Qwen3.5 MoE 模型，也不量化 routed/shared experts、router、视觉编码器、embedding、LM head、norm 或 conv。两者的激活均使用 MXFP8，`W8A8_MXFP8` 权重直接使用 Block FP8，等价于 `all_block_fp8` 的 dense 权重量化方式；`W4A8_MXFP` 权重先经过 MXFP4 fake quant，再反量化到 Block FP8 参与计算。`W4A8_MXFP` 不需要同时设置 `--extension.quantization.enable-mxfp4-qat`；`--extension.quantization.dst-type-max` 仅影响 `W4A8_MXFP` 的 MXFP4 量化目标域最大值。

`W4A8_W8A8_MIX` 仅用于 Qwen3.5 dense 模型。首次配置时，可以从以下默认划分开始。

- **Dense FFN 用 W4A8。** `feed_forward.w1`、`w2`、`w3` 覆盖每层 FFN 的三个主要权重矩阵，可优先在这些投影上评估 MXFP4 对模型精度和导出后权重文件大小的影响。训练时自动启用 MXFP4 fake quant 来模拟低比特权重的量化误差，矩阵乘仍走 Block FP8 路径。
- **Full Attention 和 DeltaNet 的主要投影用 W8A8。** Full Attention 的 `wq`、`wk`、`wv`、`wo` 参与注意力得分和输出计算。DeltaNet 的 `in_proj_q/k/v` 参与递推状态的读取或更新，`in_proj_z` 和 `out_proj` 参与输出计算。默认对这些投影使用 Block FP8 权重，避免在这些路径叠加 MXFP4 fake quant 带来的误差。
- **DeltaNet 的 `in_proj_a`、`in_proj_b` 保留 BF16。** 这两个门控投影的 FSDP 本地分片较窄，可能无法满足 Block FP8 预量化的对齐要求。

可使用 `--extension.quantization.w4a8-fqns` 和 `--extension.quantization.w8a8-fqns` 传入配置树 FQN 后缀，显式替换对应 bucket。省略参数时使用该 bucket 的默认集合，传入空字符串时清空该 bucket。两个 bucket 的匹配范围必须互斥，显式后缀无匹配时会在转换阶段报错。未命中的投影保持 BF16。导出为 HF 权重时，DeltaNet 的 `in_proj_q/k/v` 会融合为 `linear_attn.in_proj_qkv.weight`。若要量化该融合权重，三个投影必须同时放在同一个 bucket。

```bash
--extension.quantization.enable-quantized-training \
--extension.quantization.recipe W8A8_MXFP8
```

可在 Qwen3.5 启动脚本后追加上述参数，例如：

```bash
bash examples/qwen3_5/qwen3_5_debugmodel_1p_cpt_512.sh \
  --extension.quantization.enable-quantized-training \
  --extension.quantization.recipe W8A8_MXFP8
```

混合精度 recipe 使用默认投影集合时，将命令中的 recipe 替换为 `W4A8_W8A8_MIX`。如需只量化指定投影，可追加以下参数：

```bash
--extension.quantization.w4a8-fqns feed_forward.w1,feed_forward.w2,feed_forward.w3 \
--extension.quantization.w8a8-fqns attention.wq,attention.wk,attention.wv,attention.wo
```

DeepSeek-V4/V4.1 不注册 `W4A8_MXFP` 或 `W8A8_MXFP8`，选择这些组合会在转换阶段报错。

### MoE all-to-all 低精度通信

`--extension.quantization.all-to-all-quant-format` 默认未设置（`None`），关闭通信量化。目前只接受 `mxfp8`，用于在标准 EP `AllToAllTokenDispatcher` 或者 DeepEP `DeepEPTokenDispatcher` 路径上启用 MXFP8 token 通信, 以及在MoonEP 路径上启用MXFP8 token 通信和量化后的专家权重通信。选择 `mxfp8` 时必须同时启用 `enable-quantized-training`，且 recipe 必须是 `all_mxfp8`、`mix` 或 `all_block_fp8`。

以下命令在仓库根目录启动 DeepSeek-V4 单机 8 卡示例。先按[环境要求](#环境要求)安装 TorchAO-NPU，并准备脚本所需的 Tokenizer、数据和 checkpoint 路径：

```bash
HF_ASSETS_PATH=/path/to/DeepSeek-V4-Flash \
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a3.sh \
  --training.steps 5 \
  --extension.quantization.enable-quantized-training \
  --extension.quantization.recipe all_block_fp8 \
  --extension.quantization.all-to-all-quant-format mxfp8
```

该脚本默认 `EP=8`、`spmd_types`，并通过 `torchtitan_npu.override.common.token_dispatcher.asc` 选择 NPU 标准 all-to-all dispatcher。只有 `EP>1` 才实际发生跨 rank token all-to-all；`EP=1` 使用本地重排，不产生这项通信。router scores 仍沿原有高精度路径传输。而脚本 `deepseek_v4_flash_8p_cpt_4k_a5.sh` 则是通过 `torchtitan_npu.override.common.token_dispatcher.asc_deepep` 选择 NPU DeepEP dispatcher。

对于标准通信，其四个通信阶段的数据格式如下：

| 通信阶段 | 通信格式 | 接收后的用途 |
| --- | --- | --- |
| 正向 dispatch | MXFP8 | 接收端按本地专家重排 `qdata` 和 scale，形成沿最后一维量化的 `MXTensor`，供专家 grouped MM 前向直接使用。 |
| 正向 combine | BF16 | 专家输出返回原 token 所在 rank，随后执行路由分数聚合和后续高精度网络计算，不保留量化表示。 |
| combine 对应的反向 | MXFP8 | 梯度返回专家所在 rank 后按本地专家重排；grouped MM 反向直接复用沿最后一维量化的 `qdata` 和 scale 计算 dgrad。wgrad 仍需将其恢复为逻辑值，再生成沿分组 M 维的量化表示。 |
| dispatch 对应的反向 | BF16 | 激活梯度返回原 token 所在 rank，后续反向不直接消费 MXFP8 表示。 |

通信过程分别对 `qdata` 和 scale 执行一次 all-to-all，不将两者拼接为单个通信张量。通信格式配置不影响 FSDP 参数 all-gather 或梯度 reduce-scatter。权重预量化另由 `enable-fsdp-prequantize` 控制。

与标准通信相比，DeepEP在通信过程中原生完成专家槽位排布（免去独立的重排）。其四个通信阶段的数据格式与用途如下：

| 通信阶段 | 通信格式 | 接收后的用途 |
| --- | --- | --- |
| 正向 dispatch | MXFP8 | 接收端直接获得按本地专家排布的 `qdata` 和 scale，形成沿最后一维量化的 `MXTensor`，供专家 grouped MM 前向直接使用。 |
| 正向 combine | BF16 | 专家输出返回原 token 所在 rank 并完成路由分数聚合，随后执行后续高精度网络计算，不保留量化表示。 |
| combine 对应的反向 | MXFP8 | 梯度返回专家所在 rank 后直接呈本地专家排布；grouped MM 反向直接复用沿最后一维量化的 `qdata` 和 scale 计算 dgrad。wgrad 仍需将其恢复为逻辑值，再生成沿分组 M 维的量化表示。 |
| dispatch 对应的反向 | BF16 | 激活梯度返回原 token 所在 rank，后续反向不直接消费 MXFP8 表示。 |

对于MoonEP低精通信，token的通信传输同DeepEP，额外会对专家权重进行量化后传输，量化方式跟随recipe配置。

## MXFP4 QAT

`--extension.quantization.enable-mxfp4-qat` 为 DeepSeek routed expert 的 Block FP8 权重增加 MXFP4 fake quant 数值约束，先将权重量化至 MXFP4 格式然后再反量化至 Block FP8，用于在训练中模拟 MXFP4 量化误差。该独立开关仅对 `mix` 和 `all_block_fp8` 中的 routed expert 生效，默认关闭。Qwen3.5 `W4A8_MXFP` 对 dense 权重固有地使用同一 fake quant 机制，不依赖该开关。

在训练命令中使用以下参数组合：

```bash
--extension.quantization.enable-quantized-training \
--extension.quantization.recipe all_block_fp8 \
--extension.quantization.enable-mxfp4-qat
```

该选项不会将参数持久化为 4-bit，也不会将计算替换为原生 `W4A8_MXFP` GEMM。`all_mxfp8` 不包含 Block FP8 权重，启用该项 QAT 约束无效。

QAT 下做 MXFP4 量化时可以使用 `--extension.quantization.dst_type_max` 传参来指定量化时目标域的最大值。参数默认值为 0.0 对应 `Amax(Dtype)`；可以传参 7.0，以防止量化数据中的最大值被截断而产生较大精度损失。

DeepSeek-V4/V4.1 的完整 QAT 启动方式见[快速上手](../user-guides/quickstart.md#deepseek-v41-torchao-npu-低精度训练)。V4.1 QAT 脚本同时启用 routed expert MXFP4 fake quant、Lightning Indexer 和稀疏 attention/KV source Compressor 量化，相关自定义算子依赖见下一节。

## Attention 量化

### DeepSeek-V4 KV Cache 量化训练

DeepSeek-V4 的 KV Cache 量化训练针对 attention 的 nope 部分进行 MXFP8 fake quant，从而在训练阶段模拟 KV Cache 的量化误差。实现通过替换指定 norm 节点的配置，在 norm 输出上插入量化，量化对象是 norm 输出中的 nope 通道。该配置不适用于 DeepSeek-V4.1 的稀疏 attention 路径。A5 的 DeepSeek-V4 启动脚本已包含以下默认配置：

```bash
--extension.quantization.kv-norm-quantization.format mxfp8 \
--extension.quantization.kv-norm-quantization.fqns .attention.kv_norm,.attention.compressor.norm \
--extension.quantization.kv-norm-quantization.block-size 64
```

三个参数分别指定量化格式、需要替换的配置树节点后缀和 MX block size。`fqns` 中的两个节点分别对应 attention 的 `kv_norm` 与 compressor 的 `norm`，这些节点是量化插入位置。配置字段默认不启用（`format=None`，节点列表为空）；启用时需同时打开 `enable-quantized-training`。当前唯一支持的格式是 `mxfp8`，block size 由消费该配置的 MX 量化实现校验。

该路径使用 8 bit E4M3 的 MXFP8 数据和 8 bit E8M0 scale；默认脚本把 block size 设为 64，因此每 64 个 nope 通道共享一个 scale。量化结果随后反量化回原始高精度 dtype 参与训练，梯度通过 fake quant 的 STE 传递。

### DeepSeek-V4 LI Q/K 量化

Lightning Indexer（LI）的 Q/K 量化通过 `li-quantization` 单独选择，需要同时启用低精度训练。例如，在 DeepSeek-V4 命令中追加：

```bash
--extension.quantization.enable-quantized-training \
--extension.quantization.li-quantization mxfp4
```

| `li-quantization` | CANN `quant_mode` | Q/K 量化方式 |
| --- | ---: | --- |
| `fp8` | 1 | FP8 per-token-head |
| `mxfp8` | 3 | MXFP8 |
| `mxfp4` | 5 | MXFP4 |
| `hif8` | 4 | HiFloat8 per-tensor |

LI 各模式的实现细节不同：`fp8` 使用 8 bit E4M3 数据，按 token-head 动态量化，scale 以 FP32 保存；`mxfp8` 使用 8 bit E4M3 数据和 E8M0 scale；`mxfp4` 使用 4 bit E2M1 数据和 E8M0 scale；`hif8` 使用 8 bit HiFloat8 数据，按 tensor 动态量化，scale 以 FP32 保存。CANN 的 `quant_mode` 由这些数据格式和量化粒度共同决定。

`li-quantization` 默认值为 `None`，即不启用 LI 量化。本节表中的四种格式适用于 DeepSeek-V4；DeepSeek-V4.1 当前仅支持 `mxfp4`，并使用下一节说明的独立 QLI/QSLI 实现。

量化 LI 的前向使用选定的 Q/K 格式计算 Top-K 索引，训练时通过 `topk_scores` 传递稀疏 attention 的教师信号。
反向复用 BF16 `sparse_lightning_indexer_kl_loss_grad`，按当前 microbatch 的完整 query token 数归一化，
更新 indexer 的 Q/K 投影和权重分支；Q/K 量化不改变这条反向链路的 dtype。

### DeepSeek-V4.1 LI 与稀疏 attention 量化

QLI（Quantized Lightning Indexer，量化索引器）与 QSLI（Quantized Sparse Lightning Indexer，量化稀疏索引器）负责为每个 query 选择参与稀疏 attention 的 Top-K key。在当前 V4.1 实现中，两者都将 indexer 的 Q/K 量化为 MXFP4，主要区别是选分的搜索范围及是否生产候选池：

| 实现 | 搜索范围 | 候选池行为 | 使用位置 |
| --- | --- | --- | --- |
| QLI（`quant_lightning_indexer`） | 当前 query 因果可见的全部 key | 候选源层除输出自身 Top-K 外，还生成候选块表供后续层使用；未启用候选池的层只输出 Top-K | 候选源层，以及候选池之外的选分层 |
| QSLI（`quant_sparse_lightning_indexer`） | 传入候选块表限定的可见 key | 消费候选源层生成的块表，重新选出本层 Top-K，并将原块表继续向后传递 | 使用候选池的 Reindex 层 |

候选池保存 key 的块索引，每块包含 `candidate_block_size` 个位置，最多保留 `candidate_topk_blocks` 个块。它与最终的 `index_topk` 个 key 是两级筛选：QLI 候选源层先确定候选块，后续 QSLI 层使用各自的 query 和权重在这些块内重新选分。Reuse 层直接沿用已有选择，不调用 QLI 或 QSLI。

QLI/QSLI 的 metadata（两条 QLI schedule、一条 QSLI schedule 以及 QSLI 被约束的 per-row 候选数
`sparse_length`）在每 microbatch 的 eager 边界预计算，随 attention metadata 下发、全层共享；候选数
按本 rank 的 frames 推导而不是回读 QLI 的输出，所以这些 metadata 在 forward 之前就绪，层内不再
调用任何 metadata 算子。量化后的 sparse attention 是**另一个 backend**：`li-quantization` 只在
`enable-sparse-attention-quantization` 同开时可用（converter 直接报错），由量化适配层
（`torchtitan_npu/extensions/adaptor/torchao/converter.py`）安装它自己的 attention config，该 config
用 `torchao_npu` 的 provider（`quantized_modules/deepseek_v4_1/attention_metadata.py`）建整份 entry
——SMLA 前后向、两条 QLI schedule（默认/候选）、QSLI schedule + 候选数、BF16 SLIKG 的 backward
metadata，字段分组与非量化路径同一套（`sparse_attn` / `lightning_indexer`：前者按 `fwd` / `bwd` 取值，
后者按 `fwd` / `fwd_candidate` / `fwd_sparse` / `bwd` / `sparse_length` 取值）。候选池的容量与块大小
取自模型 config（`candidate_topk_blocks` / `candidate_block_size`，参考 selector 建池、搜池用的就是它们），
既是 **launch 参数**和候选数推导的输入，也用来构建建池层的 QLI schedule；候选 kernel 只为发布版的
`(2048, 8)` 构建，量化配置阶段只接受这一组或不建池的 `(-1, -1)`，其余取值直接报错。`cann_ops_transformer` 的
QLI 是一个 launch 入口背后的两个 kernel，各读一条 schedule：建池层运行候选 kernel，读 `.candidate`
重载建的 schedule；候选池之外的选分层运行默认 kernel，读 `.default` 重载建的 schedule。两条 schedule
不能互换（默认 kernel 读到候选 schedule 时，会漏写多文档 batch 中约一半的 query 行），所以有池的几何
带两条 QLI schedule，无池的几何只带默认那条。`sparse_attn.asc` 上没有任何池参数，
在这条路径上也不生效；无池的几何下 `fwd_candidate` / `fwd_sparse` / `sparse_length` 均为 `None`
（字段存在）。只跑 BF16 selector 的配方不装量化 attention，entry 里是未量化 selector 的记录，没有这三个字段。

`li-quantization=mxfp4` 同时启用这两种实现，由模型层的角色和候选池配置自动选择，无需分别指定。两者输出的索引交给 sparse attention 计算注意力；训练反向均使用 BF16 SLIKG 消费教师信号，QLI/QSLI 本身不替代 sparse attention。

V4.1 的 indexer 训练目标通过 sparse attention 反向提供 teacher（教师信号），再由 selector 的 SLIKG 反向消费。目标侧可以通过 `enable-sparse-attention-quantization` 单独量化；选分侧则不能单独量化，因为量化 selector 启动的是量化 attention 建的 schedule（单独开启 `li-quantization` 会被 converter 拒绝）：

- `--extension.quantization.li-quantization mxfp4`：将 BF16 LI selector 替换为 MXFP4 QLI/QSLI，SLIKG 反向保持 BF16；必须与下一条同开。
- `--extension.quantization.enable-sparse-attention-quantization`：同时替换 KV source Compressor 和 sparse attention；sparse attention 反向继续提供 indexer teacher。该开关本身也决定 entry 由哪个 backend 建——开着就是量化 attention 自建，关着就是 `sparse_attn.asc` 那份。

稀疏 attention 量化路径中，KV 量化算子 `kv_compress_epilog` 的 `quant_mode` 按流区分：swa_kv 使用 `nope_rope_fp8_bf16`（MXFP8），cmp_kv 使用 `nope_rope_fp4_bf16`（FP4_block_16）。该路径对 KV 量化再反量化后调用 sparse attention 算子，以引入对应的量化误差。

该缓存布局使用按组保存的 BF16 scale：滑窗 KV 为 8 bit E4M3 数据，每 32 个元素共享一个 BF16 scale；压缩 KV 为 4 bit E2M1 数据，每 16 个元素共享一个 BF16 scale。MXFP4 数据以 `uint8` 打包，每个字节包含两个 4 bit 值。V4.1 的反向计算使用量化反量化的 `swa_kv` 和 `cmp_kv`，并结合量化前向的输出和 LSE 计算梯度。

> [!NOTE]
> 启用 DeepSeek-V4.1 LI 量化（`li-quantization=mxfp4`）前，需安装提供 QLI、QSLI 及其 metadata 算子的 `cann_ops_transformer`。本实现使用 `quant_mode=5`，目前只在 Ascend 950 上验证过。建池层的 QLI kernel 及其 metadata 在运行时依赖 [cannbot-dsl](https://gitcode.com/cann/cannbot-dsl/blob/master/packaging/README.md)；该包没有当前 Python 版本的预编译 binding 时，首次使用会现场编译，需要 CMake 3.20 及以上和 pybind11 2.13.6 及以上（实测 pybind11 3.0.4 编译失败，3.0.1 可用）。
>
> 启用稀疏 attention 量化前，需安装提供 `kv_compress_epilog` 且支持 `quant_mode=3/4`（`nope_rope_fp8_bf16` / `nope_rope_fp4_bf16`）的 `cann_ops_transformer`；该路径不依赖 `custom_ops` 自定义算子包。版本过旧时调用会报 `quant_mode should be one of [...]`，且列表不含上述名称。该算子要求 KV 最后一维为 128 的倍数（伪量化入口会先行校验并抛出 `ValueError`；V4.1 发布版几何的 KV 宽度为 512，`deepseek_v4_1_debugmodel` 的 KV 宽度为 64、候选池为 4×8，不在支持范围内），其余约束见 [KvCompressEpilog 算子说明](https://gitcode.com/cann/ops-transformer/blob/master/attention/kv_compress_epilog/README.md)。
>
> 只开启 `enable-sparse-attention-quantization`（`li-quantization` 保持默认 `None`）同样依赖上一段的 QLI/QSLI metadata 算子：量化 attention backend 建 entry 时无条件为 selector 构建 QLI（含 `.candidate`）、QSLI 和 SLIKG 的 metadata，因此也需要带这些 metadata 算子的新版 `cann_ops_transformer`（有池几何下建池 metadata 还依赖 cannbot-dsl）；只有 `kv_compress_epilog` 的环境会在建 metadata 时报错。

在 V4.1 的 CPT 命令中追加以下参数，可以同时启用两侧量化；QAT 脚本已包含这些开关：

```bash
--extension.quantization.enable-quantized-training \
--extension.quantization.li-quantization mxfp4 \
--extension.quantization.enable-sparse-attention-quantization
```

未启用时，recipe 仍会量化匹配的线性层和专家模块，稀疏 attention 保持原始路径。此开关仅用于 V4.1，若没有对应的匹配节点，会记录警告并跳过替换。

## FSDP 权重预量化

`--extension.quantization.enable-fsdp-prequantize` 将 Block FP8 权重的量化提前到 FSDP all-gather 之前：各 rank 先量化本地权重分片，再传输 FP8 权重与 scale，前向和反向在同一次 unshard 周期内复用量化结果。相较于先聚合高精度权重、再在各 rank 上量化完整权重，该方式减少了参数通信量和重复量化计算，主要用于 attention 等 dense 权重的 FP8 训练优化。

### 工作原理

FSDP 的参数通信和梯度通信是两个阶段：参数在模块计算前通过 all-gather 恢复，反向结束后通过 reduce-scatter 规约并重新分片。预量化只改变参数 all-gather 的 payload，不改变梯度 reduce-scatter 使用的 `reduce_dtype`：

```text
本地权重 shard
    │
    ├─ fsdp_pre_all_gather()
    │   ├─ 白名单命中且对齐满足：Block MX 量化 → B_q（FP8）+ B_s1/B_s2（scale）
    │   │     → cast 到 param_dtype，返回 3 个组件（mxfp4 为 data + scale 共 2 个）
    │   ├─ 结构性 no-op（不在白名单 / 本地存储未分配）：
    │   │     走父类路径，cast 到 param_dtype 后返回 1 个高精度分片，不报错
    │   ├─ mesh size 1（无 FSDP 分片，如 EFSDP=1 的 MoE）：返回空 payload，
    │   │     不发生通信，post-all-gather 从本地整权重重建（白名单命中时在此量化）
    │   └─ 白名单命中但对齐失败（fp8：倒数两维任一非 block_size×2 倍数；
    │                         mxfp4：末维非 block_size×2 倍数）：
    │                         抛 RuntimeError 立即终止，不静默回退
    │
    ├─ FSDP all-gather 上一步返回的各组件（组件个数决定通信形态）
    │
    └─ fsdp_post_all_gather()
        按组件个数重建：3 个 → BlockMXTensor；2 个 → MXTensor（matmul 时转 Block MX）；
        1 个 → 高精度 wrapper（空 payload 时从本地整权重量化）
        → 逻辑参数接口保持 BF16，前向/反向复用预量化 payload
        → 梯度按 reduce_dtype reduce-scatter
```

`fsdp_pre_all_gather()` 只处理当前 rank 持有的本地分片；量化结果由 FP8 权重 `B_q` 和两个方向的 scale `B_s1`、`B_s2` 组成，FSDP 对三类数据分别执行 all-gather。通信完成后，`fsdp_post_all_gather()` 首次创建 wrapper，后续更新已分配的 wrapper。wrapper 对 PyTorch、FSDP 和 autograd 暴露 shape 不变的逻辑参数，量化 MatMul 则直接读取内部的 `B_q + scale`，避免在同一次 unshard 周期的每个 MatMul 前重复量化权重。

这里的逻辑 dtype 与物理 payload 是两个概念：逻辑参数仍用于梯度路由和 FSDP 状态管理，实际通信和量化计算使用 FP8 权重及 scale。量化 wrapper 的自定义反向将梯度转换回逻辑权重，再交给 FSDP 按 `reduce_dtype` 做 reduce-scatter；优化器参数和 checkpoint 不会因此永久变成 FP8。

该选项默认关闭，需要同时启用低精度训练。它作用于 DeepSeek `mix` 中的 routed expert、DeepSeek `all_block_fp8` 中匹配的 Block FP8 模块，以及 Qwen3.5 `W4A8_MXFP`/`W8A8_MXFP8`/`W4A8_W8A8_MIX` 中的 dense 模块；Qwen3.5 DeltaNet 门控投影不在默认预量化白名单中。`all_mxfp8`/`all_hif8` 没有任何预量化 scope，与该开关同开属于矛盾配置，转换阶段直接抛出 `ValueError`（提示改用具有 Block FP8 权重 scope 的 recipe 或关闭开关），不会被静默忽略：

```bash
--extension.quantization.enable-quantized-training \
--extension.quantization.recipe all_block_fp8 \
--extension.quantization.enable-fsdp-prequantize
```

哪些权重保留预量化由 `--extension.quantization.fsdp-prequantize-fqns` 白名单控制：未设置时使用 recipe 默认白名单（全部 Block FP8 投影，含 MTP 的 `e_proj` / `h_proj`），显式空表与开关同开在配置校验时报 `ValueError`。白名单命中后，退出路径分为两类，行为刻意不同：

- **结构性 no-op（回退，不报错）**：本地存储未分配（反向重建阶段）时回退为高精度通信加运行时量化，这是并行拓扑决定的正常路径，不是错误。mesh size 1（如 EP 占满全部卡、EFSDP=1 的 MoE）时走另一条路径：不发生 all-gather，pre-all-gather 返回空 payload，post-all-gather 直接按 `fsdp_prequantize_dtype` 量化本地整权重——白名单命中不会报错，配置仍被真实执行，但没有通信收益，只会以提前量化抬高峰值显存。
- **对齐失败（报错，不回退）**：`fsdp_prequantize_dtype=fp8` 时，本地分片的**倒数两维**都须为 `block_size×2`（默认 32×2=64）的倍数；`mxfp4` 只检查**末维**是否为其 `block_size×2` 的倍数。不满足时抛 `RuntimeError` 立即终止，报错信息只包含本地分片形状与 `fsdp_prequantize_dtype`，不给出全局形状、mesh size，也不附带修复建议，需自行对照下面的判定式定位 FQN。按专家轴分片（Shard(0)）的 3D 专家权重末两维保持完整，只要这两维本身满足对齐即可通过（dim0 不均分时自动 pad 到最大分片、通信后 trim 还原）。静默回退会让训练行为偏离配置，因此对齐失败是硬错误。

判定式：dense 权重按 `Shard(0)` 均分，`dim0` 被切分度整除、`dim1`（`in_features`）不被切，因此 fp8 预量化要求 `dim0 % (64 × dp_shard × cp) == 0` 且 `dim1 % 64 == 0`。启用 CP 时 FSDP 把 `dp_shard` 与 `cp` 折叠为同一根切分轴，每卡行数是 `dim0 / (dp_shard × cp)` 而非 `dim0 / dp_shard`；如 1M 入口为 CP=128、DP_SHARD=1，有效切分度仍是 128。`dim1` 通常天然满足，能否入选实际由 `dim0` 决定。

典型示例：默认白名单包含 `.attention.wkv`（dim0=512）。`dp_shard=8` 时每卡分片 64 行，满足对齐、正常预量化；`dp_shard=16` 时每卡 32 行，启动即报错，需把 `.attention.wkv` 从 `fsdp-prequantize-fqns` 中排除（列出默认白名单的其余模式）。更高并行度会成批触发：`dp_shard=128` 要求 dim0 为 8192 的倍数，均分切分的 `wq_a`/`wkv`/`wo_b`/shared experts（dim0 为 512–5120）全部违规，只有 dim0 足够大的 `wq_b`（32768）、`wo_a`（`BatchedLinear` 把 group 维摊进 dim0，8×1024=8192）与按专家轴切分、末两维保持完整的 routed experts 仍可预量化。但 routed experts 是否真有通信收益取决于 efsdp 尺寸（`efsdp = dp_shard × cp × tp / ep`）：efsdp=1 时不发生 all-gather，命中白名单只是提前量化。

`indexer.wq_b` 不属于按 group 维摊平的豁免：它是普通 `Linear`，dim0 = `index_n_heads × index_head_dim`，同样按 `Shard(0)` 均分，能否入选只看该乘积。V4 flash 为 64×128=8192，`dp_shard=128` 下每卡 64 行、可以预量化；V4.1 flash 为 32×128=4096，每卡只剩 32 行、不满足对齐，同一切分度下必须从白名单排除。按并行度挑选白名单时应逐个代入上面的判定式，不要按投影名称套用结论。

### MoE 专家低精度通信

专家存在 EFSDP 分片时，也支持 FP8 或 MXFP4 参数通信。该能力主要用于功能支持，不以增加 EFSDP 并行度来获取训练加速为目标。
专家参数 all-gather 在 `EFSDP>1` 时发生，EP 切分本身不产生该通信。

默认专家通信格式为 `fp8`。在 `all_block_fp8` recipe 下，以下配置将启用 MXFP4 QAT 的 routed experts 切换为 MXFP4 通信，同时保留 attention 等 dense 权重的 FP8 通信：

```bash
--extension.quantization.enable-quantized-training \
--extension.quantization.recipe all_block_fp8 \
--extension.quantization.enable-mxfp4-qat \
--extension.quantization.enable-fsdp-prequantize \
--extension.quantization.fsdp-prequantize-dtype mxfp4
```

`enable-fsdp-prequantize` 启用参数通信预量化；`fsdp-prequantize-dtype mxfp4` 只将 routed experts 的通信格式切换为 MXFP4，
`all_block_fp8` 与 Qwen3.5 `W4A8_MXFP`/`W8A8_MXFP8`/`W4A8_W8A8_MIX` 中的 dense 权重仍使用 FP8。Qwen3.5 dense 模型的这些 recipe 不包含 routed expert 量化，因此设置 `fsdp-prequantize-dtype mxfp4` 会直接报错，避免静默回退为 FP8 通信。专家在 `[E, N, K]` 布局下沿 K 轴量化；all-gather 返回的 MXFP4 权重直接保留为反分片权重，
在前向矩阵乘时再转换为 Block FP8，因此计算仍按 FP8 × FP8 执行。梯度通信仍使用 FSDP 原有配置。

该模式要求 routed experts 启用 MXFP4 QAT，并使用 `Shard(0)` 分片（不均分时自动 pad 对齐、通信后 trim 还原）、2D/3D 权重和 block size 32；不支持 `Shard(1)`。
未显式设置 `fsdp-prequantize-fqns` 时使用 recipe 默认白名单；若只指定 `.moe.routed_experts.inner_experts`，则只启用专家预量化通信，attention 的 FP8 预量化通信也会关闭。白名单不影响原有计算量化。

该功能基于 FSDP2，当前不支持 FSDP1 低精度通信。`EFSDP=1` 时不发生 all-gather；开启该开关后，post-all-gather 仍会按
`fsdp-prequantize-dtype` 量化反分片权重，使单卡与多卡路径保存相同的权重格式。

## 与 CPU offload 的组合

低精度训练可与 CPU offload 同时启用，详细的 offload 机制与路径说明见 [CPU offload 与量化训练的组合](cpu_offload.md#与量化训练的组合)。

- 支持能力：Block MX 量化权重可在 CPU offload 下保留量化包装类型、量化配置与 FSDP 扩展；参数 pin 到 CPU 内存池后仍参与 FSDP 分片、all-gather 与反分片重建。
- 批量 H2D：FSDP = 1（参与参数 all-gather 的 FSDP 分片通信组大小为 1）时，上游快速路径默认在 pre-all-gather 返回空 payload，再由 post-all-gather 在设备端从本地完整分片重建并量化；量化包装声明支持该 size-1 契约后可进入批量 copy-in，批量路径会把完整本地高精度分片送到设备作为 post-all-gather 输入。FSDP > 1 时，高精度本地分片先批量 H2D 到设备端 staging；随后每个参数独立执行预量化、记录 padding 元数据，并将生成的量化 payload（FP8 数据与多组 scale）逐参数送入 all-gather staging。这里的“逐参数”仅指量化 payload 的生成与 staging，高精度分片的 H2D 仍为批量搬运，量化 payload 不进入通用批量 copy-in。
- 回退与限制：FSDP > 1 时，参数组少于 2 个、非 `SHARDED` 或 wrapper 未适配批量 staging 会回退逐参数路径；FSDP = 1 时，非 `SHARDED`、wrapper 未实现 size-1 空 payload 契约或批量 copy-in plan 不可用会回退上游逐参数路径；关闭路由专家的 `fsdp_prequantize` 时传输高精度分片，批量 copy-in 只减少拷贝次数，不减少字节数；`all-to-all` 低精度通信属于 EP token 通信，与 CPU offload 参数搬运无关，也不支持 DeepEP。

## 配置与生效检查

以下字段均位于 `--extension.quantization` 下，表中省略公共前缀：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `enable-quantized-training` | `False` | 低精度训练总开关 |
| `recipe` | `all_block_fp8` | DeepSeek-V4/V4.1 选择 `all_mxfp8`、`all_hif8`、`mix` 或 `all_block_fp8`；Qwen3.5 dense 模型选择 `W4A8_MXFP`、`W8A8_MXFP8` 或 `W4A8_W8A8_MIX`，不支持 Qwen3.5 MoE 模型 |
| `enable-mxfp4-qat` | `False` | DeepSeek routed expert 的 MXFP4 fake quant 约束；Qwen3.5 `W4A8_MXFP` 的 dense 权重不依赖该开关 |
| `li-quantization` | `None` | LI Q/K 量化；V4 可选 `fp8`、`mxfp8`、`mxfp4`、`hif8`，V4.1 仅支持 `mxfp4` |
| `enable-sparse-attention-quantization` | `False` | V4.1 KV source Compressor 与稀疏 attention 混合量化 |
| `dst-type-max` | `0.0` | 用于 MXFP4 量化的目标类型最大值，可取值 0.0, 6.0-12.0 |
| `enable-fsdp-prequantize` | `False` | 启用 FSDP 参数 all-gather 前预量化 |
| `fsdp-prequantize-dtype` | `fp8` | Routed experts 的预量化通信格式；`mxfp4` 要求专家启用 MXFP4 QAT。DeepSeek `all_block_fp8` 与 Qwen3.5 `W4A8_MXFP`/`W8A8_MXFP8`/`W4A8_W8A8_MIX` 中的 dense 权重仍使用 FP8 通信；Qwen3.5 dense recipe 选择 `mxfp4` 时直接报错，启用范围由白名单决定 |
| `fsdp-prequantize-fqns` | `None` | 预量化权重 FQN 后缀白名单，多个模式写在同一参数内并以英文逗号分隔（如 `.attention.wq_b,.attention.wo_a`）；`None` 用 recipe 默认白名单（全部 Block FP8 投影，含 MTP 的 `e_proj` / `h_proj`），显式空表与开关同开报 `ValueError`，命中但对齐失败的权重启动即报错 |
| `w4a8-fqns` | `None` | 仅 `W4A8_W8A8_MIX` 使用的 W4A8 配置树 FQN 后缀，未设置时使用 dense FFN 默认集合，空字符串表示不选择 W4A8 权重 |
| `w8a8-fqns` | `None` | 仅 `W4A8_W8A8_MIX` 使用的 W8A8 配置树 FQN 后缀，未设置时使用 attention 与 DeltaNet 默认集合，空字符串表示不选择 W8A8 权重 |
| `hif8-scale-interval` | `1` | HiF8 延迟张量缩放（DTS）窗口长度，单位为 optimizer step。`1` 为现算现用的 current scaling；大于 `1` 则每窗口刷新一次标度，并跨 rank MAX-all-reduce。仅 `all_hif8` recipe 可用；`deepseek_v4_flash_8p_cpt_4k_a5_hif8_dts.sh` 默认传 `20` |
| `hif8-amax-history-len` | `16` | 每个 DTS 标度取最大值的历史观测条数（每窗口一条，在窗口末步采样）。仅在 `hif8-scale-interval` 大于 1 时读取 |
| `kv-norm-quantization.format` | 未设置 | V4 nope KV Cache 量化格式，目前为 `mxfp8`（8 bit E4M3） |
| `kv-norm-quantization.fqns` | 空列表 | V4 的量化插入位置，脚本使用 `.attention.kv_norm,.attention.compressor.norm` |
| `kv-norm-quantization.block-size` | `32` | V4 KV Cache MXFP8 的 block size；A5 脚本使用 `64` |

布尔开关可通过对应的 `no-` 形式显式关闭，例如 `--extension.quantization.no-enable-mxfp4-qat`、`--extension.quantization.no-enable-fsdp-prequantize`。使用 `--extension.quantization.no-enable-quantized-training` 可关闭量化训练总开关。

启动日志中的 `Applied TorchAO-NPU quantization summary: {...}` 表示 recipe 已应用（其中 `recipe` 字段为实际 recipe）；同时检查 `mxfp4_qat`、`li_quantization`、`sparse_attention_quantization` 和 `enable_fsdp_prequantize` 是否符合预期。预量化白名单的生效来源由 `fsdp_prequantize whitelist = recipe default ...`（默认白名单）或 `fsdp_prequantize whitelist = user ...`（用户白名单）日志行确认。该日志用于确认配置应用情况，不能替代训练精度和性能验证。

需要采集性能信息时，可增加 `--profiler.enable-profiling`。示例脚本中的 `USE_GOLDEN=1` 用于选择参考 recipe（模型目录默认 attention，attn-gym 的 `gather_attn`），默认使用 Ascend 融合路径；该变量不控制低精度训练总开关。

## 实现与验证入口

量化入口根据模型类型选择匹配规则，通过 converter 转换模型配置节点，并在模块构建时应用 TorchAO-NPU 量化。本文依据当前配置、转换逻辑和启动脚本整理，未在本文档重构中执行 NPU 训练；不同并行配置的精度与性能需在目标环境中验证。

- [量化配置字段](../../torchtitan_npu/config/configs.py)
- [TorchAO-NPU converter 与 recipe](../../torchtitan_npu/extensions/adaptor/torchao/converter.py)
- [Block FP8 权重与 FSDP 预量化实现](../../experiments/torchao-npu/torchao_npu/wrapper_tensors/block_mx_wrapper_tensor.py)
- [V4.1 Lightning Indexer 量化实现](../../experiments/torchao-npu/torchao_npu/quantized_modules/deepseek_v4_1/lightning_indexer.py)
- [V4.1 稀疏 attention 量化实现](../../experiments/torchao-npu/torchao_npu/quantized_modules/deepseek_v4_1/sparse_attention.py)
