# 低精度训练

> **启动接口说明：** 本文保留旧字段 CLI 的配置示例，不能直接追加到 TorchTitan 0.4.0 启动命令。当前训练参数在 Python recipe 中设置，见 [Python 配置指南](../developer_guides/python_recipes.md)。下文历史命令及支持记录不代表当前依赖下的对应组合已经完成验证。

torchtitan-npu 通过 TorchAO-NPU 为 DeepSeek-V4 和 DeepSeek-V4.1 提供 MXFP8、Block FP8 低精度训练，以及 MXFP4 量化感知训练（QAT）。量化配置复用现有预训练和续训练循环，可按需选择线性层、专家权重和 attention Q/KV 的量化方式。

## 环境要求

- 当前低精度训练面向 A5（Ascend 950）硬件，需要配套的 torch_npu、CANN、HCCL 和融合算子环境。
- 按[软件安装](../user-guides/installation.md)准备基础环境，并安装其中的可选依赖 TorchAO-NPU。仓内适配包依赖 `torchao==0.17.0`，也可按安装文档通过 `PYTHONPATH` 加载源码。
- 数据集、Tokenizer、CANN 环境变量及单机启动命令见[快速上手](../user-guides/quickstart.md)。下文旧参数组合仅用于说明配置含义，当前配置方式见文首迁移说明。

配置默认关闭量化训练，DeepSeek-V4/DeepSeek-V4.1 的 A5 示例脚本会显式启用量化。

## DeepSeek-V4 FSDP 参数精度

DeepSeek-V4 的混合精度 FSDP 保留 mHC、compressor APE、attention sink 和训练 router 的参数精度，覆盖主干与 MTP 层。FP32 主参数搭配 BF16 默认计算时，这些参数仍以 FP32 参与计算，其他参数按 BF16 计算；主参数存储与 `reduce_dtype` 保持训练配置指定的值。

共享策略使用参数自身 dtype 与 `param_dtype` 中较宽的类型。DeepSeek-V4 继续拒绝受保护参数自身和默认计算 dtype 均为 BF16 的组合，保持 TorchTitan 0.4.0 原有 FP32 override 请求的拒绝边界；该清理不新增这一训练模式。

TorchTitan 0.4.0 通过包导入时安装的共享策略读取模块运行期声明，模型继承上游 FSDP/MTP 流程。该适配回移上游 [#5774](https://github.com/pytorch/torchtitan/pull/5774) 的精度策略机制，保留既有 Config 类型，不新增配置参数，也不改变 GraphTrainer SimpleFSDP、checkpoint 导出或 RL 权重传输。具体加载边界见[架构说明](../architecture.md#两阶段时序语义)。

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

## MXFP4 QAT

`--extension.quantization.enable-mxfp4-qat` 为 routed expert 的 Block FP8 权重增加 MXFP4 fake quant 数值约束，先将权重量化至 MXFP4 格式然后再反量化至 Block FP8，用于在训练中模拟 MXFP4 量化误差。它仅对 `mix` 和 `all_block_fp8` 中的 routed expert 生效，默认关闭。

在训练命令中使用以下参数组合：

```bash
--extension.quantization.enable-quantized-training \
--extension.quantization.recipe all_block_fp8 \
--extension.quantization.enable-mxfp4-qat
```

该选项不会将参数持久化为 4-bit，也不会将计算替换为原生 A8W4 GEMM。`all_mxfp8` 不包含 Block FP8 权重，启用该项 QAT 约束无效。

QAT 下做 MXFP4 量化时可以使用 `--extension.quantization.dst_type_max` 传参来指定量化时目标域的最大值。参数默认值为 0.0 对应 `Amax(Dtype)`；可以传参 7.0，以防止量化数据中的最大值被截断而产生较大精度损失。

当前启动和配置入口见[快速上手](../user-guides/quickstart.md)与[Python 配置指南](../developer_guides/python_recipes.md)。历史 V4.1 QAT 脚本同时启用 routed expert MXFP4 fake quant、Lightning Indexer 和稀疏 attention/KV source Compressor 量化，相关自定义算子依赖见下一节。

## Attention 量化

### DeepSeek-V4 KV Cache 量化训练

DeepSeek-V4 的 KV Cache 量化训练针对 attention 的 nope 部分进行 MXFP8 fake quant，从而在训练阶段模拟 KV Cache 的量化误差。实现通过替换指定 norm 节点的配置，在 norm 输出上插入量化，量化对象是 norm 输出中的 nope 通道。该配置不适用于 DeepSeek-V4.1 的稀疏 attention 路径。A5 的 DeepSeek-V4 启动脚本已包含以下默认配置：

```bash
--extension.quantization.kv-norm-quantization.format mxfp8 \
--extension.quantization.kv-norm-quantization.fqns .attention.kv_norm,.attention.compressor.norm,.attention.compressor_128.norm \
--extension.quantization.kv-norm-quantization.block-size 64
```

三个参数分别指定量化格式、需要替换的配置树节点后缀和 MX block size。`fqns` 中的节点分别对应 attention 的 `kv_norm`、ratio 4 层 compressor 的 `norm` 与 ratio 128 层 `compressor_128` 的 `norm`，这些节点是量化插入位置。配置字段默认不启用（`format=None`，节点列表为空）；启用时需同时打开 `enable-quantized-training`。当前唯一支持的格式是 `mxfp8`，block size 由消费该配置的 MX 量化实现校验。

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
（字段存在）。只跑 BF16 selector 的配方不装量化 attention，entry 里是未量化 selector 的记录：`fwd_sparse` /
`sparse_length` 保持为空（字段存在，值 `None`），没有 `fwd_candidate` 字段。

`li-quantization=mxfp4` 同时启用这两种实现，由模型层的角色和候选池配置自动选择，无需分别指定。两者输出的索引交给 sparse attention 计算注意力；训练反向均使用 BF16 SLIKG 消费教师信号，QLI/QSLI 本身不替代 sparse attention。

V4.1 的 `attention.inner_attention` 在反向通过 `topk_scores` 的梯度提供 teacher（教师信号），由 `attention.indexer.inner_indexer` 的 SLIKG 反向消费。目标侧可以通过 `enable-sparse-attention-quantization` 单独量化；选分侧则不能单独量化，因为量化 selector 启动的是量化 attention 建的 schedule（单独开启 `li-quantization` 会被 converter 拒绝）：

- `--extension.quantization.li-quantization mxfp4`：将 BF16 LI selector 替换为 MXFP4 QLI/QSLI，SLIKG 反向保持 BF16；必须与下一条同开。
- `--extension.quantization.enable-sparse-attention-quantization`：同时替换 KV source Compressor 和 sparse attention；sparse attention 反向继续提供 indexer teacher。该开关本身也决定 entry 由哪个 backend 建——开着就是量化 attention 自建，关着就是 `sparse_attn.asc` 那份。

稀疏 attention 量化路径中，KV 量化算子 `kv_compress_epilog` 的 `quant_mode` 按流区分：swa_kv 使用 `nope_rope_fp8_bf16`（MXFP8），cmp_kv 使用 `nope_rope_fp4_bf16`（FP4_block_16）。该路径对 KV 量化再反量化后调用 sparse attention 算子，以引入对应的量化误差。

该缓存布局使用按组保存的 BF16 scale：滑窗 KV 为 8 bit E4M3 数据，每 32 个元素共享一个 BF16 scale；压缩 KV 为 4 bit E2M1 数据，每 16 个元素共享一个 BF16 scale。滑窗 KV 的每组 scale 由组内最大值 / 448 向上取整到 2 的幂，与推理侧一致；压缩 KV 不涉及该取整。MXFP4 数据以 `uint8` 打包，每个字节包含两个 4 bit 值。V4.1 的反向计算使用量化反量化的 `swa_kv` 和 `cmp_kv`，并结合量化前向的输出和 LSE 计算梯度。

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
    │ fsdp_pre_all_gather()
    ├─ 满足条件：cast 到 param_dtype → Block MX 量化
    │              → B_q（FP8）+ B_s1/B_s2（scale）
    ├─ 结构性 no-op（不在白名单 / 无 FSDP 分片 / 本地存储未分配）：
    │              回退普通参数通信（高精度 + 运行时量化），不报错
    └─ 白名单命中但对齐失败（axis=-2 非 64 倍数 / 末维非 32 倍数）：
                   抛 ValueError 立即终止，不静默回退
    │
    ├─ FSDP 分别 all-gather B_q、B_s1、B_s2
    │
    └─ fsdp_post_all_gather()
       重建 wrapper：逻辑参数接口保持 BF16，内部保存 FP8 权重和 scale
       → 前向/反向复用预量化 payload
       → 梯度按 reduce_dtype reduce-scatter
```

`fsdp_pre_all_gather()` 只处理当前 rank 持有的本地分片；量化结果由 FP8 权重 `B_q` 和两个方向的 scale `B_s1`、`B_s2` 组成，FSDP 对三类数据分别执行 all-gather。通信完成后，`fsdp_post_all_gather()` 首次创建 wrapper，后续更新已分配的 wrapper。wrapper 对 PyTorch、FSDP 和 autograd 暴露 shape 不变的逻辑参数，量化 MatMul 则直接读取内部的 `B_q + scale`，避免在同一次 unshard 周期的每个 MatMul 前重复量化权重。

这里的逻辑 dtype 与物理 payload 是两个概念：逻辑参数仍用于梯度路由和 FSDP 状态管理，实际通信和量化计算使用 FP8 权重及 scale。量化 wrapper 的自定义反向将梯度转换回逻辑权重，再交给 FSDP 按 `reduce_dtype` 做 reduce-scatter；优化器参数和 checkpoint 不会因此永久变成 FP8。

该选项默认关闭，需要同时启用低精度训练。它只作用于 `mix` 中的 routed expert 和 `all_block_fp8` 中匹配的 Block FP8 模块；`all_mxfp8`/`all_hif8` 没有任何预量化 scope，与该开关同开属于矛盾配置，转换阶段直接抛出 `ValueError`（提示改用 `all_block_fp8`/`mix` 或关闭开关），不会被静默忽略：

```bash
--extension.quantization.enable-quantized-training \
--extension.quantization.recipe all_block_fp8 \
--extension.quantization.enable-fsdp-prequantize
```

哪些权重保留预量化由 `--extension.quantization.fsdp-prequantize-fqns` 白名单控制：未设置时使用 recipe 默认白名单（按 dim 0 分片的 Block FP8 投影，但不含 stacked gate/up 与 MTP 的 `e_proj` / `h_proj`），显式空表与开关同开在配置校验时报 `ValueError`。默认白名单不含 stacked gate/up（`shared_experts.w13`）：该权重被 FSDP 按 dim 1 分片，而非 dim 0 分片的多分量 payload 无法还原，开启即报错；它仍在 unshard 之后量化，计算精度不变。MTP 的 `e_proj` / `h_proj`（`mtp_layers.N` 下）虽按 dim 0 分片，当前也不在默认白名单内，同样只量化、不预量化。白名单命中后，退出路径分为两类，行为刻意不同：

- **结构性 no-op（回退，不报错）**：没有 FSDP 分片（mesh size 1，如 EFSDP=1 的 MoE）、本地存储未分配（反向重建阶段）或本地形状即全局形状时，回退为高精度通信加运行时量化。这是并行拓扑决定的正常路径，不是错误。
- **对齐失败（报错，不回退）**：分片后的量化维（axis=-2）须为 64 的倍数、最后一维须为 32 的倍数，不满足时抛 `ValueError` 立即终止，报错信息给出本地/全局分片形状与 mesh size，并提示从 `fsdp-prequantize-fqns` 移除该权重或调整并行度。按专家轴分片（Shard(0)）的专家权重（`w2` 为 `[E, dim, F]`、stacked `w13` 为 `[E, 2, F, D]`）本地量化维完整，不受 64 对齐约束；只有 `edp_shard * ep`（等于 `dp_shard * cp * tp`）大于 `num_experts` 时 FSDP 才改为切矩阵行维，此时与 dense stacked 权重同样无法还原。静默回退会让训练行为偏离配置，因此对齐失败是硬错误。

典型示例：默认白名单包含 `.attention.wkv`（dim0=512）。`dp_shard=8` 时每卡分片 64 行，满足对齐、正常预量化；`dp_shard=16` 时每卡 32 行，启动即报错，需把 `.attention.wkv` 从 `fsdp-prequantize-fqns` 中排除（列出默认白名单的其余模式）。更高并行度会成批触发：如 `dp_shard=128` 时要求 dim0 为 8192 的倍数，均分切分的 `wq_a`/`wkv`/`wo_b` 与 shared experts 的 `w2`（dim0 为 512–4096）全部违规；dim0 较大的 `wq_b`（32768）与 `wo_a`（8192）仍满足，`indexer.wq_b` 取决于模型宽度（V4 为 8192 满足，V4.1 为 4096、每卡 32 行不满足），按专家轴分片（dim 0）的 routed experts 不受该对齐约束。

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
attention 等 dense 权重仍使用 FP8。专家在 `[E, N, K]` 布局下沿 K 轴量化；all-gather 返回的 MXFP4 权重直接保留为反分片权重，
在前向矩阵乘时再转换为 Block FP8，因此计算仍按 FP8 × FP8 执行。梯度通信仍使用 FSDP 原有配置。

该模式要求 routed experts 启用 MXFP4 QAT，并使用 `Shard(0)` 分片（不均分时自动 pad 对齐、通信后 trim 还原）、2D/3D 权重和 block size 32；不支持 `Shard(1)`。
未显式设置 `fsdp-prequantize-fqns` 时使用 recipe 默认白名单；若只指定 `.feed_forward.routed_experts.w13,.feed_forward.routed_experts.w2`，则只启用专家预量化通信，attention 的 FP8 预量化通信也会关闭。白名单不影响原有计算量化。

该功能基于 FSDP2，当前不支持 FSDP1 低精度通信。`EFSDP=1` 时不发生 all-gather；开启该开关后，post-all-gather 仍会按
`fsdp-prequantize-dtype` 量化反分片权重，使单卡与多卡路径保存相同的权重格式。

## MoE 专家激活 MXFP8 通信

Python 字段 `config.extension.quantization.all_to_all_quant_format` 控制 EP token 通信的量化格式，默认 `None`，关闭通信量化。通信后端由模型 recipe 选择。`mxfp8` 支持 Standard AllToAll 和 CANN DeepEP。

### Standard AllToAll 启用方式

使用已选择 Standard AllToAll 的 eager recipe，将 expert parallel degree 设为大于 1，并设置：

```python
config.extension.quantization.enable_quantized_training = True
config.extension.quantization.recipe = "all_block_fp8"
config.extension.quantization.all_to_all_quant_format = "mxfp8"
```

需要单独安装支持 MXFP8 all-to-all 的 `torchao_npu`，并使用支持 Block MX grouped matmul 的 NPU 和 CANN/HCCL 环境。`w13`、`w2` 须使用相同的 E4M3 激活量化配置。converter 自动选择标准后端的 MXFP8 dispatcher，已有的 `asc` override 可保留。EP=1 时仍走本地路由。

Dispatch 前向和 combine 反向使用 HCCL 传输 E4M3 数据与 E8M0 scale，专家计算可直接复用收到的量化张量。Combine 前向、dispatch 反向和 router score 交换保持原精度。

### DeepEP 启用方式

例如，基于已选择 DeepEP 和 `all_block_fp8` 的 DeepSeek-V4 A5 recipe，只设置通信开关。

```python
from torchtitan_npu_recipes.models.deepseek_v4 import deepseek_v4_flash_cpt_4k_a5


def deepseek_v4_flash_cpt_4k_a5_mxfp8():
    config = deepseek_v4_flash_cpt_4k_a5()
    config.extension.quantization.all_to_all_quant_format = "mxfp8"
    return config
```

启用条件

- 模型的 routed experts 统一使用 DeepEP。converter 自动选择 MXFP8 CANN DeepEP，已有的 `asc_deepep` override 可保留。其他 dispatcher 或混用 dispatcher 家族时，转换报错。
- 设置 `enable_quantized_training=True`，`recipe` 为 `all_block_fp8` 或 `mix`（两者都预量化 routed experts）。专家的 `w13` 和 `w2` 须使用相同的 E4M3 激活量化配置，块大小为 32。
- 使用 eager 训练和 `expert_parallel_degree > 1`。`num_max_tokens_per_rank` 须覆盖每个 EP rank 的输入 token 数。CANN wheel 须支持普通和 cached 两种 `(qdata, scale)` dispatch。

dispatch 前向和 combine 反向传输 MXFP8（E4M3 数据与 E8M0 scale）。combine 前向和 dispatch 反向使用高精度。启动日志中 `Installed torchao-npu MXFP8 communication on N dispatcher node(s)` 的 `N > 0` 表示已完成 dispatcher 配置替换。

## 配置与生效检查

以下字段均位于 `--extension.quantization` 下，表中省略公共前缀。EP 通信量化的 Python 字段见 [MoE 专家激活 MXFP8 通信](#moe-专家激活-mxfp8-通信)。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `enable-quantized-training` | `False` | 低精度训练总开关 |
| `recipe` | `all_block_fp8` | 选择 `all_mxfp8`、`all_hif8`、`mix` 或 `all_block_fp8` |
| `enable-mxfp4-qat` | `False` | Routed expert 的 MXFP4 fake quant 约束 |
| `li-quantization` | `None` | LI Q/K 量化；V4 可选 `fp8`、`mxfp8`、`mxfp4`、`hif8`，V4.1 仅支持 `mxfp4` |
| `enable-sparse-attention-quantization` | `False` | V4.1 KV source Compressor 与稀疏 attention 混合量化 |
| `dst-type-max` | `0.0` | 用于 MXFP4 量化的目标类型最大值，可取值 0.0, 6.0-12.0 |
| `enable-fsdp-prequantize` | `False` | 启用 FSDP 参数 all-gather 前预量化 |
| `fsdp-prequantize-dtype` | `fp8` | Routed experts 的预量化通信格式；`mxfp4` 要求专家启用 MXFP4 QAT。`all_block_fp8` 下 attention 等 dense 权重仍使用 FP8 通信，启用范围由白名单决定 |
| `fsdp-prequantize-fqns` | `None` | 预量化权重 FQN 后缀白名单，多个模式写在同一参数内并以英文逗号分隔（如 `.attention.wq_b,.attention.wo_a`）；`None` 用 recipe 默认白名单（按 dim 0 分片、不含 stacked gate/up 与 MTP `e_proj`/`h_proj` 的 Block FP8 投影），显式空表与开关同开报 `ValueError`，命中但对齐失败的权重启动即报错 |
| `all-to-all-quant-format` | `None` | EP token 通信量化格式；`mxfp8` 支持 Standard AllToAll 和 CANN DeepEP，需 `enable-quantized-training` 与 Block MX 专家配置 |
| `kv-norm-quantization.format` | 未设置 | V4 nope KV Cache 量化格式，目前为 `mxfp8`（8 bit E4M3） |
| `kv-norm-quantization.fqns` | 空列表 | V4 的量化插入位置，脚本使用 `.attention.kv_norm,.attention.compressor.norm,.attention.compressor_128.norm` |
| `kv-norm-quantization.block-size` | `32` | V4 KV Cache MXFP8 的 block size；A5 脚本使用 `64` |

布尔开关可通过对应的 `no-` 形式显式关闭，例如 `--extension.quantization.no-enable-mxfp4-qat`、`--extension.quantization.no-enable-fsdp-prequantize`。使用 `--extension.quantization.no-enable-quantized-training` 可关闭量化训练总开关。

启动日志中的 `Applied TorchAO-NPU recipe=...` 表示 recipe 已应用；同时检查 `mxfp4_qat`、`li_quantization`、`sparse_attention_quantization` 和 `enable_fsdp_prequantize` 是否符合预期。预量化白名单的生效来源由 `fsdp_prequantize whitelist = recipe default ...`（默认白名单）或 `fsdp_prequantize whitelist = user ...`（用户白名单）日志行确认。该日志用于确认配置应用情况，不能替代训练精度和性能验证。

需要采集性能信息时，可增加 `--profiler.enable-profiling`。参考实现（模型目录默认 attention，attn-gym 的 `gather_attn`）与 Ascend 融合路径在 Python recipe 的 `config.override.imports` 中显式声明（V4.1 Flash 配方通过 `_flash_overrides()` 组合），与低精度训练总开关相互独立。

## 实现与验证入口

量化入口根据模型类型选择匹配规则，通过 converter 转换模型配置节点，并在模块构建时应用 TorchAO-NPU 量化。本文依据当前配置、转换逻辑和启动脚本整理，未在本文档重构中执行 NPU 训练；不同并行配置的精度与性能需在目标环境中验证。

- [量化配置字段](../../torchtitan_npu/config/configs.py)
- [TorchAO-NPU converter 与 recipe](../../torchtitan_npu/extensions/adaptor/torchao/converter.py)
- [Block FP8 权重与 FSDP 预量化实现](../../experiments/torchao-npu/torchao_npu/wrapper_tensors/block_mx_wrapper_tensor.py)
- [V4.1 Lightning Indexer 量化实现](../../experiments/torchao-npu/torchao_npu/quantized_modules/deepseek_v4_1/lightning_indexer.py)
- [V4.1 稀疏 attention 量化实现](../../experiments/torchao-npu/torchao_npu/quantized_modules/deepseek_v4_1/sparse_attention.py)
