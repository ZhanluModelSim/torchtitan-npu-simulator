# DeepSeek-V3.2 训练捕获

`deepseek_v3_2_smoke` 和 `deepseek_v3_2_full` 通过标准 simulator 入口生成 Meta 训练负载。两套配置复用主包的 DeepSeek-V3.2 模型、MLA（多头潜在注意力）、DSA（DeepSeek 稀疏注意力）、索引器辅助损失和 AdamW。默认加载 AscendC 稀疏注意力 override，并保留 TND 布局中序列、头和每头维度，以及原生 NPU 算子名称和输入绑定。

## 配置与启动

| Simulator preset | 模型结构 | 示例输入 |
| --- | --- | --- |
| `deepseek_v3_2_smoke` | 2 层，首层 dense，随后 1 层 MoE。隐藏宽度 64，注意力与索引器均为 4 头，索引 top-k 16。8 个路由专家，每 token 选 2 个，另有 1 个共享专家 | 单 rank，每微批 1 条，序列长 64 |
| `deepseek_v3_2_full` | 61 层，前 3 层 dense，随后 58 层 MoE。隐藏宽度 7,168，128 个注意力头、64 个索引器头，索引 top-k 2,048。256 个路由专家，每 token 选 8 个，另有 1 个共享专家 | 8 个逻辑 rank，FSDP 8、EP 8，捕获 rank 0，每微批 1 条，序列长 4,096 |

全量 preset 对应官方配置的主干。默认 MTP 为 0 时，嵌入和输出头各自保存权重，共有 671,877,929,216 个参数。全量配置使用词表 129,280、Q／KV 低秩维度 1,536／512、dense／专家中间宽度 18,432／2,048。官方发布配置还包含 1 层 next-token 预测与 FP8 量化参数，表中示例采用 FP32 原始参数及 BF16 计算。原生 `all_mxfp8` 可显式启用。[DeepSeek-V3.2 官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/config.json)、[MXFP8 训练捕获](dsa-mxfp8.md)

按 [README](../README.md#安装与最小运行) 准备 CANN 和 sidecar 后运行以下命令。两条命令均由单进程捕获一个逻辑 rank，使用合成文本输入。显式传入序列长度以复现表中的配置。

```bash
python -m torchtitan_simulator --config deepseek_v3_2_smoke --training.seq-len 64
python -m torchtitan_simulator --config deepseek_v3_2_full --training.seq-len 4096 \
  --simulation.world-size 8 --parallelism.data-parallel-shard-degree 8 \
  --parallelism.expert-parallel-degree 8
```

Smoke 在 A5 逻辑目标下覆盖多文档微批、TP2 序列并行与 full／selective 激活重算，以及 FSDP2 下的独立激活／优化器状态卸载和一层 MTP。通过 `--training.num-mtp-modules 1` 启用 MTP。捕获要求 PP 为 1。各组合见[稀疏捕获测试](../tests/test_deepseek_v3_2_capture.py)。

通过以下设置捕获 CP2 的 rank 1。输入序列长度需能被 CP 度整除。内置 preset 的主干 loss 使用默认 8 块与 CP 本地序列长度的最大公约数，分块变化记录在 `simulation_assumptions`。自定义工厂的分块数需整除本地序列长度。启用单层 MTP 时，token 和标签在整条序列上先移位，再沿 CP 切分。[捕获契约](capture-runtime.md#上下文并行)、[CP 捕获测试](../tests/test_tnd_sparse_context_parallel.py)

```bash
python -m torchtitan_simulator --config deepseek_v3_2_smoke --training.seq-len 64 \
  --simulation.world-size 2 --simulation.logical-rank 1 --parallelism.context-parallel-degree 2
```

TP 大于 1 时，索引器 KL 接收本地 teacher 头及其 softmax 统计量。全头 KL 的数值等价性尚未验证。

两套 preset 都接受[类型化几何覆盖](upstream-integration.md#模型几何与-selective-ac)。例如添加 `--model-overrides.n-layers 3 --model-overrides.vocab-size 4096 --model-overrides.index-topk 8` 可以从 smoke 重建三层模型，词表变化同时应用于嵌入、输出头和 loss。全量 preset 的 MoE 保留原生分组路由，专家数和 `top_k` 仍须满足路由分组约束。TP 须整除 MLA 和索引器的头数，启用 MoE 时 EP 须整除路由专家数。

## 图与静态显存

每层的索引器产生稀疏索引，稀疏注意力前向、注意力反向和索引器辅助损失梯度均消费该索引。注意力前向的 softmax 统计在反向复用。捕获保留 `npu_lightning_indexer`、`npu_sparse_flash_attention`、`npu_sparse_flash_attention_grad` 和 `npu_sparse_lightning_indexer_grad_kl_loss` 算子，并记录请求长度以及因果 top-k 选中的 query/key 对数。分布式捕获按合成均衡规则分派专家 token，并保留实际调用的 collective。数据相关的专家倾斜需要真实样本验证。

Python 调用返回 FSDP 通信视图，静态显存根据完整原始事件计算。预算包含本地参数分片、结构预热后驻留的 AdamW 状态及捕获时活跃的存储。全量示例在 Meta 上记录逻辑字节，单 rank FP32 参数分片为 335,938,964,608 字节。真实设备能否容纳负载仍需验证。需要文件时，添加 `--simulation.output-formats mem`。详见[同进程接入](upstream-integration.md)和[静态显存](steady-state-memory.md)。

## 验证

以下命令在训练仓根目录执行。默认测试捕获两层 smoke 的正反向和优化器，同时构建并检查 61 层的参数形状。全量捕获需要显式启用，检查 61 层稀疏算子和依赖、分片参数和梯度、AdamW 更新及静态显存。独立预期由模型几何与参数精度推导。设备数值、通信耗时或真实 allocator 峰值需另行验证。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest experiments/simulator/tests/test_dsv32_delivery.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCHTITAN_SIMULATOR_RUN_DSV32_FULL=1 \
  python -m pytest experiments/simulator/tests/test_dsv32_delivery.py
```
