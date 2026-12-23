# GLM-5.2 训练捕获

`glm5_2_smoke` 和 `glm5_2_full` 通过标准 simulator 入口在 Meta 上生成 GLM-5.2 的训练算子图与静态显存预算。两套配置默认启用 `torchtitan_npu.override.glm5_2.sparse_attn.asc`，使用 FP32 原始参数、BF16 主干计算与 AdamW。捕获要求 PP 为 1。MTP 与 `all_mxfp8` 默认关闭。[MXFP8 训练捕获](dsa-mxfp8.md)

## 运行

按 [README](../README.md#安装与最小运行) 配置 CANN、主包与 sidecar 后，从训练仓根目录运行。模拟以合成文本为输入，每次执行捕获一个逻辑 rank。

```bash
python -m torchtitan_simulator --config glm5_2_smoke --training.seq-len 64
python -m torchtitan_simulator --config glm5_2_full --training.seq-len 4096 \
  --simulation.world-size 8 --parallelism.data-parallel-shard-degree 8 \
  --parallelism.expert-parallel-degree 8
```

| Preset | 主干 | 索引器层 |
| --- | --- | --- |
| `glm5_2_smoke` | 7 层，前 3 层 dense，后 4 层 MoE。隐藏宽度 64，注意力与索引器均为 4 头，索引 top-k 16 | Full 层为 0、1、2、6，Shared 层为 3、4、5 |
| `glm5_2_full` | 78 层，前 3 层 dense，后 75 层 MoE | 21 个 Full 层，57 个 Shared 层 |

全量模型按官方主干配置使用隐藏宽度 6,144、64 个注意力头、32 个索引器头和索引 top-k 2,048。MoE 包含 256 个路由专家，每 token 选 8 个，另有 1 个共享专家。参数预算包含 743,377,000,704 个主干参数。[GLM-5.2 官方配置](https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json)

两套 preset 都接受[类型化几何覆盖](upstream-integration.md#模型几何与-selective-ac)。`index_share_pattern` 每个主干层一项，`1` 表示 Full、`0` 表示 Shared，首项须为 `1`。只改变深度时，按原生规则重新生成 Full 层位置，即第 0、1、2 层及第 6 层起每隔 4 层。单层 MTP 始终使用独立 Full 索引器。

```bash
python -m torchtitan_simulator --config glm5_2_smoke --training.seq-len 64 \
  --model-overrides.n-layers 4 --model-overrides.index-share-pattern 1 0 0 1
```

## 索引共享与训练假设

每个 Full 层执行 `npu_lightning_indexer` 并产生选中索引。后续 Shared 层读取最近一个 Full 层的同一索引 storage，直到出现下一个 Full 层。每层运行自己的 `npu_sparse_flash_attention` 与反向。Shared 层保留自己的 MLA 参数和梯度，只有 Full 层包含索引器参数。

训练仿真假设每个 Full 层应用一次 DeepSeek-V3.2 式索引器辅助损失，反向以 `npu_sparse_lightning_indexer_grad_kl_loss` 更新该层的索引器参数。官方模型配置和权重提供主干几何及索引共享依据。辅助损失、合成 token 与均衡专家路由属于仿真设定。

索引器权重投影和专家路由投影使用 FP32 计算。原生 AscendC 路径在索引选择与辅助损失中使用同一份转换后的权重，输入 dtype 与索引查询一致，在默认配置下为 BF16。Meta 捕获验证投影、转换和原生算子输入的精度标记。设备数值需另行验证。

TP 大于 1 时，索引器 KL 接收本地 teacher 头及其 softmax 统计量。全头 KL 的数值等价性尚未验证。

CP 大于 1 时，各 rank 按连续区间处理查询，并在文档内使用截至该 rank 的 KV 前缀。Full 层在本 rank 产生选中索引，后续 Shared 层复用其存储。可通过 `--simulation.world-size 2 --parallelism.context-parallel-degree 2` 运行 CP2 冒烟。内置 preset 的主干 loss 使用默认 8 块与 CP 本地序列长度的最大公约数。自定义工厂的分块数需整除本地序列长度。[捕获契约](capture-runtime.md#上下文并行)、[CP 捕获测试](../tests/test_tnd_sparse_context_parallel.py)

Full AC 重算各 Full 层的索引和注意力。Shared 层重算继续读取检查点传入的索引。显式 selective AC 的 `attention` 组缓存 SFA 输出，索引器仍按原生检查点策略重算。

添加 `--training.num-mtp-modules 1` 可捕获单层多 token 预测（MTP）。该层独立计算一次 Full 索引，采用标准位移标签交叉熵。启用 CP 时，token 和标签在整条序列上先移位，再沿 CP 切分。此配置是单步训练近似。官方多步 MTP 训练目标未纳入当前捕获。

## 验证

默认测试检查 smoke 中索引 storage、FSDP2／EP2 的两个逻辑 rank、TP2、激活检查点重算、单层 MTP 和全量模型的参数数目。开启环境变量后执行 FSDP8／EP8 的全量训练捕获，检查原生算子、索引生产者与消费者、梯度、AdamW 更新及静态显存。通信耗时和真实 allocator 峰值另需 NPU 验证。[捕获测试](../tests/test_glm5_2_capture.py)

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest experiments/simulator/tests/test_glm5_2_capture.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCHTITAN_SIMULATOR_RUN_GLM52_FULL=1 \
  python -m pytest experiments/simulator/tests/test_glm5_2_capture.py
```

Python 入口返回工作负载与静态显存摘要。添加 `--simulation.output-formats mem` 可导出显存文件。[同进程接入](upstream-integration.md)、[静态显存](steady-state-memory.md)
