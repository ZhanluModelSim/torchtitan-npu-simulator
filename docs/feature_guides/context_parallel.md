# DeepSeek-V4 系列上下文并行

DeepSeek-V4 和 V4.1 的 BF16 文本配方支持逐文档上下文并行，V4.1 的 eager 多模态配方（如 `deepseek_v4_1_debugmodel_multimodal`、`deepseek_v4_1_flash_40layers_16experts_multimodal`，通过各自的 `parallelism` 参数设置）也支持（vision 塔在每个 CP rank 上编码完整图像），拓扑使用 `TP=PP=1`。配方需同时启用对应模型的 AscendC `sparse_attn.asc` 和 `lightning_indexer.asc`，保证 teacher 的生产端和消费端配套。

## 配置

在 Python recipe 中将 `ParallelismConfig.context_parallel_degree` 设为大于 1，`context_parallel_load_balancer=None` 使用逐文档连续切分。设置 `DocumentCPLoadBalancer.Config(head_tail=True)` 后，每个 rank 持有每篇文档的首尾配对片段。该配置来自 `torchtitan_npu.override.deepseek_v4.cp_metadata`。

| 布局 | CP rank `r` 持有的 token | 每篇文档的对齐倍数 |
| --- | --- | --- |
| 连续切分 | 第 `r` 个片段 | `CP × lcm(compress_ratios)` |
| HeadTail | 第 `r` 个片段及其镜像片段 | `2 × CP × lcm(compress_ratios)` |

文本配方根据布局和压缩比设置 `AlignedTextProcessor.Config.per_doc_alignment`，多模态 CPT 加载器设置 `DeepSeekVisionProcessor.Config.per_doc_alignment`（含 packing）。手动设置该字段时，取表中对应值的整数倍。融合 override 和模型版本需要匹配。参考、量化配方使用 CP=1；V4.1 多模态 eager 配方同样支持逐文档 CP（含 Engram），也需要 AscendC sparse attention 和 lightning_indexer override。

| 1M 文本配方 | 默认 CP | 默认每篇文档对齐 |
| --- | --- | --- |
| `deepseek_v4_flash_cpt_1024k_a5` | 128 | 16,384 |
| `deepseek_v4_1_flash_cpt_1m_a5` | 128 | 256 |

V4.1 的 1M 配方使用 `FullActivationRematConfig`。配方选择和启动参数见 [Python 配置指南](../developer_guides/python_recipes.md)。

GraphTrainer 使用上述 CP 参数，需在图配置转换前完成并行配置和逐文档 CP 模型转换。配置入口及默认优化项见 [V4 配置入口](deepseek_v4_graph_trainer.md#配置入口) 和 [V4.1 图执行模式](deepseek_v4_1_graph_trainer.md#三种图执行模式)。

V4.1 公共文本 GraphTrainer recipe 保留参考后端；传入 CP2 并行配置后，还需显式追加配套的融合实现：

```python
config.override.imports += [
    "torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc",
    "torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc",
]
```

以上默认参数对应 Flash 规格；自定义模型宽度时，需为融合 override 传入匹配的几何参数。

## 切分与通信

`DeepSeekContextParallelTransform` 在构造训练配置时替换 `Compressor`、`inner_attention` 和 `inner_indexer`。`shard_tensors` 按同一置换切分输入、标签、位置和 padding mask。V4 的 MTP 深度输入和 V4.1 的 Engram 前序 token 使用同一置换。

- 滑窗 KV 通过 all-to-all 取回本 rank 缺少的历史 token。
- 各 `Compressor` 通过 all-to-all 恢复自己的连续输入区间。V4 的 ratio-4 压缩器额外交换前一个四 token 块用于重叠池化，并丢弃该块对应的压缩输出。
- 压缩 KV 和 indexer key 通过 `cp_all_gather_tensors` 收集。默认使用 FP32 执行反向的 reduce-scatter。
- AscendC 后端直接根据本 rank 的 `q`、`swa_k` 和 `cmp_k` frame 构建 AI_CPU 记录。arch22 使用 `A3KeyWorkaround` 压实 key。
- vision encoder 和 aligner 保持 CP-invariant（每个 CP rank 编码完整图像，FSDP 只分 `dp_shard`）；aligner 输出处的 CP I→R 边界在 backward 把各 rank 的 token 梯度 all-reduce 求和。

## 双卡集成用例

`deepseek_cp` 套件包含 V4、V4.1 文本和 V4.1 多模态（`dsv41_multimodal_cp2_chunk`，`num_packing_bins=4`）的 CP=2 连续切分用例，各执行两步。`check_loss=False` 表示用例检查训练流程能否完成。HeadTail 的置换和 frame 由既有 CPU 单测覆盖；多模态 CP 的 document 切分（含 Engram token history 与 image 索引）、Engram image-mask history 和 vision aligner 的 CP I→R 梯度边界由新增 CPU 单测覆盖。

A5（8×Ascend950DT_9582，单卡 92GB HBM）上以 4 层 Flash 形状多模态配方（24 experts、小规模 Engram、`seq_len=512`、`num_packing_bins=4`、确定性模式、共享 seed checkpoint）做 CP=1（1 卡）与 CP=2（2 卡）对照：step-1 `loss` 一致（11.73390），`grad_norm` 相对差 5.2e-5；step-2 `loss` 相对差 6.1e-5、`grad_norm` 相对差 3.2e-4；100 步 `loss` 的 MEAN_AE 0.0021、MAX_RE 0.0022、MEAN_RE 3.7e-4。step-1 逐层探针中 4 层 attention/FFN/router 与 aligner 输出逐元素一致。当前多模态 CP 路径的默认 FullAC 重计算依赖 PTA 的 placeholder storage 支持；运行环境暂不支持时需在配方中关闭 activation remat。

packing 模式下 `seq_len=16384`（CP=2 每 rank 8192 token、首批 54 篇文档）的 100 步对照同样满足数值近似阈值：`loss` 的 MEAN_AE 4.7e-4、MAX_RE 3.7e-4、MEAN_RE 1.0e-4，`grad_norm` 的 MEAN_AE 8.1e-3、MAX_RE 3.9e-3、MEAN_RE 9.3e-4；router top-k/scores、vision encoder、aligner 与 final hidden 探针在 CP=1 与 CP=2 间逐元素一致。CP=1 单卡峰值显存约 87.3 GiB（接近单卡 92GB HBM 上限），CP=2 单卡约 58.6 GiB。

```bash
python -m tests.integration_tests.run_tests ./test_reports/deepseek-cp \
  --test_suite deepseek_cp --ngpu 2 --no-parallel
```

精度验证需要固定初始权重、输入和全局有效 token 计数。比较方法见 [数值对齐指南](../developer_guides/numerical_alignment.md)。

## GraphTrainer 双卡集成用例

GraphTrainer 的 `dsv4_graph_cp2_chunk` 用例使用双卡 CP2/GA1 连续切分，执行三步。关闭优化 passes、重计算策略和 EP overlap，`check_loss=False` 仅检查训练完成。

```bash
python -m tests.integration_tests.run_tests ./test_reports/dsv4-graph-cp2 \
  --test_suite deepseek_cp --test_name dsv4_graph_cp2_chunk --ngpu 2 --no-parallel
```

## GraphTrainer 四卡集成用例

V4.1 的 `dsv41_graph_cp2_engram_ga2` 用例使用四卡 CP2/GA2 和 Host Engram，保留默认 passes 和重计算，显式开启 EP overlap 和 Auto Overlap。用例执行三步，检查梯度累积状态、Host 表更新和单 rank 缓存失效后的全员图重建。`check_loss=False` 仅作功能检查。

```bash
python -m tests.integration_tests.run_tests ./test_reports/dsv41-graph-cp \
  --test_suite deepseek_v4_1_graph_cp \
  --test_name dsv41_graph_cp2_engram_ga2 --ngpu 4 --no-parallel
```

## GraphTrainer CP Overlap

DeepSeek V4 和 V4.1 的逐文档 CP 文本配方可为滑窗 halo 和压缩器布局的 all-to-all、前向 key all-gather 及反向 key 梯度 reduce-scatter 调度重叠。需要 `CP > 1`、`PP = 1`、逐文档 CP 对应的融合 override。CP 调度使用区域编译（`inductor_compilation="regional"`），在区域编译完成后重排外层 FX 图中可见的通信和计算。加载预编译产物的路径暂不支持 CP Overlap。

V4.1 的前向 query、布局交换及主 key all-gather 重叠依赖具体的共享压缩和投影窗口。V4 的 indexer 使用独立压缩器并先于主压缩器执行，当前主要覆盖 halo、重计算和反向通信窗口。各子 pass 会报告命中数量，未找到可调度窗口时会给出原因。

CP overlap 默认关闭。EP 和 CP 的调度开关可以分别设置，也可以同时开启。以下示例在已有的逐文档 CP 配方中只开启 CP 调度，专家并行度不变。

```python
config.compile.enable_passes = True
config.compile.ep_overlap.enabled = False
config.compile.cp_overlap.enabled = True
```

如需同时开启，在已配置好 [EP overlap](graph_trainer_ep_overlap.md) 的配方中保留 `config.compile.ep_overlap.enabled = True`，仅设置 `config.compile.cp_overlap.enabled = True`。无需在 `pass_pipeline` 中拼接 CP 后缀。

- 使用 `npu_auto_overlap` 或 `mutation-functionalization+npu_auto_overlap` 时，EP 开关决定是否使用 NPU 自动调度。关闭 EP、开启 CP 时只保留基础流水线并调度 CP。
- 使用 `default` 或 `mutation-functionalization` 时，EP 开关控制上游固定调度。
- 兼容已有的 `cp_overlap` 和 `mutation-functionalization+cp_overlap` 流水线名称。显式指定这两种名称会启用 CP 调度，按开关切换时请使用上述基础配方。

四卡专项套件 `deepseek_cp_overlap` 用同一 DeepSeek-V4 调试配方运行 CP2/EP2/FSDP2。两组均关闭 EP overlap 并启用全量重计算，仅切换 CP 调度。关闭组和开启组各执行三步，对比 TensorBoard 中的 `loss` 和 `grad_norm`，并检查开启组确实重排了 halo 和 key 梯度通信。对照采用[数值对齐指南](../developer_guides/numerical_alignment.md)中的平均绝对误差和最大相对误差阈值。

```bash
python -m tests.integration_tests.run_tests ./test_reports/dsv4-graph-cp-overlap \
  --test_suite deepseek_cp_overlap --ngpu 4 --no-parallel
```
