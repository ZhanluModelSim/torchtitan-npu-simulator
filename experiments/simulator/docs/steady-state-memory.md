# 单卡内存结果

mem 汇总保留六项核心预算：四个遵循优化器驻留策略的稳态峰值，以及单卡权重、优化器状态各自的大小。
另有一个逐层卸载／加载数据量列表，每层只给一个字节数。优化器卸载使用独立开关，见[优化器卸载](optimizer-offload.md)。

```bash
python -m torchtitan_simulator \
  --config deepseek_v4_smoketest \
  --simulation.output-dir /tmp/simulator-steady-memory
```

CLI 和 `simulate()` 默认仅通过内存对象交付预算，不写文件；显式添加 `--simulation.output-formats mem`（Python 为 `output_formats=["mem"]`）才写入 `<output_dir>/memory/memory_summary.json` 及事件、timeline、生命周期等明细。

## 六个字段

`memory/memory_summary.json` 和图内 `annotations["memory_summary"]` 包含以下六项核心字段，单位为 bytes；新增的逐层列表见下节：

| 字段 | 含义 |
| --- | --- |
| `steady_state_active_bytes_peak` | 稳态总峰值，完整 F/B/O 中为下面三个阶段峰值的最大值 |
| `steady_state_forward_active_bytes_peak` | 前向峰值，未卸载时包含优化器状态 |
| `steady_state_backward_active_bytes_peak` | 反向峰值，未卸载时包含优化器状态 |
| `steady_state_optimizer_active_bytes_peak` | 优化器阶段峰值，未卸载时包含优化器状态 |
| `persistent_param_bytes` | 单卡常驻权重 shard 的大小，不含梯度、优化器状态或激活 |
| `persistent_param_bytes_by_layer` | 单卡常驻权重 shard 按层／顶层模块拆分字典（`dict[str, int]`），各层之和严格等于 `persistent_param_bytes` |
| `optimizer_state_bytes` | 单卡优化器实际状态的大小，不含权重、梯度、Muon runtime 工作缓冲或临时张量 |
| `optimizer_state_bytes_by_layer` | 单卡优化器实际状态按层／顶层模块拆分字典（`dict[str, int] \| None`），总量为 `null` 时同为 `null`，否则各层之和严格等于 `optimizer_state_bytes` |

逐层静态字典的键遵循统一归类规则：剥离 AC 的 `_checkpoint_wrapped_module` 包装后，命中 `layers.<N>` / `mtp_layers.<N>` 使用对应层名，其余参数使用逻辑 FQN 顶层模块名（如 `tok_embeddings`、`lm_head`、`norm`、`hc_head`）。主机常驻参数与状态（`host_param_bytes`、`host_optimizer_state_bytes`）单独统计，不计入上述设备端逐层字典。

优化器状态按本地 storage 计字节。同一 storage 关联多层时，按 decoder 层编号、MTP 层编号、其他顶层模块名称的顺序选择第一个已知归属，整块字节仅计一次。没有已知归属时，字节计入 `unattributed`，并参与优化器状态总量校验。依赖完整层归属的 PP 分配需要先补齐这些状态的归属。

全部数值对应所选 `simulation.logical_rank`，不是全局求和或各 rank 的最大值。权重已计入四个峰值；优化器状态仅在未卸载时计入，不能再次相加。卸载后 `optimizer_state_bytes` 仍报告真实本地状态总量，不能据此推断设备驻留。
`memory_parameter_storage_dtype` 仅投影权重字节，不改变优化器状态的 dtype 或大小。

显式 mem 导出时终端显示六项结果，单位为 GiB；默认不打印。下例为未卸载优化器状态的标题：

```text
单卡内存（GiB；峰值包含常驻优化器状态）
  稳态总峰值: ...
  前向峰值: ...
  反向峰值: ...
  优化器阶段峰值: ...
  权重大小: ...
  优化器状态大小: ...
```

同进程直接读取：

```python
summary = workload_graph.iteration.schedule.annotations["memory_summary"]
peak_bytes = summary["steady_state_active_bytes_peak"]
weight_bytes = summary["persistent_param_bytes"]
optimizer_bytes = summary["optimizer_state_bytes"]
```

## 逐层卸载／加载数据量

新增字段 `activation_offload_by_layer`，示例省略六项核心预算：

```json
{
  "activation_offload_by_layer": [
    {"layer": "layers.0", "transfer_bytes": 1048576},
    {"layer": "layers.1", "transfer_bytes": 2097152},
    {"layer": "mtp_layers.0", "transfer_bytes": 1048576}
  ]
}
```

每个条目只有层标识和一个 `transfer_bytes`，单位为 bytes。
该值表示该层一次完整保存／恢复所需的单向 payload：D2H 和 H2D 各按此值估算，不将两个方向相加。
不再分别输出 AC 边界、普通 activation、总计、tensor 数等重复口径。

- 只有 `--simulation.memory-offload-ac-saved-tensors` 开启时才报告传输字节，关闭时捕获到的每层均为 0。
- none/full/selective 按各自实际保存值统计；只对有明确层归属或显式 checkpoint 边界归属的保存值投影 offload，不包含纯重算临时张量、权重或优化器状态。head/norm 等层外保存值及无法确定归属的值保留设备驻留，不建模传输。
- 标准捕获中，若一个 storage 的全部保存消费和实际使用都在同一语义前向 F action 内完成（例如 chunked loss 的立即反向），它不参与 offload，按观察到的原始生命周期保留设备字节。此规则同时影响逐层传输列表和四项显存峰值，不是仅过滤报表。仍有后续 B/recompute 使用的共享 storage 不属于此排除项。
- 同层多个 view、保存槽、checkpoint 角色共享同一 storage 时只计一次，按观察到的完整 storage 字节计量，不取卸载后为 0 的设备驻留字节。
- 按主模型层数字顺序排列，随后是 MTP 层；没有卸载值的层保留为 0。当前标准捕获不再为层外／未归属保存值创建 `<unattributed>` 传输项；其来源、保存槽和真实设备生命周期仍保留在诊断明细中，不伪装成某一层，也不从显存预算删除。
- 列表对应当前 logical rank、捕获的单 microbatch。同一 storage 被不同层使用时，各层有各自的 payload 预算，不能将列表之和解释为全局去重内存或实际总线流量。

启用 offload 后，标准入口同时生成激活 H2D/D2H 与等待节点，交由平台计算传输耗时和 DES；本仓不执行真实 copy。静态预算按同一计划补回 storage 去重的生成／卸载与消费／预取驻留，不是动态内存回放。晚产生 payload 保守保留至 F 末，可能超过两层；head 原驻留不重复补入，O 不变。原始 lifetime 保留，新增区间在 `activation_buffer_lifetimes`，详见[执行图与静态预算](activation-offload-design.md)。
终端仍只打印六项核心预算，不打印逐层明细。

历史结果中的 `<unattributed>` 不等于 loss。它还包含 head/norm 等层外保存值。当前这些值不卸载、不计传输，但仍在原始生命周期、alloc/free 时间线和设备峰值中；不同 chunk 的累计字节数不直接相加为峰值。不能仅在下游隐藏旧传输行而沿用旧的零驻留预算，应使用修复后的捕获结果。

传输字节沿用捕获时保存激活的实际 dtype/storage 大小，不统一强制为 FP32 或 BF16。
`training.mixed_precision_param` 影响实际计算和保存 dtype，因此可能改变列表中的值；FP32 激活通常按每元素 4 bytes、BF16 按 2 bytes，但层内还可能包含 FP32、整数或 MXFP8 code/scale，不能将整层统一乘除 2。
`training.mixed_precision_reduce` 控制梯度归约，不是激活传输精度开关；`memory_parameter_storage_dtype` 只投影常驻权重，不改变本列表。当前也不额外假设卸载时进行 dtype 转换或压缩。

旧汇总中的捕获步峰值、model peak、storage／保存槽计数、归因统计、策略标签、notes 等已移除；终端不再打印计时表、执行类别、通信归属和两套重复峰值。原始生命周期、事件和图仍保留，用于校验与排查。`memory_trace.json` 的事件轨迹仍是捕获步，metadata 中的预算使用上述六项，并用 `timeline_scope=captured_iteration` 标明轨迹范围。

## 计算口径

状态取自原生 optimizer/container 的公开 `state`，按实际设备和本地 storage 去重；多个 view 共用 storage 时只计一次。 Muon momentum 按原生梯度 dtype 创建，不能固定按 FP32 或参数倍数推断。未开启优化器卸载时，将这些实际状态投影为从步首常驻后，重新扫描生命周期计算四个峰值，不按权重倍数猜测状态，也不在 optimizer 阶段重复加算。

这是状态驻留的稳态估算，其他捕获生命周期不变；`simulate()` 默认在[结构预热](steady-state-capture.md)后捕获，低层捕获也可投影首 O 的状态。正式记录仍只有一个 microbatch，不是完整 GA／PP 回放。数值是逻辑活跃 storage 字节，不含 allocator cache/reserved、碎片或未建模 workspace。

自定义 callback 没有可读取的公开 optimizer owner 时，相关值为 `null`，终端显示「不可用」；不会把未知状态假设成零。已知无状态的优化器报告状态字节为 0。

Muon runtime 的 local slot 和双通信 slot 工作缓冲在预热后已经分配并持续持有，正式捕获从步首登记其本地 storage 驻留，而不是从 O 首次使用开始计量。缓冲按实际分配容量去重，复用不同 bucket 不累计容量。它们属于设备工作空间，不进入可卸载状态量；聚合状态卸载仍保留工作空间和 Newton–Schulz 临时量，只有状态 staging buffer 按约定暂不计入。该预算不是精确逐桶流水或 DES 动态峰值。

## 验证与排查入口

- [逐层 payload 与 storage 去重](../tests/memory/test_layer_offload_summary.py)：共享 view／多保存角色不能重复计量。
- [真实模型交付](../tests/test_memory_delivery.py)：DSV4／Kimi、MTP、AC、量化、两种卸载以及默认无文件／显式 mem 行为。
- [优化器独立字节预期](../tests/memory/test_optimizer_state.py)：实际本地状态、storage／alias 去重、workspace 初始驻留及卸载后保留。
- [Muon workspace 与卸载](../tests/test_muon_offload.py)：单卡 scratch 和 world=8、EP=2 双通信 slot 的独立容量预期，以及 F/B/O 驻留和状态传输量。
- [F 内交错反向](../tests/memory/test_interleaved_loss_offload.py)：chunk-local loss 不卸载，后续 B／recompute 共享的 storage 仍按真实使用处理。

归属优先使用保存槽的模块路径。明确的 head/norm/root 不借用滞后反向模块路径归到 decoder；没有模块归属才用真实生产／消费事实辅助判断。没有确认层或 checkpoint 绑定的保存值继续驻留，不能通过隐藏 unattributed 报表行修正显存。

排查时比较每个 storage 的原始与建模字节、birth/death、全部保存／消费和相邻窗口，再核对峰值。多个 loss chunk 累计字节不能直接相加为峰值。历史数值不作为新模型固定阈值，独立手算应基于当前实际形状、dtype 与 sharding。

## 无图静态分析

`torchtitan_simulator.static_analysis.analyze(training)` 接收任务 TOML 中的 `[training]` 字典，估算单个 microbatch 的矩阵计算量、全局训练步 FLOPs 和每卡主要张量峰值。使用同一版本的 `torchtitan-npu` 与 `torchtitan-simulator`。两种入口都输出同一种[逐层结构](../torchtitan_simulator/static_features/structure.py)，共用注意力、FFN、残差、训练步和显存计算规则。分析不执行模型前向、反向或算子抓图。

默认 `source="auto"` 优先读取下表中的轻量声明。V4.1 文本模型与 `deepseek_v4_pro_20t` 通过 Meta 获取结构。传入 `source="config"` 只读取轻量声明，不导入 Torch，缺少声明时会报错。传入 `source="meta"` 可对下表所有预设使用[原生模型遍历](../torchtitan_simulator/static_features/extractor.py)。此时需要可加载训练仓依赖的 CPU 环境，可在启动 Python 前设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`。

Meta 路径复用 `prepare_config` 应用训练预设、`model_overrides` 和原生模块替换，再调用模型配置的 `build()`。遍历 `named_modules()`、`named_parameters()` 和 `named_buffers()`，保留参数名、形状、投影类型、TP 切分轴和精度策略。Meta 路径读取模块的 `state_shardings`、V4 的原生 FP32 覆写、路由分数派发开关和损失分块数。轻量声明路径按支持的几何展开同一份参数清单。窗口、稀疏选择、共享关系和每 token 激活的专家数取自对应层的训练配置。矩阵元素数乘以实际消费的行数，再乘 2 得到 FLOPs。未归类矩阵、权重绑定和未支持的布局会报错。

| 模型 | 训练预设 | 逐层结构来源 |
| --- | --- | --- |
| DeepSeek V4 | `deepseek_v4_smoketest`、`deepseek_v4_flash`、`deepseek_v4_pro` | [压缩率、窗口、mHC 与专家几何](../../../torchtitan_npu/models/deepseek_v4/geometry.json) |
| DeepSeek V4 扩展预设 | `deepseek_v4_pro_20t` | [训练预设工厂](../torchtitan_simulator/presets.py)，使用 Meta |
| DeepSeek V4.1 文本 | `deepseek_v4_1_debugmodel_text`、`deepseek_v4_1_flash_text` | [训练模型](../../../torchtitan_npu/models/deepseek_v4_1/model.py)，使用 Meta |
| DeepSeek V3.2 | `deepseek_v3_2_smoke`、`deepseek_v3_2_full` | [原生 DSA 几何和路由分组](../../../torchtitan_npu/models/deepseek_v3_2/geometry.py) |
| GLM-5.2 | `glm5_2_smoke`、`glm5_2_full` | 同一份 DSA 声明中的 `index_share_pattern` 决定哪些层生成索引 |

```python
from torchtitan_simulator.static_analysis import analyze

report = analyze({
    "config": "deepseek_v4_pro", "world_size": 64,
    "data_parallel_replicate_degree": 4, "data_parallel_shard_degree": 16,
    "expert_parallel_degree": 16, "global_batch_size": 64, "local_batch_size": 1,
    "seq_len": 4224, "activation_checkpoint_mode": "selective",
})

for preset in ("deepseek_v3_2_full", "glm5_2_full"):
    result = analyze({"config": preset, "seq_len": 4096, "local_batch_size": 1})
    print(preset, result["layers_by_feature"], result["memory"]["parameters_global"])
```

使用 `describe` 可以查看每一层的 KV 和索引来源。层号从 0 开始。下面的示例中，第 27 层继续读取第 20 层的 KV，并使用第 24 层重新打分得到的索引。

```python
from torchtitan_simulator.static_analysis import analyze, describe

task = {"config": "deepseek_v4_1_flash_text", "seq_len": 32768}
info = describe(task).layers[27].attention
assert (info.kv_source, info.index_source) == (20, 24)
result = analyze(task, source="meta")
print(result["layers_by_feature"], result["memory"]["host_parameters_global"])
```

DeepSeek V3.2 全量预设有 61 个索引器，参数量为 671,877,929,216。GLM-5.2 全量预设的 78 层中，21 层生成索引，57 层沿用前一生成层的索引，参数量为 743,377,000,704。两者都从前 3 层稠密 FFN 切换到 MoE。可用 `model_overrides` 修改几何。GLM-5.2 仅覆写 `n_layers` 时使用原生规则重建共享模式。显式传入的模式长度须与层数一致，首项须为 1。

### 计算量与索引复用

按等长、每条样本一个因果文档计算，位置从 1 起。一次乘加计 2 FLOPs。每卡一份 microbatch 的前向分项见 `compute.forward_components_per_rank_microbatch`。位置对数在展开注意力头之前统计。

- V4 每个位置可见含自身在内的滑窗，HCA 另读 `floor(t/128)` 个压缩槽，CSA 另读 `min(index_topk, floor(t/4))` 个。只在 CSA 层计算索引候选打分。V4 索引器的输入已断开梯度，查询、头权重和索引压缩器只计权重梯度。主压缩器仍计算输入梯度。反向索引打分只按选中位置计算。
- V4.1 文本模型有 2 层纯滑窗，另有 38 层同时使用滑窗和共享 KV。压缩率 2 表示每两个 token 生成一行，序列长度须是 2 的倍数。压缩率 1 仍读取共享 KV。4 个 Full 层生成 KV、投影索引键并打分，4 个 Reindex 层复用 KV 和索引键重新打分，30 个 Reuse 层沿用上一份选择。索引键投影按生成的行数计，查询和头权重投影按 token 数计。索引器输入断开梯度，反向计投影权重梯度及选中位置的 Q/K 梯度。
- V4.1 默认的 [AscInnerIndexer](../../../torchtitan_npu/override/deepseek_v4_1/lightning_indexer/ascendc.py) 忽略候选池掩码。主结果按各生成层全部因果可见位置计分。`indexer_per_rank_microbatch.recipe_candidate_pairs_before_heads` 和 `recipe_indexer_score_flops` 另列原生 `attention_flops_for_documents` 对 Reindex 应用候选上限后的值。Flash 的上限是 16,384，Debug 的上限是 32。两种口径不能相加。
- DSA 每层在 `min(t, index_topk)` 个位置上计算稀疏注意力。吸收投影后，QK 宽度为 `kv_lora_rank + qk_rope_head_dim`，PV 宽度为 `kv_lora_rank`。共享层仍执行 MLA 投影、吸收投影及注意力。仅生成索引的层投影索引器、扫描全部因果候选并计算辅助损失。索引器输入已断开梯度，因此其投影只计权重梯度。融合 KL 反向按选中位置的教师与学生打分和学生 Q/K 梯度估算。
- `compute.step_per_rank_range` 为有效矩阵 FLOPs，含显式重算。`compute.execution_matrix_step_per_rank_range` 另计每层反向重建一次 QK 和前向、反向及重算时的固定 Hadamard 旋转。对应全局值分别为 `step_global_range` 和 `execution_matrix_step_global_range`。两个总量分开使用。选中位置的 Q/K 梯度已计入有效量。
- `vector_operations` 单列主要向量操作估计。每个元素前向和反向分别按 RMSNorm 4/8、Softmax 5/4、RoPE 3/3、SwiGLU 5/8 次标量操作计算，特殊函数按一次操作计。只覆盖残差和注意力主路径的归一化、注意力打分归一化、主 Q/K 及输出旋转和 FFN 门控。未覆盖全部逐元素操作、Sinkhorn、优化器或底层指令。
- 全量重算计入主干层前向一次，选择性重算列出从不重算到整层重算的区间。全局训练步按各卡的执行量和梯度累积次数汇总。

### 每卡显存与适用范围

`memory.peak_bytes_per_rank` 取前向、反向与优化器阶段的主要张量估算最大值，单位为字节。计入常驻权重、AdamW 的两个 FP32 状态、梯度、保存激活和当前层的主要工作张量。GLM 复用的索引表按同一份存储计量。DSA 按固定 Top-K 宽度分配索引槽，损失分块数取 8 与序列长度的最大公约数。V4 与 V4.1 的融合索引器均按固定 Top-K 宽度保存索引与得分。选择性重算区间比较两种保留策略。

[显存估算](../torchtitan_simulator/static_features/memory.py)按层记录前向、FFN 反向、注意力反向、梯度分片和优化器等阶段的同时存量。反向逐层释放激活，计入 FFN 权重梯度、门控梯度、注意力梯度及 FP32 累加、预取下一组权重、归约和类型转换缓冲。工作区和预取时序采用静态近似，未覆盖分配器碎片、内核私有暂存或额外异步重叠。`peak_operation` 和 `peak_layer` 定位峰值，层号从 0 开始。`peak_components_bytes` 之和等于峰值。`peak_bytes_by_feature` 是各阶段独立峰值，不能相加。

V4.1 按固定 Top-K 分配 int32 索引和 FP32 得分。跨层共享的选择和 KV 在生成层保留一次。mHC 的两个投影保留 FP32 输入，已与层边界共用的存储只计一次。Engram 的门控投影计入矩阵量。`parameters_global` 含主机表，`device_parameters_global` 只含设备权重。未设置 `TORCHTITAN_ENGRAM_TABLE_ROWS` 时，Flash 文本预设的 748,495,620,208 个参数中，196,614,815,744 个在主机。训练配置要求每张表的物理行数能被 EP 度数整除。每个 EP 分片分别列出 `host_parameter_bytes_per_rank` 和 `host_sparse_adam_moments_bytes_per_rank`，不计入设备峰值。主机稀疏梯度不计入设备显存。

参数和梯度为 FP32，计算精度可选 BF16 或 FP32。量化、Muon、MTP、卸载和显式内核替换会报错。

### 分布式静态估算

通过 `world_size`、`logical_rank` 和各并行度指定布局。下例按 DeepSeek V4 Pro 的 512 卡配置查询最后一张卡。切换到 `deepseek_v3_2_full` 或 `glm5_2_full` 可沿用该布局。切换到 `deepseek_v4_1_flash_text` 需把 TP 设为 1。

```python
from torchtitan_simulator.static_analysis import analyze

job = {
    "config": "deepseek_v4_pro", "world_size": 512, "logical_rank": 511,
    "tensor_parallel_degree": 2, "context_parallel_degree": 2,
    "expert_parallel_degree": 32, "pipeline_parallel_degree": 1,
    "global_batch_size": 256, "local_batch_size": 1, "seq_len": 4096,
    "activation_checkpoint_mode": "full",
}
report = analyze(job)
assert report["parallelism"]["dp"] == 128
assert report["gradient_accumulation"] == 2
comm = report["communication"]
assert comm["step_send_bytes_global_range"] == comm["step_receive_bytes_global_range"]
print(report["compute"]["step_max_rank_range"], comm["by_operation"])
```

[布局解析](../torchtitan_simulator/static_features/parallel.py)按 `PP × DP replicate × DP shard × CP × TP` 分解总卡数。DP 为副本数与分片数的乘积。全局 batch 等于单卡 microbatch 大小乘 DP 再乘梯度累积次数。默认保留每卡一份 microbatch。EP 复用已有的卡，不再放大全局 batch。

| 并行方式 | 单卡计算与存储 | 每步跨卡传输 |
| --- | --- | --- |
| DP、FSDP | 固定全局 batch 时，均衡数据并行把样本分到各卡。普通权重在 `DP shard × CP` 内分片 | AllGather 计算权重，ReduceScatter 梯度，副本之间 AllReduce 梯度分片 |
| TP | 按本地头数、FFN 宽度、词表分片计。低秩 Q 和共享 KV 投影保留副本。DSA 的索引 Q 按头投影后收齐打分 | 序列并行边界的 AllGather、ReduceScatter 及复制参数梯度 AllReduce。DSA 索引 Q 收集后各卡独立打分，反向按本地切片处理 |
| CP | 取连续查询区间，用两个因果前缀之差计算可见位置。V4 的 4 倍压缩额外投影上一片的 4 行 | DSA 每层收集潜在 KV，索引键仅在生成层收集。V4 系列交换窗口、收集压缩键。V4.1 复用层不重复收集 |
| EP | 按均衡路由分配有效 token。EP 大于 1 时专家分片组大小为 `DP shard × CP × TP / EP` | 计派发、合并及反向 AllToAll。Engram 计行号、查表结果、梯度和副本间稀疏梯度同步，默认按无重复行号估算，也可设置不同 ID 的比例 |
| PP | 连续均分解码层，余层从首段依次分配。首段持有词嵌入，末段持有输出头。每段保留至多 `min(GA, PP - 段号)` 份激活 | 相邻段传递隐藏状态和梯度。若切开共享组，还需传递存活的 KV、索引键、选择和得分。V4.1 还传递混合系数。整型索引无梯度 |

PP 大于 1 时仅做静态分段，按一次非交错 1F1B 调度包含 GA 个 microbatch 估算。梯度在调度结束时同步，期间按未分片的 FP32 梯度预算。普通单段训练按每次反向同步。V4 的 `always` 策略按每次前向、反向分别收集权重。其余预设的 `default` 策略在单段时保留最后的归一化与输出头，多段时按整段保留权重。分块损失在最后一块后释放共享的归一化和输出头权重，后续归一化反向的额外收集单列在 `fsdp.head_regather`。重算复用反向收集的权重。选择性重算的两个端点取不重算和整层重算。静态分段不启用原生流水线执行、虚拟流水段或平台回放。V4.1 原生入口要求 TP 和 PP 均为 1。

[通信计算](../torchtitan_simulator/static_features/communication.py)按逻辑载荷计字节。组大小为 N，完整张量为 V 字节，环形 AllGather 或 ReduceScatter 每卡发送 `V × (N−1) / N`，AllReduce 为两倍。均衡 AllToAll 用发送缓冲区大小扣除发给本卡的部分。[权重分片](../torchtitan_simulator/static_features/weights.py)先按 TP 或 EP 拆分，再逐张量补齐 FSDP 切分轴。专家数量不足时，按训练策略改切第 1 维。收集使用各参数计算精度，梯度归约使用 `mixed_precision_reduce`。`communication.fsdp_groups` 给出补齐前后元素数及每次收集额外的 FP32 字节。EP 计入专家 token 数交换，启用路由分数派发时计入分数和梯度。忽略协议头、主机与设备之间的搬运和通信重叠。

V4.1 的真实 Engram 行号依赖输入数据。可调用 `analyze(training, engram_unique_fraction=0.5)` 假设每层有一半不同的行号。比例范围为 (0, 1]，默认取 1，并按表容量封顶。`communication.engram_send_bytes_per_rank_bounds` 在均衡路由假设下，分别按每层一个不同行号和所有行号不同估算单步发送范围。它包括查表、稀疏梯度和副本同步，已选比例的通信量计入总量。

[结果汇总](../torchtitan_simulator/static_features/report.py)保留完整模型的参数总数、特性层数和压缩率分布，带 `per_rank` 的字段取 `logical_rank`。区间两个端点相等时表示单个估值。

- `parallelism.rank_groups` 按流水段和 CP 位置列出代表卡。层号区间左闭右开。均衡假设下，每组代表 `DP × TP` 张卡。
- `compute.step_global_range` 汇总实际分配的矩阵工作量，含 TP 重复计算和 CP 边界重复投影。`step_mean_rank_range` 与 `step_max_rank_range` 分别给出平均卡与最重卡，`step_max_rank` 标识上界对应的首个代表卡。
- `communication.by_operation` 按通信组和操作列出收发。`step_send_bytes_global_range` 汇总所有卡的发送量。全局接收量用来校验，二者不能相加。
- `memory.max_peak_bytes_range` 取各卡估算峰值的最大值。`memory_access.step_bytes_per_rank_range` 估算整步主要张量读写，包括每次前反向各读一遍工作权重、重算的层权重、保存激活的写入和读回、梯度写入、AdamW 参数与两个状态的读写以及梯度读取。未模拟缓存和内核中间搬运。

可用[分布式公式测试](../tests/test_static_parallel.py)核对小模型的手算字节数和四个完整预设的全局汇总。
