# 当前能力与验证入口

本表描述当前标准 `simulate()` 路径及对应回归入口，不将历史全规模验收、主包设备能力或低层结构单测视为所有组合均已支持。首次使用先读[整体方案](architecture.md)；新增模型按[模型接入工作流](model-integration.md)提供新的证据。

## 模型与训练配置

| 能力 | 当前范围和边界 | 实现／验证入口 |
| --- | --- | --- |
| A8 100T Model A | Tiny 和 140 层文本训练。KDA 与稀疏 DSA、可训练索引器及 KL、全宽 MoE、四处共用的 Engram。支持单 rank 与 FSDP＋EP 的 Meta 捕获、重计算及双卸载，支持按头 TP、Ulysses CP、平台 PP4 联合回放与 MXFP8 矩阵乘，无 MTP | [A8 说明](a8.md)、[捕获回归](../tests/test_a8_capture.py) |
| A8 20T ETD | Tiny 和 100 个物理层的文本训练。复用 ISA、GDN2、mHC 和跨层 KV，Think 共享权重执行两轮，逐层掩码保留一半 token 的更新。并行与卸载范围同 Model A，未接入多模态编码器 | [A8 说明](a8.md)、[CPU 回归](../../../tests/unit_tests/models/a8/test_training.py) |
| DeepSeek-V3.2 | 两层 smoke 和 61 层全量主干，原生 TND 稀疏注意力与索引器辅助损失，FP32 参数、默认 BF16 计算、AdamW。全量主干已验证 FSDP8＋EP8。CP 使用连续切分和文档 KV 前缀。支持可选 `all_mxfp8` 计算 | [接入说明](deepseek-v3-2.md)、[全量回归](../tests/test_dsv32_delivery.py)、[MXFP8](dsa-mxfp8.md) |
| GLM-5.2 | 7 层 smoke 和 78 层全量主干，原生 TND 稀疏注意力与跨层索引共享，FP32 参数、默认 BF16 主干计算、AdamW。CP 使用连续切分和文档 KV 前缀。每个 Full 层采用一次 DeepSeek-V3.2 式索引器辅助损失。可选单层 MTP 使用独立 Full 索引与交叉熵。要求 PP 为 1，支持可选 `all_mxfp8` 计算 | [接入说明](glm-5.2.md)、[捕获回归](../tests/test_glm5_2_capture.py)、[MXFP8](dsa-mxfp8.md) |
| DeepSeek-V4 | smoke、flash、pro、pro_20t 结构 preset；原生 attention/compressor/indexer loss/mHC/MoE/shared expert；MTP 0/1 有回归；CP=2 的 doc_chunk、EP/TP 组合和重算已验证，保留新版原生 CP 执行及全组交换事实，观察器辅助计算不进入设备图 | `config.py`、`presets.py`；[test_dsv4_capture.py](../tests/test_dsv4_capture.py)、[CP 事实测试](../tests/capture/test_cp_exchange_facts.py) |
| DeepSeek-V4 | smoke、flash、pro、pro_20t 结构 preset；原生 attention/compressor/indexer loss/mHC/MoE/shared expert；MTP 0/1 有回归；CP>1 暂未接入新版交换捕获，显式拒绝 | `config.py`、`presets.py`；[test_dsv4_capture.py](../tests/test_dsv4_capture.py) |
| Kimi K3 | 原生模型与 loss、MoE、共享组件；KDA/attention/SiTU 采用显式 Meta 虚拟融合；MXFP8 由仿真层选择 routed 与 shared experts 并使用原生 TorchAO-NPU converter；Muon 使用 DistMuon＋AdamW 混合 profile；不提供真实 KDA 硬件 kernel | `compat/kimi.py`；[test_kimi_capture.py](../tests/test_kimi_capture.py)、[test_kimi_parallel.py](../tests/test_kimi_parallel.py) |
| Kimi K3.1 Pro | 复用 K3，24 个 MLA 层增加冻结 DSA indexer；长序列 Meta 捕获采用选取／稀疏注意力正反向融合契约，普通设备保持 ATen 参考路径，短序列复用 dense 边界；不含索引器蒸馏、量化或融合 NPU 性能验证 | [接入说明](kimi-k3-1.md)、[test_kimi_k3_1_capture.py](../tests/test_kimi_k3_1_capture.py) |
| Qwen3-32B | dense：上游 torchtitan qwen3 几何（64 层、GQA 64:8、QK-norm、SwiGLU、不 tie 头）；attention 走真实融合算子 `npu_fusion_attention_v3`/`_grad_v3`（TND varlen，Meta 上由 [compat/attention.py](../torchtitan_simulator/compat/attention.py) 桥接 autograd）；`qwen3_32b_smoketest`（4 层切片）与 `qwen3_32b`（完整几何）有捕获回归；并行（FSDP/HSDP/DDP/TP×AC、首末与中间 rank）、双卸载与 CPU 数值参考已验证；contiguous CP=2 的 K/V 聚合、Q／输出头交换和双 rank full AC 已验证，仅限 `spmd_types`、TP=EP=1；量化与真机数值未覆盖 | `override/common/varlen_attention.py`、[test_qwen3_capture.py](../tests/test_qwen3_capture.py)、[test_qwen3_parallel.py](../tests/test_qwen3_parallel.py)、[test_qwen3_cp.py](../tests/test_qwen3_cp.py)、[test_qwen3_offload.py](../tests/test_qwen3_offload.py) |
| system3 | 参照 external_models/system3 参考实现移植：[ISA, GDN2 x 3] 递归块（loop 2x）、Flash KV 共享（kv/reuse/reindex）、参考口径 ISA indexer、LatentMoE（dispatcher+grouped GEMM 执行，owner 批准留档）、官方范式 Engram（host 表 + SparseAdam 稀疏更新，EP 下 all-to-all 派发 + backward 行交换 + EP 组 row-square 归约）、mHC Sinkhorn、多模态编码器端到端联合训练；ISA/GDN2/编码器 FA 走显式 Meta 虚拟融合（isa_indexer、isa_sparse_attention、gdn2_chunked 等），稀疏生命周期走 `system3_sim::sparse_adam_update` 虚拟算子 + 稠密梯度豁免/稀疏证据协议（`sparse_optimizer_validation`，命名随 checkpoint 分片后缀）；GDN2 key/value 状态维度独立（owner 批准偏差，参考存在同款潜在缺陷）、ISA 掩码先于 clamp（owner 批准偏差：无效键零权重、全 pad 行零输出，参考先填充后 clamp 会复活掩码键）；调试/完整/单元 preset（debugmodel_text/multimodal、full_text/multimodal、unit_text）；indexer 打分与参考逐位一致（CPU 探针）；成本覆盖不含编码器 FA 反向（opm 家族合约未接受原生 BSND stats 布局前为诚实 unknown）；SparseAdam host 更新在 opm 以显式零成本 host 边界族（`HostSparseAdamUpdate`，接受 `system3_sim`/`dsv41_sim`/`virt` 三种拼写）建模，与原始 miss（duration=0）行为等价 | `torchtitan_npu/models/system3/`、[test_system3_capture.py](../tests/test_system3_capture.py)、[test_system3_cost.py](../tests/test_system3_cost.py) |
| Qwen3.5 | 上游 TorchTitan 0.3.0 原生模型、MoE；GDN 与 FlexAttention 采用显式 Meta 虚拟融合；文本捕获（vision detach）、无 MTP；contiguous CP=2 的原生全序列／头片交换、A5 TND 前后向、reset AllGather 及双 rank full AC 已验证，host 仅替代 Meta 不可读的索引与 offsets 数据读取；Muon 使用 DistMuon＋AdamW 混合 profile；dense W4A8/W8A8 recipe 已暴露，MoE/视觉量化仍不接入 | `compat/qwen3_5.py`；[test_qwen3_5_capture.py](../tests/test_qwen3_5_capture.py)、[接入记录](qwen3-5-integration.md) |
| Omni100T v3 Tiny | 文本训练，单 rank、单微批、FP32、两级 MTP 和 AdamW。CPU 执行动态专家路由和硬停机，Meta 按两轮、均衡路由行数和配置的平均专家宽度生成算子形状。Meta 保留注意力、位置掩码及 fast-weight 三角求解的前反向算子。多卡、AC、量化及 NPU 数值未覆盖 | `models/omni100t/`；[test_omni100t_capture.py](../tests/test_omni100t_capture.py) |
| Omni100T DSA | A8 ModelB 2030 参考架构（2026-12 负载配比版：SWA 48K、DSA Top-8192、专家平均通道 45%）。Tiny 和 192 层支持静态深度文本训练捕获；DSA 使用原始 KV，每个共享组计算一次带因果约束的 token 选择，检索层不执行 FFN。保留嵌套通道 MoE、记忆与两级 MTP。开启 Omni 融合时支持[整块 Fast Weights 虚拟递推](../tests/test_omni_fast_weights.py)。单 rank 走 FP32。分布式 Meta 采用全分片 DP、EP 与 BF16 全宽掩码 GMM。可选[按行分片的记忆表](../tests/test_omni_host_engram.py)，使用 SparseAdam。Meta 支持主机或设备驻留、同层 Attention 查表预取。详见[分片与路由假设](../README.md#omni100t-dsa-分布式-meta-捕获)。支持模拟器原生 all_mxfp8 训练量化；FSDP 预量化、EP 通信量化、动态深度、TP、CP、PP、投机解码及多模态未覆盖 | [捕获测试](../tests/test_omni100t_capture.py)；[MXFP8 选择测试](../tests/test_a8_mxfp8.py)；[CPU 参考对照](../tests/test_omni_reference_parity.py) |
| ETD100T | A8 ModelC 参考结构：Encoder/Think/Decoder 8/80/8，KDA:DSA=3:1，Think 80 层权重跨 1/2/3 Loop 共享，Think 内 token-level Top-50% MoD，4 处共享 Engram 表，三段同形 4096/Top-18/2 独立共享专家 MoE。词嵌入与 LM head 绑定。模型包含六模态类型嵌入与轻量投影；当前捕获入口是文本路径，多模态特征/span 可在模型接口直接传入。debug 和 full preset 可构建；debug 支持 Meta F/B/O 结构捕获，CPU/Meta 结构测试不依赖 torch_npu。KDA/DSA 当前使用 A8 参考边界，未接入真实 NPU fused kernel；支持模拟器原生 all_mxfp8 训练量化；AC、分布式、真实多模态端到端捕获、checkpoint 适配、FSDP 预量化与 EP 通信量化未覆盖 | `models/etd100t/`；[CPU/Meta 测试](../tests/test_etd100t_model.py)；[捕获测试](../tests/test_etd100t_capture.py)；[MXFP8 选择测试](../tests/test_a8_mxfp8.py) |
| Omni20T Tiny | 单微批、未打包的等长 FP32 文本训练，包含两级 MTP 和 AdamW。支持单 rank 和纯 FSDP，可选模拟 AdamW 状态卸载。路由后的专家和通道组按实际 token 数分桶，以 FP32 batched GEMM 执行 gate、up 和 down，同桶不填充。Meta 使用均衡的专家和通道组分配，第二轮仅在参考指定的核心层执行 MoE。无内置全尺寸 preset，EP／TP／CP／PP、AC、量化及 NPU 数值未覆盖 | `models/omni100t/`；[训练捕获测试](../tests/test_omni100t_capture.py) |
| Multi-Head-MoE（BSA） | 主包 `torchtitan_npu/models/multi_head_moe`（外部 multi-head-moe 参考实现的修正移植：front-2/back-2 dense + 中间 per-head gate MoE + shared expert）；BSA 块稀疏注意力核心采用显式 Meta 虚拟融合（布尔门控与 eager 一致路由 None），**默认关，`--simulation.enable-bsa-fusion` 显式开启**，块池化/块打分/top-k mask 为原生 dispatch；debug / 2.5T / magi-extend-1t（含 head-parallel）preset（debug 完整捕获单卡、FSDP/HSDP、EP2 all-to-all、full/selective AC；1T preset 配置与参数/FLOPs 回归覆盖）；支持 Ulysses CP（`n_heads % cp == 0`）和 Muon；TP/MTP 拒绝；不提供真实 BSA 硬件 kernel；BSA 成本建模（2 族 roofline 与 DV120 硬件规格解析）在 opm-dev 仓 operator-performance-models 交付，不在本仓 | 主包 `models/multi_head_moe`、`compat/multi_head_moe.py`；[test_multi_head_moe_capture.py](../tests/test_multi_head_moe_capture.py) |
| Multi-Head-MoE 头并行（HP） | 同上模型的可选执行变体：flavor `debugmodel-head-parallel`／preset `multi_head_moe_debugmodel_head_parallel`（`Config.head_parallel`）按 MAGI-2 官方静态头 a2a 切换 `HeadParallelMultiHeadMoE`——每层两次定长 `all_to_all_single`（头所有权转置，不随 top-k 增长）、专家切片与 EP 相同、router 参数 replicated + 运行时按 rank 切片；捕获断言 16 次静态 a2a、无 token-count 交换；约束：`moe_heads` 必须被 ep 整除、token 均分（EP2 真机冒烟 loss 与默认 EP 档轨迹一致） | `models/multi_head_moe/head_parallel.py`；[test_multi_head_moe_capture.py](../tests/test_multi_head_moe_capture.py) |
| DeepSeek-V4.1 | 主包原生模型、MoE、mHC 与 host-offload Engram 表；默认启用对齐 A5 生产配方的融合算子栈（`rms_norm.asc`、`token_dispatcher.asc`、`rope.asc_partial`、`swiglu_group.asc`／`asc_shared_experts`、`mhc.asc_sinkhorn`（含 Meta autograd 与反向核桥）、`mhc.asc_hc_post`、`lightning_indexer.asc`（原生 Indexer 与辅助损失，按全局有效 token 设置步分母）与 `sparse_attn.asc`（按模型几何参数化并经 Meta 推导 AI_CPU metadata）），仅支持 `target_npu_device_type="a5"`；Engram 表支持无外部磁盘词表文件的 Meta 参数／缓冲初始化，查表保持 `HostEngramLookup` 正式 autograd 边界（EP=1 显式 H2D、EP>1 均衡 functional `all_to_all_single` 与完整 `collective_facts`），CPU 稀疏表豁免 dense 梯度契约并通过 `virt.sparse_adam_update` 交付 host 预算（`host_param_bytes`／`host_optimizer_state_bytes` 不计入设备预算）；支持原生 `AdamW`、`Muon`（`HostSparseOptimizersContainer` 组合 `SparseAdam`＋`DistMuon`＋`AdamW`，含优化器状态卸载）与 `all_mxfp8` 量化（仅 AdamW）；文本 `deepseek_v4_1_debugmodel_text` 与 `deepseek_v4_1_flash_text` 有捕获回归，CP=2 的 doc_chunk、full AC、非零 logical rank、cmp_k／idx_k 聚合及反向依赖已验证；multimodal flavor、MTP、TP>1 与 `all_block_fp8` 未接入 | `compat/deepseek_v4_1.py`、`compat/mhc.py`、`compat/cann_metadata.py`；[test_deepseek_v4_1_capture.py](../tests/test_deepseek_v4_1_capture.py) |
| Sys2Mot（VLA） | 主包原生模型；`build_attention_masks` 合成确定性多模态输入（3 视图图像 + state/action/t），联合 loss（flow MSE + 文本 CE + indexer aux）+ 离线蒸馏 seam（`distill_offline`：runner 提供确定性 teacher logits/hidden 输入，复算 KD/hidden 五项）；routed experts 走共享 dispatcher + grouped GEMM（bf16 归一化执行是登记的共享偏差）；**FSDP2+EP**（student 与 teacher 双树，ep=1 回落）和 Muon；三档几何：debugmodel（捕获契约测试）/ mid 8 层（真机对账口径）/ **student30b / student300b 全量 40 层**（mid 对比校验通过后的全量端到端预测；8 卡 e2e 皆 93674 节点 / 1 miss / 0 fail，30b 5.37 s/步、300b 29.21 s/步，后者需要 sim-platform 大图数值容差修复）；fp32 参数；TP／CP／MTP 拒绝 | `torchtitan_npu.models.sys2mot`；[test_sys2mot_capture.py](../tests/test_sys2mot_capture.py) |
| 原生配置与 override | `prepare_config()` 创建新配置，默认或显式 `override_imports`；`module.factory` 不绕过模型白名单或运行接口要求 | [test_config.py](../tests/test_config.py)、[test_model_overrides.py](../tests/test_model_overrides.py) |
| 模型几何覆盖 | 内置 DeepSeek-V4、DeepSeek-V3.2、GLM-5.2 支持各自的 `model_overrides` 字段。DeepSeek-V4.1 的 Flash／debugmodel 文本支持三个 MoE 字段。自定义工厂负责自己的原生配置树 | [接入接口](upstream-integration.md)、[DSA 覆盖](../tests/test_dsa_geometry_overrides.py)、[V4.1 MoE 覆盖](../tests/test_v41_moe_geometry.py) |
| 训练精度 | 当前完整 DSV4/DSV4.1/Kimi/Qwen3.5 捕获要求原始参数 FP32；计算参数 BF16/FP32，梯度归约默认 BF16（可通过 `--training.mixed-precision-reduce float32` 切回 FP32）；build-only 接受不等于完整捕获可用 | [test_precision.py](../tests/test_precision.py)、[test_kimi_capture.py](../tests/test_kimi_capture.py) |
| MXFP8 | 显式 `enable_quantized_training` 和原生 `all_mxfp8` recipe；需要配套 TorchAO-NPU，不能从 preset 名称推断；保留实际 code/scale 与原生参数选择 | [test_s4_mxfp8.py](../tests/test_s4_mxfp8.py)、[test_kimi_quantization.py](../tests/test_kimi_quantization.py) |
| AC 与 selective save-set | none/full/selective；选择项以 `selective_ac.py` 为准；未命中实际 comm cache 时 warning，不伪造命中 | [test_s3_native_lifetimes.py](../tests/test_s3_native_lifetimes.py)、[test_s4_mxfp8.py](../tests/test_s4_mxfp8.py) |
| GBS／GA 与稳态捕获 | 原生配置准备按有效 DP 和本地微批校验 GBS、推导 GA。预热复用该 GA，再捕获单 microbatch F/B 与一次 O；scheduler 不参与预热；GA 时间展开由下游处理 | [批次与草稿预检](upstream-integration.md#按草稿查询一个字段)、[结构预热](steady-state-capture.md) |
| Muon 混合优化器 | DeepSeek-V4、DeepSeek-V4.1、Kimi K3、Qwen3.5、Multi-Head-MoE、Sys2Mot、System3（各模型 DistMuon＋AdamW fallback；V4.1 保留 `HostSparseOptimizersContainer` 的 `SparseAdam` 组），TP=CP=PP=1；原生 DistMuon＋AdamW、DP/HSDP/EP、矩阵计算和双向 all-to-all；EP=1 支持三维专家权重在单个分片轴上的 Shard(1)→Shard(0) 转换；不执行真实 peer 计划哈希比较；拒绝量化、replica dedup、native swap/virtual；支持整段聚合状态卸载 | [Muon 捕获](muon.md)、[捕获测试](../tests/test_muon_capture.py)、[V4.1 捕获测试](../tests/test_deepseek_v4_1_capture.py)、[预取依赖测试](../tests/test_muon_dependencies.py) |

## 并行、捕获与交付

| 能力 | 当前范围和边界 | 实现／验证入口 |
| --- | --- | --- |
| DP/FSDP/HSDP、EP、TP/SP、CP | 按原生 parallelize 与合法 mesh 执行；单进程捕获一个 logical rank；各模型组合以对应测试为准，不代表全部并行度笛卡尔积 | `compat/distributed.py`；[test_dsv4_capture.py](../tests/test_dsv4_capture.py)、[test_kimi_parallel.py](../tests/test_kimi_parallel.py) |
| 原生通信与 autograd | functional/c10d/DTensor transport、实际 group/ranks、归约到 clip/update 的依赖；fake process group 不证明真实 HCCL 性能 | [test_native_collectives.py](../tests/capture/test_native_collectives.py)、[test_fsdp_group_capture.py](../tests/test_fsdp_group_capture.py) |
| 并发通信域 | 单逻辑 rank 捕获，按已验证的组身份交付只读全域矩阵。域间同步为假设，未知组保留诊断 | [交付契约](capture-runtime.md#并发通信域)、[实际 FSDP 组](../tests/test_fsdp_group_capture.py) |
| 通信语义事实 v2 | 记录 AG／RS／AR／A2A 的原生组、归约与缓冲关系，覆盖原地 AR 和 functional AR／AG／RS；保留 RS 的原生标量乘数。A2A 全组事实包括 EP 分流、System3／Sys2Mot／DeepSeek-V4.1 Engram 的去重前均衡请求矩阵与回包转置、Multi-Head-MoE 头并行的固定分块和对应反向交换。缺字段时标记 unresolved | [通信事实契约](capture-runtime.md#通信语义事实-v2)、[test_collective_facts.py](../tests/capture/test_collective_facts.py) |
| EP single exchange | DSV4/Kimi 共用原生 functional single 适配；count/data/score 顺序和异常恢复；均衡路由是声明假设 | [EP 交换说明](ep-single-transport.md)、[test_routing.py](../tests/test_routing.py) |
| 流与事件等待 | 同流前沿、event record 快照、wait_event/wait_stream、零耗时控制节点；无等待的流保持独立 | [流控制依赖](stream-control-dependencies.md)、[test_fsdp_stream_capture.py](../tests/test_fsdp_stream_capture.py) |
| FSDP FP8 通信 | 在量化训练下可选。DeepSeek-V4 的 Meta 回归覆盖普通及专家分片域、独立的 AllGather 数据与 Scale 以及 ReduceScatter 的预乘事实 | [回归](../tests/test_fsdp_group_capture.py)、[接入参数](upstream-integration.md) |
| FSDP 通信视图 | 保留涉及 FP8 张量的节点，默认隐藏其余 FSDP scope 非通信准备工作，保留通信/模型计算/控制依赖；源图保留作审计，内存不跟随过滤 | [捕获契约](capture-runtime.md#fsdp-通信视图)、[test_fsdp_communication_view.py](../tests/capture/test_fsdp_communication_view.py) |
| 原生参数与自定义语义 | 原生 schema 参数绑定、标量及 AdamW 列表身份；6 个 Kimi、5 个 MoE 包装、4 个 Qwen3.5 和 4 个 Multi-Head-MoE 虚拟融合 overload 的角色/轴声明 | [参数测试](../tests/capture/test_operator_arguments.py)、[自定义语义](custom-tensor-semantics.md)、[真实交付测试](../tests/test_custom_tensor_semantics_delivery.py) |
| 会话隔离 | 显式激活，正常／异常退出恢复；同进程串行捕获 | [test_runtime.py](../tests/test_runtime.py)、[test_patch_scope.py](../tests/test_patch_scope.py)、[test_chunked_loss_policy.py](../tests/test_chunked_loss_policy.py) |
| Python／文件交付 | 默认返回图与 MemoryPlan，不写文件；仅显式 mem 导出摘要／明细；无 JSON/HTML/DOT 图导出 | [test_memory_delivery.py](../tests/test_memory_delivery.py)、[接入接口](upstream-integration.md) |

## 静态显存与卸载

| 能力 | 当前范围和边界 | 实现／验证入口 |
| --- | --- | --- |
| storage 生命周期 | tensor/storage/generation 分开，alias/mutation、真实保存值、原生所有权；候选通知不替代释放确认 | [test_saved_tensor_identity.py](../tests/capture/test_saved_tensor_identity.py)、[test_storage_lifetime_capture.py](../tests/test_storage_lifetime_capture.py) |
| 无图静态分析 | DeepSeek V4、V4.1 文本模型、V3.2 和 GLM-5.2，支持 Meta 结构遍历、原生几何覆写、KV 与索引复用、主机表单列、逐参数分片与混合精度、有效和执行矩阵 FLOPs、主要向量操作、每卡峰值及组成、DP/FSDP、TP、CP、EP 和静态 PP 分段及通信量，V4.1 限 TP1 | [说明](steady-state-memory.md#无图静态分析)、[公式测试](../tests/test_static_analysis.py)、[原生结构对照](../tests/test_static_native_geometry.py) |
| FSDP full/shard 驻留 | 实际 AG staging、full allocation、wait/reshard/finalize 区间；不按 Python view 是否存活推断设备驻留 | [test_fsdp_residency.py](../tests/capture/test_fsdp_residency.py)、[内存测试](../tests/memory/) |
| 稳态状态预算 | 实际本地 optimizer state 去重；四个峰值、权重与状态独立大小；预热后初始状态与 Muon runtime 常驻工作缓冲均计入 | [稳态内存](steady-state-memory.md)、[test_optimizer_state.py](../tests/memory/test_optimizer_state.py) |
| 激活卸载 | 独立开关；逐层 payload、H2D/D2H/等待和派生静态驻留；head/层外值保留，晚 producer 保守处理；不执行真实 copy | [激活卸载](activation-offload-design.md)、[test_activation_transfers.py](../tests/capture/test_activation_transfers.py) |
| 优化器卸载 | AdamW 保留更新窗口；DSV4／DSV4.1 Muon 覆盖整个混合 optimizer step，H2D/D2H 与原生 DAG 并行；按本卡真实设备状态量传输（host Engram SparseAdam 状态留在主机预算），忽略状态 staging buffer；Muon 常驻工作缓冲保留 | [优化器卸载](optimizer-offload.md)、[test_optimizer_transfers.py](../tests/capture/test_optimizer_transfers.py)、[Muon 卸载测试](../tests/test_muon_offload.py) |
| shard dtype 投影 | `memory_parameter_storage_dtype` 只改常驻权重字节投影，不修改计算、梯度、状态和通信 dtype | [test_memory_delivery.py](../tests/test_memory_delivery.py)、[test_precision.py](../tests/test_precision.py) |

## 未支持或不由本仓证明的范围

- 标准训练入口默认 `target_npu_device_type="a5"`（通用支持 `a5` 与 `non_a5`，其中 DeepSeek-V4.1 因固定使用 A5 融合配方仅支持 `a5`；DeepSeek-V4 使用原生 `mhc_pre_sinkhorn` 及其反向，V4.1 `npu_mhc_sinkhorn` 桥接 Meta autograd），拒绝 PP 与 FP8 EP dispatch。
- 不支持宿主已有 process group、嵌套或同进程并发仿真；后续多任务应隔离 worker 生命周期。
- 当前静态显存不是完整 GA／PP 回放，也不包含 allocator cache/reserved、碎片或未建模 workspace。
- 不提供硬件算子成本、通信带宽、DES 或端到端性能；新算子捕获成功不表示已有 costmodel。
- Meta 和 CPU 测试不证明真实 NPU 数值、loss 收敛、HCCL 时延或真实 allocator 峰值。
- 自定义 Triton/TileLang/DeepEP 路径、额外优化器和未列出的模型需独立接入，不能按旧版本经验声称可用。

测试文件是复验入口，不是本次执行日志。代码或环境变化后按[开发指南](developer-guide.md)重跑对应范围，保留实际版本、配置、命令与结果；完整几何执行成本由调用者评估，不复用历史时间常数作为验收阈值。

<<<<<<< HEAD
## MotVLA v4

[MotVLA 训练捕获](motvla-integration.md)支持完整 patch、多模态联合训练的 tiny 配置，以及原生 30B／300B 学生几何。基础 preset 覆盖单 rank 和 FSDP。可选 grouped preset 复用 GroupedMatmul 和 TorchTitan EP，tiny 已验证 FSDP 4 rank、EP 2 的 Meta 全流程。完整蒸馏依赖额外 teacher checkpoint，真实 NPU 执行仍待验证。
=======
### Block Diffusion

`block_diffusion_debugmodel` and `block_diffusion_hybrid_10t` use the
downloaded 2030 Block 10T hybrid model. They capture its doubled clean/noisy
sequence, inverse-noise-weighted denoising loss, next-token loss, and three
attention layer kinds. FP32 master weights and router are required. The
training mixed precision controls the model compute dtype and, unless
explicitly set in the model config, retrieval K/V storage.

The simulator presets support FSDP2 and native expert all-to-all via the
partial-DTensor backend, balanced synthetic routing, and AdamW. TP, CP, PP,
MTP and quantized training are unavailable. The 128-layer preset preserves the
source 64 linear, 32 full and 32 block-indexed retrieval layers. At sequence
lengths below the local window plus one complete block, the two index
projections of each retrieval layer participate in the forward but have no
loss path. Capture records these exact optimizer-owned names separately
from parameters with gradients. Checkpoint and NPU training are unverified.
>>>>>>> origin/feat/npu-simulator

DeepSeek-V4 的无压缩 ratio 原生表示为 `0`。模型几何覆盖仍接受旧值 `1`，并将其转换为 `0`。
