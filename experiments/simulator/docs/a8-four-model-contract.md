# A8 四模型公共契约

统一分支 `sync/a8-four-models` 维护四个 A8 训练模型的公共边界。模型几何仍由各自配置决定，公共模块和虚拟算子名称保持固定，便于三个仓库独立升级后继续对齐。

| 模型 | 训练入口 | 公共模块 | 主要差异 |
| --- | --- | --- | --- |
| Model A | `a8_100t_model_a` | Omni `Linear`/SwiGLU、Kimi KDA、Kimi DSA、Omni Host Engram | 140 层，KDA/DSA 为 3:1，Top-22 MoE |
| Model B | `modelb_omni100t_dsa` | Omni DSA、Omni mHC、Omni Host Engram、Omni MoE | 直接复用已合入主干的 Omni 结构，增加 MXFP8 训练选项 |
| Model C | `etd100t_full` | ETD KDA/DSA、Omni Host Engram、TorchTitan MoE、MXFP8 选择 | 8/80/8 Encoder/Think/Decoder，Think 内 MoD 和共享 Engram |
| 20T ETD | `a8_20t_etd` | System3 ISA/GDN2、mHC、Engram 表、A8 MoE、MXFP8 选择 | 物理层复用，Think 阶段递归，规模缩小到 20T |

## 公共算子边界

- KDA 统一使用 `virt.chunk_kda.default` 和 `virt.chunk_kda_grad.default`。ETD100T 的捕获边界使用 `virt.etd_chunk_kda.default`，其 roofline 采用相同的 chunk delta-rule 数学族。
- DSA 统一使用 `virt.dsa_attention.default` 和 `virt.dsa_attention_grad.default`，索引选择与稀疏注意力之间的边界保持一致。
- MoE 的 routed/shared SwiGLU 走同一套 TorchAO-NPU MXFP8 选择规则。模型专有的路由宽度、Top-K 和专家数只存在于 geometry/config。
- Engram 表统一采用 host row ownership 和 SparseAdam 语义。设备驻留配置只影响行放置和传输，不改变查表输入、哈希顺序或梯度协议。
- FSDP、EP、TP、CP 以及 FP8 通信均由训练仓的捕获 runtime 记录。平台仓只透传配置，算子仓只根据声明的语义和张量形状计价。

## 跨仓验收

每个模型至少需要通过结构/Meta 捕获、算子语义解析和平台 activation residency 回归。真实 NPU fused kernel 尚未作为本地验收前置条件，虚拟边界的名称、输入输出形状和成本模型版本必须在三仓同步提交。
