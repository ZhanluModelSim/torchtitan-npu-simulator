# TorchTitan simulator

独立训练负载发生器：在 Meta 上复用原生模型、并行化、loss 和 optimizer，返回算子图、通信与控制依赖，以及静态显存预算。当前接入 DeepSeek-V3.2、DeepSeek-V4、DeepSeek-V4.1、GLM-5.2、Kimi K3／K3.1、Qwen3-32B（dense）、Qwen3.5、Multi-Head-MoE（BSA）、system3、Omni100T v3 Tiny、Omni100T DSA、Omni20T Tiny 与 ETD100T；性能预测、硬件配置及 DES 归下游平台。本包仅在显式调用时激活，不修改上游安装源码，生产主包不依赖 simulator。

关于激活逐实例保留、卸载、重算以及 FSDP 和 AdamW 分组选项，见[严格实例策略与实测证据](docs/activation-offload-design.md#严格实例策略与实测证据)。

## 从哪里开始

| 目标 | 阅读入口 |
| --- | --- |
| 理解整体执行链、职责和设计取舍 | [整体方案](docs/architecture.md) |
| **从零接入新模型、复用组件并完成验收** | **[新模型接入流程](docs/model-integration.md)** → [常见问题](docs/model-integration-pitfalls.md) |
| 开发、环境核对与测试选择 | [开发导航](docs/developer-guide.md) |
| Python／CLI 调用、草稿字段查询、批次预检与返回对象 | [同进程接入](docs/upstream-integration.md) |
| 判断当前配置是否在支持范围 | [能力矩阵](docs/capability-matrix.md) |
| DeepSeek-V3.2 稀疏注意力、全量几何与验证命令 | [DeepSeek-V3.2 接入说明](docs/deepseek-v3-2.md) |
| GLM-5.2 索引共享、全量训练配置与验证命令 | [GLM-5.2 接入说明](docs/glm-5.2.md) |
| Qwen3-32B dense 的路线决策、验证边界与未覆盖范围 | [Qwen3 接入说明](docs/qwen3-integration.md) |
| Kimi K3.1 的 DSA、模型入口与参考实现边界 | [Kimi K3.1 接入说明](docs/kimi-k3-1.md) |

新模型接入不能只修改 preset 或模型名白名单。应先核对配置树、runner 接口、并行和 loss 契约，再逐阶段验证；不要从历史测试数量推断新模型已支持。

## 安装与最小运行

先按[软件安装](../../docs/user-guides/installation.md)准备 A5 训练依赖和本仓主包。使用 MXFP8 时还需安装仓内 `experiments/torchao-npu`。独立 sidecar 的依赖声明不能代替完整训练软件栈。加载实际环境的 CANN 设置文件，并在导入 torch 前关闭设备自动加载：

```bash
# 工作目录：experiments/simulator；CANN_ENV_FILE 指向实际存在的文件。
source "$CANN_ENV_FILE"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m pip install --no-deps --no-build-isolation -e .
python -m torchtitan_simulator --config deepseek_v4_smoketest
```

默认执行完整负载捕获但不写文件；CLI 用户若需查看显存文件，显式启用：

```bash
python -m torchtitan_simulator --config kimi_k3_smoketest \
  --training.seq-len 16 --simulation.output-formats mem \
  --simulation.output-dir ./kimi-memory
```

Omni100T v3 Tiny 和 Omni20T Tiny 均支持 FP32、单微批文本训练捕获。序列长度 33 跨过 Tiny 的 24 token 阈值，触发全局注意力的压缩块选择。

```bash
python -m torchtitan_simulator --config omni100t_v3_tiny --training.seq-len 33
python -m torchtitan_simulator --config omni20t_tiny --training.seq-len 33
```

Omni20T Tiny 也支持纯 FSDP。以下命令捕获 8 个逻辑 rank 中的 rank 0，并导出 AdamW 状态卸载的显存预算。卸载不搬移模型权重或激活。这不是 Omni20T 全尺寸配置。

```bash
python -m torchtitan_simulator --config omni20t_tiny --training.seq-len 8 \
  --simulation.world-size 8 --parallelism.data-parallel-shard-degree 8 \
  --simulation.memory-offload-optimizer-states --simulation.output-formats mem \
  --simulation.output-dir ./omni20t-tiny-fsdp
```

2030 版 Omni100T 使用独立配置，旧版 Omni100T v3 和 Omni20T 配置不变。新配置默认静态深度，A8 ModelB 负载配比版使用 SWA 48K、DSA Top-8192 和 45% 专家平均通道。DSA 在 KV 共享组内复用 token 选择，检索层不执行 FFN。支持单 rank FP32 文本训练捕获，也可用 FSDP 和 EP 捕获一个逻辑 rank 的训练图。

```bash
# Tiny 捕获，序列长度超过 Tiny 的 DSA top-k 阈值
python -m torchtitan_simulator --config omni100t_dsa_tiny --training.seq-len 8
# 仅构建 192 层参考几何，不执行前反向或优化器
python -m torchtitan_simulator --config omni100t_dsa --training.seq-len 8 --build-only
```

### Omni100T DSA 分布式 Meta 捕获

下面两条命令分别捕获 Tiny 和 192 层参考配置的 rank 0。每个 rank 输入一个微批，TP、CP、PP 和 DP replicate 均为 1。EP 必须大于 1，同时整除专家数和 world size。

```bash
python -m torchtitan_simulator --config omni100t_dsa_tiny --training.seq-len 8 \
  --simulation.world-size 8 --parallelism.data-parallel-shard-degree 8 \
  --parallelism.expert-parallel-degree 2
python -m torchtitan_simulator --config omni100t_dsa --training.seq-len 2048 \
  --simulation.world-size 12288 --parallelism.data-parallel-shard-degree 12288 \
  --parallelism.expert-parallel-degree 128
```

普通参数在完整 DP 组内分片。专家权重按连续专家划分，每个 owner 把专家矩阵按行展开，交给同一 EP 位置的 FSDP 组分片。第二个示例每个 owner 负责 16 个专家，专家分片组有 96 个 rank。FSDP 聚齐后才恢复本地三维矩阵。上面两个配置保留原始稠密记忆表，按层聚齐。即使常驻分片很小，整表和稠密梯度仍可能超过单卡容量。

Omni100T DSA 多卡 Meta 捕获（EP > 1）可用 `--simulation.omni-absorb-router-scores` 或 `SimulationConfig(omni_absorb_router_scores=True)`。默认在 Combine 时加权。开启后，FP32 路由分数随 Dispatch 单独交换，经过与 token 相同的专家重排，在通道掩码后、Down 投影前相乘。Combine 只求和。反向增加分数梯度交换，省去为计算路由梯度保存完整专家输出的开销。BF16 舍入位置会变化。普通和融合 EP 都支持此选项。

在 Omni100T DSA 的 Meta 捕获中，追加 `--simulation.enable-omni-fusion` 可将 Fast Weights 的整块递推捕获为一对虚拟前反向算子。投影、K 归一化和更新门保留在图中。每层从空状态开始，序列长度需为 `fw_chunk` 的整数倍（参考配置 64，Tiny 为 4）。有历史状态、尾块不完整或只读时保留原始计算。详见[张量语义](docs/custom-tensor-semantics.md#已覆盖边界)。

要模拟主机驻留的记忆表，可选择 `omni100t_dsa_tiny_host` 或 `omni100t_dsa_host`。以下示例同时启用保存激活和普通优化器状态的卸载。两项开关不影响记忆表本身的分片和驻留。

```bash
python -m torchtitan_simulator --config omni100t_dsa_host --training.seq-len 2048 \
  --simulation.world-size 16384 --parallelism.data-parallel-shard-degree 16384 \
  --parallelism.expert-parallel-degree 128 --simulation.memory-offload-ac-saved-tensors \
  --simulation.memory-offload-optimizer-states
```

Fast Weights 虚拟融合与 Engram 预取可以独立配置。在上面的训练命令中追加以下参数，可让同层 Attention 与查表分流执行，同时融合 Fast Weights 递推。将 `npu` 改为 `host` 可保留主机驻留和预取。显式指定驻留位置后，普通 DSA 和带 `_host` 后缀的配置都使用分片表。省略驻留选项时沿用原配置，稠密表不支持预取。

```text
--simulation.enable-omni-fusion --simulation.enable-omni-engram-prefetch --simulation.omni-engram-residency npu
```

主机方案保留 Omni 的哈希、掩码、门控及 fast weights，查表使用全局行号。普通 FSDP 跳过表权重。每行仅有一个 owner，先在 EP 组内路由，再沿专家 FSDP 维度路由。主机表使用 SparseAdam 更新命中行，其余参数沿用 AdamW。此时表的优化器语义和参数名发生变化，不能按稠密 AdamW 的更新轨迹或检查点直接续训。CPU 单进程支持数值对照。分布式路径仅支持 Meta 捕获，假设请求均衡且不去重，详见[行路由与传输](docs/capture-runtime.md#omni100t-主机记忆表)。下游需支持训练 Engram 的双向传输并配置主机链路。

动态阈值控制器保留原计算。分布式 Meta 按平均激活数轮转分配专家，沿用[EP 交换](docs/ep-single-transport.md)的全组 split 规则。每条派发行携带一个通道组数，返回时只传专家输出。普通参数和专家存储均为 FP32，专家 gate、up、down 使用 BF16 全宽 GMM，激活按每条路由的通道前缀掩码处理。该方案包含未激活通道的矩阵计算。均衡路由仅供模拟，无法反映数据相关的专家倾斜。序列很短时各 rank 从相同的首个专家开始分配，可能造成空收包。捕获成功仅表示生成了训练负载，实际性能和可部署性还需要下游验证。

### ETD100T A8 ModelC

ETD100T 是 A8 ModelC 的训练负载接入：Encoder/Think/Decoder 按 8/80/8 组织，每段内部 4 层 macro-block 保持 3 KDA + 1 DSA。Think 80 层权重在 1/2/3 Loop 间共享，Think 内按 token 容量 50% 做 MoD，4 个注入点共享同一 Engram 大表，三段使用同形 4096/Top-18/2 独立共享专家 MoE。词嵌入与 LM head 按 A8 参考绑定；模型同时包含六模态类型嵌入与轻量投影，当前捕获入口默认文本路径。

```bash
python -m torchtitan_simulator --config etd100t_debugmodel --training.seq-len 8
python -m torchtitan_simulator --config etd100t_full --training.seq-len 8 --build-only
```

debug preset 支持 Meta F/B/O 结构捕获；full preset 当前用于几何与参数核算。KDA/DSA 保留 A8 参考边界，尚未接入真实 NPU fused kernel；真实多模态端到端捕获、AC、分布式捕获、checkpoint 适配和量化未覆盖。

ETD100T 与 Omni100T DSA 支持模拟器原生 MXFP8 训练量化（`--extension.quantization.enable-quantized-training`，recipe 默认 `all_mxfp8`）。该路径在 Meta 初始化后包装 FP32 master 权重，用 E4M3 code 与 E8M0 scale 捕获线性/grouped GEMM；router、LM head 与 Engram 表保持高精度，暂不启用 FSDP 预量化或 EP 通信量化。

DeepSeek V4、V4.1 文本模型、V3.2 和 GLM-5.2 支持从原生训练配置估算有效及执行矩阵 FLOPs、主要向量操作、各卡峰值显存组成和分项跨卡通信量。静态分析可在 Meta 设备上遍历模型结构，全程无需执行训练步或抓图。使用方式见[无图静态分析](docs/steady-state-memory.md#无图静态分析)。

推荐 shell 入口为 `python -m torchtitan_simulator`。`--build-only` 仅构建模型，不能替代 F/B/O、梯度、通信或内存验收。Python 调用示例见[同进程接入](docs/upstream-integration.md)。

运行时会在安装临时 patch 前检查所用 FSDP 私有调用边界；独立诊断及软件栈记录方法见[开发导航](docs/developer-guide.md#先核对环境)。该检查不替代真实负载捕获验证。

模型 preset 与虚拟融合边界：Qwen3.5 文本捕获（`qwen3_5_debugmodel`／`qwen3_5_debugmodel_moe`）见 [Qwen3.5 接入](docs/qwen3-5-integration.md)；DeepSeek-V4.1 文本捕获（`deepseek_v4_1_debugmodel_text`／`deepseek_v4_1_flash_text`，默认 A5 融合算子栈、Host Engram EP 查表分解与 Muon 混合优化器）见 [模型接入工作流](docs/model-integration.md)与能力矩阵。

DeepSeek-V4、DeepSeek-V3.2、GLM-5.2 及 DeepSeek-V4.1 的 Flash／debugmodel 文本 preset 提供类型化几何覆盖。各模型支持的字段、预检规则和示例见[模型几何配置](docs/upstream-integration.md#模型几何与-selective-ac)。

## 主要边界

- 单进程承载一个 logical rank，使用逻辑 world；PP 必须为 1，不用 torchrun worker 数替代逻辑设备数。
- 默认同模型／optimizer 执行一次实际 GA 的无捕获结构预热，再捕获一个 microbatch 的 F/B 与一次 O。平台负责按 GA 组织阶段，见[稳态捕获](docs/steady-state-capture.md)。
- DeepSeek-V4 与 DeepSeek-V4.1 均可用 `--optimizer.name Muon` 选择原生 DistMuon＋AdamW（V4.1 保留 host Engram 的 SparseAdam 分组）；保留内部计算、all-to-all 和预取依赖；支持常驻缓冲统计和整段聚合状态卸载，范围与限制见 [Muon 捕获](docs/muon.md)。
- Qwen3-32B（dense）attention 走真实 `npu_fusion_attention_v3` 融合算子并经 Meta 桥接 autograd；并行（FSDP/HSDP/DDP/TP×AC）、双卸载与 CPU 数值参考已验证，量化与真机数值边界见 [Qwen3 接入说明](docs/qwen3-integration.md)。
- 量化训练下可显式开启 [FSDP FP8 通信](docs/capture-runtime.md#fsdp-通信视图)。`enable_fsdp_allgather_fp8` 同时控制 AllGather 和 ReduceScatter，默认关闭。
- 返回图保持 FSDP 通信视图，完整源图在 `captured_workload`；显存依据完整原始事件，不依据裁剪图。数据、alias/mutation、stream/event 依赖均保留，零耗时等待也不能删除。
- 默认通过 Python 对象交付；仅显式 `mem` 导出显存汇总和诊断文件。无图折叠或强制图文件中转。
- 激活和优化器卸载是独立开关，训练仓生成传输节点／依赖并修正静态显存，平台计算传输时间；不执行真实主机 copy。
- 完整捕获当前要求 FP32 原始参数，可用 BF16 mixed precision；MXFP8 另需配套 `torchao_npu` 并显式启用 `all_mxfp8`。参数存储 dtype 投影不改变实际计算精度。
- Meta 捕获与逻辑活跃 storage 预算不证明真实设备数值、HCCL 耗时或 allocator 峰值；当前限制和测试入口以能力矩阵为准。

## 专题

[捕获契约](docs/capture-runtime.md) · [并发通信域](docs/capture-runtime.md#并发通信域) · [张量角色与轴](docs/custom-tensor-semantics.md) · [流控制](docs/stream-control-dependencies.md) · [静态显存](docs/steady-state-memory.md) · [激活卸载](docs/activation-offload-design.md) · [优化器卸载](docs/optimizer-offload.md)

开发验证按 [开发导航](docs/developer-guide.md) 选择组件、真实模型和交付检查。历史迁移、自审及冻结运行数字由 Git 历史保留，当前文档不再以 S0–S5 阶段组织，也不把旧环境日志当作当前验收证明。
