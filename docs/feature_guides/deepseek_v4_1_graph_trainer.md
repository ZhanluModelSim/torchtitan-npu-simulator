# DeepSeek-V4.1 GraphTrainer 编译路径适配

GraphTrainer 将模型前向、loss 和反向捕获为联合 FX 图，使分片通信、激活重计算与 MoE 通信重叠能够在图内优化。本仓基于 TorchTitan v0.4.0，为 DeepSeek-V4.1（DSV4.1）的纯文本与单图多模态模型提供 GraphTrainer recipe。

## 启动训练

### 公共 launcher

安装配套依赖并准备 tokenizer 后，从仓库根目录启动 A3 八卡纯文本配置：

```bash
export ASCEND_SET_ENV_PATH=/path/to/cann/set_env.sh
export HF_ASSETS_PATH=/path/to/DeepSeekV41_tokenizer
export TORCHTITAN_DIR=/path/to/torchtitan
export PYTHONPATH="${TORCHTITAN_DIR}:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

MODULE=torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4_1 \
CONFIG=graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a3 \
bash scripts/run_train.sh
```

`ASCEND_SET_ENV_PATH` 用于指定 CANN 环境脚本，需导出给 launcher；未设置时优先查找 `/usr/local/Ascend/cann/set_env.sh`，再尝试其他标准安装路径。`HF_ASSETS_PATH` 用于 tokenizer 等模型资产，其压缩词表必须与 Host Engram 配置匹配；设置该路径本身不等于加载模型权重。

调试 recipe 位于 [tests/graph_trainer/deepseek_v4_1.py](../../torchtitan_npu_recipes/tests/graph_trainer/deepseek_v4_1.py)，共用同一个工厂：

| 配置函数 | 模态 | 默认量化训练 |
| --- | --- | --- |
| `graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a3` | 纯文本 | 关闭 |
| `graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a3_multimodal` | 单图多模态 | 关闭 |
| `graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a5` | 纯文本 | `all_block_fp8` |
| `graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a5_multimodal` | 单图多模态 | `all_block_fp8` |
| `graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a3_hmc_megamoe` | 纯文本 | 关闭 |
| `graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a3_multimodal_hmc_megamoe` | 单图多模态 | 关闭 |
| `graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a5_hmc_megamoe` | 纯文本 | 关闭 |
| `graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a5_multimodal_hmc_megamoe` | 单图多模态 | 关闭 |

A5 八卡普通配方默认使用 [CANN DeepEP](deepep.md)，可在 `_graph_example` 中设置 `dispatcher="asc"` 改用标准 All-to-All。普通配方默认关闭 EP overlap 和 Auto Overlap。

MegaMoE recipe 使用 BF16 专家计算，关闭 EP overlap，并将 `pass_pipeline` 设为 `mutation-functionalization`。安装方法和适用范围见 [MegaMoE 指南](hmc_megamoe.md)。

默认 8 卡、4K、40 步、FSDP8/EP8，A3 使用 40 层 / 16 experts，A5 使用 40 层 / 24 experts。`num_tokens_per_train_step=-1` 由框架推导 token budget，保持每步一个 microbatch。层数、步数和其他训练字段在 Python recipe 中修改，配置组织见 [recipe 指南](../../torchtitan_npu_recipes/README.md)。

多模态使用同一模块，更换 `CONFIG` 和数据目录：

```bash
DATASET=cc12m-test \
DATASET_PATH=tests/assets/cc12m_test \
PACKING_BUFFER_SIZE=0 \
MODULE=torchtitan_npu_recipes.tests.graph_trainer.deepseek_v4_1 \
CONFIG=graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a3_multimodal \
bash scripts/run_train.sh
```

### A5 上的 Full Inductor

将 `config.compile.inductor_compilation` 设为 `"full"`。默认优化路径要求 PP1、GA1、启用图优化和在线编译。请勿在同一进程中并发编译其他模型。
八卡固定路由示例沿用上方多模态命令，设置 `TORCHINDUCTOR_NPU_BACKEND=ascendc` 和 `CONFIG=graph_trainer_deepseek_v4_1_flash_8p_cpt_4k_a5_multimodal_ga1_full_inductor`。每个 rank 的每个 microbatch 仅支持一张单帧图片。

### 三种图执行模式

在返回配置前修改 `config.compile`：

| 场景 | `ep_overlap.enabled` | `pass_pipeline` |
| --- | --- | --- |
| 基础 GraphTrainer | `False` | `mutation-functionalization` |
| EP overlap | `True` | `mutation-functionalization` |
| Auto Overlap | `True` | `mutation-functionalization+npu_auto_overlap` |

三种模式保留相同的模型、Host Engram 和优化器配置。Auto Overlap 在正式训练前执行候选图校准，首步耗时包含抓图、校准及编译。

## 上游 GraphTrainer 能力

DSV4.1 复用上游图训练设施，而不是另建训练循环：

- **联合图捕获**：在 FakeTensor 模式下捕获前向、loss 与反向，反向计算显式进入 FX 图。
- **SimpleFSDP**：以可追踪的 DTensor 操作表达参数 AllGather 与梯度 ReduceScatter，集合通信参与 graph pass 调度。
- **图级激活重计算**：由 memory policy 决定激活保存和重算；本仓 DSV4.1 recipe 选择 `memory_policy="full"`。
- **EP overlap 与 pass pipeline**：通过 MoE chunk 边界标注识别通信和计算区域，本仓 Auto Overlap 在此基础上测量候选图并调整调度。

NPU recipe 显式设置 `disable_passes=["cudagraph_pass"]`，不启用上游 CUDA Graph capture。DSV4.1 的并行支持范围不等同于上游 GraphTrainer 的所有组合。

## DSV4.1 支持

图训练 recipe 复用 DSV4.1 的模型和优化器配置，接入上游 GraphTrainingEngine，并提供以下能力：

- **文本与单图多模态**：保留跨层稀疏注意力和 Lightning Indexer 训练逻辑，多模态路径支持视觉编码、图像特征对齐和图像 token 路由。
- **MoE 通信重叠**：启用 EP overlap 时，沿序列维度切分 MoE 的输入。
- **Torch Host Engram**：与 FSDP2 一样默认开启，CPU 表使用独立 SparseAdam，稠密参数使用 Muon / AdamW。候选图校准与正式训练的稀疏梯度状态隔离。
- **CANN Host Engram**：Ascend 950 通过 `override.imports` 选择 `torchtitan_npu.override.deepseek_v4_1.engram.host_offload`（FP32 查表）或 `torchtitan_npu.override.deepseek_v4_1.engram.host_offload_mxfp8`（MXFP8 数据与 E8M0 scale）。使用支持训练和 Host 存储注册的 `cann_ops_transformer`，设置 EP 大于 1，并使 `num_max_tokens_per_rank` 覆盖单卡最大 token 数乘每 token 的哈希行数。联合图调用 Fetch 和 FetchGrad。MXFP8 前向将查表结果解量化为 BF16，反向以 FP32 累积稀疏梯度。SparseAdam 更新 CPU 上的 FP32 主权重后，MXFP8 路径重新量化本步更新的行。

调试配置默认将每个 hash head 的目标表行数缩为 `100000`，可通过 `TORCHTITAN_ENGRAM_TABLE_ROWS` 调整。该设置保留 N-gram、head 数、embedding width 和 tokenizer compression 规则；完整表及优化器状态需要另行评估主机内存。

配置入口见 [GraphTrainer recipe](../../torchtitan_npu_recipes/graph_trainer/deepseek_v4_1.py)。CP 配置与集成用例见 [上下文并行](context_parallel.md#配置)。通信重叠原理见 [EP overlap](graph_trainer_ep_overlap.md) 和 [Auto Overlap](graph_trainer_auto_overlap.md)。

## 支持范围与限制

| 能力 | 当前范围与限制 |
| --- | --- |
| 并行拓扑 | BF16 纯文本支持逐文档 CP，要求 `TP = PP = 1`；eager 多模态配方同样支持逐文档 CP（见 [CP 指南](context_parallel.md)），GraphTrainer 单图多模态要求 `CP = 1`（多模态 `CP > 1` 显式抛 `NotImplementedError`）。A3 八卡 `FSDP = EP` 下，CP1/CP2 已完成固定布局 100 步 loss、grad_norm 标量对照，以及 CP2 动态布局 3 步运行；其他组合的整网精度未验证。 |
| 梯度累积 | 默认每步一个 microbatch。`CP>1` 的逐文档路径保留外层实际梯度累积，图内每次回放一个 microbatch；此回退仅用于该 CP 路径，上游原生多 microbatch 图仍不支持与 EP overlap 或自定义 pass pipeline 组合。 |
| 多模态 | 支持单帧、单图输入，图片分辨率可随步变化。图像占位符数量必须与 Aligner 下采样后的图像 token 数一致。 |
| Host Engram | 默认使用 Torch Host lookup。Ascend 950 可显式选择 CANN EngramFetch 和 EngramFetchGrad，支持 FP32 与 MXFP8 查表，CPU 主权重使用 SparseAdam。发布规模表及图路径 checkpoint 保存和恢复尚未验证。 |

使用 Ascend token dispatcher 时，CANN FP32 与 MXFP8 均通过 A5 双卡小规模纯文本图训练验证，覆盖 Auto Overlap 的校准隔离、查表、稀疏反向与主权重更新。冻结表的联合图回放在两种后端上均已验证。Torch Host 图路径已与未接入 CANN 的 GraphTrainer 基线完成百步回归，loss 和 grad_norm 比特一致。既有 CANN FP32 百步回归以首次接入 FP32 图查表的版本为基线，验证启用 MXFP8 后 FP32 图训练数值保持一致。

当前已验证 A3 八卡裁层模型的短步功能；A5 FP8、完整模型精度和长期稳定性仍需分别验收。

## 相关文档

- [GraphTrainer EP overlap](graph_trainer_ep_overlap.md)。
- [GraphTrainer Auto Overlap](graph_trainer_auto_overlap.md)。
- [Recipe 组织与公共 launcher](../../torchtitan_npu_recipes/README.md)。
