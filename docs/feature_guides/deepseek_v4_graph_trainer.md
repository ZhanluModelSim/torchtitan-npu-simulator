# DeepSeek-V4 GraphTrainer 编译路径适配

GraphTrainer 使用 `minimal_fx_tracer` 将前向、loss 和反向捕获为联合 FX 图，再通过 graph pass 优化。本仓提供配套 TorchTitan v0.4.0 的 DeepSeek-V4（DSV4）A3 和 A5 GraphTrainer recipe。

## 启动训练

下表列出 DeepSeek-V4 GraphTrainer 配方的定义和默认训练步数。

| 设备 | Python 配方 | 默认步数 |
| --- | --- | ---: |
| A3 八卡 | `graph_trainer_deepseek_v4_flash_8p_cpt_4k_a3` | 100 |
| A3 八卡 | `graph_trainer_deepseek_v4_flash_8p_cpt_4k_a3_hmc_megamoe` | 100 |
| A5 八卡 | `graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5` | 20 |
| A5 八卡 | `graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5_hmc_megamoe` | 20 |
| A5 八卡 | `graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5_fp8_hmc_megamoe` | 20 |
| A5 多机（128 卡） | `graph_trainer_deepseek_v4_flash_cpt_4k_a5` | 20 |

MegaMoE 配方均关闭 EP overlap 并使用 `pass_pipeline="mutation-functionalization"`；其中 `*_hmc_megamoe` 使用 BF16 专家计算，`*_fp8_hmc_megamoe` 使用 `all_block_fp8`，并为 `mega_moe.hmc` 设置 `precision="block_fp8"` 和 `use_fx=True`。依赖安装和适用范围见 [MegaMoE 安装说明](hmc_megamoe.md)。

训练步数由 Python 配方中的 `training.steps` 设置，配置方法见 [recipe 指南](../../torchtitan_npu_recipes/README.md)。TorchTitan v0.4.0 的 SPMD 路径不支持将梯度累积与 EP overlap 或自定义 pass pipeline 组合。

## 上游 GraphTrainer 特性

设计动机见上游 [MANIFESTO](https://github.com/pytorch/torchtitan/blob/main/torchtitan/experiments/graph_trainer/MANIFESTO.md)：CPU 侧 kernel 启动开销随算力增长成为瓶颈，分布式训练需要编译器提供对性能、数值和可调试性的显式控制。核心能力：

- **整步单图捕获**：`minimal_fx_tracer` 基于 `make_fx`，在 FakeTensor 模式下联合 trace forward + loss + backward，不经 AOTAutograd 分割，所有反向计算在图内显式可见。
- **SimpleFSDP**：把 all-gather / reduce-scatter 表达为图内可 trace 的 DTensor 操作，集合通信成为图中的节点，可被 pass 重排、融合与重叠。
- **张量粒度内存策略**：每个激活可独立选择保存、重算或 CPU offload，区别于模块级 eager SAC。
- **Graph pass 流水线**：默认（保数值）pass 与 opt-in 性能 pass 分层，包括 bucketing 通信重叠、异步 TP、regional/full Inductor 编译、CUDA graph、CPU offload、选择性激活重算等。
- **可组合并行**：FSDP、TP、EP 均在图内表达；EP overlap（MoE chunk 级通信重叠）为实验性 pass。

NPU recipe 通过 `disable_passes=["cudagraph_pass"]` 禁用 CUDA Graph capture。

## 本仓实现

### 配置入口

图训练 recipe 复用对应的 Flash 配置，经 `to_graph_trainer_config` 转换后返回 `GraphTrainerEx.Config`。CP=1 时，模型配置使用 `GraphTrainerDeepSeekV4Model.Config`。三条普通配方均选择 `mutation-functionalization+npu_auto_overlap`。普通 A5 八卡配方和 `graph_trainer_deepseek_v4_flash_8p_cpt_4k_a5_fp8_hmc_megamoe` 使用 `dsv4-mhc-moe-save` 选重策略（后者保存 `hyper_multicore::mega_moe_block_fp8_forward` 的 W13 与路由状态），其余配方使用 `full`。BF16 MegaMoE 算子未导出该选重策略所需的 W13 节点。

CP>1 时，模型先经 `configure_context_parallel` 转换，再由 `_to_graph_config` 选择 `GraphTrainerV4DocumentCPModel.Config`。该分支默认 `enable_passes=False`、`memory_policy="none"`，关闭 EP overlap 和 CUDA Graph capture。文档边界、窗口索引和交换 split 作为动态运行时输入，训练图可跨文档布局复用；静态输入结构变化仍会重新构图。

### 模型变体

`GraphTrainerDeepSeekV4Model`（`model.py`）继承 eager 模型，仅在 `init_states` 外包一层 `disable_active_parametrization()`：懒初始化 parametrization（如 RoPE 频率缓冲）必须在 FX tracer 记录图之前物化，否则录制到的图不完整。

### 并行化

`parallelize_graph_trainer_deepseek_v4`（`parallelize.py`）是 DSV4 专属路径——eager 路径复用 DeepSeek-V3 并行化（DSV4 稀疏注意力分片基于它），而编译路径不能把稀疏注意力计算在 FSDP 下重排，故单独实现：

1. 为 MoE dispatch、combine、compute 和模块 FQN 添加图节点标注。
2. 在 SPMD 上下文中调用 `model._parallelize`，再应用 SimpleFSDP。
3. 配置启用 EP overlap 时，在 FX 捕获前包装 MoE forward，详见 [EP overlap 适配](graph_trainer_ep_overlap.md)。

SimpleFSDP 使用 DTensor 存储参数，模型计算侧使用本地 tensor 与 SPMD 类型。启用 sequence parallel 时，每个 DP rank 的 microbatch token 数须能被 TP degree 整除。

### Graph-safe 改造

GraphTrainer 的 trace 约束与 eager 有本质差异：`minimal_fx_tracer` 在 FakeTensor 下联合 trace，数据相关控制流与形状推导无法静态化，aot_autograd recompute 会丢弃 forward 中的 in-place 写。DSV4 稀疏注意力路径中依赖 in-place 写或数据相关形状推断的写法，在编译路径均改为函数式等价实现；注意力元数据 dataclass 注册为 pytree node，使 `minimal_fx_tracer` 能够识别其结构。

### Inductor runtime estimation patch

`patches/torch_npu/inductor_runtime_estimation.py`（新增，包导入时按需生效）：NPU 上以常量 1200 GB/s 代替 Triton CUDA-driver 探测 DRAM 带宽——该值只进入 graph 调度 roofline 估计，不改变生成算子；同时默认开启 `standalone_compile(donate_graph_module=True)`，避免图模块深拷贝开销。仅在 `torch.npu.is_available()` 时应用。

## 支持范围与限制

| 能力 | 状态 |
| --- | --- |
| 图捕获 | SPMD 联合 FX 图 |
| 并行组合 | 使用 SimpleFSDP 和 EP，TP 受 microbatch token 对齐约束 |
| V4 GraphTrainer CP | BF16 逐文档 CP，要求 TP=PP=1；整网验证范围为连续切分布局 |
| EP overlap | 在 MoE forward 中切分序列，见 [EP overlap 适配](graph_trainer_ep_overlap.md) |

CP1/CP2 的 A3 整网精度对比使用 GA1，并显式开启全量 passes、`memory_policy="full"` 和 EP overlap，与 CP recipe 的默认配置不同。GA2 已完成关闭 passes、EP1 的小模型 NPU 100 步对比：loss、grad_norm 标量数值通过，部分完整梯度仍超差；未验证 A3 整网默认 passes 与 EP overlap 下的 GA2。

## 相关文档

- 上游 GraphTrainer 说明与 EP overlap 用法：[`torchtitan/experiments/graph_trainer/README.md`](https://github.com/pytorch/torchtitan/blob/main/torchtitan/experiments/graph_trainer/README.md)
- EP overlap 适配：[`graph_trainer_ep_overlap.md`](graph_trainer_ep_overlap.md)
- DSV4 稀疏注意力与 TND 融合路径：[`deepseek_v4_tnd.md`](deepseek_v4_tnd.md)
