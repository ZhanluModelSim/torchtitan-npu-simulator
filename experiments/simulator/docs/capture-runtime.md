# 捕获运行时与负载契约

本文约束 `runtime/compat/capture/ir/memory` 的修改，避免新模型兼容破坏已有负载。整体执行顺序见[整体方案](architecture.md)，接入步骤见[模型接入](model-integration.md)。下列规则以当前源码和对应测试为依据；字段不得因下游暂未消费就随意删除。

## 1. 会话、环境与兼容层

`simulate(SimulationConfig(...))` 是完整入口；低层 `run_simulation_step()` 只捕获一次传入的训练动作，不负责结构预热。修改前记录 torch、torch_npu、CANN、torchtitan、主包及 sidecar 的实际版本、导入路径与 Git SHA，不能仅依据镜像名或 editable 安装记录。

- 导入 torch／simulator 前设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 并加载配套 CANN 环境；Python API 不替调用者加载 shell 环境。
- `meta_runtime()` 与 `PatchScope` 管理临时兼容绑定、作用域内 kernel 替换和上下文，正常及异常退出都恢复；不修改上游 checkout 或安装目录。`compat/kimi.py` 的 custom op/autograd 定义及 `tensor_semantics` 声明则是模块级静态注册，不随会话卸载，不在每次进入时重复定义。
- `logical_world()` 拥有 fake process group。宿主已有 group、嵌套或并发仿真不属于支持路径；连续串行捕获必须允许换 rank/world。
- 恢复内容包括 autograd 多线程状态、SPMD TLS、mesh／RoPE cache 和 target flags。局部 patch 恢复不等于厂商模块从未导入，不能把原始地址当跨进程稳定 ID。
- 先探测实际 schema、Meta 分配和梯度；健康原生实现不覆盖。Python wrapper 只显示 `*args/**kwargs` 时，从 dispatcher schema 取得参数，不按版本字符串猜签名。
- `meta_runtime()` 在安装临时 patch 前检查 FSDP 观察器及 Meta 适配实际使用的方法、调用形状和静态方法描述符。缺符号或调用不兼容时，错误包含具体接口与软件栈；通过后将检查记录保存在 `runtime_capabilities.fsdp_capture_compatibility`。检查不执行 collective、不创建模型或 process group，也不按版本号选择 patch；新增可选参数不会因签名文本不同而被拒绝。
- V4 与 V4.1 的原生 CPU 输入准备通过 [CANN metadata 兼容层](cann-metadata-signature-compat.md) 调用厂商 Meta 推导。Meta 实现显式申请 NPU buffer 时，重定向仅限该算子的形状推导。

实现：[runtime.py](../torchtitan_simulator/runtime.py)、[compat/patches.py](../torchtitan_simulator/compat/patches.py)、[compat/distributed.py](../torchtitan_simulator/compat/distributed.py)。回归：`tests/test_runtime.py`、`test_patch_scope.py`、`test_metadata.py`、`test_chunked_loss_policy.py`。

FSDP 前置检查实现见 [compat/fsdp.py](../torchtitan_simulator/compat/fsdp.py)，回归见 `tests/test_fsdp_compatibility.py`。它仅验证 Python 调用边界；私有实例字段、方法内部行为、保存值及驻留事件变化仍须通过真实小模型捕获与现有内存／通信回归确认，不能把检查通过视为整个软件栈兼容认证。独立诊断与精确环境记录方法见[开发导航](developer-guide.md#先核对环境)。

## 2. 节点、参数与原始身份

`OpDispatchCapture` 在原生 dispatch 周围记录事件，`build_nodes()` 组装事实，不运行 costmodel。节点保留原始 overload、shape/dtype/stride、FQN、执行身份、依赖和必要参数；不输出训练侧 FLOPs、预测耗时、性能分类或重复峰值。

### MXFP8 矩阵乘

TorchAO-NPU 的 MX 训练路径通过张量子类将 `mm`、`bmm` 和 `_grouped_mm` 分发给量化算子。只观察外层 ATen 调用会丢失量化数据、scale 和实际算子身份。[捕获器](../torchtitan_simulator/capture/dispatch_capture.py) 在 MX 子类执行时重新进入 dispatch 记录内层算子，外层矩阵乘不重复入图。分组偏移量的 dtype 转换独立保留，普通张量按原路径捕获。

[保存钩子](../torchtitan_simulator/capture/saved_tensors.py) 记录 MX 包装中实际保存的 code 和 scale，各自追踪存储、解包和释放。反向仍取得原生包装。回归见 [MXFP8 测试](../tests/test_s4_mxfp8.py)，每种矩阵乘均核对一次前向、两次反向量化调用及各自的保存字节。Meta 验证范围限于算子分发、图依赖和静态存储。

### 参数 occurrence 与 scalar

一般算子的输入按位置参数、再按关键字插入顺序展开张量，同一张量重复传入保留多个位置。`attrs["input_tensor_bindings"]` 保存 `(参数名, 结构)` 元组：整数引用本节点输入索引，元组保留 list/tuple 边界，`None` 表示缺席。例如：

```python
(("self", 0), ("indices", (None, 1)), ("values", 2))
```

原生 fused AdamW 是明确的例外：六个 TensorList 与尾部可选张量按 schema 顺序规范化；其通用绑定同步采用该顺序，另保存列表长度和可选角色。详见[AdamW 输入身份](adamw-input-identity.md)。

没有 schema 时不生成绑定；张量字典超出当前 v1 的 tuple/list 协议时整组绑定省略，不交付不完整映射。不按 shape、对象相等或 FQN 推断参数角色。

非张量参数按实际值保存，不读取 Meta 数据。合法填充值 `-inf/+inf/nan` 编码为 `("__sim_scalar_float_v1__", "-inf" | "+inf" | "nan")`；该编码是数据字面量，不是硬件参数或耗时。c10d ReduceOp 从实际枚举提取。通用参数中的 `premul_sum` 表示归约身份，乘数由通信事实单独交付。

实现与测试：[operator_arguments.py](../torchtitan_simulator/capture/operator_arguments.py)、[test_operator_arguments.py](../tests/capture/test_operator_arguments.py)。

### 自定义算子语义

本仓自定义融合／包装按完整原始 overload 声明 `attrs["tensor_semantics"]` v1，给出每个输入输出 occurrence 的角色和语义轴。未知轴用 `None`；复合轴表示单一 shape 维度的逻辑展平。保留物理 layout/stride，不根据维度大小猜 query、token 或 head。原生 ATen/CANN 不要求额外声明，详见[自定义张量语义](custom-tensor-semantics.md)。

## 3. 数据、通信与流依赖

| 约束 | 必须保留的事实 | 禁止的替代 |
| --- | --- | --- |
| Tensor 数据流 | producer、实际输入输出、alias 和 storage mutation frontier | 找最后一个同 shape tensor 当 producer |
| 同流顺序 | 该逻辑流的已提交设备工作前沿 | 按全局 seq_idx 把所有流串行化 |
| event 等待 | record 当时源流前沿及目标流先前工作 | 自动等待 record 之后的新工作 |
| 通信 | primitive、实际 process group、group/ranks、本地 tensor 元数据、通信完成依赖 | 从 world 或模块名猜并行域，把 launch 返回当完成 |
| 生命周期 | `record_stream` 等真实所有权信息 | 把 allocator 记录变成执行屏障 |

零耗时 `stream_wait` 无 tensor 输入输出，但前驱必须完成。只改元数据的 view/alias 保留数据边，不推进设备流前沿；不能由预取 buffer 的 view 引入额外同步。`metadata_view` 判定因此是捕获语义，不是应删除的性能分类。

EP 默认通过 `compat/routing.py` 统一适配原生 functional `all_to_all_single`，保留 count→data/score→compute→combine 的完成依赖与原生 autograd。该适配不改 CP/FSDP；非 Meta 调用保留原实现。内部通信 event/slot 的 `volume_bytes` 用于源张量容量、内存和数据传递，不等于下游模型预测的网络流量。

DSV4 Muon 继续执行原生 FlexShard 双向 all-to-all；transfer/caller 两流及 event 快照保留预取重叠和 buffer 复用等待。跨 rank 计划哈希比较在单 logical-rank Meta 会话中明确标记未执行，不伪造 peer 值。混合参数更新和通信依赖验收见 [Muon 捕获](muon.md)。

FSDP wrapper 可能延迟安装或刷新。正式观察器在结构预热后安装，并以 transition 关联 AG staging、full allocation、wait、reshard、finalize 和未消费 prefetch 清理。预热阶段没有 active capture 的原生调用是合法行为，不得要求观察器在那里已有节点。

至少验证：延后 AG/RS/AR 会沿真实等待边延后必要计算与 clip/update；无等待的其他流仍能重叠。参考[流控制依赖](stream-control-dependencies.md)、[EP 交换](ep-single-transport.md)、`tests/test_fsdp_stream_capture.py`、`tests/capture/test_native_collectives.py`。host polling/synchronize 和真实硬件时序不能由这些 Meta 测试推导。

### 并发通信域

单进程只捕获一个 logical rank 的图。调度计划和投影图共享 `annotations["rank_table"]`。对已关联的集合通信，用节点或通信事件的 `group_key` 查 `rank_table["groups"][group_key]`，得到完整的只读 NumPy `int32[G, K]` 矩阵。每行对应一个通信域，列保留域内顺序。`rank_table["axes"]` 记录目标轴顺序。键在当前负载内有效。首版假设这 G 个域同步参与同一 OP，单 rank 观测不能验证该并发假设，也不能证明各 peer 流量相等。

[RankTable](../torchtitan_simulator/rank_table.py) 从全局 DeviceMesh 提取布局。TP 交错时从数据加载网格的 `batch × cp` 恢复全部 loss 行。稠密 FSDP 可以合并 `dp_shard × cp`，专家分片使用 `efsdp`，两者都可显示为 `fsdp`。调度仍使用原有并行度。`world_size` 为任务规模，`dim_degrees` 为训练维度，矩阵宽度直接从形状读取。显式调用 `RankTable.to_dict()` 才展开旧式成员列表与坐标。

[关联逻辑](../torchtitan_simulator/capture/comm_group_resolver.py) 保留框架原始组名、调用点角色和语义维度，按 logical rank 所在行核对组宽和成员顺序。`capture_process_rank` 记录工作进程。组缺失、歧义或顺序冲突时，保留原始观测，`group_key` 为空，下游不得推断全域。捕获日志按原始组名、调用角色和失败原因去重，记录逻辑 Rank 和首次触发的 OP。独立 P2P 不复制为集合通信。

预热和正式捕获都按原生 ProcessGroup 读取成员与组宽。启用 TP 时，覆盖全部 Rank 的 EP 仍可使用 WORLD。关联时优先使用已登记的原生组名，再用明确的调用点角色与有序成员匹配布局。原始组名为 `0` 或 `default` 且仍未定位时，只有完整有序成员与 WORLD 一致才可复用 `world` 矩阵。多个维度共用 WORLD 且缺少角色证据时保留原始组名，平台按未知维度统计。见 [TP 子组和全域 EP 捕获](../tests/capture/test_collective_groups.py)。

节点 `comm_ranks` 使用有序嵌套序列。原生 ProcessGroup 在一次捕获内复用不可变成员行。旧事件与通信事实中的列表供只读消费，可能共享对象。需要修改时先复制。回归见 [矩阵与顺序](../tests/capture/test_rank_table.py) 和 [真实 FSDP 角色](../tests/test_fsdp_group_capture.py)。

### 通信语义事实 v2

`attrs["collective_facts"]` 向下游通信模型交付语义事实。捕获按原生 overload 识别 `c10d._allgather_base_.default`、`c10d._reduce_scatter_base_.default`、`c10d.allreduce_.default`、`_c10d_functional.all_reduce.default`、`_c10d_functional.all_gather_into_tensor.default`、`_c10d_functional.reduce_scatter_tensor.default`、`_c10d_functional.all_to_all_single.default`、`c10d.alltoall_base_.default`、`c10d.alltoall_.default` 和 `_dtensor.shard_dim_alltoall.default`。

事实包含 `schema_version=2`、精确 primitive、实际 global capture rank、有序组、实际 dense／contiguous 检查、原语的跨 rank 等形保证和逻辑缓冲关系。c10d 归约从仍可解释的原生枚举或 TorchBind `op()` 读取，按安装版本的具名枚举映射到 `reduction.operation`，与通用参数绑定并存；不能从 opaque 文本或 FSDP 场景推断 SUM。多 rank 的 AG 本地 alias 不能证明全组 alias，缺全组保证时保守交付 `distinct`；只有单 rank 可凭完整本地 storage／offset 证据交付 `same_region`。c10d 原地 AR 交付 `inplace`。functional AR、AG、RS 返回独立张量，交付 `distinct`。functional AR 与 RS 从 schema 的 `reduce_op` 字符串记录原生归约（如 `sum`、`max` 对应 SUM、MAX）和单位缩放，来源为 `native_functional_reduce_op_v1`。缺少归约语义的取值标记 `reduction.operation` 未解析。

functional AG 和 RS 以原生 `input` 和返回张量描述分片与聚合缓冲区，按已解析的有序组检查 `group_size`，并核对完整张量的第 0 维等于分片第 0 维乘以组大小，其余维度一致。Kimi CP 可以在模型第 1 维聚合；wrapper 的重排在图中单独可见。组大小或原生 shape 不一致时，记录未解析字段并撤回跨 rank 等形声明。

Meta 运行时在 `torch.distributed.reduce_scatter_single` 调用边界读取原生 `ReduceOp.factor`，并以输入、输出张量身份关联到对应的 RS dispatch。退出调用时清除关联。标量乘数记录为捕获 rank 的 `reduction.pre_scale`，`post_scale` 为 1，`scale_implemented_by_nodes` 为 false。原生后端负责该次乘法。TorchBind 只暴露归约身份，tensor 乘数、非有限值和绕过观察边界的调用均记录 `reduction.pre_scale` 缺失。v1 的默认值 1.0 对 PREMUL_SUM 无效。

EP 适配在所有 router 的 force-load-balance 已核验、且入口明确交付同 geometry 的 synthetic SPMD 来源时，生成版本化 `torchtitan_balanced_ep_v1` 证明，区分 dispatch／combine；count exchange 交付完整 equal 行矩阵。不从本 rank 的一行 split 或均匀 shape 推断全组矩阵。原生 A2A autograd 节点 metadata 保存对应证明，反向捕获读取实际节点，转置矩阵并交换全组 input／output shape，不替换原生求梯度函数。

Qwen 的 `_dtensor.shard_dim_alltoall` 由原生 gather/shard 维直接证明均匀 shard 转置。捕获校验两轴不同、其余轴一致，gather 维放大 CP 倍、shard 维缩小 CP 倍，再交付全组等分矩阵与逐 rank 形状，来源为 `native_dtensor_shard_dim_alltoall_v1`。反向原生调用交换两轴，同一规则独立校验；不添加观察器算子，也不从模块名猜 ranks。

[捕获器](../torchtitan_simulator/capture/collective_facts.py)为上述已证明的 token 和 router score 交换附加 `collective_facts["moe_uniform"] = ("uniform_moe_v1", direction, M, 0)`。方向取当前原生操作的 `dispatch` 或 `combine`，反向求导时随证明翻转。单个 EP 域本次有效分配数 `M = sum(num_tokens_per_rank) * top_k` 包含本地自留，末项表示已发送的无效补齐行数。当前训练证明没有这类补齐。该字段允许下游按每对 `M / K²` 行建模，保留原始整数分片、实际张量、存储与依赖。专家计数交换、CP、Muon 和 Engram 不声明这项近似。

System3／Sys2Mot／DeepSeek-V4.1 Engram 的 Meta 查表使用去重前的请求位置数估算通信量。每个 EP 源 rank 将请求均分给表分片，余数依有序组顺序分给前几个分片。计数交换时每个 peer 收发一个整数。行 ID 和反向 FP32 梯度使用请求矩阵，返回表行使用其转置。每次原生 A2A 的本地 splits、全组收发矩阵和逐 rank 输入输出形状取自同一计划，来源为 `system3_engram_balanced_lookup_v1`。

Multi-Head-MoE 头并行在 token 与头之间转置归属。dispatch 按每个 peer 的本地头数分块，combine 按每个 peer 的本地 token 数分块。固定形状的原生 A2A 在前向和对应反向均交付等分矩阵，来源为 `multi_head_moe_static_head_exchange_v1`，分块独立于 router 的 top-k。

Muon 原生 FlexShard 为每个需要跨 rank 传输的分桶保留双向区域路由。正式捕获按原生的源 rank 选择规则累计每个收发 rank 对的扁平元素数，核对本 rank 收发列表和实际进程组顺序，再把矩阵与各 rank 的缓冲区形状写入对应的 `c10d.alltoall_base_.default` 节点，来源为 `torchtitan_muon_packed_routes_v1`。实现见 [muon_exchange.py](../torchtitan_simulator/compat/muon_exchange.py)，训练入口回归见 [test_muon_capture.py](../tests/test_muon_capture.py)。

上述核对通过后，入站和回传节点的 `attrs["native_spmd_axis"]` 记录同一原生分桶的存储轴。复用 WORLD 时仍保留 `raw_group_name`，调用角色由存储轴提供。组解析器将 `dp_shard` 和 `efsdp` 统一为 `comm_dim="fsdp"`，并按有序成员关联 `group_key`。若调度中的成员顺序与进程组不符，保留本地 split，省略该计划的轴与全组矩阵。

缺实际组、归约或完整 split 通过 `unresolved_fields` 表示，下游据此保留预测缺口。实现见 [collective_facts.py](../torchtitan_simulator/capture/collective_facts.py)，native FakeProcessGroup／Meta 回归见 [test_collective_facts.py](../tests/capture/test_collective_facts.py)。这些测试验证捕获契约，设备数值与通信性能需在真实硬件上独立验证。

### 上下文并行

DeepSeek-V3.2 和 GLM-5.2 通过原生 `preprocess_inputs` 连续切分查询。前向保留潜在 KV、RoPE key 和 Full 层索引器 key 的原生 all-gather。每个相交文档的 KV 使用从文档起点到本 rank 查询片段终点的前缀。因果掩码从各片段末端对齐，查询只能看见原文档内截至该位置的 key。反向保留 gather 对应的 reduce-scatter 及数据依赖。原生 SPMD 的 CP 轴标记同时记录到 gather 和反向 reduce-scatter，即使 CP 与 FSDP 共用进程组，原始组名也与通信维度一并保留。

TND 算子的 `attention_geometry` 保留 `query_lens`、`kv_lens` 和 `causal_prefix_lens`。每段的稠密对数是查询长度乘以 KV 长度。索引选择对第 `i` 个查询的位置，从 1 开始计数，最多选择 `min(topk, causal_prefix_lens + i)` 个 key。Meta 记录张量、偏移和通信事实。融合设备算子可运行是此捕获的前提，设备数值与性能需另行验证。

DeepSeek V4 和 V4.1 的 CP>1 沿用原生 `preprocess_inputs`、`context_parallel.py` 和文档布局 planner。观察器在并行化前安装，在原生 permutation 生成后绑定；从 permutation 和文档区间计算全组 A2A 收发事实，并用本 rank 的原生 split 校验。前向、重算和反向均保留事实，异常退出恢复原生方法。分片计数及不可变矩阵按排列和边界缓存，carry 几何按 CP 度复用，不为每个 rank 重跑完整 planner；每次重新绑定 permutation 都使用独立的缓存状态。

观察器的张量构造、转置和矩阵转换放在 `host_only_work()` 内，不进入设备图或静态内存事件。`collective_fact_scope` 只包围原生窗口交换，不覆盖内部 attention 的其他通信。回归分别比较有／无观察器的算子序列和依赖边，并核对跨压缩块、空分片、非对称窗口、cp=1／cp=2 的有效 token 与因果范围，以及 V4.1 源层 cmp_k、idx_k 的 AllGather、反向 ReduceScatter 和依赖。Meta 结果不证明真实设备数值或 HCCL 性能。

### Omni100T 主机记忆表

Omni100T DSA 和 DSA Tiny 的 `omni_engram_residency` 可取 `host` 或 `npu`。显式设置后两种模式都按行分片，并用 SparseAdam 更新表。默认值 `None` 保持原配置，普通 DSA 仍使用稠密表，带 `_host` 后缀的 preset 仍使用主机分片。以下开关用于训练图捕获，不会根据设备空闲内存自动切换，也不启用真机分布式训练。

- `enable_omni_engram_prefetch=True` 仅适用于分片表。每次进入记忆层时，独立流等待本层入口，使用 token ID 计算哈希并发起请求。主流执行 Attention 和归一化，在消费返回行的首次投影之前等待。重算时按本次输入重新发起查询。默认关闭。实际重叠量取决于计算和通信资源调度。
- `npu` 在分片上执行 `index_select`，保留请求和结果的 AllToAll，省去 Engram 的行号、结果和梯度传输。SparseAdam 对命中行执行索引读写。Meta 没有实际行号，按去重前数量模拟，不能推算真实热点或去重收益。表的两份状态进入设备优化器预算，启用全局优化器状态卸载时也会计入每方向传输。
- `host` 在一次无重算的前向中传出行号，传入 FP32 行，反向传出 FP32 梯度。以每卡 2048 个 token、2 个阶数、每阶 8 个头、行宽 1024 为例，每表传出 256 KiB 行号，传入 128 MiB 查询结果，反向另传出 128 MiB 梯度。激活和普通优化器卸载单独统计。

`omni100t_dsa_host` 和 `omni100t_dsa_tiny_host` 复用 System3 的主机梯度累加、联合裁剪和 SparseAdam 边界。Omni 已按阶数和头计算行偏移。全局行号 `i` 对应 `owner = i % world_size` 和 `local_row = i // world_size`。当总行数不能整除组大小时，排在前面的余数个 rank 各多一行。主机表及其两份 FP32 状态计入 `host_param_bytes` 和 `host_optimizer_state_bytes`，不进入普通 FSDP 或普通优化器搬运量。

分布式 Meta 使用 `[efsdp, ep]` 的 rank 顺序。每个非平凡维度各有一次计数、一次行号、一次查询结果、一次反向梯度交换。先按行号的低位分派到 EP，再按高位分派到专家 FSDP。查询结果沿相反顺序返回，逐跳恢复索引顺序。反向复用前向排列和分组。每跳请求数在各目的之间均分，余数从每个源的本地 rank 起轮转，保证各行各列总数相同。全组事实来源为 `omni_engram_balanced_lookup_v1`。该近似保留掩码前、去重前的所有位置，不模拟热点。

主机边界提供 `simulator.engram_d2h` 和 `simulator.engram_h2d`。前向先传出 int64 本地行号，再传入 FP32 查询行。反向传出 FP32 梯度行。每笔传输的 `engram_transfer` 包含方向、字节数和表路径，并保留输入输出及生产依赖。CPU 查表和合并重复行在主机执行。稀疏更新由 `virt.sparse_adam_update` 表示。捕获这些事实不代表下游已对 CPU 工作计时。参见[回归样例](../tests/test_omni_host_engram.py)。

## 4. 阶段与图引用

`comp_type` 组织 F/B/O action，`phase`／`execution_kind` 描述实际 autograd 与重算。chunked loss 的 head backward 可以发生在 F action 内；按 `phase` 全局重新分阶段会破坏已捕获路径。`is_recompute` 与 module path 保留供下游统计。

完整源事件 ID 唯一；模板、action、DataSlot、跨模板依赖及外层 iteration 的引用必须闭合且无环。不得为清除 unresolved 引用而丢边、重编号、折叠节点或推断补出一条全串行链。训练 IR 的层级是组织结构，不等于平台已经实现 PP 或完整 GA 回放。

### FSDP 通信视图

`enable_quantized_training=True` 时可另设 `enable_fsdp_allgather_fp8=True`。该开关在 [FSDP 通信钩子](../torchtitan_simulator/compat/fsdp_fp8_comm.py)中同时启用两类操作。对非空的 BF16、FP16 和 FP32 输入，钩子先做 MX 量化。AllGather 分开发送 E4M3FN 数据和 E8M0 Scale。ReduceScatter 只发送 E4M3FN 数据，保留原生归约操作及其缩放事实。空张量或其他 dtype 走原生路径，已打包的 uint8 输入不会再次量化。回归见 [FSDP 分片域捕获测试](../tests/test_fsdp_group_capture.py)。

默认返回图保留输入或输出涉及 float8 的节点，包括 FSDP 量化。其余节点根据实际 `framework_scopes` 隐藏 FSDP unshard/wait/reshard/post-backward/state hook/finalize 中的非通信工作，保留模型计算、通信与流控制。禁止按根 FQN 筛除节点，根模块内也可能存在正常计算。

投影沿原有路径将可见前驱传递给可见后继，更新 successors、模板边界和 stream/event 前沿，不给保留节点分配新 ID。通信、slot 与 DataPass 的单值展示锚点同步调整；多分支执行依赖仍以全部正式图边为准，不能用单值锚点替代。

`captured_workload` 保留完整源图。投影初始共用 MemoryPlan；卸载变换随后创建派生预算，保留原始事件/lifetime。内存事件原始 ID 在源图解析，不要求都在交付图可见。`fsdp_communication_view` 注记记录隐藏范围和耗时假设；不涉及 float8 的 FSDP 打包、copy、cast 等准备开销由默认投影隐藏。

实现：[fsdp_communication_view.py](../torchtitan_simulator/capture/fsdp_communication_view.py)；回归：`tests/capture/test_fsdp_communication_view.py`、`tests/test_fsdp_stream_capture.py`。

## 5. 保存值、storage 与静态内存

- Tensor wrapper、tensor value、storage 和 allocation generation 分开标识；view/detach 可共享 storage，地址复用不表示同一代分配。
- 保存槽 pack/unpack/release、Python 引用和原生所有权分别观察。第一次 unpack、最后读取或 wrapper 销毁均不能单独作为 storage 释放。
- 释放检测在每个原 dispatch 边界检查；弱引用候选只减少待查集合，最终仍由原生过期判定确认。不得降低检查频率或用峰值偶然相等代替逐边界等价。
- 只计本地目标设备 storage；CPU planner 元数据不计设备显存。参数全局几何、本地 shard、通信 tensor、量化 code/scale 分开记录。

保存钩子为了恢复梯度信息引入的 detach 只按精确返回对象身份排除：弱引用匹配后消费标记，保留 alias/mutation 关系；不能按 `aten.detach` 名称或同 storage 一概过滤。排除次数记录在 `capture_artifacts.saved_tensor_unpack_detach_count`，不作为内存预算修正值。回归见 `tests/capture/test_saved_tensor_identity.py`、`test_storage_lifetimes.py` 与 `tests/test_storage_lifetime_capture.py`。

优化器状态从原生 owner 的公开 `state` 获取并按本地 storage 去重。正式捕获初始登记预热后已有状态；初始化算子消失不意味着状态驻留或卸载量消失。未知 owner 报不可用，已知无状态才为 0。无卸载时状态已在 F/B/O 峰值内，不重复相加；开启卸载时保留原始总量，但按聚合近似排除状态设备驻留，暂不计状态 staging buffer。Muon runtime 常驻工作缓冲另行登记为初始内存，覆盖 F/B/O，不计入可卸载状态量，也不随卸载排除。

保存值集合、层归属、head 交错反向及后续 B/recompute 使用共同决定激活卸载。不能靠过滤报表将未归属存储从峰值删除，也不能把传输 payload 当卸载后的驻留值。具体预算和图变换分别见[单卡内存](steady-state-memory.md)、[激活卸载](activation-offload-design.md)、[优化器卸载](optimizer-offload.md)。

## 6. 交付与验收

正式交付为 Python `WorkloadGraph` 和其中的 `memory_plan`／`memory_summary`，默认不落盘。显式 `output_formats=["mem"]` 才导出摘要和诊断明细；`build-only` 没有正式训练图、梯度或内存验收结果。复用目录不会自动清理旧文件，必须避免把旧产物当本次成功。

修改捕获协议时，先验证参数与依赖最小行为，再跑真实模型路径，最后按变化扩大并行／AC／量化组合。快速回归入口如下，需先按 [README](../README.md) 配置完整运行环境；从 `experiments/simulator` 执行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/test_runtime.py tests/test_patch_scope.py tests/test_metadata.py \
  tests/capture/test_operator_arguments.py tests/capture/test_saved_tensor_identity.py \
  tests/capture/test_stream_dependencies.py
```

更多模型验收步骤见[接入工作流](model-integration.md)。区分本轮执行结果、静态检查和旧证据；Meta 结构验证不替代 NPU 数值验证，也不证明真实性能精度。准备阶段是否纳入独立负载见[待定范围](open-questions.md)。
