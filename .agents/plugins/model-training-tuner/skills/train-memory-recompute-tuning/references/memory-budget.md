# 内存预算与策略实验

输出 `attempts/<ID>/memory-budget.md`。所有数字标注阶段、rank、单位、batch/sequence、路由分布及代码版本；预测和实测分列。

## 1. 建立同时存活的预算

按真实 dtype 与 storage 估算参数、梯度、master weights、momentum/moments、保存激活、workspace、通信/prefetch buffer。共享参数、view 和 tensor wrapper 按底层存储去重；分片按实际 local numel，不机械用全局参数量除 world size。

峰值取同时存活集合的最大值，不把互不重叠阶段的峰值相加。`reserved - allocated` 包含缓存和分配器管理空间，不能直接等同碎片；npu-smi 与 framework allocated 也可能因 context、通信和外部分配不同。snapshot/allocator history 仅在目标 TorchNPU 支持时调用，不照搬 CUDA 私有 API。

| 阶段/rank | allocated/reserved 峰值 | 外部/host/pinned 观测 | 主要存活对象及生命周期 | 未解释部分 |
| --- | --- | --- | --- | --- |

每阶段测峰前核实计数重置与异步边界。为定位峰值加入同步会改变 overlap，诊断数据要标注；无额外同步的整网峰值与吞吐另行测量。OOM 保留失败 allocation、此前峰值、并发操作和设备占用，不能只读退出后的显存。

OOM 不以 Python 抛异常为前提。某 rank 的 CANN Runtime 报告设备 OOM 后，其余 rank 可能持续等同步；先按 [运行故障诊断](../../train-debugging/references/runtime-debugging.md) 保存本次 PID/时间对应的 CANN 日志与全 rank 状态，再停止本任务；若该参考文件尚未合入当前仓库，则先保留就地取证步骤（PID、时间戳、CANN 日志与全 rank 进程/显存状态）并标注依赖缺失，不自行臆测排障流程。缺 allocation/算子证据时只确认设备 OOM，不把最后的 HCCL/synchronize 栈当作分配来源，也不据单个 rank 的框架统计排除外部分配或真实 MoE 路由峰值。

### NPU 分配来源的区分

先核对目标 `torch_npu.npu.memory` 是否提供 `memory_stats`、`memory_snapshot` 与 history 接口及其签名，再在独立短窗口记录分配栈。history 需限制事件数，采集结束关闭；它会改变 host 开销，不带入正式测量。TorchNPU 的 snapshot 解释框架 allocator 内部的存活、等待释放和空闲块，不能假定包含所有 HCCL/CANN 分配。[TorchNPU 内存实现](https://github.com/Ascend/pytorch/blob/master/torch_npu/npu/memory.py)

已采集 `.pickle` 分配器快照时，优先复用仓内 `.agents/skills/memory-snapshot-analysis/`（离线分析脚本 `scripts/analyze_memory_snapshot.py`）按规则拆解权重、梯度、优化器、激活、通信与 workspace，并定位等待释放块与 OOM 现场，避免重复编写快照解析脚本。

| 现象 | 需要的区分证据 | 可证伪的最小动作 |
| --- | --- | --- |
| allocated 随 step 持续上涨 | 存活 allocation 的栈和引用、保存的 loss/tensor、未结束异步任务 | 在诊断副本移除已确认的保留引用，观察同样 step 后存活集合 |
| reserved 增长后平台，allocated 回落 | 缓存池扩容、动态 shape 与最大工作集 | 重复同 shape/路由分布，确认是否复用；不直接判泄漏 |
| 空闲总量大仍申请失败 | 请求大小、实际可用块、等待 event 的块、外部剩余空间 | 先减少一个已知峰值或在途对象，区分容量与分配形态 |
| 首个 collective/新 group 后设备占用跳增 | group 创建、HCCL buffer/scratch 和框架统计的同时变化 | 复用已有 group，排查重复创建；分组对照其消息与缓冲预算 |

HCCL 的通信域 buffer 与算子 workspace 应计入外部预算；记录实际通信域数、进程数、初始化时机、当前 buffer 配置及并发流。固定「每域 401 MB」等历史源码推算不能代替当前版本实测，scratch、共享机制与图模式都会改变结果。确有通信 buffer 容量问题时，再检查该版本的按域配置能力；根据该域真实最大消息与 MoE 偏斜决定范围，缩小 buffer 后同步检查分段传输和暴露通信，不能只看省出的显存。MindSpeed 的按域 buffer 实践及其版本限制可供方案参考，参数不直接移植到 TorchTitan。[官方按域 buffer 实践](https://github.com/Ascend/MindSpeed/blob/master/docs/zh/features/hccl-group-buffer-set.md)

## 2. AC 保存集合的选择

读取实际 policy、wrap 边界与操作集合，确认 Full/SAC/图 rematerialization 作用在何处。对昂贵算子列：重放次数、避免重算时间、保存对象 bytes、延长存活至何处、是否诱发参数 all-gather，以及 backward 的 alias/mutation/RNG 要求。

优先试单位新增峰值能减少较多暴露重放时间的集合，但估计不是收益证明：保存张量可能增加带宽、失去融合或改变编译分区。通信与量化也可能被重放，不能只统计 matmul。分别验证 eager 和编译后图中的真实保存点。

实验从单个 wrap/policy 变化开始，按余量扩大；不要同时改 MBS、量化和并行。记录候选保存集合及实际执行集合，检查未注册算子或 policy 未命中。当前 `save_block_ops_level` 的消费链需读 adaptor converter，不依据旧文档把已使用字段判为无效。

[PyTorch checkpoint 文档](https://docs.pytorch.org/docs/stable/checkpoint.html) 和 [SAC 方法](https://pytorch.org/blog/activation-checkpointing-techniques/) 提供 RNG、保存策略和重算背景；部署版本的 NPU 与 GraphTrainer 实现仍需独立核对。

### 重算与通信需要同一张执行图

对所选层列「原 forward → 参数 reshard → replay → backward」的实际执行序列，分别计数 all-gather、dispatch/combine、quant/scale 与 H2D。对照 FSDP wrap 与 checkpoint 包装顺序，查明 replay 是否重新进入通信、在何处保存参数/激活，以及 prefetch 是否让两层参数或 workspace 同时存活。不能仅以保存一个 GEMM 避免的计算量预测收益。

可按「原策略 → 一个层/算子集合的保存变化 → 该变化与一个 prefetch 深度的组合」逐步试验。若 replay 减少但新增长尾通信或峰值，说明原成本模型不完整，回到生命周期分析；保持数值验收要求，不通过改变确定性开关来节省 workspace。

PP 场景需把重算也画入 microbatch 调度表：它依赖前向输入，未必依赖下游返回的梯度，理论上可利用 bubble 提前完成；但提前重算也延长激活存活。MindSpeed 的独立重算调度要求 VPP，且有与其他重算/通信策略的互斥约束。因此只在当前训练框架存在相应调度入口时形成候选，不照搬开关、不把它推广为普通 SAC 的免费收益。[MindSpeed 重算调度实践](https://github.com/Ascend/MindSpeed/blob/master/docs/zh/features/recompute_independent_pipelining.md)

## 3. MBS/GA 与状态传输

等样本批次可用 `global_batch = local_batch_size × gradient_accumulation_steps × batch_degree` 做初筛，数据并行度 `batch_degree` 由实际 mesh/数据复制语义确定。变长、packing、多模态还需按每次更新的真实样本/token/图像关联验证。不能仅 global batch 数字一致就认定梯度累积语义一致。

保持 loss scaling/归一化、gradient clipping、no_sync/归约时机和 scheduler 更新次数。当前 CLI 的输入指纹按微批记录，跨分组变化不能通过忽略 hash 自动放行；先提供专用等价性适配或将执行标为未验证。

状态驻留把容量、暴露搬运与并发峰值一起估计。对每个 buffer 写「分配 → H2D → compute/update → D2H → wait → 复用/释放」，列 producer/consumer stream 和 event。只看到 scope 重叠不能证明数据搬运与计算正确重叠。

检查 missing grad、冻结参数、tied weights、step counter、CPU checkpoint view 与异步完成。全量驻留 OOM 后按类别/桶缩小，不通过改 state dtype、optimizer 算法或 NS 迭代数绕过内存目标。

## 4. 验收与回退

先做一轮完整 fwd/bwd/update，比较原要求的精度与输入，再多 step 覆盖真实路由、optimizer 首次分配及 save/resume；性能候选按 [单项保留判定](../../train-performance-tuning-workflow/references/validation-report.md#2-单项保留判定) 执行无 profiler 单次初筛，最终组合独立运行 3 次，同时核对相对 reference 吞吐提升 `≥ 1%`、全卡 `npu-smi` 峰值占比 `≤ 90%`（缺采标 `UNVERIFIED`）及精度与语义合格。容量恢复/降峰准备动作按约定容量目标与吞吐下限单列评估，不计作性能收益。列出吞吐—峰值的可行点，选满足任务容量和性能条件的方案，不仅选最低峰值。

OOM、质量失败或超出对应目标底线时保存 evidence 后恢复策略/状态驻留及完整初始状态。结果分别给出「峰值是否改善」「容量范围是否满足」「吞吐是否可分辨地改善」「恢复是否验证」。没有容量数据时不能从 profiler 猜可用余量。
