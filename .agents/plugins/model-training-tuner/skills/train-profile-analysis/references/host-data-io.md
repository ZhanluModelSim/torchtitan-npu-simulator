# Host、数据与生命周期优化

输入为训练 step、启动、保存或恢复期间的等待记录。将数据、下发、offload 与 checkpoint 分开归因，只尝试当前瓶颈对应的策略。

训练无进展时先排除设备故障：某 rank 的 CANN 设备 OOM 可能只写入应用日志，其他 rank 表现为同步等待。按 [运行故障诊断](../../train-debugging/references/runtime-debugging.md)核对本次 PID、时间范围和全 rank 日志；不能把故障后的设备空闲或长 synchronize 解释为 host 下发不足或通信瓶颈。

## 1. 定位等待来源

| 表现 | 优先检查项 | 优化方向 |
| --- | --- | --- |
| batch 生成晚、设备等输入 | dataloader/packing scope、CPU 栈、队列 | worker、prefetch、persistent worker、packing |
| H2D 阻塞设备计算 | 传输 stream、CPU pinned、event 依赖 | staging、异步传输、双缓冲 |
| 短 kernel 下发间隙 | Python 栈、D2H/item/sync、launch timeline | 同步消除或 [图编译](../../train-graph-optimization/SKILL.md) |
| optimizer 状态搬运 | moment/momentum 与 buffer 生命周期 | [显存与重算调优](../../train-memory-recompute-tuning/SKILL.md)，保持原更新 |
| CPU 饱和/跨 NUMA | topology、线程/进程、火焰图 | rank/worker 亲和与线程数 |
| save/加载周期暂停 | staging、保存完成、I/O 与 restore | 现有异步 checkpoint 或加载优化 |
| 初始化、加载或编译占总时长较大 | 启动各阶段耗时、缓存键与命中情况 | 缓存复用、加载并行度，分别测量冷启动与缓存复用 |

CPU scope 时间下降不能直接证明设备关键路径下降；检查传输与 GPU/NPU 计算的依赖，并测量完整 step。

检查 offload 时同时核对最终 `override.imports`、实际 optimizer container 和状态所在设备。`training.enable_cpu_offload=false` 不代表没有状态交换：`swap_optimizer` 仍可能每步搬运 momentum 或 moments。尝试保留 NPU 状态时记录新增显存，并核对更新公式、状态 dtype 和逐步精度。

### Ascend 下发问题的区分实验

先按 [完整性与扰动校验](profile-validation.md)排除采集膨胀，再看实际 CANN launch/flow 与设备空隙。`Enqueue`、`Dequeue` 和其内部 launch 常为嵌套区间，不能相加。比较同名 API 在同 rank 相邻 step、或同次运行快慢 rank 中的次数、p95/max 和异常时间点；长 API 与空隙同时出现仍不证明因果。

| 假设 | 区分证据 | 最小改动及验收 |
| --- | --- | --- |
| 框架短算子下发过密 | 高频小算子序列；设备接近执行完才收到下一项，具体消费者可对应源码 | 融合/批处理或外提不变元数据；验证 launch 数、空隙与完整 step，而不是先批量调变量 |
| host 等待设备结果 | `.item()`、`.cpu()`、日志格式化、值依赖 shape/控制流对应同步和 D2H | 合并标量读取、保留设备端计算或改写不必要的值依赖；训练 loss、控制语义和规定日志指标仍完整。不是每次 `.cpu()` 都可删除 |
| 主线程或二级下发线程被抢占 | 空隙期间线程未运行、迁核、CPU throttling；同类 API 偶发长尾 | 检查允许 CPU 集合、配额及实际线程 affinity，再隔离线程/调整亲和；不能只看整机 CPU 利用率 |
| task queue 消费慢或阻塞 | Enqueue 等待与 Dequeue/launch 的时序；设备是否还有已提交工作 | 核实阻塞来源和跨流依赖；队列满可能是设备背压，不能一律提高队列等级 |
| GC、分配器或缓存开销 | GC/分配/tiling 时间与空隙对应且能重复出现 | 优先复用热路径对象或减少临时分配；改 GC/allocator 前记录 RSS 与长跑趋势，不能默认关闭 GC |

以上细分参考 msagent 的 `ascend-schedule-analysis` 方法，保留框架、CANN 和设备三层关联；内置 `host_timeline_diagnostics` 只完成其中一部分，不会自动收集 CPU 调度、Python 栈或 GC。

### 有证据后才测试运行时参数

- `TASK_QUEUE_ENABLE=2`：官方说明该等级把 workspace 等工作移到二级流水，仅在对应二进制执行场景生效；可能提高 NPU 峰值显存，多线程跨流依赖还需检查队列顺序。先确认目标版本、实际队列与编译模式，再独立 A/B。`ASCEND_LAUNCH_BLOCKING=1` 会让队列配置失效。[TorchNPU task queue](https://github.com/Ascend/pytorch/blob/master/docs/zh/api/environment_variable/op_execution/TASK_QUEUE_ENABLE.md)
- `CPU_AFFINITY_CONF`：基于容器实际允许核、NUMA 和线程争用选范围；检查 worker 及下发线程的实际绑定，不能把 `force:1` 当突破 cgroup 的办法，也不默认物理卡号等于容器 rank。细粒度绑定可能挤压 dataloader/其他线程，必须看训练吞吐与尾延迟。[TorchNPU CPU affinity](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/ENV/docs/en/environment_variable_reference/CPU_AFFINITY_CONF.md)
- `ACLNN_CACHE_LIMIT`：仅在动态 shape 导致算子信息缓存不足或重复 tiling 有证据时考虑。缓存按线程管理，增大条目会增加 host 内存；实际取值范围和默认值按部署 CANN 版本核对，不从旧手册复制。[CANN 缓存说明](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/maintenref/envvar/envref_07_0031.html)

每次只验证一个机制，参数只能作用于当前实验进程。启动前保存实际值，运行后核对行为；设置成功不能替代已生效证据。没有匹配的 host 瓶颈时，回到 [NPU 诊断入口](../../../references/npu-training-diagnosis.md)。

## 2. 小范围实施

一次改 worker/prefetch/线程/亲和等一个因素，记录 CPU、host pinned 和 NPU 峰值。保持样本顺序、token/图像关联、worker RNG、有效 token 和 loss mask。packing 改变序列/attention 语义时不能当等价性优化。

新增异步操作核对 source buffer 不被提前复用、event wait 和关闭/异常路径。不要通过减少真实数据、辅助 loss 或 checkpoint 次数提升吞吐。

系统参数默认按进程或实验目录隔离，不改共享 BIOS/OS/网络。已有 kpbot-app-tuner 仅用于已定位的系统瓶颈，遵守用户已有授权，不要求扫描全部系统方向。

## 3. 训练和生命周期验收

逐 rank 完整输入与更新核对，无 profiler 重复筛选；基线与候选采用相同的数据缓存条件，并记录实际设置。CPU 或内存变好而吞吐不变，记为局部观察，不接受性能候选。

checkpoint 测量等待 flush/completion；完整 resume 包含参数、optimizer、scheduler、RNG、sampler 和 step。异步发起保存不等于保存完成。冷启动与 warm cache、数据/保存与 optimizer 分列成本。

缓存复用须核对配置、代码与 runtime 组成的缓存键，并记录命中情况。局部开销下降后重新采集关键路径，不从缓存命中或 CPU 时间下降直接推断整网收益。

结束后恢复实验环境，仅停止本 session 已核实进程。通过项与图化/状态驻留组合仍需再验收。

PyTorch 官方 [Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)提供数据加载、传输与 CPU 调优背景；CUDA 专属参数在 NPU 上需重新确认。[有效训练时间实践](https://pytorch.org/blog/optimizing-effective-training-time-for-metas-internal-recommendation-ranking-workloads/)说明启动、保存和恢复影响总训练时间；[DCP 异步保存](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)要求关注 staging 的 host 内存和未完成保存请求。引用方法不表示当前 NPU 版本已支持该 API。
