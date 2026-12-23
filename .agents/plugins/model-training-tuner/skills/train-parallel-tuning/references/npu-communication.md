# NPU 通信等待、传输与 MoE 负载诊断

当 HCCL、dispatch/combine 或 overlap 成为候选时读取。先通过 [profiling 完整性校验](../../train-profile-analysis/references/profile-validation.md)，再按同一次 run、step、通信域、collective 实例分析；不能把耗时最长的 rank 直接认定为慢卡。

## 1. 先确认可观察的内容

读取 `profiler_info*.json` 的采集级别，检查 DB 表/列或 JSON 字段的实际内容。DB 优先使用 `CommunicationGroupMapping` 还原 group 与 rank set；text 则使用通信域文件。域内 rank、global rank 和设备号分别记录，不能凭算子名称后缀猜 TP/EP。

Level0 缺少可靠的通信小任务带宽、链路和对端信息；即使表存在，默认的 0 值也不能当成实测。需要这些指标时才补短窗口 Level1。2026-10-22 查阅的官方说明还明确：Ascend 950 的 CCU 场景无法取得通信矩阵和算子带宽。这属于采集能力限制，不能通过反复解析或重采承诺补齐。按目标工具版本复核。[msprof-analyze 集群分析说明](https://github.com/Ascend/msprof-analyze/blob/master/docs/en/user_guide/cluster_analyse_instruct.md)

多卡大 MoE 场景下若仅对部分 rank（如 `profile_ranks=[0]`）采集 Level1 profile，开启在线同步解析（`enable_online_parse=True`）可能在采集步末阻塞被采 rank 数十至上百秒，导致其余未采 rank 进入下一步 collective 后撞上 ProcessGroup watchdog 超时（`SIGABRT`）；此时优先改为离线解析（`enable_online_parse=False`，训练结束后离线执行 `analyse`）。

DB 可查 `ClusterCommunicationTime`、`ClusterCommunicationBandwidth`、`ClusterCommunicationMatrix`；小任务下钻使用存在且有效的 `COMMUNICATION_TASK_INFO`。先列 schema 与单位再查询，字段缺失标未知。P2P 的 receive 等待和 pipeline bubble 单独处理，不套 collective 的到达规则。

## 2. 选择实例，沿等待链回溯

从暴露关键路径选择少数实例，排除 `Total Op Info` 等汇总行。对每个实例形成下表；跨设备时间戳须有校准依据，否则仅比较同 rank 相对阶段位置和已有工具对齐结果。

| rank / group / step / op 序号 | 前序计算或 copy 完成 | 入通信时刻 | elapsed / wait / transit | 消息大小、链路 | 后续消费或阻塞 |
| --- | --- | --- | --- | --- | --- |

- **到达偏斜支持等待假设**：先到 rank 的等待较长，某 rank 较晚进入，且能追到它之前较慢的 GEMM、路由、数据准备或 H2D。最长通信耗时可能属于先到的正常 rank；优化对象是造成晚到的前序链。对晚到卡的 `Free` 气泡，进一步按 gap 分布拆分为**大量亚毫秒（`< 0.5 ms`）细碎空闲**（指向 Python eager 下发 / Host 调度瓶颈，可联动图编译或图捕获）与**毫秒级成块空闲**（指向 D2H 同步如 split `.tolist()`、同步小 `all_reduce` 硬屏障或数据加载阻塞），并结合各 collective 类型的独立掩盖率（`overlap%`）落地具体优化，避免只停留在定性归因。
- **传输慢待验证**：到达差异不足以解释耗时，且同 collective、相近消息、同类链路的 transit/bandwidth 仍异常，再检查矩阵中的方向、对端、retry/relay 和同时发生的访存任务。
- **混合原因或证据不足**：同时记录等待和传输因素；先验证能分离的因素。Notify Wait 包含协议依赖，不等于对端计算慢；减去 wait 得到的数也不自动等于纯网络耗时。

这是对 msagent「先等待、后传输」方法的迁移；本页可独立执行。存在外部 checkout 时，再按 [msagent 复用说明](../../train-profile-analysis/references/msagent-methods.md)检查 `skills/profiler/ascend-communication-analysis/` 的字段和脚本适配范围，不要求其专有 MCP 存在，也不照搬历史设备的固定 GB/s 阈值。

## 3. 用反例区分链路慢与 overlap 争抢

保持 collective、group、dtype、消息大小、路由和确定性要求一致，比较训练原路径与仅缩小一次预取/overlap 窗口的诊断副本。观察通信自身耗时、被重叠计算的耗时、暴露尾部和无 profiler step：

| 结果 | 支持的解释 | 下一候选 |
| --- | --- | --- |
| 孤立通信正常，与 GEMM/搬运并发时双方都变慢 | 共享 HBM/片上资源争抢，尚不能断言链路故障 | 降低在途深度、换就绪边界、限制同时参与的桶 |
| 同链路同尺寸的孤立通信也持续偏慢 | 链路/算法/映射候选，需拓扑及错误计数佐证 | 在空闲且授权的资源上做匹配消息的 HCCL 微基准 |
| 通信累计时间下降，但 step 不变或更差 | 原通信已被隐藏，或新增就绪等待/峰值抵消收益 | 回退；保留原关键路径证据 |
| 仅 profiler 中变慢 | 采集扰动候选 | 降低采集负担，与原无 profiler 测量核对 |

扩大 overlap 也可能竞争访存资源；重叠比例本身不是优化目标。上述对照用于证伪，临时串行化不能作为最终性能配置。HCCL 微基准只解释该消息和拓扑，不能替代真实训练。

区分「算法在哪里展开」与「数据通过什么引擎搬运」：HOST/AI_CPU/AIV 等展开方式不能直接当成 SDMA/RDMA 链路类型。若考虑 AIV 类路径，需检查该版本产品/collective/shape 的支持及对 Vector 计算资源的占用；不能将少量通信的收益推广到整个 MoE。[HCCL 展开模式文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1beta1/maintenref/envvar/envref_07_0096.html)

## 4. MoE 不能只有 EP 通信占比

按实际层与 step 收集各 expert 的有效 tokens、padding 后 tokens、所属 rank、dispatch/combine bytes、GMM 时间、峰值和下一次入通信时刻。token 数是路由指派数，包含 TopK 复制；对照 router 的有效指派/丢弃规则做守恒检查，不把原始输入 token 数当其总和。

报告每层 `max/mean`、分位数和零 token expert 数，同时列 rank 汇总。比例仅用于排序，结论依赖与 GMM/峰值/晚到的关联：expert 局部偏斜、多个热 expert 同 rank、单个大报文或全 rank 分片过细，需要不同候选。路由索引下载 CPU 造成同步时，先交给 host/算子诊断；增加 EP 未必减少这部分成本。

在保持 token、路由权重及更新语义下，依次评估已有 grouped GEMM/permute 实现、独立 metadata 与 activation 通信的就绪边界、已有 expert placement/dispatcher 方案。改 placement 要处理 optimizer 与 checkpoint；分块 overlap 要验证每块顺序、空块和 workspace，不能为了并行把 GMM 切得失去计算效率。MindSpeed 的 Allgather dispatcher 实践说明了行索引替换和独立通信重排的机制；其参数仅属于对应 MindSpeed 分支，当前训练仓必须找到等价调用链再实施。[官方实践](https://github.com/Ascend/MindSpeed/blob/master/docs/zh/features/megatron_moe/megatron-moe-allgather-dispatcher.md)

不把强制均衡、丢 token、改变 capacity/TopK/辅助 loss 作为等价性能优化。受支持的路径改变后重新观察真实不均匀路由；均衡合成数据只适合局部诊断。

## 5. 候选必须能被否定

在 `plans/<ID>.md` 与 `attempts/<ID>/parallel-plan.md` 中记录所选实例的等待链、可观察字段、受影响的通信域，以及「预期哪个区间缩短、什么结果会否定解释」。例如增加 FSDP prefetch 需看到参数更早可用且消费等待缩短；只有 all-gather 更早出现、同时峰值和 GEMM 耗时增加，不能判成功。结果沿用主流程数值、显存峰值和重复测量要求，不另设固定百分比门槛。
