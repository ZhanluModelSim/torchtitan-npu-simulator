# CPU affinity 扩展

CPU affinity 扩展在 Linux 上为训练进程选择 CPU 核集，在模型分配前进行宽域绑定，并可在初始化后细分运行时线程。它是显式 opt-in 功能，不是 CPU 资源隔离器，也不保证 NUMA 内存绑定或性能收益。

## 启用与关闭

当前训练脚本已经默认启用：1,turbo:auto，如果想要调整绑核模式，可以按照下面方式。
启动训练前，在 launcher 环境中选择一种配置：

```bash
export CPU_AFFINITY_CONF=1,turbo:auto
```

模式 `1` 将主线程及当时已有线程绑定到选定域，初始化结束后不细分，不启动 daemon。后生线程的最终掩码仍可能被运行时改写。

```bash
export CPU_AFFINITY_CONF=2,turbo:auto
```

模式 `2` 在同一域内按频率优先选择 main、ACL、release、watchdog 保留核，将其余核作为 worker pool，并启动后台线程处理本进程中符合规则的未管理线程。少于四核时各类型共享，且不启用 torch-npu 原生绑核开关；恰好四核而 pool 为空时，daemon 和 worker 仅退回本 rank 的保留核集，不扩展到全机。

`turbo:0-7` 或 `turbo:0,3,5` 指定优先使用的高频核，不是可用 CPU 资源配额。只有域内的这些核参与优先排序。

不配置 `turbo`，或使用 `turbo:off`，扩展不接管，原有 torch-npu 官方绑核行为保持不变。例如 `CPU_AFFINITY_CONF=2,turbo:off` 不等于关闭官方模式 `2`。`CPU_AFFINITY_CONF=0` 不启用扩展。非 Linux 主机不启用扩展。

## 探测与设备映射

按设备依次尝试 `manual → npu-smi → range fallback`，前一来源已覆盖的设备不会被后一来源覆盖。`npu-smi info -t topo` 必须在训练环境中可执行，驱动库须可加载；不可用时继续回退，不把命令缺失当作已获得拓扑。npu-smi 通过 PATH 及常见绝对路径直接调用，不使用登录 shell，避免 profile 输出污染拓扑解析。不包含 DCMI 探测层：驱动的 libdcmi 不导出可解析的探测入口，该来源在真实环境从未生效，已整体移除。

手动 `npuN:<range>` 在本扩展中使用物理设备编号，再按照 `ASCEND_RT_VISIBLE_DEVICES` 的位置转换为逻辑编号。例如可见列表为 `4` 时，`npu4:96-119` 对应逻辑设备 `0`。此解释保留现有扩展契约；与各 torch-npu/SDK 版本官方解析器的兼容性仍需版本匹配证据。

自动来源拥有全局物理设备域时，先对相同共享域按物理设备顺序分片，再过滤可见设备并重映射。全可见八卡、每四卡共享 96 核的布局仍产生每卡 24 核；单卡可见进程也取得该物理卡的全局分片，而不是整段 NUMA 域。

不使用 sysfs PCI 设备推断 NPU 局部域。CPU online、频率和 NUMA CPU 列表仍通过 sysfs 读取。无可用拓扑时的范围回退仅是 CPU 范围，不证明 NPU 局部性。

可用核集探测先按 `/proc/self/cgroup` 定位本进程 cgroup（v2、v1，回退根视图），再在进程掩码为多核时与 `sched_getaffinity` 求交：子 cgroup（Slurm/K8s）或 taskset/numactl 的限制不会被根视图的全机核集掩盖，扩展不会越权绑定其他作业预留的 CPU。单核掩码视为 torch-npu eager lazy_bind 的副作用，不作为约束。

## 局部性与独占边界

early 与 final 使用统一核集选择策略，final 只在保存的 early 域内划分保留核和 pool；即使运行时设备身份发生变化，也告警并保留 early 域。非法或缺失设备编号不会夹紧到另一张设备，直接规划改用本 rank 的频率排序 stride 份额并告警。

完整共同可见、域互不相交且 launcher 保证一 rank 一设备时，可使用对应域作为分区。隔离可见设备时，逻辑 `0` 对应的物理卡由可见列表确定，但单进程无法证明其他 rank 没有使用同一卡，因此会提示跨 rank 独占未验证。

多个 rank 共享同一设备时，保留该设备局部域并告警，不按全节点 rank/world 猜测卡内分组。launcher 应提供不相交的 cpuset 或为各进程配置明确的手动核范围。手动域重叠视为显式共享，原样保留，不静默拆分。自动域不足以分片时也保留局部性，不承诺独占。不同进程的可见拓扑、cpuset 或频率信息不一致时，自动结果不能作为跨进程隔离证明。

资源规范由调度器或 cgroup 负责。为本作业预留 CPU，确认 online 与 cpuset 一致；不要与其他作业、外部 taskset 或持续重绑线程的工具争用同一资源。扩展只扫描 `/proc/self/task`，不重绑其他进程。

## 生命周期与异常

`TrainerEx` 在模型、量化转换和 pinned pool 分配前调用 `early_start()`，初始化末尾调用 `finalize()`，关闭时调用 `stop()`。early 未启用或降级返回 `None` 时初始化末尾不重试启动，避免重复探测和重复日志。独立调用者可以使用 `start()`（early + finalize 连续执行），但此时已发生的内存分配不会得到提前绑定的效果。

full 模式依赖 Linux native TID、`/proc/self/task`、线程 comm 名和 `sched_setaffinity` 权限。多通信组下同名运行时线程（如多个 watchdog）只由第一个取得该类型保留核，其余不叠加绑定，由 daemon 归入 worker pool。daemon 启动后先将自身绑定到本 rank pool，再保留自身 TID；绑定失败告警，不让训练因该失败退出。运行时线程未找到或绑定失败按日志降级。`stop()` 可重复调用，等待超时会保留线程引用供后续清理，不宣称已经退出。

初始化异常记录 warning；early/start 的 early 阶段失败返回 `None`，finalize 失败保留 extension 对象以供清理。降级不会自动回滚已经成功设置的掩码。CPU affinity 仅限制 CPU 调度，first-touch 局部性还受内存策略和实际分配线程影响，不保证 NUMA 内存绑定，也不迁移旧页面。

## 验证边界

CPU 单测保护核集、映射、调用顺序与错误降级，mock 不代表 Linux affinity 或 NPU 实机验证。mode 1/2、全可见和每进程单卡布局的 NPU 集成测试仍需执行。

精度按[精度对齐指南](../developer_guides/numerical_alignment.md)验收：固定 checkpoint、数据顺序、seed、并行配置、dtype 和软件硬件栈，至少比较 100 step 的未截断 `loss` 与 `grad_norm`。模式 `1` 对比 `1,turbo:auto`，模式 `2` 对比 `2,turbo:auto`，并记录修改前后提交基线。当前不据 CPU 单测宣称精度通过或性能提升。
