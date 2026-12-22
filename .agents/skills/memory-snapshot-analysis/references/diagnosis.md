# 训练内存问题定位流程与常见问题

snapshot 用于确定「哪些分配同时占着内存、从哪里申请、何时请求释放或完成释放」。占用是否必要、哪个对象持有引用、是否存在泄漏，需要结合源码、有效配置和同阶段对照。allocator 的「激活内存（active）」包含权重、梯度、优化器等，不等同于模型激活张量。

## 1. 先按现象选择采集区间

| 现象 | 先查什么 | 需要保留的区间与材料 |
| --- | --- | --- |
| 初始化或加载失败 | 参数实际 shard、dtype、加载/转换副本 | 初始化前开启 history，保留失败申请栈、加载配置和设备占用 |
| 首个 optimizer step 失败 | 状态惰性初始化与更新临时量 | 覆盖第一次更新，条件允许时另采预热后的更新作对照 |
| 每步固定阶段失败或峰值高 | 同时存活的大分配及其创建/释放位置 | 覆盖峰值前后；用日志或 profiler 确认阶段，不按曲线形状猜测 |
| 运行较久后增长或失败 | 同阶段 active、pending free、reserved 的变化 | 预热后至少多个同阶段快照；记录输入 shape、梯度累积和 capture/pool 变化 |
| 只在保存或评估失败 | 参数聚合、dtype 转换、输出缓存与异步任务 | 覆盖保存/评估区间；普通训练步不能代替该现场 |
| 设备占用高而 snapshot 小，或 CPU OOM | 分配器外部占用、其他进程、RSS、容器限制 | 同时保留设备/进程内存、主机 RSS、退出原因和数据队列配置 |

已有现场先分析。需要重新采集时，核对实际运行的 PyTorch、torch_npu/CANN、模型代码版本、rank/device、并行配置、dtype、microbatch、序列长度、重计算和卸载配置。采集授权与设备资源按运行环境约定执行，分析文件本身不代表已获训练授权。

在目标区间前开启 history，按现场事件量设置容量。OOM 后尽早导出，避免先清缓存、删除对象或退出进程而丢失现场；具体采集与 OOM 捕获接口须核对已安装的后端版本。保留原始 snapshot、启动命令、配置、日志和文件 hash。profiler 仅补采短窗口，另保留未启用 profiler 的内存基线，它可能改变张量生命周期。

### torchtitan 采集示例

已有 snapshot 时先分析，同时从配套日志和仓库定位采集时的代码版本、实际配置、训练入口与采集位置。需要采集时，先确认训练入口实际使用的 Python、PyTorch、torch-npu 和 torchtitan 版本；`python3` 与 `torchrun` 的解释器可能不同。通过启动环境选择正确解释器和 CANN，不为采集而修改训练实现。

TorchTitan 0.4.0（当前 `master`）通过 Python recipe 返回 `Trainer.Config`，启动脚本仅接受 `--module`、`--config`、`--override`、`--comm-backend`、`--output-dir`、`--resume-step` 和 `--print-config`。采集内存快照时，在对应 Python recipe 工厂（或临时包装函数）中开启快照字段，再通过 `scripts/run_train.sh` 启动：

```python
config.training.steps = 5
config.profiler.enable_memory_snapshot = True
config.profiler.memory_snapshot_freq = 1
config.profiler.save_memory_snapshot_folder = "profiling/memory_snapshot"
```

```bash
MODULE="<recipe_module>" CONFIG="<recipe_config>" NGPU=2 \
  bash scripts/run_train.sh --output-dir outputs/memory-snapshot-validation
```

若目标仓库仍使用旧版分层 CLI 参数（如 0.3.0），沿用对应版本的 `--training.steps`、`--profiler.enable-memory-snapshot`、`--profiler.profile-freq` 与 `--dump-folder` 参数。

运行前检查目标模型的 tokenizer、数据集和 checkpoint 是否匹配。NPU 环境按入口提供 `ASCEND_SET_ENV_PATH`、recipe 中的 `hf_assets_path` 和新的空输出目录，并确认设备可用；CUDA 环境沿用其训练入口。单机 rendezvous 因主机名解析停滞时，可核实 torchrun 的 `PET_LOCAL_ADDR` 支持后使用回环地址。torchtitan snapshot 位于输出目录的 `profiling/memory_snapshot/step_*` 下（发生 OOM 时转储到 `step_*_exit`）。静态 PNG 绘图依赖独立安装的 `matplotlib`；缺少 `matplotlib` 时可传 `--no-plot`（仍生成 JSON、CSV、Markdown 和交互式 HTML）。其他 PyTorch 框架沿用自身采集接口，只要输出包含兼容的 `segments` 和 `device_traces` 即可分析。先保留原版脚本、日志和产物，再用同一批 snapshot 比较分析器修改；重复采集的差异不能直接当作分析器修复收益。

## 2. 先确认统计能支持什么结论

按 [SKILL.md](../SKILL.md) 的命令生成 JSON、CSV、Markdown 与 HTML 后，检查：

1. **设备与区间。** `trace_index` 是原始 device 索引；确认 segments 属于同一设备，历史是否累计、截断或重置。仅有末态时不报告历史峰值。
2. **回放一致性。** 检查 `replay.unmatched_free_completed`、`duplicate_alloc` 和 `final_active.replay_minus_segment_dynamic_bytes`；没有未配对事件也不能证明历史完整。区分请求值和对齐后的 block 大小，不用末态差值修补整条曲线。
3. **统计口径。** active 包含等待释放块；`free_requested` 不扣除，直到 `free_completed`。`reserved − active` 是 inactive cache 的线索，不是碎片率或泄漏量。
4. **事件对应。** CSV/HTML 的 `event_index` 只包含支持的回放事件及 OOM，`trace_event_index` 对应原始序列。没有时间戳时不报告持续毫秒数，没有阶段标记时不声明训练阶段。
5. **比较条件。** 多步比较须固定运行、rank、输入规模、有效 batch、阶段与预热状态。累计 history 的高水位不能当作某一步峰值；切分区间时须保留起点存活分配。

报告分清直接观测、结合上下文的推断与尚缺证据。单个 snapshot 无法给出完整 Python 引用持有关系，也无法覆盖设备接口直接申请的全部内存或全部 CPU 内存。

## 3. 从总峰值或失败申请反查

普通峰值从 `dynamic_peak.event_index`、`by_category`、`top_allocations` 入手，在同一事件核对大分配、申请栈、分配流与实际源码。各类别自身最大值不能相加；减少某类自身峰值，也未必减少总峰值。

OOM 优先查看 `oom_events`，不要用可能经过清理的最终 segments 代替现场：

- `requested_bytes` 是失败申请，不计入成功分配或 active；`device_free_bytes` 只来自事件的 `device_free`，缺失时为 `null`。
- `state_before` 关联失败前的分类占用、基线加回放估计、reserved 和已观测等待释放量。`top_allocations` 附地址、分配事件、流、等待释放标记和申请栈。
- 无前序 history 时，回放可能没有初始驻留量；推断/外部基线仍有其原有假设，已观测等待释放量不是完整测量。reserved 历史无效时为 `null`，不会将末态值铺到失败现场。
- 所有 OOM 点在降采样后保留，可在 HTML 选择；JSON 保留每次 OOM 的信息，Markdown/HTML 正文显示现场摘要。

同一地址可能被重复使用，定位时结合分配事件区分实例。当前尚未重建失败时的完整 segment/block 布局、pool 或可复用块，不能据 `reserved − active` 或 `device_free` 单独判定碎片。

## 4. 常见问题及定位方法表

下表是核验路径，优化方向均为待对照的候选项。脚本负责量化；表中的生命周期、引用、训练阶段、shape 和跨 rank 判断仍需人工或额外工具。

| 问题 | snapshot 先看什么 | 确认原因还需什么 | 候选改动与验证重点 |
| --- | --- | --- | --- |
| 权重、梯度、优化器本身放不下 | 预热后同阶段固定占用和主要常驻分配；不能把全部无栈分配当权重 | 参数 shard、dtype、共享 storage、状态初始化和卸载代码 | 对主要状态评估分片/卸载；比较总峰值、通信/传输与吞吐，精度变化须验数值 |
| 保存到反向的模型激活过多 | 前向申请、到反向仍存活的大块；checkpoint 栈不能单独证明保存激活 | shape、microbatch、序列长度、saved tensor 和重计算范围 | 缩小 microbatch、调整重计算或卸载；固定有效 batch，比较峰值、吞吐与数值 |
| 单算子临时峰值过大 | 峰值附近突增并很快释放的 logits、loss、转换或布局副本 | 实际算子实现与 shape/dtype；必要时短窗口 profiler | 分块、融合、减少副本；检查总峰值与数值，增加 checkpoint 未必减少瞬时工作区 |
| 优化器更新出现额外峰值 | 自身高水位、总峰值贡献和末态分别比较 | 区分首次初始化的持久状态与每步更新临时量，核对 foreach/fused 实现 | 改更新实现或 bucket 粒度；比较更新阶段、持久量、总峰值与吞吐 |
| FSDP 聚合/预取重叠过多 | 多个 gather buffer 与模型激活、梯度是否同时构成总峰值 | FSDP 参数分组、预取、reshard 配置与 profiler | 调整分组、预取或重新分片；比较总峰值和通信等待，流号不证明通信角色 |
| MoE、流水线或 rank 间不均衡 | 同逻辑阶段的各 rank 峰值和类别；单 rank 只说明局部 | expert token 数、padding、参数/层布局及路由配置 | 调整均衡和并行布局；比较各 rank 峰值与吞吐，capacity/drop token 改变训练行为 |
| 张量或计算图持续保留 | 预热后同输入、同阶段 active 持续增长，新增且未释放分配的申请栈 | 排除正常初始化/缓存/累积，检查列表、hook、闭包、缓存和引用循环 | 修复持有引用；记录数据按需求转标量或 CPU，`detach()` 不会移出设备；比较多步趋势与数值 |
| 缓存扩张或碎片嫌疑 | OOM 请求、reserved/active、segment 事件；差额大只算线索 | 失败时块布局、可复用大小、分裂块及 stream/pool 约束；当前脚本尚不重建 | 先评估长度分桶、减少分配规格和 buffer 复用；有证据后再试后端支持的分配器选项 |
| 跨流导致延迟释放 | `free_requested` 到 `free_completed` 的存活重叠，`active_awaiting_free` 末态块 | 异步任务、跨流依赖与生命周期管理源码 | 减少不必要并发、调整释放时机；同步仅作诊断对照，不随意移除正确性依赖 |
| 图捕获、新 shape 或 pool 增长 | 同阶段增长是否伴随新 capture/shape/pool | 图、输出对象和 pool 生命周期及后端能力 | 控制 shape/capture 数量；仅在执行顺序与生命周期允许时共享 pool，比较增长是否停止 |
| checkpoint 保存或评估 OOM | 目标阶段完整参数聚合、转换副本或输出缓存 | 保存/评估入口、异步并发和梯度记录设置 | 分片保存、分批转换、限制并发或输出保留；比较该阶段峰值及保存/评估正确性 |
| 分配器外部占用或 CPU OOM | snapshot 与独立设备/进程统计的覆盖差异 | 其他进程、runtime/通信资源、RSS、容器限制、DataLoader 和 host buffer | 按外部证据修复；不把差额直接归给 HCCL/NCCL，不将 CUDA 选项照搬到 NPU |

`empty_cache()` 只能释放可回收的缓存，不能释放仍在使用的张量。分配器参数、host 采集和图池能力均须按实际 PyTorch/torch_npu/CANN 版本核实。

## 5. 将假设变成可验证的改动

每项建议按以下形式记录，选对当前总峰值有贡献且证据最充分的一项先验证：

> 实际观测（bytes、event、rank、范围） → 代码与有效配置依据 → 待验证原因及证据缺口 → 单一改动 → 同阶段 active/reserved、总峰值、吞吐和 loss/grad_norm 对照。

保留未启用改动的基线与原始量化产物。缺少数据时写明未验证，不能把分类改变当作内存收益。最终首页回答：主要问题及证据程度、峰值位置及同时存活构成、观察范围内是否持续增长、最优先验证的改动及代价。完整调用栈放在按需展开的 JSON，正文只保留关键位置。

## 格式与行为依据

- [PyTorch memory snapshot 与分配器覆盖范围](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)
- [torch_npu snapshot 格式与后端实现](https://github.com/Ascend/pytorch/blob/master/torch_npu/npu/memory.py)
- [PyTorch CUDA 内存管理与图池](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)
- [Activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)
- [引用循环与内存保留](https://pytorch.org/blog/understanding-gpu-memory-2/)

CUDA 文档用于解释对应后端的机制；NPU 是否具有相同行为仍以实际安装版本为准。
