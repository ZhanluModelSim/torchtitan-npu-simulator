# 报告与统计口径

## 输入格式与设备选择

输入至少需要一个可信来源的 snapshot `.pickle`。加载 pickle 可能执行任意代码，不要分析来源不明的文件。PyTorch、torchtitan 和 torchtitan-npu 的输入均按相同字段结构解析。顶层 `segments` 接受列表或元组，所选设备的每个 segment 必须包含 `total_size`、`allocated_size`、`active_size` 和 `blocks`。缺少必需字段时脚本会报错。缺少或没有可回放的 `device_traces` 时只能分析末态，不能给出分类激活内存峰值；格式兼容不意味着分类规则覆盖所有框架。

默认使用第一个非空 `device_traces`，可用 `--trace-index` 选择其他非空 trace；静态统计仅包含所选 device 的 segments。输出 JSON 的 `trace_index` 是原始 device 索引，可能与 CLI 的非空 trace 序号不同；缺少任何 `device_traces` 时为 `null`（仅分析末态 segments）。如果其他设备有 segment 而所选设备没有，脚本会提示可能是设备不匹配，也可能是该设备已释放所有 segment；不要仅凭零值判断末态。

## 输出文件与事件浏览

- `<prefix>_analysis.md`：先给主要占用与数据限制，再解释各条曲线、展示排查建议、类别对比和简短代码位置；底层统计放在折叠详情，不输出逐条完整调用栈。提供 `--source-review` 后合入 agent 完成的源码核验与判断。
- `<prefix>_analysis.html`：可离线打开的交互报告，包含分类曲线、分配流曲线、所选事件的内存明细、静态图片和 Markdown 报告内容。点击曲线、拖动滑块或用左右方向键选择采样事件；框选区间、滚轮和按钮缩放两个同步的图表，图例可控制曲线显示。大 trace 的交互点与 CSV 使用相同的降采样结果，不能选择未保留的事件，也不保证保留各流独立峰值。`--no-plot` 不生成静态 PNG，HTML 中仍保留交互曲线和报告。
- `<prefix>_timeline.csv`：按 allocator event 的曲线数据，包括 `reserved_bytes` 和 `reserved_gib`；大 trace 使用 min/max envelope，同时保留 active、reserved 和每个类别自身高水位的 event。reserved 历史不可用时，对应列留空。
- `<prefix>_timeline.png`：从零起点显示权重基线和分类激活内存类别的堆叠图；Overview 叠加深红色实线 `PTA reserved`，下方显示分类激活内存类别阶梯曲线及小量级类别的独立纵轴放大图。图中文字使用英文和 Matplotlib 自带的 DejaVu Sans，不依赖系统中文字体；Markdown 报告保留中文。
- `<prefix>_analysis.json`：程序化结果，便于跨 step/rank 汇总，并保留完整分配栈供按需排查。`oom_events` 保存每次失败请求、原始 trace 索引、可选 `device_free`、申请栈及 `state_before`（分类激活内存、基线加回放估计、reserved、已观测等待释放量和最多 20 笔存活分配）。

按流曲线统计 trace 内 `alloc` 事件的流归属，在 `free_completed` 时从原分配流扣除；`free_requested` 尚未释放。事件没有流标识时归为「未知分配流」，权重基线没有可靠的历史流归属，不计入任何流。各流之和对应回放的分类激活内存，不是各流的 reserved 或设备总占用。流标识本身不能证明计算、通信或任务类型。

OOM 诊断点即使降采样也保留在 CSV/HTML，可在交互明细中查看失败申请；Markdown/HTML 正文另列失败前状态与前 5 笔大分配。OOM 不计为成功分配，不改变 active 或 reserved。`device_free` 缺失时留空，不将 `addr` 解释为申请地址或设备空闲量。失败前状态来自前序事件回放，可能缺少 history 开启前的占用；不能用清理后的最终 segments 代替，不能据此直接判断碎片或泄漏。

## 曲线与 reserved 历史

中文报告统一称 allocator 的 active 为「激活内存」，例如「记录期间的激活内存峰值（估计）」和「快照结束时的激活内存」。激活内存包括权重、梯度、优化器状态、激活张量和临时缓冲区，不等同于模型的激活张量，也不代表设备总占用。分类激活内存不包含单列的权重基线。`forward_working_set` 在报告中称为「前向计算内存」，包含前向与 loss 路径的激活、输出和临时量。不要将事件序号说成经过的时间；源码核验文档沿用同一表述，数值和统计口径保持不变。

曲线横轴是 allocator event index，不是 wall-clock；包含 `alloc`、`free_requested`、`free_completed`、`segment_alloc/free/map/unmap` 以及不改变内存状态的 `oom` 诊断点，使 segment 变化与 active 曲线对齐。CSV 还保留原始 device trace 中的 `trace_event_index`，便于和包含 `snapshot` 等其他事件的原始序列对齐。snapshot 没有逐 event 时间戳时，不要把横轴换算成秒；如果另有 profiler 时间边界，应在报告中单独说明映射口径。配色固定：checkpoint 为粉色，FSDP all-gather 为绿色，优化器为橙色，梯度为蓝色；默认不使用灰色。曲线、图例线段、峰值参考线和网格线统一使用实线，通过颜色区分类别。图例显示完整 trace 上各类别的高水位，极小的非零类别使用 KiB/B，零值类别不进入图例。各类最大值不一定同时出现，不能相加当作总峰值。

`PTA reserved` 表示所选 device 的 allocator 持有量，包含 active 和缓存，不与类别堆叠相加，也不代表设备总占用。起点由最终 `segments[*].total_size` 之和减去 segment 事件的净变化反推，再按事件回放；普通 segment 的分配/释放和 expandable segment 的映射/解除映射均计入。JSON 的 `reserved_history` 保存起点、末态和记录区间高水位。缺少 segment 事件，或回放出现负值、无效大小时，不把末态值铺成历史曲线，仅以 `PTA reserved (final)` 点标出末态并在报告中说明。segment history 丢失仍可能影响曲线准确性；外部权重基线覆盖不改变 reserved。

图例采用短名称 `Weight`、`Optimizer (state + workspace)`、`Gradients`、`Token dispatch buffer`、`FSDP buffer`、`Activation ckpt` 和 `Forward compute memory`，报告保留详细类别名。`Weight` 的推断或外部覆盖来源放在图下注释；`Gradients` 包含归约 buffer，`FSDP buffer` 指参数 gather/unshard/reshard/prefetch buffer，`Activation ckpt` 指激活检查点路径的分配，包含前向工作区。`Token dispatch buffer` 包含 token 分发、合并与通信 buffer，不限定 MoE 或 EP，也覆盖本地路由和 attention token dispatcher。

JSON 的 `curve_analysis` 提供逐曲线的含义和量化观测；`timeline.category_peaks` 保存全量回放的类别高水位与 event，`timeline.category_dynamics` 保存出现、回零、峰后最低和末态等全量事件统计。不要从降采样曲线重新推算精确次数或训练阶段。`diagnostics` 保存覆盖量、回放差值和带依据的检查建议；归类覆盖率只表示命中规则的字节比例，不表示归因准确率。

`top_final_allocations` 来自最终 segments；未经核对的回放末态记录另存 `top_replay_final_allocations`。`snapshot.inactive_cache_percent` 表示 inactive/reserved，旧键 `fragmentation_percent` 仅作为兼容别名保留。`timeline.phases` 是按采样点划分的 event 区间，不表示训练阶段。

snapshot 结束时的最终 active 以 `segments[*].blocks` 为准，包含 `active_allocated` 和官方的 `active_awaiting_free`，并兼容旧别名 `active_pending_free`；等待释放块保留在类别与分配明细中。如果 trace 在最后一个 allocator event 前结束，replay map 可能仍保留已经变成 inactive 的 workspace，报告会列出核对前的数值及与最终 segments 的差值。此类不一致也限制分类激活内存峰值的可信度，不能仅修正最终值后宣称整条曲线精确。

## 核验源码与有效配置

先读取 JSON 中的 `dynamic_peak.top_allocations`、`top_final_allocations` 和实际分配栈，再定位采集时所用版本的源码与有效配置。优先查主要峰值贡献、大块末态驻留、较大的类别自身峰值和未归类分配；其余曲线可引用共用实现，不为每个类别重复长调用栈。

至少核对以下与实际观测有关的内容：

- **参数与梯度：** 实际参数 shard、dtype、共享 storage、梯度累积和清零位置，以及 FSDP/TP/EP 等分片方式。只在信息齐全时计算 `numel × element_size`，区分请求字节、allocator 对齐、通信副本和重复引用，不能机械套用固定的「参数量倍数」。
- **优化器：** 实际算法、状态初始化时机、状态 dtype、分片/卸载配置及 bucket 或更新工作区。区分持久状态、更新期间临时量与 host 占用，核对首步和稳态是否不同。
- **激活与计算工作区：** 实际 microbatch、序列长度、shape/dtype、启用的算子实现，以及 activation checkpoint 范围、保存与重算位置。栈中出现 checkpoint 不等于该类别全是保存激活；普通 backward 也不能准确区分梯度与临时量。
- **参数聚合与 token buffer：** 实际参数分组、预取和释放位置，token 分发/合并方式及并行配置。区分本地路由、跨卡通信和可重叠存活的多个 buffer；单卡栈名不能证明发生了跨卡传输。
- **未知占用与回放差异：** 无栈分配、未匹配事件、pending free 和 allocator cache 的证据。无法对应源码的部分保留未知，不按张量大小、模型名称或相邻曲线猜用途。

核验结果以紧凑表格或相应曲线下的短段落呈现：

| 观测占用 | 实现与实际配置依据 | 预期生命周期 | 本次判断与缺口 |
| --- | --- | --- | --- |
| 类别、bytes、event 或末态 | 文件路径、符号/行号、版本及相关有效配置 | 创建、复用、保存、释放或卸载时机 | 与预期一致 / 需要进一步核对 / 证据不足，并写明依据 |

源码位置须可复查，不能仅引用分类器规则作为模型实现证据。配置文件存在不代表运行时生效；结合启动命令、配置展开或日志确认 override、checkpoint 和卸载路径。采集源码与当前 checkout 不一致时，使用对应版本核验或明确标记版本缺口。资料不足不妨碍完成其他分析，但不能将缺少核验的项目写成「合理」。

## 比较同阶段趋势

同一运行连续导出的 snapshot 通常包含从 history 开始到当前 step 的累计 trace；其分类激活内存峰值是截至该步的高水位，不是该步独立峰值。需要独立 step 峰值时，使用已验证的训练标记、profiler 边界或相邻快照的公共 trace 前缀确定区间，并保留区间开始时的存活分配，不能把每段初始 active 清零。无法确定边界时，仅报告记录范围内高水位和各快照末态。

区分以下现象，不从一条上升曲线直接下泄漏结论：

| 观测 | 判断要求 |
| --- | --- |
| reserved 增长而同阶段 active 稳定 | 可能是缓存扩张或新的分配规格；核对 segment 与输入变化，不能仅据 reserved 判泄漏或碎片 |
| 首步 active 上升，后续同阶段稳定 | 核对优化器惰性初始化、梯度 buffer、预热和缓存创建源码；有匹配证据后才解释为正常持久量 |
| 类别周期性达到峰值后回落 | 与源码释放/复用位置核对；不能只凭回落就排除其他类别或更长运行中的泄漏 |
| 预热后相同阶段 active 或某类驻留量连续增加 | 排除输入变化、合法状态增长、梯度累积、pending free 与采集差异后，标为泄漏嫌疑；沿新增存活分配和引用持有路径继续定位 |

必须分别回答「当前是否存在可疑保留量」和「证据是否足以证明泄漏」。单个 snapshot、少量 step 或缺失阶段边界时，明确范围；可写「在已比较的同阶段快照中未见持续增长」，不能扩写成「模型无内存泄漏」。

## 验证优化假设并完成报告

依据主要瓶颈选出最值得验证的少量改动，每项写清「观测与实现依据 → 一个可控改动 → 目标指标 → 代价与判定方式」。例如实际存在的大临时量、重叠存活的参数聚合 buffer 或首步状态初始化可成为检查对象，但不能只按类别名罗列建议，也不能重复推荐已启用的 checkpoint/offload。

对照实验固定设备、版本、输入与有效 batch；改变 microbatch、序列长度、分片或 checkpoint 时说明不可避免的条件变化。比较同阶段的 active/reserved、记录范围内总峰值与目标类别占用，并检查 loss/grad_norm、吞吐和通信/卸载开销；需要判断设备总占用时补独立设备测量。未运行的改动标为待验证，不承诺节省字节或把分类变化当作收益。

将已完成的源码与配置核验、同阶段趋势、合理性/泄漏判断及优化实验写入 `source_review.md`，通过 `--source-review` 重新生成最终报告。JSON 的 `source_review` 保存来源路径与内容；未提供时，脚本明确标记源码未核验。该入口只合入文本，不执行或验证其中的结论，不能用空模板或通用建议代替实际核验。核验文档中的相对链接应以最终报告所在目录为基准，合入后检查链接有效。保留原始量化产物和核验文件，使报告可复现。

## 分类规则和边界

默认按规则顺序匹配分配调用栈；每个 allocation 只进入一个类别。框架规则可要求同一 frame 的文件上下文，并在回调边界停止向外匹配。优先使用 alloc event 的 frames，缺失时仅用最终仍存活的同一次分配对应的 segment frames 补齐。free event 的 frames 可能记录释放位置，不用于分配归因；两处均无栈时保留为未知。当前类别包括：

- `gradient`：具有 PyTorch FSDP、autograd 或 DDP hook 同帧证据的梯度与归约 buffer。`post_backward` 使用完整名称匹配，避免把自定义算子的同名后缀误判为 FSDP 梯度归约。只有一般 backward 栈时不能精确区分参数梯度与临时量。
- `optimizer_state`：`optim/`、`optimizer.py`、Muon 和 optimizer reshard 等优化器执行路径，包括状态初始化、swap bucket 和临时工作区。遇到 forward/backward/closure 边界停止向外匹配，避免把优化器回调中的模型计算归入此类。不能把全部字节当作持久优化器状态或 host/offload 状态大小。
- `fsdp_communication`：操作名与 PyTorch FSDP 文件证据位于同一 frame 的参数 `all_gather`、unshard、reshard 和预取 buffer。普通 gather、数据预取或其他框架的同名函数不能直接归入此类。
- `moe_communication`：保留此机器可读键，图例标为 `Token dispatch buffer`，报告标为「Token 路由和通信」。覆盖 token dispatcher 的 `all_to_all`、token exchange、dispatch/combine 和 gather 工作区，也可能来自 attention token dispatcher；不能一概称为 MoE 通信。单卡本地路由命中此类不证明实际发生跨卡通信。
- `activation_recompute`：PyTorch checkpoint 实现中的非重入 `recompute_fn` 或重入 backward 重计算 working set；不把普通 CUDA graph replay 归为激活重算。
- `activation_checkpoint`：PyTorch activation checkpoint 调用路径的 live tensor，包含前向临时工作区；不能把全部字节解释为保留到反向的 checkpoint 输入。磁盘 checkpoint、普通 `save_for_backward` 不能证明启用了激活 checkpoint。
- `backward_intermediate`：autograd/backward 的临时 working set。
- `forward_working_set`：明确的 `forward` 或 cross-entropy 分配，包括前向激活和临时结果；不代表所有字节都会保存到反向。
- `workspace_unknown`：没有 Python 调用栈的激活内存分配；它不等于 NPU driver 固有占用。
- `other`：有调用栈但没有命中规则的 allocation。

使用 `--rules category_rules.json` 指定自定义有序规则。规则文件会替换默认规则；规则 `name` 不能与内置类别或固定曲线键冲突（`weight_baseline`、`workspace_unknown`、`other`、`active`、`reserved`、`baseline`、`active_estimate`）。

`category_rules.json` 示例：

```json
{
  "rules": [
    {
      "name": "custom_kernel",
      "label": "自定义 kernel",
      "plot_label": "Custom kernel",
      "color": "#7b3294",
      "names": ["my_kernel"],
      "files": ["my_backend/memory.py"]
    }
  ]
}
```

`names` 匹配 frame name 子串，`files` 匹配 filename 子串；匹配不区分大小写，规则顺序决定优先级。可选字段：

- `plot_label`：图中的 ASCII 标签，独立于报告使用的 `label`。未设置时尝试使用 `label`；包含非 ASCII 字符时回退到类别 `name`。非 ASCII 类别名和图片前缀使用转义表示，避免缺失字形。
- `exact_names`：按完整 frame name 匹配，适合区分 `backward` 和 `forward_backward_step`。
- `required_files`：仅检查文件匹配的 frame，要求操作和框架证据位于同一 frame，不能用外层框架文件为内层无关操作背书。
- `stop_names`：调用栈由分配位置向外扫描，遇到指定完整名称后停止；适合排除 closure 外层优化器 wrapper。

不要仅凭模型目录、FSDP 公共文件或 autograd 的 `apply` 就判定通信或反向。自定义类别会自动出现在报告、CSV 和曲线中，不需要修改脚本主体。第三方框架缺少默认规则证据时，保留为较宽的前向、反向或其他类别；分析器能读取 snapshot 不等于每个 tensor 都能准确归类。

## 权重基线的处理

memory history 常在模型初始化之后开启，因此 trace 可能没有权重 alloc event。脚本默认把 snapshot 结束时 `active_allocated`、`frames=[]` 且地址未出现在 trace 的 block 汇总为 `weight_baseline`，同时在报告中标明这是推断值，可能混入没有调用栈的其他持久 allocation。若已知参数 shard 的准确 allocator bytes，使用 `--weight-baseline-bytes` 覆盖并保留外部依据。

trace 内产生的无栈 allocation 属于无法归类的激活内存类别，不能因为最终仍存活就当作全程存在的权重。报告必须区分：

```text
PyTorch reserved  = segment total_size
PyTorch allocated = 当前 active_allocated bytes
PyTorch active    = active_allocated + active_awaiting_free（兼容 active_pending_free）
PyTorch inactive  = reserved - active
设备总占用       = allocator + driver/CANN/HCCL/workspace 等 snapshot 外部部分
```

不要把 `reserved + 固定 driver 数值` 写成严格恒等式；外部基线只能来自同设备的独立测量。
