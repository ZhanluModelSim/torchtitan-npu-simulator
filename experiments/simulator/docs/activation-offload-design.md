# 激活 offload 执行图设计与真实捕获核对

本功能将激活卸载计划显式写入训练执行图。训练 simulator 在通信视图上插入激活传输与等待依赖，并修正静态显存；平台提供传输耗时、资源与 DES。沿用 `memory_offload_ac_saved_tensors=True` 启用。优化器卸载使用[独立计划](optimizer-offload.md)；本仓不执行真实设备 copy。

## 层边界与使用事实

### 层、head 与 MTP

以下顺序来自当前模型调用链；新模型应重新核对，不按层名排序假设执行窗口。

- 普通 DeepSeek 的 F 顺序是 decoder layers → hc_head → norm → 分块 lm_head/loss。8 次 lm_head 前向和对应反向交错发生在 **F 图内**。B 图从 norm/hc_head 反向进入最后 decoder 层；有 AC 时先重计算，无 AC 时直接反向。
- Kimi 的尾部包含 output_attn_res 和 norm，同样存在 F 图内的分块 lm_head 反向。因此不能仅按名字 `lm_head` 寻找 B 图预取窗口。
- MTP 1 的 F 顺序为主 decoder → hc_head/norm → MTP → 分块 head/loss；B 先执行 MTP 反向，再执行主模型 norm/hc_head 和 decoder 反向。不能按报表的层名排序将 MTP 接成普通 decoder 的最后一层。
- 恢复数据必须在首次消费前完成；有 AC 时首次消费可能是 **recompute**，不能只连接普通 backward。

### 原生 wait 与原始内存记录

`compat/device.py` 的 `wait_event` / `wait_stream` 经 `capture/dispatch_capture.py::record_stream_wait` 生成 `simulator.stream_wait`。它们等待源流的已记录前沿，不是按层生成的屏障。这类节点可能没有 module path，不能将其直接视为层边界。FSDP 通信投影明确保留这些节点。

可以复用控制节点和流前沿依赖机制；不能直接给现有 FSDP wait 增加传输前驱，否则可能扩大等待范围、阻塞无关预取。新增等待应记录建模来源，使用独立传输流，只阻塞实际消费者或缓冲复用边界。

保存／预取候选记录不是已执行的 H2D 事件；传输节点由下述计划显式构建。逐层 payload 可包含跨层共享 storage，也可能归属消费层而非生产层，不能把逐层字节之和当作全局去重内存或单独据此决定释放时机。

## 实现组织与交付契约

`capture/activation_transfers.py` 在捕获、内存分析和 FSDP 通信投影之后构造执行视图，不修改 `captured_workload`。内部计划由现有保存候选、storage 身份和真实 producer 生成。`memory/activation_transfer_budget.py` 消费同一计划，构造静态缓冲区预算。

### 显式三态策略

`SimulationConfig.activation_policy` 支持把决策结果映射到原生机制，不经过平台图手术：

```python
{
    "actions": [
        {"action": "offload", "op": "aten.mm.default", "layer": "layers.0", "occurrences": [1, 3]},
        {"action": "retain", "op": "aten.mm.default", "layer": "layers.0", "occurrences": [2]},
    ]
}
```

`offload` 和 `retain` 都由 native SAC 保存；前者进入本文件的 activation transfer plan，后者留在 HBM。`recompute` 不保存，由原生 SAC 重放。occurrence 是 1-based 的层内 forward dispatch 计数。显式策略插件直接投影匹配的 producer outputs，避免依赖 SAC cache 是否穿过 saved-tensor hooks。

- 按 `comp_type=F/B` 划分阶段，不能将 F 内 `phase=backward` 的分块 head 当成 B 预取窗口。根据已观察到的模块作用域形成计算块；当前要求同一层在各阶段只有一个连续块，有重入时明确拒绝。重计算与该层正常反向属于同一消费块。
- 层边界取完整 DAG 可达关系上的入口／出口前沿：中间隔有通信、wait 或隐藏 FSDP 节点时，仍保持原始因果关系。不能把捕获序号直接转换成全串行依赖。入口／出口前沿在依赖序（Kahn 序）上计算：先按选中节点的邻居传播出 `[首,末]` 序号窗口内的可达节点，再把前沿映射到对应方向的依赖闭包；因序号窗口内传播不会在两个选中节点之间断路，该闭包等价于旧 contracted-frontier 计算。
- 原生 FSDP wait 携带的跨捕获事件（预热或上一步已触发的 reshard 事件）不再记录空前沿 `simulator.stream_wait` join：空前沿会把等待流锚定到当前计算前沿，使预取 AllGather 串行到上一单元计算之后（300B 实测前向 AG 385/386 exposed）。`MetaDeviceModule.stale_event_waits_skipped` 计数器记录被跳过的 join，捕获审计可见。
- D2H 同时等待层完成及实际数据 producer；拷贝覆盖后续前向计算，不设完成等待屏障——真实硬件上拷贝后缓冲复用由分配器 record_stream 语义处理，不存在流级等待，DES 无分配器模型，任何完成屏障都会把每层拷贝串行插进计算区之间（300B 实测 127/128 exposed、F 相 +2.7s）；最后的传输由 F 阶段完成屏障收尾。

- 层边界取完整 DAG 可达关系上的入口／出口前沿：中间隔有通信、wait 或隐藏 FSDP 节点时，仍保持原始因果关系。不能把捕获序号直接转换成全串行依赖。所有执行块共用正、逆拓扑遍历，用位集合记录每个节点的祖先或后继所属的执行块。仅在本块未出现于该集合时，节点才属于相应入口或出口。
- D2H 同时等待层完成及实际数据 producer。正常情况下覆盖下一块，完成等待连接到再下一块的入口；最后的传输由 F 阶段完成屏障收尾。
- 相邻两个 decoder 层之间的根作用域可能包含为下一层准备的输入副本（如 Omni 的 PLE 切片）。排除主机元数据后，若块内所有操作均为 `aten.clone.default`，且保存记录证明每次复制都产生下一层的卸载输入，该块不单独占用重叠窗口。复制本身及其依赖保留在图中。此时第 i 层 D2H 可与第 i+1 层重叠，激活至少驻留至第 i+1 层结束，第 i+2 层入口等待复制完成。其他复制、混合计算块和 MTP 前的 head 仍按原边界处理。
- Omni100T DSA 从模型配置识别只有 Engram、没有 FFN 的短层。若第 i+1 层为这样的短层，且后续两个窗口都是连续的 decoder 计算块，第 i 层 D2H 仍从原位置启动，允许与第 i+1、i+2 层同时执行，到第 i+3 层入口才要求完成。静态预算将原激活保留到第 i+2 层结束或最后一次前向读取，取较晚者。对全部候选一起重算，只有新前向稳态峰值不超过原前向和反向稳态峰值中的较大值时才启用。预算未知、余量不足时保留原策略，窗口不跨 head、MTP 或阶段边界。实际延长的层记在 `activation_transfer_plan.extended_d2h_layers`。
- H2D 在前一个 B 计算块入口条件就绪时启动，在当前层的第一次消费（包括 recompute）前等待。B 内没有前一个计算块时，H2D 从 B 入口启动，不能假定免费完成；无 FQN/FSDP 前奏不推迟其静态缓冲驻留起点。
- 拷贝使用独立逻辑流、同向顺序依赖；等待是新建零耗时 `simulator.stream_wait`，不改原生 FSDP wait 的含义。跨 F/B 不延续异步传输，保持平台现有阶段屏障及 GA 组装。
- 同一 storage 仍被后续前向读取时继续驻留。dispatch 从真实算子 schema 记录 `mutated_storage_keys`，包括 `out=` 写入；若已复制数据之后又发生前向写入，当前明确拒绝，不能使用过期主机副本。

传输节点不伪造输入 dtype 或输出张量，平台消费以下窄属性：

```python
annotations["raw_op_type"] = "simulator.activation_h2d"  # 或 simulator.activation_d2h
attrs["activation_transfer"] = {"direction": "h2d", "bytes": 65536, "layer": "layers.3"}
annotations["modeling_source"] = "activation_offload_neighbor_v1"
```

新增 ID 从完整原图最大 ID 之后分配，原 ID 不变，不加入 `native_dispatch_op_ids`。新流为现有最大 stream ID 之后的独立整数。`activation_transfer_plan` 注记记录新增节点、层列表和阶段策略。模型生成节点与原始捕获事实分别验证。

### 晚产生的 payload

真实 MTP 存在归属该层、但在层结束后的 head 中才产生的保存值。整层 D2H 必须等待这些 producer；此时采用 `late_payload_phase_drain` 保守策略：取消该层原邻层完成等待，由 F 末屏障等待整层复制完成，候选 storage 保留到 F 末。此近似可能损失本可利用的掩盖窗口，也可能超过两层同时驻留；未按各 storage 的实际 ready 时刻拆批。

`activation_transfer_plan.phase_drain_layers` 与 `MemoryPlan.notes` 保存此说明，标准 logger 发出列明层名的 WARNING，平台可收集到 `task.log`。普通路径 INFO 记录传输节点数、单向总字节和阶段屏障策略。缺失非初始 producer、重复层调用及复制后写入均明确失败。

## 静态显存与平台统计

原始 `raw_events` 和 `tensor_lifetimes` 不变；模型新增的驻留区间单独保存在 `activation_buffer_lifetimes`。原始与新增区间共同组成修正后的 timeline 和预算，内存明细 CSV 以 `activation_transfer_buffer` 区分新增区间。

前向从真实 allocation 出生至所选重叠窗口结束保留候选；晚产生 payload 保留至 F 末。反向从预取窗口开始至消费结束保留，跨层共享 storage 合并区间，仍有实际消费者时延长驻留。零字节 alias 不能覆盖真实 allocation 的生命周期。head 自身的原驻留不重复补入。重新求 F/B 峰值，O 保持原口径，总峰值取各阶段最大值；这是静态策略预算，不是 DES 时间驱动的动态显存回放。

平台将传输归为 h2d/d2h，通过传输字节和硬件能力计算耗时，DES 统一处理并发、等待和掩盖。传输参与算子统计和时间线，不再额外累加同一传输的后处理拖尾。激活传输字节不加入 MBU 分子；MFU/HFU/MBU 使用更新后的端到端分母。训练仓不反向依赖平台或其硬件配置。

## 验证入口与边界

- `tests/capture/test_activation_transfers.py`：独立手算完整路径前沿、正常邻层等待、重计算首用、B 入口加载、前奏显存、共享 storage 去重、晚生 alias、晚 producer F 末收尾及复制后写入。
- `tests/capture/test_dispatch_capture.py::test_capture_records_out_overload_storage_writes`：真实 Meta dispatch 的 `aten.add.out` 写入事实进入内存事件。
- `tests/test_memory_delivery.py::test_activation_transfer_mtp_capture_preserves_raw_facts_and_restores_at_b_entry`：真实 MTP CLI 捕获、阶段归属、原始审计保留及 mem 导出。
- 现有 `tests/memory/test_interleaved_loss_offload.py`：DeepSeek/Kimi 的 none/full/selective AC 原生 head/loss 驻留；跨仓系统验证另外检查 DES、导出、MBU 分子和快照回放。

Meta 捕获与 synthetic 计算耗时仅验证结构和流水线，不证明真实 NPU 数值或传输性能。跨阶段异步执行、按 storage ready 拆批和动态显存回放尚未实现；优化器状态卸载见独立专题。

## 严格实例策略与实测证据

在 `SimulationConfig` 中同时设置 `activation_checkpoint_mode="selective"` 和 `memory_offload_ac_saved_tensors=True`。先用 `activation_policy={"profile": True, "actions": []}` 捕获画像。返回的 `iteration.schedule.annotations["sac_execution"]` 列出正式前向的全部 SAC 实例，预热不计入。实例键由层名、原始算子名和该层内从 1 开始的出现次序组成。每个键的全部输出共用一个动作。独立输出的存储必须完整且不重叠。检查点边界的固定载荷单独计费。

验证阶段将 `strict` 设为 true，`actions` 覆盖画像中所有键。例如同一层中第一次矩阵乘法保留，第二次卸载，可以写成下面两条规则，其他实例也要显式列出。

```json
[
  {"layer":"layers.0","op":"aten.mm.default","occurrences":[1],"action":"retain"},
  {"layer":"layers.0","op":"aten.mm.default","occurrences":[2],"action":"offload"}
]
```

`retain` 和 `offload` 都由 SAC 实际缓存，保存钩子给出存储身份。卸载决策进入邻层传输与缓冲预算。重算使用 `recompute`，核对反向实际调度事件。重复键、缺键、额外键、未命中缓存或实际传输与决策不符都会使验证失败。包含多次调用同一检查点块的模型需要额外调用身份，当前拒绝重复键。动态形状变化还需调用侧核对输出描述。

首次运行可能在预热时触发额外的初始化算子。严格策略在预热阶段与画像阶段一致，对选择性检查点使用重算偏好。退出预热后按正式步的实例身份应用全部规则，缺少规则仍会报错。

### 参数、梯度和优化器的整组选择

`stream_policy` 的三个列表表示选择卸载的整组编号，空列表保留全部，字符串 `"all"` 卸载全部。参数和梯度用 FSDP 注册顺序，优化器用实际参数组顺序，编号均从 0 开始。以下设置演示三种状态各自部分卸载。

```python
config.memory_offload_params = True
config.memory_offload_optimizer_states = True
config.stream_policy = {"param": [0, 3], "grad": [1, 4], "optimizer": [1], "parts": 2}
```

`parts=1` 沿用现有参数组。大于 1 时需要尚未初始化状态、只有一组的 AdamW。拆组保持参数顺序和组超参数，在学习率调度器创建和预热以前完成。参数或梯度任一列表非空就必须开启 FSDP 卸载开关。显式组号不能与比例范围叠加。只有真的发生了对应的 all-gather 或 reduce-scatter 才能按组计费。主机容量按参数名去重，传输流量计入重复调用。原始状态清单保持完整，设备稳态预算只扣除所选组匹配的存储。

设备端优化器在更新前读回已卸载的参数与梯度，并在更新后写回参数。参数分片在 O 计入设备容量，梯度持续到最后一个 B 使用者并在 O 恢复。无法匹配的存储仍计入设备。沿用优化器流水近似，未计算拷贝在途和状态暂存区。独立梯度搬运属于 Meta 模拟器对真实 FSDP 通信点的建模，PyTorch 的通用 CPUOffloadPolicy 仍耦合参数和梯度。没有实现物理 NPU 异步搬运或 CPU optimizer。

在 `experiments/simulator` 下运行 `python -m pytest tests/capture/test_native_groups.py tests/capture/test_param_transfers.py tests/capture/test_optimizer_transfers.py`。CPU 两步对照检查 SAC 和拆组后的张量值及 AdamW 状态。Meta 验证检查身份、依赖和容量，无法给出 NPU 数值精度或链路实测值。
