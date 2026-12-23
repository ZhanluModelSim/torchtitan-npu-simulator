# 训练运行时诊断与恢复

先保存首次原始错误、所有 rank 日志、run/源码/有效配置、设备占用与本任务 `process.json`。最后的 `ChildFailedError`、`SIGTERM` 或同步报错可能只是后果，不作为根因。

## 1. 分类并选择优先检查项

| 类别 | 检查顺序 | 禁止的捷径 |
| --- | --- | --- |
| 配置/override 未生效 | launcher → 模块导入 → 注册/target → 实际运行类型 → 调用方 | 只验证解析配置或假设 override 串接 |
| SoC/API/dtype/shape 错误 | 实际版本与签名 → 最小 forward → backward → 真实 stride/动态输入 | API 存在就视为支持 |
| C++/ABI/JIT 错误 | 实际导入路径/版本 → compiler 参数 → 单 kernel → 独立 cache | 手工改共享依赖/缓存 |
| OOM | 区分首步 vs Step ≥ 2 优化器懒分配 OOM → CANN 日志确认 → 路由 [memory-snapshot-analysis](../../../../../skills/memory-snapshot-analysis/SKILL.md) 拆解 `.pickle` → 显存调优 | 缩网络、丢样本、换算法或凭 Step 1 显存外推不 OOM |
| HCCL/跨 rank 挂起 | 首个失败 rank → 排除设备 OOM 与少 rank 在线解析 watchdog 超时 → group/collective 同序 → 衔接 `train-parallel-tuning` 通信等待链 | 只加长 timeout 或杀其他作业 |
| 设备 timeout/异步错误 | 保存原始错误 → 独立诊断同步 → step/层/模块二分 | 把最后 synchronize 当故障算子 |
| SSH 断线 | 客户端状态 → 远程身份 → 原始日志 → 退出与设备 | 重复启动或假设客户端断开即任务结束 |

诊断时保留正式性能实验的训练设置与验收要求；临时同步、打印或 blocking 设置单独记录并在测量前移除。实际部署版本可能有 local/redistribution 两种 plan，先读目标接口，不照搬本机字段。

### 无 Python 异常的设备 OOM 与跨 rank 等待

设备错误不一定立即变成 Python 异常。多卡实测中，一个 rank 的 CANN Runtime 已记录 `Device oom`，其他 rank 仍持续等待同步，控制台没有 traceback。训练进程存活、设备仍占用或栈停在 synchronize/HCCL，都不能证明训练正常，也不足以判定 host-bound 或通信故障；先排查本次任务的设备错误。

1. 比较相隔一段时间的已完成 step、各 rank 日志、进程状态及设备占用。确认无进展后即进入故障检查，不只等待长 timeout。保留最后完成的 step 和首个异常时间；首步未完成时没有有效的稳态性能窗口。
2. 用已保存的任务身份核对每个 worker 的 rank、PID、启动时间和设备。容器内 CANN 日志的 PID 与宿主 PID 可能不同，结合宿主 `/proc/<pid>/status` 的 `NSpid` 与实际 worker 核实映射。读取该 worker 实际的日志配置，不能把查询 shell 的环境当作训练环境。
3. 同时查 CANN 的 `debug`、`run` 日志，按本次 worker PID 和运行时间范围关联最早的错误。默认应用日志位于运行用户的 `$HOME/ascend/log`；实际位置可能由 `ASCEND_PROCESS_LOG_PATH` 或 `ASCEND_WORK_PATH` 改变。`plog-<pid>_*.log` 含 host Runtime 日志，`device-<pid>_*.log` 含设备侧日志；共享目录也可能存在旧任务文件，不能全目录命中就归因给当前训练。[CANN 日志参考](https://www.hiascend.com/document/detail/en/canncommercial/850/maintenref/logreference/logreference_0002.html)

在实际日志所在的主机或容器中，将 `TUNER_CANN_LOG_ROOT` 设置为已确认的日志根目录，`TUNER_WORKER_PID` 设置为该命名空间内已核实的一个 worker PID，对各 rank 分别执行只读检索：

```bash
: "${TUNER_CANN_LOG_ROOT:?Set the verified CANN log root}"
: "${TUNER_WORKER_PID:?Set a verified worker PID in the log namespace}"
rg -n -i -C 3 --hidden --no-ignore \
  --glob "plog-${TUNER_WORKER_PID}_*.log" \
  --glob "device-${TUNER_WORKER_PID}_*.log" \
  'Device oom|out of memory|alloc.*fail|error|exception|timeout' \
  "$TUNER_CANN_LOG_ROOT"
```

关键词只用于发现线索；逐项核对原文、时间、模块与设备。未命中时继续核对目录、PID、日志轮转和回传情况，不能宣称无设备错误。保存命中文件的完整副本及全 rank 日志，不只留 grep 摘要。错误码按实际 CANN 版本查证；只出现 `Device oom` 而没有 allocation/算子证据时，结论限定为设备 OOM，具体分配来源仍待定位。

已确认设备故障且任务无进展时，保存证据后按下节停止本 session 的身份匹配进程，复核 worker 退出及设备释放；保留故障前后的日志。其他 rank 的同步等待先作为伴随现象，不调大通信 timeout、不用绑核或图化掩盖失败。排查两类高频现场时注意区分：

- **Step 1 正常、Step 2 OOM**：AdamW 等优化器在 Step 1 结束后才懒分配 FP32 `m/v` 状态，叠加 Step 2 真实非均匀 MoE 路由尖峰可能触发延迟 OOM；
- **少 rank 在线解析引发的伪 HCCL `SIGABRT`**：仅对部分 rank（如 `profile_ranks=[0]`）采集大 MoE Level1 profile 且开启 `enable_online_parse=True` 时，被采 rank 同步解析阻塞超过 ProcessGroup 收紧后的 watchdog timeout，会导致其余 rank 在下一步 collective 报 `SIGABRT`，应先改离线解析（`enable_online_parse=False`）复核。

确认真实显存问题后，先路由 [memory-snapshot-analysis](../../../../../skills/memory-snapshot-analysis/SKILL.md) 解析 `.pickle` 快照定位分配大头与等待释放块，再按 [内存预算](../../train-memory-recompute-tuning/references/memory-budget.md)区分框架、CANN/HCCL 外部分配和重算/路由峰值；诊断复现单独限时，不将缩小序列或更改路由后的结果混入原基线。

## 2. 远程进程身份与停止

`torchrun` 退出不代表所有 worker 已退出：worker 可能在独立的进程 session 中运行。新任务通过专用进程标记关联 launcher 和 worker，异常退出后核实 PID、启动时间及归属，再清理本次任务的残留；仍未确认退出时禁止启动后续试验。旧产物没有此标记时，结合宿主 PID、工作目录和本次 run 环境单独核实，不能按进程名批量终止。

SSH 隧道反复关闭时，可使用本机独立连接目录复用传输，不改远程系统配置：

```bash
mkdir -m 700 /tmp/training-tuner-ssh
export TUNER_SSH_CONTROL_PATH=/tmp/training-tuner-ssh/control-%C
```

该目录须为当前用户拥有的私有目录。连接空闲 60 秒后自动关闭；`%C` 区分目标连接。启动命令不因传输失败自动重试，先核实任务身份；只读查询可有限重试。

运行前用宿主 `npu-smi`、`ps` 或 `/proc/cmdline` 核实设备 PID。仅释放已核实的 `auto_occupy_worker` 或本 session 创建且 PID/start_time/PGID/UID 一致的进程。其他训练占用等待，不干预。

```bash
python "$TUNER_PLUGIN/scripts/tune.py" status --session "$TUNER_SESSION" --record
python "$TUNER_PLUGIN/scripts/tune.py" resume --session "$TUNER_SESSION"
python "$TUNER_PLUGIN/scripts/tune.py" stop --session "$TUNER_SESSION"
```

`remote_failed` 不代表 worker 退出。`resume` 在 SSH 不可达时保持未知，`trial` 拒绝未核实的旧任务；`stop` 请求失败也必须记录，不写成已经停止。连接恢复后先核实旧身份和设备，再收回日志或重新试验。

同时检查配置预检的身份，不能只看训练 `process.json`；恢复历史 session 时，还包括当时的 kernel/convergence 辅助命令。新运行通过 `pending_worker_identities` 保存待核实任务；历史辅助命令曾共用身份文件，若该文件被后续命令覆盖，不能用后者已退出证明前者已退出。保留原始记录并逐项核实，身份不足时交付具体缺口，不直接改状态来解锁新试验。

`stop` 只写本 session 取消标记与停止身份匹配的任务；`resume` 只有确认无未完成 worker 后才清标记。旧运行 completion 未验证时不手工改为 completed。

基线重复中断后，先执行上述 `resume` 核实状态，再用原始 task 补齐重复：

```bash
python "$TUNER_PLUGIN/scripts/tune.py" baseline --resume --spec "$TUNER_TASK" --output "$TUNER_SESSION"
```

`--resume` 要求 task 与原 session 完全相同，只补跑缺少的重复；失败 run 保留，未核实退出的 worker 仍阻止新任务。

## 3. 回传与恢复

成功退出的 profiler 回传失败可使用 `collect --run <ID>` 取回产物，不启动新训练。未核实退出或训练失败时不使用 `collect` 伪造完成。

普通训练断线后保存退出证明与完整 metrics、配置、源码和所有 rank；缺少完成证据保持 `UNVERIFIED`。修订入口/实现用新候选 ID，同候选源码不混入变化；恢复不自动重启 worker。

## 4. 部署中断与调度参数

- **源码部署超时**：源码部署超时后，训练可能尚未启动，隔离目录也可能已经完整写入。先核对 `process.json`、源码快照与实际文件；源码一致的下一次运行会逐文件校验该目录，再复制到新的实验目录。文件缺失或 hash 不符时重新上传。原失败记录保持 `UNVERIFIED`，不将文件完整等同于训练完成。
- **调度命令参数**：编写调度脚本前读取对应命令的 `--help`。`baseline --resume` 只用于补齐原任务的基线重复；`profile` 直接读取已有 session，不接收 `--resume`。需要核实旧进程时先调用独立的 `resume`。上游失败、设备占用或预算耗尽时，后续诊断停止等待并记录原因，避免长期挂起或自动启动新任务。
- **回传中断与端口占用**：执行成功后回传中断，先核对已保存的退出码与 worker 退出证明。`resume` 保持证据未完成的运行为 `unverified`；成功退出的 profile 再用 `collect` 回收，不重新启动训练。设备 socket 端口被绑定时重新核查宿主设备 PID，排除其他作业在检查后占卡，再分析通信配置。
- **环境路径与依赖检查**：独立算子诊断应保留训练环境初始化后的 `PYTHONPATH`。读取实际 `sys.path`、`ASCEND_HOME_PATH` 和包来源后，再增加实验代码路径；固定写入另一套 CANN 目录可能遮蔽已安装模块，导致误报接口缺失。不同包版本的算子名称和子模块也需重新检索。
- **override 生效检查**：验证 override 时读取 Trainer 构造后的实际组件和配置。构造前的配置对象可能没有更新，会误报替换失败；optimizer 检查运行实例，activation checkpoint 检查实际 Trainer 配置，并核对包装边界与保存操作。采集修复放入独立候选源码，保留原始失败和基线记录。

## 5. 交付

诊断报告（`attempts/<ID>/diagnosis.md` 或基线故障目录 `analysis/diagnostics/<run-id>/diagnosis.md`）写明分类、首个根因、诊断范围、修复或回退、剩余风险、停止/退出证据与下一动作。精度异常按 [精度诊断](precision-debugging.md)分诊并路由 [numerics-debugging](../../../../../skills/numerics-debugging/SKILL.md) / [training-log-visualization](../../../../../skills/training-log-visualization/SKILL.md)，OOM 快照拆解路由 [memory-snapshot-analysis](../../../../../skills/memory-snapshot-analysis/SKILL.md) 后将显存策略交给 [显存与重算调优](../../train-memory-recompute-tuning/SKILL.md)。故障修复后重新验证正确性；基线无效或环境/采集契约改变时重建基线，仅候选改动时保留有效原基线，不把「跑通」算作吞吐收益。

模型报依赖参数不匹配时，读取实际导入函数的签名、模块路径和实现文件。包版本相同也可能安装了不同接口；Python 模块还可能是目录包，不能固定假设为 `<name>.py`。修复放在独立依赖或实验目录，不修改共享安装包。接口修复前没有有效训练 step 的运行不计入性能基线；采集字段或依赖变化后重新建立有效基线。
