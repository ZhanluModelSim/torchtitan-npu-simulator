# 训练任务接入与基线

输入为用户目标、仓库入口和已授权资源。读取 [实验执行与恢复](workflow.md)、[CLI 参数与输出](../../../references/cli-contract.md)；本仓再读取 [能力与约束](../../../references/repository-capabilities.md)。输出 task.json、analysis/modules.md、基线证据和 progress.md。

按 [交付约定](deliverables.md)建立 `stages/00-task-baseline-rNN.md`，关联接入检查、有效配置、每次基线运行与完整性/稳定性判定；失败或暂停也需保存已完成步骤、原始证据与恢复动作。

## 1. 核对训练入口与实际配置

### 单机基线选型

从目标模型的完整配置出发，优先复用仓内匹配的单机脚本。比较完整配置与单机配置时，记录序列长度、每卡微批次、精度、并行切分以及实际算子输入形状。单机方案的收益与同一单机配置的基线比较，多机收益用原部署单独测量。

- **MoE**。按完整部署中每个专家并行（EP）rank 的本地路由专家数裁减。专家均匀分布且无复制时，单机路由专家总数取「完整模型路由专家数 ÷ 完整部署 EP 度 × 单机 EP 度」。共享专家单独核对，保留专家宽度和路由 top-k。确认裁减后的专家数支持原 top-k，并检查每个专家实际接收的 token 数、负载分布和分组矩阵乘形状。存在专家复制或不均匀放置时按实际布局推导。缺少目标 EP 布局时，先补齐部署信息。
- **Dense**。完整模型能在单机运行时直接使用。显存不足时，可保留层宽、注意力头配置、FFN 维度和输入形状，减少重复层数；混合架构保留一个完整的层型组合。用裁减模型筛选层内优化，整网显存峰值、重计算策略和通信开销回到完整模型复测。

从 launcher 的 MODULE/CONFIG、argv/env 追到模型 recipe、Trainer、数据加载、loss、optimizer、scheduler、AC、checkpoint 与 profiler。检查脚本是否覆盖传入变量、自动恢复、强制均衡路由或混合量化。使用 rg 搜索实际调用方，不只读取配置声明。

不能按脚本注释判断执行模式：标注 eager 的脚本仍可能传入 `--compile.enable`，MoE 入口也可能默认启用强制均衡。以最终 argv、解析配置和构建后的实际类型为准；需关闭的设置使用当前解析器支持的显式参数，并保存生效证据。

按有效配置展开 Embedding、Attention、FFN/MoE、特殊模块、LM Head、loss、backward/recompute、optimizer；记录模块文件、输入 dtype/shape/stride、是否执行以及辅助损失。多模态补充图像/视频与 packing，不从类名推断已启用路径。

## 2. 锁定两类指纹

- 语义：模型、目标、样本顺序、tokenizer、checkpoint step、RNG、global batch、更新次数、optimizer 与调度。
- 执行：代码/补丁、实际配置、并行、依赖导入版本、硬件/拓扑、数值 recipe、测量和缓存。

复制 [task 模板](../../../examples/task.example.json)，核对各字段后填入实际值。没有生产 checkpoint 的随机初始化诊断必须明确写入任务配置和报告，不能宣称生产收敛。先读取数据和权重实际目录，不猜路径。

`allowed_changes` 按目标版本实际生成的配置填写，不照搬旧字段。例如采用 Tyro 策略子命令时，重计算类型记录在 `runtime_types.activation_checkpoint`，允许旧的 `activation_checkpoint.mode` 并不能放行它。需要扩大实验范围时保留原 session，重新声明配置约束；用户排除的策略不加入候选。

## 3. 核实接入与设备

使用 inspect 和 resolve。从 runtime_config、effective_config、实际 optimizer 类型和逐 rank 日志证明配置生效；解析成功只是期望配置通过。

Ascend 训练按 [NPU 诊断入口](../../../references/npu-training-diagnosis.md)核对配套版本、调试/采集残留、设备状态、容器 CPU 资源和实际工作量。发现同步调试、dump 或资源干扰时先修复并重建基线，不将测量条件恢复记为模型优化收益。

启动前分别核对以下条件：

- **Python 与 launcher**：`target.python` 用于远端插件辅助命令，不会替换训练 argv 中的裸 `python3`、`torchrun` 或其 shebang。核对训练环境的 PATH、实际可执行文件与 `sys.executable`，使预检和训练使用同一依赖环境。
- **实验副本的导入路径**：argv/env 中随源码切换的路径使用 `{repo}`，例如 `PYTHONPATH` 中的 `{repo}/experiments/torchao-npu`；共享数据与 tokenizer 仍使用已确认的固定路径。候选设置 `source_repo` 不会自动改写硬编码的基线路径，须用实际模块来源与文件 hash 排除误导入。
- **CANN 初始化**：`target.setup_argv` 初始化之后，训练脚本仍可能再次 source CANN。使用 `scripts/run_train.sh` 时核实 `ASCEND_SET_ENV_PATH` 及脚本后续的库路径和 CANN 版本，不能只凭外层 shell 的初始化判断训练配套。
- **设备空闲基线**：同时检查宿主 PID、设备状态和显存。`target.max_idle_memory_mb` 按同环境下已确认无训练进程的空闲快照设置，记录依据；显存阈值不能代替 PID 核查。
- **源码部署**：远端专属目录创建不代表 stage 已完成。待源码上传或校验复制成功后，再在该副本执行导入检查与训练；`staging_source` 期间不从半成品目录手工启动命令。

真实指标通过 training_entry 或目标入口的 metrics_file 接入，使用未截断 JSON/TensorBoard；性能主指标按固定 rank 的打屏 tps 统计，注明是否单卡/包含 padding；有效 tokens 另作工作量检查与辅助指标，不混用两种吞吐。比较完整 CPU 输入和样本顺序。使用 strict deterministic，不启用 warn_only。

远程检查宿主 npu-smi 与 PID，数据/依赖复用只读位置，代码放 session 专属副本。冻结采集与训练源码，插件迭代不进入当前重复组。

## 4. 建立基线

固定业务定义的 GBS，并记录有效 MBS、梯度累积步数和参与数据并行的规模。等样本批次可用 `GBS = MBS × 梯度累积步数 × 有效 DP 规模` 核对。存在变长、packing 或多模态输入时，按实际每次更新核对全局样本、有效 token、loss 归约及 optimizer/scheduler 更新次数。MBS 与梯度累积无法配平时，当前 MBS 方案不可实施。

对不同架构，按实际任务确定样本与工作量单位、输入关联和精度指标。只有目标入口能提供当前 CLI 要求的运行及指标证据时才走自动执行。其他入口先完成对应适配，已有 profiling 仍可用于离线规划。

新建本流程的任务时显式设置 `measurement.min_gain=0`，用 CLI 检查测量噪声，并按 [三项检查](validation-report.md#2-单项保留判定) 用未舍入收益单独执行 ≥1% 的保留条件。既有 session 保持原测量规则，采用新规则时建立新 session。

先保证原网络能正常更新且不 OOM。默认 20 步、10 预热、10 测量，基线独立运行 3 次；每次取第 11–20 步打屏 tps 的算术平均值，记录固定输出 rank。训练总步数影响学习率调度，基线、候选和最终集成使用相同设置；20 步的短程结果不代表长期收敛。编译或外部 JIT 尚不稳定时按测量要求延长整组实验，并重新建立基线。

### 基线配置确认

提交任务前，根据启动脚本、配置和最终参数向用户展示一份简短摘要：

- 模型版本、训练方式、启动脚本或命令；使用裁减模型时列出相对完整模型的改动。
- 目标服务器、节点数、每节点卡数、并行策略，以及 MBS、GA、GBS。
- 数据集、序列长度、权重或恢复点、训练精度，以及融合、编译和重计算的启用情况。
- 预热和测量步数、独立运行次数，以及适用的任务时限。

收到用户对这份配置的明确确认后，将确认结果和对应的 `task.json` 记入阶段报告，再提交任务。一次确认覆盖列明的全部重复运行。若上述配置发生变化，先说明差异并重新确认。

    python "$TUNER_PLUGIN/scripts/tune.py" baseline --spec "$TUNER_TASK" --output "$TUNER_SESSION"
    python "$TUNER_PLUGIN/scripts/tune.py" status --session "$TUNER_SESSION" --record

按 [测量设置](../../../references/measurement-precision.md)检查各 rank 的 step 与指标是否完整、是否出现 NaN/Inf、样本与输入是否一致，以及 CV、内存峰值、冷启动与缓存条件和每次重复的初始状态。预算不足标为初步，不视为稳定基线。逐设备核对峰值与可用容量。超过 90% 时，先按已授权方案恢复到预算内，再冻结新的合格基线。仅为满足预算的准备动作单独记录。

`cache_condition` 是声明值，不能证明缓存命中。首次 CANN JIT 或新编译图仍应按实际日志记录冷启动，不与预热后的运行混算端到端平均值。发现标记不符时保留原始记录，另写校正说明。

## 5. 检查结果与异常处理

CV 超限先检查设备争用、CPU/NUMA、热状态、缓存与输入。数值不一致、OOM、初始化、HCCL 或 SSH 失败时，使用 [故障诊断](../../train-debugging/SKILL.md)选择对应步骤。修复基础环境后重新建立基线，不把修复收益混成模型优化。

输入 hash schema、实际导入模块、硬件或 runtime 变化后重新建立基线；旧产物缺失字段保持未知。基线合格后进入 [Profiling 分析](../../train-profile-analysis/SKILL.md)。

运行时采集记录依赖模块的版本、路径和实际入口文件 SHA256，包含 Attention Gym 的 selected attention 接口。实验副本内的路径按 `{repo}` 归一化，避免仅目录名称变化导致误判；这只证明已记录文件的身份，不证明整个 wheel 或动态库一致。历史缺失的哈希保持缺失，不补写；新增采集字段后重新建立基线。

自定义指标和 TensorBoard 输出使用本次唯一 run dir 内的路径，不能多次读取同一个外部旧文件充当独立重复。本机训练期间冻结源码；CLI 的前后指纹可发现持久变化，不能证明运行中短暂修改后恢复的情况，也不能覆盖未纳入指纹的外部依赖。


软件清单同时记录 Attention Gym、CANN NN 和 Transformer 扩展的 distribution 版本；运行时另记录实际加载模块的路径和入口文件 hash。独立依赖目录可能覆盖系统包，不能将 distribution 版本直接当作实际实现版本。`inspect` 的 metadata 缺失或版本为 `null` 不等于 import 失败：源码目录可能没有安装包元数据。用训练实际解释器和环境检查导入、模块路径及所需符号，并保留具体异常；不能仅因 metadata 缺失重装依赖。改变采集字段、设备组或验证环境后建立新的完整基线组，历史结果保留原有字段。
