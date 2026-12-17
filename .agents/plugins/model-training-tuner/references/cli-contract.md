# CLI 参数与输出

## Task spec（schema_version=1）

[示例](../examples/task.example.json) 必须复制后替换占位值。v1 以当前 torchtitan-npu 仓的模型训练为适配目标；`repo` 是本地仓库绝对路径，需包含 `torchtitan_npu/`。通用性指可切换 dense/MoE 模型，其他训练框架需新增适配。

| 字段 | 说明与约束 |
|---|---|
| `session_id` | 1–64 个字母、数字、下划线或连字符，首字符为字母/数字。 |
| `target` | `kind=local` 或 `ssh`；SSH 必须显式给定 `host`、`container`、绝对路径的 `workspace`，并选定 `devices`。容器和目录没有缺省值，缺失即拒绝。本地指定 devices 或 SSH 时 `require_npu` 默认 true，运行前检查设备。 |
| `budget` | 正数 `max_trials`（包括 baseline/profile 及独立重复的启动次数）、`wall_seconds`、`trial_seconds`；预算不足停止新实验，不把未完成重复算通过。 |
| `workload` | 锁定 `model/loss/dataset/tokenizer/checkpoint/checkpoint_step/global_batch_size/sequence_length/optimizer/scheduler/seed/sample_order`；可增加模型相关语义字段。 |
| `baseline.argv` | 字符串数组，直接调用子进程；仅在显式调用 shell（如 `bash -c`）时解释 shell 语法。 |
| `baseline.env` | 字符串环境变量映射；脚本内 env 仍可能覆盖，必须核对实际配置。 |
| `baseline.config` | 期望生效的配置，键使用解析后 dataclass 的扁平点路径，Python 字段用下划线；不是 CLI 的连字符写法。 |
| `baseline.config_command` | 可选只读命令，stdout 仅返回有效配置 JSON，日志写 stderr；不执行代码生成或更改训练状态。 |
| `baseline.metrics_file` | 可选完整指标 JSON 路径，相对路径从 run dir 解析，支持 `{run_dir}`；新运行须位于本次唯一 run 输出目录内。 |
| `baseline.tensorboard_dir` | 可选 TensorBoard 路径，相对本次 run dir 解析，或使用 `{run_dir}`；新运行须位于该输出目录内，另提供有效配置与测量元数据。 |
| `measurement` | `warmup_steps=10`、`measure_steps=10`；基线 `repeats=3`，中间候选 `trial_repeats=1`，最终 `final_repeats=3`。默认 `metric=log_tps_mean`、`log_tps_rank=0`；稳态得分为第 11–20 步打屏 tps 均值（resume 按 checkpoint step 偏移）。`mode=steady` 或 `end_to_end`；后者使用完整生命周期吞吐。`min_gain=0.02`、`max_cv=0.03`，初筛与最终阈值见测量约定。`min_repeats/max_repeats`、`paired/drift_control` 仅保存规划信息，不自动调度。 |
| `profile` | 独立诊断命令 `argv`、配置变化 `config`、可选 `env`；启用原生 profiler 窗口和选定 rank，每次调用启动一次新的诊断，不参与性能验收。返回值中的 `profile_run` 是本次启动的运行 ID；只有这次运行采集到可用产物时 `complete` 才为 `true`，验收条件与 `collect` 相同。 |
| `precision` | `mode` 取 `exact` 或 `tolerance`，两种模式都要求 `deterministic=true`。判定规则见[测量与精度](measurement-precision.md#精度验证)：`exact` 模式下所有候选与参考逐位一致；`tolerance` 模式下，声明 `numerical_change=true` 的候选按仓内精度对齐指南的数值近似阈值比较，其余候选仍要求逐位一致。 |
| `precision.steps` | 可选精度对比 step ID 数组；默认等于测量窗口，按 checkpoint 后绝对 step 匹配。 |
| `allowed_changes` | 可改变的有效配置键；环境变更写成 `env.NAME`。不能用此列表放行训练语义变化。model/loss/optimizer/scheduler/debug、global batch/sequence/steps、数据/tokenizer、初始 checkpoint 和 profiler 等保留配置仍禁止性能候选修改。锁定按配置键或整个分组匹配（如 `model_spec`、`loss`、`tokenizer`、`optimizer`、`lr_scheduler`、`debug`、`profiler`）；规则命中不到任何实际配置键时运行报错，不会静默放行。 |
| `config_bindings` | 可选从 workload 字段映射到实际配置键，例如 `global_batch_size -> training.global_batch_size`；不匹配即拒绝。 |
| `compatibility_overrides` | 可选 `[{rule, justification}]`，豁免会阻断启动但 recipe 必需的兼容规则（如 `debug.moe_force_load_balance`：改真实路由但不开则无法运行）。须记录 justification；被豁免的条件必须在 baseline 中实际触发，并在 baseline 与所有候选中保持一致（固定实验条件，非逐候选变更），baseline 未触发的规则不能豁免。`debug.deterministic_warn_only` 等会伪造验收结果的规则不可豁免。 |
| `cache_condition` | 真实端到端捕获使用 `cold` 或 `warm`，与参考组一致；未指定不能完成端到端验收。 |
| `token_accounting` | 真实训练 wrapper 需给出 `ignore_index`，有效 token 按 labels 不等于该值计数。 |

`inspect` 记录 Git、Python/依赖版本、CANN/driver 版本文件、CPU/内存/NPU 型号与容量、NUMA/PCI 拓扑，以及目标 host/container/devices；执行指纹基于实际软件、硬件、runtime、拓扑与测量条件。缺失关键证据时不能假定环境一致，环境漂移需要重新建立 baseline。拓扑来自可读系统信息，不构成已验证 HCCL 通信性能。

依赖清单来自 distribution metadata，不执行模块导入；版本为 `null` 只表示未发现该包元数据。源码目录或独立依赖目录仍可能提供可导入模块，应在训练实际环境中核对导入、模块路径和所需符号，不能直接判为依赖不可用。

v1 的实际分配适配限单节点：`target.devices` 绑定 `ASCEND_RT_VISIBLE_DEVICES`，`NGPU` 默认等于设备数；已有 NGPU/world size、`torchrun --nproc-per-node/--nnodes` 或可见设备与分配不一致时拒绝启动。多节点执行需独立分配适配，不自动把单节点占用检查推广到集群。

SSH 容器可指定 `target.python` 和 `target.setup_argv`；后者是环境初始化命令前缀，例如 `["bash", "--noprofile", "--norc", "-c", "source /usr/local/Ascend/cann/set_env.sh; exec \"$@\"", "tuner-env"]`。参数按 argv 传递，默认不调用登录 shell。`target.staging_root` 默认 `/tmp/model-training-tuner`；可使用绝对路径且末级为 `model-training-tuner` 或 `.model-training-tuner` 的专用根目录。每个 session/run 独占子目录，已存在目录拒绝覆盖。`target.inspection_timeout_seconds` 默认 60 秒。`target.staging_timeout_seconds` 默认 300 秒；上传失败保留目录，重试使用新 run ID，不覆盖部分上传的源码。`target.artifact_timeout_seconds` 可设置有限正数；未指定时 profile 回传默认 600 秒，其他运行默认 120 秒，均受剩余 session 预算限制。只读 SSH 检查遇到传输错误（退出码 255）最多重试 3 次；训练启动、目录创建和停止动作不盲目重试。

`target.python` 选择远端检查、执行封装和传输辅助程序的解释器，不会重写训练 argv 或修改 PATH；裸 `torchrun`/`python3` 仍由实际训练环境解析。`scripts/run_train.sh` 还会自行 source CANN，优先读取 `ASCEND_SET_ENV_PATH`；使用外层环境初始化时也需核实脚本执行后的解释器、CANN 与动态库来源。接入检查见 [训练任务与基线](../skills/train-performance-tuning-workflow/references/training-baseline.md)。

重复实验可复用已部署的相同源码作为复制来源。协调器先发送本地源码归档的逐文件 SHA256 和权限清单，服务端验证每个文件，再写入新的独占目录；只复制清单内源码，不复制日志、缓存、输出，不使用硬链接。缺失或内容失配时，在创建目标目录前回退上传；路径冲突、符号链接或其他错误仍拒绝执行。`staging_seed_checked` 记录检查过的来源路径，不表示无条件命中。准备耗时与训练测量分开，不计入稳态吞吐收益。

`phase=staging_source` 期间目录可能尚不完整；仅在部署成功返回后继续导入检查和训练，不以目录存在作为 stage 完成依据。

NPU 占用检查按 `npu-smi` 的 board/chip 与物理 ID 映射执行，双芯片板卡分别判断。`target.max_idle_memory_mb` 默认 1024；驱动空闲占用较高时依据同环境下已确认无训练进程的空闲快照配置阈值，并记录设备与宿主 PID 核实结果。显存低于阈值不能代替 PID 核查。检查只读取进程表和命令行，不终止任何进程；目标设备被自动占位进程占用时返回 blocked，由调度器回收后再运行。

期望配置至少覆盖 profiler 关闭、deterministic 和 warn_only、MoE force balance、steps、实际 batch、optimizer、数据、量化和编译等关键条件。`resolve` 展示期望配置并标注 `verified_at_runtime=false`，不启动训练或配置命令；`config_command` 在实际实验启动前执行，真实生效检查在 wrapper/指标加载阶段完成，不能把静态 resolve 写成运行配置已核实。

`config_command` 的 stdout 保存为 `resolved.log`，stderr 保存为 `resolved.stderr.log`；解析要求 stdout 是完整 JSON，不从混合日志中截取末行。预检仅跳过期望配置中的 `runtime_types.*`，因为 optimizer 等组件尚未构建；其他配置仍校验。wrapper 构建后及指标加载时继续核对实际执行类型，不能省略这些要求来绕过预检。训练命令的 stdout/stderr 仍合并保存在 `stdout.log`。

## 接入现有训练入口

使用 `scripts/run_train.sh` 时设置 `TRAIN_FILE=tuner.training_entry`，把插件的 `scripts/` 加到 `PYTHONPATH`。CLI 为每次运行设置 `TUNER_RUN_DIR` 与 `TUNER_CONTRACT`，wrapper 在当前 NPU 进程内临时接入 ConfigManager/trainer/metrics hooks，不修改上游文件。配置应有 `metrics.log_freq=1`，训练至少覆盖 checkpoint 后预热与测量窗口。wrapper 强制将 dump、checkpoint 输出、TensorBoard 和 profile 放入独立 run dir，防止自动恢复上一重复结果；`checkpoint.initial_load_path` 保持锁定输入。wrapper 产出逐 rank 有效配置和未截断指标，CLI 在所有 rank 成功结束后聚合。有效配置取解析阶段的配置，用于核对期望配置；trainer 构建后的运行时配置另存为 `runtime_config-rank*.json`，两者不同的键记录在 `runtime_changed_keys`，供复核框架派生和 override 的实际效果。

当任务 env 显式设置 `TRAIN_FILE=tuner.training_entry` 时，CLI 默认将 `PET_LOG_DIR` 设为当前 run 输出目录下的 `torchrun`，最终值记录在 `execution_env`。显式指定的合法子目录保留；相对路径从当前 run 输出目录解析，展开后越界或执行主机上的符号链接越界均拒绝。其他 `TRAIN_FILE` 不自动设置或改写该变量。

`PET_LOG_DIR` 只指定 torchrun 日志目录。原生 launcher 已有 `--tee 3`，所以各 local rank 的 stdout/stderr 都保存在该目录，即使 `LOG_RANK=0` 只显示 rank 0 控制台日志；SSH 产物回传会包含这些文件。自定义 launcher 仍须核对自身的 tee/redirects 设置。失败排查保留各 rank 日志和存在的 `error.json`，不能只看 rank 0 或 launcher 的最终摘要。

模板从固定权重只恢复模型（`checkpoint.initial_load_model_only=true`、step=0）；需要继续训练时改为完整恢复 optimizer/scheduler/RNG/dataloader、锁定真实 checkpoint_step 并相应设置训练结束 step。wrapper 核对第一个训练 step 与任务配置一致。

`checkpoint_step>0` 的实际 resume 必须提供固定 `checkpoint.initial_load_path` 并设置 `checkpoint.initial_load_model_only=false`，运行时拒绝缺失完整恢复设置的任务。

真实 checkpoint、scheduler、dataloader 与随机状态的语义仍需 Agent 检查；workload 元数据匹配不代替 actual 配置和样本验证。`config_bindings` 用于可直接验证的标量字段；复杂数据及 checkpoint 状态记录路径、hash 和状态检查证据。原生 wrapper 同时记录 CPU labels 的 sample hash 和完整 CPU batch 指纹，包含输入 token、图像、mask、dtype、shape 及可序列化 metadata；各 rank 和各微批次按顺序记录。比较拒绝输入指纹变化，即使有效 token 数、loss 和 grad_norm 一致。改变 MBS/GA 时需要能跨分组核对样本及关联图像的专用适配，不能自动忽略指纹差异。输入指纹不证明全部 RNG 或参数张量相同。

输入指纹记录 `input_fingerprint_schema`，当前采集格式为 `cpu-batch-sha256-v2`。不同 rank 或实验使用不同格式时拒绝比较，要求使用相同采集代码重新建立基线；不通过忽略哈希差异或仅比较 loss 来放行。历史产物缺少格式标记时保留未知状态，不能补写版本或从摘要换算新哈希。升级采集代码后，新一轮基线和候选须冻结同一份采集实现。

训练产物另记录 `imported_runtime_modules`，包含实际已加载的 Torch、torch-npu、Triton 等依赖的版本与来源文件；`inspect` 中的 pip distribution metadata 不能代替实际导入版本。跨 rank 或实验的已加载依赖证据不同即拒绝比较；历史缺失证据保持未知，不补写。升级采集代码后重建基线，不能混用缺失字段与新字段。

`runtime_types.optimizer` 记录训练器实际构建的 optimizer container 类型，`runtime_types.activation_checkpoint` 记录重计算策略配置类型；两者在配置 override 生效后采集。完整构建后配置另存为 `runtime_config-rank*.json`。Callable 和 partial 使用稳定名称与实参记录，避免进程内存地址制造配置漂移。切换 optimizer 状态驻留可允许执行类型与 override 变化，optimizer 算法及超参数仍锁定。

候选在 `config` 中显式填写这两个 `runtime_types.*` 字段时，它们作为运行后必须匹配的类型断言，无需加入 `allowed_changes`，也不转成训练参数。未声明的类型变化、断言不匹配或 optimizer 算法/超参数变化仍拒绝。预期值使用类型的完整限定名，空组件使用字符串 `None`。

使用其他受支持入口时可提供 `metrics_file`，格式如下。JSON 的 `source` 声明要求对应真实未截断来源，不接受通过解析截断 stdout 伪造该等级。

```json
{
  "source": "full_precision_json",
  "steps": [
    {"step": 11, "tokens": 4096, "seconds": 1.0, "loss": 1.234567890123, "grad_norm": 0.567890123456, "memory_gib": 40.0}
  ],
  "effective_config": {"training.global_batch_size": 1},
  "workload": {"model": "与 task 中完整 workload 相同；此处仅展示格式"},
  "log_tps": {
    "source": "console", "rank": 0, "world_size": 1,
    "rows": [{"step": 11, "tps": "4,096", "line": "step: 11 loss: 1.23457 tps: 4,096"}]
  },
  "compile_stable": true,
  "deterministic": true,
  "lifecycle": {"tokens": 163840, "seconds": 50.0, "checkpoint_complete": true, "cache_condition": "cold"}
}
```

上例只展示格式，实际需要完整 workload 和全部测量 step。`tokens/seconds` 为每 optimizer step 的有效 token 数与耗时；不重复累计 CP/TP/PP 副本。原生 wrapper 的稳定性计数仅覆盖 Dynamo unique_graphs；外部 kernel/JIT 编译仍需额外 timeline 或计数器证据。`compile_stable` 需有无重编译证据，`deterministic` 需实际 deterministic 配置和执行支持。生命周期 tokens 是固定工作量；seconds 使用实际进程时长，checkpoint_complete 需保存完成证据，不能由 returncode=0 推断。

TensorBoard 默认标签为 `loss_metrics/global_avg_loss`、`grad_norm`、`time_metrics/end_to_end(s)` 和 `throughput(tps)`；事件必须同 step 覆盖且无重复。该来源需保证 tokens 的会计定义与实际任务一致。默认打屏指标还必须在有效配置元数据中提供来自实际日志的 `log_tps`，TensorBoard 的高精度 tps 不代替打屏值。旧 session 未指定 metric 时仍按有效 token/s 统计。

## Candidate

候选 JSON 字段：

- 必填 `id`、`hypothesis`、`evidence`（非空字符串列表）。
- `measurement_stage`：默认 `screen`，运行 trial_repeats 次；最终集成设置 `final`、新 ID、`reference=baseline`，运行 final_repeats 次。必须提供完整组合配置/命令与源码，dependencies 不自动应用补丁。
- `config`：相对 reference 的期望配置变化，键必须列入 allowed_changes；不会自动将键翻译成 launcher argv。需要同时给出能使变化生效的完整 `argv` 或 `env`。
- `argv/env`：可选启动命令及环境。`argv` 与候选所继承的那次运行比较，没有 `reference` 时与基线比较：启动命令、子命令（如 `activation-checkpoint:selective`）和已有参数必须保留，只能改变 `allowed_changes` 中已声明且未被锁定的配置项，改后的值须与候选 `config` 中的期望值一致，其余改动一律拒绝；从父候选继承的参数不需要重新声明。命令行按 tyro 的写法解析：布尔取反写作 `--section.no-key`，多值参数的值依次跟在选项后面。env 变化需允许 `env.NAME`，最终 actual config 仍受校验。
- `workload`：可选，只允许与 session 完全相同；`numerical_change=true` 需要 tolerance 精度设置。
- `dependencies/conflicts`：候选 ID 列表；`reference`：可选已初筛或最终通过的运行组 ID，用于从当前组合构建下一项；final 固定为 baseline。带 `reference` 的候选做两次精度检查：相对父候选只按本候选自己的 `numerical_change` 判定，相对原始 baseline 则按整条引用链中是否出现过数值变化判定。

[候选示例](../examples/candidate.example.json) 展示声明与实际 argv 同时改变 dataloader 的方式。复杂代码候选的变更由 Agent 在可回退 worktree 内实施并记录源码指纹；CLI 不生成 patch。[最终集成示例](../examples/final-candidate.example.json) 展示 final 字段与完整配置；实际使用前替换全部任务值和依赖。

profile 使用 task 内独立 `profile.argv/config/env`；`--candidate` 可选，用于选择该候选及其 reference 的训练配置，然后应用诊断配置。性能 candidate 不能修改 `profiler.*`，即使列入 allowed_changes 也拒绝。profile 原始产物不参与性能比较。不要修改 session 中固定的实验设置，以掩盖精度或训练行为的变化。每次完整无 profiler 重复加载指标后，先与原始 baseline 检查实际配置、输入身份及精度；失败则停止剩余重复。精度失败保留 `precision_failed` 判定，即使不足 3 次重复也不能归类为单纯样本不足。默认中间候选运行 1 次即可 compare，初筛通过返回 `status=screened, screened=true, accepted=false` 并可继续组合。最终集成新 ID 独立运行 3 次后才可 accepted。`--max-new-runs` 仅限制本次启动数；再次 trial 只补齐该阶段未完成的计划次数，不自动为 screen 追加到 3 次。

## 命令

`analyze` 返回 `host_timeline_diagnostics`，包含按 trace/rank/host step 的设备空隙、显式 HostToDevice 与 CANN launch 关联、同步重叠和提前提交线索。`deep_analysis.host_bound.host_bound` 为 `true` 或 `null`：前者表示局部下发假设有时间线支持，后者表示证据不足，不等于排除 Host Bound。Free 占比仅作背景，不再触发判定，收益上界保持 `null`。当前支持带明确 Ascend process metadata 的单设备 Chrome trace；仅 CSV/DB 不建立自动下发归因。详见 [Host 时间线分析](../skills/train-profile-analysis/references/deep-analysis.md#5-host-launch-vs-device-bound时间线关联)。

以下实验命令沿用已有 session 接口；命令中的 SPEC、SESSION 等表示实际已发现路径或 ID，不可直接执行占位值。脚本位置与任务变量见 [命令位置与变量](../skills/train-performance-tuning-workflow/references/workflow.md#命令位置与变量)。

```bash
python .agents/plugins/model-training-tuner/scripts/tune.py inspect --spec SPEC
python .agents/plugins/model-training-tuner/scripts/tune.py resolve --spec SPEC --candidate CANDIDATE
python .agents/plugins/model-training-tuner/scripts/tune.py baseline --spec SPEC --output SESSION
python .agents/plugins/model-training-tuner/scripts/tune.py baseline --spec SPEC --output SESSION --max-new-runs 1
python .agents/plugins/model-training-tuner/scripts/tune.py baseline --resume --spec SPEC --output SESSION
python .agents/plugins/model-training-tuner/scripts/tune.py profile --session SESSION
python .agents/plugins/model-training-tuner/scripts/tune.py analyze --path TRACE_PATH
python .agents/plugins/model-training-tuner/scripts/tune.py collect --session SESSION --run PROFILE_RUN_ID --timeout 600
python .agents/plugins/model-training-tuner/scripts/tune.py trial --session SESSION --candidate CANDIDATE
python .agents/plugins/model-training-tuner/scripts/tune.py compare --session SESSION --candidate GROUP_ID --reference GROUP_ID
python .agents/plugins/model-training-tuner/scripts/tune.py report --session SESSION
python .agents/plugins/model-training-tuner/scripts/tune.py status --session SESSION --tail-lines 10 --record
python .agents/plugins/model-training-tuner/scripts/tune.py resume --session SESSION
python .agents/plugins/model-training-tuner/scripts/tune.py stop --session SESSION
python .agents/plugins/model-training-tuner/scripts/tune.py extend-budget --session SESSION --wall-seconds 28800 --reason "补充候选及组合复测"
```

`extend-budget` 只能在没有实验运行、且遗留 worker 已核实退出时执行。`--wall-seconds` 是从 session 创建时计算的总时长，`--max-trials` 是总启动次数；两者只允许增加。命令追加原值、新值、时间和原因，不改原始 task、精度要求、重复次数或单次实验超时。资源增加须在当前任务授权范围内，不能用来绕过用户设定的上限。

`analyze` 接受已有 `trace_view.json`、`kernel_details.csv` 或 trace 目录，在每 trace/rank/stream 内计算区间并集；分类为启发式，未知部分保留。返回值含 `deep_analysis` 启发式诊断块：step 时间线分解、逐 collective 体积/带宽/bound 分类（读取 `communication.json`）、per-rank skew、host-bound 判定、小算子融合机会，每条发现含 `gain_upper_bound_fraction` 与 `derived_from`；厂商字段集中在 `deep_profiling.VENDOR_PROFILES`，产物缺失时该块降级为显式说明而非报错。Kernel CSV 按名称、类型、设备、输入 shape/dtype 聚合调用次数、累计/平均/最大耗时，并返回前 30 项；累计耗时仅用于发现候选，不能作为关键路径或 step 耗时。聚合最多保留 10000 组，超限行和无效耗时显式计数；存在这些行时结果不完整。单独分析 CSV 返回 `diagnostic_only`，不能证明训练收益。未解析的 Ascend 数据先用 `scripts/parse_profiling_data.py` 生成 trace。`compare` 省略 reference 时使用原始 baseline。输出 JSON 包含状态、收益和证据路径；完整 artifact 名称以返回值为准。返回码 0 表示操作完成（compare 为 screened 或 accepted，必须读取状态区分）；比较未通过初筛/验收、预算 deferred 或实验未完成时返回 2，输入/运行校验错误返回 1。重复 candidate ID 不应覆盖旧实验，reference 需要指向实际已记录组。

`collect` 仅回收退出码为 0 且进程已退出的 profile 任务，不重新启动训练，也不将结果标为已通过性能验收。默认允许 600 秒回传；原始失败理由留在 artifact_recoveries。回传遇到 SSH 255 最多重试 3 次，属于只读远程操作；训练失败不会被后续回传错误覆盖。`--local-only` 分析已回传产物。大体积压缩包保存到磁盘后安全解包，Chrome trace 按 event 增量解析，避免整包载入内存。

低带宽时，可在原始数据所在服务器上使用同版本分析器及 [msprof-analyze](../skills/train-profile-analysis/references/msprof-analyze.md) 离线分析，保留 raw 数据和产物索引，手工回传摘要、日志及所需证据并记录分析位置和范围。当前 CLI 没有远端分析或最小回传策略：`profile/collect` 仍全量回传输出树，`analyze` 只读执行机器上的路径。`collect --local-only` 会重新分析本地原始产物，不能用于导入远端摘要；手工结果不得标为自动 collect 已完成。

流式 trace 解析同时核对完整 JSON 外层、事件数组分隔符和尾部；截断或非法事件保留警告，已读到的普通统计可供有限诊断，但不据此输出肯定的 host 下发结论。此检查不等于自动证明预期 rank、训练 step、采集能力或代表性全部完整，仍需执行 profiling 技能的完整性校验。

`deep_analysis.step_timeline.devices` 使用来源路径与本地 device 的联合键，保留逐 step 和元信息 rank；skew 仅比较共同有效 Step ID。`communication_details` 为逐文件列表，兼容字段 `communication_detail` 仅单来源时有值；通信输出包含字段覆盖和明确的链路流量/带宽口径，逻辑消息与总线带宽未知时为 `null`。fusion、rank skew 的收益上界以及 coverage 两个比例均为 `null`，不能再用累计耗时或代表设备占比推导整网收益。通信 `bound` 保留为 `indeterminate`，`observation` 仅陈述报告字段，`event_reconciliation.status=unverified` 明示尚未核对设备事件；旧 `latency_or_skew_bound` / `bandwidth_sensitive` 标签不再输出。字段与范围见 [深度分析契约](../skills/train-profile-analysis/references/deep-analysis.md)。

`status` 可在协调器运行期间查询，不占 session 锁，也不启动或停止任务。返回各 rank 已观察 step、最近完整公共 step 的最大耗时、有效 token 和全局标量一致性，以及有限日志尾部。尚未观察全部 rank 或文件正在写入时不宣称完整 step；查询失败记录 inspection_error，不改变任务状态。`--record` 追加到 session 的 `progress.jsonl`，Agent 的假设、选择和结论另行记录。

`resume` 校验存活进程及 session 状态，不重复启动已有任务；新实验由明确 `trial` 操作启动。`stop` 仅终止 PID/启动时间等身份仍匹配的本 session 进程组；不能使用名称匹配或 killall 清理服务器。`stop` 写入 `cancelled` 标记，`resume` 核对到没有活跃的本任务进程后才清除；若任务仍存活则保持停止状态。明确执行 `resume` 后可用 `trial` 继续同一不可变候选，已完成的重复不会重新启动。`compare` 不清除取消标记。

身份文件缺失时，`resume` 按本次运行的输出目录查找本地 worker：仍在运行则保持未完成，确认不存在才解除占用，无法读取进程表时保持未知。`stop` 同样可以终止这类没有身份记录的本地 worker。

基线补跑前先执行 `resume` 核实退出。`baseline --resume` 只接受与已有 session 完全相同的 task，补齐未完成的重复，不替换原始基线或失败记录。存在未核实的 worker 时仍拒绝启动。

配置预检和训练都在启动前记录 `pending_worker_identities`，只有确定退出才清除；各命令结果保存在 `worker_results`。失联后拒绝后续验证、新实验和 compare，`status` 仍可只读查看待核实身份。`resume/stop` 覆盖这些命令及旧 session 的辅助验证失联记录；确认退出只解除占用，不补造验证成功。远端身份文件缺失保持未知，不能当作进程已退出；须恢复连接/身份或人工核实，不重启训练来探测。

`baseline --max-new-runs 1` 用于先确认一次完整训练可运行；它和 `trial` 的同名参数只限制本次新增运行数，不修改 task 中的重复次数。重复尚未完成时返回 2，不能作为稳定基线或性能通过证据。补跑仍使用原 task 和 `--resume`。

`status` 的 `phase` 区分环境检查、源码部署、训练、产物回传、profile 分析和证据校验。`execution_status=completed` 只说明执行命令成功退出；回传或校验期间整体状态保持 `validating`，完成校验后才写 `completed`。历史运行未记录该字段时保持缺失。

候选可用 `source_repo` 指定独立的本地 TorchTitan-NPU checkout。省略时沿用 reference 的源码目录或原 task 的 `repo`；该次运行从实际目录记录 Git/补丁、打包和部署。先冻结该候选源码再补齐重复，不改原始基线目录。同组源码、环境、输入与精度检查仍然生效；源码目录变化不会解除固定训练设置。

同组重复的实际配置（除运行输出字段）与完整 `run_spec` 必须一致，包含 argv/env；候选允许变化项仅用于参考与候选之间比较，不能绕过锁定字段或允许组内漂移。运行规格修订后使用新候选，保留旧组证据。

新运行在启动前和读取时检查 `metrics_file/tensorboard_dir` 均位于本次唯一输出目录内，拒绝外部固定文件、`..` 越界及符号链接越界；相对路径统一从 run dir 解析。这收紧了旧版允许任意绝对指标路径的行为，用相对路径或 `{run_dir}` 迁移；历史 session 已保存的 evidence 仍可只读 compare，不重写原始记录。本机成功执行结束后再次核对源码指纹，记录 `provenance_after/source_stable`；发现运行期间源码变化时结果保持未验证，需冻结后重新采集。

对候选采集 profile 时，如果 `profile.argv` 是基线命令加诊断参数，工具只追加诊断部分，保留候选自身的编译和 FSDP 等 CLI 设置。其他独立 profile 命令按原样执行，仍需核对有效配置与诊断差异。

## 只读方法与算子文档查询

```bash
python "$TUNER_PLUGIN/scripts/tune.py" guide --list
python "$TUNER_PLUGIN/scripts/tune.py" guide --topic communication
python "$TUNER_PLUGIN/scripts/tune.py" guide --recipe moe-chain
python "$TUNER_PLUGIN/skills/train-graph-optimization/scripts/compile_evidence.py" --run-dir "$TUNER_RUN_DIR" --log "$TUNER_RUN_DIR/torchrun"
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" search swiglu
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" --docs-path "$TUNER_DOCS_FILE" show npu_swiglu
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" --docs-path "$TUNER_DOCS_FILE" list --prefix npu_mhc
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" scan mhc --root "$TUNER_TORCH_NPU_ROOT" --glob '*native_functions*.yaml'
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" scan swiglu --root "$TUNER_CANN_API_ROOT" --glob '*.h'
```

`guide` 不需要 task/session，不访问服务器、不启动训练、不修改源码。默认返回全部方法；`--list` 返回简表，`--topic` 与 `--recipe` 返回限定路径，三项参数互斥。输出包括 `status=guidance_only`、`runtime_verified=false`、目录来源、专项 skill 的实际安装路径及各路径的源码搜索、操作、验收与失败条件。支持 kernel、memory、communication、parallel、compile、precision、host、lifecycle、runtime 九类主题。未知主题或 recipe 返回 1；读取失败返回错误，不能回退为猜测建议。

`compile_evidence.py` 是独立 CLI，只读汇总一次运行的编译证据，不导入 torch、不启动训练。`--run-dir` 读取 run 目录下 wrapper 写入的 `metrics-rank*.json` 和 `effective_config-rank*.json`；`--log` 接受日志文件或目录，可重复；两者至少提供一个。输出包含 `status=artifact_summary`、`runtime_verified=false`、各 rank 的 `compile.*` 配置、Dynamo `unique_graphs` 的变化及发生步、`compile_stable`、首步与稳态耗时，以及日志中编译入口、regional Inductor、`recompile_limit` 命中等签名的行号。`unique_graphs` 只覆盖 Dynamo，日志匹配只用于定位；GraphTrainer 的 FX 捕图和外部 kernel JIT 需要各自的证据。run 目录没有指标文件且没有可读日志时返回 2。

`query_ops.py` 是独立 CLI，静态解析当前 Python 环境的 torch-npu distribution 文档；`--docs-path` 可指定目标 wheel 的 `_op_plugin_docs.py`，必须放在子命令前。工具不执行文档源码、不导入 torch_npu。输出包含 `status=documentation_only`、`runtime_verified=false`、文档路径、SHA256、文档中的算子数；显式指定文档时 `distribution_version=null`，不从文件路径猜版本。`show` 返回完整接口文档，`search` 按名字和文档检索摘要，`list` 列出名字，可按前缀过滤。

找不到 distribution、文件、支持的文档格式或指定算子时返回 2 和 `unavailable`；查询无匹配返回空列表。文档大小上限 8 MiB。AST 查询仅支持字面量 `_add_torch_npu_docstr(name, doc)`，不执行动态表达式。该证据不能证明实际导入版本、SoC 支持、autograd/backward 或图模式兼容；目标版本的最小 forward/backward 与整网验证仍由专项技能执行。

同名文档按内容去重并保留全部来源行号，不因一个算子的重复文档阻断其他查询。不同内容列入 `ambiguous_operators`；`search` 返回各份摘要及 `variant_count`，`show` 返回 `documentation_variants` 和 `ambiguous`。只有一份时同时保留 `documentation` 字段；有多份时需逐份核对，不自动选取或拼成统一签名。

`scan KEYWORD --root PATH` 搜索已核实的包目录或源码文件；--root/--glob 可重复，不与 --docs-path 混用。不要求 wheel 文档存在，适用于注册 YAML、Python 扩展、CANN 头文件、元数据及匹配版本的源码。名称匹配忽略大小写，英文名称同时支持下划线与 CamelCase 写法。返回 `source_scan_only`、`runtime_verified=false`、文件/行号/片段/SHA256、实际范围、读取失败和截断信息。

默认 --limit=50、--max-files=10000，可分别调整至 1..1000、1..100000；单文件最多读取 8 MiB。只读支持的文本类型，不执行源文件、不导入扩展、不检查动态库符号，不展开子目录符号链接。上限、不可读或非 UTF-8 文件会使 `incomplete=true`，需缩小范围或补查；无命中不表示无可用算子。无效参数或 root 不存在返回 2，成功查询返回 0；包路径发现、动态库补查和训练验收见 [算子检索](../skills/train-operator-replacement/references/operator-discovery.md)。

## 精度比较

`trial` 结束后以及执行 `compare` 时，CLI 按[测量与精度](measurement-precision.md#精度验证)的规则，比较候选运行与参考运行的逐 step `loss` 和 `grad_norm`。结果中的 `level` 取 `exact_scalars`、`tolerance_scalars` 或 `unverified`；为 `tolerance_scalars` 时，`metrics` 给出各项指标的数值。CLI 不运行外部的算子检查或收敛验证命令；模块级的前向、反向对比按指南 3.2 节由专项技能完成。

历史 session 中的 `kernel_check`、`convergence` 结果和 `reproducible_scalars` 等级属于已移除的机制。`resume` 仍会核对这类辅助命令遗留的远程进程身份，但新的试验不再产生它们。

## 报告判读

Profile 运行记录 `diagnostic_config_changes`，显式列出相对候选训练配置的非 profiler 字段差异。默认诊断运行 10 步，只采集本次第 6 步。缩短 `training.steps` 可能改变学习率调度，此次运行仅用于瓶颈分析。

acceptance 必须同时满足未污染的稳定测量、精度、实际配置、环境和固定工作量检查。`screened` 只表示单次初筛；`accepted` 表示最终集成的重复验收通过。默认验收打屏 tps，端到端收益另以同工作量和 cache 条件复测。报告保留原始 baseline、最佳已验证组合、每轮接受/拒绝理由、收益与噪声门槛、峰值内存、精度等级、冷启动/checkpoint 成本、可复现命令及 deferred/未验证项。PR 草稿按仓库模板只填写已取得证据。

远程执行返回 `remote_failed` 时，进程可能仍在服务器运行。`trial` 在启动前拒绝未经核实退出的旧任务；`resume` 通过保存的 PID/start_time/PGID/UID 身份只读确认，SSH 不可达则保持未知并拒绝继续。`stop` 同样覆盖这些任务，只停止本 session 已核实的进程。连接恢复或 worker 退出不自动证明训练完成，未收集和验收的结果保持未验证。

`report` 将完整配置、命令和内部路径保存在 `report.md`；`pr_draft.md` 仅生成已验证范围、收益、重复次数和相对证据引用，不自动复制内部报告或 session 标识。仓库模板内容原样保留，模板自身的私有信息仍需在发布前检查。
