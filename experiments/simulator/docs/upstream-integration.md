# 同进程调用与结果交付

本指南供平台或脚本调用已经接入的训练模型；新模型开发见[模型接入流程](model-integration.md)。使用普通安装或 editable 安装后的 `torchtitan_simulator`，不把源码目录加入 `sys.path`，不安装第二套捕获器。

## 环境与入口

导入前加载实际 CANN 环境并设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`。主包、sidecar、torchtitan 和可选 `torchao_npu` 必须配套；实际路径检查见[开发导航](developer-guide.md)。同进程允许串行调用，不支持宿主已初始化 process group、嵌套或并发会话。

```python
from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.runner import simulate

options = SimulationConfig(
    config="kimi_k3_smoketest",
    seq_len=16,
    world_size=4,
    expert_parallel_degree=2,
    activation_checkpoint_mode="selective",
)
workload = simulate(options)
annotations = workload.iteration.schedule.annotations
summary = annotations["memory_plan"].to_summary_dict()
assert summary == annotations["memory_summary"]
assert workload.step_templates and workload.schedule_plan is not None
```

返回 `WorkloadGraph`，不是文件路径或性能结果。失败保留原异常，不返回空图，不退回 build-only。默认不创建目录；显式 `output_formats=["mem"]` 才导出显存文件。

需要兼容已有字符串参数数组的调用方，可直接调用同一个 CLI 函数：

```python
from torchtitan_simulator.cli import main

workload = main(
    [
        "--config",
        "kimi_k3_smoketest",
        "--training.seq-len",
        "16",
        "--simulation.world-size",
        "4",
        "--parallelism.expert-parallel-degree",
        "2",
    ]
)
```

`main(argv)` 完整模式返回图，`--build-only` 返回构建报告。shell 使用 `python -m torchtitan_simulator`；当前 setuptools 的 `torchtitan-simulate` 直接绑定返回对象的 `cli.main`，可能把返回对象传给 `sys.exit` 而退出为非零，不将其作为推荐 shell 入口。该已知入口问题不影响模块入口或 Python API。

## 配置位置与常用映射

参数真源为 [SimulationConfig](../torchtitan_simulator/config.py) 和 [CLI](../torchtitan_simulator/cli.py)，可运行 `python -m torchtitan_simulator --help` 查全部 CLI 选项，不维护另一份冻结 parser JSON。

| Python 字段 | CLI | 含义 |
| --- | --- | --- |
| `config` | `--config` | 已支持 preset，或满足当前模型族契约的 `module.factory` |
| `world_size`／`logical_rank` | `--simulation.world-size`／`--simulation.logical-rank` | 逻辑 world 及本次捕获 rank |
| `seq_len`／`num_mtp_modules` | `--training.seq-len`／`--training.num-mtp-modules` | 序列长度及 MTP 数量，仍受模型结构限制 |
| `local_batch_size`／`global_batch_size` | `--training.local-batch-size`／`--training.global-batch-size` | 原生 batch 配置，推导 GA；不把正式模板扩成 GA 份 |
| `data_parallel_replicate_degree` 等并行字段 | `--parallelism.data-parallel-replicate-degree` 等 | DP replicate/shard、TP、CP、EP；PP 只能为 1 |
| `activation_checkpoint_mode` | `--activation-checkpoint.mode` | `none`／`full`／`selective` |
| `selective_ac_save_ops` | `--simulation.selective-ac-save-ops` | selective 保存集合，未传使用默认，空列表与未传不等价 |
| `training_dtype` | `--training.dtype` | 原始参数 dtype；当前完整捕获使用 float32 |
| `mixed_precision_param`／`mixed_precision_reduce` | `--training.mixed-precision-param`／`--training.mixed-precision-reduce` | 实际计算参数与归约 dtype，不是纯内存假设 |
| `optimizer_name`／`muon_ns_steps` | `--optimizer.name`／`--optimizer.muon-ns-steps` | 保留 recipe 默认或显式选择 AdamW／DSV4 Muon；可选覆盖 Muon 迭代次数；见 [Muon 范围与依赖](muon.md) |
| `enable_quantized_training` | `--extension.quantization.enable-quantized-training` | 显式启用原生 MXFP8，默认关闭 |
| `enable_fsdp_allgather_fp8` | `--simulation.enable-fsdp-allgather-fp8` | 需启用量化训练，控制 FSDP AllGather 和 ReduceScatter，默认关闭。见 [FSDP 通信视图](capture-runtime.md#fsdp-通信视图) |
| `quantization_recipe` | `--extension.quantization.recipe` | 当前仅 `all_mxfp8` |
| `memory_parameter_storage_dtype` | `--simulation.memory-parameter-storage-dtype` | 仅投影常驻本地参数 shard 字节 |
| `memory_offload_ac_saved_tensors` | `--simulation.memory-offload-ac-saved-tensors` | 激活卸载执行图及静态预算 |
| `memory_offload_params`／`memory_offload_params_scope` | `--simulation.memory-offload-params`／`--simulation.memory-offload-params-scope` | 参数 H2D 与梯度 D2H 事实及 modeled 传输；scope 为 `all` 或 `(0,1]` 比例（按注册序保留其余参数组驻留），见[优化器卸载](optimizer-offload.md)与[激活卸载](activation-offload-design.md) |
| `memory_offload_optimizer_states` | `--simulation.memory-offload-optimizer-states` | AdamW／DSV4 Muon 独立状态卸载；整段并行近似及工作缓冲口径见[优化器卸载](optimizer-offload.md) |
| `enable_bsa_fusion` | `--simulation.enable-bsa-fusion` | multi_head_moe 的 BSA 虚拟融合开关，默认关（模型跑参考实现的 eager 算子）；仅影响 multi_head_moe 捕获 |
| `output_dir`／`output_formats` | `--simulation.output-dir`／`--simulation.output-formats mem` | 可选显存导出位置／格式 |
| `model_overrides` | `--model-overrides.*` | 类型化模型几何覆盖，按 preset 重建原生配置树 |
| `override_imports` | 无对应通用 CLI | Python 显式替换默认 override 列表；并非追加，慎用空列表 |

默认参数和约束应读当前代码，不根据环境 `WORLD_SIZE`／`RANK`／`NGPU` 自动推导。`world_size = DP replicate × DP shard × TP × CP`，shard=-1 自动推导；EP 须整除 DP shard × TP × CP。默认目标设备为 A5。当前仅支持 PP=1，拒绝 FP8 EP dispatch。

### 模型几何与 selective AC

`ModelOverrides` 与 `MoEOverrides` 使用同一套 Python、CLI 和字段查询入口。内置 DeepSeek-V4、DeepSeek-V3.2、GLM-5.2 及 DeepSeek-V4.1 的 Flash／debugmodel 文本 preset 各自公开支持的字段。V4.1 文本支持 `moe_inter_dim`、`moe_args.num_experts` 和 `moe_args.top_k`。Flash 文本预设还支持 `table_padding_multiple`，默认 2048。该值只对齐 Engram 物理表行数，哈希空间保持原样。须确保每张表的补齐行数可被 EP 整除。已有 checkpoint 续训应沿用原对齐值。自定义 factory 维护自己的原生配置树。捕获准备先重建模型及依赖的 loss 或优化器配置，再应用原生并行、精度和算子 override。`compress_ratios` 与 `index_share_pattern` 在 Python 中使用 tuple，在 CLI 中使用空格分隔的多值列表。

DeepSeek-V3.2 和 GLM-5.2 支持 `dim`、`n_layers`、`vocab_size`、`n_heads`、`n_dense_layers`、`inter_dim`、`moe_inter_dim`、`q_lora_rank`、`kv_lora_rank`、`qk_nope_head_dim`、`qk_rope_head_dim`、`v_head_dim`、`index_n_heads`、`index_head_dim`、`index_topk`，以及 `moe_args` 下的 `num_experts`、`num_shared_experts`、`top_k`、`route_norm`、`route_scale`。GLM-5.2 另支持 `index_share_pattern`。省略 `n_dense_layers` 时，缩短主干会将超过新深度的默认 dense 层数截到新深度。配置预检调用原生模型校验并行与几何的组合。字段与原生配置间的映射见 [model_overrides.py](../torchtitan_simulator/model_overrides.py)。

上述两个 DSA 系列的 Meta 捕获要求词表可由 TP 均分。启用 sequence parallelism 时，CP 本地序列长度也须可由 TP 均分。内置 preset 采用默认分块数与本地序列长度的最大公约数。自定义工厂的分块数须整除本地序列长度。

V4.1 的专家数需满足 EP 切分，`top_k` 需在专家数范围内。改变上述三个字段会重新建立专家矩阵、共享专家宽度、路由和 Muon 配置。原生注意力层角色与 Engram 由各自的 preset 工厂生成。示例使用 A5 逻辑捕获目标。

```bash
python -m torchtitan_simulator --config deepseek_v4_1_debugmodel_text \
  --simulation.target-npu-device-type a5 --training.seq-len 128 \
  --model-overrides.moe-inter-dim 128 \
  --model-overrides.moe-args.num-experts 12 --model-overrides.moe-args.top-k 4
```

Selective AC 的合法集合与组合规则归 [selective_ac.py](../torchtitan_simulator/selective_ac.py)。当前 token 包括 `full`、`none`、`default`、`compute-intensive`、`attention`、`linear`、`mm`、`gmm`、`quant-mm`、`comm`、`all-to-all`、`max`，但合法名字不意味着所有组合都支持；`none` 独占，额外 `all-to-all` 扩展当前拒绝。默认原生 collective 策略不等于额外扩展。只有 selective 模式接受 save-set。

MXFP8 由开关选择，不使用旧 `_baseline_bf16`／`_baseline_mxfp8` preset，也不按模型名推断量化。完整精度和模型支持范围见[能力矩阵](capability-matrix.md)。

## 返回对象的消费边界

| 位置 | 内容和约束 |
| --- | --- |
| `workload.step_templates` | F/B/O 等原生捕获模板，节点保留数据／控制依赖；遍历全体模板建立全局 ID 索引 |
| `workload.schedule_plan` | 原生 action／slot 计划；不能与平台 L1/L2 命名直接等同 |
| `workload.iteration.schedule.annotations` | 捕获事实、配置、梯度验证、通信和静态内存等注记 |
| 同级 `host_timings` | 单次宿主阶段墙钟诊断，每阶段 seconds／calls；包含嵌套子项，不可直接求和，不是模拟设备耗时，见 [Muon 规划与计时](muon.md#原生规划效率与宿主计时) |
| 同级 `capture` | 实际预热／捕获边界，见稳态捕获专题；旧结果缺失不补造 |
| 同级 `memory_plan`／`memory_summary` | 正式静态内存对象和摘要，单位 bytes，不依赖文件 |
| `workload.captured_workload` | 完整源图，用于审计；默认下游消费返回的 FSDP 通信视图 |
| `node.attrs["tensor_semantics"]` | 自定义算子的真实角色及轴，见[语义说明](custom-tensor-semantics.md) |

F 内可能交错 lm_head/loss backward，不能只按 `phase` 切 F/B。原始 ID 不重编号，也不承诺跨次调用恒定。通信组、成员顺序、owner 和 stream/event 依赖保留；`stream_wait` 零耗时但必须等待前驱，不能作为缺模型算子丢弃。详见[捕获契约](capture-runtime.md)及[流控制](stream-control-dependencies.md)。

本仓不交付 FLOPs 或预测时间；未知算子的内存诊断不是性能 miss。四项峰值是本 rank、单 microbatch 捕获下的静态逻辑 storage 预算，不乘 GA，不加 allocator reserved/cache。优化器状态与激活驻留的处理见[静态显存](steady-state-memory.md)。

## 导出与接入验收

`output_formats=[]` 不写文件；`["mem"]` 写 `memory/memory_summary.json` 和事件／timeline／storage／保存值／FSDP 等诊断明细。`export_result()` 也按该选项控制。无 JSON/HTML/DOT 图导出；平台自行保存其公共图快照。导出非原子事务，I/O 失败可能留下部分文件，每次使用独立目录，旧文件不自动清理。

接入至少运行一次完整 F/B/O，再在同一进程顺序执行第二次，检查返回图可消费、梯度齐全、图无环、状态不泄漏，且第一张图仍可读取。验证缺失与无状态零值的区别，不能只比较输出文件是否存在。真实模型测试入口见 `tests/test_dsv4_capture.py`、`tests/test_kimi_capture.py`、`tests/test_memory_delivery.py` 和 `tests/test_runtime.py`；新模型步骤见模型接入流程。

## 只读配置目录

`torchtitan_simulator.configuration_metadata.describe_configuration()` 从 `SimulationConfig`、已登记的原生 preset 工厂和 DeepSeek-V4 几何读取逻辑生成表单元数据。返回相对训练配置的 `model_reset_paths`、公共 `fields` 和 `models`；字段的 `default`、选项和赋值使用 Python 原生值，由平台统一编码 TOML literal。`None` 表示没有可用默认提示，不代表 TOML 值。

每个模型条目的 `identity` 只包含 `config`；`assignments` 另设置默认 MTP 数量。选择模型时只重置 `config`、`model_overrides` 和结构字段 `num_mtp_modules`，保留精度、并行、输入、优化器和卸载配置。缺失字段继承原生默认，提示值无需写入任务。支持几何覆盖的 preset 从原生配置树读取字段和默认值。对有效 DSA 草稿查询未填写的 `n_dense_layers` 或 `index_share_pattern` 时，字段提示取重建后的有效值。实际捕获在 `model_configuration.geometry` 记录 DSA 和 V4.1 的有效几何字段。

目录生成会导入框架配置，但不创建模型、不执行 override、不抓图，不加载任意用户 `module.factory`。普通 `torchtitan_simulator` 导入仍不加载 Torch。目录不是运行时预检或捕获成功证明。

### 按草稿查询一个字段

`describe_configuration_field(simulation, path, candidates=...)` 面向已登记的 preset，路径相对训练配置。它保留草稿其他字段，用 `prepare_capture_config` 分别预检当前组合与每个候选。闭合枚举默认列出声明的值；DP 和 batch 等整数范围可通过 `candidates` 指定要比较的点。候选的 `available` 和 `reason` 描述这次配置预检，模型构建、图形状和算子执行仍要现场验证。查询可加载内置 recipe 及其原生 override，禁止通过草稿导入自定义 factory 和非空的显式 override 模块列表。

有效草稿和可用候选的 `reason`、`failed_check`、`failed_path` 均为 `null`。被拒绝的草稿和候选均保留原生错误详情 `reason`，并通过 `failed_check` 标识失败检查。能定位到单个字段时，`failed_path` 给出相对训练配置的路径段。例如在 DeepSeek V4 的 BF16 基础参数草稿上查询 TP，候选会报告 `capture_dtype` 和 `["training_dtype"]`。GBS、微批与 DP 共同造成整除冲突时，检查为 `batch_divisibility`，路径为 `null`。无结构化来源的原生错误返回 `native_configuration` 和 `null`。

```python
from torchtitan_simulator.config import SimulationConfig
from torchtitan_simulator.configuration_metadata import describe_configuration_field

draft = SimulationConfig(world_size=4, local_batch_size=1, global_batch_size=2)
result = describe_configuration_field(draft, ["tensor_parallel_degree"], candidates=[1, 2])
assert not result["validation"]["valid"]
assert [choice["available"] for choice in result["field"]["choices"]] == [False, True]
```

在上例中，TP=1 时自动分片得到 DP=4，每个微步需要 4 个样本，与 GBS=2 冲突。TP=2 时 DP=2、GA=1。合法草稿的 `batch_configuration` 返回本地微批、有效 GBS、DP 复制与分片度、总 DP 度和 GA。GBS 继承原生 recipe 的负数哨兵时，按一个微步取值；显式 GBS 必须是「本地微批 × DP 度」的正整数倍。现场执行使用同一份已准备的 batch 配置。仅需原生模型配置时仍可使用 `prepare_config`，捕获预检还检查模型族已知的参数 dtype 限制。
