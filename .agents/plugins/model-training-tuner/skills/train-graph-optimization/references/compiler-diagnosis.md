# 捕图、编译与后端诊断

执行链、配置与环境的分析结论写入 `analysis/compile-stack.md`，每项尝试的编译计划记录在 `attempts/<ID>/compile-plan.md`。本页代码路径相对目标训练仓；目标安装可能与本机不同，版本和符号以实际导入为准。

## 1. 画出到实际执行链并核对配置

记录实际 Trainer、模型并行入口、编译区域、mode、tracer、backend、pass pipeline、device runtime、AC/optimizer 接入点和源码版本。以下层次分别找证据，其中一层通过不证明其余层可用：

| 层次 | 要确认的问题 | 常见失败证据 |
| --- | --- | --- |
| 入口与包装 | 调用了哪个 compile，包住模型/层/loss/更新的哪部分，AC、compile 与 FSDP 的包装顺序 | flag 被启动脚本覆盖、旧模块被加载、只构造不执行 |
| Dynamo/FX tracing | Python 和 tensor 输入如何形成图 | graph break、非 primitive metadata、数据依赖 guard |
| backward/重算 | 是否有 autograd 图，保存值及副作用如何处理 | 只支持 forward、AC 重放不一致、mutation |
| graph passes | pass 实际命中哪些节点，顺序与依赖是否正确 | pattern 未匹配、通信依赖被移动、错误 alias |
| backend/lowering | 算子如何落到目标 kernel | unsupported op、fake/meta 不完整、ABI/JIT 错误 |
| runtime/replay | 执行的是新输入与正确状态吗 | 静态 buffer 未更新、stream/event、第二批错误 |

标准路径的包装顺序由模型的 `parallelize` 函数决定，当前通常是先用激活检查（AC）包住 block，再编译，最后做 FSDP 包装。AC 重算发生在编译后的反向中，上游为此设置了 `skip_fwd_side_effects_in_bwd_under_checkpoint`：依赖 Python 副作用的状态更新不会在重算时重新执行。新增这类状态时，同时审计 eager、AC 重算和编译后的 forward。

### 两条路径的配置入口

当前上游基线的 `CompileConfig` 只有下表第一行的四个字段。`fullgraph` 和 `dynamic` 不是配置项，由代码决定；修改它们属于模型 `parallelize` 的代码改动，登记为独立候选。

| 路径 | 字段 | 说明 |
| --- | --- | --- |
| 普通 `torch.compile` | `compile.enable`、`compile.components`、`compile.backend`、`compile.enable_async_tensor_parallel` | `components` 实际消费 `model` 和 `loss`；`backend` 默认 `inductor`，验证捕图时用 `aot_eager`；上游对每个 TransformerBlock 调用 `compile(backend, fullgraph=True)`，并启用 `capture_scalar_outputs` |
| GraphTrainer | `compile.mode`（`aot_fx_trace`，或已弃用的 `jit`）、`backend`、`pass_pipeline`、`passes`、`enable_passes`、`disable_passes`、`debug_graph_passes`、`memory_policy`、`inductor_compilation`、`numerics_changing_optim`、`ep_overlap` 等 | DeepSeek V4 通过 `graph_trainer_deepseek_v4_*` 配置进入，内置 `mode="aot_fx_trace"`、`memory_policy="full"`，并禁用 `cudagraph_pass`；字段含义以目标版本的 `GraphTrainerCompileConfig` 为准 |

各模型对编译范围的处理不同，按实际入口核对：

- `torchtitan_npu/models/deepseek_v4_1/parallelize.py` 的 `_apply_compile_v4_1` 使用 `dynamic=False`；backend 为 `inductor` 且未开启强制负载均衡时 `fullgraph=False`，并把 dispatch/combine 包成 eager 边界。强制负载均衡改变真实路由，只能用于对照固定 split 时的行为。
- `torchtitan_npu/override/qwen3_5/parallelize.py` 沿用上游 `apply_compile`，在 AC 之后分别编译语言模型和视觉编码器；只在 `aot_eager` 下为每个 block 隔离重编译缓存，以适应多模态输入的 shape 变化。
- 其他模型先查 `models/<模型>/parallelize.py` 或对应 override 中的编译调用，不凭同系列模型推断。

### 启动脚本与参数优先级

`scripts/run_train.sh` 只透传 CLI 参数，并在启动 Python 前默认设置 `TORCHINDUCTOR_NPU_BACKEND=ascendc`。示例脚本各自硬编码编译参数，并在末尾转发 `"$@"`：例如 `examples/deepseek_v4/deepseek_v4_flash_cpt_4k_a3.sh` 默认启用 `model` 的 `inductor` 编译，Qwen3.5 的 debug 示例默认关闭编译。后出现的参数覆盖前值，所以切换 backend 时在命令末尾追加；不要假设空参数能抵消前值，需要更换 components 时写出完整取值。每次运行都以 `runtime_config-rank*.json` 中解析后的 `compile.*` 为准。

通过 CLI 登记候选时，在 `config` 中写出期望的 `compile.*` 键并列入 `allowed_changes`，同时提供携带相同变化的完整 `argv` 或 `env`；CLI 不会把配置键翻译成启动参数。

## 2. 核对 Inductor 的运行环境

Inductor 在 NPU 上有两级 backend，分别选择，不能互相替代：

| 设置 | 作用 | 核对方式 |
| --- | --- | --- |
| `--compile.backend inductor` | Dynamo backend | 运行后有效配置中的 `compile.backend` |
| `TORCHINDUCTOR_NPU_BACKEND=ascendc` | Inductor 内部的 NPU Codegen，即 AscendC AutoFuse | 必须在 `import torch` 之前设置。`run_train.sh` 与 `run_train_multinodes.sh` 均默认设置；直接通过自定义入口或裸 `torchrun` 启动时须在每个节点的 `import torch` 前显式导出 |

在训练实际使用的容器和解释器中执行下面的只读检查，确认 AscendC backend 已随 `torch_npu` 安装；检查不导入 `torch_npu`，目录存在也不证明它在运行时可用：

```bash
python - <<'PY'
import importlib.metadata as metadata
import json
import os
from pathlib import Path

try:
    dist = metadata.distribution("torch_npu")
    backend = Path(str(dist.locate_file("torch_npu/_inductor/ascendc")))
    result = {"torch_npu": dist.version, "ascendc_backend_dir": str(backend), "exists": backend.is_dir()}
except metadata.PackageNotFoundError:
    result = {"torch_npu": "unavailable"}
result["TORCHINDUCTOR_NPU_BACKEND"] = os.environ.get("TORCHINDUCTOR_NPU_BACKEND")
print(json.dumps(result, indent=2))
PY
```

分析机上的安装不能代替服务器证据。旧环境可能同时装有独立的 `inductor_npu_ext` 包，它与 `torch_npu/_inductor/ascendc` 同源，同一进程导入两者会因算子重复注册而报错；以训练进程实际导入的那一份为准。Inductor 报缺少运行时模块时，记录为环境限制，并用 `aot_eager` 的结果只说明捕图和反向可用。

缓存和调试选项会改变编译耗时或执行行为。缓存目录的变量名随 `torch_npu` 版本不同：本仓文档按配套版本列出 `TORCHINDUCTOR_NPU_EXT_CACHE_DIR`（默认 `/tmp/.npu_kernels_<user>`）；较新的版本移除了该变量，AscendC 产物改放在 `TORCHINDUCTOR_CACHE_DIR` 的 `ascendc` 子目录。使用前在目标环境的 `torch_npu/_inductor/ascendc/config.py` 中核对。区分冷、暖缓存时为本次实验指定独立的缓存目录，不清空共享缓存。下列选项只用于诊断运行，正式测量前撤销：

| 选项 | 影响 |
| --- | --- |
| `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1` | 强制重新编译，启动时间变长 |
| `TORCH_COMPILE_DEBUG=1` | 输出 lowered/fallback 摘要和编译产物 |
| `TORCHINDUCTOR_NPU_EXT_DEBUG`（较新版本为 `TORCHINDUCTOR_ASCENDC_DEBUG`） | 可能改变 fallback 和融合结构；较新版本的多个选项用逗号分隔 |
| `ASCEND_LAUNCH_BLOCKING=1` | 改为同步下发，破坏异步执行 |

## 3. 从运行产物读取编译证据

CLI 运行结束后用只读脚本汇总：

```bash
python "$TUNER_PLUGIN/skills/train-graph-optimization/scripts/compile_evidence.py" \
  --run-dir "$TUNER_SESSION/runs/<运行 ID>" --log "$TUNER_SESSION/runs/<运行 ID>/torchrun"
```

脚本读取 `contract.json` 中的 `checkpoint_step` 与 `warmup_steps`、`metrics-rank*.json` 中 wrapper 在每个 optimizer step 后记录的 Dynamo `unique_graphs`（`compile_counts`）和逐步耗时，以及 `runtime_config-rank*.json` 中的 `compile.*`（缺失时回退到 `effective_config-rank*.json` 并标明来源），输出：

- 每个 rank 的 `unique_graphs` 首末值、新增图捕获事件（`graph_additions`，标注是否首次捕获）及按 `checkpoint_step + warmup_steps` 计算的预热后新增图捕获次数（`graph_additions_after_warmup`）、wrapper 给出的 `compile_stable`，以及全 rank 完整性（`missing_ranks`、`all_ranks_observed`）；`unique_graphs` 增长包含首步冷捕获与新路径首次触发，真实重编译需结合日志中的 `Recompiling function` 或 Dynamo `recompiles` 计数确认；
- 首步耗时、稳态耗时中位数和预热额外耗时。预热额外耗时是预热各步耗时减去相同步数的稳态耗时，只作诊断；
- 日志中编译入口、regional Inductor、`recompile_limit` 命中、`Recompiling`、graph break 和后端失败签名（`BackendCompilerFailed`、`InductorError`、`LoweringException`、`CompileError`）的出现次数与行号。

日志匹配只用于定位，需要回到对应行确认。`recompile_limit` 命中可以出现在 `unique_graphs` 已经稳定之后，两者分别记录。`unique_graphs` 只统计 Dynamo 捕获的图，GraphTrainer 的 FX 捕图和外部 Triton、TileLang、CANN JIT 不在其中，这些路径用各自的编译日志、pass dump 和 timeline 作为证据。`compare` 会拒绝 `compile_stable` 不为 true 的运行，并提示 `Compilation/JIT stability has not been demonstrated`。

CLI 之外的诊断运行只传 `--log`。需要 Dynamo 细节时，在独立的诊断进程中设置 `TORCH_LOGS=graph_breaks,recompiles,guards`，大任务先限定到少量 rank、step 和层。GraphTrainer 使用 `debug_graph_passes` 字段或目标版本提供的 tracer/pass dump，不期待 Dynamo 日志覆盖它的 FX 捕图。每种 backend 的 dump 参数先查版本文档，日志和 IR 放在本尝试的 evidence 目录。

每次 pass 改动保留前后 IR、节点或调度摘要，记录 pattern 是否命中、计算/通信依赖、额外 copy/reshape 和 kernel 数的变化。移除通信 wait、提前复用 buffer 或增大重叠，都要检查 rank 一致性和真实的 event 依赖；源码中出现 pass 名不代表 pass 已执行。

## 4. 按原因选择最小修复

| 原因 | 检查/候选 | 必须保留的语义 |
| --- | --- | --- |
| `.item()`、`.cpu()`、日志或统计 | 确认是否只用于观测，移到编译边界或降低诊断频率 | 控制流、loss、指标定义及同步依赖 |
| Python 数据依赖分支 | 受支持的 tensor 表达、局部 eager 或更小 region | 分支结果与真实路由，不强制选择某分支 |
| shape/stride/Python 值 guard 反复变化 | 记录 guard 差异；支持时用符号维度，或限定明确的边界 | 输入范围，不能关闭 guard 以忽略差异 |
| metadata/dataclass 叶子不支持 | 展开 tensor，注册可逆的 pytree，区分常量和每 batch 数据 | 字段对应、对象重建、动态 counts/offsets |
| 自定义 op 不可追踪 | schema、fake/meta、autograd 与后端转换 | dtype/shape、alias/mutation、完整反向 |
| mutation/alias/缓存写入 | 识别 owner 和写后读依赖，核对 functionalization | optimizer/scale/RNG 更新次数、共享参数 |
| collective/stream 不可入图 | 保留 eager 边界，或使用已支持的图通信路径 | 全 rank 同序、异步完成、buffer 生命周期 |

GraphTrainer 的 `minimal_fx_tracer` 要求 `attention_masks` 中的 dataclass 可按 pytree 展开时，按字段核对 flatten/unflatten 与嵌套 dataclass，可参考 `torchtitan_npu/models/deepseek_v4/metadata.py` 与 `torchtitan_npu/models/deepseek_v4/aclgraph_metadata.py` 中的注册方式。每 batch 的 tensor 和计数不能注册为常量；重建的类型、字段路径及新输入必须一致。

上游对每个 block 使用 `fullgraph=True`，`dynamic` 由 Dynamo 自动判定。完整成图是诊断手段：无法捕获的 Python 行为会直接报错，而不会静默拆成多个图。动态 shape 是否可用取决于后端；调整 `dynamic` 或提高 recompile 上限都是代码改动，需要作为独立候选验证，提高上限可能只是推迟失败并增加内存。

先在独立诊断副本执行目标 region 的 forward、loss、backward 和一次原 optimizer 更新，使用实际的 dtype、layout、AC 和分片。诊断后端只用来定位失败层，不能当作目标后端的性能证据。修复代码放在允许的 NPU 扩展位置，不修改上游 checkout 或共享依赖。

## 5. 常见失败签名与处理

| 失败签名 | 所在层 | 处理 |
| --- | --- | --- |
| 目标区域已执行，`unique_graphs` 始终为 0 | 入口与包装 | 检查启动脚本的参数覆盖、实际导入的模块，以及编译入口是否被调用 |
| 含 eager 通信边界的 block 在先 AC、后 compile 的顺序下整体退回 eager | 入口与包装 | 用最小前后向用例比较先 compile、后 AC 的行为，再在真实分片和重计算下验证；结论只适用于所测模型 |
| 配置为 `aot_eager`，日志出现 `regional_inductor is enabled`，报错落在 AscendC 代码生成 | lowering | 模型含 FlexAttention，该区域由 regional Inductor 编译；缩小到不含 FlexAttention 的区域验证捕图，或修正该区域的 lowering |
| `graphsafe_run_with_rng_state(npu.npu_fusion_attention.default, ...)` 处的断言只接受 CUDA/XPU | lowering | 在独立实验进程中试验 `torch._functorch.config.graphsafe_rng_functionalization = False`，保持原编译范围、seed、确定性设置和重算策略；采纳前验证 RNG 推进、重算梯度和参数更新的一致性 |
| AscendC 代码生成报索引表达式无法表示为标准跨步偏移（`cannot be represented as a standard strided offset`） | lowering | 动态符号维度下读取转置视图的寻址不受支持；改写该区域的布局或调用方式后重测，作为独立候选 |
| `inductor` 后端下 loss、梯度或中间结果与 eager 不一致，或出现 NaN | 精度 | 按[精度诊断](../../train-debugging/references/precision-debugging.md#5-inductor-ascendc-编译后的偏差)使用 AutoFuse 精度定位技能，先确认偏差由捕图和反向，还是由 AscendC 引入（若该文件尚未合入当前仓库，先记录缺少精度诊断依赖，改用 eager、`aot_eager`、`inductor` 逐张量对比定位首个分歧） |
| Inductor 报缺少运行时模块 | 环境 | 按第 2 节核对容器和解释器，记录环境限制 |
| 各层差异使编译变体叠加，达到 `recompile_limit` | Dynamo tracing | 记录每层的 guard 差异，参考经验卡中按 block 隔离重编译的做法 |
| 模型级编译在第 2 步出现 NaN，更小的区域正常 | runtime | 保留失败记录，不换到其他后端继续测；缩小范围后用新候选验证，并定位首个产生非有限值的算子 |

遇到被追踪的反向不支持原地累加权重梯度一类的报错时，按目标版本中模型或 GraphTrainer 的做法调整对应属性，并核对调整后 FSDP 下的梯度是否变化。

## 6. NPU 后端能力不能互相代替

下表是 2026-10-22 查阅的官方文档边界；链接跟随上游分支变化，执行前按安装包版本或 commit 重新核对。

| 实际路径 | 必须确认的能力边界 | 本任务中的处理 |
| --- | --- | --- |
| TorchAir Ascend-IR / GE | 后端通过 `get_npu_backend` 构造，配置走 `CompilerConfig`；原生 `torch.compile(mode/options)` 不是通用的 NPU 优化参数 | 查实际 converter、训练反向和通信支持，再测一次完整更新 |
| TorchAir `npugraph_ex` | 当前官方约束为推理场景，暂不支持反向流程与随机数算子 capture；其 `options` 与 GE 也不同 | 要求完整训练捕获的候选先判为当前版本不适用，不因 forward 示例成功而替换训练后端 |
| 本仓 GraphTrainer ACLGraph | 在前反向 joint FX 图上按分段捕获稳定计算区域（`mutation-functionalization+aclgraph`），路由专家与动态节点保留在图外；当前要求 `compile.mode=aot_fx_trace`、`inductor_compilation=regional`、`PP=1`、`CP=1`，关闭 MTP、EP overlap 与 Auto Overlap | 作为本仓已验证的训练路径，按[DeepSeek-V4 ACLGraph](../../../../../../docs/feature_guides/dsv4_aclgraph_implementation.md)核对适用边界与任务队列模式差异，不与 TorchAir `npugraph_ex` 混为一谈 |
| 当前仓 GraphTrainer / AscendC AutoFuse / 其他 backend | 有各自的 tracing、SPMD、反向生成和 pass 链 | 按本仓实现及实际 backend 检查，不能用 TorchAir 的支持或限制代替验证 |

来源：[Ascend-IR 快速上手](https://github.com/Ascend/torchair/blob/master/docs/zh/ascend_ir/quick_start.md)、[npugraph_ex 约束与配置](https://github.com/Ascend/torchair/blob/master/docs/zh/npugraph_ex/quick_start.md)。后续版本扩展训练支持时，记录具体版本及完整训练证据后再解除对应限制。

推理编译示例不证明 backward、optimizer 或训练通信可用。同样区分动态 shape 泛化、分档/padding 与真实动态控制流：固定 sequence 并不固定 MoE 的 tensor 内容或通信 splits。把数据依赖的计数转成常量、限制路由或复制首批 buffer，都不能算消除重编译。研究形状分档时，先证明模型 mask、padding、有效 token 和梯度语义，再把额外计算、显存和图数量计入结果。

## 7. 入口核对命令

```bash
rg -n 'compile|GraphTrainer|pass_pipeline|backend' torchtitan_npu/models torchtitan_npu/extensions/torchtitan/experiments/graph_trainer examples
rg -n 'graph_break|dynamic=|fullgraph=|torch._dynamo.disable' torchtitan_npu/models torchtitan_npu/override
rg -n 'pytree|register_dataclass|flatten|unflatten' torchtitan_npu/models torchtitan_npu/patches
```

- NPU GraphTrainer 扩展在 `torchtitan_npu/extensions/torchtitan/experiments/graph_trainer/`，兼容 patch 在 `torchtitan_npu/patches/torchtitan/experiments/graph_trainer/`。`GraphTrainerEx.Config` 的 `compile` 字段使用上游的 `GraphTrainerCompileConfig`，与普通 `CompileConfig` 的字段不能互换。
- `models/deepseek_v4/parallelize.py` 的 GraphTrainer 入口拒绝 `spmd_types` backend 和 CP；其他模型须各自查入口，不能凭同属 DeepSeek 推广。
- 先读目标仓的 [torch.compile 与 AutoFuse](../../../../../../docs/feature_guides/torch_compile.md)、[DeepSeek-V4 GraphTrainer](../../../../../../docs/feature_guides/deepseek_v4_graph_trainer.md)、[DeepSeek-V4 ACLGraph](../../../../../../docs/feature_guides/dsv4_aclgraph_implementation.md)、[自动通信重叠](../../../../../../docs/feature_guides/graph_trainer_auto_overlap.md)和 [EP overlap](../../../../../../docs/feature_guides/graph_trainer_ep_overlap.md)，再对照当前源码及实际 runtime 配置。

官方背景：[PyTorch 编译故障排查](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_troubleshooting.html)、[动态 shape](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html)；[TorchAir](https://github.com/Ascend/torchair)用于核对具体 NPU 后端及版本配套，不能直接证明当前训练组合已支持。
