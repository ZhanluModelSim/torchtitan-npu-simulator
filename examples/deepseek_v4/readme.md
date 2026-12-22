# DeepSeek-V4 training examples

本目录只保留少量稳定入口，模型规模、序列长度、并行策略和量化方式优先通过 CLI 覆盖，不为每一种组合新增独立脚本；性能与显存实测台账见 [BENCHMARK.md](BENCHMARK.md)。

## 入口关系

Flash 多机训练以 `deepseek_v4_flash_cpt_4k_a3.sh` 为公共基线：

```text
deepseek_v4_flash_cpt_4k_a3.sh
└── deepseek_v4_flash_cpt_4k_a5.sh
    └── deepseek_v4_flash_cpt_1024k_a5.sh
```

- `deepseek_v4_flash_cpt_4k_a3.sh`：公共训练参数、override、checkpoint、optimizer 等基线配置，默认通过 CLI 启用 model 编译，backend 为 `inductor`。
- `deepseek_v4_flash_cpt_4k_a5.sh`：增加 A5 运行环境和默认 block-FP8 量化，其他配置复用 A3 基线。
- `deepseek_v4_flash_cpt_1024k_a5.sh`：继续复用 A5 4K 入口，只通过 CLI 覆盖 1M 所需的 CP、DP、序列长度和 global batch size，量化默认随 A5 4K 入口继承。
- 用户普通 CLI 参数位于默认选项之后，因此可以覆盖默认值（A5 的 activation-checkpoint 子命令仍在末尾），包括使用 `--extension.quantization.no-enable-quantized-training` 切换到 BF16。
- MoE 强制负载均衡（`--debug.moe-force-load-balance`）仅用于调试；完整 Pro A5 4K 入口默认启用，其他入口需要时在命令末尾显式追加。

## 编译配置

编译通过 CLI 配置。Flash A3/A5 默认使用 `inductor`，只编译 `model`。在示例命令末尾追加
`--compile.backend inductor` 可显式指定 backend，追加 `--compile.no-enable` 可关闭编译。
独立入口若未默认启用编译，需同时传入 `--compile.enable --compile.components model`。

## 常用环境变量

运行前至少根据环境设置以下路径和节点信息：

```sh
export NODE_IPS="192.168.1.10,192.168.1.11,..."
export HF_ASSETS_PATH=/path/to/DeepSeekV4_tokenizer
export CKPT_SAVE_LOAD_PATH=/path/to/save_or_resume_ckpt
export CKPT_INIT_LOAD_PATH=/path/to/init_hf_ckpt
```

A5 默认每节点使用 8 张 NPU，A3 默认每节点使用 16 张 NPU；需要改变时设置 `NGPU`。

## 裁剪 Debug 模型

Debug/performance 验证优先使用等价裁剪模型，避免为了快速验证直接启动完整规模模型。这里统一放置不同规模的裁剪 Debug 入口，卡数不是这一节的分类依据。

### 1P mini 模型

```sh
bash examples/deepseek_v4/debug/deepseek_v4_mini_1p_cpt_2k_a3.sh

USE_GOLDEN=1 \
bash examples/deepseek_v4/debug/deepseek_v4_mini_1p_cpt_2k_a3.sh
```

### 8P Flash 16-expert Debug

```sh
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a3.sh \
  --training.steps 10
```

A5 debug 入口在 A3 基线上启用 block-FP8 量化与 selective activation checkpointing：

```sh
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a5.sh \
  --training.steps 10
```

A5 性能优化入口（`deepseek_v4_flash_8p_cpt_4k_a5_perf.sh`）基于 `4k_a5.sh` 封装，默认开启
负载均衡 MoE 路由、`MBS=2`、`fsdp-reshard-after-forward never` + 跨 GA 权重复用、SelectiveAC 尾 6 层
免重算（`skip_last_layers=6`）配合编译态 NovaSwap 激活卸载、DistMuon `swap_optimizer`（2 驻留组 /
512 MiB 上限）及异步 DataLoader（常规自然路由训练与精度对齐请继续使用 `4k_a5.sh`）：

```sh
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a5_perf.sh \
  --training.steps 12 --lr-scheduler.total-steps 12
```

A3 入口的并行与训练参数可用环境变量覆盖（默认值不变）：`TP`、`PP`、`EP`、`CP`、`DP_SHARD`、`SEQ_LEN`、`MBS`、`GBS`、`STEPS`；A5 入口继承这些覆盖，默认 `MBS=2`，另提供 `AC_MODE`（默认 `selective`，可选 `full`、`memory-budget`、`none`）。QAT 变体复用 A5 入口并追加 MXFP4 QAT：

```sh
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_qat_4k_a5.sh \
  --training.steps 10
```

需要采集 profile 时显式追加：

```sh
--profiler.enable-profiling
```

### 32P Pro 32-expert Debug

Pro 32-expert 是独立的裁剪模型 debug/performance 入口，不与 8P Flash launcher 强制复用：

```sh
NODE_IPS="${NODE_IPS}" \
bash examples/deepseek_v4/debug/deepseek_v4_pro_32p_cpt_4k_a5.sh \
  --compile.enable \
  --compile.components model \
  --compile.backend inductor \
  --training.steps 20
```

128K 场景不新增 launcher，只通过 CLI 改变并行和训练配置：

```sh
CP=32 NODE_IPS="${NODE_IPS}" \
bash examples/deepseek_v4/debug/deepseek_v4_pro_32p_cpt_4k_a5.sh \
  --compile.enable \
  --compile.components model \
  --compile.backend inductor \
  --parallelism.data-parallel-shard-degree 1 \
  --parallelism.data-parallel-replicate-degree 1 \
  --training.seq-len 131072 \
  --training.global-batch-size 8 \
  --training.steps 20
```

A5 脚本默认启用 block-FP8；如需 BF16，请在命令末尾追加后文的禁用选项。

### 导出和加载 Debug Hugging Face checkpoint

导出 checkpoint：

```sh
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a3.sh \
  --dump-folder "$PWD/export_ckpt" \
  --checkpoint.folder checkpoint \
  --checkpoint.enable \
  --checkpoint.no-load-only \
  --checkpoint.last-save-in-hf \
  --training.steps 1 \
  --debug.seed 42 \
  --debug.deterministic
```

导出结果位于 `$PWD/export_ckpt/checkpoint/step-1`。从该 HF checkpoint 冷启动时，使用新的或空的输出目录，避免已有 step checkpoint 优先触发 resume：

```sh
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a3.sh \
  --dump-folder "$PWD/load_ckpt" \
  --checkpoint.folder checkpoint \
  --checkpoint.enable \
  --checkpoint.initial-load-path "$PWD/export_ckpt/checkpoint/step-1" \
  --checkpoint.initial-load-in-hf \
  --training.steps 1 \
  --debug.seed 42 \
  --debug.deterministic
```

## 多机完整模型训练

### A3 4K

```sh
NODE_IPS="${NODE_IPS}" \
bash examples/deepseek_v4/deepseek_v4_flash_cpt_4k_a3.sh \
  --training.steps 500
```

### A5 4K

```sh
NODE_IPS="${NODE_IPS}" \
bash examples/deepseek_v4/deepseek_v4_flash_cpt_4k_a5.sh \
  --compile.enable \
  --compile.components model \
  --compile.backend inductor \
  --training.steps 20
```

### A5 Pro 4K

`deepseek_v4_pro_cpt_4k_a5.sh` 使用完整 61 层、384 专家的
`deepseek_v4_pro_deepep` recipe。默认 64 节点 × 8 设备，FSDP=512、EP=128、
GBS=4096、MBS=1；融合、golden 及不同 CP 配置统一使用该默认 MBS，降低显存需求。
训练参数仍可通过末尾 CLI 显式覆盖。

```sh
NODE_IPS="${NODE_IPS}" \
bash examples/deepseek_v4/deepseek_v4_pro_cpt_4k_a5.sh --training.steps 5
```

该入口默认启用 model/inductor 编译、selective AC、MoE 强制负载均衡和 block-FP8，
并关闭 swap optimizer。selective AC 从保存列表移除 mm/bmm，以重计算降低激活保存量。
默认路由是性能调试配置，不代表自然路由的精度或性能结果。
`USE_GOLDEN=1` 选择标准 dispatcher/reference 算子并不传入量化参数，默认 MBS=1；
强制负载均衡和 AC 设置仍保留。完整 64 节点 A5 训练、精度及性能尚未实机验收，
已完成的 launcher/配置检查和 CI A3 smoke 不替代该验收。

Pro FSDP512 下显式开启 FSDP 预量化，但白名单仅含 `.attention.wq_b`：其本地
权重为 `[128,1536]`，满足 64 对齐；`wo_a` 与 `indexer.wq_b` 分别仅 32/16 行，
必须排除。384 专家在 FSDP512/EP128 下采用 `Shard(1)`，不在当前预量化支持范围内，
因此 routed experts 也被排除。另显式配置 LI FP8、KV norm MXFP8（block size 64）；
这些量化配置仅用于非 golden 路径。

### A5 64K

64K 不需要新增 launcher，直接在 A5 4K 入口上覆盖训练和并行参数：

```sh
CP=8 NODE_IPS="${NODE_IPS}" \
bash examples/deepseek_v4/deepseek_v4_flash_cpt_4k_a5.sh \
  --compile.enable \
  --compile.components model \
  --compile.backend inductor \
  --parallelism.data-parallel-shard-degree 16 \
  --parallelism.data-parallel-replicate-degree 1 \
  --training.seq-len 65536 \
  --training.global-batch-size 128 \
  --training.steps 20
```

### A5 1M

1M wrapper 只提供该场景的默认 CLI 覆盖；仍可在命令末尾继续覆盖：

```sh
NODE_IPS="${NODE_IPS}" \
bash examples/deepseek_v4/deepseek_v4_flash_cpt_1024k_a5.sh \
  --compile.enable \
  --compile.components model \
  --compile.backend inductor \
  --training.steps 20
```

等价的主要差异参数为：

```sh
CP=128 \
--parallelism.data-parallel-shard-degree 1 \
--parallelism.data-parallel-replicate-degree 1 \
--training.seq-len 1048576 \
--training.global-batch-size 8
```

## A5 量化与 BF16

所有 A5 脚本（`*_a5.sh`）默认启用 block-FP8 量化训练，等价于自动追加：

```sh
--extension.quantization.enable-quantized-training \
--extension.quantization.recipe all_block_fp8
```

例如 A5 64K、1M 和 Pro 32P 命令均默认使用该量化配置。其中 Flash CPT 的 A5 入口（多机 4K 及其派生 64K/1M、8P debug）在此基础上还默认启用 FSDP 权重预量化（`--extension.quantization.enable-fsdp-prequantize`）。多机 4K 入口默认 DP_SHARD=128，64K/1M 通过 CP/DP 覆盖得到的有效 FSDP 切分度同为 128；该切分度下均分切分的投影（wq_a、wkv、wo_b、shared experts）无法满足预量化的 64 对齐约束、启动即报错，因此 4K 入口将 `fsdp-prequantize-fqns` 收窄为任何切分度下都保持对齐的投影（wq_b、wo_a、indexer.wq_b、routed experts）。8P debug 入口在 DP_SHARD=8 下使用显式白名单：列入全部 dense 投影（含 wkv，8 卡切分后仍为 64 行），并排除 routed experts —— EP=8 时其 FSDP mesh（`efsdp = dp_shard * cp * tp / ep`）为 1，不发生 all-gather，预量化只会提前生成一份量化权重，增高峰值显存占用。对齐约束及“结构性 no-op 回退 / 对齐失败报错”的区别详见 `docs/feature_guides/low_precision_training.md`。

需要保留 BF16 训练方案时，在命令末尾追加以下选项，覆盖脚本默认值：

```sh
--extension.quantization.no-enable-quantized-training
```

A3 脚本不默认启用量化；如需 A3 量化训练，请显式传入上面的 enable 和 recipe 参数。

## Profiling

需要采集 profile 时显式开启：

```sh
--profiler.enable-profiling
```

公共 A3 基线提供如下 schedule，A5 Flash 直接继承，用户仍可通过 CLI 覆盖：

```sh
--profiler.profile-freq 1 \
--profiler.profiler-warmup 0 \
--profiler.profiler-active 1 \
--profiler.profiler-repeat 1 \
--profiler.profiler-skip-first 4
```

如需不依赖 recipe 固定单次采样窗口，请在命令末尾完整追加：

```sh
--profiler.enable-profiling \
--profiler.profile-freq 10 \
--profiler.profiler-warmup 3 \
--profiler.profiler-active 1 \
--profiler.profiler-repeat 1 \
--profiler.profiler-skip-first 0
```

## Checkpoint 说明

Flash 多机 CPT 基线默认启用 `--checkpoint.load-only`，即只负责加载，不会保存新的训练 checkpoint。需要保存时必须显式覆盖：

```sh
--checkpoint.no-load-only
```

当 `checkpoint.folder` 已存在有效的 `step-*` checkpoint 时，TorchTitan 会优先 resume，该情况下 `checkpoint.initial-load-path` 不作为冷启动来源；要从 `initial-load-path` 冷启动，请使用新的或空的 `checkpoint.folder`。

## LoRA 微调

完整 Flash 模型的 BF16 LoRA 训练复用 A3 4K 公共入口，节点、数据和基座路径使用上面的环境变量：

```sh
NODE_IPS="${NODE_IPS}" \
bash examples/deepseek_v4/deepseek_v4_flash_lora_4k_a3.sh \
  --optimizer.name AdamW \
  --training.steps 500 \
  --checkpoint.interval 100
```

该入口使用 `deepseek_v4_flash_lora` recipe（dense/expert rank 16、alpha 32），并开启 checkpoint 保存。优化器沿用 CPT 默认值，传入 `--optimizer.name` 可覆盖。周期 checkpoint 用于续跑，最后一步导出 PEFT adapter。模型规模、并行配置和其余默认参数继承 A3 公共入口，命令末尾的 CLI 参数仍可覆盖默认值。A5 可用 `CONFIG=deepseek_v4_flash_lora_deepep bash examples/deepseek_v4/deepseek_v4_flash_cpt_4k_a5.sh --checkpoint.no-load-only --checkpoint.save-training-state` 复用 A5 CPT 的 block-FP8 默认配置和 deepep override。

配置、部分参数训练、native checkpoint 恢复、PEFT 导出和离线合并见 [LoRA 功能指南](../../docs/feature_guides/deepseek_v4_lora.md)。
