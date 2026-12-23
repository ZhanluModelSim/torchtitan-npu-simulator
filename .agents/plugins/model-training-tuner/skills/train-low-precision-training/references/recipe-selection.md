# 低精度 recipe、范围与部署检查

执行链、环境与 FQN 覆盖分析写入 `analysis/quantization-stack.md`，逐项尝试的 dtype 与 scale 映射写入 `attempts/<ID>/dtype-map.md`。本页代码路径均相对目标训练仓，插件安装目录不必与训练仓同根；执行前按目标 commit 重新核对，不把本页当作硬件支持矩阵。

## 1. 从请求到真实执行

| 对象 | 记录内容 | 需要的运行证据 |
| --- | --- | --- |
| 配置范围 | 模型类型、recipe、FQN 匹配、例外层、converter 顺序 | `Applied TorchAO-NPU quantization summary`、`[Converter] ... matched=... fqns=...` 日志及最终模块类型，不能只列后缀 |
| 参数 | 存储 dtype、master copy、训练/冻结参数、共享权重 | optimizer 实际引用的参数、更新前后值与量化缓存身份 |
| fwd/dgrad/wgrad | 输入、量化格式、累积与输出 dtype | 实际调用算子、shape/stride、backward 路径与回退情况 |
| scale | per-tensor/token/channel/block、轴、编码、布局、更新方式（current vs DTS） | shape、值范围、更新间隔、跨 rank 同步组与保存位置 |
| 通信 | collective、group、payload/scale 字节、pack 布局 | 各 rank 实际调用、白名单生效日志与等待/传输时间 |
| QAT | fake quant 位置、STE/梯度规则、`dst_type_max`、目标格式 | 实际计算 dtype；区分模拟量化误差与原生低位 GEMM |

能力结论按五级区分：**文档/源码存在 → 目标环境可导入 → 局部 fwd/bwd 可运行 → 整网可运行 → 数值与性能已验收**。每项写明证据等级，不能从前一级推导后一级。

### NPU 产品、依赖与只读环境检查

建立 `SoC → CANN/torch_npu → torchao/torchao_npu 版本与导入路径 → 自定义算子 → recipe/格式 → fwd/dgrad/wgrad → shape/packing` 对照表。A2、A3 与 A5 的原生 dtype、算子与反向支持不能互相外推；能构造 `torch.float8_*` tensor 不证明目标 NPU 有对应训练 kernel。当前仓的[低精度训练指南](../../../../../../docs/feature_guides/low_precision_training.md)将低精度训练面向 A5（Ascend 950）硬件，A3 环境上的 BF16 经验不能作为该路径的可用性证据。

在训练实际使用的容器与解释器中运行只读检查（不导入 `torch` 或 `torch_npu`），记录 `torch_npu`、`torchao`、`torchao_npu` 的安装版本与包定位路径：

```bash
python - <<'PY'
import importlib.metadata as metadata
import importlib.util
import json

result = {}
for name in ("torch_npu", "torchao", "torchao_npu"):
    try:
        version = metadata.version(name)
    except metadata.PackageNotFoundError:
        version = None
    spec = importlib.util.find_spec(name)
    result[name] = {"version": version, "origin": spec.origin if spec else None}
print(json.dumps(result, indent=2))
PY
```

分析机上的安装不能代替训练机证据。仓内适配依赖固定版本的 `torchao`（当前指南为 `torchao==0.17.0`）及配套 `torchao_npu`（也可通过 `PYTHONPATH` 加载源码）；上游仓库的配套要求可能与目标基线不同，发现版本冲突时先定位适配版本，不为运行单个 recipe 自动升级共享环境。上游快速开始中的推理示例（如 MXFP8 推理）也不能证明反向训练支持。

除吞吐外，记录实际命中低精度 kernel 的模块数及 fwd/dgrad/wgrad 覆盖；若回退 BF16、额外 cast/layout 或 scale 计算成为热点，应单列回退与转换成本。硬件峰值算力比只能作为候选动机，不能当作预期整网加速比。

## 2. 当前 torchtitan-npu 的核对入口与配置真源

先搜索配置与 converter 消费链：

```bash
rg -n 'QuantizationRecipe|QuantizationExtensionConfig|KVNormQuantizationConfig' torchtitan_npu/config
rg -n 'apply_quantization_converter|_recipe_converters|prequantize|li_quantization|save_block_ops|hif8_scale_interval' torchtitan_npu/extensions/adaptor/torchao
rg -n 'quantization|torchao_npu|all_to_all_quant_format|w4a8_fqns|w8a8_fqns' torchtitan_npu/models examples
```

配置真源为 `torchtitan_npu/config/configs.py`，公开入口为 `torchtitan_npu/extensions/adaptor/torchao/converter.py`（facade，内部拆分为 `recipes.py`、`filters.py`、`param_swaps.py`、`logging_utils.py`、`deepep_token_dispatcher.py`、`configs/` 与 `components/`，规则见[TorchAO-NPU adaptor 规则](../../../../../../torchtitan_npu/extensions/adaptor/torchao/AGENTS.md)）；底层 wrapper 与算子需继续追到实际加载的 `torchao_npu` 包。建议先读[低精度训练指南](../../../../../../docs/feature_guides/low_precision_training.md)理解配置入口，再对照当前源码核实。

核对当前仓实现时的关键检查项：

- **模型与 recipe 映射**：
  - **DeepSeek-V4 / V4.1**：支持 `all_mxfp8`、`all_hif8`、`mix`（attention/shared expert MXFP8 + routed expert Block FP8）、`all_block_fp8`。枚举存在不代表所有硬件和配置组合均可用。
  - **Qwen3.5 dense 模型**（不支持 Qwen3.5 MoE）：支持 `W4A8_MXFP`、`W8A8_MXFP8`、`W4A8_W8A8_MIX`，作用于 full-attention、DeltaNet 与 dense FFN 投影，默认保留 DeltaNet 门控 `in_proj_a`/`in_proj_b` 为 BF16（避免窄 FSDP shard 触发预量化对齐失败）；不量化视觉编码器、embedding、LM head、norm 或 conv。DeepSeek-V4/V4.1 选择上述 Qwen3.5 recipe 会在转换阶段报错。
  - **`W4A8_W8A8_MIX` 自定义 bucket**：`w4a8_fqns` 与 `w8a8_fqns` 仅在该 recipe 下允许设置（其他 recipe 传参会报 `ValueError`），默认分别覆盖 dense FFN 与 attention/DeltaNet 主投影；两者必须互斥，显式后缀零匹配在转换阶段报错，空字符串表示清空对应 bucket。导出 HF 权重时 DeltaNet 的 `in_proj_q/k/v` 会融合为 `linear_attn.in_proj_qkv.weight`，如需量化该融合权重，三者须置于同一 bucket。
- **MXFP4 QAT 与 `dst_type_max`**：`enable_mxfp4_qat` 仅对 DeepSeek `mix`/`all_block_fp8` 的 routed expert 增加 MXFP4 fake quant（先量化到 MXFP4 再反量化到 Block FP8 参与计算），不是原生 4-bit 持久化参数或 4-bit GEMM，在 `all_mxfp8` 下无效；Qwen3.5 `W4A8_MXFP`/`W4A8_W8A8_MIX` 对 W4A8 dense 权重固有启用该 fake quant，不依赖此开关。`dst_type_max`（默认 `0.0`）控制 MXFP4 目标域上限（如 `7.0` 防止最大值截断）；开启 HiF8 DTS（`hif8_scale_interval > 1`）时必须保持 `0.0`，否则配置校验报错。
- **Attention、LI 与 KV Norm 量化**：
  - **DeepSeek-V4 `kv_norm_quantization`**：在 `fqns`（常用 `.attention.kv_norm,.attention.compressor.norm`）输出上的 nope 通道插入 `mxfp8` fake quant（默认 `block_size=32`，A5 脚本用 `64`），不适用于 V4.1 稀疏 attention，不能把后缀匹配当作整个 attention 已量化。
  - **DeepSeek-V4 `li_quantization`**：支持 `fp8`、`mxfp8`、`mxfp4`、`hif8`，反向复用 BF16 `sparse_lightning_indexer_kl_loss_grad`。
  - **DeepSeek-V4.1 QLI/QSLI 与稀疏 attention**：`li_quantization` 仅允许 `mxfp4`，且**必须与 `enable_sparse_attention_quantization` 同开**（单开会被 converter 拒绝，因为量化 selector 消费量化 attention 构造的 schedule）；KV 假量化走 `cann_ops_transformer.kv_compress_epilog`（`quant_mode=3/4`），`swa_kv` 为 `nope_rope_fp8_bf16`（MXFP8，32 元素/BF16 scale），`cmp_kv` 为 `nope_rope_fp4_bf16`（MXFP4，16 元素/BF16 scale，uint8 pack），KV 最后一维须为 128 的倍数；启用前核对 `cann_ops_transformer` 已提供 QLI、QSLI 及其 metadata 算子（建池层的 QLI kernel 及其 metadata 另依赖 `cannbot-dsl`），不再依赖 `cann-recipes-infer` 的 `custom_ops` 算子包（不要再加载它：其旧版 `kv_compress_epilog` 会覆盖同名内置算子），并检查 TopK、候选池（仅 `2048×8` 或不建池）、mask 与辅助损失。
- **HiF8 DTS 与选择性重算关联开关**：
  - `hif8_scale_interval > 1` 启用 HiF8 延迟张量缩放（DTS，配合 `hif8_amax_history_len`），仅支持 `all_hif8` 且要求 `dst_type_max == 0.0`。
  - `enable_save_quant_codes` 目前仅在 `all_hif8` 中接线，用于在 selective-AC 边界保留量化输入/结果。
  - `save_block_ops_level`（`0`～`3`，依次累加重存 MoE routing、attention、mHC 算子）与 recipe 无关，在 `apply_quantization_converter` 入口即执行（早于 `enable_quantized_training` 检查）；它是重计算策略而非位宽变化（显存与重算权衡见[显存与重算调优](../../train-memory-recompute-tuning/SKILL.md)），且在编译路径下**不保证逐位一致**，须独立做精度 A/B。

不机械复制示例 launcher 中的强制均衡路由、极短训练步数或全套量化开关；基线本身已含部分量化时，围绕真实基线单因素增量验证。

## 3. 从运行产物核对量化生效证据

配置开启不等于实际量化命中。运行结束后直接核对运行目录下的 `effective_config-rank*.json` 与训练日志：

```bash
rg -n 'Applied TorchAO-NPU quantization summary|skipping TorchAO-NPU quantization|built [0-9]+ converter|\[Converter\].*matched=|fsdp_prequantize whitelist|MXFP8 communication|KV norm fake quantization|Cannot quantize sharded weight before FSDP|are both empty' \
  "$TUNER_SESSION/runs/<运行 ID>/torchrun"
```

重点核对四类事实：

1. **各 rank 配置一致性**：`extension.quantization.*` 在所有 rank 的 `effective_config-rank*.json` 中应完全一致（CLI `compare` 亦会核查有效配置一致性）；布尔开关关闭需使用 Tyro `no-` 前缀（如 `--extension.quantization.no-enable-fsdp-prequantize`），避免启动脚本默认值残留覆盖。
2. **实际转换摘要**：日志出现 `recipe=... built <N> converter(s); components triggered=...` 与 `Applied TorchAO-NPU quantization summary: {...}` 且各字段与计划一致；未出现或出现 `skipping TorchAO-NPU quantization` 时先查启动参数覆盖顺序。
3. **实际命中 FQN 与通信白名单**：通过 `[Converter] ... matched=<N> fqns=[...]`、`fsdp_prequantize whitelist = user (...)` / `recipe default (...)` 与 `Installed torchao-npu MXFP8 communication on <N> all-to-all dispatcher node(s)` 确认真实覆盖范围。
4. **告警与异常信号**：检查是否有默认白名单跳过项、配置 `ValueError`（如白名单零命中、`w4a8_fqns and w8a8_fqns are both empty`）、对齐 `RuntimeError`（`Cannot quantize sharded weight before FSDP: local shard shape ...`）或 `NaN`/`Inf` 信号。日志核对只确认配置与转换已生效，不替代精度与性能验证。

## 4. Scale、DTS 与缓存生命周期

为每类 scale 或量化缓存写清「生产者 → 消费者 → 更新点 → 失效点 → checkpoint」：

- **即时缩放 vs 延迟缩放（DTS）**：current scaling 每步按当前张量计算 scale；HiF8 DTS（`hif8_scale_interval > 1`）按窗口末步采样的 amax 历史刷新并跨 rank MAX-all-reduce，不能假设两种时序的数值和通信特性等价。在 EP>1 或 PP>1 下启用 DTS 时，须确认跨 rank 归约按同一参数副本组配对，避免不同 expert/层的 amax 混算。
- **权重更新与缓存失效**：optimizer 更新、权重重载或重新分片后，先前的量化权重缓存与 scale 必须失效；连续梯度累积微批之间是否允许复用须有明确依据。
- **Activation scale**：确认由当前 batch 动态生成及是否需要跨 rank 同步；不得将首批 tensor 或 Python 标量固化进编译图。
- **AC replay 与图重放**：确认 AC 重算不会重复推进 amax history 或随机舍入状态，且 forward 与重算使用一致的量化版本；图捕获/重放须真实读取更新后的 scale，且预量化 wrapper 复用须保留原 tensor 对象并通过原地更新，避免触发 Dynamo 重编译。
- **Checkpoint resume**：验证恢复时是否保存或按有证据的规则重建 scale、amax history、scaler 与 RNG；只恢复模型权重不足以证明低精度训练恢复一致。

## 5. 低精度通信成本与分片对齐

### FSDP 权重预量化（`enable_fsdp_prequantize`）

预量化只改变 FSDP 参数 all-gather 的物理 payload，不改变梯度 reduce-scatter 使用的 `reduce_dtype`；逻辑参数、optimizer 与 checkpoint 仍保持原高精度接口。核对以下约束：

- **适用 recipe 与 dtype**：适用于 DeepSeek `mix`（仅 routed experts）、`all_block_fp8`（dense + routed experts）及 Qwen3.5 dense recipes（`W4A8_MXFP`/`W8A8_MXFP8`/`W4A8_W8A8_MIX`）。`all_mxfp8` 与 `all_hif8` 无预量化 scope，与开关同开会报 `ValueError`。`fsdp_prequantize_dtype=mxfp4` 仅将启用了 MXFP4 QAT 的 DeepSeek routed experts 切为 MXFP4 通信（计算前仍转 Block FP8），在 Qwen3.5 dense recipe 下与 `enable_fsdp_prequantize` 同开时会直接报 `ValueError`。
- **白名单与失败语义**：未设置 `fsdp_prequantize_fqns` 使用 recipe 默认白名单（可选模块缺失只打日志）；显式传空列表报 `ValueError`；用户白名单采用严格校验，任一模式未命中直接报 `ValueError`。
- **对齐判定式（fail-fast，不静默回退）**：`fp8` 要求本地分片**末两维**均为 `block_size×2`（默认 64）的倍数；`mxfp4` 要求**末维**满足 `block_size×2` 对齐。对于按 `Shard(0)` 均分的 dense 权重，CP 与 `dp_shard` 折叠为同一切分轴，因此需满足 `dim0 % (64 × dp_shard × cp) == 0` 且 `dim1 % 64 == 0`。不满足时在 `fsdp_pre_all_gather` 中抛出 `RuntimeError: Cannot quantize sharded weight before FSDP: local shard shape ...`，需按实际并行度逐个权重代入判定式收窄白名单，不能照抄其他卡数或模型的脚本白名单。
- **`EFSDP=1` / mesh size 1 副作用**：此时不发生 all-gather，pre-all-gather 返回空 payload，post-all-gather 仍按 `fsdp_prequantize_dtype` 量化本地整权重——没有通信收益，只会提前量化并抬高峰值显存。

### MoE all-to-all 低精度通信（`all_to_all_quant_format=mxfp8`）

需同时启用 `enable_quantized_training` 且 recipe 为 `all_mxfp8`、`mix` 或 `all_block_fp8`，支持标准 EP（`AllToAllTokenDispatcher`）与 DeepEP（`DeepEPTokenDispatcher`）。仅 `EP>1` 发生跨 rank token all-to-all（`EP=1` 为本地重排）。核对四个通信阶段：

- **正向 dispatch & 反向 combine**：传输 MXFP8（`qdata` 与 `scale` 分别执行一次 all-to-all，不拼接为单张量），供专家 grouped MM 前向与 dgrad 直接消费；wgrad 仍需恢复逻辑值后沿分组 M 维重新量化。
- **正向 combine & 反向 dispatch**：保持 BF16（router scores 始终走高精度路径）。

### 通信成本核算

按具体 collective 分开统计 `payload_bytes + scale_bytes + padding_bytes + metadata_bytes`，并拆列 quant、pack、collective、unpack/dequant 与额外同步耗时。局部通信时间缩短不自动等价于 step 收益，必须结合关键路径和计算重叠用无 profiler 整网训练验证。需要 padding 时证明真实长度、mask、通信计数与梯度裁剪恢复正确，多余计算与通信计入成本。

## 6. 参考范围

- 仓内实现与规范：[低精度训练指南](../../../../../../docs/feature_guides/low_precision_training.md)、[TorchAO-NPU adaptor 规则](../../../../../../torchtitan_npu/extensions/adaptor/torchao/AGENTS.md)。
- 外部概念参考：[TorchAO 量化训练](https://docs.pytorch.org/ao/stable/workflows/training.html)与[FSDP scale 预计算接口](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.float8.precompute_float8_dynamic_scale_for_fsdp.html)用于区分训练 recipe、QAT 与 scale 通信概念；其设备支持与性能数据不直接套用到 NPU，具体行为以目标环境实际加载的 `torchao_npu` 为准。
