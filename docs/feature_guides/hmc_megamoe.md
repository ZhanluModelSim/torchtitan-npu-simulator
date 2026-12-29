# HyperMulticore MegaMoE 安装说明

启用 `mega_moe.hmc` 前，需要在各训练节点安装可选依赖
`hyper_multicore`。先激活训练使用的 Python 环境并加载配套的 CANN `set_env.sh`。
该 Python 环境需已安装匹配的 PyTorch、`torch_npu` 和 `numpy>=1.26,<2`。

## 安装配套 wheel

如果已有 wheel，确认它与训练环境的 Python 版本、CPU 架构、PyTorch、`torch_npu`、
CANN 和目标 NPU SoC 匹配。GraphTrainer 需要包含 `MegaMoeExperts.forward_fx()` 的构建。
如需自行构建，按下一节生成 wheel，再将 `HYPER_MULTICORE_WHEEL` 设为 wheel 的绝对路径。

```bash
python -m pip install --no-deps "${HYPER_MULTICORE_WHEEL:?请设置 wheel 的绝对路径}"
```

### 从源码构建 wheel

以下以 A3（910C）为例，在与训练环境匹配的 Python 和 CANN 环境中构建。
示例固定到包含 `forward_fx()` 的 HyperMulticore 提交，构建产物位于 `dist/`。

```bash
git clone https://github.com/mindspore-ai/hyper-multicore.git
cd hyper-multicore
git checkout --detach e253e73aaed38bb849e01163dbff6505999a500b
python -m pip install -r requirements-build.txt
bash build.sh --soc-list ascend910_93 --jobs 16
```

在 A5（Ascend950）环境构建时，将构建命令中的 `--soc-list ascend910_93` 改为 `--soc-list ascend950`。

## 加载环境并验证

在启动训练的 Bash 中加载 HyperMulticore 环境。请在 HyperMulticore 源码目录以外运行检查，
并确认输出的模块路径指向训练环境中安装的包。

```bash
source "$(command -v hyper_multicore_set_env.bash)"
hyper_multicore_build_info
python -c 'import hyper_multicore; print(hyper_multicore.__file__)'
```

使用 GraphTrainer 时，再确认已安装的构建提供 `forward_fx()`。GraphTrainer 会在专家模块并行化时检查此接口。

```bash
python -c 'from hyper_multicore import MegaMoeExperts; assert hasattr(MegaMoeExperts, "forward_fx")'
```

## 配置路由专家

DeepSeek-V4 和 V4.1 的 HMC 测试配方统一使用 `torchtitan_npu.override.common.mega_moe.hmc`。配方启用 `all_block_fp8` 量化训练时，自动将路由专家的 `precision` 设为 `"block_fp8"`。自定义配方在 `override.imports` 中按下表选择一个条目，其中 `target = "torchtitan_npu.override.common.mega_moe.hmc"`。

| 专家精度 | eager | FX |
| --- | --- | --- |
| BF16 | `target` | `(target, {"use_fx": True})` |
| Block FP8 | `(target, {"precision": "block_fp8"})` | `(target, {"precision": "block_fp8", "use_fx": True})` |

`use_fx=True` 让 HMC 调用 `forward_fx`，用于 GraphTrainer 和下文的 Block FP8 `block_compile` 配方。只有 Block FP8 的 FX 路径支持自定义 `forward_dispatch_dtype` 和 `token_reduction`。整层融合入口 `mega_moe.asc` 的配置见 [CANN MegaMoE](../../torchtitan_npu/override/README.md#cann-megamoe)。

## 专家计算

BF16 模式使用 BF16 专家权重。第一组专家线性变换后执行 `LimitedSwiGLU`，再将激活结果乘以路由权重，最后送入第二个专家线性层（W2）。

## 适用范围与限制

- 并行配置目前仅支持 `EP > 1`、`TP = CP = PP = 1`，且专家总数能被 EP 整除。
- MegaMoE 替换整个 `routed_experts` 节点。启用前，从 `override.imports` 中移除作用于同一节点内部的 `token_dispatcher.*` 和 `swiglu_group.*` override，避免嵌套替换冲突。
- GraphTrainer 使用 `mega_moe.hmc` 时，设置 `use_fx=True`，将 `compile.ep_overlap.enabled` 设为 `False`，并将 `compile.pass_pipeline` 设为 `"mutation-functionalization"`。
- A5 上的 DeepSeek-V4 和 DeepSeek-V4.1 多模态模型可使用 `all_block_fp8` 配方。需安装 TorchAO-NPU 和支持 `precision="block_fp8"` 的 HyperMulticore，隐藏维度和专家中间维度均须为 64 的倍数。

### A5 Block FP8 GraphTrainer

Block FP8 的 FX 路径需要支持显式前向状态输出的 HMC。
`dsv4-mhc-moe-save` 保留 MegaMoE 的 W13 和路由状态，反向在 HMC 内恢复输入排列、量化和 SwiGLU 激活。
反向仍会对 BF16 逻辑权重重新执行块量化。该配置不改变 eager 的保存策略。
FX 路径默认将 `token_reduction=None` 透传给 HMC 预设（A5 默认 `aiv_bound` 预设下对应
`"expert_order_fp32"`，依赖 UDMA）；与 eager 路径默认固定 `"default"` 不同，如需在
FX 路径固定 `"default"`，可像 `block_compile` 配方一样在 override 参数中显式指定
`token_reduction="default"`。

### A5 Block FP8 eager

使用 `deepseek_v4_flash_43layers_16experts_eager_block_fp8_hmc_megamoe` 或
`deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_hmc_megamoe`，搭配支持
`precision="block_fp8"` 的 HMC。配方使用 `all_block_fp8` 和 `mega_moe.hmc`。
保留 Dense 预量化白名单，单次前向中路由专家由 override 对本地 BF16 权重执行一次 Block MX 量化并共享给 HMC 前反向；当外层开启激活重计算（上述 eager 配方默认使用 `FullActivationRematConfig`）时，反向重放 `megamoe` 区域会重新量化。不支持路由专家 FSDP 预量化和 MXFP4 QAT。

### A5 Block FP8 `block_compile`

使用 `deepseek_v4_1_flash_40layers_24experts_multimodal_block_fp8_compile_hmc_megamoe`，通过
`mega_moe.hmc`（`use_fx=True`、`forward_dispatch_dtype="mxfp8"`、`token_reduction="default"`）接入
`torch.compile(fullgraph=True)`，并在 `activation_remat.save_regions` 中保留 `"*megamoe*"`
以跳过反向对路由专家前向的重复计算。
