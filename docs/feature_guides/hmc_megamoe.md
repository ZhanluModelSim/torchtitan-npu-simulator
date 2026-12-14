# HyperMulticore MegaMoE 安装说明

启用 `hmc_megamoe.bf16` 或 `hmc_megamoe.bf16_graph` 前，需要在各训练节点安装可选依赖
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
git checkout --detach 2ebbd58db1bdfc57012664342e118b24ad0ea082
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

启用方式见 [MegaMoE override 条目](../../torchtitan_npu/override/README.md#common)。

## 专家计算

MegaMoE 使用 BF16 专家权重。第一组专家线性变换后执行 `LimitedSwiGLU`，再将激活结果乘以路由权重，最后送入第二个专家线性层（W2）。

## 适用范围与限制

- 并行配置目前仅支持 `EP > 1`、`TP = CP = PP = 1`，且专家总数能被 EP 整除。
- MegaMoE 替换整个 `routed_experts` 节点。启用前，从 `override.imports` 中移除作用于同一节点内部的 `token_dispatcher.*` 和 `swiglu_group.*` override，避免嵌套替换冲突。
- GraphTrainer 使用 `hmc_megamoe.bf16_graph` 时，将 `compile.ep_overlap.enabled` 设为 `False`，并将 `compile.pass_pipeline` 设为 `"mutation-functionalization"`。
- 当前 MegaMoE 接入仅支持未量化的 BF16 路由专家。
