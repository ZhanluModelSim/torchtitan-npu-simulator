# torch_npu 与 CANN 算子检索

用于已有融合算子的候选发现与适配分析。输入为实际计算链、shape/dtype/stride、目标设备与环境，输出 analysis/operator-search.md 和候选方案。先搜目标安装包，再核对匹配版本的源码与文档；公开 master 中的接口只能作为线索。仅有模型源码时先按 [融合替换实践](fusion-replacement.md) 扫描并记录缺失的运行信息，未知 shape/部署版本不猜填；静态适配结论与运行可用性分开。

## 1. 确认检索环境

在实际训练所用的 Python/容器环境执行以下只读检查，不导入 torch_npu 或 CANN 扩展：

先查看 launcher 的环境初始化和 Python 路径，再执行查询。容器默认 Python 或未加载 set_env.sh 的环境可能指向另一套包；查不到 torch_npu 时先核对训练解释器与库路径，不直接判定目标未安装。

```bash
python - <<'PY'
import importlib.metadata as metadata
import json
import os
from pathlib import Path

result = {"runtime_verified": False, "packages": {}}
for distribution_name, module_name in (
    ("torch-npu", "torch_npu"),
    ("cann-ops-transformer", "cann_ops_transformer"),
):
    try:
        dist = metadata.distribution(distribution_name)
    except metadata.PackageNotFoundError:
        result["packages"][distribution_name] = {"status": "unavailable"}
        continue
    package = Path(str(dist.locate_file(module_name))).resolve()
    result["packages"][distribution_name] = {
        "distribution_version": dist.version,
        "package_root": str(package),
        "exists": package.is_dir(),
    }
result["cann_env"] = {
    name: os.environ.get(name)
    for name in ("ASCEND_HOME_PATH", "ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH")
}
print(json.dumps(result, ensure_ascii=False, indent=2))
PY
```

根据输出和训练 launcher 确认实际目录，解析 latest、OPP 与 vendor 的符号链接，读取安装版本文件。变量 TUNER_TORCH_NPU_ROOT、TUNER_CANN_PY_ROOT、TUNER_CANN_API_ROOT、TUNER_OP_PLUGIN_ROOT、TUNER_CANN_SRC 绑定已核实目录；不存在的包记录为缺失，不执行对应命令。其他 CANN 扩展按其实际 distribution 与注册代码定位。

在训练环境的仓库内，使用同一 Python 解释器定位插件和 wheel 文档。离线查询时，将 `TUNER_DOCS_FILE` 设为从目标环境取得的文档副本。

```bash
TUNER_PLUGIN="$(git rev-parse --show-toplevel)/.agents/plugins/model-training-tuner"
TUNER_DOCS_FILE=$(python -c 'from importlib.metadata import distribution; print(distribution("torch-npu").locate_file("torch_npu/_op_plugin_docs.py"))')
```

分析机与服务器环境不同时，不能把分析机 wheel 当作服务器证据。可在目标环境运行静态查询或只读取回对应文件，保留版本、来源和 SHA256。distribution metadata 不证明运行时实际导入版本，后续验证另行核实加载来源。

历史 profile 的采集环境与当前服务器包版本不同也按上述规则分别记录。框架 `record_shapes=false` 时先查看 kernel CSV 的实际 shape/dtype，不能直接要求重采；模板中的 dtype 不代替运行输入。文本回传若经过换行转换，记录原端字节 hash 与副本 hash 的区别，不能声称副本逐字节一致。最小设备探针仅证明所记录环境的局部接口与梯度，不能替代对应图编译、分片和整网验证。

## 2. 按计算语义展开检索词

先匹配仓内参考，再逐项搜索未覆盖的计算。关键词是搜索起点，命中后需阅读完整接口文档；示例名称不表示当前版本支持。

| 计算链 | 搜索词与组合 | 训练适配重点 |
| --- | --- | --- |
| 残差、归一化、位置编码 | add/residual、rms_norm、layer_norm、rotary/rope；add + norm、norm + rope | epsilon、FP32 reduction、残差分支、输入与权重梯度 |
| 投影与 FFN | ffn、swiglu/silu、matmul/grouped_matmul；投影 + 激活、GMM + SwiGLU | split、clamp、舍入、权重与输入梯度、是否隐含量化 |
| Attention | fusion_attention、flash_attention、attention_grad、sparse；投影/Norm/RoPE 与 attention 前后处理 | causal mask、dropout/RNG、saved softmax、动态 shape、backward |
| MoE | gating/topk、routing/permute、dispatch/combine、grouped_matmul；路由 + GEMM + combine | gate 语义、真实不均匀路由、空 expert、梯度与通信组 |
| Indexer/compressor | indexer、score、topk、sort、gather、mask、compress | 排序 tie、无效项、真实 stride、离散选择及辅助 loss |
| 特殊模块 | mhc、sinkhorn、pre/post、backward/grad；pre + norm + sinkhorn | 迭代次数、epsilon、FP32 中间值、保存张量和各参数梯度 |
| loss 与 optimizer | cross_entropy、loss、fused、multi_tensor、adam、当前 optimizer 名 | loss 归一化、忽略标签、状态 dtype、更新算法与次数 |

同时搜索 Python 下划线名称、CANN CamelCase 名称和 backward/grad 变体。宽范围融合可能藏在 GMM、MC2 或 pre/post 分类下，不能只搜索 `fusion`。量化融合仅在当前数值路径已兼容或任务明确允许时进入实验，不为使用某个算子静默开启低精度。

## 3. 检查安装包、注册与底层实现

| 来源 | 优先检查 | 需要确认 |
| --- | --- | --- |
| torch_npu wheel | `_op_plugin_docs.py`、`csrc/aten/*native_functions*.yaml`、Python 封装与注册代码 | Python/torch.ops 入口、schema、dispatch、接口文档及版本 |
| CANN Python 扩展 | `cann_ops_transformer/ops`、模块导入、torch.library/torch.ops 注册、扩展加载代码 | 是否需显式导入子模块，forward/backward、fake/meta 和实际动态库 |
| op-plugin 源码 | `op_plugin/config/` 下的函数与导数 YAML、`op_plugin/ops/opapi`、相关测试 | schema 对应实现、aclnn 调用、autograd 规则与训练用例 |
| CANN SDK/OPP 与 vendor 包 | 实际 include、op_api/include、op_api/lib、op_impl/config 及安装版本文件 | 头文件签名、导出符号、SoC/dtype/format 配置、库的加载路径 |
| CANN 算子源码 | 算子 README、op_api 或 op_host/op_api、op_host、op_kernel、torch_extension | 功能约束、反向实现、硬件范围与框架接入示例 |

目录随版本与安装方式变化，先列出实际文件，不把表中的目录名当作固定安装结构。op-plugin 配置路径取目标 Torch 对应版本；没有独立 derivatives 条目时，继续检查实际 autograd 注册或复用的求导实现，不能只看文件名判定没有反向。

先查询 wheel 文档，再用 scan 搜注册、Python 扩展和 CANN 头文件：

```bash
rg --files -L "$TUNER_CANN_API_ROOT" | rg -i 'mhc|swiglu|rms.*norm'
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" search "rms_norm"
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" --docs-path "$TUNER_DOCS_FILE" show npu_swiglu
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" scan rms_norm --root "$TUNER_TORCH_NPU_ROOT" --glob '*native_functions*.yaml'
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" scan mhc --root "$TUNER_CANN_PY_ROOT"
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" scan swiglu --root "$TUNER_CANN_API_ROOT" --glob '*.h'
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" scan rms_norm --root "$TUNER_OP_PLUGIN_ROOT" --glob '*.yaml' --glob '*.cpp'
python "$TUNER_PLUGIN/skills/train-operator-replacement/scripts/query_ops.py" scan MhcPreSinkhorn --root "$TUNER_CANN_SRC" --glob '*.h' --glob '*.md'
```

文件清单用于定位命名不同或仅在目录名出现的算子，scan 搜索文件内容。scan 可重复 --root/--glob，返回来源、文件、行号、片段及 SHA256。默认最多 50 条命中、10000 个文件，单文件上限 8 MiB；结果列出文本后缀、排除目录、截断、跳过与读取失败信息。命中上限后缩小目录或文件类型，再检索相邻接口与 backward。子目录符号链接不自动展开，需要时将真实目录另列为 root。scan 只读文本，不执行包代码或解析动态库；无命中仅表示本次范围内未找到文本。

wheel 可能为同一算子保留多份文档。查询标出 `ambiguous_operators` 并保留来源行号；有差异时用 `show` 阅读全部 `documentation_variants`，再核对实际 schema 与加载入口，不能自行选一份作为当前接口。

对已定位的 CANN 动态库，用只读工具补查对应导出接口，避免扫描整台机器：

```bash
nm -D --defined-only "$TUNER_CANN_OP_LIBRARY" | rg -i 'aclnn.*(swiglu|mhc|rmsnorm)'
```

TUNER_CANN_OP_LIBRARY 必须是包清单中确认的具体库。工具缺失或库没有可见动态符号时记录限制，不用 dlopen 代替静态搜索；导出符号也不证明对应 SoC kernel 已安装或实际被加载。必要时查看当前版本 loader 的 OPP/vendor 查找规则与最小运行的加载证据。

## 4. 形成适配结论

逐项建立 Python API → 注册/封装 → aclnn/内核 → 训练 backward 的证据路径。记录 source 文件与行号、包版本/源码 commit、文档详情、SoC 与 dtype/shape/stride/layout、workspace、动态模式和中间结果使用位置。

| 发现 | 下一步 |
| --- | --- |
| 已有 Python API 且约束匹配 | 最小 forward/backward 验证，再进入训练实验 |
| CANN Python 扩展已有实现 | 核对模块注册、动态库与 autograd，复用现有 NPU 接入 |
| 只有 CANN aclnn 接口或训练反向接口 | 评估现成扩展示例与轻量 NPU 封装；列出 fake/meta、autograd、构建和运行成本 |
| 需 layout/metadata/分片改造 | 标为需前置改造，保留训练语义，并将转换和 workspace 算入收益 |
| 文档或运行明确存在硬约束 | 记录具体限制，查替代接口、版本或组合；不把改动量大当作不适配证据 |
| 只有未安装的源码、搜索缺失或截断 | 保持待核实，补齐目标包证据；不能宣称可用或没有现成算子 |

接入已有底层接口后，验证前向和反向。若目标版本缺少适用实现，记录查过的包、接口及限制，结束该候选。

算子注册、schema 或 autograd 可见，不证明目标 SoC 的 kernel 可运行。先检查当前包的硬件支持表，再安排设备验证。文档明确仅支持其他代际时，记录包版本、文档位置和具体 SoC，直接跳过当前设备；不靠反复调用来证明已知限制。例如本轮 A3 环境的 torch-npu `2.14.0.dev20260920` 文档将 `npu_mhc_sinkhorn` 限定为 Atlas A5，CANN `MhcPreSinkhornPremix` 限定为 Ascend950。该结论只适用于已核实的接口和版本，不能推广到所有 mHC 算子。

核对融合边界内的数据来源。V4.1 的 collapse 使用调用方传入的 `pre_mix`，而当前子层还会产生供下一子层使用的新 `pre`；输出名称和 shape 相同也不代表二者可互换。反向验收需覆盖调用方混合系数、当前投影和残差各分支，不能只复用名称相近的梯度接口。

最小验证同时检查调用签名与实际梯度。某些扩展的 schema 与注册实现在位置参数、关键字参数上不一致，分发时会报错；保存原始错误并核对两侧签名，再调用底层实现诊断，不修改共享安装包。输出存在 `grad_fn` 也不代表已注册正确反向，必须实际计算并比较输入与参数梯度。融合后的 BF16 中间舍入可能不同，FP32 一致不能替代 BF16 验收；反过来，BF16 路径精确一致也不代表 FP32 的除法或归约结果一致，两种精度分别验收。

在 analysis/operator-search.md 保存检索范围与原始 JSON，并记录以下表格；优先实验由当前瓶颈和预算决定，不要求逐项运行所有命中。

| 子链路 | 来源与文件:行号 | 候选 API/底层接口 | 反向及训练约束 | 适配结论 | 下一步 |
| --- | --- | --- | --- | --- | --- |
