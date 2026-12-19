# 从模型代码到融合算子替换验证

用于「检查模型有哪些融合算子机会」以及已有 API 的替换实施：识别报告与替换验证分开，并补充训练反向、AC、分布式语义和实际生效检查。仅分析时完成识别报告；已授权完整优化时继续进入验证，不增加固定的人工确认环节。

## 1. 扫描实际执行的代码

确认模型入口、有效配置、导入路径、源码版本及 override。遇到 modular 文件与生成文件并存时，分别记录维护源和实际执行文件；遵守目标仓库生成流程，不只改一个未被调用的类，也不直接修改共享安装包或上游 checkout。

先扫描模型中存在的 RMSNorm/LayerNorm、RoPE、Attention、SwiGLU/FFN、MoE，再检查模型特有的 indexer/compressor、残差和辅助损失。逐项记录原计算、已融合算子的部分、可继续融合算子的上下游、实际调用分支与消费者；无需为不存在的模块制造候选。

有 profiling 时按 [联合归因](../../train-profile-analysis/references/source-attribution.md) 核实同一语义链的事件与源码关系。先确认数据依赖，再看调用次数、关键路径暴露时间和可消除的物化/launch。多个模块之间存在明确 producer-consumer 时也可评估融合算子，但必须保留所有消费者及训练依赖；不能仅按时间相邻拼接。

没有 profiling 时仍可完成源码模式与 API 契约识别，将性能影响标为待测，给出代表性 shape/分布和最小采集计划。PMU 比例、Task Wait 或算子累计耗时只是线索，不单独证明瓶颈，也不套用「Memory-bound 可加速 2 倍」等固定收益。

## 2. 按语义核对常用模式

下表中的 API 名仅用于检索。每项都按 [算子检索](operator-discovery.md) 查询目标安装版本的完整签名、返回值、硬件限制和 backward；不要将本表当作可直接复制的调用代码。

| 原始计算与检索方向 | 替换前必须核实 | 容易漏掉的成本或反例 |
| --- | --- | --- |
| 平方/均值/rsqrt/乘权重 → `npu_rms_norm`；残差加 + norm | 归一化维度、epsilon 位置、reduction dtype、权重 dtype、输出及统计量消费者、输入和权重梯度 | `norm(x).to(dtype) * weight` 与 `(norm(x) * weight).to(dtype)` 的舍入位置不同；不默认把 weight 转 FP32，也不只验证 FP32 输入 |
| `silu(gate) * up` → `npu_swiglu` | 从当前 API 确认哪一半输入经过激活、split 维度及 gate/up 顺序；保留 clamp、alpha/beta、bias 与缩放顺序 | 原投影已经打包时优先复用布局；为调用 API 新增 concat 的分配/复制可能抵消收益。带 clamp 的变体不能直接替换成标准 SwiGLU |
| `x*cos + rotate(x)*sin` → `npu_rotary_mul` | half/interleave 的旋转配对、正负号、旋转维度、未旋转尾部、cos/sin 广播与位置偏移 | 同 shape 不保证配对相同；mode/矩阵参数随版本核对，不能默认支持 interleave；expand 后的 stride 和物化必须计入 |
| `QKᵀ → scale/bias/mask → softmax → V` → `npu_fusion_attention`，Qwen3.5 变长序列用 `npu_fusion_attention_v3`；DeepSeek V4/V4.1 稀疏 MLA → CANN 扩展的 `cann_ops_transformer.sparse_flash_mla`，反向为 `sparse_flash_mla_grad`，Top-K 索引基于 `lightning_indexer` 的评分选出；V3.2 → `npu_sparse_flash_attention` + `npu_lightning_indexer` | Q/K/V layout、head/GQA、scale、causal/padding/窗口语义、变长 metadata、dropout/RNG、sink/bias、辅助输出和反向保存值；稀疏 MLA 还要核对与 SoC 相关的 `cmp_mask_mode`，以及 metadata 调用与主调用的选项是否一致 | 带有限偏置的 additive mask 不能随意阈值化成 bool；q/k 长度不同时核对因果位置；按当前接口选择显式 mask 或受支持模式，不默认分配全尺寸二次方 mask |
| Qwen3.5 GDN：按文档切分后执行的小因果卷积，以及 FLA 的 gated delta rule → 整条序列一次处理的 packed 卷积，加仓内 Triton 算子 `torchtitan_npu::gated_delta_rule` | 文档边界：卷积不跨文档，每篇文档开头的补零语义不变，状态在文档起点重置；gate 的 FP32 计算和 `beta` 的 sigmoid 保持原实现；q、k 先做 L2 归一化；head dim 为 64 或 128，token 数是 64 的倍数，`batch×heads ≤ 8191`；梯度覆盖 q、k、v、gate、beta 五项输入 | FLA 的卷积没有 NPU 实现，状态更新算子和卷积需要一起替换；反向会重算前向并保存每块的 FP32 状态；收益随文档长度分布变化，单 token 文档越多收益越大 |
| 按 expert 循环 GEMM/激活 → grouped GEMM 与 permute/unpermute | 本地 expert 与权重对应关系、分组参数是 count 还是累计 offset、token 排列及逆映射、top-k 多路累加、routing weight 应用位置、dgrad/wgrad | 不把两层 expert MLP 简化为一次 GEMM；不均匀/空 expert、动态 token 和重复索引必须覆盖；排序/打包/通信和反向成本计入 |

RMSNorm 的两种舍入位置、SwiGLU 的 gate/up 顺序、RoPE 的旋转配对以及 Attention 的 mask/bias 是语义问题，不能靠放宽误差阈值解决。模型特有的 sink、辅助 loss、输出 hook 或分支仍消费中间结果时，先确认候选 API 能表达完整语义；不支持时明确暂缓或拆小融合算子边界。

返回 tuple 时核对各项含义以及 autograd 对保存值的使用，不能统一取 `[0]` 后认定其余结果无用。接口接收 dtype 与输出 dtype 分别检查，保留原 autocast 语义；`.float()` 不保证内部 reduction 与原实现相同，`.contiguous()` 也不是无成本的兼容修复。

Qwen3.5 GDN 的实测过程见 [Qwen3.5 调优记录](../../../best_practice/qwen3.5/README.md)，其中对单 token 文档合并计算的做法通过了局部前向和梯度对照，长期收敛尚未验证。

整数和布尔预处理不一定要用专门的融合算子。下面两种写法能保持精确语义；使用前先核对实际 kernel 和输入范围：

- 沿最后一维等次数重复的 mask：用 `unsqueeze → expand → flatten` 表达同一复制逻辑，替代 `repeat_interleave`。新增的物化可能抵消收益，替换后核对 mask 的值、shape 和 dtype 不变。
- 有明确上界的整数位置排序：位置范围不超过 `2**24` 时都能用 FP32 精确表示，可以转成 FP32 排序再转回原 dtype。只适用于输出只依赖排序后整数值的场景；超出范围或需要关联值排序时继续用整数排序。

这类替换同样要覆盖非连续输入、空输入、单 token 和尾部不完整的块。

## 3. 形成可审阅的替换报告

复用 `analysis/operator-search.md` 保存扫描摘要与检索证据，逐项方案写入 `plans/<ID>.md`，不另建重复报告。仅分析任务也可沿用这些路径；未执行时不生成虚假的 benchmark 或训练结论。

汇总至少包含：

| 模块 / 执行文件:符号 | 原始语义链 / 已有融合算子 | 候选接口与版本证据 | 适配结论 / 原因 | 性能依据或缺口 | 下一动作 |
| --- | --- | --- | --- | --- | --- |

逐项方案应使实施人员能判断并开始修改：

- **原始代码**：真实执行位置、必要代码片段、维护源及生效配置；同名其他实现不能替代。
- **API 与替换**：链接查询结果和仓内 wrapper；契约已核实时给出与真实变量、shape 和返回值对应的替换片段或补丁草案，包含必要适配与配置入口。静态草案标注未运行，不能因为代码完整就称已验证。缺签名或语义证据时列具体待解决项，不编造可运行代码。
- **语义与代价**：输入/输出/所有消费者、梯度与 AC、改动前后的 dtype/layout/舍入、额外 concat/copy/workspace 和 saved tensors。
- **优先级与证伪**：引用发现 ID 或标明仅源码候选；说明预期减少的 launch/物化/等待，以及什么观测会否定收益假设。不把常用算子名称直接映射成高收益、低风险。
- **验证顺序**：先契约及局部精度，再适配全链路微基准，最后整网筛选和主流程最终验收；记录回退办法。

无模式、已融合算子、不适配和证据不足分别报告，保留具体原因。不能把「暂无 profiler」写成没有融合算子机会，也不能把源码匹配直接标为已验证候选。

## 4. 逐项替换与对照验证

1. **固定 reference**：确认原模型可运行且基线合格，保存源码、启动命令、生效配置及初始状态。采用已有开关或显式 override 控制单组替换；原始分支可由已有选择器或冻结源码副本恢复，不必在每个算子处添加通用 fallback。
2. **局部正确性**：使用同一输入和参数，验证输出、输入梯度、全部相关参数梯度与副输出。覆盖真实 dtype/stride、代表性尺寸及该接口涉及的边界；RNG/AC 路径检查重放一致性。离散结果按精确语义检查；浮点结果使用任务事先约定的验收要求，精度失败先诊断，不继续宣称性能有效。
3. **实际生效**：保存模块/函数来源、分支命中与 op/kernel 证据；根据替换范围检查预期旧序列是否消失或减少、新路径是否出现。不能只看配置打开或 `grad_fn` 存在。失败不能静默执行 reference 后把结果计作融合算子验证。
4. **全链路测量**：先测包含 pack/concat/cast/contiguous 的调用边界和 backward。微基准在目标训练环境实测：包名和设备型号相同的两套环境里，同一算子的耗时也可能相差数十倍，其他环境的微基准结果不能用来决定是否接入。再从相同初始状态独立运行无 profiler 的 reference/candidate 训练。中间候选与最终组合使用 [主流程](../../train-performance-tuning-workflow/SKILL.md) 的步数、重复数和状态判定，不复制外部实践的固定 50 步，也不从 reference 的第 50 步状态续训候选。
5. **核对并回退**：检查未截断逐 step loss/grad_norm、样本与输入指纹、step 时间或吞吐、峰值显存；融合算子改变数值路径时，在候选中声明 `numerical_change=true`，由 CLI 按数值近似阈值判定。profile 解释事件变化，关闭 profiler 的训练测量判定收益。无收益、精度失败、OOM 或未生效均保存证据与回退结果；依赖/组合改变时使用新的候选 ID。

对照日志记录 run、rank、训练绝对 step、单位与初始状态，恢复训练时区分日志 step 和 profiler step。不能仅凭曲线重合宣称 bitwise 一致，也不能只挑稳定更快的几步。

已有 `operator-contract.md`、`benchmark.md`、`verification.md` 和 `result.md` 承载详细证据。需要展示时可补充 loss/grad_norm、耗时或吞吐曲线；先核实数据与判定再生成 HTML 等展示报告，展示形式不替代原始指标和验收。
