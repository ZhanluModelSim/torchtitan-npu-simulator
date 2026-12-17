# MotVLA v4 训练捕获

`motvla_tiny` 复现 `mot-gqa-full-patches-4.0.0` 源码中的学生训练，包括 flow matching、teacher KL、hidden 蒸馏和文本 CE。冻结 teacher 预填充一次，其缓存目标供每个稳态训练迭代使用。放大配置 `motvla_student30b`、`motvla_student300b` 使用相应学生原生参数和 flow/CE。完整蒸馏要求另行提供兼容 teacher。

```bash
python -m torchtitan_simulator --config motvla_tiny --training.seq-len 100 --training.local-batch-size 1
```

`seq_len` 是文本 token 数，范围为 100–200。preset 使用三个视角。每个 full 546×546 图含 1521 个 patch、39 个换行 token 和两个边界 token。每层 VLM 对完整前缀做全局因果 GQA。动作流的 51 个 Query 使用同层 VLM 的全部 K/V 和动作流自己的 K/V。

基础 preset 使用源码的逐专家算子边界。Meta 路由以均匀分配确定各专家索引的长度，仍捕获布尔选择、索引、权重和 routed/shared 专家运算。路由校正分别统计视觉和文本选中次数。真实设备执行从张量值决定专家路由，Meta 形状不会替代真实执行。

可选 preset `motvla_tiny_grouped` 和 `motvla_student300b_grouped` 使用 expert-major 权重及 gate、up、down 三次 BF16 GroupedMatmul。EP 大于 1 时复用 TorchTitan 的计数交换、dispatch 和反向 combine。专家路径排除 padding，保持源模型的 SwiGLU clamp、路由权重乘法及图像和文本 bias 的本 rank 更新。Meta 输入固定为全视角有效和首个样本七个文本 padding，通信量基于均衡路由，不能代表实际 token 倾斜。GroupedMatmul 的专家权重按专家堆叠，参数名和优化器状态布局与 eager preset 不同，需要单独转换 checkpoint。

基础 preset 支持单 rank、FSDP 和 HSDP。grouped preset 要求 EP 整除专家数。FSDP 使用原生 SUM 通信及显式梯度缩放。大配置的 AdamW 更新按骨干层分组，每组超参数相同，缩小 DTensor 列表传播的单次规模。当前未支持 TP、CP、量化或完整设备训练。平台可通过 `examples/training/motvla_tiny.toml` 或 `motvla_student300b.toml` 导出 950DT 仿真结果，并用 `--set` 覆盖 `training.config` 选择 grouped preset。

## 融合边界

MotVLA 捕获固定启用两个融合边界：`fused::rms_norm`（含 `fused::rms_norm_grad`）与 `fused::gqa_sink_attention`（含 `fused::gqa_sink_attention_grad`），由 `install_motvla_fusions` 绑定到学生 RMSNorm 与逐层注意力接缝。选择依据是 950DT 原生算子覆盖：RMSNorm 对应 npu_rms_norm 融合核；注意力边界保持参考实现的逐块 GQA 数学——score 全网格计算加逐元素因果 mask，动作流 query 复用同层 VLM 的 K/V 并附加一个 learnable sink。

定价收益按执行语义记录：RMSNorm 由 `npu-rms-norm` vec 适配器（`fused.rms_norm.default` 源）按 RMSNorm 家族定价；注意力由 `fused-gqa-sink-attention` mix 适配器按 FlashAttention 语义定价——按稠密 score 对执行（mask 只删去可见对，不省略 score 计算），causal 可见比例作为上界记录在 `fused_structure`，每个 query 行和头额外计入一个 sink softmax 槽，score 数学保持 FP32。反向输出语义按前向张量输入绑定（`_gradient_meanings(_RMS_INPUTS)`），适配器按位置解析 npu_rms_norm_backward 的 dy-first 操作数顺序。

配套注册：性能模型侧为 `operator_performance_models/adaptors/vec/normalization.py` 的 `npu-rms-norm` 与 `adaptors/mix/gqa_sink_attention.py` 的 `fused-gqa-sink-attention`（及梯度适配器）；平台侧为 `sim_platform.graph.operators` 审计表中的 `gqa_sink_attention gqa_sink_attention_grad` 两个 fused 身份。运行时能力记录在 `runtime.capabilities["motvla_fusions"]` 与 `["motvla_routing"]`。

通过 `training.activation_checkpoint_mode = "full"` 启用学生视觉、骨干和动作块的完整重计算。每次原始前向保存图像和文本路由偏置的副本，重算使用独立副本，退出后恢复原始前向完成后的偏置。冻结 teacher 仍在训练循环外预填充。选择性重计算和 AC 调试模式会拒绝该配置。

激活卸载可以和完整重计算组合使用。平台拓扑需要定义主机 H2D/D2H 链路。当前验收范围为 tiny CPU 数值和 Meta FSDP 仿真。TP、CP、量化和完整设备训练仍待验证。
