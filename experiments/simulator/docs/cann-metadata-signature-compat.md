# DeepSeek-V4 与 V4.1 的 CANN metadata

训练仿真沿用原生 attention backend 的 metadata builder。启用 V4 或 V4.1 的 AscendC 稀疏注意力时，builder 在 CPU 上读取文档边界和压缩长度，通过 `torch.ops.cann_ops_transformer` 调用 AI_CPU metadata 算子。仿真通过厂商 Meta 实现获取不透明的调度缓冲区规格。

## 作用域与参数

[仿真兼容层](../torchtitan_simulator/compat/cann_metadata.py) 为缺少 CPU kernel 的 metadata 算子注册会话内的 CPU dispatch。它只将该次算子调用的 tensor 参数转成 Meta，原生 builder 仍可读取原始 CPU 数据。参数顺序、关键字、默认值和校验由 CANN dispatcher schema 处理。

此入口用于 `lightning_indexer_metadata`、`sparse_flash_mla_metadata`、`sparse_flash_mla_grad_metadata` 和 `sparse_lightning_indexer_kl_loss_grad_metadata`。若能力探针发现厂商 Meta 实现显式分配 NPU tensor，兼容层仅在该实现内部将分配重定向到 Meta。退出会话时撤销兼容层的 kernel 注册。

## 缓冲区规格与捕获

在 950DT 的 DeepSeek-V4.1 Flash 仿真中，CANN 9.2.0-beta.2 的 `lightning_indexer_metadata` 返回 `int32[1024]`，9.3.0-beta.2 构建 `20261124_173419121` 返回 `int32[2048]`。仿真保留厂商返回的实际 shape 和 dtype。这个长度与 top-k 独立，其他算子的缓冲区规格分别由各自的厂商实现确定。

训练负载的 F/B/O 图从模型输入准备之后开始捕获。各 metadata 缓冲区作为已准备好的输入，保留在消费它们的前向、重算和反向算子绑定中。独立捕获输入准备时可以观察原生 metadata 生产者与数据依赖。参见[准备阶段的负载边界](open-questions.md#attention-metadata-的准备阶段)。

[metadata 测试](../tests/test_metadata.py) 覆盖 CPU 文档帧、厂商 Meta 形状、原生算子与数据依赖、异常退出恢复和训练消费者绑定。Meta 验证只覆盖结构与张量契约。真实设备执行和性能需要对应的 NPU 验证。
