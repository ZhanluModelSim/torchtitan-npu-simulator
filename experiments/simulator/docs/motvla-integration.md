# MotVLA v4 训练捕获

`motvla_tiny` 复现 `mot-gqa-full-patches-4.0.0` 源码中的学生训练，包括 flow matching、teacher KL、hidden 蒸馏和文本 CE。冻结 teacher 预填充一次，其缓存目标供每个稳态训练迭代使用。放大配置 `motvla_student30b`、`motvla_student300b` 使用相应学生原生参数和 flow/CE。完整蒸馏要求另行提供兼容 teacher。

```bash
python -m torchtitan_simulator --config motvla_tiny --training.seq-len 100 --training.local-batch-size 1
```

`seq_len` 是文本 token 数，范围为 100–200。preset 使用三个视角。每个 full 546×546 图含 1521 个 patch、39 个换行 token 和两个边界 token。每层 VLM 对完整前缀做全局因果 GQA。动作流的 51 个 Query 使用同层 VLM 的全部 K/V 和动作流自己的 K/V。

模型保持原生算子边界。Meta 路由以均匀分配确定各专家索引的长度，仍捕获布尔选择、索引、权重和 routed/shared 专家运算。路由校正分别统计视觉和文本选中次数。真实设备执行从张量值决定专家路由，Meta 形状不会替代真实执行。

当前接通单 rank 和 FSDP。未启用 AC、EP、TP、CP、量化或完整设备训练。FSDP 使用原生 SUM 通信及显式缩放。大配置的 AdamW 更新按骨干层分组，每组超参数相同，缩小 DTensor 列表传播的单次规模。平台可通过 `examples/training/motvla_tiny.toml` 或 `motvla_student300b.toml` 导出 A5 950DT 仿真结果。
