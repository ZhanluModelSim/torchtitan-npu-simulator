# DeepSeek-V3.2 与 GLM-5.2 的 MXFP8 训练捕获

两模型的 smoke 与全量预设均可显式启用原生 TorchAO-NPU `all_mxfp8`。先按 [README](../README.md#安装与最小运行) 安装配套的 `experiments/torchao-npu` 与 CANN 环境。以下命令使用现有 smoke 几何和 A5 逻辑目标。

```bash
python -m torchtitan_simulator --config deepseek_v3_2_smoke --training.seq-len 64 \
  --extension.quantization.enable-quantized-training --extension.quantization.recipe all_mxfp8
python -m torchtitan_simulator --config glm5_2_smoke --training.seq-len 64 \
  --extension.quantization.enable-quantized-training --extension.quantization.recipe all_mxfp8
```

配方选择 MLA 的 `wq_a`、`wq_b`、`wkv_a`、`wo`，dense FFN、共享专家和路由专家的矩阵乘，以及启用单层 MTP 时的 `eh_proj`。吸收后的 `w_uk`、`w_uv`、索引器、路由投影、嵌入、归一化和输出头保持原有计算路径。稀疏注意力与索引器 KL 沿用 TND 算子。实际选择可以从 `quantization_configuration.quantized_parameters` 查看。

原生 MXFP8 在 GEMM 正反向生成 FP8 codes 和沿量化轴每 32 个元素一组的 E8M0 scale。默认 FP32 主参数、AdamW 状态和原有通信精度仍按实际存储交付。MXFP8 计算无需启用 FP8 通信。激活检查点内的量化重算和保存值以捕获事件计入静态显存。

`all_block_fp8` 使用 `BlockMXQuantizeConfig`，按二维 32×32 块量化权重，具有独立的 scale 布局与算子契约。这两模型的训练捕获只接受 `all_mxfp8`。

回归覆盖单 rank，以及 CP2＋TP2＋EP2＋FSDP2、单层 MTP 与 Full／Selective AC 的组合。显式 selective AC 的 `attention` 组缓存 SFA 输出，TorchAO-NPU 的量化与 GEMM 仍有重算。Meta 证据覆盖算子、shape、通信依赖和逻辑存储。设备数值、实际 allocator 峰值和硬件性能需另行验证。[训练捕获测试](../tests/test_dsa_mxfp8_capture.py)
