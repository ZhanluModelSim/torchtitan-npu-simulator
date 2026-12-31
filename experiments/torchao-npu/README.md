# TorchAO-NPU 实验包

安装匹配的 PyTorch、torch_npu、CANN 和支持 HiF4 的 cann_ops_nn 算子包后，需单独安装本包。在仓库根目录运行 `python -m pip install -e experiments/torchao-npu`。首次调用 HiF4 矩阵乘时会编译 C++ 扩展，需要 C++ 编译器、ninja 和支持 HiF4 的 CANN 头文件。

测试命令见[测试使用说明](tests/README.md)。

HiF4 Linear 的配置及梯度校验见 [CPU 模拟用例](tests/unit_tests/wrapper_tensors/test_hif4_wrapper_tensor.py) `test_linear_packed_forward_and_both_gradients` 和 [NPU 用例](tests/device_tests/ops/test_hif4_ops.py) `test_hif4_linear_native_forward_and_backward`。

在支持 HiF4 的 NPU 上，创建优化器前调用 `quantize_(layer, ParamSwapConfig(weight_config=HiF4QuantizeConfig(), activation_config=HiF4QuantizeConfig()))`。从 `torchao.quantization` 导入 `quantize_`，从 `torchao_npu` 导入两个配置类。激活和权重的 `scale_alg` 可分别选择标准阈值（0，默认）或宽松阈值（1）。
`torch._grouped_mm` 的 `offs` 是输入设备上的累积行数，例如两组各 3、5 行时传入 `[3, 8]` 对应的整数张量。
