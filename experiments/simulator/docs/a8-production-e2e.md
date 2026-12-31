# A8 生产规模端到端仿真

该测试覆盖 ModelC 的 `etd100t_full` 和 ModelB 的
`modelb_omni100t_dsa` 生产几何。每个用例都会执行真实的前向、损失、反向
捕获，再运行图环校验、显存存活校验、梯度清单和 A8 静态特征检查。

生产用例默认跳过，以免普通单元测试长时间占用主机内存。推荐在
`tt-review-dev` 容器中运行：

```bash
export PYTHONPATH=experiments/simulator:$PYTHONPATH
export A8_PRODUCTION_E2E=1
pytest -q -m production experiments/simulator/tests/test_a8_production_e2e.py
```

ModelB 的 MXFP8 生产配置选择也包含在同一文件中。它验证生产 preset 能够
选择 `all_mxfp8`，不会再次执行完整的 192 层捕获。完整 BF16 生产捕获的耗时
取决于主机 CPU 和内存，结果写入 workload annotations，可直接读取
`capture_validation`、`static_features_check`、`gradient_validation` 和
`quantization_configuration`。
