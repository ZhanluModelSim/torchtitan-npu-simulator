# NPU 集成测试规则

本目录验证真实 NPU、分布式通信、模型训练、kernel 和 checkpoint 路径。测试说明硬件、并行度、模型和数据前提；保留实际命令、环境与关键日志/指标位置。CPU 单测不能替代此类验证。

新增或修改 `models` 或 `a5` 套件用例时，核对 `tests/pr_test_mappings.py` 中的 `SOURCE_FEATURES` 和 `CASES`，登记用例对应的组件和跨模型依赖。同时核对 `NPU_TARGETS` 中引用这些用例的文件规则，特别是新增配方或启用可选后端时。按非空 PR 清单筛选时，未登记的用例不会自动选中。
