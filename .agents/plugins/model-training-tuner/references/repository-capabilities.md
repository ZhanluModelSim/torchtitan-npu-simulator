# 当前仓库能力与边界

## 配置与能力检查

以下是 torchtitan-npu 仓性能调优相关能力说明。当前执行适配限单节点，`ASCEND_RT_VISIBLE_DEVICES` 与 NGPU 按选定设备绑定；多节点 launcher 可作为策略探索入口，尚不能直接交给本 CLI 自动执行。

运行 `inspect` 后按目标 HEAD 重新搜索配置、override、设备和运行时限制；本表不构成组合支持承诺。

| 能力 | 当前可定位入口 | 实验检查 |
|---|---|---|
| 训练启动 | `scripts/run_train.sh`、`scripts/run_train_multinodes.sh` | MODULE/CONFIG、额外 argv、env 与脚本内覆盖值。 |
| NPU profiler | `torchtitan_npu/extensions/torchtitan/tools/profiler.py` | start/end 同时提供，end 大于 start；resume 使用绝对 step。 |
| 离线分析 | `scripts/parse_profiling_data.py` | 仅发现实际 `*_ascend_pt` 目录；需要 `torch_npu`。 |
| NPU GraphTrainer | `torchtitan_npu/extensions/torchtitan/experiments/graph_trainer/` | EP overlap 分块、pass 顺序、动态 shape、optimizer 支持。 |
| 量化配置与转换 | `torchtitan_npu/config/configs.py`、`torchtitan_npu/extensions/adaptor/torchao/converter.py` | recipe、FQN、block size、FSDP prequantize、设备代际及实际 torchao_npu 版本。 |
| 数值工具 | `.agents/skills/numerics-debugging/scripts/` | 复用 tracer 和 compare，调试接入放在 NPU 侧。 |
| 日志作图 | `.agents/skills/training-log-visualization/` | 逐 step 提取并标注 stdout 精度限制。 |

当前 `scripts/run_train.sh` 的默认模型为 `torchtitan.models.deepseek_v3`，默认配置为 `deepseek_v3_debugmodel`。不指定 MODULE/CONFIG 会跑错任务；环境默认值与有效配置必须加入执行指纹。

A5 DSV4 示例默认启用 block-FP8、FSDP prequantize、LI FP8 及部分 KV norm MXFP8；debug A5 示例还包含 `--debug.moe-force-load-balance`。不得把这些默认值当成通用性能基线。开启或关闭强制均衡改变真实路由，禁止作为收益来源。GraphTrainer debug 示例默认 20 个 step，可覆盖 10 + 10 窗口，但仍须确认第 11 步前编译已稳定；不能仅凭步数判定合格。

## 运行时接入与重计算

先导入 `torchtitan_npu` 注册 NPU，再导入可能缓存设备 backend 的 TorchTitan 入口。实际 optimizer container 应从 `trainer.optimizers` 读取；解析时配置类型可能仍为原类，配置级 override 可返回派生组件而不修改原配置对象。

重计算参数按安装版本发现。本轮目标 TorchTitan 提供 FullAC、SelectiveAC 和 MemoryBudgetAC 配置类；候选使用 Tyro 子命令选择，不能照搬旧版 `activation_checkpoint.mode`。追加 `activation-checkpoint:selective` 应放在普通配置参数之后；其策略和保存算子集合从目标环境的 `SelectiveAC.get_save_ops/_wrap_block` 核对，不能照搬其他版本的 mm/bmm 保存规则。新增策略先核对大张量保存成本、通信重放、真实路由、backward 和峰值显存。

`extension.quantization.save_block_ops_level` 当前由 `extensions/adaptor/torchao/converter.py` 的 `apply_quantization_converter` 读取，并通过 `_save_block_ops_under_selective_ac` 扩展 SAC 保存算子集合。仍需核对目标版本、量化转换是否执行、算子是否注册及最终 AC 策略；配置字段存在不等于本次运行命中了该路径。

## 修改位置

遵守目标仓的 AGENTS.md。当前仓不直接修改上游 torchtitan checkout：配置组件替换使用完整 `module.function` 的 `override.imports`，后端兼容放入受控 patch，模型或 kernel 改动放入对应 NPU 模块。多个 override claim 同一配置节点时先核实互斥关系。

数值 tracing 不照搬既有 skill 的「编辑上游 Profiler」步骤。利用当前 NPU trainer/profiler 的公开扩展点接入 `ActivationCaptureProfiler` 或等效 wrapper；先检查目标版本接口。若公开扩展点不足，提出 NPU 侧明确改动并验证，不编辑 sibling torchtitan。对比器可以单独复用，其激活摘要不是整网精度验收替代品。

Muon 配置要求 recipe 内提供 DSV4 Muon profile（`OptimizerConfig.build`）；GraphTrainer/编译组合的 optimizer 能力应从目标代码确认。不为跑通静默切换 AdamW、改变超参数或移除辅助损失。
