# 训练并行策略实施

必须先有 [并行分析](parallel-analysis.md)的方案记录。没有明确 mesh、placement、参数更新规则与 checkpoint 恢复要求则退回分析，不自行猜测切分。

## 1. 核对接入与版本

在目标分支搜索当前模型的 parallelize 入口、分布式扩展、dispatcher/overlap、optimizer reshard 和测试（若目标分支存在独立 recipe 目录如 `torchtitan_npu_recipes/`，一并纳入搜索）：

```bash
rg -n 'parallelize|apply_fsdp|token_dispatcher|deepep|moonep|mega_moe|keep_unsharded_across_ga|reshard_after_backward|auto_overlap|ep_overlap|bucket_configs' torchtitan_npu examples tests
```

确认 recipe 使用的实际函数、配置使用位置和目标 TorchTitan 版本；不改上游 checkout。

核对 FSDP wrap 边界、AC 调用顺序、EP dedicated group、CP 元数据、TP loss/head 与 PP schedule 的当前行为。共享模块修改审计其他维护模型调用点。

## 2. 最小实施

先通信组与 mesh，再逐模块 placements/输入输出和参数/梯度归约，最后配置/override/保存加载接入。每轮只一个布局因素，不同时改低精度与 optimizer 算法。

记录各 rank 的 world/group、参数和梯度 shape/placement、实际 optimizer 类型及 compute/storage 布局。配置值存在不证明切分生效；constructor bucket 数也不等于实际 communication plan 或 collective 数。

## 3. 正确性与通信安全

验证 all ranks 同序 collective、真实非均匀路由、空 expert/分片、连续不同 batch 和 mask metadata。新增 overlap 时，检查 buffer 复用前相关计算是否已完成，以及 event/stream 依赖和 offload 生命周期。

为每个异步 buffer 列生产者、collective enqueue、wait、消费者和复用点；检查不同 stream 及异常分支的完成条件。变长通信逐 rank 核对 send/recv split、真实长度与 padding，零 token rank 仍按协议参与需要的 collective。用 run/step/group/sequence ID 对齐日志，不用不同设备未经校准的绝对时间戳直接排序。

重排 optimizer 桶会改变参数更新顺序，不能写成「顺序不变」。先验证参数覆盖没有缺失或重复、存储没有交叠、各更新之间没有依赖，以及 momentum/offload 与 compute buffer 的生命周期。保留桶内顺序并不能自动证明整网等价，仍需固定状态比较完整训练。

固定有效 global batch、每次更新的样本集合、loss 归一化和 scheduler。跨分组输入需要按样本与图像关联验证；当前采集适配不足时标未验证，不绕过校验。

## 4. 训练与恢复验收

先完整未截断 loss/grad_norm，必要时查 activation/gradient/参数更新；再无 profiler 重复和峰值。改变并行切分维度（如 `EP`/`DP`/`CP`）做精度对齐时，必须从同一 checkpoint 加载权重并固定总步数与 `lr_scheduler` 衰减区间，避免零初始化 DTensor 分片 RNG 变化或调度步数差异引入伪偏移。改变卡数或量化分片后重新做 scale packing、kernel 形状和量化通信验证。

对保存/恢复检查参数、optimizer、scheduler、RNG 和 sampler 状态；只加载 model 权重不能证明完整 resume。当前预算未覆盖则明确记录，不宣称通用支持。

失败时按 `train-debugging` 技能排查（若尚未合入当前仓库，先按仓内 [numerics-debugging](../../../../../skills/numerics-debugging/SKILL.md) 与通信异常日志定位）；回退配置、通信组及补丁，确认本任务 worker 退出后再重试。通过后按 [单项保留判定](../../train-performance-tuning-workflow/references/validation-report.md#2-单项保留判定)核对性能、显存与精度语义，并重采与新布局匹配的通信 profile。
