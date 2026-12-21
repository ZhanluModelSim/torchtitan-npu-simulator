# 自动 Muon 分桶（实验）

按 NS 计算成本组合参数，缓解手工按层分桶造成的 rank 负载不均。实现使用主包内部模块，复用 TorchTitan 0.4.0 的 NS、FlexShard owner 分配和双缓冲 runtime。

## Recipe 接入

在 recipe 中设置好模型和优化器后，返回配置前调用一次 `configure_muon_bucketing`。

```python
from torchtitan_npu.extensions.experiment.distmuon_bucketing.optimizer import configure_muon_bucketing

configure_muon_bucketing(config)
```

函数从 `config.model.layers` 读取层数，为所有 DistMuon 参数组开启自动分桶，保留原有参数分组、计算布局和超参数。其他优化器保持不变。初始化时，DistMuon 先根据手工桶获取分片和矩阵信息，再生成自动桶。

## 分配规则

1. 重分布参数按成本降序，逐桶 first-fit 试装；桶内用 LPT 贪心估计各 rank 负载。容量取固定平均成本、剩余单参数峰值及当前桶峰值的最大值。
2. 重分布参数按通信域和存储 dtype 分开装桶，再交替排列。Local 参数以整个命名参数的固定 rank 成本向量移动，按重分布输入通信字节比例搭配；不改变存储与执行 rank。
3. 候选参考桶数为 `2N、N、ceil(2N/3)、ceil(N/2)`；有 G 个重分布通信域时，各域的参考桶数取 `ceil(K / G)`。同一通信域内的不同存储 dtype 分开装桶，但只计一个通信域。完整候选调用原生规划，以 `max_rank(sum_bucket(NS成本))` 选优，最终仍交给原生 runtime 执行。

规划不依赖设备算力、带宽或耗时估计。合桶可能增大通信缓冲。

## 并行与卸载

适用于 TP=1、PP=1 的 eager 训练。沿用原 recipe 的开关。

- **NovaSwap** 在桶内分组预取 momentum。自动分桶通常会合并多个小桶。如果合桶后首组变大，由于缺少前一个桶的计算来掩盖搬运，启动时可能需要等待更久。当前评分只考虑 NS 计算负载，开启 NovaSwap 后 Muon 可能变慢。
- **CPU offload** 使用独立的优化器构造流程，沿用 recipe 的手工桶，自动分桶不生效。
- HSDP 开启 replica dedup 时，先对完整参数集分桶，再由各副本根据归属筛选任务。评分反映去重前的负载。

## 简单 UT

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tests/unit_tests/extensions/experiment/distmuon_bucketing/test_policy.py
```

策略来源：[jiesihu/distmuon-bucketing](https://github.com/jiesihu/distmuon-bucketing)。
