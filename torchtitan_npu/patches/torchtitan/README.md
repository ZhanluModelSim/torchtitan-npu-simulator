<!--
待合入的上游 PR：
- https://github.com/pytorch/torchtitan/pull/3634
- https://github.com/pytorch/torchtitan/pull/4411
- https://github.com/pytorch/torchtitan/pull/5468
- https://github.com/pytorch/torchtitan/pull/5677
- https://github.com/pytorch/torchtitan/pull/4474
- https://github.com/pytorch/torchtitan/pull/4734
- https://github.com/pytorch/torchtitan/pull/4708
- https://github.com/pytorch/torchtitan/pull/4763
- https://github.com/pytorch/torchtitan/pull/5323
- https://github.com/pytorch/torchtitan/pull/5769
- https://github.com/pytorch/torchtitan/pull/5774
- https://github.com/pytorch/torchtitan/pull/5789
- https://github.com/pytorch/torchtitan/pull/6180
- https://github.com/pytorch/torchtitan/pull/6290
- https://github.com/pytorch/torchtitan/pull/6315
- https://github.com/pytorch/torchtitan/pull/6412
- https://github.com/pytorch/pytorch/pull/201621
- https://github.com/pytorch/torchtitan/pull/6992
-->

# TorchTitan 临时补丁

本目录仅保存已向 TorchTitan 上游提交、但尚未合入当前依赖版本的临时补丁。

补丁格式要求如下。

- 保留许可证头，在其后的注释区域记录上游 PR 链接：

  ```python
  # Upstream-PR: https://github.com/pytorch/torchtitan/pull/NNNN
  ```

  历史文件的 `Pending upstream PR:` 和 `Upstream PR:` 标记继续兼容。

- 模块 docstring 说明补丁用途及依赖升级后的移除条件。
- 对原模块或类做属性替换的 monkey patch 封装在 `apply() -> None` 中，并在文件末尾调用。替换使用完整模块路径。纯定义的 backport 类无需 `apply()`。

运行架构检查可检查新增补丁的文件头，存量缺失项使用已有基线豁免。

```bash
python scripts/check_architecture_boundaries.py
```

以下命令可盘点全部缺失项，排除包入口文件。

```bash
grep -L -E "(Upstream-PR:|Pending upstream PR:|Upstream PR:) https://github.com/pytorch/(torchtitan|pytorch)/pull/" \
  torchtitan_npu/patches/torchtitan -r --include="*.py" --exclude="__init__.py"
```

| PR | 说明 |
| --- | --- |
| [#3634](https://github.com/pytorch/torchtitan/pull/3634) | 补充 DeepSeek-V4 所需的公共组件及训练接入 |
| [#4474](https://github.com/pytorch/torchtitan/pull/4474) | 补齐部分初始化的 optimizer state，支持完整 checkpoint 恢复 |
| [#4411](https://github.com/pytorch/torchtitan/pull/4411) | 为 DistMuon 补充 HSDP replica compute 去重 |
| [#5468](https://github.com/pytorch/torchtitan/pull/5468) | 在固定 Local 负载基础上均衡 Owned、Shard、BlockShard 的计算块，保留原 NS 矩阵边界。依赖包含该功能后移除对应的规划补丁 |
| [#5677](https://github.com/pytorch/torchtitan/pull/5677) | 标准 DistMuon 在调用流上逐块准备并释放缓冲，每次 eager 更新时恢复和释放设备缓冲，并缩短 NS 中间张量的生命周期。依赖包含该功能后移除对应的缓冲和 NS 补丁 |
| [#4734](https://github.com/pytorch/torchtitan/pull/4734) | 在支持的一维 SimpleFSDP 场景下，将 GraphTrainer 每个 microbatch 的 chunk-loss head 梯度 ReduceScatter 合并为一次，对应 `experiments/graph_trainer/chunked_loss` |
| [#4708](https://github.com/pytorch/torchtitan/pull/4708) | 修复 functionalize_recompute_mutations_pass 和 EpOverlap 的冲突 |
| [#4763](https://github.com/pytorch/torchtitan/pull/4763) | 向 GraphTrainer graph pass 提供运行时上下文，用于 auto-overlap 调度时整图 profiling |
| [#5827](https://github.com/pytorch/torchtitan/pull/5827) | 通过 `compile.extra_passes` 选择单个 GraphTrainer pass，对应 `experiments/graph_trainer/extra_passes` |
| [#5323](https://github.com/pytorch/torchtitan/pull/5323) | 缓存 `BaseEPTokenDispatcher.ep_mesh`，避免每次 MoE dispatch/combine 重复构造 `DeviceMesh["ep"]` 子网，对应 `models/common/token_dispatcher.py` |
| [#201621](https://github.com/pytorch/pytorch/pull/201621) | 为本地 FileSystemReader 增加可选 mmap 加载，对应 `distributed/checkpoint/filesystem` |
| [#6180](https://github.com/pytorch/torchtitan/pull/6180) | 回移 override 成功日志分组，对应 `config/override.py` |
| [#6248](https://github.com/pytorch/torchtitan/pull/6248) | 回移 MTP 共享 embedding 的预取和重分片调度，适配 0.4.0 的 `models/deepseek_v3/mtp.py`。依赖包含该调度后移除补丁及导入 |
| [#6290](https://github.com/pytorch/torchtitan/pull/6290) | 将 `--print-config` 与 `debug.print_config` 配置输出压缩为无损扁平折叠 JSON，对应 `config/format.py`、`config/loader.py` 和 `trainer.py` |
| [#6315](https://github.com/pytorch/torchtitan/pull/6315) | 对分组 override 日志中的索引 FQN 做 `{start..end}` 无损范围折叠，对应 `config/format.py` 和 `config/override.py` |
| [#5769](https://github.com/pytorch/torchtitan/pull/5769) | 将 `SDCReplayer` 重放摘要按位视为 `int64` 兼容 NPU 比较，对应 `observability/sdc_replayer.py` |
| [#5774](https://github.com/pytorch/torchtitan/pull/5774) | 回移模块级精度保留声明与 `mixed_precision_policy` 构造，对应 `models/base/module.py` 和 `distributed/fsdp.py` |
| [#5789](https://github.com/pytorch/torchtitan/pull/5789) | 在 `apply_fsdp_to_multimodal_encoder` 中透传 `linear_param_shard_placements`，避免堆叠 `Linear` 在多卡 FSDP 下按 dim 0 切分崩溃，对应 `distributed/fsdp.py` |
| [#6412](https://github.com/pytorch/torchtitan/pull/6412) | 支持 `SDCReplayer` 对稀疏梯度与 buffer 先 `coalesce()` 再合并哈希 `indices` 与 `values`，对应 `observability/sdc_replayer.py` |
| [#6992](https://github.com/pytorch/torchtitan/pull/6992) | vision attention metadata builder hook：`InnerAttention.Config.build_vision_attention_metadata` 及 `FlexInnerAttention.Config` 实现（0.4.0 适配），对应 `models/common/attention.py`；依赖包含该功能后移除 |

当前依赖固定为 `requirements.txt` 中的 commit。已由该基线提供的 AuxLoss、EMA、DistMuon NPU storage 检查和 EP ready-node 去重不再保留本地 backport；随上游 EP chunk pass 删除的旧 chunk 补丁一并退役。

TorchFT 的配置 override、chunked-loss head 绑定、optimizer 分派、恢复状态刷新、loss 副本平均和 FSDP 参数组 hook 已由目标上游提供，对应 [#4534](https://github.com/pytorch/torchtitan/pull/4534)、[#4575](https://github.com/pytorch/torchtitan/pull/4575)、[#4578](https://github.com/pytorch/torchtitan/pull/4578)、[#4598](https://github.com/pytorch/torchtitan/pull/4598)、[#4663](https://github.com/pytorch/torchtitan/pull/4663) 和 [#4664](https://github.com/pytorch/torchtitan/pull/4664)，不再覆盖原生 TrainingEngine 实现。完整故障恢复运行仍需单独验证。

对应 PR 合入且 TorchTitan 依赖更新后，应删除相关补丁及导入；全部补丁清理完成后，删除本目录。
