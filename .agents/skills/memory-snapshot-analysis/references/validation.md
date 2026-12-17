# 分析器回归检查

对脚本和报告至少执行：

```bash
python -m py_compile .agents/skills/memory-snapshot-analysis/scripts/analyze_memory_snapshot.py
python .agents/skills/memory-snapshot-analysis/scripts/analyze_memory_snapshot.py \
  /path/to/snapshot.pickle --output-dir /tmp/memory-snapshot-analysis-check
```

- 检查 active、reserved 和各类别峰值所对应的事件均保留在 CSV 中。逐行核对 `dynamic_total_bytes` 等于分类激活内存之和，`dynamic_total_gib` 为对应字节数除以 `1024**3`。生成 PNG 时确认图片可读取。
- reserved 历史可用时，CSV 末行的 `reserved_bytes` 应等于所选设备最终 segments 的总量，`reserved_gib` 应对应相同字节数。历史不可用时，两列留空并说明原因。
- 检查 JSON 中的 `top_final_allocations` 只包含最终 segments 中的 active block，末态归类之和等于 active。覆盖空 trace、无调用栈、设备不匹配、自定义规则和外部基线覆盖。缺少 `segments` 或所选 segment 的必需字段时，CLI 应给出可读错误。
- 等待释放块回归覆盖 `active_awaiting_free` 和 `active_pending_free`，核对总量、类别与明细。OOM 回归覆盖多次失败、失败后的清理、缺少 `device_free`、无前序分配、地址复用与 reserved 历史不可用。核对失败申请前后的成功分配次数、active 和 reserved，以及降采样后 OOM 点与原始 trace 的对应关系。

修改脚本后运行 `python -m pytest -q tests/unit_tests/tooling/test_memory_snapshot_analysis.py`。绘图用例依赖 Matplotlib。

改变默认分类规则时，用不同模型或架构的真实 snapshot 交叉验证，至少包含无 AC 与启用 AC 的路径；共享同一默认规则，不用模型专属配置掩盖误分类。记录模型配置、优化器、AC、后端版本、原始文件 hash 和来源；人工生命周期 fixture 只证明分析逻辑，不能冒充真实模型验证。单卡 NPU 采集不证明 CUDA 或多卡通信路径已经验证。

检查逐曲线说明覆盖全部可见类别，引用的高水位、event、回落量与 JSON/CSV 一致；精确变化次数来自全量事件统计。检查 `--source-review` 提供与未提供两种报告状态，核验实际源码引用、配置值、趋势表和结论范围；源码核验文本成功合入不等于其内容已通过验证。最终报告不能用累计高水位代替逐 step 峰值，不能把 inactive cache 当作泄漏，也不能仅凭少量稳定快照给出无条件的「无泄漏」结论。
