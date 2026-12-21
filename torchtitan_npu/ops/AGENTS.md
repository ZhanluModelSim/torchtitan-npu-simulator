# ops 目标规则

`ops/` 只承载设备后端 kernel、最小启动封装与 `torch.library` 注册。

- 按后端或语言划分目录；每个后端目录声明自己的 backend token，算子名为 `torchtitan_npu::{backend}_{kernel}`。
- 不放上游算子后端替换、TorchTitan 组件封装或一般辅助函数。
- `ops/` 不得直接导入 `torchtitan_npu.models`、`torchtitan_npu.extensions` 或 `torchtitan_npu.override`（由 `scripts/check_architecture_boundaries.py` 中的 `FORBIDDEN_TARGETS["ops"]` 强制校验）。
- opaque state（如 `EPHandle`）的内部 tensor 不得直接作为 custom op 输出返回给 graph；默认返回 `clone()`（每次调用一次 `num_local_experts` 级 int64 拷贝）。仅在能用 graph 可见的依赖将其保活到最后一个 consumer 时才例外，并在 PR 中说明理由。
- 反向通过 `register_autograd` 注册，不公开 backward 算子；`ops/__init__.py` 不批量导入子模块。
