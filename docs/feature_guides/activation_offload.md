# 激活卸载（Remat 异步按层预取与末层驻留）

激活卸载基于 `torch_remat` / PyTorch autograd 的 `saved_tensors_hooks`，为 eager 与 `block_compile` 训练提供**双流异步 D2H/H2D、前向延迟释放、反向按层预取与计算流掩盖，以及正向末层驻留不卸载**能力。该能力默认关闭，面向 Ascend NPU（`torch_npu.npu`）。

## 适用范围

启用激活卸载时需满足以下条件：

- 配置了内置 `ActivationRematConfig` 策略（`FullActivationRematConfig`、`DefaultActivationRematConfig`，或显式指定 `save_regions` / `recompute_regions` 的基类 `ActivationRematConfig`；不支持覆写 `apply()` 的自定义子类）；
- 使用 eager 执行（`compile=None` 且 `local_compile_regions` 为空），或使用 `block_compile`；
- 不支持流水线并行（`parallelism.pipeline_parallel_degree == 1`）；
- 当前作用域覆盖主干 decoder `layers`，多模态模型中的 Vision Tower 暂不参与激活卸载（开启时会输出 warning 并保持设备驻留）；
- 运行环境提供 Ascend NPU（`torch_npu` + CANN）。

未启用 `--training.enable-activation-offload` 时，训练走原有路径，不安装激活卸载 hook。

| 能力 | 激活方式 | 数据约束 | 验证范围 | 状态 |
| --- | --- | --- | --- | --- |
| FullAC / DefaultAC / 内置 `ActivationRematConfig` 激活异步卸载 + 反向按层预取 + 末层驻留 | `--training.enable-activation-offload` | plain NPU 基础格式 Tensor（跳过参数、model-part 输入、共轭/取反视图、私有格式和 `< min_bytes` 的小 Tensor，默认 1 MiB） | CPU 逻辑单测 + NPU 实机 smoke / 精度验证 | 支持 |

## 启用方式

### 1. FullAC 模式（默认卸载 block input，末层驻留 NPU）

```python
from torchtitan.distributed.activation_remat import FullActivationRematConfig

config.activation_remat = FullActivationRematConfig()
config.training.enable_activation_offload = True
config.training.activation_offload_min_bytes = 1 << 20
# 默认配置：
# config.training.activation_offload_block_input = True
# config.training.activation_offload_keep_last_n_blocks = 1
```

### 2. DefaultAC / SelectiveAC 与逐层覆写（`BlockRematOverride`）

```python
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan_npu.extensions.cpu_offload.activation_offload import BlockRematOverride

config.activation_remat = DefaultActivationRematConfig()
config.training.enable_activation_offload = True
config.training.activation_offload_block_input = True
config.training.activation_offload_regions = ["*"]
config.training.activation_offload_block_overrides = [
    BlockRematOverride(blocks=["layers.38", "layers.39"], offload_block_input=False, offload_regions=[]),
]
```

> 说明：当前仓库锁定的 `torch_remat==0.2.2` 未暴露 `SavedTensorInfo.region`，因此 `activation_offload_regions` 当前仅支持 `[]` 或 `["*"]`；配置非通配符模式会在建模阶段报错，待上游 `torch_remat` 提供 `SavedTensorInfo.region` 后自动支持细粒度 glob 匹配。

## 工作原理

1. **双拷贝流 + 复用仓内 `PinnedCpuStorage` Slab 池**：
   - 独立 `_offload_stream`（D2H）与 `_reload_stream`（H2D），全部跨流同步通过设备侧 `Event` 完成；
   - 按底层 `UntypedStorage`（`data_ptr()`）去重，使用 `torch.empty(0, dtype=uint8).set_(storage)` 保留设备侧 storage 视图，确保 `non_blocking=True` 异步生效；
   - `_PinnedBufferPool` 底层复用仓内共享的 `PinnedCpuStorage`（1 GiB slab + 512B 对齐 best-fit 分配，消除 `torch_npu` 按 2 的幂次向上取整造成的锁页内存膨胀），外层维护支持精确/有界余量（≤25%）复用的 `reload_event` 非阻塞流序缓存，跨轮次自动非阻塞回收过期尺寸 buffer 归还池内，并在异常中断或退出时同步归还全部 buffer。
2. **前向延迟 1 层释放**：Block `i` 的 D2H 重叠在 Block `i + 1` 的前向计算内，Block `i + 1` 结束时等待 `copy_done_event` 后释放 Block `i` 的设备引用。
3. **反向按层预取（`grad_fn.register_prehook`）**：Block `i` 输出的 autograd 节点 pre-hook 触发 `group_{i-1}` 异步 H2D，重叠在 Block `i` 反向计算内。在 eager 模式下 `_group_post_forward`（`prepend=True`）早于 `FSDP._post_forward` 执行，pre-hook 严格晚于 FSDP2 pre-backward 触发；在 `block_compile` 模式下 `compiled_block_call` 包裹在 `FSDP._post_forward` 外侧，捕获的 `output.grad_fn` 位于 `FSDP._post_forward` 之后，两种模式均通过 `_reload_stream.wait_stream(all_gather_copy_in_stream)` 保证流序安全。
4. **正向末层驻留**：默认 `keep_last_n_blocks=1` 让末层激活常驻设备端，反向第一层零等待复用并立即预取倒数第二层（设为 `0` 时末层同样卸载并在模型输出 `grad_fn` 预取）。
5. **原地修改保护**：`_pack` 记录 `tensor._version`，`_unpack` 显式校验版本。

## 配置字段（`torchtitan_npu/config/configs.py`）

- `--training.enable-activation-offload`（默认 `False`）：总开关。
- `--training.activation-offload-min-bytes`（默认 `1048576`）：最小卸载 storage 字节数。
- `--training.activation-offload-block-input`（默认 `True`）：是否卸载 `CHECKPOINT_INPUT`。
- `--training.activation-offload-regions`（默认 `[]`）：卸载保留区域配置，当前 `torch_remat==0.2.2` 及 `block_compile` 下均仅支持 `[]` 或 `["*"]`（非通配符 glob 需 `torch_remat` 提供 `SavedTensorInfo.region`）。
- `--training.activation-offload-keep-last-n-blocks`（默认 `1`）：保留在设备端不卸载的末尾层数（设为 `0` 表示全部层均卸载）。
- `training.activation_offload_block_overrides`（默认 `[]`，Python recipe 配置项）：按块 FQN（如 `layers.38`）传入 `BlockRematOverride` 列表，单独覆写指定层的 `save_regions` / `recompute_regions` / `offload_block_input` / `offload_regions`；若包含不存在的 FQN 会在 `apply()` 时立即报错。

## 代码与验证

- 实现与策略入口：`torchtitan_npu/extensions/cpu_offload/activation_offload.py`
- Trainer 接入：`torchtitan_npu/extensions/torchtitan/trainer.py`
- 配置字段：`torchtitan_npu/config/configs.py`
- CPU 单测：`tests/unit_tests/extensions/cpu_offload/test_activation_offload.py`

在仓库根目录运行 CPU 单测（不占用 NPU）：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/unit_tests/extensions/cpu_offload/test_activation_offload.py
```
