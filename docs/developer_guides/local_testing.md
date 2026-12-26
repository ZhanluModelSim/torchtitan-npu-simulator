# 本地运行测试

在 Linux 环境中，从 `torchtitan-npu` 仓库根目录运行以下测试命令，全程使用同一个 Python 环境。

## 选择测试入口

| 验证目标 | 入口 | 设备要求 |
| --- | --- | --- |
| 配置、模型组件和工具的 CPU 行为 | `python -m pytest tests/unit_tests` | 无需可用的 NPU 设备，仍需配套的 Python 包与运行库 |
| 算子、注册和小范围设备行为 | `python -m pytest tests/smoke_tests` | 配套 CANN 环境，设备用例需要 Ascend NPU |
| 多步训练、分布式执行和 checkpoint 续训 | `tests.integration_tests.run_tests` | 按用例准备 NPU、数据和模型资产 |
| 格式、类型和合规检查 | [Lint 指南](lint_guide.md) | CPU 环境 |

## 准备环境

先按[安装指南](../user-guides/installation.md)安装本分支配套的 PyTorch、torch-npu、TorchTitan 和插件。CPU 单测也会导入真实的插件和上游模块，需要相应依赖及其共享库。

从 CPU 单测开始也需要加载 CANN 运行库。若安装目录不同，将以下路径替换为本机的环境脚本。

```bash
source "${ASCEND_SET_ENV_PATH:-/usr/local/Ascend/cann/set_env.sh}"
```

已预装配套 PyTorch 和 torch-npu、没有本地 wheel 目录时，直接安装测试依赖。有本地 wheel 目录时，可在安装命令中加上 `--find-links "$TORCH_PACKAGE_DIR"`，其中 `TORCH_PACKAGE_DIR` 指向已解压的 wheel 目录。已有测试依赖的环境可直接运行 `python -m pip check`。

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
```

部分测试会读取上游源码或测试资产。使用仓内辅助函数准备 `requirements.txt` 声明版本对应的 checkout，并指定其目录。该函数会检查已有 checkout 的工作区状态。[上游准备脚本](../../.ci/setup_torchtitan.sh)

```bash
source .ci/setup_torchtitan.sh
_setup_torchtitan "$PWD/third_party/torchtitan"
export TORCHTITAN_DIR="$PWD/third_party/torchtitan"
export PYTHONPATH="$PWD:$TORCHTITAN_DIR${PYTHONPATH:+:$PYTHONPATH}"
```

`TORCHTITAN_COMMIT` 可覆盖辅助脚本选择的版本。按本分支默认配套测试时，应确认该变量没有指向其他版本。运行前可检查当前解释器及其安装的包版本。

```bash
python - <<'PY'
import sys
from importlib.metadata import version
from importlib.util import find_spec

print(sys.executable)
print("torchtitan source:", find_spec("torchtitan").origin)
for name in ("torch", "torch-npu", "torchtitan", "pytest"):
    print(name, version(name))
PY
```

## CPU 单元测试

先运行单个文件，确认测试环境可用。`TORCH_DEVICE_BACKEND_AUTOLOAD=0` 在启动 Python 前设置，用于关闭 PyTorch 的设备后端自动加载。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -v -rs --tb=short \
  tests/unit_tests/config/test_config_loader.py -x
```

未安装可选包 `torchft` 时，pytest 不会收集 TorchFT 目录下的单测，跳过统计中也不会列出这些用例。CI 单测镜像已预装 `torchft==0.2.0`。本地运行这组用例时，请安装同一版本并确认环境中已有 `psutil`。

运行整个 CPU 单测目录。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -v -rs --tb=short \
  tests/unit_tests -x
```

`-x` 在首个失败后停止，`--tb=short` 缩短错误堆栈，`-rs` 显示跳过原因。定位具体用例时，先列出单个文件的测试节点，再用节点名运行。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest --collect-only -q \
  tests/unit_tests/config/test_config_loader.py

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -v --tb=short \
  tests/unit_tests/config/test_config_loader.py::test_loader_converts_upstream_recipe_before_applying_launch_options
```

收集测试时同样会导入测试模块及其依赖。当前部分待迁移用例由 `conftest.py` 排除或跳过，结果需同时记录执行数、跳过原因和未收集范围。`tests/unit_tests/tooling/` 属于仓库工具自测，统计产品 UT 覆盖时单独列出。[单测目录与统计边界](unit-test-architecture.md) · [单测收集规则](../../tests/unit_tests/conftest.py)

## NPU 冒烟测试

在已加载 CANN 的环境中，确认当前进程能看到 NPU。多卡共享机器上，可通过 `ASCEND_RT_VISIBLE_DEVICES` 选择分配给本次测试的设备。

```bash
python - <<'PY'
import torch
import torch_npu

assert torch.npu.is_available(), "Ascend NPU is unavailable"
print("Visible NPUs", torch.npu.device_count())
PY
```

在具备对应设备和算子依赖的环境中运行冒烟目录，或将路径替换为本次修改涉及的测试文件。

```bash
python -m pytest -v -rs --tb=short tests/smoke_tests
```

部分测试只适用于特定设备。例如 Ascend 950 上的 MX 权重加载测试会自行生成权重样本，可单独运行。

```bash
python -m pytest -v -rs --tb=short \
  tests/smoke_tests/checkpoint/test_mx_loading.py
```

设备和依赖不满足时，测试可能显示 `SKIPPED`。运行结果应列出实际执行的设备用例。部分 smoke 文件未统一标记 `smoke`，按目录或文件路径选择测试可以覆盖这些文件。

本地遇到 Triton host stub 使用 C++17、PyTorch 头文件要求 C++20 的编译错误时，先检查编译器和 Triton-Ascend 配套。当前 CI 对 `test_mhc_triton.py` 和 Qwen merged GDN 用例设置了工具链相关的排除项；如本地采用相同排除范围，需在结果中记录未执行的用例。[CI 冒烟脚本](../../.ci/smoke_test.sh)

## NPU 训练集成测试

沿用上节的 CANN 环境，先[核对 CI 的 A3 集成测试镜像](../../.ci/README.md)，优先使用与 CI 一致的设备型号和软件版本。以下命令使用 4 张 NPU 运行 `models` 套件，默认执行完整的 golden 基线比对。每次运行使用新的空输出目录。runner 会创建不存在的目录，并拒绝非空目录。

```bash
python -m tests.integration_tests.run_tests ./test_reports/local-integration \
  --test_suite models --ngpu 4
```

通过 `python -m tests.integration_tests.run_tests --help` 查看用例选择和卡数等参数。用例的设备要求和所需资产见[集成测试指南](../../tests/integration_tests/README.md)。

Python 入口默认包含 [CI 脚本](../../.ci/integration_test.sh)排除的两个 Qwen 用例。若本地 Triton-Ascend launcher 无法以 C++20 编译 PyTorch 头文件，可追加 `--exclude qwen3_5_debugmodel_1rank,qwen3_5_packed_sft_cp2` 跳过这两个用例，保留全部 golden 校验。

仅当本地环境无法与 CI 对齐、但能运行训练时，才可[追加 `--skip-golden-check`](../../tests/integration_tests/README.md#本地运行与基线校验) 跳过固定 loss 数值比对。此时仍检查训练步数和 loss 是否有限，不能据此判定 golden 比对通过。

## 判断结果与排查失败

- pytest 的退出码为 `0` 且目标用例显示 `PASSED`，表示这些用例通过。`SKIPPED` 和 `deselected` 分别记录为跳过和排除。
- 集成 runner 会输出每个用例的启动命令、rank 日志和耗时。检查目标用例确实执行、子进程退出码及 runner 退出码均为 `0`，并确认该用例的数值或续训断言通过。
- 集成产物保存在 `<输出目录>/<用例名>/test_run/`，包括配置指定的 TensorBoard 和 checkpoint。golden 比较与续训比较使用 TensorBoard 标量；数值不一致时保留双方版本、环境、原始日志和事件文件。[精度对齐指南](numerical_alignment.md)

| 现象 | 检查方向 |
| --- | --- |
| 收集阶段出现 `ImportError`、共享库错误或上游符号缺失 | 检查当前解释器、软件配套、`TORCHTITAN_DIR`、CANN 环境及测试依赖 |
| 临时脚本无法执行或出现 `AF_UNIX path too long` | 将 `TMPDIR` 设为可写、允许执行且路径较短的目录，再运行测试 |
| NPU 不可见或设备测试全部跳过 | 检查驱动、固件、CANN 环境、设备分配和跳过原因 |
| 输出目录非空 | 为本次运行指定新的目录，保留已有结果 |
| 用例被迁移门禁跳过，或设备数不足 | 核对 runner 输出、用例定义和所需 NPU 数量 |
| 训练报错或 DCP 运行时加载失败 | 从输出的完整启动命令和各 rank 日志定位运行时错误，按集成指南检查对应能力的限制 |
| golden loss 或续训指标不一致 | 对照固定配置和软件版本检查差异，按精度指南完成分析后再判断基线是否需要更新 |

对照 CI 环境时，查看[单测脚本](../../.ci/unit_test.sh)如何启动 pytest。NPU 冒烟和集成测试共用[环境准备脚本](../../.ci/setup_torchtitan.sh)，集成测试的用例排除项见[集成脚本](../../.ci/integration_test.sh)。

## 按 PR 变更文件清单选择测试

默认情况下，`.ci/unit_test.sh`、`.ci/smoke_test.sh` 和 `.ci/integration_test.sh` 读取 CI 下载到仓库根目录的 `pr_filelist.txt`。也可设置 `PR_FILELIST`，相对路径从调用脚本时的工作目录算起。清单每行写一个相对于仓库根目录的文件路径。显式指定的清单无法读取，或条目包含绝对路径或 `..` 路径段时，入口报错退出。
本地可以向 pytest 或集成测试入口传入同一份清单。下例在 CPU 上查看单测选择结果。

```bash
printf '%s\n' torchtitan_npu/models/deepseek_v4_1/vision/encoder.py > /tmp/pr-files.txt
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest --collect-only -q tests/unit_tests --pr-filelist /tmp/pr-files.txt
```

各 CI 作业共用[映射表](../../tests/pr_test_mappings.py)和[选择逻辑](../../tests/pr_test_selection.py)。默认清单不存在或清单为空时沿用原范围。清单非空时，主仓 CPU、TorchAO CPU、冒烟、A3 `models` 和 A5 `a5` 分别筛选，多个改动取并集。

- `SOURCE_FEATURES` 把源码映射到组件，`CASES` 登记测试文件或用例覆盖的组件。精确文件优先，其次采用最近的目录规则。只要有一个组件相同，就选中该测试。没有匹配项的改动不增加测试，也不扩大其他改动的范围。已删除的源码仍按原路径匹配，已删除的测试不会被收集。清单只含普通文档或未匹配路径时跳过自动测试。
- `CPU_INPUTS` 列出各 CPU 套件的公共入口。冒烟和集成优先使用 `NPU_TARGETS` 中的精确文件规则。比如只改 `.ci/unit_test.sh` 时选择两套 CPU 单测，同时改 `tests/integration_tests/lora_config.py` 时再选中 A3 的 V4 和 V4.1 LoRA 用例。
- pytest 收集后保留匹配项和直接改动的测试文件。改动测试目录下的 Python 文件或删除已登记的输入时，主仓还会运行[选例自测](../../tests/unit_tests/tooling/test_pr_test_selection.py)，检查映射是否仍然完整。修改子目录的 `conftest.py` 时选中该目录及其子目录下已登记的测试。未登记的测试只在本次直接改动且已收集时运行。明确筛选为零项时返回 0，pytest 本身未收集到用例时保留退出码 5。详见[单测执行归属](unit-test-architecture.md#执行归属)。
- 集成测试先按清单匹配已登记的用例名。没有匹配项时，在构建套件前返回。若排除项、环境要求或 `--ngpu` 限制使选中的用例均不可运行，则在探测设备池前返回。并行运行时，调度器再按实际可用卡数过滤所选用例。显式指定用例名和手动套件保持原有行为。
