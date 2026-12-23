# TorchAO-NPU 测试使用说明

[统一入口](../scripts/run_tests.sh)负责安装当前检出的实验包、校验环境、执行所选测试层，并将结果输出到终端和本地报告。以下命令从 torchtitan-npu 仓库根目录执行。

## 测试分层与 CI

| 模式 | 执行目录（相对于本目录） | 验证范围 | 执行方式 |
| --- | --- | --- | --- |
| `cpu` | `unit_tests/` | 配置、参数替换、wrapper 元数据、CPU/meta 张量、序列化及模拟算子的调用契约 | UT CI 和手工执行；不要求物理 NPU |
| `device` | `device_tests/` | 真实 NPU 算子、量化、wrapper、编译及设备迁移 | 手工执行，需要可用 NPU |
| `integration` | `integration_tests/` | MoE QAT 训练及 checkpoint 保存/恢复 | 手工执行，需要可用 NPU |
| `npu` | 依次执行 `device_tests/`、`integration_tests/` | 上述两层 NPU 验证 | 手工执行，需要可用 NPU |

[主仓 UT 脚本](../../../.ci/unit_test.sh)在有 PR 清单时先运行实验包的 `cpu` 模式，再收集主仓单测。无清单时先运行主仓单测。两套测试均通过时作业才通过。单独运行本脚本的 `cpu` 模式时，可设置 `PR_FILELIST` 指定[变更文件清单](../../../docs/developer_guides/local_testing.md#按-pr-变更文件清单选择测试)。若清单未选中实验包单测且没有额外的 pytest 参数，脚本跳过安装，写入用例数为 0 的 JUnit 报告。仅当主仓 UT 脚本选中了会导入 TorchAO 的主仓单测时，空选的实验包入口仍会清理 CuTeDSL。设备和集成测试通过表中的手工入口运行。`_support/` 存放共享辅助代码。

## 环境准备

在 Linux/Bash 下使用同一个 Python 环境完成安装和测试。按本分支的软件安装指南准备 PyTorch、torch-npu、TorchTitan 和主仓插件，再安装测试依赖。解释器需提供 `pip`、`packaging` 和 `setuptools>=64`。UT CI 使用镜像预装的依赖，包括 `torchao` 和 `spmd_types`。 [软件安装指南](../../../docs/user-guides/installation.md) · [主仓依赖](../../../requirements.txt) · [测试依赖](../../../requirements-dev.txt) · [实验包配置](../pyproject.toml)

所有模式都需要加载 CANN 环境，包括仅使用 CPU 的 `cpu` 模式。可先执行 `source "${ASCEND_SET_ENV_PATH:-/usr/local/Ascend/cann/set_env.sh}"`，也可用 `CANN_ENV_PATH` 让脚本加载。CPU 层的 SPMD wrapper 单测使用单进程 Gloo。NPU 模式还需要匹配的驱动、固件、CANN 算子包和可用设备，编译用例需要相应工具链。脚本在 NPU 模式进入 pytest 前执行一次设备张量分配、求和及同步。 [运行脚本](../scripts/run_tests.sh)

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `PYTHON_BIN` | `python3.12` | 安装、校验和 pytest 使用的 Python 解释器。可填虚拟环境解释器的绝对路径 |
| `CANN_ENV_PATH` | 沿用已加载的 CANN 环境 | 指定要加载的 CANN 环境脚本 |
| `TORCHAO_TEST_REPORT_DIR` | `<仓库根目录>/test_reports/torchao-npu` | 日志、XML 和状态文件的存放目录。相对路径按仓库根目录解析 |

脚本会切换到仓库根目录，建议环境变量中的文件路径使用绝对路径。空值按上述默认值处理。脚本设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，需要时显式导入 `torch_npu`。

## 依赖安装

脚本先卸载容器中可能预装的 `nvidia-cutlass-dsl` 及其拆分库，再使用 `pip install --no-deps --no-build-isolation -e` 安装当前实验包，随后校验该包在 `pyproject.toml` 中声明的 TorchAO 版本和 `torchao_npu` 的导入路径。TorchAO 等其他运行依赖由调用者或 CI 镜像提前准备。TorchAO-NPU 不使用 CUDA/CuTeDSL 内核；清理这些包是为了让 TorchAO 0.17 跳过可选 CUDA 路径，避免预装的新版本触发不兼容的私有模块导入。

CUTLASS DSL 的卸载和实验包的可编辑安装都会修改 `PYTHON_BIN` 对应的 Python 环境，需要安装权限；该入口应在专用测试容器中运行。`cpu --collect-only` 也会执行环境清理和安装，设备模式下还会检查 NPU。将 `--help` 或 `-h` 放在第一个参数位置可跳过环境修改并直接查看脚本帮助。

## 分层执行与 pytest 参数

```bash
# 查看脚本帮助
bash experiments/torchao-npu/scripts/run_tests.sh --help

# CPU 单测，省略模式时也会执行
bash experiments/torchao-npu/scripts/run_tests.sh cpu

# 按实际安装位置设置 CANN 路径
CANN_ENV_PATH=/usr/local/Ascend/cann/set_env.sh \
    bash experiments/torchao-npu/scripts/run_tests.sh device

bash experiments/torchao-npu/scripts/run_tests.sh integration
bash experiments/torchao-npu/scripts/run_tests.sh npu

# 模式后的参数原样传给 pytest
bash experiments/torchao-npu/scripts/run_tests.sh cpu -k param_swap -x
bash experiments/torchao-npu/scripts/run_tests.sh device -k test_to_mx_then_mm_forward
bash experiments/torchao-npu/scripts/run_tests.sh cpu --collect-only -q

# 指定解释器，并用独立报告目录保留本次运行结果
PYTHON_BIN=/opt/venvs/torchao/bin/python \
    TORCHAO_TEST_REPORT_DIR=/tmp/torchao-reports/run-001 \
    bash experiments/torchao-npu/scripts/run_tests.sh cpu
```

从实验包目录执行时，入口为 `bash scripts/run_tests.sh <模式>`。脚本使用实验包的 pytest 配置，并将工作目录切换到仓库根目录。传 pytest 参数时先写模式。

`npu` 为两层分别启动 pytest 进程，共用同一组 pytest 参数。即使设备测试失败，脚本仍会尝试集成测试。如果用 `-k` 筛选的用例只存在于一层，使用对应的单层模式。显式向 pytest 传入整个 `tests/` 目录会收集三层测试。

## 报告位置与覆盖规则

默认报告目录为 `<仓库根目录>/test_reports/torchao-npu/`。脚本通过 `tee` 将输出同时写入终端和日志。CI 中可在作业日志查看测试输出。

| 文件 | 内容与生成时机 |
| --- | --- |
| `run-<模式>.log` | 实验包安装、环境校验和所选测试层的完整输出 |
| `status-<模式>.txt` | 各测试层的退出码，以及脚本最终的 `exit=<退出码>` |
| `<测试目录>.log` | 对应 pytest 执行的输出，例如 `device_tests.log` |
| `<测试目录>.xml` | pytest 生成的 JUnit XML，例如 `unit_tests.xml`。提前中断时可能不存在 |

每次运行会覆盖当前模式的 `run-*.log` 和 `status-*.txt`，并在环境准备前删除所选测试层的旧 `.log` 和 `.xml`。未选中的模式和测试层文件保留。

`npu` 与单独的 `device`、`integration` 共用测试层报告文件名，后续运行会覆盖对应层的报告。并发执行或需要保留历史时，为每次运行设置不同的 `TORCHAO_TEST_REPORT_DIR`。在 `npu` 模式下使用默认 JUnit XML 路径可为两层各保留一份报告。自定义 `--junitxml` 时，两次 pytest 将写入同一路径。

## 区分环境准备失败与测试失败

以 `cpu` 模式为例，两个退出码均为零时，状态文件包含以下内容。

```text
unit_tests=0
exit=0
```

状态文件只有非零 `exit=...`、没有测试层记录时，失败发生在 pytest 完成之前。应查看 `run-<模式>.log` 中的依赖安装、环境校验或 NPU 设备检查错误。

存在 `<测试目录>=<非零值>` 时，该值记录 pytest 和日志写入管道的退出码。查看对应 `.log`，如果已生成 XML，可结合报告定位测试或收集失败。

脚本退出前会关闭完整日志的写端并等待 `tee` 刷盘，再写入最终 `exit` 状态。因此测试层均为 `0` 而最终 `exit` 非零时，应检查 `run-<模式>.log` 的写入错误。

报告目录创建或输出重定向失败时，状态文件可能不存在。进程被强制终止时，状态文件可能不完整。用例的实际执行情况以 pytest 汇总为准。
