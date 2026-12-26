# GitCode PR 测试环境

在 [master 分支的 PR 流水线](https://gitcode.com/cann/torchtitan-npu/blob/master/.gitcode/workflows/PR-pipeline_torchtitan-npu.yml)中搜索下表的作业名，查看对应字段的完整镜像标签。复现某次历史运行时，以该次作业实际使用的镜像为准。

| 测试 | 作业名 | 镜像字段 |
| --- | --- | --- |
| A3 四卡集成测试（`models`） | `PreSmoke_A3_part2` | `container.image` |
| A3 冒烟测试 | `PreSmoke_A3_part1` | `container.image` |
| A5 四卡集成测试（`a5`） | `PreSmoke_A5` | `container.image` |
| CPU 单元测试 | `JOB_UT_Test` | `with.image` |
| pre-commit | `JOB_CodeCheck` | `with.precommit_image` |

各作业对应的 Dockerfile 见[镜像构建说明](dockerfile/AGENTS.md)。

复现 `models` 的 golden 基线时，先确认使用 A3 设备，再按 `PreSmoke_A3_part2` 的镜像标签核对 CANN 构建版本、Python、PyTorch、`torch_npu` 和 TorchTitan 版本。构建镜像时，Dockerfile 中的 `torch_npu_version` 会覆盖 [requirements.txt](../requirements.txt) 中的版本。

NPU 作业通过[环境准备脚本](setup_torchtitan.sh)加载 CANN 并设置环境变量。集成测试的默认套件和排除项见[启动脚本](integration_test.sh)。
