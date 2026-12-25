<div align="center">

# TorchTitan-NPU

基于 TorchTitan 的昇腾 NPU 全流程大模型训练插件

[快速开始](#快速开始) · [模型](#模型与训练配方) · [特性](#特性支持概览) · [基础使用指南](#基础使用指南) · [贡献与交流](#贡献与交流)

[![license](https://img.shields.io/badge/license-BSD_3--Clause-lightgrey.svg)](LICENSE)
[![SIG](https://img.shields.io/badge/SIG-framework--adapter-yellow)](https://gitcode.com/cann/community/tree/master/CANN/sigs/framework-adapter)
[![pypi](https://img.shields.io/pypi/v/torchtitan-npu?style=flat)](https://pypi.org/project/torchtitan-npu/)
[![zread](https://img.shields.io/badge/Ask_Zread-_.svg?style=flat&color=00b0aa&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEwLjY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff)](https://zread.ai/hicann/torchtitan-npu)

</div>

## 简介

TorchTitan-NPU 定位为 CANN 社区基于 TorchTitan 在昇腾（Huawei Ascend）上的训练 recipe，通过即插即用的硬件亲和性优化，充分释放 NPU 算力，助力 `PyTorch native` 训练在昇腾平台无缝、高效、稳定地运行。

## 最新消息

### 2026 年

- **12 月 4 日** · **0-day 支持** Qwen4-35B-A3B 纯文本训练和对话微调。[安装与训练](https://gitcode.com/cann/torchtitan-npu/blob/0.3.0/torchtitan_npu/models/qwen4/README.md)
- **12 月 3 日** · 主分支支持 TorchTitan 0.4.0。[安装指南与版本配套表](docs/user-guides/installation.md#版本配套表)
- **9 月 30 日** · DeepSeek-V4.1-Flash 支持 1M 长序列训练。低精度全参续训练和监督微调已在[昇腾 950 的 64 卡集群上复现](https://gitcode.com/cann/cann-recipes-train/blob/92c661af59ea5e9283817002245475624020e879/README.md#L35)。当前[部署指南](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_pretrain/deepseek_v4_1/README.md)要求至少 16 机 128 卡。

<details>
<summary>查看更早的动态</summary>

- **9 月 20 日** · 首次接入 TorchFT，支持在 DeepSeek-V4-Flash 弹性数据并行训练中创建和重建 HCCL 通信组。[PR !810](https://gitcode.com/cann/torchtitan-npu/merge_requests/810)
- **9 月** · DeepSeek-V4 支持基于 TorchAO-NPU 的 HiFloat8（HiF8）current-tensor scaling 训练，以及 LoRA 微调。[低精度训练](docs/feature_guides/low_precision_training.md) · [LoRA 指南](docs/feature_guides/deepseek_v4_lora.md)
- **8 月** · 主分支完成了配置级 override 插件机制的解耦。DeepSeek-V4 通过 TorchAO-NPU 支持原生 FP8 训练和量化感知训练（QAT）。
- **5 月** · DeepSeek-V4-Pro 支持基于 FSDP 和专家并行的续训练，可启用 AutoFuse 进行图模式训练。[部署指南](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_pretrain/deepseekv4/README.md)
- **5 月** · 训练入口从 TOML 参数 `--job.config_file` 迁移至 Python 配置的 `--module` 和 `--config`。[Python 训练配置](docs/developer_guides/python_recipes.md)
- **4 月** · **0-day 支持** DeepSeek-V4-Flash 在昇腾上续训练。在 64 张 A3、BF16、4K 序列、MTP1 的首发实测中，启用 AutoFuse 后单卡吞吐从 834 提高到 1100 tokens/s。[首发配方与实测](https://gitcode.com/cann/cann-recipes-docs/blob/master/train/llm_pretrain/deepseek_v4/zh/deepseek-v4_torchtitan_npu_autofuse.md)
- **4 月** · Ascend C AutoFuse 支持 `torch.compile` 和 Inductor 后端的算子自动融合。TorchTitan-NPU 正式开源，支持昇腾上的原生 4D 并行，并提供 Virtual Optimizer 等显存优化。[Virtual Optimizer 原理](docs/feature_guides/virtual_optimizer.md)

</details>

## 快速开始

首次运行前，请按[安装指南](docs/user-guides/installation.md)准备训练环境，再按任务选择下表中的示例。

| 模型 | 任务 | 硬件 |
| --- | --- | --- |
| DeepSeek-V4-Flash | [DeepSeek-V4-Flash 单卡训练](docs/user-guides/quickstart.md#deepseek-v4-flash) | 1 × Atlas A3（使用 1 个逻辑 NPU） |
| Qwen3.5 / Qwen3.6 / Qwen3.8 27B | [Qwen 27B 文本 SFT](docs/user-guides/quickstart.md#qwen-27b-sft) | 8 × Atlas A3（16 个逻辑 NPU） |
| DeepSeek-V4.1-Flash | [查看 DeepSeek-V4.1-Flash 多模态配置](docs/user-guides/quickstart.md#deepseek-v41-config) | Atlas A3（配置按 1 个逻辑 NPU 打印） |

## Roadmap

项目 2026 年第四季度的重点包括 TorchTitan 上游协作、模型适配、低精度与内存优化，以及训练稳定性。详情见 [Q4 Roadmap](https://gitcode.com/cann/torchtitan-npu/issues/133)。

<a id="安装"></a>

## 基础使用指南

- 在 `master` 准备 TorchTitan 0.4.0 配套环境，并验证安装。[安装指南与版本配套表](docs/user-guides/installation.md)
- 修改训练步数、并行策略、数据路径和检查点配置。[Python 训练配置](docs/developer_guides/python_recipes.md)
- 查看训练指标、采集性能数据或排查显存占用。[调试与 Profiling 指南](docs/developer_guides/metrics_and_debugging.md)

<a id="python-训练配置"></a>

## 模型与训练配方

| 模型 | 仓内训练配方 | CANN Recipes 训练样例 |
| --- | --- | --- |
| DeepSeek-V4 | [Flash 8 卡 BF16 调试](torchtitan_npu_recipes/README.md#3-运行配置) · [Flash A5 128 卡续训练脚本](scripts/run_train_multinodes.sh) · [完整模型训练](torchtitan_npu_recipes/README.md#2-当前完整模型配置) · [对话 SFT](docs/feature_guides/deepseek_sft.md) · [LoRA 微调](docs/feature_guides/deepseek_v4_lora.md) | [Flash / Pro 多机续训练（Atlas A3，v0.2.2-dev）](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_pretrain/deepseekv4/README.md)<br>Flash 裁剪模型单机 8 卡预训练（A5） · [BF16 / MXFP8](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_pretrain/deepseekv4/README.md#a5-单机-bf16--mxfp8-预训练) · [HiF8](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_pretrain/deepseekv4/README.md#deepseek-v4-flash-a5-hif8-低精度训练) |
| DeepSeek-V4.1-Flash | [对话与图文 SFT（0.3.0 分支）](https://gitcode.com/cann/torchtitan-npu/blob/0.3.0/examples/deepseek_v4_1/readme.md) · [LoRA 微调](docs/feature_guides/deepseek_v4_1_lora.md) | [续训练与监督微调部署（昇腾 950，0.3.0）](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_pretrain/deepseek_v4_1/README.md) |
| Qwen3.5 / Qwen3.6 / Qwen3.8 | [27B 对话、推理过程与工具调用 SFT](torchtitan_npu/models/qwen3_5/README.md) | [Qwen3.6-27B Ascend C 算子生成 SFT](https://gitcode.com/cann/cann-recipes-train/blob/master/npu_opgen/sft/torchtitan/README.md) · [Qwen3.5 / Qwen3.6 的 Vime 算子生成 RL（独立环境）](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/cann_bench_single_turn/README.md) |
| Qwen4-35B-A3B | [纯文本训练与对话微调（0.3.0 分支）](https://gitcode.com/cann/torchtitan-npu/blob/0.3.0/torchtitan_npu/models/qwen4/README.md) | — |

> DeepSeek-V4.1-Flash 的图文 SFT 数据链尚未在 0.4.0 `master` 迁移；需要该能力的用户请使用 [`0.3.0` 分支的 V4.1 图文 SFT 指南](https://gitcode.com/cann/torchtitan-npu/blob/0.3.0/examples/deepseek_v4_1/readme.md)。

## 特性支持概览

<table>
  <thead>
    <tr>
      <th>场景</th>
      <th>特性名称</th>
      <th>原生支持</th>
      <th>NPU 支持</th>
    </tr>
  </thead>
  <tbody>
    <!-- 训练模式 -->
    <tr>
      <td rowspan="4">训练模式</td>
      <td>SFT 微调</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td>多模态训练（<a href="docs/feature_guides/deepseek_sft.md#3-复用-cpt-配方启动">图文 SFT</a>）</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td><a href="docs/feature_guides/mtp.md">MTP</a></td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td><a href="docs/feature_guides/muon_optimizer.md">Muon 优化器（DistMuon / FlexShard）</a></td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <!-- 并行能力 -->
    <tr>
      <td rowspan="5">并行能力</td>
      <td>4D 并行 (FSDP2/TP/CP/PP)</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td>spmd_types / full_dtensor 权重切分</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td>专家并行 (EP)</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td><a href="docs/feature_guides/deepep.md">DeepEP</a></td>
      <td>✅</td>
      <td>✅（Ascend 950）</td>
    </tr>
    <tr>
      <td><a href="docs/feature_guides/moonep.md">MoonEP</a></td>
      <td>❌</td>
      <td>✅（Ascend 950）</td>
    </tr>
    <!-- 图编译能力 -->
    <tr>
      <td rowspan="2">图编译能力</td>
      <td><a href="docs/feature_guides/torch_compile.md">torch.compile</a></td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td><a href="docs/feature_guides/deepseek_v4_graph_trainer.md#支持范围与限制">GraphTrainer 整图编译</a></td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <!-- 训练精度 -->
    <tr>
      <td rowspan="3">低精度训练</td>
      <td><a href="docs/feature_guides/low_precision_training.md">MXFP4/MXFP8/Block FP8 低精度训练</a></td>
      <td>✅</td>
      <td>✅（Ascend 950）</td>
    </tr>
    <tr>
      <td><a href="docs/feature_guides/low_precision_training.md">HiFloat8 低精度训练</a></td>
      <td>✅</td>
      <td>✅（Ascend 950）</td>
    </tr>
    <tr>
      <td><a href="docs/feature_guides/low_precision_training.md">Attention KV 低精度训练</a></td>
      <td>✅</td>
      <td>✅（Ascend 950）</td>
    </tr>
    <!-- 权重与 Checkpoint -->
    <tr>
      <td rowspan="3">权重与 Checkpoint</td>
      <td><a href="docs/developer_guides/checkpoint.md">分布式 Checkpoint（DCP）</a></td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td><a href="docs/developer_guides/checkpoint.md">HF 权重加载与保存</a></td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td>EMA 权重</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <!-- 训练调试与监控 -->
    <tr>
      <td rowspan="2">训练调试与监控</td>
      <td><a href="docs/developer_guides/metrics_and_debugging.md">调试工具（Profiling、Memory Snapshot、指标解析）</a></td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td>高可用（故障检测与弹性恢复）</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <!-- 性能优化 -->
    <tr>
      <td rowspan="3">内存优化</td>
      <td><a href="docs/feature_guides/virtual_optimizer.md">Virtual Optimizer</a>（Adam 和 AdamW 状态零拷贝卸载）</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <tr>
      <td>Swap Optimizer</td>
      <td>❌</td>
      <td>✅</td>
    </tr>
    <tr>
      <td>CPU offload（FSDP 参数、梯度、优化器状态）</td>
      <td>✅</td>
      <td>✅</td>
    </tr>
    <!-- 多语言算子 -->
    <tr>
      <td rowspan="4">多语言算子</td>
      <td>AscendC 融合算子</td>
      <td>❌</td>
      <td>✅</td>
    </tr>
    <tr>
      <td>Triton 融合算子</td>
      <td>❌</td>
      <td>✅</td>
    </tr>
    <tr>
      <td><a href="torchtitan_npu/override/README.md">TileLang 融合算子</a></td>
      <td>❌</td>
      <td>✅</td>
    </tr>
    <tr>
      <td><a href="docs/feature_guides/fused_ops.md">PyPTO 融合算子</a></td>
      <td>❌</td>
      <td>✅</td>
    </tr>
  </tbody>
</table>

## 项目结构

<p align="left">
  <img src="docs/assets/Architecture.png" width="800" alt="TorchTitan-NPU 基于 TorchTitan 和 PyTorch，通过 torch_npu 和 CANN 适配昇腾 NPU。插件提供模型与训练配方、配置级 override、融合算子与图编译、并行与显存优化。"><br>
  各项功能对应的代码模块及其职责见<a href="docs/architecture.md#插件主体">架构说明</a>。
</p>

## 性能基准

### 2026.11

[DeepSeek-V4-Flash](https://gitcode.com/cann/torchtitan-npu/blob/c787b59ed6e3bb33f8c85a4d28cac0c659606e39/torchtitan_npu/models/deepseek_v4/config_registry.py) 在 Ascend 950 上以图模式训练。

| NPU 数 | 量化 | GBS | 序列长度 | FSDP | CP | EP | 单卡吞吐（tokens/s） | 步时（s） | BF16 MFU 估算上限 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | MXFP8 | 512 | 4k | 64 | 1 | 64 | 2126 | 15.42 | / |
| 64 | MXFP8 | 64 | 64k | 8 | 8 | 64 | 2141 | 30.61 | / |
| 128 | BF16 | 8 | 1M | 1 | 128 | 128 | 1524 | 42.99 | 57.7% |
| 64 | BF16 | 512 | 4k | 64 | 1 | 64 | 1815 | 18.05 | 35.9% |
| 64 | BF16 | 64 | 64k | 8 | 8 | 64 | 1826 | 35.89 | 38.5% |
| 64 | QAT | 512 | 4k | 64 | 1 | 64 | 2127 | 15.41 | / |
| 64 | QAT | 64 | 64k | 8 | 8 | 64 | 2139 | 30.63 | / |

`/` 表示原始基准未提供该项数据。

## 贡献与交流

💬 [提交 Issue](https://gitcode.com/cann/torchtitan-npu/issues) · 📖 [查看反馈指南](CONTRIBUTING.md#问题反馈与许可) · 💻 [贡献代码](CONTRIBUTING.md) · 🧪 [运行本地测试](docs/developer_guides/local_testing.md) · 📅 [参加 SIG 例会](https://meeting.osinfra.cn/cann?sig=sig-framework-adapter)

## 联系我们

本项目功能和文档正在持续更新和完善中，欢迎您关注最新版本。

- [问题反馈详细说明](CONTRIBUTING.md#问题反馈与许可)
- **加入交流群**：通过扫描下方微信二维码添加 TorchTitan-NPU 小助手微信，加入微信群与我们进一步交流。

<img src="docs/assets/torchtitan_npu_contact.png" alt="contact us" width="220">

## CANN 社区课程

📚 [CANN 基础课程](https://gitcode.com/cann/cann-learning-hub/tree/master/quick_start/cann_basics) · [大模型监督微调（SFT）](https://gitcode.com/cann/cann-learning-hub/tree/master/tutorials/sft_training_pipeline) · [强化学习（RL）](https://gitcode.com/cann/cann-learning-hub/tree/master/tutorials/rl_training_pipeline)

## 免责声明

### 致 TorchTitan-NPU 使用者

1. TorchTitan-NPU 提供的所有内容仅供您用于非商业目的。
2. 对于 TorchTitan-NPU 测试用例以及示例文件中所涉及的各模型和数据集，平台仅用于功能测试，华为不提供任何模型权重和数据集。如您使用这些数据进行训练，请您特别注意应遵守对应模型和数据集的 License，如您因使用这些模型和数据集而产生侵权纠纷，华为不承担任何责任。
3. 如您在使用 TorchTitan-NPU 过程中，发现任何问题（包括但不限于功能问题、合规问题），请在 GitCode 提交 issue，我们将及时审视并解决。

TorchTitan-NPU 功能依赖的 PyTorch 等第三方开源软件，均由第三方社区提供和维护，因第三方开源软件导致的问题的修复依赖相关社区的贡献和反馈。您应理解，TorchTitan-NPU 仓库不保证对第三方开源软件本身的问题进行修复，也不保证会测试、纠正所有第三方开源软件的漏洞和错误。

## License 声明

- TorchTitan-NPU 产品的使用许可证，具体请参见 [LICENSE](LICENSE)。
- TorchTitan-NPU 工具 docs 目录下的文档适用相应许可证，具体请参见根目录下的 LICENSE 文件。
