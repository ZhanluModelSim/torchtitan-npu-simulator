# TorchTitan-NPU 集成测试指南

本目录遵循 TorchTitan 的 `tests/integration_tests` 架构，负责维护集成测试（Integration Tests）定义、执行入口、数值精度对齐校验以及集群 Nightly CI 调度规范。

根据运行环境与执行规模的不同，仓内集成测试分为两种核心形态：
1. **流水线典型用例冒烟测试（A3 4die环境）**：面向 PR 门禁与日常开发快速回归，在配备 1~4 卡（4-die）的开发机或流水线容器内运行，通过仓内集成的并行 Runner 执行典型短步数用例，支持 Deterministic 数值 Loss 精确逐值比对与核心算子冒烟；
2. **集群 Nightly 全量用例测试**：面向真实的 A3 / A5 物理多机集群（单机 8P / 双机 16P / 八机 64P），覆盖生产级完整规格、跨机分布式通信拓扑与真实权重资产，通过内网 Lite Actions 调度系统排队执行。

---

## 一、流水线典型用例冒烟测试（A3 4die环境）

### 1.1 运行入口与基本命令

#### 脚本入口

CI 流水线主要通过以下脚本一键拉起集成测试：

```bash
.ci/integration_test.sh
```

该脚本准备 CANN 和 Python 环境。当前 CI 镜像的 Triton-Ascend 使用 C++17 编译 launcher，
因此集成入口默认跳过依赖该 launcher 的 `qwen3_5_debugmodel_1rank` 和 `qwen3_5_packed_sft_cp2`。
验证修复后的编译器时，可清空排除列表并指定单个用例：

```bash
.ci/integration_test.sh --exclude '' --test_name qwen3_5_packed_sft_cp2
```

#### Python 原生 Runner 入口

在已准备对应依赖和编译器的开发环境中，可以直接调用 Python 模块：

```bash
python -m tests.integration_tests.run_tests \
  ./test_reports/integration \
  --test_suite models \
  --ngpu 4
```

本地依赖安装和 CANN 环境配置见[本地测试指南](../../docs/developer_guides/local_testing.md#准备环境)。Python 入口不会继承 CI 脚本的 Qwen 排除项。

`models` suite 通过 [DeepSeek-V4 配方](ci_recipes.py)和 [DeepSeek-V4.1 配方](../../torchtitan_npu_recipes/tests/ci/deepseek_v4_1.py)
运行已迁移的原生训练用例。Runner 使用 `--output-dir` 设置输出目录。当前 eager Trainer 不支持整模型编译，默认跳过两个 SMLA 编译用例。
`models` 和 `deepseek_v4_1` 中的 `dsv41_cp2_pypto` 在 A3 上使用 2 张 NPU、4 层 Flash 和逐文档 CP2，通过 `sparse_attn.pypto` 选择 BF16 PyPTO CSA，检查每个 rank 执行融合前向和反向并完成两步训练（`check_loss=False`）。A5 或无法加载 PyPTO 时跳过此用例。
可通过 `--test_name dsv4_smla_1rank_aot_eager` 或 `--test_name dsv4_smla_ep2_fsdp2` 单独验证。

> **参数说明**：
> - `./test_reports/integration`：**必填**测试输出目录，运行前必须确保为空；
> - `--test_suite`：指定要执行的测试套件（如 `models`、`deepseek_v4_checkpoint` 等）；
> - `--ngpu`：指定单次测试使用的总卡数；
> - `--test_name`：（可选）仅执行该套件内的单条特定用例；
> - `--no-parallel`：（可选）强制串行执行，默认会开启多用例并行。

#### 本地运行与基线校验

`models` 套件默认执行 golden 精度校验。三个 DeepSeek golden 用例各训练 30 步，要求 TensorBoard 中每一步的 `loss_metrics/global_avg_loss` 与[仓内基线](../assets/losses)完全相等，不设浮点容差。

即使固定随机种子，设备型号、CANN 或 `torch_npu` 版本不同也可能影响结果。运行前请参考 [CI 环境说明](../../.ci/README.md)，核对本地环境与 A3 集成测试作业 `PreSmoke_A3_part2` 的设备型号和软件版本。

**仅当本地环境无法与 CI 对齐时**，才建议使用 `--skip-golden-check` 验证训练流程。运行前仍需准备训练所需的设备和依赖。

```bash
python -m tests.integration_tests.run_tests ./test_reports/integration-no-golden-check \
  --test_suite models --ngpu 4 --skip-golden-check
```

该参数不改变用例筛选规则，仅跳过与基线的 loss 数值比对。Runner 仍会读取基线文件核对步号，检查是否有缺失或重复的步骤，以及 loss 是否有限。训练失败或续训比对失败仍会报错。报告结果时请注明未验证 golden 数值一致性。

---

### 1.2 冒烟测试全景矩阵（1~4 卡）

以下为已注册 Suite 的用途，不表示所有用例均已完成 0.4.0 迁移。实际执行还受 runner 的迁移门禁和硬件条件限制：
* **`models`**：DeepSeek-V4、DeepSeek-V4.1 多卡基础训练冒烟与 Loss 对齐校验；
* **`a5`** 在四张 Ascend 950 上运行四个 EP4/FSDP4 Flash 用例和一个 EP1/FSDP4 预量化回退用例。Flash 用例覆盖 V4 与 V4.1 的 BF16 与 block-FP8，其中 V4 用例使用 43 层模型，V4.1 用例使用 24 专家模型的前四层。V4 的 block-FP8 用例还启用 FP8 Lightning Indexer 和 MXFP8 KV Norm，V4.1 的 block-FP8 用例仅启用 `all_block_fp8`。各用例训练两步，并检查每步的全局平均 loss 是否为有限值。运行命令为 `.ci/integration_test.sh --test_suite a5`。
  - 单独验证回退：`.ci/integration_test.sh --test_suite a5 --ngpu 4 --test_name dsv4_prequantize_fallback_fsdp4`。该用例使用 [V4 debugmodel 配方](v4_optional_recipes.py)、仓内 C4 和 DeepSeek 分词器。另需人工核对日志：`.invalid.module` 与 `lm_head` 被跳过，`attention.wq_a` 分片 `[32, 256]` 触发一次高精度通信回退告警，`attention.wq_b` 仍满足 FP8 对齐。有限 loss 不证明数值等价。
* **`deepseek_cp`**：V4、V4.1 文本及 V4.1 多模态（`num_packing_bins=4` 打包）BF16 双卡逐文档 CP 冒烟，只覆盖连续切分，各跑两步；单独运行；
* **`deepseek_cp_overlap`**：四卡 V4 GraphTrainer 的 CP 重叠开关对照。运行命令与指标说明见 [CP Overlap 指南](../../docs/feature_guides/context_parallel.md#graphtrainer-cp-overlap)。
* **`torchft_last_words`**：单机四卡组成两个 FSDP2/EP2 的 TorchFT 副本，使用 DeepSeek-V4 小模型、MTP 和共享 checkpoint 目录。`dsv4_torchft_last_words_emergency_save_2x2` 在第 3 步开始前退出一个故障 rank，核对健康副本两个 rank 完成保存后正常退出，外部重启从第 2 步的临终 checkpoint 续训至第 6 步。`dsv4_torchft_last_words_numerical_2x2` 使用共同初态与逐 microbatch 输入，对比当前关闭和开启遗言时逐步的 loss、grad norm。要同时验证独立历史基线，需将 `LAST_WORDS_BASELINE_REPO` 指向 `71f3a5d47e0b004fc085a7ccb42d7479430f0e3e` 的完整干净源码。运行前安装 TorchFT 0.2.0，准备仓内 C4、DeepSeek tokenizer 测试资产及至少 96 GiB 可用磁盘。
* **`deepseek_v4_checkpoint`**：DeepSeek-V4 分布式断点续训两阶段比对；
* **`deepseek_v4_quantized`**：DeepSeek-V4 Block-FP8 量化（需 Ascend 950 芯片）；
* **`bert`** 使用本地生成的标准 Transformers 权重，在单卡运行两个 BERT-Base eager 用例。SQuAD v1 BF16 从 `BertModel` 启动，对比连续训练和断点恢复后第 2 步的 loss、梯度范数和模型权重。SQuAD v2 W8A8 从 `BertForQuestionAnswering` 启动，检查第 1 步的 FFN 权重更新以及可答题和不可答题的评分。两项均检查 TensorBoard 中的 loss、问题数、EM 和 F1，并纳入 `models`。运行 BERT 套件可使用 `python -m tests.integration_tests.run_tests ./test_reports/bert --test_suite bert --ngpu 1`。
* **`deepseek_v4_1`**：DeepSeek-V4.1 文本和图像 LoRA 训练与 PEFT 导出；同时纳入默认 `models` suite；
* **`deepseek_v4_1_checkpoint`**：单独运行 DeepSeek-V4.1 AdamW 断点续训验证，Muon 用例暂缓；
* **`deepseek_v4_1_quantized`**：DeepSeek-V4.1 Block-FP8 LoRA 专项验证，需支持的设备和运行时；
* **`deepseek_v4_1_golden`**：DeepSeek-V4.1 golden 用例，30 步参考 Loss 逐值比对；同时纳入默认 `models` suite；
* **`deepseek_v4_1_fused`**：DeepSeek-V4.1 多模态打包/融合与 Muon 冒烟，需 vision fixture，单独运行；
* **`deepseek_v4_1_engram_hf`**：DeepSeek-V4.1 四卡 Engram DCP/HF 导出加载与三步训练回环验证，见[Engram HF 专项验证](#engram-hf-专项验证)；
* **`ema`**：DeepSeek-V4 双卡 EP2/FSDP2 + EMA CPU Offload 冒烟，校验 DCP Checkpoint Metadata 完整包含 `ema.*`；单独运行（默认不在 `models` suite 中）。

本轮 Router / MoE 重构的 NPU golden 验收范围为 `TP=1 / CP=1 / PP=1`、两卡 `FSDP2 / EP2`。保留的 Gloo TP2 CPU 测试只验证通用布局与计数合同，不表示 NPU TP2 支持。当前 NPU runtime 对非 gather 维度分片的 DTensor 存在 gather backward 全局形状未局部化及输入形状缓存键遗漏问题；其修复与 NPU TP2 复现测试已拆出，本轮不包含该修复。

`deepseek_v4_1_reference_multimodal` 运行两卡 CPT / SFT 参考实现，使用 FullAC、Host Engram 和 virtual AdamW，并检查三步训练及 TensorBoard 步数；它也纳入默认 `models` suite。CPT 使用仓内 `cc12m_test`。只有同时设置 `DSV41_SFT_TOKENIZER_PATH` 和 `DSV41_SFT_FIXTURE_PATH` 才注册 SFT：前者指向配套的官方 `encoding.py` 与 tokenizer 目录，后者指向 JSON、JSONL 或 Parquet 数据。`deepseek_v4_1_debugmodel_multimodal_sft` 当前在入口显式抛 `NotImplementedError`，SFT 数据链将在后续 PR 迁移；需要 V4.1 图文 SFT 的用户请使用 [`0.3.0` 分支的 V4.1 图文 SFT 指南](https://gitcode.com/cann/torchtitan-npu/blob/0.3.0/examples/deepseek_v4_1/readme.md)；缺少任一变量时 SFT 不注册。运行包含 SFT 的 suite 示例：

```bash
DSV41_SFT_TOKENIZER_PATH=/path/to/tokenizer-view \
DSV41_SFT_FIXTURE_PATH=/path/to/sft_rows.jsonl \
python -m tests.integration_tests.run_tests ./test_reports/v41-reference-mm \
  --test_suite deepseek_v4_1_reference_multimodal --ngpu 2 --no-parallel
```

#### 核心用例清单矩阵

表格说明用例设计；迁移门禁会跳过部分多模态、Muon LoRA/CP 和原生 CPU-offload 用例。是否注册、是否被跳过与是否运行通过是不同状态，按 `run_tests.py` 的实际输出判断。

| Case 名称 | 对应模型 | 并行配置 | 卡数 (ngpu) | Check Loss | 核心校验点与说明 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`dsv4_golden_1rank`** | DeepSeek-V4 | 1 Rank 参考配置 | 1 | **是** | 严格 Deterministic 模式，精确逐值比对参考 Loss |
| **`dsv4_golden_ep2_fsdp2`** | DeepSeek-V4 | EP2 + FSDP2 | 2 | **是** | 分布式并行环境下的数值 Loss 精确比对 |
| **`dsv41_golden_2p_ep2_fsdp2`** | DeepSeek-V4.1 | Golden recipe、EP2 + FSDP2、30 steps | 2 | **是** | V4.1 text debug model，30 步参考 Loss 精确逐值比对 |
| **`dsv4_checkpoint_resume_ep2_fsdp2`** | DeepSeek-V4 | EP2 + FSDP2 + AdamW NovaSwap | 2 | **动态比对** | 两阶段连续训练 vs 断点恢复训练，逐步比对 Loss 与 Grad Norm |
| **`dsv4_muon_checkpoint_resume_ep2_fsdp2`** | DeepSeek-V4 | EP2 + FSDP2 + Muon / AdamW NovaSwap | 2 | **动态比对** | 参考 attention，开启 indexer 辅助损失，逐值比较恢复后的 Loss 与 Grad Norm |
| **`dsv4_lora_ep2_fsdp2`** | DeepSeek-V4 LoRA | EP2 + FSDP2，训练 LoRA A/B | 2 | 否 | 校验基座参数冻结、Adapter 权重更新及 PEFT 导出完整性 |
| **`dsv41_lora_engram_ep2_fsdp2`** | DeepSeek-V4.1 LoRA | EP2 + FSDP2、AdamW | 2 | 否 | 校验基座与 Engram 冻结、adapter 更新及 PEFT 导出 |
| **`dsv41_lora_multimodal_ep2_fsdp2`** | DeepSeek-V4.1 LoRA | EP2 + FSDP2、FullAC、`cc12m_test` 图像 caption | 2 | 否 | 校验实际 vision forward、vision/Engram/aligner 冻结、adapter 更新及 PEFT 导出（当前带 vision migration skip reason） |
| **`dsv4_muon_swap_ep2_fsdp2`** | DeepSeek-V4 | NPU 融合算子 + DistMuon NovaSwap | 2 | 否 | NPU 融合算子（RMSNorm/RoPE/SparseAttention）与 Swap 路径冒烟 |
| **`dsv4_anticipatory_recovery`** | DeepSeek-V4 | 1 Rank 原生 Checkpoint 回滚 | 1 | 否 | 一次性扰动训练 Loss，断言 Override 机制与完整恢复周期 |
| **`dsv4_smla_1rank_aot_eager`** | DeepSeek-V4 | 1 Rank，`aot_eager` 编译 | 1 | 否 | SMLA 算子图在单卡下的编译构图与前反向冒烟 |
| **`dsv4_smla_ep2_fsdp2`** | DeepSeek-V4 | EP2 + FSDP2，`aot_eager` | 2 | 否 | SMLA 算子在 EP+FSDP 分布式环境下的执行与 MoE Dispatcher 验证 |
| **`dsv4_smla_cp2_ep2_fsdp2`** | DeepSeek-V4 | CP2 + EP2 + FSDP2 | 4 | 否 | 混合并行（Context Parallel + Expert Parallel）算子冒烟 |
| **`dsv4_mtp_smla_cp2`** | DeepSeek-V4 MTP | CP2（连续切片） | 2 | 否 | 覆盖 MTP forward、chunked loss 及 backward 算子路径 |
| **`dsv4_ema_ep2_fsdp2`** | DeepSeek-V4 | Golden + EP2/FSDP2 + EMA CPU Offload | 2 | 否 | 校验 DCP Checkpoint Metadata 完整包含 `ema.*`（支持 EMA DCP 存/读，暂不含 0.4.0 EMA→HF 离线导出与 Engram+EMA） |

---

### 1.3 核心校验机制与调度原则

#### 1. 精度对齐判定原则

Python 配方通过模型默认实现和 `config.override.imports` 选择算子路径。Runner 默认启用 `check_loss`，需要精确比对的配方应设置 `config.debug.deterministic=True` 和固定随机种子。

**判定规则**：
1. 启用 `check_loss` 的用例（如 Golden 用例与 DSA 对齐用例），会自动比对 TensorBoard 中的标量 `loss_metrics/global_avg_loss`，**要求执行步骤集合和每一个浮点数值均严格相等（不允许浮点容差）**；
2. 设置 `check_loss=False` 的用例主要用于验证算子图在特定编译模式（如 `aot_eager`）或并行拓扑下的稳定性与执行路径，只要正常完成指定步数且主进程退出码为 0 即判定通过。

三个 DeepSeek-V4/V4.1 golden 用例使用 30 步原生 eager Loss 基线，固定随机种子为 42。

#### 2. 核心特色用例设计机制

* **DCP 动态断点续训比对 (`dsv4_checkpoint_resume_ep2_fsdp2`)**：
  采用**两阶段动态自校验**设计，严格验证在分布式 AdamW NovaSwap 场景下的 Checkpoint 保存与恢复一致性：
  - **阶段一（连续基准）**：固定 `seed=42` 开启确定性模式，连续训练 4 步，并在 step 2 保存完整 DCP Checkpoint；
  - **阶段二（续训恢复）**：新进程通过 `--resume-step=2` 加载 step 2 权重，继续训练第 3、4 步；
  - **断言比对**：比对两次运行在 TensorBoard 中的 `global_avg_loss` 与 `grad_norm`。第 3、4 步数值必须逐值精确相等，不舍入、不设容差。
  ```bash
  python -m tests.integration_tests.run_tests ./test_reports/lora-resume \
    --test_suite deepseek_v4_checkpoint \
    --test_name dsv4_checkpoint_resume_ep2_fsdp2 \
    --ngpu 2
  ```

* **Muon + AdamW NovaSwap 续训 (`dsv4_muon_checkpoint_resume_ep2_fsdp2`)**：
  复用上述 4-step、第 2 步保存及新进程恢复流程，使用参考 attention，默认开启 indexer 辅助损失
  （`coeff=1e-3`）。序列长度为 128，indexer Top-K 为 8，不冻结 indexer；恢复后的第 3、4 步
  loss 和 grad_norm 必须与连续训练逐值相等。此用例位于既有 `deepseek_v4_checkpoint` suite，
  沿用该 suite 的独立执行方式。
  ```bash
  python -m tests.integration_tests.run_tests ./test_reports/muon-resume \
    --test_suite deepseek_v4_checkpoint \
    --test_name dsv4_muon_checkpoint_resume_ep2_fsdp2 --ngpu 2 --no-parallel
  ```

* **LoRA 训练与 PEFT 导出 (`dsv4_lora_ep2_fsdp2`)**：
  在模型并行化后冻结 Base 基座权重，仅针对 LoRA A/B 结构训练 2 步：
  - 检查冻结层参数与 routing bias 保持不变；
  - 检查可训练 adapter 权重正常更新；
  - 训练结束后通过真实 Checkpointer 导出 PEFT 权重，自动断言导出文件的 key、shape、数值以及 rank/alpha 配置。

* **Block-FP8 和 MXFP8 量化场景 (`deepseek_v4_quantized`)**：
  需要在支持 Block-FP8 的 Ascend 950 芯片及对应 CANN 运行时下运行，依赖 `torchao==0.17.0` 与可选扩展包 `experiments/torchao-npu`：
  ```bash
  # 安装扩展包
  pip install ./experiments/torchao-npu

  # 执行量化测试
  python -m tests.integration_tests.run_tests ./test_reports/lora-fp8 \
    --test_suite deepseek_v4_quantized \
    --test_name dsv4_lora_block_fp8_ep2_fsdp2 \
    --ngpu 2
  ```

  同一套件的 `dsv4_deepep_mxfp8_ep2_fsdp2` 和 `dsv4_moonep_mxfp8_ep2_fsdp2` 检查两步 EP2 量化训练。
  `dsv4_moonep_all_mxfp8_ep2_fsdp2` 使用 MX 专家，`dsv4_moonep_mxfp8_weight_payload_ep2_fsdp2`
  额外检查远程副本的权重和 scale。需安装支持对应通信接口的 CANN，见 [MoonEP](../../docs/feature_guides/moonep.md)。

* **Engram HF 专项验证 (`deepseek_v4_1_engram_hf`)**：
  通过 `tests/integration_tests/engram_hf.py` Python recipe 与 `run_engram_hf.sh` 在四卡上验证 EP4/FSDP4 与 EP2×EFSDP2 两种 Engram 分片布局的原生 DCP / HF safetensors 导出、重载和三步训练对齐，详见[Engram HF 专项验证](#engram-hf-专项验证)。

#### 3. 4die 并发调度（`GPUPool`）、实际耗时汇总与通信端口防冲突

当执行包含多个用例的套件时，`run_tests` 默认复用 TorchTitan 的 `GPUPool` 机制并发执行测试，自动按卡号切分：
* **设备池管理**：若环境中预设了 `ASCEND_RT_VISIBLE_DEVICES`，仅在指定集合内切分卡；否则自动通过 `torch.npu.device_count()` 获取总卡数。用例按所需卡数由大到小排序提交调度；
* **超时与安全回收**：支持为用例配置超时时间，超时后会自动向训练进程组发送 `SIGTERM`（限时后 `SIGKILL`），杜绝孤儿 `torchrun` 残留占卡；
* **调度遥测与执行耗时汇总**：
  - 并行调度结束后，Runner 会打印两行调度遥测：池利用率（`[parallel] pool: window/utilization/busy histogram/allocations`）与用例重叠（`[parallel] overlap: sequential vs window、节省时长、并发度直方图`），直观展示任务打包和重叠效果；
  - 全部测试结束时，Runner 最终会输出 `[timing] per-case wall time` 汇总块（串行模式 `--no-parallel` 下同样输出）：逐用例列出用例名称、`ngpu` 和实际运行耗时，并统计所有用例总耗时。即便用例中途失败、超时或提前退出，也会在 `finally` 阶段忠实记录耗时。开发者在 CI 日志末尾一眼就能看出「每个 Case 到底跑了多久」，无需再手动核对日志头尾的时间戳；
* **同机多任务防踩踏重点**：
  > [!IMPORTANT]
  > 如果在同一台机器上手动同时启动多个独立的测试进程或分布式 run，必须为各个运行分配**互不重叠的通信端口范围**：
  > ```bash
  > export HCCL_NPU_SOCKET_PORT_RANGE="60000-60020"  # 任务 A
  > export HCCL_NPU_SOCKET_PORT_RANGE="60021-60040"  # 任务 B
  > ```
  > 否则节点间 HCCL 端口绑定冲突会导致初始化死锁或通信超时。

### 1.4 DeepSeek-V4.1 LoRA checkpoint 验证

当前 `deepseek_v4_1_checkpoint` 可运行 AdamW adapter-only 恢复用例。Muon 完整 DCP 和 adapter-only 用例等待 LoRA 迁移完成。
AdamW 使用固定基座与 adapter-only DCP；Muon adapter-only 保持公共 LoRA 配方的默认保存模式。
完整模型配置见 [A3/A5 示例入口](../../torchtitan_npu_recipes/README.md)。

#### AdamW adapter-only resume

连续训练 4 步，第 2 步保存 checkpoint。第二个进程通过 `--resume-step=2` 恢复，
比较恢复后的 adapter 和 optimizer 状态，以及第 3–4 步的 loss 和 grad_norm。

```bash
python -m tests.integration_tests.run_tests ./v41-adamw-resume \
  --test_suite deepseek_v4_1_checkpoint \
  --test_name dsv41_lora_adamw_resume_ep2_fsdp2 --ngpu 2 --no-parallel
```

#### Muon adapter-only resume（暂缓）

迁移期间，runner 会跳过此用例，显式指定 `--test_name` 也会跳过。以下是恢复执行后的验证目标。

`dsv41_lora_muon_adapter_only_resume_ep2_fsdp2` 保持公共 LoRA 配方的
`periodic_save_adapter_only=True`，使用固定基座、Muon、EP2/FSDP2 和确定性模式。
第一阶段连续训练 10 步并保存 step 5；第二阶段从 step 5 恢复到 step 10。
两阶段均使用 `training.steps=10`，保持学习率调度一致。
TensorBoard 中 steps 6–10 的原始 loss 和 grad_norm 必须逐值精确相等。
每个 rank 在恢复后、首次更新前检查 step 5 的全部 adapter 参数与 optimizer state，
并在 steps 6–10 每次更新后与连续训练快照做零容差比较，包括 Muon momentum。
恢复阶段只读基准快照，不覆盖连续训练的参数或状态证据；不更新 golden 文件。

---

## 二、分层训练用例（Lite Actions）

Lite Actions 的用例清单由 [`.github/ci/suites.json`](../../.github/ci/suites.json) 管理，
具体定义位于 [`training_cases/`](training_cases/)。当前提供 `a3`、`a5` 与 `nightly` 三套 suite；
`nightly` 继承 `a3` 和 `a5`，本阶段不新增额外用例。

| Suite | 当前内容 |
| --- | --- |
| `a3` | 3 个 A3 基础用例 |
| `a5` | 4 个 A5 单机用例 |
| `nightly` | 继承 `a3` 与 `a5`，共 7 个 |

### 2.1 当前用例

| 编号 / Case ID | 设备与拓扑 | 组合特性 |
| --- | --- | --- |
| a3_01 `dsv4_flash_a3_16p_cp2_ep8_eager` | A3，1 × 16P，CP2 / EP8 | DSV4 Flash 43 层、16 experts，Muon、eager BF16 |
| a3_03 `dsv41_flash_a3_8p_multimodal_cpt_eager` | A3，1 × 8P，EP8 | DSV4.1 Flash 40 层、16 experts，多模态 CPT、eager |
| a3_04 `dsv41_flash_a3_8p_multimodal_cpt_compile` | A3，1 × 8P，EP8 | 同上，模型 compile |
| a5_01 `dsv4_flash_a5_8p_cp2_ep8_eager` | A5，1 × 8P，CP2 / EP8 / DP shard4 | DSV4 Flash A5，Block-FP8、eager |
| a5_02 `dsv4_flash_a5_8p_cp1_ep8_compile` | A5，1 × 8P，CP1 / EP8 / DP shard8 | DSV4 Flash A5，Block-FP8、compile |
| a5_03 `dsv41_text_a5_8p_cp2_ep8_eager` | A5，1 × 8P，CP2 / EP8 / DP shard4 | DSV4.1 Flash 40 层、16 experts，文本 CPT、eager |
| a5_04 `dsv41_flash_a5_8p_cp1_ep8_compile` | A5，1 × 8P，CP1 / EP8 | DSV4.1 Flash 24 experts，多模态 CPT、compile |

`a3` 对应 A3 用例，`a5` 对应 A5 单机用例，`nightly` 汇总两者。
DSV4 配置保留 43 层、16 experts；DSV4.1 A3 配置保留 40 层、16 experts，A5 多模态用例使用 40 层、24 experts，A5 文本用例使用 40 层、16 experts。
a3_03、a3_04、a5_04 需要 CC12M 图文数据。
每项检查均要求训练退出码为 0、TensorBoard 的 `loss_metrics/global_avg_loss` 覆盖 10 个完整且不重复的 step。

训练参数统一由 [`training_cases/recipes.py`](training_cases/recipes.py) 中的 Python 工厂提供，
runner 通过 `MODULE=tests.integration_tests.training_cases.recipes` 与 `CONFIG=<test_id>` 选择配方，
不再依赖各启动脚本里的 `CLI_OVERRIDES` 环境变量。

### 2.2 资产与运行入口

先从仓库根目录查看清单，无需 NPU：

```bash
python -m tests.integration_tests.tools.lite_actions.entrypoint inspect --suite a3
python -m tests.integration_tests.tools.lite_actions.entrypoint inspect --suite a5
python -m tests.integration_tests.tools.lite_actions.entrypoint inspect --suite nightly
```

运行节点需要已安装与当前分支匹配的 TorchTitan、torch_npu、CANN 及配方所需扩展。
`required_env` 在启动前检查路径存在；站点资产（tokenizer、CANN 环境脚本等）由调度器/运行环境注入，用例不硬编码站点路径：

| 环境变量 | 使用范围 | 内容 |
| --- | --- | --- |
| `ASCEND_SET_ENV_PATH` | 全部 | CANN `set_env.sh` |
| `DSV4_HF_ASSETS_PATH` | a3_01、a5_01、a5_02 | DeepSeek-V4 tokenizer 资产目录（未设置时回退到 `HF_ASSETS_PATH`） |
| `DSV41_HF_ASSETS_PATH` | a3_03、a3_04、a5_03、a5_04 | DeepSeek-V4.1 tokenizer 资产目录（未设置时回退到 `HF_ASSETS_PATH`） |
| `HF_ASSETS_PATH` | 全部（可选回退） | 单用例手工运行时的通用 tokenizer 资产目录 |
| `DATASET_PATH` | a3_03、a3_04、a5_04 | CC12M 图文数据（未设置时使用仓内 `tests/assets/cc12m_test`） |

其余文本用例固定使用仓内 `tests/assets/c4_test`。单机 checkpoint 自动隔离到该用例的输出目录。

单机示例：

```bash
# 在已准备 NPU 环境的 shell 中设置资产路径（也可直接设置通用 HF_ASSETS_PATH）。
export ASCEND_SET_ENV_PATH="${CANN_ROOT}/set_env.sh"
export DSV4_HF_ASSETS_PATH="${DSV4_TOKENIZER_DIR}"
python -m tests.integration_tests.tools.lite_actions.entrypoint launch \
  --test-id dsv4_flash_a3_16p_cp2_ep8_eager --output-dir "${OUTPUT_DIR}"
```

`OUTPUT_DIR` 必须为空，并使用节点本地目录。
一次 `launch` 已顺序执行该用例的全部训练阶段；调度器不需要另行循环 `phases`。
单机 `launch` 内部完成 verify；跨机执行仍按 `launch`/`verify` 两阶段由调度器分别调用。

---
### 2.3 开发者实操：如何新增一个 Nightly 集成用例

向 Nightly CI 系统添加新用例非常简单，**只需在模型仓修改 Python 代码，无需改动调度机配置**。

#### 步骤一：找到用例定义文件

Lite Actions 用例统一存放于：
`tests/integration_tests/training_cases/`

`a3.py` 放 A3 用例，`a5.py` 放 A5 用例，`nightly.py` 放 Nightly 增量用例；
新增用例后需同步更新 [`.github/ci/suites.json`](../../.github/ci/suites.json) 的分层清单。

#### 步骤二：编写 `OverrideDefinitions`

每个用例都是一个 `OverrideDefinitions` 对象。核心字段说明如下：

| 字段名称 | 类型 | 说明 |
| :--- | :--- | :--- |
| **`test_name`** | `str` | 用例唯一标识（不可重复，用于 GitHub Matrix 调度命名与结果报告） |
| **`nnodes`** | `int` | 所需节点数（单机写 `1`，双机写 `2`） |
| **`ngpu`** | `int` | 单节点卡数（通常为 `8`） |
| **`override_args`** | `Sequence[Sequence[str]]` | 每阶段的原生启动参数，例如 `--resume-step=2`。默认执行一个无额外参数的阶段 |
| **`env_vars`** | `Mapping[str, str]` | 运行资源及 recipe 读取的环境变量，如 `MODULE`、`CONFIG` 和资源路径 |
| **`expected_steps`** | `Sequence[Sequence[int]]` | 各阶段预期的训练步骤序列 |

#### 步骤三：代码编写模板

训练参数应放在返回完整配置的 Python 工厂中，下面展示单机用例结构。
例如先在 `my_recipes.py` 定义工厂：

```python
from torchtitan_npu_recipes.tests.models.deepseek_v4 import deepseek_v4_flash_43layers_16experts_eager_bf16


def nightly_five_steps():
    config = deepseek_v4_flash_43layers_16experts_eager_bf16()
    config.training.steps = 5
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = "tb_phase_0"
    return config
```

用例从实际的 `tests.integration_tests` 导入 `OverrideDefinitions`：

```python
from tests.integration_tests import OverrideDefinitions


def build_test_list():
    return [
        OverrideDefinitions(
            test_name="dsv4_flash_a3_8p_my_feature",
            test_descr="V4 Flash eager five-step recipe",
            nnodes=1,
            ngpu=8,
            check_loss=False,
            train_script="scripts/run_train.sh",
            env_vars={"MODULE": "my_recipes", "CONFIG": "nightly_five_steps"},
            expected_steps=(tuple(range(1, 6)),),
        ),
    ]
```

执行前准备 CANN 和 HF 资源路径。将工厂与用例放入实际可导入的模块后，
可使用单机 `run_tests` 验证。单机与多机 Nightly runner 均通过 `--output-dir` 启动 Python 配方。
`inspect` 只检查用例元数据，实际训练需在对应 NPU 拓扑上验证。

#### 步骤四：本地静态语法与元数据解析自测（无需 NPU）

在提交代码前，在普通的 CPU 开发机环境下执行 `inspect` 子命令，验证用例语法与参数是否合法：

```bash
# 验证 8P suite 能够正确解析并包含你的新增用例
python3 -m tests.integration_tests.tools.lite_actions.entrypoint inspect --suite a3
```

输出将以 JSON 格式打印出所有用例的 `test_id`、`nnodes`、`ngpu`、`device` 及环境变量。确认你的 `test_name` 正确显示且无 Python 报错即可。

---

## 三、CI 门禁流程与调度安全准入

为了保证内网物理 NPU 集群的执行安全，防止恶意 PR 注入未经审查的代码，CI 调度实行**受控安全准入**机制：

### 3.1 组织仓 PR 自动 CI 触发

1. **自动触发**：所有面向 `torchtitan-npu/torchtitan-npu:master` 提交的 PR（含来自外部 Fork 仓库的 PR）会自动触发组织仓的 GitHub Actions 工作流；
2. **安全防护**：
   - 外部 Fork 的首次 PR 受 GitHub 官方的 Workflow 审批策略保护（需要 Maintainer 批准运行）；
   - 调度机根据 PR API 严格比对 PR 编号、目标分支以及精确的 Head Commit SHA，坚决拒绝过期或关联异常的 Run；
   - 调度机在拉取代码时，仅下载该特定 PR Head SHA 对应的代码，杜绝中间人篡改；
   - 执行机**完全不持有 GitHub Token**，仅内网调度机单点具有回写 Comment 权限。

### 3.2 手动调度（Maintainer 冒烟与调试）

维护者亦可通过 GitHub Actions 网页界面或 GitHub CLI 手动发起调度：

```bash
# 执行 A3 8P 全部用例（Muon + AdamW 独立 Matrix Case，资源不重叠即可并发）
gh workflow run a3_8p_lite_actions.yml -R torchtitan-npu/torchtitan-npu --ref master \
  -f 'test_cases=[{"suite":"a3_8p_tests"}]'

# 仅执行指定 16P 用例
gh workflow run a3_16p_lite_actions.yml -R torchtitan-npu/torchtitan-npu --ref master \
  -f 'test_cases=[{"test_id":"dsv4_flash_a3_16p_example"}]'
```

### 3.3 CI 矩阵并发与动态端口分配

在 GitHub Actions CI 流水线中，每个 Matrix Case 是独立的调度与执行单元：
* **并发调度**：Lite Actions 调度机会根据物理集群的空闲 NPU 资源池，将互不冲突的 Case 并发拉起执行（如单机 8P 各用例并发执行，或双机 16P 跨节点独立分配）。
* **动态端口防冲突**：当同机或跨机并发拉起多个任务时，调度机会为每个任务动态分配互不冲突的通信端口（通过注入环境变量 `LITE_CI_MASTER_PORT`、`LITE_CI_HCCL_IF_BASE_PORT`、`LITE_CI_HCCL_HOST_PORT_RANGE` 与 `LITE_CI_HCCL_NPU_PORT_RANGE`）。仓内的 `tools/lite_actions/runner.py` 会自动读取并映射这些变量，覆盖用例的默认端口。开发者编写用例时无需硬编码特殊端口，使用默认值即可。

### 3.4 硬件环境与调度故障排障

若任务长时间卡在排队状态、远端 NPU 报告 Quarantine 或出现 SSH 连接异常，属于物理集群调度机层面的环境状态问题，请参阅 Lite Actions 调度系统运维说明或联系集群管理员排查。

---

## Engram HF 专项验证

`deepseek_v4_1_engram_hf` 已迁移到 TorchTitan 0.4.0 Python recipe（`tests/integration_tests/engram_hf.py`、`tests/integration_tests/run_engram_hf.sh`），覆盖四卡 `ep4`（EP4/FSDP4）与 `ep2_efsdp2`（EP2×EFSDP2 联合分片）两种 Engram 布局：

- **默认路径（`ENGRAM_HF_BACKEND=host`，`ENGRAM_HF_EXPORT_DTYPE=bfloat16`）**：使用 `HostEngramTable` 与仓内 `tests/assets/deepseek_v3` tokenizer、`tests/assets/c4_test/data.json`，不依赖 `cann_ops_transformer`。每组布局执行 `source`（2 步训练并导出配对 `step-2-native` DCP 与 `step-2` HF safetensors）→ `native`（3 步）→ `hf`（3 步），校对导出 HF safetensors 的 dtype / 全局逻辑 shape / 数值、四卡重载后的 Engram 参数一致性，以及 `native` 与 `hf` 未截断 TensorBoard `loss_metrics/global_avg_loss`、`grad_norm` 的逐值等价。
- **可选 MXFP8 路径（`ENGRAM_HF_BACKEND=mxfp8`）**：启用 `torchtitan_npu.override.deepseek_v4_1.engram.host_offload_mxfp8` 并额外校验 `_quantized_storage` / `_quantized_scale` 缓存重建；需运行环境已安装 `cann_ops_transformer`。
- **可选 FP32 导出（`ENGRAM_HF_EXPORT_DTYPE=float32`）**：验证无精度截断的 FP32 模型权重导出与回环。

```bash
# 通过统一 runner 运行四卡 Engram HF 套件（默认 Host + bfloat16 导出）
python -m tests.integration_tests.run_tests ./test_reports/engram-hf \
  --test_suite deepseek_v4_1_engram_hf --ngpu 4 --no-parallel

# 或单独运行单组布局（ENGRAM_HF_JOINT_SHARDING=0 表示 ep4，1 表示 ep2_efsdp2）
ENGRAM_HF_JOINT_SHARDING=1 bash tests/integration_tests/run_engram_hf.sh \
  --output-dir ./test_reports/engram-hf-ep2-efsdp2

# 在安装 cann_ops_transformer 的环境中启用 MXFP8 缓存验证
ENGRAM_HF_BACKEND=mxfp8 python -m tests.integration_tests.run_tests ./test_reports/engram-hf-mxfp8 \
  --test_suite deepseek_v4_1_engram_hf --ngpu 4 --no-parallel
```

当前 Muon / AdamW NovaSwap 续训使用上文已迁移的 `deepseek_v4_checkpoint` suite。
