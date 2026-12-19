# TorchTitan-NPU 0.3.0 训练仿真迁移计划

Status: proposed（分阶段迁移中，尚未发布）\
Created: 2026-12-16\
Last updated: 2026-12-18\
Tracking: `feat/torchtitan-npu-0.3.0-migration`（迁移 PR 待建，起点为 [#55](https://github.com/ZhanluModelSim/torchtitan-npu-simulator/pull/55) 合入后版本）

建议先固定旧版对照，恢复全仓导入和 Qwen 冒烟，再分开验收 metadata、Indexer、优化器与 CP。以 V4 复原已有 CP，以 V4.1 和 Qwen 系列扩展 CP。**不新增模型**。原始 A5 任务跑通是中间里程碑，最终交付还需通过存量模型回归和平台预测核对。

## Context

### 一、迁移对象与版本

本仓依赖的 TorchTitan 已是 0.3.0。本次更新的是仓内 TorchTitan-NPU 源码、随仓 TorchAO-NPU 和仿真适配。2026-12-17 核对上游 Git 引用，只有 `refs/heads/0.3.0` 指向下表目标，没有同名或带 v 前缀的发布标签。固定该分支快照，不跟随主线。后续发布标签若有差异，先单独评估增量。

| 对照 | Git SHA | 相对共同祖先的变化 |
| --- | --- | --- |
| 共同祖先，2026-11-03 | `34f775485259f8f45ef00d936b5c809f40891680` | 两侧分叉约 43 天 |
| 本仓，2026-12-16 | `646940167150d03aa28e17bfa4ff3b2302515e9a` | 独有 519 次提交，355 个文件，+67,967 / −145 行 |
| [官方 0.3.0 快照](https://gitcode.com/cann/torchtitan-npu/commit/938033c7d15224f9b7058e90e3c7bf0e831fd8cf) | `938033c7d15224f9b7058e90e3c7bf0e831fd8cf` | 独有 140 次提交，644 个文件，+75,146 / −12,692 行 |

### 二、变更集中在仿真所依赖的原生实现

两侧修改路径重叠 19 个。本地 `experiments/simulator/` 改动 250 个文件，上游未动该目录。本地 `torchtitan_npu/` 改动 77 个文件，其中 63 个路径仅本地修改。直接覆盖会丢失本地扩展。

上游 `torchtitan_npu/` 改动 199 个文件，涉及 V4/V4.1 模型 35 个、override 29 个、patches 20 个。随仓 `experiments/torchao-npu/torchao_npu/` 另有 25 个文件变化。即使仿真文件自动合并，导入、方法绑定和图语义仍需逐项验证。

### 三、直接冲突有限，处理方式可预先确定

固定两端用 `git merge-tree --write-tree` 预演得到 9 个冲突文件，其中 4 个属于生产 Python 代码。正式合并前应按实际两端重算。

| 冲突路径 | 推荐保留与验证的内容 |
| --- | --- |
| `AGENTS.md` | 合并两侧适用规则，保留仿真仓协作边界 |
| `docs/user-guides/installation.md`、`requirements.txt` | 对齐上游安装顺序，保留 A5 已验证来源。版本一致的包仍核对 `--find-links` 与 `--extra-index-url` 的解析范围及实际制品 |
| `pyproject.toml` | 接收上游构建变化，保持仿真 sidecar 隔离，检查两个 wheel 的文件清单和源码外导入 |
| `tests/unit_tests/patches/torchtitan/experiments/graph_trainer/test_chunked_loss.py` | 按新版接口保留双方断言，单独运行该测试 |
| `torchtitan_npu/models/deepseek_v4/__init__.py` | 保留本地 geometry.json 入口，逐字段核对同名预设的默认几何和覆盖优先级 |
| `torchtitan_npu/ops/ascendc/mhc.py`、`torchtitan_npu/override/deepseek_v4_1/mhc.py` | 对齐 premix 前反向、Meta 与回退路径，检查 batch 大于 1 的形状及融合算子重复计费 |
| `torchtitan_npu/override/common/token_dispatcher.py` | 保留 Omni 依赖的 `_permute_input`，核对新版 `_dispatch_activation_exchange`、`_reroute_activation`、`_combine_activation_exchange` 的调用次序与通信次数 |

### 四、CP 会在单卡配置下阻塞导入

上游删除 V4 的 `cp_attention.py`、`cp_compressor.py`、`packing.py`。本地 `compat/deepseek_v4.py` 在导入时引用 `CarryExchange`，CP=1 也可能提前失败。`compat/cp_exchange.py` 对 `chunk_plan`、`to_slab`、`_ring_split` 的旧假设需逐项清理。

新实现应从 `cp_layout.py` 的 DocumentRanges、DocChunk、DocZigZag 提取本 rank 的文档区间，沿 `distributed.cp_exchange.bounded_all_to_all` 记录交换。只修导入会遗漏不等长分片、零长度收发、压缩块跨界及反向交换。V4 已有 CP 样例可作对照，V4.1 当前显式拒绝的路径需独立开发。

### 五、metadata 变化会改变图依赖与内存

V4 和 V4.1 旧 override 下的 `metadata.py` 已删除。`compat/cann_metadata.py` 依赖的模块级 `build_aicpu_metadata`、`build_indexer_metadata` 需重新映射到新后端选择和类方法，包括 `AscV41Metadata.build_aicpu_metadata`。从 `preprocess_inputs` 追到真实消费者，区分主机侧准备、设备张量和重算复用。

Meta 模式保留不透明 int32 张量、真实 shape、读写依赖与生命周期。LightningIndexer 前向涉及 [1024] 与 [2048] 两种规格，反向单独核对。相差的 4,096 字节仅为单次完整读取的字节差，不能由此修改 top-k 或直接推导耗时。

### 六、Indexer 与辅助损失必须一起迁移

V4.1 的兼容层及 runner 依赖旧 Selector 和 `num_global_queries`。新版需沿 Indexer、InnerIndexer、IndexerMode 跟踪共享、重选和 teacher 路径，检查 IndexerLoss 与 AuxLoss 的 `set_step_denominator`。按有效 token、DP 与梯度累积核对归一化，在梯度预热和正式捕获前分别初始化，正常退出和异常退出都清理状态。只看到前向索引输出无法证明辅助梯度已入图。

### 七、Engram、量化和卸载存在静默偏差风险

Host Engram 从 `_pending_sparse_grad` 改为 `_pending_grad_blocks`、`_has_pending_sparse_grad` 和 `consume_pending_grad_blocks`。即使配置为 AdamW，仍要核对分块 SparseAdam。重复索引、多微批累积、裁剪、更新及清空均会影响图与主机内存。分别验证 EP=1 的 H2D 和 EP>1 的 A2A。

保持现有 `all_mxfp8` 配方，核对权重 FQN、scale、dtype、转换器顺序和融合边界。保留 Muon 已支持的 TP=CP=PP=1 范围、FSDP 通信视图及激活和优化器卸载的独立开关。新版可选配方、FP8 通信、PP>1 均不随本次迁移默认开放。

### 八、影响沿图事实向下游传递

训练仓负责原生适配、捕获、通信、等待依赖及静态内存。平台消费可见的 FSDP 图并组织 L1/L2，不展开隐藏准备图。算子仓核对新签名、参数顺序、特征、预测键与公式。只有现有表达不足时才单独评审跨仓接口。Portal 仅核对配置预检与整任务执行，推理仓仅在共用镜像或依赖变化时做隔离回归。

同名算子若 shape、dtype、重算次数或通信组改变，预测也可能改变。新增 miss/fail 会让部分节点以零耗时继续，必须先核实覆盖再解读总时延。启动墙钟、预测设备耗时、静态内存分别比较。

### 九、风险判断和投入

按 10 分最高的主观评估，文本冲突约 3 分，适配工作约 7 分，结果正确性约 8 分。初估需人工处理 20–40 个生产文件、15–30 个测试文件，约 2,000–5,000 行。V4.1 CP=1 首次闭环约 3–6 人日，原有能力对齐约 10–20 人日，前者包含在后者内。以上根据静态差异估算，新增 V4.1 和 Qwen CP、真机验证和跨仓公式改造另估。完成下表 M2、M5 后分别重估。

## Proposal

### 路线与顺序

在任务分支保留本地历史，冻结对照后以官方固定提交做三方合并。冲突解决、兼容适配、各模型能力分别提交。整树覆盖会丢失本地模型，逐个摘取上游提交容易漏掉原生依赖。若合并预演发现新增注册项，在同一阶段限制仿真入口，禁止新增模型、别名和预设。以起点的注册表、可解析配置及[能力矩阵](../../../../experiments/simulator/docs/capability-matrix.md)联合确定范围。

优先级表示阻塞范围，所有阶段均需验收。先做能快速定位共性故障的低成本检查，再做需要多 rank 对账的能力。每阶段勾选前补充对应提交、测试选择和证据链接，原始图、日志与报告留在仓外。

| 进度 | 优先级 / 难度 | 前置 | 工作与退出条件 |
| --- | --- | --- | --- |
| [x] M0 | P0 / 低 | 无 | 冻结下述环境和任务，导出模型集合、旧图摘要、静态内存与预测覆盖。旧版失败和预期拒绝单列，确保旧组合可复跑 |
| [x] M1 | P0 / 中 | M0 | 三方合并，处理九处冲突和失效导入。普通安装后源码外加载主包及 sidecar，测试收集通过，模型集合差集为空，Qwen3 单 rank 前反向通过 |
| [x] M2 | P0 / 高 | M1 | 先验证 V4、V4.1 metadata，再接 Indexer、辅助损失与 mHC。两族 CP=1 小配置完成预热、前反向和全重算，连续两次任务及异常后重试无状态泄漏 |
| [x] M3 | P0 / 高 | M2 | 接通 Host Engram、量化、优化器。原始 A5 配置完成一次平台闭环，图、更新、内存及覆盖差异逐项解释 |
| [x] M4 | P1 / 中 | M1，可与 M2–M3 并行 | 恢复 Qwen 两族与其他存量模型的已支持配置和拒绝边界，验证 dispatcher、卸载和 Muon。依赖 M3 的组合在其完成后复验 |
| [x] M5 | P1 / 高 | M2、M3 | 先恢复 V4 已有 CP，再做 V4.1 CP=2。各自通过下述分片、交换、metadata、Indexer 和重算检查 |
| [x] M6 | P1 / 高 | M4、M5 | Qwen3、Qwen3.5 分别建立 CP=2 正向用例。若原生路径缺失，记录需补的算法和验证依据，保持未完成，禁止以拒绝测试替代 |
| [ ] M7 | P0 发布门槛 / 中 | M0–M6 | 精确候选组合全量回归、平台逐图核对、旧版回退演练。更新当前态文档和能力矩阵，按组件到平台顺序通过 PR 交付 |

### 阶段验收与未决问题

- M0 以训练仓 `9086f623`、平台 `4623d807`、算子仓 `4d96b593` 形成开发对照。在仓外保留镜像标识、依赖、wheel 及哈希、输入、硬件快照和图摘要。正式组合由平台维护。
- M1 在 `9a6dfdc4` 合入官方固定快照，`8c705675` 恢复官方 mHC 实现。主包和 sidecar 分别构建并在源码外导入。用 `PRESET_FACTORIES` 对比名称和工厂路径，45 项一致。收集训练测试并运行 `test_qwen3_capture.py`，其余 Qwen 路径由 M4 验收。
- M2 在 `947e9e31` 接入新版训练路径。在原生 `preprocess_inputs` 中保留 CPU 文档规划，按厂商 schema 生成 Meta 缓冲区。按有效 token 初始化辅助损失，隔离优化器类级 step 包装。通过 `test_metadata.py`、`test_dsv4_capture.py` 和 `test_deepseek_v4_1_capture.py` 的 CP=1 专项验证。两族均验证了中止捕获后连续重试。V4.1 独立运行与 Qwen3、V4、V4.1 顺序运行的分阶段算子计数一致，MoE 负载均衡每层仅执行一次。
- M3 在 `84dd4f46` 恢复 MX 子类实际调用与 code/scale 保存值。上游 [预量化输入支持](https://gitcode.com/cann/torchtitan-npu/commit/e69c0a20f7dbd8523ca7509c6fb1cb17f4e2fd1d) 将训练矩阵乘改为张量子类分发。普通 dispatch 观察者只能看到外层 ATen 调用。独立核对新旧 MM、BMM 和分组矩阵乘的厂商接口调用，每项均为前向一次、反向两次。[WKV 量化](https://gitcode.com/cann/torchtitan-npu/commit/384ad753dcc8f35cf245b81a832c5fc1ebb908ec) 使两个 Engram 投影计入量化矩阵乘，反向峰值应计入实际保留的量化数据和 scale。
- M3 对照使用平台 `f153ffe` 与算子仓 `d506f1f`。原始 A5 任务的 token 倒数和分组偏移量转换均已建模。Host Engram 按请求数估计，两个表各有三个 32,768 行的 SparseAdam 分块。其主机更新仍是零耗时占位，保留依赖和覆盖不完整标记。CPU 对照验证原生重复行合并与分块更新，Meta 不推断实际重复率或远端副本的主机工作。
- M4 在 `c8aa24a2` 对 Kimi K3 的现有专家层显式选择 MXFP8，复用原生转换器，保留 SiTU 与原生模型名。Qwen3、Qwen3.5、Kimi、Omni、GLM、Multi-Head-MoE、Sys2Mot、system3、Muon 和卸载分别回归。Omni 参考以 `test_omni_reference_parity.py` 指定的文件哈希为准。未扩大模型及预设清单。跨模型全量发布验证仍归 M7。
- M5 直接复用原生 `context_parallel.py` 和文档布局，不修改框架模型算法。观察器在并行化前安装，预处理后用原生 permutation 绑定窗口、压缩输入和 ratio-4 carry 的全组 A2A 事实；不可变矩阵及行和按排列和边界缓存，每次重新绑定排列都使用独立缓存状态。V4 的 CP=2、EP/TP 组合与 V4.1 的 CP=2、EP=2、非零 rank、full AC 均通过；前向、重算、反向和异常恢复均有回归。最终原命令的完整三文件 46 项回归及 35 项原生 CP 对照（含真实 Gloo 用例）通过，覆盖跨压缩块、空分片、非对称窗口、动态排列、cp=1／cp=2 的 token 和因果范围，以及 cmp_k、idx_k 的重算聚合与指定反向依赖。
- M5 复核将观察器辅助张量操作隔离到 `host_only_work()`，并把窗口事实作用域收敛到原生交换。V4 smoke CP=2 与 V4.1 debug CP=2、EP=2 分别删除 52 和 160 个观察器节点，得到 5,508 和 53,016 个节点；原生模型、集合通信及反向仍在捕获路径内。固定平台 `f153ffe` 的三项复测中，通信节点签名、通信字节、静态峰值和预测时延均与修正前一致。V4 CP=2 的成功预测由 2,523 变为 2,515，只减少观察器的 4 次 `zeros` 和 4 次 `copy_`，miss=0、fail=0，时延保持 12,245.707016 µs/步；V4.1 CP=2 保持 22,933 个成功预测、miss=0、fail=0、64,834.277564 µs/步，保留 Host Engram 的 2 个既有占位。原始 CP=1 A5 任务保持 2.668987 秒/步、miss=0、fail=0。Qwen CP 仍归 M6。
- M6 完成 Qwen3、Qwen3.5 contiguous CP=2 仿真验收。Qwen3 新增 dense 生产接线，保留全局 VarlenMetadata、K/V 聚合和 Q／输出头交换。Qwen3.5 复用原生 asc_cp 和 GDN CP，保留 reset AllGather 到文档边界的依赖，CPU offsets 构造和切片在设备图外完成。
- 四卡 rank 3 的 CP×FSDP 和 CP×DP Replicate 分别核对通信组和载荷。Qwen3.5 debug、full AC 下，CP 域的 62 次通信包含 48 次 AllToAll、8 次 K/V AllGather、4 次 ReduceScatter 和 2 次 bool reset AllGather。Qwen3 和 Qwen3.5 分别保留 16 和 14 个既有 miss，fail 均为 0。DTensor 仅计传输。两条双卡 ST 已注册，真实 NPU 训练和性能校准仍未验证。
- M7 已完成候选全量回归、平台逐图核对和 M0 回退演练：sidecar 1003 项、生产 UT 含 Gemma 2699 项、OPM 6987 项、平台适用 unit/integration 3453 项均通过。GLM 的 BNSD Meta 注册改为随 PatchScope 释放，TorchAO wrapper 路径恢复独立 w1/w3/w2 量化 GMM，普通张量仍走原融合路径。M5 与 Qwen 平台结果保持，原始量化 A5 因该功能修正改变工作负载，不直接比较旧时延。完整 pre-commit 已通过，包括 Pyrefly 的 0 errors；模型 Config 所有者与旧关键字兼容性也已复核。草稿 PR 为训练仓 #58、算子仓 #128、平台仓 #141。M7 尚未勾选，最终合入提交复验和真实 NPU ST 待完成。

### 对照环境与任务

- 沿用 A5 950DT 已验证的 CANN 9.3.0-beta.2 950 镜像构建 `20261124_173419121`，记录实际 digest。Python 3.12、PyTorch 2.14.0+cpu、torch_npu release 2.14、TorchTitan 0.3.0、TorchAO 0.17、Triton-Ascend 3.2.1。固定实际 wheel 与哈希，独立验证依赖变化，避免同步切换 CANN。
- 原始对照使用 `A5_atlas_950_superpod_1024`、`deepseek_v4_1_flash_text`、logical rank 0、world 512、EP 64、DP replicate 2、PP=CP=1、序列 4096、float32、开启量化、full 重算、MTP 0、AdamW。记录解析后的所有并行度和模型几何。单 logical rank 捕获不等价于 512 卡实跑。
- V4 为算子建模基线，V4.1 为原始业务任务，Qwen 为独立对照。三组数据分开统计。固定平台和算子仓 SHA、硬件参数、修正配置及输入来源，分别冷启动，隔离预测缓存。重复运行时记录导入、建模与切分、converter、预热、捕获及预测各段耗时。

### 模型验收矩阵

CP=2 是建议的首个正向目标。先用最小合法配置独立验证，再叠加已有并行或重算组合。每项按真实模型结构验收，普通 attention 无需引入 DeepSeek Indexer。测试入口均相对[训练测试目录](../../../../experiments/simulator/tests/)。

| 模型 | 必须保留 | 迁移后新增验证与测试入口 |
| --- | --- | --- |
| DeepSeek-V4 | CP=1、MTP 0/1、已有 CP=2 与 EP 组合 | `test_dsv4_capture.py` 复跑 world 4、CP 2 和 world 8、CP 2、EP 2，序列 256。结合 `capture/test_cp_exchange_facts.py` 核对新布局与压缩边界 |
| DeepSeek-V4.1 | 原始 A5 任务、Engram、mHC、MXFP8、辅助损失 | `test_deepseek_v4_1_capture.py`、`test_metadata.py` 增加 CP=2 小配置，核对局部有效 token、索引范围、共享和重选梯度，再叠加 EP |
| Qwen3-32B | TND 融合 attention 及梯度、FSDP/HSDP、TP/SP、重算、双卸载、CPU 数值参考 | 当前拒绝 CP/EP。先以 EP=1 接入 CP=2，验证序列边界、因果可见区间与 KV 交换。沿用 `test_qwen3_{capture,parallel,numerics,offload}.py`，保留 EP 拒绝 |
| Qwen3.5 | 现有文本路径、MoE、GDN、FlexAttention、vision detach，无 MTP | 当前 CP 和量化未接入。扩展 `test_qwen3_5_capture.py`，分别验证 CP=2 的 GDN 跨分片状态、attention 掩码及反向依赖，保持量化边界 |
| 其他存量配置 | Kimi K3/K3.1、Omni100T v3 Tiny/DSA、Omni20T Tiny、Multi-Head-MoE 与 HP、Sys2Mot、system3 等 | 按注册清单逐项回放捕获和既有专项测试，包括 GLM5 Next 相关用例。重点检查共享分发、路由、稀疏注意力与自定义语义，测试文件存在不自动扩大注册范围 |

### 如何判定通过

1. **分片守恒**。逐 logical rank 捕获同一 CP 组，拼回文档区间，扣除显式 padding 后无漏算和重算。覆盖不等长文档、空分片与跨压缩块边界。逐对核对发送和接收元素数、dtype、有序 ranks、owner 及等待依赖，检查 cmp_k、idx_k 的聚合和反向路径。
2. **图与梯度**。对照 CP=1 小样本的有效 token、因果范围和索引归属。检查 metadata 生产者到消费者、前反向及重算的次数，确认融合与回退互斥。能执行 CPU 参考时比较数值并记录容差来源。仅有 Meta 时明确标为结构验证，缺少原生依据的通信或梯度不得虚构。
3. **优化器与内存**。逐项对照稀疏块消费次数、参数更新、scale、梯度、优化器状态和临时缓冲。对已支持模型覆盖两种卸载开关的四种组合，核对主机与设备归属、传输等待和 FSDP 可见通信。静态内存单独报告。
4. **性能与覆盖**。按图和原始算子身份比较参数、FQN、次数、通信字节、预测工作量和关键路径。原有任务不得新增未解释的 miss/fail，新增路径的关键计算与通信需有预测或经核实的零成本依据。分别列出旧有缺口、真实算法变化与适配错误，禁止用总耗时接近抵消漏算或重复计费。
5. **边界与发布**。对比迁移前后模型和预设清单，差集应为空。仅已验收的 CP 组合从拒绝转为支持，其他非法组合仍需明确报错。记录精确制品组合和实际导入位置，平台按候选版本重跑，最终提交组合再验一次。

## Consequences

迁移后原生代码决定模型与并行语义，仿真层负责在无设备执行时保留可验证的图事实。新 CP 能力增加了多 rank 测试和状态隔离成本。Meta 无法证明真实设备数值、HCCL 时延、收敛或动态显存峰值，相关结论需要独立 A5 实测。

若模型集合变化、关键通信缺失、辅助梯度丢失或预测覆盖倒退，暂停对应阶段，使用 M0 固定制品和配置复跑定位。候选组合独立保存，回退时整体恢复旧组件及缓存命名空间。当前集成分支继续使用已验证组合。迁移通过后将生效规则写回当前态文档，按仓库约定归档或移除本提案。
