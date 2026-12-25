# Agent Note: DeepSeek-V4.1-Flash 多模态迁移的中间态

Status: proposed
Created: 2026-12-23
Last updated: 2026-12-25
Tracking: PR #1616

## Context

DeepSeek-V4.1-Flash 原先在 `torchtitan_npu/models/deepseek_v4_1/` 下有一整套 NPU
专属视觉实现：自定义 ViT/aligner、`token_types` 布局、caption/SFT dataloader、
StateDictAdapter 和 GraphTrainer 专用的 variable-patch attention。它和
TorchTitan 0.4.0 已有的多模态基础设施（`MultiModalCollator`、
`image_special_embeddings`、`image_vision_bank_indices_T`/`gather_vision_embeds`
等）重复，文本 backbone 之外的维护边界也不清晰。

PR #1616 的目标是复用 TorchTitan upstream 已有的多模态基础设施来承载 V4.1
视觉链路并保留完整文本 backbone，而不是在 NPU 侧维护一套平行实现。该迁移
一次涉及模型结构、数据、checkpoint、并行与 override，不能在一个 PR 中把所有
既有功能都等价带过来。本 Note 记录合入后的已知中间态及后续 PR 的退出条件，
避免把“已接入视觉路径”误读为“所有 V4.1 多模态功能已经验证完成”。

上游 TorchTitan 的草稿 PR
[#5789](https://github.com/pytorch/torchtitan/pull/5789)（2/n）也在分阶段加入
DeepSeek ViT、图像路由和多模态 FSDP 测试；它仍为 draft，且暂无图像数据 pipeline。
本仓保留自己已选定的 special-token 协议，只借鉴其中的多卡测试和 dummy-image
梯度处理思路，不把 draft PR 的全部接口当成本 PR 的合并前提。

## Proposal

本 PR 作为 `[1/n]` 中间态合入，范围限定为：

- canonical vision encoder/aligner 与 `vision/` 子包；
- `DeepSeekVisionProcessor`、`DeepSeekMultiModalTokenizer` 与 `MultiModalCollator`
  的 caption 路径；
- `image_special_embeddings`、`gather_vision_embeds` 与 image mask 的顶层接入；
- HF state-dict 映射和官方 2D patch weight round-trip；
- 与本次迁移直接相关的 dtype、LoRA 冻结、文档对齐和文档校验修复。

激活重计算由 `DeepSeekV41MultimodalModel.parallelize` 分配 region：decoder 仍由
`activation_remat.apply` 处理；vision tower 的 32 个 block 使用带
`vision_encoder.` 前缀的 `torch_remat.checkpoint` region name，避免与 decoder
的 `layers.N` 冲突。aligner 只有一个两层 MLP block，保留 FSDP 包装但不做
activation remat，避免同一 forward 中与紧邻的 vision tower 重复占用 region
name。该行为是本仓对 canonical 多 encoder remat 接口的过渡适配，后续上游若提供
encoder 级命名空间可再收敛。

以下能力明确留给后续 PR，不在本 PR 中恢复或验证，PR 描述中作为
TODO 跟踪：

- **Override 刷新**：全量复核后更新 override registry、文档和 recipe。
  `deepseek_v4_1.vision.asc_unmasked_sdpa`、`vision_language_dataloader.sft`
  已随旧实现删除；`common.rope.asc_half_rotation` 及旧 `HalfRotation`
  实现已删除，后续使用 canonical vision RoPE 重新实现；
- **SFT 特性刷新**：恢复官方 `encoding.py` 适配、SFT processor/collator、
  SFT dataloader 与 SFT recipes。当前注册的 SFT 配方尚未迁移完成，
  暂不可用；
- **GraphTrainer 多模态**：重新实现动态 patch 形状、符号化路径和
  GraphTrainer attention 接入；当前只保留文本 GraphTrainer 支持。

## Consequences

- 原生 DCP checkpoint 的视觉命名空间发生变化（`vision_encoder.blocks.*` →
  `vision_encoder.layers.*`、`aligner` 顶层化、`image_marker_embeddings.*` →
  `image_special_embeddings.weight`），**原生 DCP 视觉 state 不向后兼容**；
  HF checkpoint 通过 `DeepSeekV41VisionStateDictAdapter` 兼容。
- caption 路径恢复了模型 `compress_ratios` 对应的 per-document alignment；
  多模态 SFT、GraphTrainer 和旧 override 在后续 PR 完成前不可用。
- 多卡 FSDP2 验证使用真实 `dp_shard >= 2` 运行；单卡 loss/grad_norm 的
  数值结果不能替代多卡正确性验证。

## Validation

- A5（Ascend 950；CANN 9.3.0-beta.1，torch 2.15.0+cpu，torch_npu 2.15.0.dev20261105）：
  `dsv41_multimodal_muon_2p`（dp_shard=2 / ep=2，FullActivationRemat）完成 2 steps；
  step 1/2 loss `12.19690 → 12.34310`，grad_norm `10.7370 → 11.7238`。
- A5 两卡多模态 LoRA recipe 完成 2 steps 并通过 PEFT 导出（896 adapter tensors）。
- 950 单卡 `deepseek_v4_1_debugmodel` FullActivationRemat 2 steps 通过；
  单卡 step 1 loss `12.00963`、grad_norm `13.7908` 与此前一致。
- 核对官方 `deepseek-ai/DeepSeek-V4.1-Flash` checkpoint 的
  `vision.patch_embed.proj.weight` 为 `[1024, 588]` 的 2D Linear 权重（不是 4D
  Conv）。`to_hf` 与 `from_hf` 均保持官方 2D 布局；`hf_fixed` 2D checkpoint
  直接经 `initial_load_in_hf` 加载的 20-step after 数值与此前一致。

## Migration plan

1. 本 PR（`[1/n]`）：canonical vision/caption 路径、dtype/对齐/LoRA/数据与
   checkpoint 映射修复；附带本 Note。
2. 后续 PR：按下方“SFT capability recovery plan”恢复 SFT 数据链与其 recipes，
   补齐 SFT 覆盖。
3. 后续 PR：重新实现 vision RoPE override，并刷新 override registry 与文档。
4. 后续 PR：重新接入 GraphTrainer 多模态动态形状路径及对应文本/多模态测试。

## SFT capability recovery plan

SFT 是当前 `[1/n]` 有意保留的 `[2/n]` 缺口。目标不是恢复旧
`token_types`/`ImagePatchProcessor` 路径，而是在已合入的 canonical vision +
caption 路径上恢复**官方 encoding 模板 + 多轮图文对话 + assistant-only loss**
的多模态 SFT，并为后续 SFT recipes 恢复可达入口。当前占位入口见：

- `torchtitan_npu_recipes/tests/models/deepseek_v4_1.py`：
  `_vision_sft_dataloader_config`、`deepseek_v4_1_debugmodel_multimodal_sft`、
  `deepseek_v4_1_flash_40layers_16experts_multimodal_sft`、
  `deepseek_v4_1_flash_40layers_24experts_multimodal_sft`；
- `torchtitan_npu_recipes/models/deepseek_v4_1.py`：
  `deepseek_v4_1_flash_sft_4k_a3`、`deepseek_v4_1_flash_sft_4k_a5`；
- `torchtitan_npu_recipes/tests/ci/deepseek_v4_1.py`：
  `deepseek_v4_1_debugmodel_multimodal_sft`、
  `dsv41_multimodal_sft_reference_ep2_fsdp2`；
- `docs/feature_guides/deepseek_sft.md` 中的“暂不可用”说明。

这些入口目前统一抛 `_VISION_SFT_DEFERRED_MESSAGE`，保留注册是为了让调用方得到
明确错误而不是旧 import 的 `ModuleNotFoundError`。恢复时按以下顺序推进。

### 1. 恢复官方 encoding 适配器

- 以旧 `vision/language_encoder.py` 为参照恢复
  `DeepSeekV41VisionLanguageEncoder`；它只负责加载模型资产中的
  `encoding/encoding.py`（`encode_messages`、`IMAGE_PLACEHOLDER`），不包含视觉
  或数据布局逻辑。
- 保留 `thinking_mode`（`chat`/`thinking`）、`drop_thinking`、
  `add_default_bos_token`、`reasoning_effort` 四项行为；继续要求
  `encoding.py`、tokenizer 与权重来自同一发布资产，路径错误时给出可操作的
  `FileNotFoundError`。
- 新增/恢复纯 CPU 单测：fake encoding 模块下验证 chat/thinking 模板、tool call
  历史中 assistant span 的监督边界、BOS 只出现一次、`drop_thinking` 与
  `reasoning_effort` 透传。不要把这些单测绑定到真实模型资产。

### 2. 基于 canonical 组件重写 SFT processor

- 新建/恢复 SFT 专用 dataset 模块（旧 `vision/language_dataset.py` 的
  `DeepSeekV41VisionLanguageProcessor` 仅作为行为参照），继续支持
  LLaVA/ShareGPT、OpenAI-style messages、Alpaca instruction/output 三种输入
  形态；解析 `<image>`/`images` 占位符并保持多图顺序。
- 视觉预处理、图像网格规划和 token 展开必须调用当前 canonical
  `DeepSeekMultiModalTokenizer` / `DeepSeekVisionProcessor` 的 helper 语义
  （`patch_size`、`downsample_ratio`、`max_n_token`、`min_pixels`），
  不再引入旧的 `ImagePatchProcessor`、`build_image_token_layout`、
  `token_types` 或 `VisionBatch`。
- processor 的输出只使用 canonical 数据契约：
  `input_ids`、`labels`、`positions`、`padding_mask`、`pixel_values`、
  `grid_thw`（多图按 `MultiModalCollator` 的既有布局堆叠）；由模型按
  `image_special_embeddings` / `image_vision_bank_indices_T` 路由，不再产生旧的
  `image_grid`、`image_feature_indices`。
- 保持 SFT 的语义约束：**一个 microbatch 只包含一个 chat context**，
  `num_tokens_per_microbatch_per_dp_rank == max_context_length`；不做跨文档
  packing；assistant 文本及最终 EOS 计入 loss，system/user、图像占位符、
  视觉 newline 与结构 pad 一律 `IGNORE_INDEX`。对多图/文本-only 行使用同一
  loss mask 规则，避免 `<image>` 占位符被误监督。
- 沿用 `per_doc_alignment = compression_alignment(model.compress_ratios)` 做
  per-document 对齐，确保后续 compressor 组不跨文档；BOS 语义必须与官方
  encoding 模板一致（`add_default_bos_token` 与 tokenizer 的 `default_add_bos`
  / `hf_adds_bos` 不能重复加 BOS）。
- 与 caption 路径隔离：caption 的 `DeepSeekVisionProcessor` /
  `DeepSeekMMSamplePackingConfig` 行为不做 SFT 特化，SFT 行不能被 caption
  packer 打包。

### 3. 恢复 SFT dataloader、collator 与 override

- 恢复 SFT `GrainDataLoader.Config`：JSON/JSONL/Parquet 的随机访问/流式源、
  `SFTMapDatasetConfig`、`ImageRoot` 解析、`repeat` 流式 shard 的非空检查
  （沿用旧 `_VisionLanguageStreamConfig` 的有限 pass 校验），以及
  `train=`/`shuffle=`/`seed=` 参数。
- 复用 `MultiModalCollator` 能覆盖的 canonical 堆叠/位置逻辑；若其 batch
  contract 不能同时保留 SFT 的逐 token loss mask 与结构 `padding_mask`，则保留
  一个仅负责组 `TokenizedTrainingMicrobatch` 的薄 SFT collator，并加断言保证
  它产出的键与 `DeepSeekV41MultimodalModel.preprocess_inputs` 完全一致。
- 恢复 `torchtitan_npu/override/deepseek_v4_1/vision_language_dataloader.py` 的
  `sft` override：只替换 CPT 多模态 dataloader，保留 `per_doc_alignment`、
  `thinking_mode` 等显式参数；在 override registry / 文档中登记并补契约测试。
- 恢复 `_vision_sft_dataloader_config` 与 6 个唯一配方工厂 / 7 个注册入口
  （debug、16-expert A3、24-expert A5、flash SFT 4K A3/A5、CI reference），
  删除对应的 `NotImplementedError` guard，并把 `docs/feature_guides/deepseek_sft.md`
  的“暂不可用”警告改为真实启动示例（保留 `HF_ASSETS_PATH` / `DATASET_PATH`
  依赖和 `num_tokens_per_microbatch_per_dp_rank == max_context_length` 说明）。

### 4. 测试与验证闭环

- 移植旧 SFT 单测的行为到 canonical 契约（旧文件为参照，不直接照搬旧
  `token_types` 断言）：chat schema 归一化、tool call / tool result 图像顺序、
  empty historical assistant span、目标图像 grid、VQA assistant-only labels、
  shifted batch、streaming DP shard + resume、Parquet 空 shard、单 context
  budget、多图与纯文本样本。
- 恢复 override 单测（`vision_language_dataloader.sft` 只改 CPT 多模态 loader、
  不改文本 loader）与 `deepseek_sft_cpt_override` recipe 契约测试；新增一个
  2 卡（`dp_shard=2, ep=2`）`dsv41_multimodal_sft_reference_ep2_fsdp2` CI
  reference，至少跑通 2 steps 并检查 loss/梯度有限、特殊 token 不越界、
  无图 rank 的 dummy 路径有零梯度依赖。
- 保留并继续跑：`tests/unit_tests/models/deepseek_v4_1`、`tests/unit_tests/tooling`
  （PR test selection）、`ruff`、`pyrefly`、architecture boundary 与 compile
  pipeline；至少一个 2 卡 FSDP2 SFT 运行需要真实 `dp_shard >= 2`（不能用单卡
  数值替代）。

### 5. 退出条件与边界

- 删除 `_VISION_SFT_DEFERRED_MESSAGE` 及全部 SFT `NotImplementedError`；
  recipe registry 中所有 SFT 入口可调用、文档可执行。
- SFT 单步/两步 CPU UT + 2 卡 FSDP2 A5 验证通过；BOS/标签/图片占位符数量
  与既有多模态数据语义一致；`tests/unit_tests/models/deepseek_v4_1` 与
  `tests/unit_tests/tooling` 不回归。
- 不把 GraphTrainer 多模态、视频输入、多模态 CP 或旧 `token_types` /
  `ImagePatchProcessor` 一并拖入本阶段；它们仍按迁移计划后续独立推进。

## Acceptance criteria

- caption 文档在 `compress_ratios` 下的 pooling 边界不跨文档；
- `dp_shard >= 2` 的 FSDP2 多模态训练能完成前反向和 optimizer step，
  无 dtype mismatch，且无图 rank 的 vision/aligner/marker 参数可得到
  一致的零梯度依赖；
- LoRA 多模态 recipe 不向 `aligner.w2` 注入 adapter，且 PEFT 导出不因
  多模态参数失败；
- SFT、GraphTrainer 多模态和 override 刷新完成前，PR 描述和本 Note
  保持“中间态”标记，不宣称这些能力可用。
