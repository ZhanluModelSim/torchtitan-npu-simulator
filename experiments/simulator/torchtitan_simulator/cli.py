# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit simulator entry point with a separate build-only diagnostic."""

import argparse
import json

from torchtitan_simulator.config import SimulationConfig, build_meta_model, prepare_config


def main(argv=None):
    from torchtitan_simulator.model_overrides import add_cli_arguments, take_cli_overrides

    parser = argparse.ArgumentParser(description=__doc__)
    add_cli_arguments(parser)
    parser.add_argument("--config", default="deepseek_v4_smoketest")
    parser.add_argument("--optimizer.name", dest="optimizer_name", choices=["AdamW", "Muon"])
    parser.add_argument("--optimizer.muon-ns-steps", dest="muon_ns_steps", type=int)
    parser.add_argument("--optimizer.muon-bucket-count", dest="muon_bucket_count", type=int)
    parser.add_argument("--simulation.world-size", dest="world_size", type=int, default=1)
    parser.add_argument("--simulation.logical-rank", dest="logical_rank", type=int, default=0)
    parser.add_argument(
        "--simulation.target-npu-device-type", dest="target_npu_device_type", choices=["non_a5", "a5"], default="a5"
    )
    for option, destination, choices, default in (
        ("dtype", "training_dtype", ["float32", "bfloat16"], None),
        ("mixed-precision-param", "mixed_precision_param", ["float32", "bfloat16"], None),
        ("mixed-precision-reduce", "mixed_precision_reduce", ["bfloat16", "float32"], "bfloat16"),
    ):
        parser.add_argument(f"--training.{option}", dest=destination, choices=choices, default=default)
    parser.add_argument("--training.seq-len", dest="seq_len", type=int, default=128)
    parser.add_argument("--training.num-mtp-modules", dest="num_mtp_modules", type=int, default=0)
    parser.add_argument("--training.local-batch-size", dest="local_batch_size", type=int)
    parser.add_argument("--training.global-batch-size", dest="global_batch_size", type=int)
    parser.add_argument(
        "--extension.quantization.enable-quantized-training", dest="enable_quantized_training", action="store_true"
    )
    parser.add_argument(
        "--extension.quantization.recipe", dest="quantization_recipe", choices=["all_mxfp8"], default="all_mxfp8"
    )
    parser.add_argument("--simulation.selective-ac-save-ops", dest="selective_ac_save_ops", nargs="+")
    parser.add_argument(
        "--simulation.memory-parameter-storage-dtype", dest="memory_parameter_storage_dtype", default=""
    )
    parser.add_argument(
        "--simulation.memory-offload-ac-saved-tensors", dest="memory_offload_ac_saved_tensors", action="store_true"
    )
    parser.add_argument(
        "--simulation.memory-offload-optimizer-states", dest="memory_offload_optimizer_states", action="store_true"
    )
    parser.add_argument("--simulation.memory-offload-params", dest="memory_offload_params", action="store_true")
    parser.add_argument(
        "--simulation.memory-offload-params-scope",
        dest="memory_offload_params_scope",
        default="all",
        help="FSDP group fraction that streams parameters/gradients: 'all' or a float in (0, 1]",
    )
    parser.add_argument(
        "--simulation.omni-engram-residency",
        dest="omni_engram_residency",
        choices=["host", "npu"],
        help="Place Omni DSA row shards on the host or device, keeping sparse routing",
    )
    parser.add_argument(
        "--simulation.enable-omni-engram-prefetch",
        dest="enable_omni_engram_prefetch",
        action="store_true",
        help="Launch Omni sharded lookup on a separate stream before same-layer attention",
    )
    parser.add_argument(
        "--simulation.omni-absorb-router-scores",
        dest="omni_absorb_router_scores",
        action="store_true",
        help="Dispatch Omni DSA EP router scores and apply them before the expert down projection",
    )
    parser.add_argument(
        "--simulation.enable-omni-fusion",
        dest="enable_omni_fusion",
        action="store_true",
        help="Capture Omni100T DSA norm, rotary, causal attention, MoE, SwiGLU, streams and fast weights",
    )
    parser.add_argument(
        "--simulation.enable-bsa-fusion",
        dest="enable_bsa_fusion",
        action="store_true",
        help="Opt-in the multi_head_moe BSA virtual fusion; the default runs the reference eager operators",
    )
    parser.add_argument(
        "--simulation.enable-block-diffusion-fusion",
        dest="enable_block_diffusion_fusion",
        action="store_true",
        help="Opt-in the block_diffusion retrieval/linear-scan fused boundaries; "
        "the default runs the tiled eager operators",
    )
    parser.add_argument(
        "--simulation.kimi-k31-short-sparse",
        dest="kimi_k31_short_sparse",
        action="store_true",
        help="Capture Kimi K3.1 short causal sequences with native absorbed SFA",
    )
    parser.add_argument(
        "--activation-checkpoint.mode",
        dest="activation_checkpoint_mode",
        choices=["none", "full", "selective"],
        default="none",
    )
    parser.add_argument("--parallelism.pipeline-parallel-degree", dest="pipeline_parallel_degree", type=int, default=1)
    parser.add_argument("--simulation.enable-fsdp-allgather-fp8", dest="enable_fsdp_allgather_fp8", action="store_true")
    parser.add_argument("--simulation.enable-ep-dispatch-fp8", dest="enable_ep_dispatch_fp8", action="store_true")
    parser.add_argument("--simulation.output-dir", dest="output_dir", default="./simulator_output")
    parser.add_argument(
        "--simulation.output-formats",
        dest="output_formats",
        nargs="*",
        choices=["mem"],
        default=[],
        help="No files are written by default; mem exports the memory summary and diagnostic artifacts",
    )
    for name, default in (
        ("data-parallel-replicate-degree", 1),
        ("data-parallel-shard-degree", -1),
        ("tensor-parallel-degree", 1),
        ("context-parallel-degree", 1),
        ("expert-parallel-degree", 1),
    ):
        parser.add_argument(f"--parallelism.{name}", dest=name.replace("-", "_"), type=int, default=default)
    parser.add_argument(
        "--build-only", action="store_true", help="Build model only; does not certify graph or gradients"
    )
    args = vars(parser.parse_args(argv))
    args["model_overrides"] = take_cli_overrides(args)
    build_only = args.pop("build_only")
    options = SimulationConfig(**args)
    options.validate()
    if not build_only:
        from torchtitan_simulator.runner import simulate

        return simulate(options)
    from torchtitan_simulator.runtime import meta_runtime

    prepared = prepare_config(options)
    with meta_runtime() as runtime:
        runtime.configure_model(prepared)
        model = build_meta_model(prepared)
        report = {
            "scope": "model_build_only",
            "config_factory": prepared.config_factory,
            "parameter_numel": sum(p.numel() for p in model.parameters()),
            "parameter_devices": sorted({p.device.type for p in model.parameters()}),
            "num_layers": len(model.layers),
            "token_embedding_shape": list(model.tok_embeddings.weight.shape),
            "mtp_layers": len(getattr(model, "mtp_layers", ()) or ()),
            "compile": prepared.trainer.compile.enable,
            "cuda_graphs": not prepared.trainer.training.disable_cuda_graphs,
            "spmd_backend": prepared.trainer.parallelism.spmd_backend,
            "adaptations": prepared.adaptations,
            "capabilities": runtime.capabilities,
        }
    print(json.dumps(report, indent=2))
    return report
