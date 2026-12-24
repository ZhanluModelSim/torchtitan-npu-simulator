# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Scoped evidence hooks around the existing TorchTitan entry point.

Use TRAIN_FILE=tuner.training_entry and add this plugin's scripts to PYTHONPATH.
No upstream files are modified. Imports requiring an NPU occur only in main().
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, cast

from .contracts import MANAGED_CONFIG, check_effective, check_runtime, flatten, read_json


class ConsoleTPSCapture(logging.Handler):
    """Retain the actual formatted step message, including its displayed TPS precision."""

    def __init__(self, rows: list[dict]):
        super().__init__()
        self.rows = rows

    def emit(self, record: logging.LogRecord) -> None:
        line = re.sub(r"\x1b\[[0-9;]*m", "", record.getMessage())
        step = re.search(r"\bstep:\s*(\d+)\b", line)
        tps = re.search(r"\btps:\s*(\S+)", line)
        if step and tps:
            # Preserve malformed values too; the evidence validator must reject them.
            self.rows.append({"step": int(step.group(1)), "tps": tps.group(1), "line": line})


@functools.cache
def module_file_hash(origin: str) -> str | None:
    try:
        return hashlib.sha256(Path(origin).read_bytes()).hexdigest()
    except OSError:
        return None


def imported_runtime_modules() -> dict[str, dict[str, str | None]]:
    """Record loaded dependencies, whose versions can differ from pip metadata."""
    result = {}
    for name in (
        "torch",
        "torch_npu",
        "triton",
        "torchao",
        "torchao_npu",
        "torchtitan",
        "attn_gym",
        "attn_gym.sparse.selected_attention",
        "cann_ops_nn",
        "cann_ops_transformer",
    ):
        module = sys.modules.get(name)
        if module is not None:
            version = getattr(module, "__version__", None)
            origin = getattr(module, "__file__", None)
            resolved = Path(origin).resolve() if origin is not None else None
            relative = (
                "{repo}/" + str(resolved.relative_to(Path.cwd().resolve()))
                if resolved is not None and resolved.is_relative_to(Path.cwd().resolve())
                else str(origin)
                if origin is not None
                else None
            )
            result[name] = {
                "version": str(version) if version is not None else None,
                "origin": relative,
                "file_sha256": module_file_hash(str(origin)) if origin is not None else None,
            }
    return result


def serialize_config(value: Any) -> Any:
    if isinstance(value, functools.partial):
        return {
            "callable": serialize_config(value.func),
            "args": serialize_config(value.args),
            "keywords": serialize_config(value.keywords),
        }
    if inspect.isroutine(value) or isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: serialize_config(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): serialize_config(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serialize_config(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    representation = re.sub(r" at 0x[0-9a-fA-F]+", "", str(value))
    return f"{type(value).__module__}.{type(value).__qualname__}:{representation}"


def compile_window_stable(counts: list[tuple[int, int]], first_measured: int) -> bool:
    """Require a counter sample before the first measured optimizer step."""
    window = [count for step, count in counts if step >= first_measured - 1]
    return any(step == first_measured - 1 for step, _ in counts) and bool(window) and len(set(window)) == 1


def input_fingerprint(value: Any) -> str:
    """Hash CPU inputs, including images and masks, before device transfer."""
    import torch

    digest = hashlib.sha256()

    def visit(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            if item.device.type != "cpu":
                raise ValueError("Input evidence requires CPU tensors before transfer")
            digest.update(str(("tensor", str(item.dtype), tuple(item.shape))).encode())
            digest.update(item.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(f"dict:{len(item)}:".encode())
            for key in sorted(item):
                digest.update(json.dumps(key).encode())
                visit(item[key])
            digest.update(b"end-dict")
        elif isinstance(item, (tuple, list)):
            digest.update(str((type(item).__name__, len(item))).encode())
            for child in item:
                visit(child)
            digest.update(b"end-sequence")
        elif item is None or isinstance(item, (str, int, float, bool)):
            digest.update(json.dumps(item, allow_nan=False).encode())
        else:
            raise ValueError(f"Unsupported input evidence type: {type(item).__name__}")

    visit(value)
    return digest.hexdigest()


def main() -> None:
    # Register PrivateUse1 and NPU patches before TorchTitan caches its device module.
    import torchtitan_npu  # noqa: F401, I001

    import torch
    from torchtitan.config import ConfigManager
    from torchtitan.train import main as native_main

    output = Path(os.environ["TUNER_RUN_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    contract = (
        json.loads(os.environ["TUNER_CONTRACT_JSON"])
        if "TUNER_CONTRACT_JSON" in os.environ
        else read_json(os.environ["TUNER_CONTRACT"])
    )
    spec, expected = contract["spec"], contract["run"]["config"]
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    devices = spec.get("target", {}).get("devices")
    if devices:
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
        if local_world_size != len(devices) or world_size != len(devices):
            raise ValueError("Actual launcher rank allocation differs from selected single-node devices")
        if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != ",".join(map(str, devices)):
            raise ValueError("Actual runtime device visibility differs from selected devices")
    original_parse = ConfigManager.parse_args
    restores: list[tuple[Any, str, Any]] = []
    state: dict[str, Any] = {"steps": [], "tokens": 0, "compile_counts": [], "checkpoint_complete": False}
    console_capture = None

    def parsed(self: ConfigManager, args: list[str] | None = None) -> Any:
        config: Any = original_parse(self, args)
        initial_path = config.checkpoint.initial_load_path
        model_only = config.checkpoint.initial_load_model_only
        if spec["workload"]["checkpoint_step"] > 0 and (not initial_path or model_only):
            raise ValueError(
                "Stateful checkpoint resume requires a fixed initial_load_path and initial_load_model_only=false"
            )
        state["initial_state"] = {
            "initial_load_path": initial_path,
            "initial_load_model_only": model_only,
            "initial_load_in_hf": config.checkpoint.initial_load_in_hf,
            "requested_checkpoint_step": spec["workload"]["checkpoint_step"],
            "policy": "explicit_checkpoint" if initial_path else "configured_initialization",
        }
        config.dump_folder = str(output / "training")
        config.checkpoint.folder = str(output / "training/checkpoint")
        config.metrics.save_tb_folder = "tensorboard"
        config.profiler.save_traces_folder = "profiling"
        actual = flatten(serialize_config(config))
        parsed_expected = {key: value for key, value in expected.items() if not key.startswith("runtime_types.")}
        check_effective(spec, parsed_expected, actual)
        if actual.get("metrics.log_freq") != 1:
            raise ValueError("Tuning evidence requires metrics.log_freq=1 to observe every optimizer step")
        state["effective_config"] = actual
        state["deterministic"] = actual.get("debug.deterministic") is True
        (output / f"effective_config-rank{rank}.json").write_text(json.dumps(actual, indent=2))
        config_class: Any = type(config)
        original_build = config_class.build

        def build(instance, *positional, **keywords):
            nonlocal console_capture
            trainer: Any = original_build(instance, *positional, **keywords)
            if spec["measurement"].get("metric") == "log_tps_mean" and rank == spec["measurement"]["log_tps_rank"]:
                from torchtitan.tools.logging import logger

                state["console_tps"] = []
                console_capture = ConsoleTPSCapture(state["console_tps"])
                logger.addHandler(console_capture)
            # TorchTitan derives and overrides fields inside Trainer.__init__, after parsing. The
            # declared expectations are compared with the parsed configuration only; the
            # configuration the trainer was built with is recorded and rule-checked instead.
            runtime = flatten(serialize_config(trainer.config))
            for component in ("optimizer", "activation_checkpoint"):
                selected = trainer.optimizers if component == "optimizer" else getattr(trainer.config, component)
                built_type = (
                    f"{type(selected).__module__}.{type(selected).__qualname__}" if selected is not None else "None"
                )
                runtime[f"runtime_types.{component}"] = built_type
                actual[f"runtime_types.{component}"] = built_type
            check_effective(spec, expected, actual)
            check_runtime(spec, runtime)
            state["runtime_changed_keys"] = sorted(
                key
                for key in actual.keys() | runtime.keys()
                if key not in MANAGED_CONFIG and runtime.get(key) != actual.get(key)
            )
            state["effective_config"] = actual
            state["deterministic"] = actual.get("debug.deterministic") is True
            (output / f"effective_config-rank{rank}.json").write_text(json.dumps(actual, indent=2))
            (output / f"runtime_config-rank{rank}.json").write_text(json.dumps(runtime, indent=2))
            original_batches = trainer.batch_generator
            original_log = trainer.metrics_processor.logger.log
            original_close = trainer.close
            original_step = trainer.train_step
            original_save = trainer.checkpointer.save
            state["loss_valid"] = not trainer.parallel_dims.pp_enabled or trainer.pp_has_last_stage
            current_tokens = 0
            current_samples = []
            current_inputs = []
            first_step = True
            final_saved = False
            ignore_index = spec.get("token_accounting", {}).get("ignore_index")
            if ignore_index is None:
                raise ValueError("Real training capture requires token_accounting.ignore_index")

            def batches(data):
                nonlocal current_tokens
                for batch in original_batches(data):
                    labels: torch.Tensor = batch[1]
                    if labels.device.type != "cpu":
                        raise ValueError("Token evidence expects CPU labels before transfer")
                    current_tokens += int((labels != ignore_index).sum().item())
                    for sample in labels:
                        current_samples.append(hashlib.sha256(sample.contiguous().numpy().tobytes()).hexdigest())
                    current_inputs.append(input_fingerprint(batch))
                    yield batch

            def train_step(iterator):
                nonlocal first_step
                if first_step and trainer.step != spec["workload"]["checkpoint_step"] + 1:
                    raise ValueError("Actual loaded checkpoint step differs from the locked checkpoint_step")
                if first_step:
                    from torch._dynamo.utils import counters

                    state["compile_counts"].append((trainer.step - 1, counters["stats"]["unique_graphs"]))
                first_step = False
                return original_step(iterator)

            def save(curr_step, last_step=False):
                nonlocal final_saved
                result = original_save(curr_step, last_step=last_step)
                final_saved = final_saved or bool(last_step and result)
                return result

            def log(metrics, step):
                nonlocal current_tokens
                original_log(metrics, step)
                if "loss_metrics/global_avg_loss" not in metrics:
                    return
                divisor = trainer.parallel_dims.non_data_parallel_size
                tokens = current_tokens / divisor
                current_tokens = 0
                row = {
                    "step": step,
                    "tokens": tokens,
                    "seconds": metrics["time_metrics/end_to_end(s)"],
                    "loss": metrics["loss_metrics/global_avg_loss"],
                    "loss_valid": state["loss_valid"],
                    "grad_norm": metrics["grad_norm"],
                    "memory_gib": metrics.get("memory/max_reserved(GiB)", 0),
                    "sample_hashes": list(current_samples),
                    "input_hashes": list(current_inputs),
                    "sample_replication": divisor,
                }
                current_samples.clear()
                current_inputs.clear()
                state["steps"].append(row)
                state["tokens"] += tokens
                from torch._dynamo.utils import counters

                state["compile_counts"].append((step, counters["stats"]["unique_graphs"]))
                # The live file feeds progress reporting. Rewriting every earlier step on each
                # log call would put growing write amplification into the measured window, so the
                # per-sample hashes stay in memory and only reach the final file.
                partial = {
                    **state,
                    "steps": [
                        {name: value for name, value in item.items() if name not in ("sample_hashes", "input_hashes")}
                        for item in state["steps"]
                    ],
                    "source": "full_precision_json",
                    "imported_runtime_modules": imported_runtime_modules(),
                    "input_fingerprint_schema": "cpu-batch-sha256-v2",
                    "workload": spec["workload"],
                    "world_size": world_size,
                    "rank": rank,
                }
                (output / f"metrics-rank{rank}.json").write_text(json.dumps(partial, allow_nan=False))

            def close():
                original_close()
                cast("Any", torch).npu.synchronize()
                state["checkpoint_complete"] = final_saved

            trainer.batch_generator = batches
            trainer.metrics_processor.logger.log = log
            trainer.close = close
            trainer.train_step = train_step
            trainer.checkpointer.save = save
            restores.extend(
                [
                    (trainer, "batch_generator", original_batches),
                    (trainer.metrics_processor.logger, "log", original_log),
                    (trainer, "close", original_close),
                    (trainer, "train_step", original_step),
                    (trainer.checkpointer, "save", original_save),
                ]
            )
            return trainer

        config_class.build = build
        restores.append((config_class, "build", original_build))
        return config

    ConfigManager.parse_args = parsed
    try:
        native_main()
        first_measured = spec["workload"]["checkpoint_step"] + spec["measurement"]["warmup_steps"] + 1
        state["compile_stable"] = compile_window_stable(state["compile_counts"], first_measured)
        state["compile_stability_scope"] = (
            "Dynamo unique_graphs counter; external kernel/JIT compiler events require separate evidence"
        )
        # All rank files are aggregated only after every child exits successfully.
        state.update(
            source="full_precision_json",
            imported_runtime_modules=imported_runtime_modules(),
            input_fingerprint_schema="cpu-batch-sha256-v2",
            workload=spec["workload"],
            rank=rank,
            world_size=world_size,
        )
        (output / f"metrics-rank{rank}.json").write_text(json.dumps(state, allow_nan=False, indent=2))
    finally:
        if console_capture is not None:
            from torchtitan.tools.logging import logger

            logger.removeHandler(console_capture)
        ConfigManager.parse_args = original_parse
        for owner, name, original in reversed(restores):
            setattr(owner, name, original)


if __name__ == "__main__":
    main()
