# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Validate experiment contracts before allocating training resources."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path

ID_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")


def run_reason(run: dict) -> str | None:
    """Expose resource failures from older records without rewriting evidence."""
    if run.get("reason"):
        return run["reason"]
    if run.get("status") == "blocked":
        resources = run.get("resources", {})
        return resources.get("reason") or (
            "Target devices are occupied by verified processes" if resources.get("blockers") else None
        )
    if run.get("status") == "remote_failed":
        code = run.get("details", {}).get("returncode")
        return (
            f"Remote execution returned status {code}; completion metadata unavailable"
            if code is not None
            else "Remote completion metadata unavailable"
        )
    return None


WORKLOAD_FIELDS = (
    "model",
    "loss",
    "dataset",
    "tokenizer",
    "checkpoint",
    "checkpoint_step",
    "global_batch_size",
    "sequence_length",
    "optimizer",
    "scheduler",
    "seed",
    "sample_order",
)
MANAGED_CONFIG = frozenset(
    {"dump_folder", "metrics.save_tb_folder", "checkpoint.folder", "profiler.save_traces_folder"}
)
RUNTIME_TYPE_FIELDS = frozenset({"runtime_types.optimizer", "runtime_types.activation_checkpoint"})
# A rule names one configuration key or a whole section. Section names follow torchtitan 0.3.0's
# ``Trainer.Config``; a section such as ``loss`` or ``tokenizer`` is a leaf when its default
# configuration is empty and expands to ``loss.*`` or ``tokenizer.*`` once an implementation is set.
LOCKED_CONFIG_RULES = (
    "model_spec",
    "loss",
    "tokenizer",
    "optimizer",
    "lr_scheduler",
    "training.global_batch_size",
    "training.seq_len",
    "training.steps",
    "debug",
    "checkpoint.load_step",
    "checkpoint.initial_load_path",
    "checkpoint.initial_load_model_only",
    "dataloader.dataset",
    "profiler",
)
ARGV_OPTION = re.compile(r"--([A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*)(?:=(.*))?\Z")


def is_locked(key: str) -> bool:
    """Whether ``key`` is a locked configuration key or lies inside a locked section."""
    return any(key == rule or key.startswith(f"{rule}.") for rule in LOCKED_CONFIG_RULES)


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path: str | Path) -> dict:
    def reject_constant(value: str):
        raise ValueError(f"Non-finite JSON value: {value}")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(Path(path).read_text(), parse_constant=reject_constant, object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def positive(value, name: str, *, integer: bool = False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def validate_argv(argv: object) -> list[str]:
    if not isinstance(argv, list) or not argv or any(not isinstance(s, str) or "\0" in s for s in argv):
        raise ValueError("argv must be a nonempty list of strings, without NUL characters")
    return argv


ARGV_SUBCOMMAND = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*:[A-Za-z0-9_-]+\Z")


def _option_key(name: str) -> tuple[str, str | None]:
    """Map a tyro option to its configuration key; ``--section.no-key`` negates a boolean."""
    parts = [part.replace("-", "_") for part in name.split(".")]
    if len(parts[-1]) > 3 and parts[-1].startswith("no_"):
        return ".".join([*parts[:-1], parts[-1][3:]]), "false"
    return ".".join(parts), None


def split_argv(argv: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    """Split a torchtitan command line into ``--section.key`` options and the remaining tokens.

    Keys use the configuration spelling, so ``--training.seq-len`` becomes ``training.seq_len``.
    Without the configuration schema, values follow tyro's syntax as far as it can be told:
    ``--key=value`` carries one value, the values after ``--key a b`` run until the next option
    or subcommand, ``--section.no-key`` negates a boolean and a bare flag has an empty value.
    Subcommands such as ``activation-checkpoint:selective`` belong to the command itself.
    """
    options: dict[str, list[str]] = {}
    rest: list[str] = []
    index = 0
    while index < len(argv):
        match = ARGV_OPTION.fullmatch(argv[index])
        if match is None:
            rest.append(argv[index])
            index += 1
            continue
        key, negated = _option_key(match.group(1))
        if key in options:
            raise ValueError(f"Duplicate command line option --{match.group(1)}")
        if match.group(2) is not None:
            options[key] = [match.group(2)]
            index += 1
            continue
        values = [negated] if negated else []
        while not negated and index + 1 < len(argv):
            follower = argv[index + 1]
            if follower.startswith("--") or ARGV_SUBCOMMAND.fullmatch(follower):
                break
            index += 1
            values.append(follower)
        options[key] = values or [""]
        index += 1
    return options, rest


def _spells_value(value: object, tokens: list[str]) -> bool:
    """Whether command line values spell the typed configuration value."""
    if isinstance(value, (list, tuple)):
        if len(value) != len(tokens):
            return False
        return all(_spells_value(item, [token]) for item, token in zip(value, tokens, strict=True))
    if len(tokens) != 1:
        return False
    text = tokens[0]
    if isinstance(value, bool):
        return text.lower() in (("true", "1", "") if value else ("false", "0"))
    if isinstance(value, (int, float)):
        try:
            return float(text) == float(value)
        except ValueError:
            return False
    return isinstance(value, str) and value == text


def flatten(value: dict, prefix: str = "") -> dict:
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict) and item:
            result.update(flatten(item, name))
        else:
            result[name] = item
    return result


def normalize_spec(raw: dict) -> dict:
    spec = copy.deepcopy(raw)
    if spec.get("schema_version") != 1 or not ID_PATTERN.fullmatch(spec.get("session_id", "")):
        raise ValueError("schema_version=1 and a filesystem-safe session_id are required")
    repo = Path(spec["repo"]).expanduser().resolve()
    if not (repo / "torchtitan_npu").is_dir():
        raise ValueError(f"Not a torchtitan-npu repository: {repo}")
    spec["repo"] = str(repo)
    workload = spec["workload"]
    missing = [key for key in WORKLOAD_FIELDS if key not in workload]
    if missing:
        raise ValueError(f"Missing locked workload fields: {missing}")
    for key in ("global_batch_size", "sequence_length"):
        positive(workload[key], key, integer=True)
    for key in ("checkpoint_step", "seed"):
        if isinstance(workload[key], bool) or not isinstance(workload[key], int) or workload[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    budget = spec["budget"]
    for key in ("max_trials", "wall_seconds", "trial_seconds"):
        positive(budget[key], key, integer=key == "max_trials")
    target = spec.setdefault("target", {"kind": "local"})
    if target.get("kind") not in ("local", "ssh"):
        raise ValueError("target.kind must be local or ssh")
    if target["kind"] == "ssh":
        if not target.get("host") or target["host"].startswith("-"):
            raise ValueError("An explicit SSH alias is required")
        # The remote checkout and container belong to the experiment, never to a default.
        if not isinstance(target.get("container"), str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", target["container"]):
            raise ValueError("SSH training requires an explicit target.container")
        workspace = target.get("workspace")
        if not isinstance(workspace, str) or "\0" in workspace or not workspace.startswith("/"):
            raise ValueError("SSH training requires target.workspace to be an absolute remote path")
        if not target.get("devices"):
            raise ValueError("SSH training requires explicitly selected target.devices")
    for field in ("inspection_timeout_seconds", "artifact_timeout_seconds", "staging_timeout_seconds"):
        if field in target:
            positive(target[field], field)
    devices = target.get("devices", [])
    if len(set(devices)) != len(devices) or any(type(d) is not int or d < 0 for d in devices):
        raise ValueError("devices must contain unique nonnegative integer device IDs")
    target.setdefault("require_npu", bool(devices) or target["kind"] == "ssh")
    measurement = spec.setdefault("measurement", {})
    for key, default in (
        ("warmup_steps", 10),
        ("measure_steps", 10),
        ("repeats", 3),
        ("trial_repeats", 1),
        ("final_repeats", 3),
    ):
        measurement.setdefault(key, default)
        if key == "warmup_steps" and measurement[key] == 0:
            continue
        positive(measurement[key], key, integer=True)
    for key, default in (("max_cv", 0.03), ("min_gain", 0.02)):
        measurement.setdefault(key, default)
        if key == "min_gain" and measurement[key] == 0 and not isinstance(measurement[key], bool):
            continue
        positive(measurement[key], key)
    measurement.setdefault("metric", "log_tps_mean")
    if measurement["metric"] not in ("log_tps_mean", "effective_tokens_per_second"):
        raise ValueError("Unknown measurement.metric")
    measurement.setdefault("log_tps_rank", 0)
    if type(measurement["log_tps_rank"]) is not int or measurement["log_tps_rank"] < 0:
        raise ValueError("measurement.log_tps_rank must be a nonnegative integer")
    # These legacy planning fields do not schedule adaptive or paired runs.
    measurement.setdefault("min_repeats", measurement["repeats"])
    measurement.setdefault("max_repeats", measurement["repeats"])
    for key in ("min_repeats", "max_repeats"):
        positive(measurement[key], key, integer=True)
    if measurement["min_repeats"] > measurement["max_repeats"]:
        raise ValueError("measurement.min_repeats cannot exceed max_repeats")
    measurement.setdefault("paired", False)
    measurement.setdefault("drift_control", False)
    for key in ("paired", "drift_control"):
        if not isinstance(measurement[key], bool):
            raise ValueError(f"measurement.{key} must be a boolean")
    measurement.setdefault("mode", "steady")
    if measurement["mode"] not in ("steady", "end_to_end"):
        raise ValueError("measurement.mode must be steady or end_to_end")
    precision = spec["precision"]
    if precision.get("mode") not in ("exact", "tolerance"):
        raise ValueError("precision.mode must be exact or tolerance")
    # Both criteria taken from the repository alignment guide compare runs that enabled
    # deterministic training, so a session whose runs did not record it cannot be judged.
    if precision.get("deterministic") is not True:
        raise ValueError("Precision comparison requires precision.deterministic=true")
    baseline = spec["baseline"]
    validate_argv(baseline["argv"])
    if not isinstance(baseline.get("config"), dict) or not baseline["config"]:
        raise ValueError("baseline.config must contain the expected effective configuration")
    if "config_command" in baseline:
        validate_argv(baseline["config_command"])
    for key, value in baseline.get("env", {}).items():
        if not isinstance(key, str) or not isinstance(value, str) or "\0" in key + value or "=" in key:
            raise ValueError("env must map environment names to string values")
    spec.setdefault("allowed_changes", [])
    spec.setdefault("config_bindings", {})
    overrides = _normalize_overrides(spec)
    baseline_rules = set()
    for rule, _ in _rule_issues(baseline["config"], baseline["argv"], baseline.get("env", {})):
        if rule:
            baseline_rules.add(rule)
    if overrides - baseline_rules:
        raise ValueError(
            f"Compatibility overrides that the baseline does not trigger: {sorted(overrides - baseline_rules)}"
        )
    issues = compatibility_issues(baseline["config"], baseline["argv"], baseline.get("env", {}), overrides)
    if issues:
        raise ValueError("; ".join(issues))
    fingerprint(spec)
    return spec


def _spec_overrides(spec: dict) -> set[str]:
    """Read already-normalized override rule keys without mutating the spec."""
    waived: set[str] = set()
    for entry in spec.get("compatibility_overrides", []) or []:
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("rule"), str)
            and entry["rule"] not in NON_OVERRIDABLE_RULES
        ):
            waived.add(entry["rule"])
    return waived


def _normalize_overrides(spec: dict) -> set[str]:
    """Validate spec.compatibility_overrides and return the set of waived rule keys.

    Each override must carry a non-empty justification and name a rule that is not
    in NON_OVERRIDABLE_RULES. The waived condition must actually be present in the
    baseline so it is held constant across baseline and every candidate (not a
    per-candidate change). Nothing is silently waived.
    """
    raw = spec.get("compatibility_overrides", [])
    if not isinstance(raw, list):
        raise ValueError("compatibility_overrides must be a list")
    waived: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError("Each compatibility override must be an object with rule and justification")
        rule = entry.get("rule")
        if not isinstance(rule, str) or not rule:
            raise ValueError("compatibility override requires a rule key")
        if rule in NON_OVERRIDABLE_RULES:
            raise ValueError(f"Rule {rule} cannot be overridden; it misrepresents the training result")
        if not str(entry.get("justification", "")).strip():
            raise ValueError(f"compatibility override for {rule} requires a recorded justification")
        waived.add(rule)
    spec["compatibility_overrides"] = raw
    return waived


# Rules whose justification cannot be waived: they fake a verification result
# (warn-only determinism) rather than being a precondition for the model to run.
NON_OVERRIDABLE_RULES = frozenset({"debug.deterministic_warn_only"})


def _rule_issues(config: dict, argv: list[str], env: dict) -> list[tuple[str | None, str]]:
    """Return ``(rule, message)`` pairs; ``rule`` names the waivable condition or is ``None``."""
    tagged: list[tuple[str | None, str]] = []
    if config.get("debug.moe_force_load_balance") is True:
        tagged.append(
            (
                "debug.moe_force_load_balance",
                "debug.moe_force_load_balance=true changes real routing; override only when the recipe "
                "cannot run without it and the flag is held constant across baseline and every candidate",
            )
        )
    if config.get("debug.deterministic_warn_only") is True:
        tagged.append(
            ("debug.deterministic_warn_only", "Real-training experiments forbid debug.deterministic_warn_only")
        )
    if any(token.split("=")[0] in ("--debug.moe-force-load-balance",) for token in argv):
        tagged.append(("debug.moe_force_load_balance", "argv sets --debug.moe-force-load-balance (see rule above)"))
    if any(
        token.split("=")[0] in ("--debug.deterministic-warn-only", "--debug.deterministic_warn_only") for token in argv
    ):
        tagged.append(("debug.deterministic_warn_only", "argv contains a warn-only determinism flag"))
    optimizer = str(config.get("optimizer.name", "")).lower()
    groups = config.get("optimizer.param_groups", [])
    has_muon = optimizer == "muon" or (
        isinstance(groups, list)
        and any(isinstance(group, dict) and group.get("optimizer_name") == "DistMuon" for group in groups)
    )
    if has_muon and any(
        config.get(f"parallelism.{key}", 1) > 1 for key in ("tensor_parallel_degree", "pipeline_parallel_degree")
    ):
        tagged.append((None, "Current Muon implementation rejects TP>1 or PP>1"))
    graph = config.get("compile.mode") == "aot_fx_trace"
    model_name = str(config.get("model_spec.name", config.get("model.name", "")))
    if model_name == "deepseek_v4_1":
        if config.get("training.local_batch_size", 1) != 1:
            tagged.append((None, "Current DeepSeek-V4.1 requires training.local_batch_size=1"))
        if config.get("parallelism.tensor_parallel_degree", 1) != 1:
            tagged.append((None, "Current DeepSeek-V4.1 supports TP=1 only"))
        if config.get("parallelism.pipeline_parallel_degree", 1) != 1:
            tagged.append((None, "Current DeepSeek-V4.1 supports PP=1 only"))
    if graph and model_name == "deepseek_v4" and config.get("parallelism.spmd_backend") == "spmd_types":
        tagged.append((None, "Current DeepSeek-V4 GraphTrainer does not support spmd_types"))
    if graph and "deepseek_v4" in model_name and config.get("parallelism.context_parallel_degree", 1) > 1:
        tagged.append((None, "Current DeepSeek-V4 GraphTrainer sparse attention does not support CP"))
    if (
        config.get("compile.enable")
        and config.get("compile.backend") == "inductor"
        and env.get("TORCHINDUCTOR_NPU_BACKEND", "ascendc") != "ascendc"
    ):
        tagged.append((None, "AutoFuse requires TORCHINDUCTOR_NPU_BACKEND=ascendc before import"))
    if "activation-checkpoint:selective" in argv and argv[-1] != "activation-checkpoint:selective":
        tagged.append((None, "Tyro selective checkpoint subcommand must follow all ordinary options"))
    imports = config.get("override.imports", [])
    if len(imports) != len(set(imports)):
        tagged.append((None, "Duplicate override imports"))
    return tagged


def compatibility_issues(config: dict, argv: list[str], env: dict, overrides: set[str] | None = None) -> list[str]:
    """Return human-readable issues, dropping any whose rule key was overridden.

    Each issue is tagged with a stable ``[rule]`` prefix so a spec can waive it
    with a recorded justification (see ``spec.compatibility_overrides``). Rules
    in :data:`NON_OVERRIDABLE_RULES` are never dropped because waiving them would
    misrepresent the training result rather than merely let the model run.
    """
    overrides = overrides or set()
    return [
        message
        for rule, message in _rule_issues(config, argv, env)
        if rule is None or rule in NON_OVERRIDABLE_RULES or rule not in overrides
    ]


def resolve_candidate(spec: dict, candidate: dict | None = None, parent: dict | None = None) -> dict:
    run = copy.deepcopy(parent or spec["baseline"])
    if candidate is None:
        return run
    if not ID_PATTERN.fullmatch(candidate.get("id", "")) or candidate["id"] == "baseline":
        raise ValueError("Candidate requires a safe, non-baseline id")
    if not candidate.get("hypothesis") or not candidate.get("evidence"):
        raise ValueError("Candidate needs a mechanism hypothesis and profiling/source evidence")
    if candidate.get("workload", spec["workload"]) != spec["workload"]:
        raise ValueError("Candidate changes the locked training workload")
    if candidate.get("measurement_stage", "screen") not in ("screen", "final"):
        raise ValueError("Candidate measurement_stage must be screen or final")
    if candidate.get("measurement_stage") == "final" and candidate.get("reference", "baseline") != "baseline":
        raise ValueError("Final integration must declare baseline as its reference and include the full combination")
    if "source_repo" in candidate:
        source = candidate["source_repo"]
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Candidate source_repo must be a nonempty local path")
        path = Path(source).expanduser()
        if not path.is_absolute():
            path = Path(spec["repo"]) / path
        path = path.resolve()
        if not (path / "torchtitan_npu").is_dir():
            raise ValueError(f"Not a torchtitan-npu candidate repository: {path}")
        run["source_repo"] = str(path)
    allowed = set(spec["allowed_changes"])
    bound = set(spec["config_bindings"].values())
    for key, value in candidate.get("config", {}).items():
        if key.startswith("runtime_types."):
            if (
                key not in RUNTIME_TYPE_FIELDS
                or not isinstance(value, str)
                or not re.fullmatch(r"None|(?:[A-Za-z_]\w*\.)+[A-Za-z_]\w*", value)
            ):
                raise ValueError(f"Invalid runtime type assertion: {key}")
        elif key not in allowed:
            raise ValueError(f"Undeclared configuration change: {key}")
        if key in bound:
            raise ValueError(f"Configuration change alters locked workload: {key}")
        if is_locked(key):
            raise ValueError(f"Configuration change alters locked training semantics: {key}")
        run["config"][key] = value
    for key, value in candidate.get("env", {}).items():
        if f"env.{key}" not in allowed:
            raise ValueError(f"Undeclared environment change: {key}")
        if not isinstance(key, str) or not isinstance(value, str) or "\0" in key + value or "=" in key:
            raise ValueError(f"Candidate env.{key} must map an environment name to a string value")
        run.setdefault("env", {})[key] = value
    if "argv" in candidate:
        run["argv"] = _candidate_argv(spec, candidate, allowed, bound, (parent or spec["baseline"])["argv"])
    numerical_change = candidate.get("numerical_change") or any(
        key.startswith("extension.quantization.") and value != spec["baseline"]["config"].get(key)
        for key, value in candidate.get("config", {}).items()
    )
    if numerical_change and spec["precision"]["mode"] != "tolerance":
        raise ValueError("Numerical-path changes require precision.mode=tolerance")
    run["numerical_change"] = numerical_change
    issues = compatibility_issues(run["config"], run["argv"], run.get("env", {}), _spec_overrides(spec))
    if issues:
        raise ValueError("; ".join(issues))
    return run


def _candidate_argv(spec: dict, candidate: dict, allowed: set[str], bound: set[str], base_argv: list[str]) -> list[str]:
    """Keep the command the candidate builds on; the command line may only repeat declared changes.

    Compared with the argv of the reference run, or of the baseline without one, an option that
    differs must be allowed, unlocked and spelled by the expected ``candidate.config`` value.
    Options inherited from the reference need no new declaration.
    """
    argv = validate_argv(candidate["argv"])
    base_options, base_rest = split_argv(base_argv)
    options, rest = split_argv(argv)
    if rest != base_rest:
        raise ValueError("Candidate argv must keep the command it builds on; only --section.key options may change")
    for key in base_options.keys() - options.keys():
        raise ValueError(f"Candidate argv drops the option {key} of its reference")
    for key, value in options.items():
        if base_options.get(key) == value:
            continue
        if key not in allowed or is_locked(key) or key in bound:
            raise ValueError(f"Undeclared configuration change on the command line: {key}")
        if not _spells_value(candidate.get("config", {}).get(key), value):
            raise ValueError(f"Command line change of {key} must match the expected candidate config value")
    return argv


def measurement_stage(spec: dict, candidate: dict | None) -> str:
    """Leave persisted sessions without the staged protocol on their original policy."""
    if "trial_repeats" not in spec["measurement"]:
        return "legacy"
    return candidate.get("measurement_stage", "screen") if candidate else "baseline"


def required_repeats(spec: dict, stage: str) -> int:
    key = {"screen": "trial_repeats", "final": "final_repeats"}.get(stage, "repeats")
    return spec["measurement"].get(key, spec["measurement"]["repeats"])


def effective_budget(state: dict) -> dict:
    """Apply audited resource extensions without changing the original experiment."""
    budget = dict(state["spec"]["budget"])
    for extension in state.get("budget_extensions", []):
        proposed = extension["budget"]
        if not isinstance(extension.get("reason"), str) or not extension["reason"].strip():
            raise ValueError("Budget extension requires a recorded reason")
        for key in ("wall_seconds", "max_trials"):
            value = proposed[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < budget[key]
                or (key == "max_trials" and type(value) is not int)
            ):
                raise ValueError(f"Invalid budget extension: {key}")
            budget[key] = value
    return budget


def _unmatched_rules(actual: dict) -> list[str]:
    """Locked rules that match no key; such a rule would lock nothing."""
    unmatched = []
    for rule in LOCKED_CONFIG_RULES:
        if not any(key == rule or key.startswith(f"{rule}.") for key in actual):
            unmatched.append(rule)
    return unmatched


def check_runtime(spec: dict, runtime: dict) -> None:
    """Apply the rule checks to the configuration a trainer was built with.

    Declared expectations are compared with the parsed configuration only, see
    :func:`check_effective`: the framework derives and overrides fields after parsing.
    """
    unmatched = _unmatched_rules(runtime)
    if unmatched:
        raise ValueError(f"Locked configuration rules match no runtime key: {unmatched}")
    issues = compatibility_issues(runtime, [], {}, _spec_overrides(spec))
    if issues:
        raise ValueError("; ".join(issues))


def check_effective(spec: dict, expected: dict, actual: dict, reference: dict | None = None) -> None:
    unmatched = _unmatched_rules(actual)
    if unmatched:
        raise ValueError(f"Locked configuration rules match no effective key: {unmatched}")
    missing = {key: value for key, value in expected.items() if key not in MANAGED_CONFIG and actual.get(key) != value}
    if missing:
        raise ValueError(f"Configuration did not take effect: {missing}")
    for field, key in spec["config_bindings"].items():
        if field not in spec["workload"] or actual.get(key) != spec["workload"][field]:
            raise ValueError(f"Resolved configuration differs from locked workload: {field} -> {key}")
    issues = compatibility_issues(actual, [], {}, _spec_overrides(spec))
    if issues:
        raise ValueError("; ".join(issues))
    if reference is not None:
        allowed = set(spec["allowed_changes"]) | MANAGED_CONFIG | RUNTIME_TYPE_FIELDS.intersection(expected)
        differences = [
            key
            for key in actual.keys() | reference.keys()
            if actual.get(key) != reference.get(key)
            and (
                key not in allowed
                or (key not in MANAGED_CONFIG and (key in spec["config_bindings"].values() or is_locked(key)))
            )
        ]
        if differences:
            raise ValueError(f"Unexpected effective configuration differences: {differences}")
