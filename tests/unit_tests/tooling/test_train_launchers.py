# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise launcher argument and process-environment contracts without training."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.tooling
ROOT = Path(__file__).resolve().parents[3]


def _startup(tmp_path):
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    for name in ("run_train.sh", "run_train_multinodes.sh"):
        shutil.copy2(ROOT / "scripts" / name, scripts / name)
    binary = tmp_path / "bin"
    binary.mkdir()
    capture = tmp_path / "capture.json"
    program = tmp_path / "capture.py"
    program.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "keys = ['MODULE', 'CONFIG', 'NGPU', 'NNODES', 'WORLD_SIZE', "
        "'CPU_AFFINITY_CONF', 'HCCL_CONNECT_TIMEOUT', 'CANN_TEST_VALUE', "
        "'BERT_EAGER', 'BERT_LOAD_MODE', 'BERT_RESUME_PATH', 'BERT_INITIAL_LOAD_PATH', 'BERT_LOAD_ONLY', "
        "'BERT_CHECKPOINT_INTERVAL', "
        "'HF_ASSETS_PATH', 'DATASET_PATH', 'BERT_VALIDATION_PATH', 'BERT_QUANTIZED_TRAINING']\n"
        "Path(os.environ['CAPTURE_PATH']).write_text(json.dumps({"
        "'argv': sys.argv[1:], 'env': {key: os.environ.get(key) for key in keys}}))\n"
        "sys.exit(int(os.environ.get('CAPTURE_EXIT', '0')))\n"
    )
    for name in ("python3", "torchrun"):
        executable = binary / name
        executable.write_text(
            f'#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} {shlex.quote(str(program))} "$@"\n'
        )
        executable.chmod(0o755)
    cann = tmp_path / "cann.sh"
    cann.write_text("export CANN_TEST_VALUE=active\n")
    env = os.environ.copy()
    for name in (
        "NODE_IPS",
        "NNODES",
        "NODE_RANK",
        "MASTER_ADDR",
        "WORLD_SIZE",
        "COMM_BACKEND",
        "COMM_MODE",
        "LOCAL_HOST",
        "Network_Interface",
    ):
        env.pop(name, None)
    env.update(
        PATH=str(binary) + os.pathsep + env["PATH"],
        ASCEND_SET_ENV_PATH=str(cann),
        CAPTURE_PATH=str(capture),
        MODULE="my_recipes",
        CONFIG="my_config",
        NGPU="2",
    )
    return project, env, capture, program


@pytest.mark.parametrize("suffix,quantized", [("", "0"), ("_w8a8", "1")])
def test_bert_base_v2_default_paths_from_outside_project(tmp_path, suffix, quantized):
    project, env, capture, _ = _startup(tmp_path)
    launcher = f"bert_base_squad_v2{suffix}.sh"
    examples = project / "examples/bert"
    examples.mkdir(parents=True)
    for name in (launcher, "bert_1p_squad.sh", "bert_train.sh"):
        shutil.copy2(ROOT / "examples/bert" / name, examples / name)
    for key in (
        "REPO_ROOT",
        "HF_ASSETS_PATH",
        "DATASET_PATH",
        "BERT_VALIDATION_PATH",
        "BERT_GLOBAL_BATCH_SIZE",
        "BERT_LOCAL_BATCH_SIZE",
    ):
        env.pop(key, None)
    subprocess.run(["bash", str(examples / launcher)], cwd=tmp_path, env=env, check=True)

    observed = json.loads(capture.read_text())["env"]
    assert observed["HF_ASSETS_PATH"] == str(project / "assets/hf/bert-base-uncased")
    assert observed["DATASET_PATH"] == str(project / "tests/assets/squad_v2/train.json")
    assert observed["BERT_VALIDATION_PATH"] == str(project / "tests/assets/squad_v2/dev.json")
    assert observed["BERT_QUANTIZED_TRAINING"] == quantized


@pytest.mark.parametrize("launcher", sorted(path.name for path in (ROOT / "examples/bert").glob("bert_*_squad_v*.sh")))
@pytest.mark.parametrize("interval", [None, "250"], ids=["default-interval", "custom-interval"])
def test_fixed_bert_launchers_preserve_checkpoint_settings(tmp_path, launcher, interval):
    project, env, capture, _ = _startup(tmp_path)
    shutil.copytree(ROOT / "examples/bert", project / "examples/bert")
    settings = {"BERT_LOAD_MODE": "resume", "BERT_RESUME_PATH": "/runs/old", "BERT_LOAD_ONLY": "1"}
    env.pop("BERT_CHECKPOINT_INTERVAL", None)
    if interval is not None:
        settings["BERT_CHECKPOINT_INTERVAL"] = interval
    env.update(settings)
    subprocess.run(["bash", str(project / "examples/bert" / launcher)], cwd=tmp_path, env=env, check=True)

    observed = json.loads(capture.read_text())["env"]
    assert {name: observed[name] for name in settings} == settings
    assert observed["BERT_CHECKPOINT_INTERVAL"] == (interval or "1000")


@pytest.mark.parametrize(
    "config,expected",
    [(None, "bert_base_squad_v1"), ("bert_base_squad_v2", "bert_base_squad_v2")],
)
def test_bert_train_selects_base_v1_by_default_and_respects_config(tmp_path, config, expected):
    project, env, capture, _ = _startup(tmp_path)
    shutil.copytree(ROOT / "examples/bert", project / "examples/bert")
    if config is None:
        env.pop("CONFIG")
    else:
        env["CONFIG"] = config

    subprocess.run(["bash", str(project / "examples/bert/bert_train.sh"), "assets", "train.json"], env=env, check=True)

    argv = json.loads(capture.read_text())["argv"]
    assert argv[argv.index("--config") + 1] == expected


def test_bert_resume_path_flag_selects_resume_and_rejects_explicit_hf(tmp_path):
    project, env, capture, _ = _startup(tmp_path)
    shutil.copytree(ROOT / "examples/bert", project / "examples/bert")
    env.pop("BERT_LOAD_MODE", None)
    args = [
        "bash",
        str(project / "examples/bert/bert_train.sh"),
        "assets",
        "train.json",
        "--checkpoint.resume-path",
        "old run",
    ]
    subprocess.run(args, cwd=tmp_path, env=env, check=True)
    observed = json.loads(capture.read_text())["env"]
    assert (observed["BERT_LOAD_MODE"], observed["BERT_RESUME_PATH"]) == ("resume", "old run")

    result = subprocess.run(args, cwd=tmp_path, env={**env, "BERT_LOAD_MODE": "hf"}, capture_output=True, text=True)
    assert result.returncode == 2
    assert "--checkpoint.resume-path conflicts with BERT_LOAD_MODE=hf" in result.stderr


@pytest.mark.parametrize("launcher", sorted(path.name for path in (ROOT / "examples/bert").glob("bert_*_squad_v*.sh")))
@pytest.mark.parametrize("mode", [None, "0"], ids=["default-eager", "compile"])
def test_bert_launcher_execution_mode(tmp_path, launcher, mode):
    project, env, capture, _ = _startup(tmp_path)
    shutil.copytree(ROOT / "examples/bert", project / "examples/bert")
    env.pop("BERT_EAGER", None)
    if mode is not None:
        env["BERT_EAGER"] = mode
    subprocess.run(["bash", str(project / "examples/bert" / launcher)], cwd=tmp_path, env=env, check=True)

    assert json.loads(capture.read_text())["env"]["BERT_EAGER"] == ("1" if mode is None else mode)


@pytest.mark.parametrize("exit_code", [0, 19], ids=["completed", "training-failed"])
def test_single_node_launcher_preserves_native_arguments_environment_and_exit(tmp_path, exit_code):
    project, env, capture, _ = _startup(tmp_path)
    env.update(CAPTURE_EXIT=str(exit_code), CPU_AFFINITY_CONF="custom-affinity", HCCL_CONNECT_TIMEOUT="777")
    extra = ["--output-dir", "an output folder", "--override", 'my_override.factory={"pattern":"a b"}']

    result = subprocess.run(["bash", str(project / "scripts/run_train.sh"), *extra], env=env, capture_output=True)

    assert result.returncode == exit_code
    observed = json.loads(capture.read_text())
    assert observed["argv"][-len(extra) :] == extra
    assert "--nproc_per_node=2" in observed["argv"]
    assert observed["argv"][observed["argv"].index("--module") + 1] == "my_recipes"
    assert observed["argv"][observed["argv"].index("--config") + 1] == "my_config"
    assert observed["env"]["CPU_AFFINITY_CONF"] == "custom-affinity"
    assert observed["env"]["HCCL_CONNECT_TIMEOUT"] == "777"
    assert observed["env"]["CANN_TEST_VALUE"] == "active"


def test_single_node_launcher_forwards_print_config_without_switching_to_multinode(tmp_path):
    project, env, capture, _ = _startup(tmp_path)
    env.update(NGPU="8", NNODES="16", NODE_IPS="192.0.2.1,192.0.2.2")

    subprocess.run(["bash", str(project / "scripts/run_train.sh"), "--print-config"], env=env, check=True)

    observed = json.loads(capture.read_text())
    assert "--nproc_per_node=8" in observed["argv"]
    assert not any(arg.startswith("--nnodes=") for arg in observed["argv"])
    assert observed["argv"][-1] == "--print-config"
    assert observed["env"]["WORLD_SIZE"] is None


@pytest.mark.parametrize("arguments", [[], ["--print-config"]], ids=["training", "print-config"])
def test_fake_communication_uses_the_native_backend_option(tmp_path, arguments):
    project, env, capture, _ = _startup(tmp_path)
    env["COMM_BACKEND"] = "fake"

    subprocess.run(["bash", str(project / "scripts/run_train.sh"), *arguments], env=env, check=True)

    observed = json.loads(capture.read_text())
    assert observed["argv"] == [
        "-m",
        "torchtitan_npu.train",
        "--module",
        "my_recipes",
        "--config",
        "my_config",
        "--comm-backend",
        "fake",
        *arguments,
    ]


def test_multi_node_startup_keeps_topology_separate_from_the_recipe(tmp_path):
    project, env, capture, _ = _startup(tmp_path)
    env.update(
        NGPU="4", NNODES="2", MASTER_ADDR="192.0.2.1", NODE_RANK="1", LOCAL_HOST="192.0.2.2", Network_Interface="eth0"
    )

    subprocess.run(
        ["bash", str(project / "scripts/run_train_multinodes.sh"), "--resume-step", "2"], env=env, check=True
    )

    observed = json.loads(capture.read_text())
    for option in ("--nnodes=2", "--node_rank=1", "--nproc_per_node=4", "--master_addr=192.0.2.1"):
        assert option in observed["argv"]
    assert observed["argv"][-2:] == ["--resume-step", "2"]
    assert observed["env"]["MODULE"] == "my_recipes"
    assert observed["env"]["CONFIG"] == "my_config"


def test_multi_node_rank_detection_uses_the_selected_network_interface(tmp_path):
    project, env, capture, _ = _startup(tmp_path)
    interface = tmp_path / "bin/ip"
    interface.write_text('#!/usr/bin/env bash\necho "    inet 192.0.2.2/24 scope global training"\n')
    interface.chmod(0o755)
    env.update(Network_Interface="training", NODE_IPS="192.0.2.1,192.0.2.2")

    subprocess.run(["bash", str(project / "scripts/run_train_multinodes.sh")], env=env, check=True)

    observed = json.loads(capture.read_text())
    assert "--nnodes=2" in observed["argv"]
    assert "--node_rank=1" in observed["argv"]
