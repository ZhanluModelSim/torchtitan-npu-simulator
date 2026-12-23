# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Owned process execution and isolated SSH/container experiments."""

import hashlib
import io
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any


def _remote(target: dict[str, Any]) -> bool:
    return target.get("kind", target.get("type", "local")) == "ssh"


def _ssh(target: dict[str, Any], argv: list[str], *, container: bool = False) -> list[str]:
    host = target.get("host")
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9_.@-]+", host) or host.startswith("-"):
        raise ValueError("target.host must be a concrete SSH hostname or alias")
    if container:
        # The container belongs to the experiment; there is no default to fall back to.
        name = target.get("container")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError("Remote execution requires an explicit target.container")
        setup = target.get("setup_argv", [])
        if not isinstance(setup, list) or any(not isinstance(arg, str) or "\0" in arg for arg in setup):
            raise ValueError("target.setup_argv must be a list of command arguments")
        argv = ["docker", "exec", "-i", name, *setup, *argv]
    options = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    control_path = os.environ.get("TUNER_SSH_CONTROL_PATH")
    if control_path:
        parent = Path(control_path).parent
        if (
            not parent.is_absolute()
            or not parent.is_dir()
            or parent.is_symlink()
            or parent.stat().st_uid != os.getuid()
            or parent.stat().st_mode & 0o077
        ):
            raise ValueError("TUNER_SSH_CONTROL_PATH requires an existing absolute directory owned by the caller")
        options.extend(
            [
                "-o",
                "ControlMaster=auto",
                "-o",
                "ControlPersist=60",
                "-o",
                f"ControlPath={control_path}",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
            ]
        )
    return [*options, host, shlex.join(argv)]


def _capture(argv: list[str], *, cwd: Path | None = None, timeout: float = 20) -> dict[str, Any]:
    try:
        result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except subprocess.TimeoutExpired as exc:
        return {"returncode": -1, "stdout": "", "stderr": f"Command timed out after {exc.timeout:g}s"}
    except OSError as exc:
        return {"returncode": -1, "stdout": "", "stderr": str(exc)}


def _deadline(timeout: float) -> float:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Operation timeout must be positive and finite")
    return time.monotonic() + timeout


def _capture_readonly(argv: list[str], *, timeout: float = 20) -> dict[str, Any]:
    """Retry transient SSH transport failures only for explicitly read-only probes."""
    deadline = _deadline(timeout)
    result: dict[str, Any] = {}
    for attempt in range(3):
        result = _capture(argv, timeout=_remaining(deadline))
        if result["returncode"] != 255 or argv[0] != "ssh":
            break
        if attempt < 2:
            time.sleep(min(0.25, _remaining(deadline)))
    return result


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RuntimeError("Operation time budget exhausted")
    return remaining


def _proc_identity(pid: int) -> dict[str, Any] | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "start_time": fields[19], "pgid": int(fields[2]), "uid": Path(f"/proc/{pid}").stat().st_uid}
    except (OSError, ValueError, IndexError):
        return None


def _matches(identity: dict[str, Any]) -> bool:
    actual = _proc_identity(identity["pid"])
    return actual is not None and all(actual.get(key) == identity.get(key) for key in actual)


def _owned_descendants(identity: dict[str, Any]) -> list[dict[str, Any]]:
    """Find token-bearing workers even when torchrun creates separate sessions."""
    token = identity.get("ownership_token")
    if not token or identity.get("uid") != os.getuid():
        return []
    marker = f"TUNER_OWNERSHIP_TOKEN={token}".encode()
    descendants = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != identity["uid"] or marker not in (entry / "environ").read_bytes().split(b"\0"):
                continue
            actual = _proc_identity(int(entry.name))
            if actual is not None and (entry / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z":
                descendants.append(actual)
        except (OSError, ValueError, IndexError):
            continue
    return descendants


def _alive_local(identity: dict[str, Any]) -> bool:
    if not _matches(identity) or identity.get("uid") != os.getuid():
        return bool(_owned_descendants(identity))
    try:
        running = Path(f"/proc/{identity['pid']}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        return running or bool(_owned_descendants(identity))
    except OSError:
        return bool(_owned_descendants(identity))


def identity_alive(identity_file: Path, *, timeout: float = 20) -> bool:
    """Determine whether a matching worker is alive without restarting it."""
    if not identity_file.is_file():
        return False
    identity = json.loads(identity_file.read_text(encoding="utf-8"))
    if identity.get("remote_identity"):
        result = _capture_readonly(
            _remote_python(identity["target"], "alive", {"identity": identity["remote_identity"]}), timeout=timeout
        )
        if result["returncode"] != 0:
            raise RuntimeError("Cannot determine remote worker identity; refusing duplicate launch")
        alive = json.loads(result["stdout"]).get("alive")
        if not isinstance(alive, bool):
            raise RuntimeError("Remote worker identity is missing; completion remains unknown")
        return alive
    return _alive_local(identity)


def _stop_local(identity: dict[str, Any]) -> dict[str, Any]:
    root_owned = (
        _matches(identity) and identity.get("pgid") == identity.get("pid") and identity.get("uid") == os.getuid()
    )
    descendants = _owned_descendants(identity)
    if not root_owned and not descendants:
        return {"status": "not_owned", "pid": identity.get("pid")}
    try:
        if root_owned:
            with suppress(ProcessLookupError):
                os.killpg(identity["pgid"], signal.SIGTERM)
        for descendant in descendants:
            if _matches(descendant):
                with suppress(ProcessLookupError):
                    os.kill(descendant["pid"], signal.SIGTERM)
        deadline = time.monotonic() + 2
        while _alive_local(identity) and time.monotonic() < deadline:
            time.sleep(0.05)
        if root_owned and _matches(identity):
            with suppress(ProcessLookupError):
                os.killpg(identity["pgid"], signal.SIGKILL)
        for descendant in _owned_descendants(identity):
            if _matches(descendant):
                with suppress(ProcessLookupError):
                    os.kill(descendant["pid"], signal.SIGKILL)
        return {"status": "stopped", "pid": identity["pid"], "descendant_pids": [p["pid"] for p in descendants]}
    except ProcessLookupError:
        return {"status": "already_exited", "pid": identity["pid"]}
    except PermissionError as error:
        return {"status": "stop_failed", "pid": identity["pid"], "reason": str(error)}


def _remote_python(target: dict[str, Any], operation: str, payload: dict[str, Any]) -> list[str]:
    # Execute the same implementation remotely; no torch/device imports are needed.
    source = Path(__file__).read_text(encoding="utf-8")
    dispatch = (
        "\n_payload=json.loads(sys.argv[1])\n"
        "if sys.argv[2]=='run':\n"
        " print(json.dumps(_run_local(**_payload)))\n"
        "elif sys.argv[2]=='stop':\n"
        " print(json.dumps(_stop_local(json.loads(Path(_payload['identity']).read_text()))))\n"
        "elif sys.argv[2]=='alive':\n"
        " p=Path(_payload['identity']); "
        "print(json.dumps({'alive':_alive_local(json.loads(p.read_text())) if p.is_file() else None}))\n"
    )
    return _ssh(
        target,
        [target.get("python", "python3"), "-c", source + dispatch, json.dumps(payload), operation],
        container=True,
    )


def _staging_root(target: dict[str, Any]) -> Path:
    root = Path(target.get("staging_root", "/tmp/model-training-tuner"))
    if (
        not root.is_absolute()
        or ".." in root.parts
        or root.name not in {"model-training-tuner", ".model-training-tuner"}
    ):
        raise ValueError("staging_root must be an absolute dedicated model-training-tuner directory")
    return root


def _isolated_path(target: dict[str, Any], path: str) -> bool:
    value = Path(path)
    root = _staging_root(target)
    return (
        value.is_absolute()
        and ".." not in value.parts
        and value.is_relative_to(root)
        and len(value.relative_to(root).parts) >= 2
    )


def stop_owned(identity_file: Path) -> dict[str, Any]:
    """Terminate only a process whose stored PID, start time, PGID and UID match."""
    if not identity_file.is_file():
        return {"status": "not_running"}
    identity = json.loads(identity_file.read_text(encoding="utf-8"))
    if identity.get("remote_identity"):
        result = _capture(_remote_python(identity["target"], "stop", {"identity": identity["remote_identity"]}))
        try:
            return json.loads(result["stdout"])
        except ValueError:
            return {"status": "remote_stop_failed", "details": result}
    return _stop_local(identity)


def _run_local(
    argv: list[str],
    cwd: str,
    env: dict[str, str],
    stdout: str,
    timeout: float,
    identity_file: str,
    stderr: str | None = None,
) -> dict[str, Any]:
    if env.get("TRAIN_FILE") == "tuner.training_entry" and env.get("TUNER_RUN_DIR") and env.get("PET_LOG_DIR"):
        # Resolve on the worker host, including symlinks unavailable to a remote coordinator.
        try:
            if not Path(env["PET_LOG_DIR"]).resolve().is_relative_to(Path(env["TUNER_RUN_DIR"]).resolve()):
                raise ValueError("PET_LOG_DIR resolves outside the current run output directory")
        except (OSError, RuntimeError, ValueError) as error:
            return {
                "status": "unverified",
                "reason": str(error),
                "returncode": None,
                "elapsed_seconds": 0,
                "owned_worker_exit_confirmed": True,
            }
    output_path, identity_path = Path(stdout), Path(identity_file)
    error_path = Path(stderr) if stderr is not None else None
    if error_path is not None:
        if error_path.resolve() == output_path.resolve():
            raise ValueError("Separate stdout and stderr require different paths")
        error_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if env.get("TUNER_CANCEL_FILE") and Path(env["TUNER_CANCEL_FILE"]).exists():
        return {"status": "cancelled", "returncode": None, "elapsed_seconds": 0}
    with ExitStack() as stack:
        handle = stack.enter_context(output_path.open("w", encoding="utf-8"))
        errors = stack.enter_context(error_path.open("w", encoding="utf-8")) if error_path else subprocess.STDOUT
        ownership_token = uuid.uuid4().hex
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env={**os.environ, **env, "TUNER_OWNERSHIP_TOKEN": ownership_token},
            stdout=handle,
            stderr=errors,
            start_new_session=True,
        )
        identity = _proc_identity(process.pid)
        if identity is None:
            # A process may complete before /proc can be sampled; never invent its identity.
            process.wait(timeout=timeout)
            identity = {"pid": process.pid, "uid": os.getuid(), "ownership_token": ownership_token}
            identity_path.write_text(json.dumps(identity), encoding="utf-8")
        else:
            identity["ownership_token"] = ownership_token
            identity_path.write_text(json.dumps(identity), encoding="utf-8")
        status = "completed"
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            status = "timeout"
            if identity is not None:
                _stop_local(identity)
            process.wait(timeout=5)
        except BaseException:
            if identity is not None:
                _stop_local(identity)
            process.wait(timeout=5)
            raise
        orphaned = _owned_descendants(identity) if identity is not None else []
        cleanup = _stop_local(identity) if orphaned and identity is not None else None
        exit_confirmed = not _alive_local(identity) if identity is not None else not orphaned
    return {
        "returncode": process.returncode,
        "status": status
        if status != "completed"
        else "completed"
        if process.returncode == 0 and not orphaned
        else "failed",
        "orphaned_descendant_pids": [p["pid"] for p in orphaned],
        "ownership_cleanup": cleanup,
        "owned_worker_exit_confirmed": exit_confirmed,
        "reason": "Launcher exited while owned descendants remained"
        if orphaned
        else f"Command exceeded its {timeout:g}-second timeout"
        if status == "timeout"
        else f"Command exited with status {process.returncode}"
        if process.returncode != 0
        else None,
        "elapsed_seconds": time.monotonic() - started,
        "pid": process.pid,
        "stdout": str(output_path),
        **({"stderr": str(error_path)} if error_path is not None else {}),
        "identity_file": str(identity_path),
    }


def run_command(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdout: Path,
    timeout: float,
    identity_file: Path,
    target: dict[str, Any] | None = None,
    stderr: Path | None = None,
) -> dict[str, Any]:
    """Run argv without a shell, persisting identity before waiting for completion."""
    if not argv or not all(isinstance(arg, str) for arg in argv) or timeout <= 0:
        raise ValueError("argv must be nonempty strings and timeout positive")
    if stderr is not None and stderr.resolve() == stdout.resolve():
        raise ValueError("Separate stdout and stderr require different paths")
    deadline = _deadline(timeout)
    if identity_alive(identity_file, timeout=_remaining(deadline)):
        return {
            "status": "blocked",
            "returncode": None,
            "elapsed_seconds": 0,
            "reason": "Owned worker already alive",
            "owned_worker_exit_confirmed": False,
        }
    target = target or {"kind": "local"}
    resources = check_resources(target, cwd, timeout=_remaining(deadline))
    if resources["status"] != "ready":
        return {
            "status": "blocked",
            "returncode": None,
            "elapsed_seconds": 0,
            "owned_worker_exit_confirmed": True,
            "reason": resources.get("reason") or "Target devices are occupied by verified processes",
            "resources": resources,
        }
    if not _remote(target):
        return _run_local(
            argv,
            str(cwd),
            env,
            str(stdout),
            _remaining(deadline),
            str(identity_file),
            stderr=str(stderr) if stderr is not None else None,
        )
    if env.get("TUNER_CANCEL_FILE") and Path(env["TUNER_CANCEL_FILE"]).exists():
        return {"status": "cancelled", "returncode": None, "elapsed_seconds": 0}
    remote_root = target.get("staged_path", str(cwd))
    if not _isolated_path(target, remote_root):
        raise ValueError("Remote runs require an isolated staged_path")
    remote_identity = f"{remote_root}/.tuner-process-{uuid.uuid4().hex}.json"
    remote_stdout = f"{remote_root}/.tuner-stdout-{uuid.uuid4().hex}.log"
    remote_stderr = f"{remote_root}/.tuner-stderr-{uuid.uuid4().hex}.log" if stderr is not None else None
    identity_file.parent.mkdir(parents=True, exist_ok=True)
    identity_file.write_text(
        json.dumps(
            {
                "target": target,
                "remote_identity": remote_identity,
                "remote_stdout": remote_stdout,
                **({"remote_stderr": remote_stderr} if remote_stderr is not None else {}),
            }
        ),
        encoding="utf-8",
    )
    payload = {
        "argv": argv,
        "cwd": remote_root,
        "env": env,
        "stdout": remote_stdout,
        "timeout": _remaining(deadline),
        "identity_file": remote_identity,
        **({"stderr": remote_stderr} if remote_stderr is not None else {}),
    }
    result: dict[str, Any] = {}
    try:
        result = _capture(_remote_python(target, "run", payload), timeout=_remaining(deadline) + 5)
        if result["returncode"] != 0:
            raise ValueError("Remote command transport did not complete")
        metadata = json.loads(result["stdout"])
    except (ValueError, OSError):
        stopped = stop_owned(identity_file)
        code = result.get("returncode")
        reason = (
            f"Remote execution returned status {code}; completion metadata unavailable"
            if code is not None
            else "Remote completion metadata unavailable"
        )
        metadata = {"status": "remote_failed", "returncode": -1, "reason": reason, "details": result, "stop": stopped}
    streams = [("stdout", remote_stdout, stdout)]
    if remote_stderr is not None and stderr is not None:
        streams.append(("stderr", remote_stderr, stderr))
    log_deadline = time.monotonic() + 30 if metadata["status"] == "remote_failed" else deadline
    for name, remote_path, local_path in streams:
        try:
            log = _capture_readonly(
                _ssh(target, ["cat", remote_path], container=True),
                timeout=min(30, max(0.01, log_deadline - time.monotonic())),
            )
        except (OSError, ValueError, RuntimeError) as error:
            log = {"returncode": -1, "stdout": "", "stderr": str(error)}
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if log["returncode"] == 0:
            local_path.write_text(log["stdout"], encoding="utf-8")
        else:
            metadata[f"{name}_fetch_error"] = log
            if metadata["status"] != "remote_failed":
                metadata.setdefault("execution_status", metadata["status"])
                if metadata["status"] == "completed":
                    metadata.update(status="unverified", reason=f"Cannot retrieve the remote {name} log")
        metadata.update({name: str(local_path), f"remote_{name}": remote_path})
    metadata["identity_file"] = str(identity_file)
    return metadata


def _npu_processes(output: str) -> list[dict[str, int]] | None:
    explicitly_empty = "No running processes" in output
    if not re.search(r"Process\s+(?:id|ID)", output) and not explicitly_empty:
        return None
    rows = []
    inventory = _npu_inventory(output)
    in_process_table = False
    for line in output.splitlines():
        if re.search(r"Process\s+(?:id|ID)", line):
            in_process_table = True
        if not in_process_table:
            continue
        match = re.match(r"\s*\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|", line)
        if match:
            board, chip = int(match[1]), int(match[2])
            rows.append({"device": inventory.get((board, chip), board), "chip": chip, "pid": int(match[3])})
            continue
        match = re.match(r"\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", line)
        if match:
            rows.append({"device": int(match[1]), "chip": 0, "pid": int(match[2])})
    return rows if rows or explicitly_empty else None


def _host_capture(target: dict[str, Any], argv: list[str], *, timeout: float = 20) -> dict[str, Any]:
    return _capture(_ssh(target, argv) if _remote(target) else argv, timeout=timeout)


def _placeholder_cmdline(args: list[str]) -> bool:
    if not args or not re.fullmatch(r"python(?:[0-9.]+)?", Path(args[0]).name):
        return False
    index = 1
    while index < len(args) and args[index] in {"-u", "-B", "-O", "-OO", "-s", "-S", "-E", "-I"}:
        index += 1
    return index < len(args) and Path(args[index]).name == "auto_occupy_worker.py"


def _npu_inventory(output: str) -> dict[tuple[int, int], int]:
    """Map the process table's board/chip pair to the physical visibility ID."""
    inventory: dict[tuple[int, int], int] = {}
    if "Phy-ID" not in output:
        return inventory
    board = None
    for line in output.splitlines():
        if re.search(r"Process\s+(?:id|ID)", line):
            break
        columns = [column.strip() for column in line.split("|") if column.strip()]
        if len(columns) < 2:
            continue
        health = re.match(r"(\d+)\s+\S+", columns[0])
        if health and columns[1] in {"OK", "Warning", "Alarm", "Critical"}:
            board = int(health[1])
            continue
        pair = re.fullmatch(r"(\d+)\s+(\d+)", columns[0])
        if pair and board is not None:
            inventory[(board, int(pair[1]))] = int(pair[2])
    return inventory


def _npu_memory(output: str) -> dict[int, dict[str, int]]:
    memory: dict[int, dict[str, int]] = {}
    inventory = _npu_inventory(output)
    device: int | None = None
    for line in output.splitlines():
        if re.search(r"Process\s+(?:id|ID)", line):
            break
        columns = [column.strip() for column in line.split("|") if column.strip()]
        if len(columns) < 2:
            continue
        health = re.match(r"(\d+)\s+\S+", columns[0])
        separate_model = (
            columns[0].isdigit() and len(columns) >= 3 and columns[2] in {"OK", "Warning", "Alarm", "Critical"}
        )
        if separate_model:
            device = int(columns[0])
            continue
        if health and columns[1] in {"OK", "Warning", "Alarm", "Critical"}:
            device = int(health[1])
            continue
        usage = re.search(r"(\d+)\s*/\s*(\d+)\s*$", columns[-1])
        if usage and device is not None and int(usage[2]) > 0:
            pair = re.fullmatch(r"(\d+)\s+(\d+)", columns[0])
            physical = inventory.get((device, int(pair[1])), device) if pair else device
            memory[physical] = {"used_mb": int(usage[1]), "total_mb": int(usage[2])}
    return memory


def check_resources(target: dict[str, Any], repo: Path, *, timeout: float = 20) -> dict[str, Any]:
    """Check host NPU ownership. The check only reads; releasing a device is the scheduler's task."""
    del repo
    deadline = _deadline(timeout)
    if not target.get("require_npu", _remote(target)):
        return {"status": "ready", "npu": "not_requested"}
    devices = target.get("devices")
    if not isinstance(devices, list) or not devices or not all(isinstance(item, int) and item >= 0 for item in devices):
        return {"status": "blocked", "reason": "Explicit target.devices is required for NPU runs"}
    result = _host_capture(target, ["npu-smi", "info"], timeout=_remaining(deadline))
    rows = _npu_processes(result["stdout"]) if result["returncode"] == 0 else None
    if rows is None:
        return {"status": "blocked", "reason": "NPU process table is unavailable or unrecognized", "npu_smi": result}
    memory = _npu_memory(result["stdout"])
    if any(device not in memory for device in devices):
        return {
            "status": "blocked",
            "reason": "Requested device or HBM memory capacity not confirmed",
            "devices": devices,
            "memory": memory,
            "npu_smi": result,
        }
    blockers, placeholders = [], []
    for row in rows:
        if row["device"] not in devices:
            continue
        pid = row["pid"]
        # A process is classified by its command line only; nothing is signalled here, because
        # the same name does not prove that a process belongs to this experiment.
        command = _host_capture(target, ["cat", f"/proc/{pid}/cmdline"], timeout=_remaining(deadline))
        args = command["stdout"].split("\x00")
        entry = {**row, "cmdline": args, "identity_verified": command["returncode"] == 0 and any(args)}
        if entry["identity_verified"] and _placeholder_cmdline(args):
            placeholders.append(entry)
        else:
            blockers.append(entry)
    if placeholders:
        return {
            "status": "blocked",
            "reason": "Target devices are held by automatic placeholders; release them with the scheduler",
            "placeholders": placeholders,
            "blockers": blockers,
            "npu_smi": result,
        }
    if any(
        device not in memory or memory[device]["used_mb"] > target.get("max_idle_memory_mb", 1024) for device in devices
    ):
        return {
            "status": "blocked",
            "reason": "Device memory is not confirmed idle",
            "memory": memory,
            "blockers": blockers,
            "npu_smi": result,
        }
    return {
        "status": "blocked" if blockers else "ready",
        "reason": "Target device process identity is unverified; wait and recheck"
        if any(row.get("identity_verified") is False for row in blockers)
        else "Target devices are occupied by verified processes"
        if blockers
        else None,
        "blockers": blockers,
        "npu_smi": result,
    }


def inspect_target(target: dict[str, Any], repo: Path, *, timeout: float = 20) -> dict[str, Any]:
    """Inspect versions without importing torch or modifying the remote checkout."""
    deadline = _deadline(timeout)
    package_script = (
        "import json,sys,re,importlib.metadata as m; "
        "names=['torch','torch-npu','torchtitan','torchtitan-npu','torchao','torchao-npu','triton','tilelang',"
        "'attn-gym','cann-ops-nn','cann-ops-transformer']; "
        "installed={re.sub(r'[-_.]+','-',d.metadata['Name']).lower():d.version for d in m.distributions()}; "
        "print(json.dumps({'python':sys.version,'packages':{n:installed.get(n) for n in names}}))"
    )
    hardware_script = (
        "import json,platform,pathlib,os\n"
        "p=pathlib.Path('/proc/cpuinfo'); cpu=p.read_text() if p.exists() else ''\n"
        "model=next((s.split(':',1)[1].strip() for s in cpu.splitlines() "
        "if s.startswith('model name')),platform.processor())\n"
        "m=pathlib.Path('/proc/meminfo'); memory=m.read_text().splitlines()[0] if m.exists() else None\n"
        "print(json.dumps({'machine':platform.machine(),'kernel':platform.release(),'cpu_model':model,"
        "'cpu_count':os.cpu_count(),'memory_total':memory}))"
    )
    topology_script = (
        "import json,pathlib\n"
        "def text(p):\n"
        " try: return p.read_text().strip()\n"
        " except OSError: return None\n"
        "nodes={p.name:text(p/'cpulist') "
        "for p in sorted(pathlib.Path('/sys/devices/system/node').glob('node[0-9]*'))}\n"
        "pci={p.name:{k:text(p/k) for k in ['vendor','device','numa_node','local_cpulist']} "
        "for p in sorted(pathlib.Path('/sys/bus/pci/devices').glob('*'))}\n"
        "print(json.dumps({'numa_cpus':nodes,'pci':pci}))"
    )
    runtime_script = (
        "import json,pathlib,os\n"
        "roots=[pathlib.Path('/usr/local/Ascend/ascend-toolkit/latest'),pathlib.Path('/usr/local/Ascend/driver')]\n"
        "roots.extend([pathlib.Path(os.environ[k]) for k in ['ASCEND_HOME_PATH','ASCEND_TOOLKIT_HOME'] "
        "if os.environ.get(k)])\n"
        "versions={}\n"
        "for root in roots:\n"
        " for p in [root/'version.cfg',root/'version.info',root/'ascend_toolkit_install.info']:\n"
        "  if p.is_file(): versions[str(p)]=p.read_text(errors='replace')\n"
        "print(json.dumps({'version_files':versions,'ascend_home':os.environ.get('ASCEND_HOME_PATH')}))"
    )
    environment_script = (
        "import json,os\n"
        "keys=['CANN_VERSION','LD_LIBRARY_PATH','PYTHONPATH','ASCEND_HOME_PATH','ASCEND_TOOLKIT_HOME',"
        "'HCCL_SOCKET_IFNAME','HCCL_RDMA_TC','HCCL_RDMA_SL','HCCL_CONNECT_TIMEOUT','HCCL_EXEC_TIMEOUT',"
        "'HCCL_BUFFSIZE','HCCL_DETERMINISTIC','HCCL_ALGO','HCCL_INTER_HCCS_DISABLE','HCCL_INTRA_ROCE_ENABLE',"
        "'OMP_NUM_THREADS','OMP_PROC_BIND','OMP_PLACES','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',"
        "'NUMEXPR_NUM_THREADS','TORCHINDUCTOR_NPU_BACKEND']\n"
        "print(json.dumps({'variables':{k:os.environ.get(k) for k in keys},"
        "'cpu_affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None}))"
    )
    directory = target.get("workspace") if _remote(target) else str(repo)
    if not isinstance(directory, str) or not directory.startswith("/"):
        raise ValueError("Remote inspection requires an absolute target.workspace")
    python = target.get("python", "python3") if _remote(target) else sys.executable
    commands = {
        "git": ["git", "-C", directory, "rev-parse", "HEAD"],
        "git_status": ["git", "-C", directory, "status", "--porcelain"],
        "software": [python, "-c", package_script],
        "runtime": [python, "-c", runtime_script],
        "environment": [python, "-c", environment_script],
    }
    facts = {}
    for name, argv in commands.items():
        facts[name] = _capture_readonly(
            _ssh(target, argv, container=True) if _remote(target) else argv, timeout=_remaining(deadline)
        )
    for name, script in (("hardware", hardware_script), ("topology", topology_script)):
        argv = ["python3" if _remote(target) else sys.executable, "-c", script]
        facts[name] = _capture_readonly(_ssh(target, argv) if _remote(target) else argv, timeout=_remaining(deadline))
    facts["target"] = target
    # Inspection never releases placeholders; execution performs the ownership guard.
    if target.get("require_npu", _remote(target)):
        argv = ["npu-smi", "info"]
        facts["npu_smi"] = _capture_readonly(
            _ssh(target, argv) if _remote(target) else argv, timeout=_remaining(deadline)
        )
        hardware = facts["hardware"]
        if hardware["returncode"] == 0:
            output = facts["npu_smi"]["stdout"]
            capacities = _npu_memory(output)
            models = {}
            for line in output.splitlines():
                match = re.match(r"\s*\|\s*(\d+)\s+(?:\|\s*)?(\S+)\s*\|\s*(?:OK|Warning|Alarm|Critical)\s*\|", line)
                if match:
                    models[int(match[1])] = match[2]
            values = json.loads(hardware["stdout"])
            inventory = _npu_inventory(output)
            if inventory:
                models = {physical: models[board] for (board, _), physical in inventory.items() if board in models}
            values["accelerators"] = {
                device: {"model": model, "total_memory_mb": capacities.get(device, {}).get("total_mb")}
                for device, model in models.items()
            }
            hardware["stdout"] = json.dumps(values)
    return facts


def _archive_code(repo: Path) -> bytes:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Cannot enumerate repository code for remote staging") from exc
    buffer = io.BytesIO()
    excluded = {".git", ".env", ".cache", ".ssh", "__pycache__", "outputs", "artifacts", "checkpoints", ".tuner"}
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for filename in sorted(set(result.stdout.decode().split("\x00")) - {""}):
            relative = Path(filename)
            source = repo / relative
            if relative.is_absolute() or ".." in relative.parts or any(part in excluded for part in relative.parts):
                continue
            if source.is_symlink() or not source.is_file():
                continue
            if source.name.startswith(".env") or source.name.lower() in {
                "credentials",
                "credentials.json",
                "secrets.json",
                "token.json",
                "id_rsa",
                "id_ed25519",
            }:
                continue
            if source.suffix.lower() in {".pem", ".key", ".pt", ".pth", ".safetensors", ".log", ".pyc"}:
                continue
            archive.add(source, arcname=filename, recursive=False)
    return buffer.getvalue()


def stage_remote(
    target: dict[str, Any],
    repo: Path,
    session_id: str,
    run_id: str,
    *,
    timeout: float = 120,
    seed_path: str | None = None,
) -> str:
    """Copy code to a new, exclusive directory, never the original workspace."""
    if not _remote(target):
        raise ValueError("stage_remote requires an SSH target")
    for identifier in (session_id, run_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier):
            raise ValueError("Session and run identifiers must be path-safe")
    destination = str(_staging_root(target) / session_id / run_id)
    script = (
        "import pathlib,sys,tarfile; p=pathlib.Path(sys.argv[1]); "
        "bad=any(q.is_symlink() for q in [p,*p.parents]); "
        "sys.exit('Symlinked staging path is forbidden') if bad else None; "
        "p.mkdir(parents=True,exist_ok=False); "
        "t=tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz'); t.extractall(p,filter='data')"
    )
    deadline = _deadline(timeout)
    payload = _archive_code(repo)
    if seed_path:
        if not _isolated_path(target, seed_path) or seed_path == destination:
            raise ValueError("Staging seed must be a different isolated run directory")
        manifest = []
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            for member in archive.getmembers():
                handle = archive.extractfile(member)
                if handle is None:
                    raise ValueError("Source archive contains a non-file")
                manifest.append(
                    {"path": member.name, "sha256": hashlib.sha256(handle.read()).hexdigest(), "mode": member.mode}
                )
        seed_script = """import hashlib,json,pathlib,sys,os
seed,dest=map(pathlib.Path,sys.argv[1:3]); manifest=json.load(sys.stdin)
if any(q.is_symlink() for p in (seed,dest) for q in (p,*p.parents)):
    sys.exit('Symlinked staging path is forbidden')
verified=[]
for row in manifest:
    relative=pathlib.Path(row['path'])
    if relative.is_absolute() or '..' in relative.parts:
        sys.exit('Unsafe source path')
    source=seed/relative
    if any(q.is_symlink() for q in (source,*source.parents)) or not source.is_file():
        sys.exit(66)
    content=source.read_bytes()
    if hashlib.sha256(content).hexdigest()!=row['sha256']:
        sys.exit(66)
    verified.append((relative,content,row['mode']))
dest.mkdir(parents=True,exist_ok=False)
for relative,content,mode in verified:
    output=dest/relative; output.parent.mkdir(parents=True,exist_ok=True)
    output.write_bytes(content); os.chmod(output,mode)
"""
        try:
            seeded = subprocess.run(
                _ssh(
                    target, [target.get("python", "python3"), "-c", seed_script, seed_path, destination], container=True
                ),
                input=json.dumps(manifest).encode(),
                capture_output=True,
                timeout=_remaining(deadline),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Remote seeded staging exceeded the operation budget") from exc
        if seeded.returncode == 0:
            return destination
        if seeded.returncode != 66:
            raise RuntimeError(f"Remote seeded staging failed: {seeded.stderr.decode(errors='replace')}")
        # A stale/incomplete seed never creates the new destination; upload instead.
    try:
        result = subprocess.run(
            _ssh(target, [target.get("python", "python3"), "-c", script, destination], container=True),
            input=payload,
            capture_output=True,
            timeout=_remaining(deadline),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Remote staging exceeded the operation budget") from exc
    if result.returncode:
        raise RuntimeError(f"Remote staging failed: {result.stderr.decode(errors='replace')}")
    return destination


def fetch_remote(target: dict[str, Any], remote_path: str, local_path: Path, *, timeout: float = 120) -> None:
    """Fetch isolated run artifacts with traversal and link protection."""
    deadline = _deadline(timeout)
    if not _remote(target) or not _isolated_path(target, remote_path):
        raise ValueError("Artifacts must reside in an isolated remote run directory")
    script = (
        "import pathlib,tarfile,sys; p=pathlib.Path(sys.argv[1]); "
        "bad=any(q.is_symlink() for q in [p,*p.parents]); "
        "sys.exit('Symlinked artifact path is forbidden') if bad else None; "
        "t=tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz'); "
        "[(t.add(f,arcname=str(f.relative_to(p)),recursive=False)) "
        "for f in p.rglob('*') if f.is_file() and not f.is_symlink()]; "
        "t.close()"
    )
    # Profiler archives can be multiple GB: stream to disk instead of retaining
    # both the compressed stdout and its decoded copy in coordinator memory.
    with tempfile.TemporaryFile() as spool:
        for attempt in range(3):
            spool.seek(0)
            spool.truncate()
            try:
                result = subprocess.run(
                    _ssh(target, [target.get("python", "python3"), "-c", script, remote_path], container=True),
                    stdout=spool,
                    stderr=subprocess.PIPE,
                    timeout=_remaining(deadline),
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Remote artifact fetch exceeded the operation budget") from exc
            if result.returncode != 255 or attempt == 2:
                break
            # Tar creation reads the isolated run only; retrying never starts a worker.
            time.sleep(min(0.25, _remaining(deadline)))
        if result.returncode:
            raise RuntimeError(f"Remote artifact fetch failed: {result.stderr.decode(errors='replace')}")
        local_path.mkdir(parents=True, exist_ok=True)
        spool.seek(0)
        with tarfile.open(fileobj=spool, mode="r:gz") as archive:
            for member in archive.getmembers():
                relative = Path(member.name)
                if relative.is_absolute() or ".." in relative.parts or not member.isfile():
                    raise ValueError("Unsafe remote artifact archive member")
            archive.extractall(local_path, filter="data")
