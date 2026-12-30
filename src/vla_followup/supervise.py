from pathlib import Path
import os
import json
import signal
import subprocess
import time
import psutil

from .io import write_json
from .memory import Limits, snapshot, violation


def _stop(child: subprocess.Popen) -> None:
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait()
        return
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def run(command: list[str], *, gpus: list[int], output: Path,
        limits: Limits, wall_seconds: float | None = None, interval: float = 0.5) -> int:
    if not command or len(set(gpus)) != len(gpus) or interval <= 0:
        raise ValueError("Requires command, unique GPU indices, and positive sampling interval")
    if not 0 < limits.stop_mib < limits.task_limit_mib:
        raise ValueError("Early-stop threshold must be below the job memory budget")
    output.mkdir(parents=True, exist_ok=False)
    start_snapshot = snapshot(gpus, set())
    if any(r["free_mib"] < limits.stop_mib + limits.device_reserve_mib for r in start_snapshot):
        raise RuntimeError("Insufficient free GPU memory before launch; no other processes were terminated")
    environment = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[key] = "1"
    environment["VLA_FOLLOWUP_SUPERVISED"] = "1"
    started = time.monotonic()
    sample_count = 0
    reason = None
    peak = {}
    child = None
    try:
        with (output / "process.log").open("w", encoding="utf-8") as log, \
             (output / "memory_samples.jsonl").open("w", encoding="utf-8") as samples:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, env=environment,
                                     start_new_session=True)
            parent = psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    pids = {child.pid} | {p.pid for p in parent.children(recursive=True)}
                except psutil.NoSuchProcess:
                    if child.poll() is not None:
                        break
                    raise
                current = snapshot(gpus, pids)
                elapsed = time.monotonic() - started
                samples.write(json.dumps({"elapsed_seconds": elapsed, "devices": current}) + "\n")
                samples.flush()
                sample_count += 1
                for row in current:
                    uuid = row["gpu_uuid"]
                    peak[uuid] = max(peak.get(uuid, 0), row["task_mib"])
                    reason = violation(row, limits) or reason
                if wall_seconds is not None and elapsed >= wall_seconds:
                    reason = "Reached explicit wall-time limit"
                if reason:
                    _stop(child)
                    break
                time.sleep(interval)
            code = child.wait()
    finally:
        if child is not None:
            _stop(child)
        write_json(output / "resources.json", {
            "command": command, "gpu_ids": gpus,
            "wall_seconds": time.monotonic() - started,
            "peak_task_mib": peak, "stop_reason": reason,
            "returncode": child.returncode if child is not None else None,
            "sample_count": sample_count,
            "samples_path": str(output / "memory_samples.jsonl"),
            "scope": "Periodic sampling and early stopping; does not provide driver-level isolation or control other processes.",
        })
    if reason:
        raise RuntimeError(reason)
    if code:
        raise subprocess.CalledProcessError(code, command)
    return code
