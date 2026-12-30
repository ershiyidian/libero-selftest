from dataclasses import dataclass
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class Limits:
    task_limit_mib: int = 18432
    stop_mib: int = 16384
    device_reserve_mib: int = 1024


def _mib(value: str) -> int:
    fields = value.split()
    if len(fields) != 2 or fields[1] != "MiB":
        raise ValueError(f"NVIDIA SMI did not return a valid MiB value: {value}")
    return int(fields[0])


def snapshot(gpus: list[int], owned_pids: set[int]) -> list[dict]:
    completed = subprocess.run(
        ["nvidia-smi", "-q", "-x", "-i", ",".join(map(str, gpus))],
        check=True, text=True, capture_output=True, timeout=15,
    )
    root = ET.fromstring(completed.stdout)
    rows = []
    for gpu in root.findall("gpu"):
        framebuffer = gpu.find("fb_memory_usage")
        if framebuffer is None:
            raise ValueError("Missing GPU memory information")
        by_pid = {}
        for process in gpu.findall("./processes/process_info"):
            pid = int(process.findtext("pid"))
            used = _mib(process.findtext("used_memory"))
            by_pid[pid] = max(by_pid.get(pid, 0), used)
        rows.append({
            "gpu_uuid": gpu.findtext("uuid"),
            "total_mib": _mib(framebuffer.findtext("total")),
            "used_mib": _mib(framebuffer.findtext("used")),
            "free_mib": _mib(framebuffer.findtext("free")),
            "task_mib": sum(m for pid, m in by_pid.items() if pid in owned_pids),
            "owned_gpu_pids": [pid for pid in by_pid if pid in owned_pids],
        })
    if len(rows) != len(gpus):
        raise ValueError("Returned GPU count does not match configuration")
    return rows


def violation(row: dict, limits: Limits) -> str | None:
    if row["task_mib"] >= limits.stop_mib:
        return "Job reached its early-stop memory threshold"
    if row["free_mib"] < limits.device_reserve_mib:
        return "Insufficient free memory on GPU"
    return None


def allocator_cap(limit_mib: int, device: int = 0) -> None:
    import torch
    if limit_mib <= 0:
        raise ValueError("Per-process memory budget must be positive")
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = limit_mib * 1024 ** 2 / total
    if fraction >= 1:
        raise ValueError("Per-process memory budget cannot consume the entire GPU")
    torch.cuda.memory.set_per_process_memory_fraction(fraction, device=device)
