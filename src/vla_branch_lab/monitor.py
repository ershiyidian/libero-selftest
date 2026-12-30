"""Owned, continuously sampled whole-board telemetry; no process-energy claims."""
from __future__ import annotations
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
import csv
import math
import subprocess
import threading
import time
import numpy as np
from .io import atomic_json

FIELDS = ["index", "uuid", "memory.used", "utilization.gpu", "power.draw", "temperature.gpu"]
COLUMNS = ["monotonic_seconds", "utc", "gpu", "uuid", "memory_used_mib", "utilization_percent",
           "power_w", "temperature_c"]


def samples(gpus: list[int]) -> list[dict]:
    result = subprocess.run(["nvidia-smi", "-i", ",".join(map(str, gpus)),
                             "--query-gpu=" + ",".join(FIELDS), "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True, timeout=10)
    rows = []
    for cells in csv.reader(result.stdout.splitlines()):
        if len(cells) != len(FIELDS):
            raise ValueError("Unexpected nvidia-smi telemetry columns")
        index, identifier, *numbers = [x.strip() for x in cells]
        values = []
        for value in numbers:
            try:
                number = float(value)
                values.append(number if math.isfinite(number) else None)
            except ValueError:
                values.append(None)
        rows.append(dict(zip(COLUMNS, [time.monotonic(), datetime.now(timezone.utc).isoformat(),
                                      int(index), identifier, *values])))
    if {row["gpu"] for row in rows} != set(gpus):
        raise ValueError("GPU telemetry did not return every requested physical device")
    return rows


class GPUMonitor(AbstractContextManager):
    def __init__(self, directory: Path, gpus: list[int], interval: float = 2.):
        if not gpus or len(set(gpus)) != len(gpus) or not math.isfinite(interval) or interval <= 0:
            raise ValueError("Monitoring requires distinct GPUs and a positive interval")
        self.directory, self.gpus, self.interval = Path(directory), gpus, interval
        self.stop = threading.Event()
        self.rows, self.errors = [], []
        self.thread = None

    def _sample(self, writer, stream):
        try:
            rows = samples(self.gpus)
            writer.writerows(rows)
            stream.flush()
            self.rows.extend(rows)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.errors.append({"utc": datetime.now(timezone.utc).isoformat(), "error": str(exc)})

    def _loop(self):
        with self.path.open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            while not self.stop.is_set():
                self._sample(writer, stream)
                self.stop.wait(self.interval)
            self._sample(writer, stream)

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
        self.path = self.directory / f"gpu_{stamp}.csv"
        self.start = time.monotonic()
        self.thread = threading.Thread(target=self._loop, name="gpu-monitor", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        end = time.monotonic()
        self.stop.set()
        self.thread.join(timeout=25)
        result = summarize_samples(self.rows, self.gpus, self.start, end, self.interval)
        if self.thread.is_alive():
            for device in result["devices"]:
                device["coverage_adequate"] = False
                device["observed_board_joules"] = None
        result.update({"csv": str(self.path), "errors": self.errors,
                       "thread_finished": not self.thread.is_alive(), "experiment_raised": exc is not None})
        atomic_json(self.path.with_suffix(".json"), result)
        return False


def summarize_samples(rows, gpus, start, end, interval):
    output = []
    for gpu in gpus:
        data = sorted((r for r in rows if r["gpu"] == gpu), key=lambda r: r["monotonic_seconds"])
        times = np.asarray([r["monotonic_seconds"] for r in data])
        boundary = (len(times) >= 2 and times[0] <= start + 2 * interval + 1
                    and times[-1] >= end - 2 * interval - 1)
        maximum_gap = float(np.diff(times).max()) if len(times) > 1 else None
        complete = bool(boundary and maximum_gap <= max(3 * interval, 3))
        power_available = bool(data) and all(r.get("power_w") is not None for r in data)
        # Integrate only the observed range. Never extrapolate missing end segments.
        joules = float(np.sum((np.asarray([r["power_w"] for r in data])[1:] + np.asarray([r["power_w"] for r in data])[:-1]) * np.diff(times) / 2)) if complete and power_available else None
        output.append({"gpu": gpu, "sample_count": len(data), "coverage_adequate": complete,
                       "maximum_sample_gap_seconds": maximum_gap, "observed_board_joules": joules,
                       "observed_seconds": float(times[-1] - times[0]) if len(times) > 1 else 0.,
                       "boundary_window_seconds": 2 * interval + 1})
    return {"scope": "whole_board_including_other_processes", "requested_seconds": end-start,
            "energy_interval": "first_to_last_observed_sample_only", "devices": output}
