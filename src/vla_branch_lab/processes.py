"""Small subprocess supervisor shared by independent evaluation and training jobs."""
from pathlib import Path
import os
import subprocess
import time


def run_processes(commands: list[tuple[list[str], Path]], poll_seconds=.25):
    processes, streams = [], []
    environment = os.environ.copy()
    for name, value in (("OMP_NUM_THREADS", "2"), ("OPENBLAS_NUM_THREADS", "1"),
                        ("MKL_NUM_THREADS", "2"), ("NUMBA_NUM_THREADS", "2")):
        environment.setdefault(name, value)
    try:
        for command, path in commands:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open("a", buffering=1)
            streams.append(stream)
            processes.append(subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=environment))
        while True:
            statuses = [p.poll() for p in processes]
            failed = [(i,code) for i,code in enumerate(statuses) if code not in (None,0)]
            if failed:
                raise RuntimeError(f"Child processes failed: {failed}; inspect their individual logs")
            if all(code == 0 for code in statuses):
                return
            time.sleep(poll_seconds)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill();process.wait()
        for stream in streams:
            stream.close()
