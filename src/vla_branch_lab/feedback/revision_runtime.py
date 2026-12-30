"""Small job dispatch through the project's existing subprocess supervisor."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import json
import sys
import time
from ..io import atomic_json, atomic_npz
from ..processes import run_processes
from .revision_config import RevisionConfig, SuiteSpec


def launch(cfg, jobs, gpus, operation):
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Specify distinct physical GPU IDs")
    if not jobs:
        raise ValueError("No jobs selected")
    directory = Path(cfg.output_root) / "execution" / f"{operation}_{time.time_ns()}"
    job_file = directory / "jobs.json"
    atomic_json(job_file, {"config": asdict(cfg), "jobs": jobs})
    commands = []
    count = min(len(gpus), len(jobs))
    for rank, gpu in enumerate(gpus[:count]):
        command = [sys.executable, "scripts/feedback.py", "_worker", "--jobs", str(job_file),
                   "--gpu", str(gpu), "--rank", str(rank), "--world-size", str(count)]
        commands.append((command, directory / f"worker_{rank}.log"))
    run_processes(commands)
    return directory


def _read_config(values):
    data = dict(values)
    data["suites"] = tuple(SuiteSpec(**row) for row in data["suites"])
    for key in ("train_states", "val_states", "eval_states", "displacement_axis", "points", "eval_conditions", "eval_policies"):
        data[key] = tuple(data[key])
    return RevisionConfig(**data)


def execute_worker(job_file, gpu, rank, world_size):
    # Device visibility and EGL selection precede every torch/robosuite import.
    from ..runtime import select_gpu
    select_gpu(gpu)
    payload = json.loads(Path(job_file).read_text())
    cfg = _read_config(payload["config"])
    from ..runtime import configure_torch
    from .revision_models import experiment_config
    configure_torch(experiment_config(cfg, cfg.suites[0]), cfg.seed)
    from .revision_jobs import execute_job
    for job in payload["jobs"][rank::world_size]:
        execute_job(cfg, job)
        print(json.dumps({"completed": job["kind"], "suite": job["suite"],
                          "identity": job.get("identity", job.get("name"))}), flush=True)


def publish_episode(directory, identity, summary, arrays, specification):
    directory = Path(directory)
    atomic_npz(directory / "trajectories" / (identity + ".npz"), **arrays)
    atomic_json(directory / "raw" / (identity + ".json"), {**summary, "specification": specification})


def completed_episode(directory, identity, specification):
    path = Path(directory) / "raw" / (identity + ".json")
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if record["specification"] != specification:
        raise ValueError(f"Existing episode has different settings: {path}")
    if not (Path(directory) / "trajectories" / (identity + ".npz")).is_file():
        raise FileNotFoundError(f"Episode is missing its physical trajectory: {path}")
    return True
