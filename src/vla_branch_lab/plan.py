"""Human-readable, deterministic episode plans independent of GPU placement."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np

from .config import Experiment
from .records import normalized_settings
from .io import read_json, read_jsonl, write_json, write_jsonl


@dataclass(frozen=True)
class Job:
    index: int
    episode_id: str
    checkpoint: str
    condition: str
    intervention: str
    task_id: int
    state_id: int
    repeat_id: int
    environment_seed: int
    policy_seed: int

    @property
    def pair_key(self) -> str:
        return f"task{self.task_id}_state{self.state_id}_repeat{self.repeat_id}"


def seed_for(base: int, *coordinates: int) -> int:
    return int(np.random.SeedSequence([base, *coordinates]).generate_state(1)[0])


def make_plan(cfg: Experiment) -> list[Job]:
    jobs = []
    for checkpoint in cfg.checkpoints:
        for task in cfg.task_ids:
            for condition in cfg.conditions:
                for intervention in cfg.interventions:
                    for state in cfg.state_ids:
                        for repeat in range(cfg.repeats):
                            i = len(jobs)
                            jobs.append(Job(i, f"episode_{i:07d}", checkpoint.name, condition.name,
                                            intervention.name, task, state, repeat,
                                            seed_for(cfg.seed, 0, task, state),
                                            seed_for(cfg.seed, 1, task, state, repeat)))
    return jobs


def _prepare_run(cfg: Experiment) -> list[Job]:
    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    record = cfg.serializable()
    settings = root / "experiment.json"
    jobs = make_plan(cfg)
    serial = [asdict(job) for job in jobs]
    if settings.exists():
        if normalized_settings(read_json(settings)) != normalized_settings(record):
            raise ValueError(f"Existing run uses different settings; select a new output_dir: {root}")
        if (root / "plan.jsonl").exists() and read_jsonl(root / "plan.jsonl") != serial:
            raise ValueError("Existing episode plan differs from the current configuration")
    else:
        write_json(settings, record)
    write_jsonl(root / "plan.jsonl", serial)
    write_json(root / "implementation.json", {"version": 2})
    return jobs


def prepare_run(cfg: Experiment) -> list[Job]:
    import fcntl
    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "configuration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prepare_run(cfg)


def read_plan(cfg: Experiment) -> list[Job]:
    root = Path(cfg.output_dir)
    if normalized_settings(read_json(root / "experiment.json")) != normalized_settings(cfg.serializable()):
        raise ValueError("Worker configuration differs from the launcher's stored experiment")
    jobs = make_plan(cfg)
    if read_jsonl(root / "plan.jsonl") != [asdict(job) for job in jobs]:
        raise ValueError("Worker plan differs from the published plan")
    return jobs


def shard(jobs: list[Job], rank: int, world_size: int) -> list[Job]:
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid worker rank or worker count")
    return [job for job in jobs if job.index % world_size == rank]
