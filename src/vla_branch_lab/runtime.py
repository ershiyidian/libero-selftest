"""Independent GPU workers and explicit experiment resume behavior."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import os
import random
import subprocess
import sys
import time
import traceback

import numpy as np

from .config import Experiment, load_config
from .io import atomic_json, read_json
from .plan import Job, prepare_run, read_plan, shard


def select_gpu(gpu: int) -> None:
    if gpu < 0:
        raise ValueError("GPU indices must be nonnegative")
    # Called before torch or robosuite imports in each child process.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("NUMBA_NUM_THREADS", "2")


def configure_torch(cfg: Experiment, seed: int) -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for real LIBERO evaluation")
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    # Exact cross-device floating-point equality is not promised.


def completed(directory: Path, job: Job) -> bool:
    path = directory / "episodes" / f"{job.episode_id}.json"
    if not path.is_file():
        return False
    record = read_json(path)
    if any(record.get(key) != value for key, value in asdict(job).items()):
        raise ValueError(f"Episode identity differs from its plan: {path}")
    trajectory = directory / "trajectories" / f"{job.episode_id}.npz"
    if not trajectory.is_file():
        raise FileNotFoundError(f"Completed episode is missing its trajectory: {trajectory}")
    if record.get("end_reason") not in {"success", "horizon"}:
        raise ValueError(f"Unexpected completed episode status: {path}")
    from .records import check_trajectory
    check_trajectory(trajectory, record)
    return True


def read_candidates(cfg: Experiment) -> dict:
    if cfg.candidate_file is None:
        return {}
    data = read_json(Path(cfg.candidate_file))
    expected = {"suite": cfg.suite, "seed": cfg.seed, "settle_steps": cfg.settle_steps,
                "image_size": cfg.image_size, "control_hz": cfg.control_hz}
    if any(data.get(key) != value for key, value in expected.items()):
        raise ValueError("Candidate file does not match suite, seed or reset/observation settings")
    if not data.get("decoder_comparison", {}).get("equal"):
        raise ValueError("Cross-checkpoint skill interventions require equal action decoders")
    names = {item.name: item.path for item in cfg.checkpoints}
    if data.get("checkpoints") != names:
        raise ValueError("Candidate file checkpoint paths differ from this experiment")
    order = data.get("checkpoint_order", list(data["checkpoints"]))
    if len(order) != 2 or set(order) != set(names):
        raise ValueError("Candidate file must identify an early and a late checkpoint")
    rows = {}
    for row in data["candidates"]:
        key = f"{row['task_id']}:{row['state_id']}"
        if key in rows:
            raise ValueError("Duplicate initial state in candidate file")
        rows[key] = {**row, "probabilities_by_checkpoint": {
            order[0]: row["early_probabilities"], order[1]: row["late_probabilities"]}}
    return rows


def worker(config_path: str, rank: int, world_size: int, gpu: int) -> None:
    select_gpu(gpu)
    cfg = load_config(config_path)
    configure_torch(cfg, cfg.seed)
    from .assets import environment_info, load_language
    from .envs.libero import LiberoEnvironment
    from .policies.quest import QuestPolicy
    from .rollout import run_episode, save_episode
    import torch
    directory = Path(cfg.output_dir)
    jobs = shard(read_plan(cfg), rank, world_size)
    candidates = read_candidates(cfg)
    embeddings = load_language(cfg)
    info = environment_info()
    info.update({"physical_gpu": gpu, "rank": rank, "world_size": world_size,
                 "device_name": torch.cuda.get_device_name(0),
                 "device_total_memory": torch.cuda.get_device_properties(0).total_memory})
    atomic_json(directory / "workers" / f"worker_{rank}_environment.json", info)
    policy, env, current_checkpoint, current_task = None, None, None, None
    donor = None
    warmed = False
    started = time.perf_counter()
    done_count, skipped = 0, 0
    try:
        for job in jobs:
            if completed(directory, job):
                skipped += 1
                continue
            if current_checkpoint != job.checkpoint:
                if policy is not None:
                    del policy
                    torch.cuda.empty_cache()
                cp = cfg.checkpoint(job.checkpoint)
                donor = None
                policy = QuestPolicy(cfg, cp.path, embeddings)
                policy.model.requires_grad_(False)
                current_checkpoint = job.checkpoint
                warmed = False
                atomic_json(directory / "workers" / f"worker_{rank}_{job.checkpoint}_model.json",
                            {**policy.resources(), "architecture": policy.resolved_config})
            if current_task != job.task_id:
                if env is not None:
                    env.close()
                env = LiberoEnvironment(cfg, job.task_id)
                current_task = job.task_id
                warmed = False
            condition = next(item for item in cfg.conditions if item.name == job.condition)
            intervention = next(item for item in cfg.interventions if item.name == job.intervention)
            override = None
            policy.entry_policy = None
            policy.entry_source_name = None
            if intervention.mode == "peer_entry":
                peer = next(cp for cp in cfg.checkpoints if cp.name != job.checkpoint)
                if donor is None:
                    donor = QuestPolicy(cfg, peer.path, embeddings)
                    donor.model.requires_grad_(False)
                policy.entry_policy, policy.entry_source_name = donor, peer.name
            if intervention.mode == "position_argmax":
                from .policies.sampling import TokenOverride
                override = TokenOverride(intervention.position, "argmax")
            elif intervention.mode == "first_argmax":
                override = "argmax"
            elif intervention.mode == "first_candidate":
                row = candidates[f"{job.task_id}:{job.state_id}"]
                override = row["tokens"][intervention.candidate_rank]
            video = None
            if cfg.video.enabled and job.state_id in cfg.video.state_ids and job.repeat_id in cfg.video.repeat_ids:
                video = directory / "videos" / f"{job.episode_id}.mp4"
            torch.cuda.reset_peak_memory_stats()
            try:
                episode = run_episode(cfg, env, policy, task_id=job.task_id, state_id=job.state_id,
                                      environment_seed=job.environment_seed, policy_seed=job.policy_seed,
                                      condition=condition, sampling=cfg.sampling, first_override=override,
                                      video_path=video, warmup=not warmed)
                warmed = True
                if intervention.mode == "first_candidate":
                    expected_probability = row["probabilities_by_checkpoint"][job.checkpoint][intervention.candidate_rank]
                    actual_probability = float(episode.trace["first_raw_probs"][override])
                    if not np.isclose(actual_probability, expected_probability, rtol=1e-3, atol=1e-6):
                        raise ValueError("Candidate probabilities differ from the recorded initial observation")
                extra = {**asdict(job), "rank": rank, "physical_gpu": gpu,
                         "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                         "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
                save_episode(directory, job.episode_id, episode, extra)
                error_path = directory / "errors" / f"{job.episode_id}.json"
                error_path.unlink(missing_ok=True)
                done_count += 1
                print(json.dumps({"worker": rank, "episode": job.episode_id,
                                  "success": episode.summary["success"],
                                  "steps": episode.summary["steps"]}), flush=True)
            except Exception as exc:
                atomic_json(directory / "errors" / f"{job.episode_id}.json",
                            {**asdict(job), "error": repr(exc), "traceback": traceback.format_exc()})
                raise
    finally:
        if env is not None:
            env.close()
        atomic_json(directory / "workers" / f"worker_{rank}_last_session.json",
                    {"completed_this_session": done_count, "skipped_completed": skipped,
                     "wall_seconds": time.perf_counter() - started, "assigned_jobs": len(jobs),
                     "physical_gpu": gpu})


def launch(config_path: str, gpu_ids: list[int]) -> None:
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("Provide distinct physical GPU IDs")
    cfg = load_config(config_path)
    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    # A process lock prevents two launchers from assigning the same episode twice.
    import fcntl
    with (root / "launcher.lock").open("w") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another launcher is using {root}") from exc
        jobs = prepare_run(cfg)
        from .policies.quest import compare_decoders
        from itertools import combinations
        source_files = {cp.name: {"path": cp.path, "bytes": Path(cp.path).stat().st_size,
                                  "modified_time_ns": Path(cp.path).stat().st_mtime_ns}
                        for cp in cfg.checkpoints}
        existing_sources = root / "checkpoint_files.json"
        if existing_sources.exists() and read_json(existing_sources) != source_files:
            raise ValueError("Checkpoint files changed after this experiment began; use a new output directory")
        atomic_json(existing_sources, source_files)
        pairings = [{"early": first.name, "late": second.name,
                     **compare_decoders(first.path, second.path)}
                    for first, second in combinations(cfg.checkpoints, 2)]
        if any(i.mode == "peer_entry" for i in cfg.interventions) and not all(p["equal"] for p in pairings):
            raise ValueError("Cross-model entry replacement requires equal skill decoders")
        atomic_json(root / "model_pairings.json", pairings)
        root.joinpath("logs").mkdir(exist_ok=True)
        from .monitor import GPUMonitor
        with GPUMonitor(root / "telemetry", gpu_ids, cfg.monitor_interval_seconds):
            _launch_workers(config_path, gpu_ids, cfg, jobs)


def _launch_workers(config_path, gpu_ids, cfg, jobs):
    from .processes import run_processes
    root = Path(cfg.output_dir)
    commands = []
    for rank, gpu in enumerate(gpu_ids):
        args = [sys.executable, "-u", "-m", "vla_branch_lab", "worker", "--config",
                str(Path(config_path).resolve()), "--rank", str(rank), "--world-size",
                str(len(gpu_ids)), "--gpu", str(gpu)]
        commands.append((args, root / "logs" / f"worker_{rank}.log"))
    print(f"Planned {len(jobs)} episodes across GPUs {gpu_ids}; logs: {root / 'logs'}",flush=True)
    run_processes(commands)


def launch_training(config_path, gpu_ids, seeds, resume=False):
    from .processes import run_processes
    if not gpu_ids or len(gpu_ids) != len(seeds) or len(set(gpu_ids)) != len(gpu_ids) or len(set(seeds)) != len(seeds):
        raise ValueError("Provide matching, distinct GPU IDs and independent training seeds")
    if any(value < 0 for value in [*gpu_ids,*seeds]):
        raise ValueError("GPU IDs and seeds must be nonnegative")
    cfg = load_config(config_path)
    commands = []
    for gpu,seed in zip(gpu_ids,seeds):
        args = [sys.executable,"-u","-m","vla_branch_lab","train","--config",str(Path(config_path).resolve()),
                "--gpu",str(gpu),"--seed",str(seed)]
        if resume:
            args.append("--resume")
        commands.append((args,Path(cfg.output_dir)/"logs"/f"seed_{seed:03d}.log"))
    run_processes(commands)
