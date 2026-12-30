#!/usr/bin/env python3
"""Evaluate opening skill sampling, forced continuations, and guided approach directions.

Reproduces Figure 5a-b and Appendix Table 18 on LIBERO-Spatial Layout A (task 0)
and Layout B (task 2) using frozen QueST SFT and RIPT checkpoints:
  1. Opening skill sampling frequencies before (SFT) and after (RIPT) post-training
     across 64 unassisted rollouts per layout and checkpoint.
  2. Forced continuation success over 16 trials per opening skill (dominant post-trained
     skill and three alternative SFT skills whose sampling frequencies decrease after RIPT).
  3. Natural first-contact sector counts (64 unassisted rollouts) and guided approach
     continuations toward -67.5, -22.5, 22.5, and 67.5 degrees (32 trials per sector).
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

SECTORS: tuple[tuple[str, float, float, float], ...] = (
    ("Left flank", -90.0, -45.0, -67.5),
    ("Front left", -45.0, 0.0, -22.5),
    ("Front right", 0.0, 45.0, 22.5),
    ("Right flank", 45.0, 90.0, 67.5),
)

# Reference opening skill token IDs reported in Appendix D.
DEFAULT_OPENING_SKILLS: dict[int, tuple[int, ...]] = {
    0: (513, 514, 545, 314),
    2: (505, 706, 506, 514),
}


def get_bowl_name(env: Any) -> str:
    for name in env.objects:
        if "bowl" in name:
            return name
    raise ValueError(f"No bowl object found in scene objects: {env.objects}")


def robot_facing_frame(env: Any, bowl_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model = env.env.sim.model
    data = env.env.sim.data
    base_id = model.body_name2id("robot0_base")
    base_pos = np.asarray(data.body_xpos[base_id], dtype=np.float64)[:3]
    vec_xy = (base_pos - bowl_pos)[:2]
    norm = float(np.linalg.norm(vec_xy))
    u_front = vec_xy / max(norm, 1e-8)
    u_lat = np.array([-u_front[1], u_front[0]], dtype=np.float64)
    return u_front, u_lat


def angle_to_sector(psi_deg: float) -> int:
    if psi_deg < -45.0:
        return 0
    if psi_deg < 0.0:
        return 1
    if psi_deg < 45.0:
        return 2
    return 3


def bowl_contact_active(env: Any, bowl_name: str) -> bool:
    return any(c["object"] == bowl_name and c["constraint_active"] for c in env.contacts())


def compute_first_contact(
    env: Any,
    obs: dict[str, Any],
    bowl_name: str,
    u_front: np.ndarray,
    u_lat: np.ndarray,
    step: int,
) -> dict[str, Any]:
    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    bpos = env.object_poses()[bowl_name][:3]
    rel = (eef - bpos) * 1000.0
    proj_f = float(np.dot(rel[:2], u_front))
    proj_l = float(np.dot(rel[:2], u_lat))
    psi_deg = float(math.degrees(math.atan2(proj_l, proj_f)))
    return {
        "contact_step": step + 1,
        "psi_deg": round(psi_deg, 2),
        "in_frontal_180": int(-90.0 <= psi_deg <= 90.0),
        "sector_idx": angle_to_sector(psi_deg),
        "radial_mm": round(float(np.linalg.norm(rel[:2])), 2),
        "rel_x_mm": round(float(rel[0]), 2),
        "rel_y_mm": round(float(rel[1]), 2),
        "rel_z_mm": round(float(rel[2]), 2),
    }


def run_unassisted_episode(
    env: Any,
    policy: Any,
    obs: dict[str, Any],
    task_id: int,
    policy_seed: int,
    bowl_name: str,
    horizon: int = 300,
) -> dict[str, Any]:
    from vla_branch_lab.config import Sampling

    policy.reset(policy_seed, Sampling(temperature=1.0, top_k=0))
    first_dist = policy.first_distribution(obs, task_id)
    p_pos = first_dist[first_dist > 1e-30]
    token_entropy = float(-np.sum(p_pos * np.log(p_pos)))
    token_top1 = float(np.max(first_dist))

    bowl_init = env.object_poses()[bowl_name][:3].copy()
    u_front, u_lat = robot_facing_frame(env, bowl_init)

    sampled_skill = -1
    first_contact: dict[str, Any] | None = None
    first_success: int | None = None
    applied_history: list[np.ndarray] = []

    for step in range(horizon):
        policy.set_execution_context(applied_history, [])
        action, chunk = policy.act(obs, task_id, step)
        if sampled_skill < 0 and chunk is not None and len(chunk.tokens) > 0:
            sampled_skill = int(chunk.tokens[0])
        clipped = env.clip_action(action)
        obs, success, _ = env.step(clipped)
        applied_history.append(clipped)
        if first_contact is None and bowl_contact_active(env, bowl_name):
            first_contact = compute_first_contact(env, obs, bowl_name, u_front, u_lat, step)
        if success and first_success is None:
            first_success = step + 1
            break

    if first_contact is None:
        first_contact = {
            "contact_step": -1,
            "psi_deg": float("nan"),
            "in_frontal_180": 0,
            "sector_idx": -1,
            "radial_mm": float("nan"),
            "rel_x_mm": float("nan"),
            "rel_y_mm": float("nan"),
            "rel_z_mm": float("nan"),
        }
    return {
        "success": int(first_success is not None),
        "first_success_step": -1 if first_success is None else first_success,
        "opening_skill_id": sampled_skill,
        "token_entropy_nats": round(token_entropy, 4),
        "token_top1": round(token_top1, 4),
        **first_contact,
    }


def run_forced_skill_episode(
    env: Any,
    policy: Any,
    obs: dict[str, Any],
    task_id: int,
    policy_seed: int,
    bowl_name: str,
    skill_id: int,
    horizon: int = 300,
) -> dict[str, Any]:
    from vla_branch_lab.config import Sampling

    policy.reset(policy_seed, Sampling(temperature=1.0, top_k=0), first_override=int(skill_id))
    bowl_init = env.object_poses()[bowl_name][:3].copy()
    u_front, u_lat = robot_facing_frame(env, bowl_init)

    first_contact: dict[str, Any] | None = None
    first_success: int | None = None
    applied_history: list[np.ndarray] = []

    for step in range(horizon):
        policy.set_execution_context(applied_history, [])
        action, _ = policy.act(obs, task_id, step)
        clipped = env.clip_action(action)
        obs, success, _ = env.step(clipped)
        applied_history.append(clipped)
        if first_contact is None and bowl_contact_active(env, bowl_name):
            first_contact = compute_first_contact(env, obs, bowl_name, u_front, u_lat, step)
        if success and first_success is None:
            first_success = step + 1
            break

    if first_contact is None:
        first_contact = {
            "contact_step": -1,
            "psi_deg": float("nan"),
            "in_frontal_180": 0,
            "sector_idx": -1,
            "radial_mm": float("nan"),
        }
    return {
        "opening_skill_id": int(skill_id),
        "success": int(first_success is not None),
        "first_success_step": -1 if first_success is None else first_success,
        **{k: first_contact[k] for k in ("contact_step", "psi_deg", "sector_idx", "radial_mm")},
    }


def run_guided_direction_episode(
    env: Any,
    policy: Any,
    obs: dict[str, Any],
    task_id: int,
    policy_seed: int,
    bowl_name: str,
    sector_idx: int,
    target_psi_deg: float,
    guide_horizon: int = 18,
    horizon: int = 300,
) -> dict[str, Any]:
    from vla_branch_lab.config import Sampling

    bowl_init = env.object_poses()[bowl_name][:3].copy()
    u_front, u_lat = robot_facing_frame(env, bowl_init)
    psi_rad = math.radians(target_psi_deg)
    rim_radius_m = 0.040
    offset_xy = rim_radius_m * (math.cos(psi_rad) * u_front + math.sin(psi_rad) * u_lat)
    waypoint = np.array(
        [bowl_init[0] + offset_xy[0], bowl_init[1] + offset_xy[1], bowl_init[2] + 0.058],
        dtype=np.float64,
    )

    pre_contact_violation = 0
    guide_steps = 0
    for _ in range(guide_horizon):
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        err = waypoint - eef
        if float(np.linalg.norm(err)) < 0.010:
            break
        cmd = np.zeros(7, dtype=np.float32)
        cmd[:3] = np.clip(err * 15.0, -1.0, 1.0)
        cmd[6] = -1.0
        obs, _, _ = env.step(env.clip_action(cmd))
        guide_steps += 1
        if bowl_contact_active(env, bowl_name):
            pre_contact_violation = 1
            break

    policy.reset(policy_seed, Sampling(temperature=1.0, top_k=0))
    first_contact: dict[str, Any] | None = None
    first_success: int | None = None
    applied_history: list[np.ndarray] = []

    for step in range(guide_steps, horizon):
        policy.set_execution_context(applied_history, [])
        action, _ = policy.act(obs, task_id, step)
        clipped = env.clip_action(action)
        obs, success, _ = env.step(clipped)
        applied_history.append(clipped)
        if first_contact is None and bowl_contact_active(env, bowl_name):
            fc = compute_first_contact(env, obs, bowl_name, u_front, u_lat, step)
            first_contact = {
                "contact_step": fc["contact_step"],
                "actual_psi_deg": fc["psi_deg"],
                "actual_sector_idx": fc["sector_idx"],
                "radial_mm": fc["radial_mm"],
            }
        if success and first_success is None:
            first_success = step + 1
            break

    if first_contact is None:
        first_contact = {
            "contact_step": -1,
            "actual_psi_deg": float("nan"),
            "actual_sector_idx": -1,
            "radial_mm": float("nan"),
        }
    return {
        "target_sector_idx": sector_idx,
        "target_sector_name": SECTORS[sector_idx][0],
        "target_psi_deg": target_psi_deg,
        "guide_steps": guide_steps,
        "pre_contact_violation": pre_contact_violation,
        "success": int(first_success is not None),
        "first_success_step": -1 if first_success is None else first_success,
        **first_contact,
    }


def worker_fn(
    gpu_id: int,
    root_dir: Path,
    checkpoints_dir: Path,
    config_path: str,
    jobs: list[dict[str, Any]],
    out_file: Path,
    horizon: int,
    base_seed: int,
) -> None:
    os.chdir(root_dir)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)

    import torch
    from vla_branch_lab.assets import load_language
    from vla_branch_lab.config import Condition, load_config
    from vla_branch_lab.envs.libero import LiberoEnvironment
    from vla_branch_lab.feedback.revision_conditioning import ExecutionPolicy
    from vla_branch_lab.latency.resources import prepare_runtime
    from vla_branch_lab.plan import seed_for
    from vla_branch_lab.runtime import configure_torch, select_gpu

    prepare_runtime(root_dir)
    select_gpu(gpu_id)
    base_cfg = load_config(config_path)
    ecfg = replace(
        base_cfg,
        suite="libero_spatial",
        checkpoint_suite="libero_spatial",
        horizon=horizon,
        settle_steps=10,
        image_size=128,
        control_hz=20,
        torch_threads=1,
    )
    configure_torch(ecfg, base_seed)
    torch.set_num_threads(1)
    language = load_language(ecfg)

    policies = {
        "sft": ExecutionPolicy(
            ecfg, str(checkpoints_dir / "LIBERO_SPATIAL_sft.pth"), language, device="cuda:0"
        ),
        "ript": ExecutionPolicy(
            ecfg, str(checkpoints_dir / "LIBERO_SPATIAL_ript.pth"), language, device="cuda:0"
        ),
    }

    envs: dict[int, Any] = {}
    rows: list[dict[str, Any]] = []
    try:
        for idx, job in enumerate(jobs, 1):
            tid = int(job["task_id"])
            if tid not in envs:
                envs[tid] = LiberoEnvironment(replace(ecfg, task_ids=(tid,)), tid)
            env = envs[tid]
            bowl_name = get_bowl_name(env)
            env_seed = seed_for(base_seed, tid, int(job["state_id"]), 101)
            policy_seed = seed_for(base_seed, tid, int(job["state_id"]), int(job["repeat"]), 202)
            obs, _ = env.reset(int(job["state_id"]), env_seed, Condition("nominal", delay_steps=0))

            kind = job["kind"]
            if kind == "unassisted":
                res = run_unassisted_episode(
                    env, policies[job["policy"]], obs, tid, policy_seed, bowl_name, horizon=horizon
                )
            elif kind == "forced_skill":
                res = run_forced_skill_episode(
                    env,
                    policies["ript"],
                    obs,
                    tid,
                    policy_seed,
                    bowl_name,
                    skill_id=int(job["opening_skill_id"]),
                    horizon=horizon,
                )
            elif kind == "guided_direction":
                sidx = int(job["sector_idx"])
                res = run_guided_direction_episode(
                    env,
                    policies["ript"],
                    obs,
                    tid,
                    policy_seed,
                    bowl_name,
                    sector_idx=sidx,
                    target_psi_deg=SECTORS[sidx][3],
                    horizon=horizon,
                )
            else:
                raise ValueError(f"Unknown job kind: {kind}")

            rows.append({**job, **res})
            if idx % 32 == 0 or idx == len(jobs):
                print(
                    f"[GPU {gpu_id}] {idx}/{len(jobs)} kind={kind} task={tid} success={res['success']}",
                    flush=True,
                )
    finally:
        for env in envs.values():
            env.close()
        del policies
        gc.collect()

    out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def summarize_results(all_rows: list[dict[str, Any]], elapsed_s: float) -> dict[str, Any]:
    def summarize_layout(task_id: int) -> dict[str, Any]:
        unassisted = [r for r in all_rows if r["kind"] == "unassisted" and r["task_id"] == task_id]
        forced = [r for r in all_rows if r["kind"] == "forced_skill" and r["task_id"] == task_id]
        guided = [r for r in all_rows if r["kind"] == "guided_direction" and r["task_id"] == task_id]

        skill_ids = list(DEFAULT_OPENING_SKILLS[task_id])
        out: dict[str, Any] = {
            "unassisted": {},
            "opening_skill_frequencies": {},
            "forced_skill_continuations": {},
            "guided_directions": {},
        }

        for pol in ("sft", "ript"):
            sub = [r for r in unassisted if r["policy"] == pol]
            contacted = [r for r in sub if r["contact_step"] > 0]
            sector_counts = [sum(1 for r in contacted if r["sector_idx"] == s) for s in range(4)]
            out["unassisted"][pol] = {
                "n": len(sub),
                "contacted_n": len(contacted),
                "successes": sum(r["success"] for r in sub),
                "success_pct": round(100.0 * sum(r["success"] for r in sub) / max(len(sub), 1), 1),
                "mean_token_entropy_nats": round(
                    float(np.mean([r["token_entropy_nats"] for r in sub])), 3
                )
                if sub
                else 0.0,
                "mean_token_top1": round(float(np.mean([r["token_top1"] for r in sub])), 3)
                if sub
                else 0.0,
                "sector_counts": sector_counts,
            }
            out["opening_skill_frequencies"][pol] = {
                str(sid): sum(1 for r in sub if r["opening_skill_id"] == sid) for sid in skill_ids
            }

        for sid in skill_ids:
            fsub = [r for r in forced if r["opening_skill_id"] == sid]
            out["forced_skill_continuations"][str(sid)] = {
                "n": len(fsub),
                "successes": sum(r["success"] for r in fsub),
                "success_pct": round(100.0 * sum(r["success"] for r in fsub) / max(len(fsub), 1), 1),
            }

        for sidx, (name, lo, hi, mid) in enumerate(SECTORS):
            gsub = [r for r in guided if r["target_sector_idx"] == sidx]
            out["guided_directions"][name] = {
                "sector_idx": sidx,
                "range_deg": [lo, hi],
                "target_psi_deg": mid,
                "n": len(gsub),
                "target_sector_contacts": sum(
                    1 for r in gsub if r["actual_sector_idx"] == sidx
                ),
                "successes": sum(r["success"] for r in gsub),
                "success_pct": round(100.0 * sum(r["success"] for r in gsub) / max(len(gsub), 1), 1),
                "pre_contact_violations": sum(r["pre_contact_violation"] for r in gsub),
            }
        return out

    return {
        "elapsed_s": round(elapsed_s, 2),
        "n_episodes": len(all_rows),
        "layout_A_task_0": summarize_layout(0),
        "layout_B_task_2": summarize_layout(2),
    }


def write_csv_exports(all_rows: list[dict[str, Any]], out_dir: Path) -> None:
    unassisted = [r for r in all_rows if r["kind"] == "unassisted"]
    if unassisted:
        fields = [
            "task_id", "policy", "state_id", "repeat", "opening_skill_id",
            "success", "first_success_step", "token_entropy_nats", "token_top1",
            "contact_step", "psi_deg", "in_frontal_180", "sector_idx",
            "radial_mm", "rel_x_mm", "rel_y_mm", "rel_z_mm",
        ]
        with (out_dir / "unassisted_rollouts.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for r in unassisted:
                writer.writerow({k: r[k] for k in fields})

    forced = [r for r in all_rows if r["kind"] == "forced_skill"]
    if forced:
        fields = [
            "task_id", "opening_skill_id", "state_id", "repeat",
            "success", "first_success_step", "contact_step", "psi_deg",
            "sector_idx", "radial_mm",
        ]
        with (out_dir / "forced_skill_continuations.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for r in forced:
                writer.writerow({k: r[k] for k in fields})

    guided = [r for r in all_rows if r["kind"] == "guided_direction"]
    if guided:
        fields = [
            "task_id", "target_sector_idx", "target_sector_name", "target_psi_deg",
            "state_id", "repeat", "guide_steps", "pre_contact_violation",
            "success", "first_success_step", "contact_step", "actual_psi_deg",
            "actual_sector_idx", "radial_mm",
        ]
        with (out_dir / "guided_directions.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for r in guided:
                writer.writerow({k: r[k] for k in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate opening skill sampling, forced skill continuations, and guided approach directions."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Workspace root containing configs/ and runtime assets (default: current directory).",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="Directory containing LIBERO_SPATIAL_sft.pth and LIBERO_SPATIAL_ript.pth (default: <root>/checkpoints).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Relative path to base YAML config under --root.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/opening_selection/opening_skills_and_directions.json"),
        help="Output JSON summary path (CSV tables are written to the same directory).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of parallel worker processes across available GPUs.",
    )
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default="0",
        help="Comma-separated GPU IDs to assign to worker processes (e.g., 0,1,2,3).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=300,
        help="Episode control-step horizon.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026100501,
        help="Base deterministic seed.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a reduced smoke evaluation (1 state, 1 repeat per condition).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = args.root.resolve()
    checkpoints_dir = (args.checkpoints_dir or (root_dir / "checkpoints")).resolve()
    output_path = args.output.resolve()
    out_dir = output_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = out_dir / "shards_opening_skills"
    shard_dir.mkdir(parents=True, exist_ok=True)

    gpu_ids = [int(g.strip()) for g in args.gpu_ids.split(",") if g.strip() != ""]
    if not gpu_ids:
        raise ValueError("--gpu-ids must specify at least one GPU index.")

    n_states = 1 if args.smoke else 8
    n_unassisted_reps = 1 if args.smoke else 8
    n_forced_reps = 1 if args.smoke else 2
    n_guided_reps = 1 if args.smoke else 4

    jobs: list[dict[str, Any]] = []
    for tid in (0, 2):
        # 64 unassisted rollouts per policy and layout (8 states x 8 repeats)
        for pol in ("sft", "ript"):
            for sid in range(n_states):
                for rep in range(n_unassisted_reps):
                    jobs.append(
                        {"kind": "unassisted", "task_id": tid, "policy": pol, "state_id": sid, "repeat": rep}
                    )
        # 16 forced continuations per opening skill (8 states x 2 repeats)
        for skill_id in DEFAULT_OPENING_SKILLS[tid]:
            for sid in range(n_states):
                for rep in range(n_forced_reps):
                    jobs.append(
                        {
                            "kind": "forced_skill",
                            "task_id": tid,
                            "policy": "ript",
                            "opening_skill_id": skill_id,
                            "state_id": sid,
                            "repeat": rep,
                        }
                    )
        # 32 guided approach trials per sector (8 states x 4 repeats)
        for sidx in range(len(SECTORS)):
            for sid in range(n_states):
                for rep in range(n_guided_reps):
                    jobs.append(
                        {
                            "kind": "guided_direction",
                            "task_id": tid,
                            "policy": "ript",
                            "sector_idx": sidx,
                            "state_id": sid,
                            "repeat": rep,
                        }
                    )

    num_workers = max(1, min(args.num_workers, len(jobs)))
    print(f"Running {len(jobs)} evaluation episodes with {num_workers} worker(s).", flush=True)
    t0 = time.time()

    mp.set_start_method("spawn", force=True)
    procs: list[mp.Process] = []
    shard_paths: list[Path] = []
    for rank in range(num_workers):
        gpu_id = gpu_ids[rank % len(gpu_ids)]
        shard = jobs[rank::num_workers]
        shard_path = shard_dir / f"shard_{rank:02d}.jsonl"
        shard_paths.append(shard_path)
        proc = mp.Process(
            target=worker_fn,
            args=(gpu_id, root_dir, checkpoints_dir, args.config, shard, shard_path, args.horizon, args.seed),
        )
        proc.start()
        procs.append(proc)

    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Worker process failed with exit code {proc.exitcode}.")

    all_rows: list[dict[str, Any]] = []
    for shard_path in shard_paths:
        for line in shard_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_rows.append(json.loads(line))

    summary = summarize_results(all_rows, time.time() - t0)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv_exports(all_rows, out_dir)
    print(f"Saved summary to {output_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
