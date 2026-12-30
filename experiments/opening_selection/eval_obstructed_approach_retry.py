#!/usr/bin/env python3
"""Evaluate closed-loop recovery from an obstructed approach with frozen QueST policies.

Reproduces Figure 5c and Table 5 on LIBERO-Spatial Layout A (task 0) and Layout B (task 2).
A vertical cylindrical obstacle (48 mm horizontal wrist-exclusion radius, centered 52 mm
from the bowl center at +75 deg in Layout A and -95 deg in Layout B) blocks the preferred
approach trajectory. Across 64 trials per layout (8 initial states x 8 repeats), all retry
strategies share the translational stall criterion:
    ||x_t - x_{t-4}||_2 < D_stall  and  sum_{i=0..3} ||dx_{t-i}^{cmd}||_2 >= 2 * D_stall
with D_stall = 6.5 mm, no height-dependent threshold, and at most one retry per episode.

Supported strategies:
  - no_retry:                 Unassisted frozen RIPT policy.
  - requery:                  Vertical lift followed by re-querying the frozen RIPT policy.
  - masked_skill_resampling:  Vertical lift followed by masked skill resampling (failed token zeroed).
  - codebook_guided_retry:    Vertical-lift skill token followed by a single unobstructed policy
                              query to infer lateral direction, then a 3-token open-gripper
                              retreat/lateral/descent sequence from the frozen SkillVAE codebook.
  - base_frame_sidestep:      Same vertical lift and lateral-direction estimate, followed by a
                              base-frame translation (-80, +/-82, +18) mm.
  - azimuth_guided_retry:     Uses the bowl-center azimuth to guide the wrist for 18 steps toward
                              psi_target = -sign(psi_stall) * 67.5 deg before policy handoff.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
from functools import partial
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

ETA_ACTION_SCALE = 0.2549

MODES: tuple[str, ...] = (
    "no_retry",
    "requery",
    "masked_skill_resampling",
    "codebook_guided_retry",
    "base_frame_sidestep",
    "azimuth_guided_retry",
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return [round(100.0 * max(0.0, ctr - half), 1), round(100.0 * min(1.0, ctr + half), 1)]


def robot_facing_frame(env: Any, bowl_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model, data = env.env.sim.model, env.env.sim.data
    base_pos = np.asarray(data.body_xpos[model.body_name2id("robot0_base")], dtype=np.float64)[:3]
    vec_xy = (base_pos - bowl_pos)[:2]
    u_front = vec_xy / max(float(np.linalg.norm(vec_xy)), 1e-8)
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


def step_with_obstacle(
    env: Any,
    ctrl: Any,
    raw_act: np.ndarray,
    last_ori: list[np.ndarray],
    obstacle_pos: np.ndarray | None,
    obstacle_radius_m: float = 0.048,
):
    from robosuite.utils.control_utils import set_goal_orientation, set_goal_position

    act = env.clip_action(raw_act.copy())
    if obstacle_pos is None:
        return env.step(act)

    ctrl.update()
    ee_now = ctrl.ee_pos.copy()
    delta = ctrl.scale_action(act[:6])
    des_pos = set_goal_position(delta[:3], ee_now, position_limit=ctrl.position_limits)
    if abs(float(des_pos[2] - obstacle_pos[2])) < 0.070:
        if float(np.linalg.norm(des_pos[:2] - obstacle_pos[:2])) < obstacle_radius_m:
            n_xy = ee_now[:2] - obstacle_pos[:2]
            norm_xy = float(np.linalg.norm(n_xy))
            u_xy = (n_xy / norm_xy) if norm_xy > 1e-4 else np.array([-1.0, 0.0], dtype=np.float64)
            des_pos[:2] = obstacle_pos[:2] + u_xy * (obstacle_radius_m + 0.001)
            act[6] = -1.0

    if any(not math.isclose(float(v), 0.0) for v in delta[3:]):
        last_ori[0] = set_goal_orientation(delta[3:], ctrl.ee_ori_mat, orientation_limit=ctrl.orientation_limits)

    orig_set_goal = ctrl.set_goal
    ctrl.set_goal = partial(orig_set_goal, set_pos=des_pos, set_ori=last_ori[0])
    try:
        return env.step(np.r_[np.zeros(6, dtype=np.float32), float(act[6])])
    finally:
        ctrl.set_goal = orig_set_goal


def select_codebook_sequences(
    cb_disp_mm: np.ndarray,
    cb_open: np.ndarray,
    cb_rot: np.ndarray,
) -> tuple[int, list[int], list[int]]:
    """Select the vertical lift token and lateral retreat/descent tails from decoded codebook motions."""
    up_mask = cb_open & (cb_disp_mm[:, 2] >= 80.0) & (np.abs(cb_disp_mm[:, 1]) <= 10.0) & (cb_disp_mm[:, 0] >= 0.0)
    z_lift = int(np.argmin(np.where(up_mask, np.abs(cb_disp_mm[:, 1]) + 15.0 * cb_rot, 1e9)))
    d_lift = cb_disp_mm[z_lift]

    def pick_tail(sign_y: float, target_x_mm: float, target_y_mm: float) -> list[int]:
        retreat_candidates = np.where(cb_open & (cb_disp_mm[:, 0] <= -30.0) & (cb_disp_mm[:, 2] >= -5.0))[0]
        lateral_candidates = np.where(cb_open & (cb_disp_mm[:, 1] * sign_y >= 35.0) & (cb_disp_mm[:, 2] >= -22.0))[0]
        descent_candidates = np.where(cb_open & (cb_disp_mm[:, 2] <= -40.0))[0]
        best: tuple[float, list[int]] | None = None
        for z2 in retreat_candidates:
            m2 = d_lift + cb_disp_mm[z2]
            if m2[2] < 80.0:
                continue
            for z3 in lateral_candidates:
                m3 = m2 + cb_disp_mm[z3]
                if m3[2] < 65.0:
                    continue
                for z4 in descent_candidates:
                    total = m3 + cb_disp_mm[z4]
                    err = math.sqrt(
                        (total[0] - target_x_mm) ** 2
                        + (total[1] - target_y_mm) ** 2
                        + (total[2] - 12.0) ** 2
                    ) + 12.0 * float(cb_rot[z2] + cb_rot[z3] + cb_rot[z4])
                    if best is None or err < best[0]:
                        best = (err, [int(z2), int(z3), int(z4)])
        if best is None:
            raise RuntimeError("Failed to find a valid open-gripper codebook maneuver sequence.")
        return best[1]

    return z_lift, pick_tail(+1.0, -62.0, +88.0), pick_tail(-1.0, -75.0, -85.0)


def _estimate_lateral_sign(
    policy: Any,
    obs: dict[str, Any],
    task_id: int,
    step: int,
    policy_seed: int,
    cb_acts8: np.ndarray,
) -> float:
    """Query the frozen policy once at the lifted state and return the opposite lateral sign."""
    from vla_branch_lab.config import Sampling

    policy.reset(policy_seed + 41, Sampling(temperature=1.0, top_k=0))
    policy.set_execution_context([], [])
    _, chunk_lift = policy.act(obs, task_id, step)
    z_probe = int(chunk_lift.tokens[0]) if chunk_lift is not None else 0
    return 1.0 if (-float(cb_acts8[z_probe, :, 1].sum())) >= 0.0 else -1.0


def _move_to_waypoint(
    env: Any,
    ctrl: Any,
    waypoint: np.ndarray,
    max_steps: int,
    horizon: int,
    step: int,
    last_ori: list[np.ndarray],
    obstacle_pos: np.ndarray,
    obstacle_radius_m: float,
) -> tuple[dict[str, Any] | None, bool, int]:
    obs: dict[str, Any] | None = None
    for _ in range(max_steps):
        if step >= horizon:
            break
        ctrl.update()
        err = waypoint - ctrl.ee_pos
        if float(np.linalg.norm(err)) < 0.010:
            break
        cmd = np.zeros(7, dtype=np.float32)
        cmd[:3] = np.clip(err * 15.0, -1.0, 1.0)
        cmd[6] = -1.0
        obs, ok, _ = step_with_obstacle(env, ctrl, cmd, last_ori, obstacle_pos, obstacle_radius_m)
        step += 1
        if ok:
            return obs, True, step
    return obs, False, step


def run_episode(
    env: Any,
    policy: Any,
    cb_info: dict[str, Any],
    task_id: int,
    state_id: int,
    repeat: int,
    mode: str,
    horizon: int = 340,
    d_stall_m: float = 0.0065,
    obstacle_radius_m: float = 0.048,
    base_seed: int = 2026100501,
) -> dict[str, Any]:
    from vla_branch_lab.config import Condition, Sampling
    from vla_branch_lab.plan import seed_for

    cb_acts8 = cb_info["acts8"]
    z_lift = cb_info["z_lift"]
    tail_pos = cb_info["tail_pos"]
    tail_neg = cb_info["tail_neg"]

    bowl_name = [n for n in env.objects if "bowl" in n][0]
    env_seed = seed_for(base_seed, task_id, state_id, 101)
    policy_seed = seed_for(base_seed, task_id, state_id, repeat, 202)
    obs, _ = env.reset(state_id, env_seed, Condition("nominal", delay_steps=0))

    # Bowl pose is used strictly to position the obstacle and compute evaluation metrics.
    # Pose-free strategies never read bowl_pos or u_front/u_lat during control.
    bowl_pos0 = env.object_poses()[bowl_name][:3].copy()
    u_front, u_lat = robot_facing_frame(env, bowl_pos0)
    azimuth_rad = math.radians(75.0 if task_id == 0 else -95.0)
    obs_xy = bowl_pos0[:2] + 0.052 * (math.cos(azimuth_rad) * u_front + math.sin(azimuth_rad) * u_lat)
    obstacle_pos = np.array([obs_xy[0], obs_xy[1], bowl_pos0[2] + 0.045], dtype=np.float64)

    ctrl = env.env.robots[0].controller
    ctrl.update()
    eef0 = ctrl.ee_pos.copy()
    last_ori = [ctrl.goal_ori.copy()]
    policy.reset(policy_seed, Sampling(temperature=1.0, top_k=0))

    ee_hist = deque([eef0.copy()], maxlen=5)
    cmd_hist: deque[float] = deque(maxlen=4)
    applied_history: list[np.ndarray] = []
    tried_tokens: set[int] = set()
    current_skill: int | None = None
    retries = 0
    d_cmd_m = 2.0 * d_stall_m
    last_trigger_step = -100
    step = 0
    success_final = 0
    first_contact_sector = -1
    post_retry_contact_sector = -1

    while step < horizon:
        policy.set_execution_context(applied_history, [])
        action, chunk = policy.act(obs, task_id, step)
        if chunk is not None and len(chunk.tokens) > 0:
            current_skill = int(chunk.tokens[0])

        clipped = env.clip_action(action)
        cmd_disp = ctrl.scale_action(clipped[:6])[:3].copy() * ETA_ACTION_SCALE
        lifted = float(env.object_poses()[bowl_name][2] - bowl_pos0[2]) > 0.015
        obs, ok, _ = step_with_obstacle(
            env, ctrl, action, last_ori, None if lifted else obstacle_pos, obstacle_radius_m
        )
        step += 1
        applied_history.append(clipped)

        ctrl.update()
        ee_now = ctrl.ee_pos.copy()
        ee_hist.append(ee_now)
        cmd_hist.append(float(np.linalg.norm(cmd_disp)))

        if bowl_contact_active(env, bowl_name):
            rel = (ee_now - env.object_poses()[bowl_name][:3]) * 1000.0
            psi_c = math.degrees(math.atan2(float(np.dot(rel[:2], u_lat)), float(np.dot(rel[:2], u_front))))
            sector = angle_to_sector(psi_c)
            if first_contact_sector < 0:
                first_contact_sector = sector
            if retries > 0 and post_retry_contact_sector < 0:
                post_retry_contact_sector = sector

        if ok:
            success_final = 1
            break

        stall_detected = (
            mode != "no_retry"
            and retries < 1
            and (step - last_trigger_step) >= 8
            and len(ee_hist) == 5
            and len(cmd_hist) == 4
            and float(np.linalg.norm(ee_hist[-1] - ee_hist[0])) < d_stall_m
            and sum(cmd_hist) >= d_cmd_m
        )
        if not stall_detected:
            continue

        retries += 1
        last_trigger_step = step
        if current_skill is not None:
            tried_tokens.add(current_skill)
        ee_stall = ee_now.copy()

        if mode in ("requery", "masked_skill_resampling"):
            wp_up = np.array([ee_stall[0], ee_stall[1], ee_stall[2] + 0.110], dtype=np.float64)
            obs_u, ok_u, step = _move_to_waypoint(
                env, ctrl, wp_up, 10, horizon, step, last_ori, obstacle_pos, obstacle_radius_m
            )
            if obs_u is not None:
                obs = obs_u
            if ok_u:
                return {
                    "success": 1,
                    "retries": retries,
                    "steps": step,
                    "first_sector": first_contact_sector,
                    "post_retry_sector": post_retry_contact_sector,
                }
            if mode == "requery":
                policy.reset(policy_seed + 97, Sampling(temperature=1.0, top_k=0))
            else:
                p_dist = policy.first_distribution(obs, task_id).astype(np.float64).copy()
                for token_id in tried_tokens:
                    p_dist[token_id] = 0.0
                denom = float(p_dist.sum())
                if denom <= 1e-12:
                    p_dist = np.ones_like(p_dist) / len(p_dist)
                else:
                    p_dist /= denom
                z_new = int(np.random.default_rng(policy_seed + 131).choice(len(p_dist), p=p_dist))
                policy.reset(policy_seed + 97, Sampling(temperature=1.0, top_k=0), first_override=z_new)

        elif mode == "codebook_guided_retry":
            for a_cb in cb_acts8[z_lift]:
                if step >= horizon:
                    break
                obs, ok_u, _ = step_with_obstacle(env, ctrl, a_cb.copy(), last_ori, obstacle_pos, obstacle_radius_m)
                step += 1
                if ok_u:
                    return {
                        "success": 1,
                        "retries": retries,
                        "steps": step,
                        "first_sector": first_contact_sector,
                        "post_retry_sector": post_retry_contact_sector,
                    }
            sign_lat = _estimate_lateral_sign(policy, obs, task_id, step, policy_seed, cb_acts8)
            for z_id in (tail_pos if sign_lat > 0 else tail_neg):
                for a_cb in cb_acts8[z_id]:
                    if step >= horizon:
                        break
                    obs, ok_u, _ = step_with_obstacle(env, ctrl, a_cb.copy(), last_ori, obstacle_pos, obstacle_radius_m)
                    step += 1
                    if ok_u:
                        return {
                            "success": 1,
                            "retries": retries,
                            "steps": step,
                            "first_sector": first_contact_sector,
                            "post_retry_sector": post_retry_contact_sector,
                        }
            policy.reset(policy_seed + 97, Sampling(temperature=1.0, top_k=0))

        elif mode == "base_frame_sidestep":
            for a_cb in cb_acts8[z_lift]:
                if step >= horizon:
                    break
                obs, ok_u, _ = step_with_obstacle(env, ctrl, a_cb.copy(), last_ori, obstacle_pos, obstacle_radius_m)
                step += 1
                if ok_u:
                    return {
                        "success": 1,
                        "retries": retries,
                        "steps": step,
                        "first_sector": first_contact_sector,
                        "post_retry_sector": post_retry_contact_sector,
                    }
            sign_lat = _estimate_lateral_sign(policy, obs, task_id, step, policy_seed, cb_acts8)
            wp_high = np.array([ee_stall[0] - 0.080, ee_stall[1] + 0.082 * sign_lat, ee_stall[2] + 0.095], dtype=np.float64)
            wp_low = np.array([ee_stall[0] - 0.080, ee_stall[1] + 0.082 * sign_lat, ee_stall[2] + 0.018], dtype=np.float64)
            for max_steps, wp in ((8, wp_high), (10, wp_low)):
                obs_u, ok_u, step = _move_to_waypoint(
                    env, ctrl, wp, max_steps, horizon, step, last_ori, obstacle_pos, obstacle_radius_m
                )
                if obs_u is not None:
                    obs = obs_u
                if ok_u:
                    return {
                        "success": 1,
                        "retries": retries,
                        "steps": step,
                        "first_sector": first_contact_sector,
                        "post_retry_sector": post_retry_contact_sector,
                    }
            policy.reset(policy_seed + 97, Sampling(temperature=1.0, top_k=0))

        elif mode == "azimuth_guided_retry":
            rel_stall = ee_stall[:2] - bowl_pos0[:2]
            psi_stall = math.atan2(float(np.dot(rel_stall, u_lat)), float(np.dot(rel_stall, u_front)))
            target_psi = -math.copysign(math.radians(67.5), psi_stall)
            off_xy = 0.040 * (math.cos(target_psi) * u_front + math.sin(target_psi) * u_lat)
            wp_high = np.array([bowl_pos0[0] + off_xy[0], bowl_pos0[1] + off_xy[1], bowl_pos0[2] + 0.135], dtype=np.float64)
            wp_low = np.array([bowl_pos0[0] + off_xy[0], bowl_pos0[1] + off_xy[1], bowl_pos0[2] + 0.058], dtype=np.float64)
            for max_steps, wp in ((8, wp_high), (10, wp_low)):
                obs_u, ok_u, step = _move_to_waypoint(
                    env, ctrl, wp, max_steps, horizon, step, last_ori, obstacle_pos, obstacle_radius_m
                )
                if obs_u is not None:
                    obs = obs_u
                if ok_u:
                    return {
                        "success": 1,
                        "retries": retries,
                        "steps": step,
                        "first_sector": first_contact_sector,
                        "post_retry_sector": post_retry_contact_sector,
                    }
            policy.reset(policy_seed + 97, Sampling(temperature=1.0, top_k=0))

        else:
            raise ValueError(f"Unsupported retry mode: {mode}")

        applied_history = []
        ctrl.update()
        ee_hist.clear()
        ee_hist.append(ctrl.ee_pos.copy())
        cmd_hist.clear()
        last_trigger_step = step

    return {
        "success": success_final,
        "retries": retries,
        "steps": step,
        "first_sector": first_contact_sector,
        "post_retry_sector": post_retry_contact_sector,
    }


def worker_fn(
    gpu_id: int,
    root_dir: Path,
    checkpoints_dir: Path,
    config_path: str,
    jobs: list[tuple[int, int, int, str]],
    out_file: Path,
    horizon: int,
    d_stall_m: float,
    obstacle_radius_m: float,
    base_seed: int,
) -> None:
    os.chdir(root_dir)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"

    import torch
    from vla_branch_lab.assets import load_language
    from vla_branch_lab.config import load_config
    from vla_branch_lab.envs.libero import LiberoEnvironment
    from vla_branch_lab.feedback.revision_conditioning import ExecutionPolicy
    from vla_branch_lab.latency.resources import prepare_runtime
    from vla_branch_lab.runtime import configure_torch

    prepare_runtime(root_dir)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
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
    policy = ExecutionPolicy(
        ecfg, str(checkpoints_dir / "LIBERO_SPATIAL_ript.pth"), load_language(ecfg), device="cuda:0"
    )

    with torch.no_grad():
        vocab_size = policy.vocab_size
        tokens = torch.arange(vocab_size, device="cuda:0", dtype=torch.long).unsqueeze(1).repeat(1, 8)
        cb_acts8 = policy.model.autoencoder.decode_actions(tokens)[:, :8, :].detach().float().cpu().numpy()
    cb_disp_mm = cb_acts8[:, :, :3].sum(axis=1) * (0.05 * ETA_ACTION_SCALE) * 1000.0
    cb_open = cb_acts8[:, :, 6].max(axis=1) < -0.2
    cb_rot = np.linalg.norm(cb_acts8[:, :, 3:6], axis=(1, 2))
    z_lift, tail_pos, tail_neg = select_codebook_sequences(cb_disp_mm, cb_open, cb_rot)
    cb_info = {"acts8": cb_acts8, "z_lift": z_lift, "tail_pos": tail_pos, "tail_neg": tail_neg}

    envs: dict[int, Any] = {}
    rows: list[dict[str, Any]] = []
    try:
        for idx, (tid, sid, rep, mode) in enumerate(jobs, 1):
            if tid not in envs:
                envs[tid] = LiberoEnvironment(replace(ecfg, task_ids=(tid,)), tid)
            res = run_episode(
                envs[tid],
                policy,
                cb_info,
                tid,
                sid,
                rep,
                mode,
                horizon=horizon,
                d_stall_m=d_stall_m,
                obstacle_radius_m=obstacle_radius_m,
                base_seed=base_seed,
            )
            rows.append({"task_id": tid, "state_id": sid, "repeat": rep, "mode": mode, **res})
            if idx % 16 == 0 or idx == len(jobs):
                print(
                    f"[GPU {gpu_id}] {idx}/{len(jobs)} task={tid} mode={mode} success={res['success']} retries={res['retries']}",
                    flush=True,
                )
    finally:
        for env in envs.values():
            env.close()
        del policy
        gc.collect()

    out_file.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate closed-loop recovery from an obstructed approach with frozen QueST policies."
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
        help="Directory containing LIBERO_SPATIAL_ript.pth (default: <root>/checkpoints).",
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
        default=Path("outputs/opening_selection/obstructed_approach_retry.json"),
        help="Output JSON summary path.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(MODES),
        default=list(MODES),
        help="Subset of retry strategies to evaluate.",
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
        default=340,
        help="Episode control-step horizon.",
    )
    parser.add_argument(
        "--d-stall-mm",
        type=float,
        default=6.5,
        help="Translational stall displacement threshold in millimeters.",
    )
    parser.add_argument(
        "--obstacle-radius-mm",
        type=float,
        default=48.0,
        help="Horizontal wrist-exclusion radius of the cylindrical obstacle in millimeters.",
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
    shard_dir = out_dir / "shards_obstructed_retry"
    shard_dir.mkdir(parents=True, exist_ok=True)

    gpu_ids = [int(g.strip()) for g in args.gpu_ids.split(",") if g.strip() != ""]
    if not gpu_ids:
        raise ValueError("--gpu-ids must specify at least one GPU index.")

    n_states = 1 if args.smoke else 8
    n_repeats = 1 if args.smoke else 8
    jobs: list[tuple[int, int, int, str]] = [
        (tid, sid, rep, mode)
        for tid in (0, 2)
        for sid in range(n_states)
        for rep in range(n_repeats)
        for mode in args.modes
    ]

    num_workers = max(1, min(args.num_workers, len(jobs)))
    print(f"Running {len(jobs)} obstructed-approach episodes with {num_workers} worker(s).", flush=True)
    t0 = time.time()

    mp.set_start_method("spawn", force=True)
    procs: list[mp.Process] = []
    shard_paths: list[Path] = []
    for rank in range(num_workers):
        gpu_id = gpu_ids[rank % len(gpu_ids)]
        shard = jobs[rank::num_workers]
        shard_path = shard_dir / f"shard_{rank:02d}.json"
        shard_paths.append(shard_path)
        proc = mp.Process(
            target=worker_fn,
            args=(
                gpu_id,
                root_dir,
                checkpoints_dir,
                args.config,
                shard,
                shard_path,
                args.horizon,
                args.d_stall_mm / 1000.0,
                args.obstacle_radius_mm / 1000.0,
                args.seed,
            ),
        )
        proc.start()
        procs.append(proc)

    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Worker process failed with exit code {proc.exitcode}.")

    rows = [r for path in shard_paths for r in json.loads(path.read_text(encoding="utf-8"))]
    summary: dict[str, Any] = {}
    for label, tids in [("layout_A_task_0", [0]), ("layout_B_task_2", [2]), ("pooled_128", [0, 2])]:
        summary[label] = {}
        for mode in args.modes:
            sub = [r for r in rows if r["task_id"] in tids and r["mode"] == mode]
            k = sum(r["success"] for r in sub)
            n = len(sub)
            triggers = sum(1 for r in sub if r["retries"] > 0)
            opp_contacts = sum(
                1
                for r in sub
                if (r["post_retry_sector"] == 0 if r["task_id"] == 0 else r["post_retry_sector"] == 3)
            )
            summary[label][mode] = {
                "n": n,
                "successes": k,
                "rate_pct": round(100.0 * k / max(1, n), 1),
                "wilson_95_ci": wilson_ci(k, n),
                "stall_triggered_n": triggers,
                "opposite_flank_contacts_n": opp_contacts,
                "opposite_flank_pct": round(100.0 * opp_contacts / max(1, n), 1),
            }

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_episodes": len(rows),
        "d_stall_mm": args.d_stall_mm,
        "obstacle_radius_mm": args.obstacle_radius_mm,
        "summary": summary,
    }
    output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved summary to {output_path}", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
