#!/usr/bin/env python3
"""Concurrent QueST evaluation with the closed-form gain schedule and D_min sweep.

Reproduces Appendix Table 8 from:
"When to Revisit a Decision: Feedback and Revision in Action-Chunked Manipulation".

Evaluates the closed-form gain schedule:
  gamma_r = 1.0           for r <= 2
  gamma_r = r ** (-0.5)   for r >= 3

under the concurrent 20 Hz QueST grasping protocol (128 trials per cell across
four checkpoints, two bowl-grasping tasks, and 16 initial states):
  - Gated + gripper at +0 ms (~49 ms), +150 ms (~199 ms), and +250 ms (~299 ms) with D_min = 4.5 mm.
  - Blend (no prefix skip) at +250 ms (~299 ms).
  - Displacement threshold sensitivity at +250 ms (~300 ms): D_min in {2.0, 4.5, 7.0, 10.0} mm.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

DEFAULT_ROOT = Path(os.environ.get("LIBERO_SELFTEST_ROOT", str(Path(__file__).resolve().parents[2])))
if str(DEFAULT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(DEFAULT_ROOT / "src"))

DT = 0.050
APERTURE_GATE = 0.25
DEFAULT_EPS = 1e-4
LEAD_STEPS_BY_DELAY_MS = {0: 2, 150: 4, 250: 6}


def closed_form_gamma(residual_delay: int) -> float:
    """Compute closed-form gain gamma_r = 1 for r <= 2, else r^(-1/2)."""
    if residual_delay <= 2:
        return 1.0
    return 1.0 / math.sqrt(float(residual_delay))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Compute the 95% Wilson score confidence interval in percent."""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return [round(100.0 * max(0.0, ctr - half), 1), round(100.0 * min(1.0, ctr + half), 1)]


def find_bowl_body(env) -> int | None:
    """Return the MuJoCo body id of the target bowl, if present."""
    model = env.env.sim.model
    for bid in range(model.nbody):
        name = (model.body_id2name(bid) or "").lower()
        if "bowl" in name and "visual" not in name:
            return int(bid)
    return None


def check_two_finger_bowl_contact(env, bowl_bid: int) -> bool:
    """Return True when both gripper fingers simultaneously contact the bowl."""
    sim = env.env.sim
    model, data = sim.model._model, sim.data._data
    left_hit, right_hit = False, False
    for idx in range(data.ncon):
        contact = data.contact[idx]
        b1 = int(model.geom_bodyid[contact.geom1])
        b2 = int(model.geom_bodyid[contact.geom2])
        if b1 != bowl_bid and b2 != bowl_bid:
            continue
        other_geom = contact.geom2 if b1 == bowl_bid else contact.geom1
        geom_name = (sim.model.geom_id2name(int(other_geom)) or "").lower()
        body_name = (sim.model.body_id2name(int(model.geom_bodyid[other_geom])) or "").lower()
        tag = f"{geom_name} {body_name}"
        if "finger1" in tag or "left" in tag:
            left_hit = True
        elif "finger2" in tag or "right" in tag:
            right_hit = True
    return left_hit and right_hit


def step_target_correction_closedform(
    env,
    ctrl,
    raw_cmd: np.ndarray,
    ee_now: np.ndarray,
    ee_rem: np.ndarray,
    residual_delay: int,
    last_ori: np.ndarray,
    eps: float = DEFAULT_EPS,
):
    """Apply wrist target correction (Eq. 1) using the closed-form gain schedule."""
    from robosuite.utils.control_utils import set_goal_orientation, set_goal_position
    from vla_branch_lab.branching.core import execute
    from vla_branch_lab.envs.perturbations import ActionDelay

    zero = ActionDelay(0)
    act = env.clip_action(raw_cmd.copy())
    if residual_delay <= 0:
        obs, ok, _, _, _ = execute(env, zero, act)
        return obs, ok, last_ori, 0.0

    gamma_r = closed_form_gamma(int(residual_delay))
    delta = ctrl.scale_action(act[:6])
    v_obs = (ee_now - ee_rem) / (float(residual_delay) * DT)
    v_cmd = delta[:3] / DT
    nv_obs2 = float(np.dot(v_obs, v_obs))
    nv_cmd2 = float(np.dot(v_cmd, v_cmd))
    w_n = nv_obs2 / (nv_obs2 + nv_cmd2 + eps)

    ref_pos = (1.0 - w_n) * ee_now + w_n * ee_rem
    eff_gain = (1.0 - w_n) * gamma_r + w_n * 1.0
    pos = set_goal_position(eff_gain * delta[:3], ref_pos, position_limit=ctrl.position_limits)
    if any(not math.isclose(float(v), 0.0) for v in delta[3:]):
        last_ori = set_goal_orientation(
            eff_gain * delta[3:], ctrl.ee_ori_mat, orientation_limit=ctrl.orientation_limits
        )

    orig_set_goal = ctrl.set_goal
    ctrl.set_goal = partial(orig_set_goal, set_pos=pos, set_ori=last_ori)
    try:
        obs, ok, _, _, _ = execute(env, zero, np.r_[np.zeros(6, dtype=np.float32), float(act[6])])
    finally:
        ctrl.set_goal = orig_set_goal
    return obs, ok, last_ori, float(w_n)


def run_episode_closedform(
    env,
    policy,
    obs0,
    task_id: int,
    horizon: int,
    policy_seed: int,
    mode_spec: str,
    extra_delay_ms: int,
    eps: float = DEFAULT_EPS,
) -> dict:
    """Run one concurrent 20 Hz grasping episode under the closed-form gain schedule."""
    from vla_branch_lab.branching.core import copy_obs, execute
    from vla_branch_lab.config import Sampling
    from vla_branch_lab.envs.perturbations import ActionDelay
    from vla_branch_lab.latency.async_rollout import generate

    if mode_spec == "blend_closedform":
        is_blend_only = True
        d_min_m = 0.0
    else:
        is_blend_only = False
        mm_val = float(mode_spec.split("_")[-1].replace("mm", ""))
        d_min_m = mm_val / 1000.0

    policy.reset(policy_seed, Sampling(temperature=1.0, top_k=0))
    zero = ActionDelay(0)
    queue: deque = deque()
    timings: list[dict] = []
    bowl_bid = find_bowl_body(env)
    ctrl = env.env.robots[0].controller
    ctrl.update()
    last_ori = ctrl.goal_ori.copy()
    ee_ring = {0: ctrl.ee_pos.copy()}
    extra_s = float(extra_delay_ms) / 1000.0
    lead_steps = LEAD_STEPS_BY_DELAY_MS.get(int(extra_delay_ms), max(2, int(round(extra_delay_ms / 50.0)) + 1))

    def generate_delayed(pol, img_obs, tid, is_prefill: bool = False):
        out = generate(pol, img_obs, tid)
        if not is_prefill and extra_s > 0.0:
            time.sleep(extra_s)
            out["ended"] = time.perf_counter()
        return out

    def register(observation, step):
        idx = len(timings)
        timings.append(
            {"call_index": idx, "observation_step": step, "compute_ms": None, "skipped_k0": 0, "residual_delay": 0}
        )
        return idx, copy_obs(observation)

    def finish_arrival(idx, payload, step, ee_now):
        t = timings[idx]
        t["compute_ms"] = 1000.0 * (payload["ended"] - payload["started"])
        obs_step = int(t["observation_step"])
        d_obs = max(0, int(step - obs_step))
        actions = np.asarray(payload["actions"][:8], dtype=np.float32)
        ee_obs = ee_ring.get(obs_step, ee_now)
        disp_m = float(np.linalg.norm(ee_now - ee_obs))
        if is_blend_only:
            k0 = 0
            residual_delay = d_obs
        else:
            w_ap = min(d_obs + 1, 8)
            dgrip = float(np.max(np.abs(actions[:w_ap, 6] - actions[0, 6]))) if w_ap > 0 else 0.0
            if (8 - d_obs) > 4 and disp_m >= d_min_m and dgrip < APERTURE_GATE:
                k0 = min(d_obs, 7)
            else:
                k0 = 0
            residual_delay = max(0, d_obs - k0) if disp_m >= d_min_m else 0
        queue.clear()
        for a in actions[k0:8]:
            queue.append((a.copy(), idx, obs_step, residual_delay))
        t["skipped_k0"] = int(k0)
        t["residual_delay"] = int(residual_delay)

    first_succ = 0 if env.env.check_success() else None
    obs = obs0
    if first_succ is None:
        idx, img = register(obs, 0)
        payload = generate_delayed(policy, img, task_id, is_prefill=True)
        finish_arrival(idx, payload, 0, ee_ring[0])

    control_origin = time.perf_counter()
    executor = ThreadPoolExecutor(max_workers=1)
    pending = None
    step = 0
    empty_cycles = 0
    contact_radius_mm = None

    try:
        while step < horizon and first_succ is None:
            remaining = control_origin + step / 20.0 - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            ctrl.update()
            ee_now = ctrl.ee_pos.copy()
            ee_ring[step] = ee_now

            if pending is not None and pending["future"].done():
                payload = pending["future"].result()
                finish_arrival(pending["index"], payload, step, ee_now)
                pending = None
            if pending is None and len(queue) <= lead_steps:
                idx, img = register(obs, step)
                pending = {
                    "index": idx,
                    "future": executor.submit(generate_delayed, policy, img, task_id, False),
                }

            if queue:
                command, _, _, r_step = queue.popleft()
            else:
                command = np.zeros(7, np.float32)
                r_step = 0
                empty_cycles += 1

            if r_step > 0 and step >= r_step:
                ee_rem = ee_ring.get(max(0, step - r_step), ee_now)
                obs, success, last_ori, _ = step_target_correction_closedform(
                    env, ctrl, command, ee_now, ee_rem, r_step, last_ori, eps=eps
                )
            else:
                obs, success, _, _, _ = execute(env, zero, command)

            step += 1
            for k_old in [k for k in ee_ring if k < step - 24]:
                del ee_ring[k_old]
            if contact_radius_mm is None and bowl_bid is not None and check_two_finger_bowl_contact(env, bowl_bid):
                ctrl.update()
                ee_p = ctrl.ee_pos
                bowl_p = env.env.sim.data.body_xpos[bowl_bid]
                contact_radius_mm = round(float(np.linalg.norm(ee_p[:2] - bowl_p[:2])) * 1000.0, 2)
            if success:
                first_succ = step
    finally:
        executor.shutdown(wait=True, cancel_futures=False)

    arr_t = [t for t in timings[1:] if t["compute_ms"] is not None]
    comp_ms = [t["compute_ms"] for t in arr_t] or [0.0]
    skips = [t["skipped_k0"] for t in arr_t]
    return {
        "success": int(first_succ is not None and first_succ <= 600),
        "empty_cycles": int(empty_cycles),
        "median_compute_ms": round(float(np.median(comp_ms)), 1),
        "mean_skipped_k0": round(float(np.mean(skips)), 2) if skips else 0.0,
        "contact_radius_mm": contact_radius_mm,
    }


def quest_worker(
    root: Path,
    checkpoints_dir: Path,
    shards_dir: Path,
    gpu_id: int,
    rank: int,
    world_size: int,
    smoke: bool,
    thresholds_mm: list[float],
    eps: float,
):
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    os.chdir(root)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["LIBERO_CONFIG_PATH"] = str(root / "cache" / "libero_config")

    import yaml
    from vla_branch_lab.assets import load_language
    from vla_branch_lab.envs.libero import LiberoEnvironment
    from vla_branch_lab.latency.causal_plan import load_causal
    from vla_branch_lab.latency.initial_states import environment_config, reset_study_state, seed_for
    from vla_branch_lab.latency.resources import prepare_runtime
    from vla_branch_lab.latency.study_config import study_states
    from vla_branch_lab.policies.quest import QuestPolicy
    from vla_branch_lab.runtime import configure_torch
    from vla_followup.checkpoints import require_selected

    prepare_runtime(root)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    spec = yaml.safe_load((root / "configs" / "latency_tolerance" / "study.yaml").read_text())
    settings = spec["async_wallclock"]
    cfg = load_causal(root / spec["source_config"])
    ckpt_root = checkpoints_dir if checkpoints_dir.exists() else (root / spec["checkpoint_roots"][0])
    selected = require_selected(ckpt_root, settings["checkpoint_updates"])
    roles = ["sft", "ript"]
    for upd, ckpt in selected.items():
        role = f"d0_s000_u{upd:03d}"
        cfg["models"][role] = {"checkpoint": str(ckpt)}
        roles.append(role)

    tasks = [t for t in cfg["tasks"] if t["task_id"] in spec["tasks"]]
    first_st = int(settings["first_state"])
    count = 1 if smoke else int(settings["state_count"])
    horizon = 90 if smoke else 280

    cells: list[tuple[int, str]] = [
        (0, "gated_gripper_cf_4.5mm"),
        (150, "gated_gripper_cf_4.5mm"),
        (250, "blend_closedform"),
    ]
    for thr in thresholds_mm:
        cells.append((250, f"gated_gripper_cf_{thr:.1f}mm"))

    if smoke:
        cells = [(250, f"gated_gripper_cf_{thresholds_mm[0]:.1f}mm")]
        if len(thresholds_mm) > 1:
            cells.append((250, f"gated_gripper_cf_{thresholds_mm[1]:.1f}mm"))

    all_jobs = []
    for task in tasks[: (1 if smoke else len(tasks))]:
        avail = [
            s for s in study_states(cfg, task, "confirm", True) if first_st <= s["state_id"] < first_st + count
        ]
        for role in roles[: (1 if smoke else len(roles))]:
            for st in avail:
                for extra_ms, cmode in cells:
                    all_jobs.append((task, st, role, extra_ms, cmode))

    my_jobs = all_jobs[rank::world_size]
    out_p = shards_dir / (f"smoke_q_{rank:02d}.json" if smoke else f"quest_{rank:02d}.json")
    pol_cache = {}
    env = None
    cur_tid = None
    rows = []

    for idx, (task, st, role, extra_ms, cmode) in enumerate(my_jobs, 1):
        tid = int(task["task_id"])
        ecfg = environment_config(cfg, task)
        if role not in pol_cache:
            configure_torch(ecfg, cfg["seed"])
            lang = load_language(ecfg)
            suite_upper = task["suite"].removeprefix("libero_").upper()
            ckpt_p = str(cfg["models"][role]["checkpoint"]).format(suite_upper=suite_upper)
            pol_cache[role] = QuestPolicy(ecfg, str(ckpt_p), lang, device="cuda:0")
        pol = pol_cache[role]
        if cur_tid != tid:
            if env is not None:
                env.close()
            env = LiberoEnvironment(ecfg, tid)
            cur_tid = tid
        p_seed = seed_for(cfg["seed"], tid, st["state_id"], 0, 202)
        obs0, _ = reset_study_state(env, task, st, 0, 0)
        res = run_episode_closedform(env, pol, obs0, tid, horizon, p_seed, cmode, extra_ms, eps=eps)
        rows.append(
            {
                "task_id": tid,
                "state_id": int(st["state_id"]),
                "policy": role,
                "extra_delay_ms": extra_ms,
                "control_mode": cmode,
                **res,
            }
        )
        if idx % 8 == 0 or idx == len(my_jobs) or smoke:
            out_p.write_text(json.dumps(rows, indent=1))
            print(
                f"[QueST-ClosedForm GPU{gpu_id} r{rank:02d}] {idx}/{len(my_jobs)} "
                f"+{extra_ms}ms {cmode} ok={res['success']}",
                flush=True,
            )
    if env is not None:
        env.close()


def parse_args() -> argparse.Namespace:
    default_root = Path(os.environ.get("LIBERO_SELFTEST_ROOT", str(Path(__file__).resolve().parents[2])))
    ap = argparse.ArgumentParser(
        description=(
            "Concurrent QueST evaluation with the closed-form gain schedule "
            "gamma_r = 1 (r<=2), r^(-1/2) (r>=3) and D_min threshold sweep (Appendix Table 8)."
        )
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Repository root containing src/, configs/, and cache/ (env: LIBERO_SELFTEST_ROOT).",
    )
    ap.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="Directory containing QueST checkpoints (defaults to <root>/checkpoints).",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for the aggregated JSON summary (defaults to <root>/outputs/delayed_execution/quest_closedform_sweep.json).",
    )
    ap.add_argument(
        "--thresholds-mm",
        nargs="+",
        type=float,
        default=[2.0, 4.5, 7.0, 10.0],
        help="Displacement thresholds D_min (mm) to sweep at +250 ms added latency.",
    )
    ap.add_argument(
        "--eps",
        type=float,
        default=DEFAULT_EPS,
        help="Velocity regularization constant epsilon in Eq. (1).",
    )
    ap.add_argument(
        "--gpus",
        type=str,
        default="0,1,2,3",
        help="Comma-separated CUDA device indices.",
    )
    ap.add_argument(
        "--workers-per-gpu",
        type=int,
        default=4,
        help="Concurrent workers per GPU for full evaluation.",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run a short smoke test on one task and one initial state.",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    root = args.root.resolve()
    checkpoints_dir = (args.checkpoints_dir or (root / "checkpoints")).resolve()
    output_path = (
        args.output or (root / "outputs" / "delayed_execution" / "quest_closedform_sweep.json")
    ).resolve()
    shards_dir = output_path.parent / f"{output_path.stem}_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]

    t0 = time.time()
    ctx = mp.get_context("spawn")
    gpu_list = gpu_ids * (1 if args.smoke else max(1, args.workers_per_gpu))
    pattern = "smoke_q_*.json" if args.smoke else "quest_*.json"
    for old_f in shards_dir.glob(pattern):
        old_f.unlink()

    procs = [
        ctx.Process(
            target=quest_worker,
            args=(root, checkpoints_dir, shards_dir, g, r, len(gpu_list), args.smoke, args.thresholds_mm, args.eps),
        )
        for r, g in enumerate(gpu_list)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Closed-form worker failed with exit code {p.exitcode}")

    files = sorted(shards_dir.glob(pattern))
    rows = [r for f in files for r in json.loads(f.read_text())]
    summary = {}
    for ems, cm in sorted({(r["extra_delay_ms"], r["control_mode"]) for r in rows}):
        sub = [r for r in rows if r["extra_delay_ms"] == ems and r["control_mode"] == cm]
        k = sum(r["success"] for r in sub)
        n = len(sub)
        radii = [r["contact_radius_mm"] for r in sub if r["contact_radius_mm"] is not None]
        summary[f"plus_{ems}ms|{cm}"] = {
            "n": n,
            "successes": k,
            "rate_pct": round(100.0 * k / max(1, n), 1),
            "wilson_95_ci": wilson_ci(k, n),
            "median_compute_ms": round(float(np.median([r["median_compute_ms"] for r in sub])), 1),
            "mean_empty_cycles": round(float(np.mean([r["empty_cycles"] for r in sub])), 2),
            "mean_skipped_k0": round(float(np.mean([r["mean_skipped_k0"] for r in sub])), 2),
            "median_contact_radius_mm": round(float(np.median(radii)), 1) if radii else None,
        }

    out = {"elapsed_s": round(time.time() - t0, 1), "n_episodes": len(rows), "summary": summary}
    if not args.smoke:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
