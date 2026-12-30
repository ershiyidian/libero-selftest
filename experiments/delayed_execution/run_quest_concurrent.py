#!/usr/bin/env python3
"""Concurrent 20 Hz QueST grasping under asynchronous inference delay.

Reproduces Table 1, Fig. 2a, and Appendix Table 7 from:
"When to Revisit a Decision: Feedback and Revision in Action-Chunked Manipulation".

Evaluates six execution rules across three inference latency regimes (~44, 198, and
298 ms, corresponding to 0, 150, and 250 ms of added sleep beyond native policy
compute) using four QueST checkpoints across two LIBERO bowl-grasping tasks
(16 initial states per checkpoint and task, yielding 128 trials per cell):

  - append:          Append each incoming 8-step chunk to the queue.
  - refresh:         Replace pending actions with the incoming chunk (k_0 = 0).
  - prefix:          Replace pending actions and skip min(d, H - 1) elapsed actions.
  - blend:           Retain the full chunk and apply wrist target correction.
  - gated:           Motion-dependent prefix selection plus wrist target correction.
  - gated_gripper:   Gated rule with gripper-transition preservation during skipping.

Calibrated residual-delay gains (Appendix A.3):
  gamma_{1..8} = (1.0, 1.0, 0.58, 0.51, 0.48, 0.45, 0.39, 0.34), retaining 0.34 for r > 8.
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
DEFAULT_D_MIN_M = 0.0045
APERTURE_GATE = 0.25
DEFAULT_EPS = 1e-4
CALIBRATED_GAMMA = {
    0: 1.0,
    1: 1.0,
    2: 1.0,
    3: 0.58,
    4: 0.51,
    5: 0.48,
    6: 0.45,
    7: 0.39,
    8: 0.34,
}
LEAD_STEPS_BY_DELAY_MS = {0: 2, 150: 4, 250: 6}

ALL_MODES = (
    "append",
    "refresh",
    "prefix",
    "blend",
    "gated",
    "gated_gripper",
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute the 95% Wilson score confidence interval in percent."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return (round(100.0 * max(0.0, ctr - half), 1), round(100.0 * min(1.0, ctr + half), 1))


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


def step_target_correction(
    env,
    ctrl,
    raw_cmd: np.ndarray,
    ee_now: np.ndarray,
    ee_rem: np.ndarray,
    residual_delay: int,
    last_ori: np.ndarray,
    eps: float = DEFAULT_EPS,
):
    """Apply wrist target correction (Eq. 1) for a retained action with residual delay r."""
    from robosuite.utils.control_utils import set_goal_orientation, set_goal_position
    from vla_branch_lab.branching.core import execute
    from vla_branch_lab.envs.perturbations import ActionDelay

    zero = ActionDelay(0)
    act = env.clip_action(raw_cmd.copy())
    if residual_delay <= 0:
        obs, ok, _, _, _ = execute(env, zero, act)
        return obs, ok, last_ori, 0.0

    gamma_r = CALIBRATED_GAMMA.get(int(residual_delay), 0.34)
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


def run_concurrent_episode(
    env,
    policy,
    obs0,
    task_id: int,
    horizon: int,
    policy_seed: int,
    control_mode: str,
    extra_delay_ms: int,
    d_min_m: float = DEFAULT_D_MIN_M,
    eps: float = DEFAULT_EPS,
) -> dict:
    """Execute one concurrent 20 Hz grasping episode with separate inference and control threads."""
    from vla_branch_lab.branching.core import copy_obs, execute
    from vla_branch_lab.config import Sampling
    from vla_branch_lab.envs.perturbations import ActionDelay
    from vla_branch_lab.latency.async_rollout import generate

    policy.reset(policy_seed, Sampling(temperature=1.0, top_k=0))
    zero = ActionDelay(0)
    origin = time.perf_counter()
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
            {
                "call_index": idx,
                "observation_step": step,
                "observation_wall_seconds": time.perf_counter() - origin,
                "compute_ms": None,
                "skipped_k0": 0,
                "residual_delay": 0,
                "disp_mm": 0.0,
            }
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
        t["disp_mm"] = round(disp_m * 1000.0, 2)

        if control_mode == "append":
            k0 = 0
            residual_delay = 0
            queue.extend((a.copy(), idx, obs_step, residual_delay) for a in actions)
        elif control_mode == "refresh":
            k0 = 0
            residual_delay = 0
            queue.clear()
            for a in actions:
                queue.append((a.copy(), idx, obs_step, residual_delay))
        elif control_mode == "prefix":
            k0 = min(d_obs, 7)
            residual_delay = 0
            queue.clear()
            for a in actions[k0:8]:
                queue.append((a.copy(), idx, obs_step, residual_delay))
        elif control_mode == "blend":
            k0 = 0
            residual_delay = d_obs
            queue.clear()
            for a in actions:
                queue.append((a.copy(), idx, obs_step, residual_delay))
        elif control_mode == "gated":
            if (8 - d_obs) > 4 and disp_m >= d_min_m:
                k0 = min(d_obs, 7)
            else:
                k0 = 0
            residual_delay = max(0, d_obs - k0) if disp_m >= d_min_m else 0
            queue.clear()
            for a in actions[k0:8]:
                queue.append((a.copy(), idx, obs_step, residual_delay))
        elif control_mode == "gated_gripper":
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
        else:
            raise ValueError(f"Unknown control mode: {control_mode}")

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
    blend_steps = 0
    w_vals: list[float] = []
    ages: list[int] = []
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
                command, _, obs_step, r_step = queue.popleft()
                age = step - obs_step
            else:
                command = np.zeros(7, np.float32)
                age = -1
                r_step = 0
                empty_cycles += 1

            if control_mode in ("blend", "gated", "gated_gripper") and r_step > 0 and step >= r_step:
                ee_rem = ee_ring.get(max(0, step - r_step), ee_now)
                obs, success, last_ori, w_used = step_target_correction(
                    env, ctrl, command, ee_now, ee_rem, r_step, last_ori, eps=eps
                )
                blend_steps += 1
                w_vals.append(w_used)
            else:
                obs, success, _, _, _ = execute(env, zero, command)

            ages.append(age)
            step += 1
            for k_old in [k for k in ee_ring if k < step - 24]:
                del ee_ring[k_old]

            if contact_radius_mm is None and bowl_bid is not None:
                if check_two_finger_bowl_contact(env, bowl_bid):
                    ctrl.update()
                    ee_p = ctrl.ee_pos
                    bowl_p = env.env.sim.data.body_xpos[bowl_bid]
                    contact_radius_mm = round(float(np.linalg.norm(ee_p[:2] - bowl_p[:2])) * 1000.0, 2)

            if success:
                first_succ = step
    finally:
        executor.shutdown(wait=True, cancel_futures=False)

    arr_t = [t for t in timings[1:] if t["compute_ms"] is not None]
    comp_ms = [t["compute_ms"] for t in arr_t] or [t["compute_ms"] for t in timings if t["compute_ms"] is not None]
    skips = [t["skipped_k0"] for t in arr_t]
    residuals = [t["residual_delay"] for t in arr_t]
    valid_ages = [a for a in ages if a >= 0]
    return {
        "success": int(first_succ is not None and first_succ <= 600),
        "steps": int(first_succ if first_succ is not None else step),
        "policy_calls": len(timings),
        "empty_cycles": int(empty_cycles),
        "median_compute_ms": round(float(np.median(comp_ms)), 2) if comp_ms else 0.0,
        "mean_skipped_k0": round(float(np.mean(skips)), 2) if skips else 0.0,
        "mean_residual_delay": round(float(np.mean(residuals)), 2) if residuals else 0.0,
        "blend_step_frac": round(float(blend_steps) / max(1, step), 3),
        "mean_blend_w": round(float(np.mean(w_vals)), 3) if w_vals else 0.0,
        "mean_age_steps": round(float(np.mean(valid_ages)), 2) if valid_ages else 0.0,
        "contact_radius_mm": contact_radius_mm,
    }


def worker_fn(
    root: Path,
    checkpoints_dir: Path,
    shards_dir: Path,
    gpu_id: int,
    rank: int,
    world_size: int,
    smoke: bool,
    phase: str,
    d_min_m: float,
    eps: float,
    modes: tuple[str, ...],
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

    if smoke:
        cells = [(250, m) for m in modes] + [(0, "blend"), (0, "gated_gripper")]
    elif phase == "p0":
        cells = [(0, m) for m in modes]
    else:
        cells = [(250, m) for m in modes] + [(150, m) for m in modes]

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
    out_p = shards_dir / (f"smoke_w{rank}.json" if smoke else f"shard_{phase}_{rank:02d}.json")
    rows, done_keys = [], set()
    if not smoke and out_p.exists():
        try:
            rows = json.loads(out_p.read_text())
            for r in rows:
                done_keys.add(
                    (r["task_id"], r["state_id"], r["policy"], r["extra_delay_ms"], r["control_mode"])
                )
        except Exception:
            rows = []

    pol_cache = {}
    env = None
    cur_tid = None

    for idx, (task, st, role, extra_ms, cmode) in enumerate(my_jobs, 1):
        tid = int(task["task_id"])
        ukey = (tid, int(st["state_id"]), role, int(extra_ms), cmode)
        if ukey in done_keys:
            continue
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
        res = run_concurrent_episode(
            env, pol, obs0, tid, horizon, p_seed, cmode, extra_ms, d_min_m=d_min_m, eps=eps
        )
        row = {
            "task_id": tid,
            "state_id": int(st["state_id"]),
            "policy": role,
            "extra_delay_ms": int(extra_ms),
            "control_mode": cmode,
            **res,
        }
        rows.append(row)
        out_p.write_text(json.dumps(rows, indent=1))
        if idx % 10 == 0 or idx == len(my_jobs) or smoke:
            print(
                f"[QueST-Concurrent GPU{gpu_id} r{rank:02d}] {idx}/{len(my_jobs)} "
                f"+{extra_ms}ms {cmode} ok={res['success']} k0={res['mean_skipped_k0']} "
                f"r={res['contact_radius_mm']}",
                flush=True,
            )

    if env is not None:
        env.close()


def parse_args() -> argparse.Namespace:
    default_root = Path(os.environ.get("LIBERO_SELFTEST_ROOT", str(Path(__file__).resolve().parents[2])))
    ap = argparse.ArgumentParser(
        description="Concurrent 20 Hz QueST grasping evaluation across inference latency regimes (Table 1, Appendix Table 7)."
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
        help="Path for the aggregated JSON summary (defaults to <root>/outputs/delayed_execution/quest_concurrent.json).",
    )
    ap.add_argument(
        "--gpus",
        type=str,
        default="0,1,2,3",
        help="Comma-separated CUDA device indices.",
    )
    ap.add_argument(
        "--modes",
        nargs="+",
        default=list(ALL_MODES),
        choices=list(ALL_MODES),
        help="Execution rules to evaluate.",
    )
    ap.add_argument(
        "--d-min-mm",
        type=float,
        default=4.5,
        help="Wrist displacement threshold D_min in millimeters for prefix selection.",
    )
    ap.add_argument(
        "--eps",
        type=float,
        default=DEFAULT_EPS,
        help="Velocity regularization constant epsilon in Eq. (1).",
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
    output_path = (args.output or (root / "outputs" / "delayed_execution" / "quest_concurrent.json")).resolve()
    shards_dir = output_path.parent / f"{output_path.stem}_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    d_min_m = float(args.d_min_mm) / 1000.0
    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    modes = tuple(args.modes)

    t0 = time.time()
    ctx = mp.get_context("spawn")
    if args.smoke:
        for old_f in shards_dir.glob("smoke_w*.json"):
            old_f.unlink()
        smoke_gpus = gpu_ids[: min(2, len(gpu_ids))]
        procs = [
            ctx.Process(
                target=worker_fn,
                args=(root, checkpoints_dir, shards_dir, g, r, len(smoke_gpus), True, "all", d_min_m, args.eps, modes),
            )
            for r, g in enumerate(smoke_gpus)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Smoke worker failed with exit code {p.exitcode}")
        files = sorted(shards_dir.glob("smoke_w*.json"))
    else:
        # Phase 1 (+0 ms): 1 dedicated worker per GPU so native compute latency has no contention.
        procs = [
            ctx.Process(
                target=worker_fn,
                args=(root, checkpoints_dir, shards_dir, g, r, len(gpu_ids), False, "p0", d_min_m, args.eps, modes),
            )
            for r, g in enumerate(gpu_ids)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Phase 0 worker failed with exit code {p.exitcode}")
        # Phase 2 (+150 ms & +250 ms): 4 workers per GPU during added sleep intervals.
        gpus_p1 = gpu_ids * 4
        procs = [
            ctx.Process(
                target=worker_fn,
                args=(root, checkpoints_dir, shards_dir, g, r, len(gpus_p1), False, "p1", d_min_m, args.eps, modes),
            )
            for r, g in enumerate(gpus_p1)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Phase 1 worker failed with exit code {p.exitcode}")
        files = sorted(shards_dir.glob("shard_p*.json"))

    rows = [r for f in files if f.exists() for r in json.loads(f.read_text())]
    summary: dict[str, dict] = {}
    for extra_ms in sorted({r["extra_delay_ms"] for r in rows}):
        summary[f"plus_{extra_ms}ms"] = {}
        for cmode in modes:
            sub = [r for r in rows if r["extra_delay_ms"] == extra_ms and r["control_mode"] == cmode]
            if not sub:
                continue
            k = sum(r["success"] for r in sub)
            n = len(sub)
            radii = [r["contact_radius_mm"] for r in sub if r["contact_radius_mm"] is not None]
            summary[f"plus_{extra_ms}ms"][cmode] = {
                "n": n,
                "successes": k,
                "rate_pct": round(100.0 * k / max(1, n), 1),
                "wilson_95_ci": list(wilson_ci(k, n)),
                "median_compute_ms": round(float(np.median([r["median_compute_ms"] for r in sub])), 1),
                "mean_empty_cycles": round(float(np.mean([r["empty_cycles"] for r in sub])), 2),
                "mean_skipped_k0": round(float(np.mean([r["mean_skipped_k0"] for r in sub])), 2),
                "mean_residual_delay": round(float(np.mean([r["mean_residual_delay"] for r in sub])), 2),
                "mean_blend_step_frac": round(float(np.mean([r["blend_step_frac"] for r in sub])), 3),
                "mean_blend_w": round(float(np.mean([r["mean_blend_w"] for r in sub])), 3),
                "mean_age_steps": round(float(np.mean([r["mean_age_steps"] for r in sub])), 2),
                "median_contact_radius_mm": round(float(np.median(radii)), 1) if radii else None,
                "iqr_contact_radius_mm": (
                    [round(float(np.quantile(radii, 0.25)), 1), round(float(np.quantile(radii, 0.75)), 1)]
                    if radii
                    else None
                ),
            }

    out = {"elapsed_s": round(time.time() - t0, 1), "n_episodes": len(rows), "summary": summary}
    if not args.smoke:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
