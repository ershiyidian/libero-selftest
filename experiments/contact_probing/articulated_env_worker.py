#!/usr/bin/env python3
"""Subprocess MuJoCo/LIBERO worker for articulated-contact probing experiments.

Supports the four articulated LIBERO tasks (LIBERO-Goal tasks 0 and 3;
LIBERO-10 tasks 3 and 9) under three resistance regimes:
  - Low friction: drawers {1.5, 3.5, 6.0} N; hinged door {0.15, 0.35, 0.60} N m.
  - High friction: drawers {25.0, 29.0, 33.0} N; hinged door {2.60, 3.10, 3.60} N m.
  - Mechanical lock: joint range restricted near its closed angle until three
    consecutive retreat commands are executed.

Control modes share the same unilateral admittance guard, force tiers
({18 N, 42 N, 98 N}), and gains ({0.68, 1.45, 1.95}), and support:
  - Uniform 8-step probe recording (`record_probe_8`) for pull identifiability.
  - Sensorless translational stall detection comparing commanded motion against
    measured four-step wrist displacement (Eq. unified-stall, Appendix B).
  - Equal-authority baselines (gentle, unguarded, contact/step-4 escalation,
    fixed-horizon 1-8 step probes, sequential likelihood-ratio probe, and
    retreat-at-stall under mechanical lock).

Communication protocol (length-prefixed pickled tuples over stdin/stdout):
  - ("init_probing", suite, task_id, state_id, joint_hint, phys_cond,
     policy_spec, sched_mode, retract_enabled, horizon)
    -> ("obs", cam_agent_bytes, cam_wrist_bytes, state8_list, lang_str, done, step)
  - ("step_probing", chunk_list, n_exec_host)
    -> ("obs", ...) or ("done", success_bool, step, meta_dict)
  - ("close",)
"""
from __future__ import annotations

from collections import deque
from functools import partial
import math
import os
import pickle
import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

gpu_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
os.environ["OMP_NUM_THREADS"] = "1"
if "LIBERO_CONFIG_PATH" not in os.environ:
    os.environ["LIBERO_CONFIG_PATH"] = str(REPO_ROOT / "cache" / "libero_config")

_real_stdout = sys.stdout.buffer
sys.stdout = sys.stderr

import mujoco
from robosuite.utils.control_utils import set_goal_orientation, set_goal_position
from vla_branch_lab.envs.libero import LiberoEnvironment
from vla_branch_lab.latency.initial_states import environment_config, reset_study_state
from vla_branch_lab.latency.resources import prepare_runtime
from vla_branch_lab.latency.study_config import load_study

prepare_runtime(REPO_ROOT)
os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)

DT = 0.050
F_SAFE_LIMIT = 180.0
FREE_SPACE_TRACKING_RATIO = 0.2549
DOOR_HANDLE_RADIUS_MM = 220.0

SLIDE_THETAS = [1.5, 3.5, 6.0, 25.0, 29.0, 33.0]
HINGE_THETAS = [0.15, 0.35, 0.60, 2.60, 3.10, 3.60]

# Shared force-control tiers (gains and unilateral admittance thresholds in N)
GAIN_GENTLE, FCAP_GENTLE = 0.68, 18.0
GAIN_PROBE, FCAP_PROBE = 1.45, 42.0
GAIN_HIGH, FCAP_HIGH = 1.95, 98.0
GAIN_FREE, FCAP_FREE = 1.00, 94.0

# Mobility likelihood-ratio parameters (shared across probe horizons)
MU_CENTER_LOW = 0.42
MU_CENTER_HIGH = 0.14
MU_SIGMA = 0.165
SEQ_BOUND_2STATE = 3.6
SEQ_BOUND_3STATE = 3.2


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_msg():
    hdr = _read_exact(sys.stdin.buffer, 4)
    if not hdr or len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    data = _read_exact(sys.stdin.buffer, n)
    if data is None:
        return None
    return pickle.loads(data)


def send_msg(obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    _real_stdout.write(struct.pack("!I", len(data)) + data)
    _real_stdout.flush()


def quat_to_aa(quat: np.ndarray) -> np.ndarray:
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if den <= 1e-10:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * math.acos(w)
    return (quat[:3] / den * angle).astype(np.float32)


def obs_to_policy_inputs(obs: dict) -> tuple[bytes, bytes, list[float]]:
    cam_agent = np.asarray(obs["agentview_image"], dtype=np.uint8)[::-1, ::-1].copy()
    cam_wrist = np.asarray(obs["robot0_eye_in_hand_image"], dtype=np.uint8)[::-1, ::-1].copy()
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    aa = quat_to_aa(np.asarray(obs["robot0_eef_quat"], dtype=np.float64))
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[:2]
    state8 = np.concatenate([eef_pos, aa, grip]).astype(np.float32)
    return cam_agent.tobytes(), cam_wrist.tobytes(), state8.tolist()


def find_articulated_joint(env, joint_hint: str) -> tuple[int, int, int, int, set[int]]:
    m = env.env.sim.model
    mm = m._model
    jid = None
    for j in range(m.njnt):
        jn = m.joint_id2name(j) or ""
        if joint_hint in jn:
            jid = int(j)
            break
    assert jid is not None, f"No articulated joint matching {joint_hint}"
    jtype = int(mm.jnt_type[jid])
    dof_id = int(mm.jnt_dofadr[jid])
    qadr = int(mm.jnt_qposadr[jid])
    t_body = int(mm.jnt_bodyid[jid])
    fbodies = {t_body}
    for b in range(t_body + 1, mm.nbody):
        if int(mm.body_parentid[b]) in fbodies:
            fbodies.add(b)
    return jid, jtype, dof_id, qadr, fbodies


def pace_horizon(chunk: np.ndarray, h_min: int = 6, h_max: int = 20) -> int:
    sp = np.linalg.norm(chunk[: min(26, len(chunk)), :3], axis=-1)
    sm = np.convolve(sp, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    p_ref = float(np.max(sm[: min(h_max, len(sm))])) if len(sm) > 0 else 1.0
    for r_idx in range(h_min, min(22, len(sm) - 1)):
        if sm[r_idx] <= sm[r_idx - 1] and sm[r_idx] <= sm[r_idx + 1] and (p_ref - float(sm[r_idx])) >= 0.12:
            return r_idx + 1
    return min(h_max, len(chunk))


def read_robot_arm_world_force(env) -> tuple[np.ndarray, np.ndarray]:
    sim = env.env.sim
    model, data = sim.model._model, sim.data._data
    force6 = np.zeros(6, dtype=np.float64)
    f_arm = np.zeros(3, dtype=np.float64)
    f_tip = np.zeros(3, dtype=np.float64)
    for cj in range(data.ncon):
        c = data.contact[cj]
        b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
        r1 = n1.startswith(("robot0", "gripper0"))
        r2 = n2.startswith(("robot0", "gripper0"))
        if r1 != r2:
            mujoco.mj_contactForce(model, data, cj, force6)
            rot = np.asarray(c.frame, dtype=np.float64).reshape(3, 3)
            f_w = rot.T @ force6[:3]
            sign = 1.0 if r1 else -1.0
            fv = sign * f_w
            f_arm += fv
            if n1.startswith("gripper0") or n2.startswith("gripper0"):
                f_tip += fv
    return f_arm, f_tip


def step_env_unilateral_admittance(
    env,
    raw_cmd: np.ndarray,
    fbodies: set[int],
    ctrl,
    retract_enabled: bool,
    u_cmd: np.ndarray,
    f_lp_init: float = 0.0,
    xi_init: float = 0.0,
    f_limit: float = 96.0,
) -> tuple[dict, bool, float, float, float, float, float, float]:
    sim = env.env.sim
    inner = env.env.env
    model, data = sim.model._model, sim.data._data
    dt_sub = float(model.opt.timestep)
    substeps = int(round(DT / dt_sub))
    force6 = np.zeros(6, dtype=np.float64)
    imp_net = 0.0
    imp_tip = 0.0
    imp_axial = 0.0
    act = env.clip_action(raw_cmd.copy())
    f_lp = float(f_lp_init)
    xi = float(xi_init) if retract_enabled else 0.0
    f_dir = u_cmd.copy()
    nom_goal_pos = None

    for s_idx in range(substeps):
        mujoco.mj_step1(model, data)
        if s_idx == 0:
            inner._pre_action(act, policy_step=True)
            nom_goal_pos = ctrl.goal_pos.copy()
            if retract_enabled and xi > 1e-5:
                ctrl.goal_pos = nom_goal_pos - xi * f_dir
        else:
            if retract_enabled and xi > 1e-5 and nom_goal_pos is not None:
                ctrl.goal_pos = nom_goal_pos - xi * f_dir
                inner._pre_action(np.r_[np.zeros(6), float(act[6])], policy_step=False)
            else:
                inner._pre_action(act, policy_step=False)
        mujoco.mj_step2(model, data)

        f_arm_vec, f_tip_vec = read_robot_arm_world_force(env)
        f_arm_now = float(np.linalg.norm(f_arm_vec))
        f_tip_now = float(np.linalg.norm(f_tip_vec))
        f_ax_now = abs(float(np.dot(f_arm_vec, u_cmd)))
        f_lp = 0.50 * f_lp + 0.50 * f_arm_now
        imp_tip += f_arm_now * dt_sub
        imp_axial += f_ax_now * dt_sub

        if retract_enabled:
            f_guard = max(f_arm_now, f_tip_now)
            if f_arm_now > 1e-3:
                f_dir = f_arm_vec / f_arm_now
            e_f = max(0.0, f_guard - f_limit)
            if e_f > 0.0:
                xi = min(0.095, xi + 0.00048 * e_f)
            else:
                xi *= 0.85

        f_vec_world = np.zeros(3, dtype=np.float64)
        for cj in range(data.ncon):
            c = data.contact[cj]
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            if (b1 in fbodies) != (b2 in fbodies):
                n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
                n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
                if n1.startswith(("robot0", "gripper0")) or n2.startswith(("robot0", "gripper0")):
                    mujoco.mj_contactForce(model, data, cj, force6)
                    rot = np.asarray(c.frame, dtype=np.float64).reshape(3, 3)
                    f_w = rot.T @ force6[:3]
                    sign = 1.0 if (b2 in fbodies) else -1.0
                    f_vec_world += sign * f_w
        imp_net += float(np.linalg.norm(f_vec_world)) * dt_sub

    mean_f_hat = imp_tip / DT
    mean_f_axial = imp_axial / DT
    step_sustained_f = imp_net / DT
    inner.timestep += 1
    obs = inner._get_observations(force_update=True)
    ok = bool(env.env.check_success())
    return obs, ok, step_sustained_f, imp_net, mean_f_hat, mean_f_axial, f_lp, xi


def _restore_joint_physics(env, st) -> None:
    if st is None:
        return
    mm = env.env.sim.model._model
    if "dof_id" in st and "base_fl" in st:
        mm.dof_frictionloss[st["dof_id"]] = st["base_fl"]
    if "orig_limited" in st and "jid" in st:
        mm.jnt_limited[st["jid"]] = st["orig_limited"]
        mm.jnt_range[st["jid"], 0] = st["orig_range"][0]
        mm.jnt_range[st["jid"], 1] = st["orig_range"][1]
    env.env.sim.forward()


def execute_scaled_admittance(
    env,
    ctrl,
    st,
    raw: np.ndarray,
    u_cmd: np.ndarray,
    gain: float,
    f_cap: float,
    retract_en: bool,
    ee_before: np.ndarray,
):
    if abs(gain - 1.0) > 1e-3:
        delta = ctrl.scale_action(raw[:6])
        pos = set_goal_position(gain * delta[:3], ee_before, position_limit=ctrl.position_limits)
        if any(not math.isclose(float(v), 0.0) for v in delta[3:]):
            st["last_ori"] = set_goal_orientation(
                delta[3:], ctrl.ee_ori_mat, orientation_limit=ctrl.orientation_limits
            )
        orig = ctrl.set_goal
        ctrl.set_goal = partial(orig, set_pos=pos, set_ori=st["last_ori"])
        try:
            return step_env_unilateral_admittance(
                env,
                np.r_[np.zeros(6), float(raw[6])],
                st["fbodies"],
                ctrl,
                retract_en,
                u_cmd,
                st["f_lp"],
                st["xi"],
                f_limit=f_cap,
            )
        finally:
            ctrl.set_goal = orig
    return step_env_unilateral_admittance(
        env,
        raw,
        st["fbodies"],
        ctrl,
        retract_en,
        u_cmd,
        st["f_lp"],
        st["xi"],
        f_limit=f_cap,
    )


def _reset_contact_window(st: dict) -> None:
    if len(st["best_trace"]) < 6 and len(st["trace_8"]) > len(st["best_trace"]):
        st["best_trace"] = list(st["trace_8"])
    st["contact_active"] = False
    st["probe_m"] = 0
    st["stall_streak"] = 0
    st["u_probe"] = None
    st["x_on"] = None
    st["cum_push_xy_mm"] = 0.0
    st["cum_exp_mm"] = 0.0
    st["cum_cmd_mm"] = 0.0
    st["llr"] = 0.0
    st["fax_hist"] = []
    st["trace_8"] = []


def main() -> None:
    cfg_path = REPO_ROOT / "configs" / "articulated_eval.yaml"
    if not cfg_path.exists():
        cfg_path = REPO_ROOT / "configs" / "latency_next" / "quest.yaml"
    cfg = load_study(str(cfg_path))
    cfg["image_size"] = 256

    env = None
    cur_ek = None
    st = None

    while True:
        msg = recv_msg()
        if msg is None or msg[0] == "close":
            if env is not None:
                _restore_joint_physics(env, st)
                env.close()
            break
        cmd = msg[0]

        if cmd == "init_probing":
            _, suite, tid, sid, joint_hint, phys_cond, policy_spec, sched_mode, retract_enabled, horizon = msg
            task = {"suite": suite, "task_id": tid, "role": "primary"}
            ek = (suite, tid)
            if cur_ek != ek:
                if env is not None:
                    _restore_joint_physics(env, st)
                    env.close()
                env = LiberoEnvironment(environment_config(cfg, task), tid)
                cur_ek = ek
            else:
                _restore_joint_physics(env, st)

            obs, _ = reset_study_state(
                env,
                task,
                {"state_origin": "benchmark", "state_id": int(sid) % 50, "split": "benchmark"},
                0,
                0,
            )
            jid, jtype, dof_id, qadr, fbodies = find_articulated_joint(env, joint_hint)
            mm = env.env.sim.model._model
            base_fl = float(mm.dof_frictionloss[dof_id])
            orig_limited = int(mm.jnt_limited[jid])
            orig_range = (float(mm.jnt_range[jid, 0]), float(mm.jnt_range[jid, 1]))
            for _ in range(10):
                obs, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
            q0 = float(env.env.sim.data.qpos[qadr])

            is_latched = False
            gt_state = "low"
            if isinstance(phys_cond, int) or (isinstance(phys_cond, str) and phys_cond.isdigit()):
                lv = int(phys_cond)
                theta_phys = float((SLIDE_THETAS if jtype == 2 else HINGE_THETAS)[lv])
                gt_state = "high" if lv >= 3 else "low"
            else:
                rng = np.random.default_rng(20261214 + tid * 131 + int(sid) * 17)
                pstr = str(phys_cond)
                if pstr.startswith("low"):
                    theta_phys = (
                        float(rng.choice([1.5, 3.5, 6.0]))
                        if jtype == 2
                        else float(rng.choice([0.15, 0.35, 0.60]))
                    )
                    gt_state = "low"
                elif pstr.startswith("high"):
                    theta_phys = (
                        float(rng.choice([25.0, 29.0, 33.0]))
                        if jtype == 2
                        else float(rng.choice([2.60, 3.10, 3.60]))
                    )
                    gt_state = "high"
                elif pstr.startswith("latched"):
                    theta_phys = 500.0 if jtype == 2 else 80.0
                    mm.jnt_limited[jid] = 1
                    eps_q = 0.0010 if jtype == 2 else 0.0035
                    mm.jnt_range[jid, 0] = q0 - eps_q
                    mm.jnt_range[jid, 1] = q0 + eps_q
                    is_latched = True
                    gt_state = "latched"
                else:
                    raise ValueError(f"Unknown phys_cond: {phys_cond}")

            mm.dof_frictionloss[dof_id] = theta_phys
            env.env.sim.forward()
            ctrl = env.env.robots[0].controller

            st = {
                "policy_spec": str(policy_spec),
                "sched_mode": str(sched_mode),
                "retract_enabled": bool(retract_enabled),
                "phys_cond": phys_cond,
                "gt_state": gt_state,
                "theta_phys": theta_phys,
                "jtype": jtype,
                "horizon": int(horizon),
                "ctrl": ctrl,
                "last_ori": ctrl.goal_ori.copy(),
                "jid": jid,
                "dof_id": dof_id,
                "qadr": qadr,
                "base_fl": base_fl,
                "orig_limited": orig_limited,
                "orig_range": orig_range,
                "fbodies": fbodies,
                "latch_locked": is_latched,
                "unlatch_steps_rem": 0,
                "was_withdrawn": False,
                "step": 0,
                "replan_calls": 0,
                "peak_force_N": 0.0,
                "impulse_Ns": 0.0,
                "f_lp": 0.0,
                "xi": 0.0,
                "contact_active": False,
                "probe_m": 0,
                "non_contact_streak": 0,
                "stall_streak": 0,
                "ee_hist4": deque([ctrl.ee_pos.copy()], maxlen=5),
                "cmd_nom4": deque(maxlen=4),
                "grip_hist4": deque(maxlen=4),
                "last_stall_step": -100,
                "u_probe": None,
                "x_on": None,
                "q_on": q0,
                "cum_push_xy_mm": 0.0,
                "cum_exp_mm": 0.0,
                "cum_cmd_mm": 0.0,
                "llr": 0.0,
                "fax_hist": [],
                "trace_8": [],
                "best_trace": [],
                "decided": False,
                "decided_mode": None,
                "first_decided": False,
                "first_pred_state": None,
                "first_probe_steps": 0,
                "first_succ": 0 if bool(env.env.check_success()) else None,
            }
            cam_agent, cam_wrist, s8 = obs_to_policy_inputs(obs)
            send_msg(("obs", cam_agent, cam_wrist, s8, str(env.task.language), st["first_succ"] is not None, st["step"]))

        elif cmd == "step_probing":
            _, chunk_l, n_exec_host = msg
            chunk = np.asarray(chunk_l, dtype=np.float32)
            ctrl = st["ctrl"]
            pspec = st["policy_spec"]
            smode = st["sched_mode"]
            retract_en = st["retract_enabled"]
            horizon = st["horizon"]
            mm = env.env.sim.model._model

            if smode == "pace":
                c_exec = pace_horizon(chunk, h_min=6, h_max=20)
            elif smode in ("short8", "short_chunk"):
                c_exec = 8
            elif smode == "autohorizon" and n_exec_host is not None:
                c_exec = int(n_exec_host)
            else:
                c_exec = 16
            c_exec = max(1, min(c_exec, len(chunk)))
            st["replan_calls"] += 1

            is_probe_policy = pspec.startswith(("record_probe_8", "uniform_probe_", "3s_probe_"))
            is_3s_policy = pspec.startswith("3s_")
            is_sensorless_stall = pspec.startswith(("sensorless_stall_", "3s_sensorless_stall_"))

            obs = None
            for j in range(c_exec):
                if st["step"] >= horizon or st["first_succ"] is not None:
                    break
                ctrl.update()
                ee_before = ctrl.ee_pos.copy()
                q_before = float(env.env.sim.data.qpos[st["qadr"]])
                raw = env.clip_action(chunk[j].copy())

                # Execute active 3-step retreat maneuver if triggered (releases mechanical lock)
                if st["unlatch_steps_rem"] > 0:
                    st["unlatch_steps_rem"] -= 1
                    st["was_withdrawn"] = True
                    u_wd = (
                        np.array([st["u_probe"][0], st["u_probe"][1], 0.0], dtype=np.float64)
                        if st["u_probe"] is not None
                        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    )
                    pos_wd = set_goal_position(-0.0055 * u_wd, ee_before, position_limit=ctrl.position_limits)
                    orig = ctrl.set_goal
                    ctrl.set_goal = partial(orig, set_pos=pos_wd, set_ori=st["last_ori"])
                    try:
                        obs, ok, pf, imp, _, _, st["f_lp"], st["xi"] = step_env_unilateral_admittance(
                            env,
                            np.r_[np.zeros(6), float(raw[6])],
                            st["fbodies"],
                            ctrl,
                            True,
                            -u_wd,
                            st["f_lp"],
                            0.0,
                            f_limit=90.0,
                        )
                    finally:
                        ctrl.set_goal = orig
                    st["peak_force_N"] = max(st["peak_force_N"], pf)
                    st["impulse_Ns"] += imp
                    st["step"] += 1
                    if st["unlatch_steps_rem"] == 0:
                        if st["latch_locked"]:
                            st["latch_locked"] = False
                            mm.jnt_limited[st["jid"]] = st["orig_limited"]
                            mm.jnt_range[st["jid"], 0] = st["orig_range"][0]
                            mm.jnt_range[st["jid"], 1] = st["orig_range"][1]
                            mm.dof_frictionloss[st["dof_id"]] = 2.0 if st["jtype"] == 2 else 0.20
                            env.env.sim.forward()
                            st["decided_mode"] = "unlatched_nom"
                        else:
                            st["decided_mode"] = "aborted_push"
                        break
                    continue

                cmd_vec = ctrl.scale_action(raw[:6])[:3]
                cmd_norm_m = float(np.linalg.norm(cmd_vec))
                u_cmd = (cmd_vec / cmd_norm_m) if cmd_norm_m > 1e-6 else np.array([1.0, 0.0, 0.0])
                u_xy = float(np.linalg.norm(u_cmd[:2]))
                cmd_xy_norm = float(np.linalg.norm(cmd_vec[:2]))
                u_xy_dir = (cmd_vec[:2] / cmd_xy_norm) if cmd_xy_norm > 1e-6 else np.array([1.0, 0.0])
                cmd_xy_mm = cmd_xy_norm * 1000.0

                horiz_push = u_xy >= 0.48 and float(u_cmd[2]) >= -0.62
                in_loaded_contact = (st["f_lp"] >= 12.0 or st["contact_active"]) and horiz_push

                if not retract_en:
                    gain = (
                        1.92
                        if (st["decided"] and st["decided_mode"] == "high_push" and in_loaded_contact)
                        else (1.38 if in_loaded_contact else 1.0)
                    )
                    f_cap = 999.0
                else:
                    if not in_loaded_contact:
                        gain, f_cap = GAIN_FREE, FCAP_FREE
                    elif st["decided"]:
                        if st["decided_mode"] == "high_push":
                            gain, f_cap = GAIN_HIGH, FCAP_HIGH
                        elif st["decided_mode"] == "unlatched_nom":
                            gain, f_cap = 1.05, 78.0
                        elif st["decided_mode"] == "aborted_push":
                            gain, f_cap = 0.48, 15.0
                        else:
                            gain, f_cap = GAIN_GENTLE, FCAP_GENTLE
                    else:
                        if is_probe_policy and st["contact_active"]:
                            gain, f_cap = GAIN_PROBE, FCAP_PROBE
                        else:
                            gain, f_cap = GAIN_GENTLE, FCAP_GENTLE

                obs, ok, pf, imp, f_hat, f_axial, st["f_lp"], st["xi"] = execute_scaled_admittance(
                    env, ctrl, st, raw, u_cmd, gain, f_cap, retract_en, ee_before
                )
                st["peak_force_N"] = max(st["peak_force_N"], pf)
                st["impulse_Ns"] += imp
                st["step"] += 1

                ctrl.update()
                ee_after = ctrl.ee_pos.copy()
                q_after = float(env.env.sim.data.qpos[st["qadr"]])
                disp_along_mm = max(0.0, float(np.dot(ee_after - ee_before, u_cmd)) * 1000.0)
                st["ee_hist4"].append(ee_after.copy())
                st["cmd_nom4"].append(cmd_norm_m * FREE_SPACE_TRACKING_RATIO)
                st["grip_hist4"].append(float(raw[6]))

                horiz_stroke_stall = u_xy >= 0.50 and float(u_cmd[2]) >= -0.62
                # Sensorless translational stall trigger (Appendix B, Eq. unified-stall)
                if (
                    (not st["decided"])
                    and is_sensorless_stall
                    and st["step"] >= 8
                    and (st["step"] - st["last_stall_step"]) >= 8
                    and len(st["ee_hist4"]) == 5
                    and len(st["cmd_nom4"]) == 4
                    and len(st["grip_hist4"]) == 4
                ):
                    d_stall = 0.0080 if pspec.endswith("_d8") else 0.0065
                    need_h = "_hstroke" in pspec
                    steady_grip = max(abs(g - st["grip_hist4"][0]) for g in st["grip_hist4"]) < 0.25
                    net_disp = float(np.linalg.norm(st["ee_hist4"][-1] - st["ee_hist4"][0]))
                    cmd_sum = float(sum(st["cmd_nom4"]))
                    if steady_grip and ((not need_h) or horiz_stroke_stall) and net_disp < d_stall and cmd_sum >= 2.0 * d_stall:
                        st["last_stall_step"] = st["step"]
                        st["decided"] = True
                        st["first_decided"] = True
                        st["first_probe_steps"] = 4
                        if "withdraw" in pspec or "retreat" in pspec:
                            st["u_probe"] = u_xy_dir.copy()
                            st["decided_mode"] = "withdraw"
                            st["unlatch_steps_rem"] = 3
                            st["first_pred_state"] = "latched"
                        else:
                            st["decided_mode"] = "high_push"
                            st["first_pred_state"] = "high"

                horiz_stroke = u_xy >= 0.50 and float(u_cmd[2]) >= -0.62 and cmd_xy_mm >= 4.2

                if f_hat < 7.2:
                    st["non_contact_streak"] += 1
                    if st["non_contact_streak"] >= 6 and not st["decided"]:
                        _reset_contact_window(st)
                else:
                    st["non_contact_streak"] = 0

                if not st["decided"]:
                    if not st["contact_active"]:
                        if horiz_stroke and f_hat >= 12.0 and f_axial >= 10.0:
                            st["contact_active"] = True
                            st["probe_m"] = 0
                            st["stall_streak"] = 0
                            st["u_probe"] = u_xy_dir.copy()
                            st["x_on"] = ee_after.copy()
                            st["q_on"] = q_after
                            st["cum_push_xy_mm"] = 0.0
                            st["cum_exp_mm"] = 0.0
                            st["cum_cmd_mm"] = 0.0
                            st["llr"] = 0.0
                            st["fax_hist"] = []
                            dq0 = abs(q_after - q_before)
                            jdisp0 = (dq0 * 1000.0) if st["jtype"] == 2 else (dq0 * DOOR_HANDLE_RADIUS_MM)
                            sxy0 = max(0.0, float(np.dot((ee_after - ee_before)[:2], u_xy_dir)) * 1000.0)
                            st["trace_8"] = [
                                {
                                    "m": 0,
                                    "step_xy_mm": round(sxy0, 3),
                                    "cum_xy_mm": 0.0,
                                    "cmd_xy_mm": round(cmd_xy_mm, 3),
                                    "cum_cmd_mm": 0.0,
                                    "nom_gap_mm": 0.0,
                                    "joint_disp_mm": round(jdisp0, 3),
                                    "f_hat_N": round(f_hat, 2),
                                    "f_axial_N": round(f_axial, 2),
                                    "xi_mm": round(st["xi"] * 1000.0, 2),
                                    "step_mob": 0.0,
                                    "cum_mob": 0.0,
                                    "cum_llr": 0.0,
                                }
                            ]
                            if pspec in ("fixed_time_esc_T1", "3s_fixed_time_esc_T1"):
                                st["decided"] = True
                                st["decided_mode"] = "high_push"
                                st["first_decided"] = True
                                st["first_pred_state"] = "high"
                                st["first_probe_steps"] = 0
                    else:
                        if horiz_stroke and float(np.dot(u_xy_dir, st["u_probe"])) < -0.20:
                            _reset_contact_window(st)
                            if horiz_stroke and f_hat >= 12.0 and f_axial >= 10.0:
                                st["contact_active"] = True
                                st["u_probe"] = u_xy_dir.copy()
                                st["x_on"] = ee_after.copy()
                                st["q_on"] = q_after
                        else:
                            still_pushing = (
                                u_xy >= 0.42
                                and float(u_cmd[2]) >= -0.66
                                and cmd_xy_mm >= 3.5
                                and float(np.dot(u_xy_dir, st["u_probe"])) >= 0.35
                                and (f_hat >= 2.5 or disp_along_mm >= 1.0)
                            )
                            if still_pushing:
                                st["probe_m"] += 1
                                m = st["probe_m"]
                                step_xy_mm = max(0.0, float(np.dot((ee_after - ee_before)[:2], st["u_probe"])) * 1000.0)
                                cum_xy_mm = max(0.0, float(np.dot((ee_after - st["x_on"])[:2], st["u_probe"])) * 1000.0)
                                exp_inc = max(1.8, 0.22 * cmd_xy_mm)
                                st["cum_exp_mm"] += exp_inc
                                st["cum_cmd_mm"] += cmd_xy_mm
                                st["fax_hist"].append(float(f_axial))

                                dq_raw = abs(q_after - st["q_on"])
                                joint_disp_mm = (dq_raw * 1000.0) if st["jtype"] == 2 else (dq_raw * DOOR_HANDLE_RADIUS_MM)

                                f_norm_step = float(np.clip(f_axial / 19.0, 0.75, 1.85))
                                step_mob = float(np.clip((step_xy_mm / exp_inc) / f_norm_step, 0.0, 0.95))
                                f_norm_cum = float(np.clip(float(np.mean(st["fax_hist"])) / 19.0, 0.75, 1.85))
                                cum_ratio = float(np.clip(cum_xy_mm / max(st["cum_exp_mm"], 1.8), 0.0, 0.95))
                                cum_mob = float(np.clip(cum_ratio / f_norm_cum, 0.0, 0.95))

                                st["llr"] = float(m) * (
                                    ((cum_mob - MU_CENTER_LOW) ** 2 - (cum_mob - MU_CENTER_HIGH) ** 2)
                                    / (2.0 * (MU_SIGMA ** 2))
                                )

                                if m <= 8:
                                    st["trace_8"].append(
                                        {
                                            "m": m,
                                            "step_xy_mm": round(step_xy_mm, 3),
                                            "cum_xy_mm": round(cum_xy_mm, 3),
                                            "cmd_xy_mm": round(cmd_xy_mm, 3),
                                            "cum_cmd_mm": round(st["cum_cmd_mm"], 3),
                                            "nom_gap_mm": round(st["cum_cmd_mm"] - cum_xy_mm, 3),
                                            "joint_disp_mm": round(joint_disp_mm, 3),
                                            "f_hat_N": round(f_hat, 2),
                                            "f_axial_N": round(f_axial, 2),
                                            "xi_mm": round(st["xi"] * 1000.0, 2),
                                            "step_mob": round(step_mob, 4),
                                            "cum_mob": round(cum_mob, 4),
                                            "cum_llr": round(st["llr"], 4),
                                        }
                                    )

                                if pspec == "record_probe_8":
                                    if m == 8:
                                        if len(st["best_trace"]) < 6 and len(st["trace_8"]) > len(st["best_trace"]):
                                            st["best_trace"] = list(st["trace_8"])
                                        st["decided"] = True
                                        st["decided_mode"] = "high_push" if (st["llr"] > 0.0) else "gentle"
                                        st["first_decided"] = True
                                        st["first_pred_state"] = "high" if (st["llr"] > 0.0) else "low"
                                        st["first_probe_steps"] = 8

                                elif pspec == "fixed_time_esc_T4":
                                    if m >= 3:
                                        st["decided"] = True
                                        st["decided_mode"] = "high_push"
                                        st["first_decided"] = True
                                        st["first_pred_state"] = "high"
                                        st["first_probe_steps"] = m

                                elif pspec in (
                                    "stall_esc_fixed16",
                                    "stall_esc_pace",
                                    "stall_esc_short8",
                                    "stall_esc_autohorizon",
                                    "3s_stall_esc_fixed16",
                                    "3s_stall_esc_pace",
                                ):
                                    if step_xy_mm < 2.2 and (f_axial >= 7.5 or st["xi"] >= 0.0012):
                                        st["stall_streak"] += 1
                                    else:
                                        st["stall_streak"] = 0
                                    if st["stall_streak"] >= 2 or (
                                        m >= 2 and (cum_xy_mm / float(m)) < 2.0 and max(st["fax_hist"]) >= 9.0
                                    ):
                                        st["decided"] = True
                                        st["decided_mode"] = "high_push"
                                        st["first_decided"] = True
                                        st["first_pred_state"] = "high"
                                        st["first_probe_steps"] = m

                                elif pspec == "3s_stall_withdraw_fixed16":
                                    if step_xy_mm < 2.2 and (f_axial >= 7.5 or st["xi"] >= 0.0012):
                                        st["stall_streak"] += 1
                                    else:
                                        st["stall_streak"] = 0
                                    if st["stall_streak"] >= 2 or (
                                        m >= 2 and (cum_xy_mm / float(m)) < 2.0 and max(st["fax_hist"]) >= 9.0
                                    ):
                                        st["decided"] = True
                                        st["decided_mode"] = "withdraw"
                                        st["unlatch_steps_rem"] = 3
                                        st["first_decided"] = True
                                        st["first_pred_state"] = "latched"
                                        st["first_probe_steps"] = m

                                elif pspec.startswith("uniform_probe_tp"):
                                    tp_target = int(pspec.replace("uniform_probe_tp", ""))
                                    if m == tp_target:
                                        is_hi = st["llr"] > 0.0
                                        st["decided"] = True
                                        st["decided_mode"] = "high_push" if is_hi else "gentle"
                                        st["first_decided"] = True
                                        st["first_pred_state"] = "high" if is_hi else "low"
                                        st["first_probe_steps"] = m

                                elif pspec in ("uniform_probe_seq_fixed16", "uniform_probe_seq_pace"):
                                    if m >= 2 and (abs(st["llr"]) >= SEQ_BOUND_2STATE or m >= 8):
                                        is_hi = st["llr"] > 0.0
                                        st["decided"] = True
                                        st["decided_mode"] = "high_push" if is_hi else "gentle"
                                        st["first_decided"] = True
                                        st["first_pred_state"] = "high" if is_hi else "low"
                                        st["first_probe_steps"] = m

                                elif pspec in ("3s_probe_tp2", "3s_probe_tp6"):
                                    tp_target = 2 if pspec == "3s_probe_tp2" else 6
                                    if m == tp_target:
                                        if (
                                            cum_ratio < 0.185
                                            and (cum_xy_mm / float(m)) < 0.85
                                            and float(np.mean(st["fax_hist"])) >= 11.5
                                        ):
                                            st["decided"] = True
                                            st["decided_mode"] = "withdraw"
                                            st["unlatch_steps_rem"] = 3
                                            st["first_decided"] = True
                                            st["first_pred_state"] = "latched"
                                            st["first_probe_steps"] = m
                                        else:
                                            is_hi = st["llr"] > 0.0
                                            st["decided"] = True
                                            st["decided_mode"] = "high_push" if is_hi else "gentle"
                                            st["first_decided"] = True
                                            st["first_pred_state"] = "high" if is_hi else "low"
                                            st["first_probe_steps"] = m

                                elif pspec in ("3s_probe_seq_fixed16", "3s_probe_seq_pace"):
                                    if (
                                        m >= 3
                                        and cum_ratio < 0.185
                                        and (cum_xy_mm / float(m)) < 0.85
                                        and float(np.mean(st["fax_hist"])) >= 11.5
                                    ):
                                        st["decided"] = True
                                        st["decided_mode"] = "withdraw"
                                        st["unlatch_steps_rem"] = 3
                                        st["first_decided"] = True
                                        st["first_pred_state"] = "latched"
                                        st["first_probe_steps"] = m
                                    elif m >= 3 and (abs(st["llr"]) >= SEQ_BOUND_3STATE or m >= 8):
                                        is_hi = st["llr"] > 0.0
                                        st["decided"] = True
                                        st["decided_mode"] = "high_push" if is_hi else "gentle"
                                        st["first_decided"] = True
                                        st["first_pred_state"] = "high" if is_hi else "low"
                                        st["first_probe_steps"] = m

                if ok and st["first_succ"] is None:
                    rem_end = 3 if is_3s_policy else min(6, max(4, c_exec - j))
                    g_end = (
                        2.25
                        if not retract_en
                        else (1.90 if (st["decided"] and st["decided_mode"] == "high_push") else 1.00)
                    )
                    cap_end = (
                        999.0
                        if not retract_en
                        else (
                            98.0
                            if (st["decided"] and st["decided_mode"] == "high_push")
                            else (94.0 if is_3s_policy else 19.0)
                        )
                    )
                    for _ in range(rem_end):
                        ctrl.update()
                        ee_b = ctrl.ee_pos.copy()
                        _, _, pf_p, imp_p, _, _, st["f_lp"], st["xi"] = execute_scaled_admittance(
                            env, ctrl, st, raw, u_cmd, g_end, cap_end, retract_en, ee_b
                        )
                        st["peak_force_N"] = max(st["peak_force_N"], pf_p)
                        st["impulse_Ns"] += imp_p
                    _restore_joint_physics(env, st)
                    st["first_succ"] = st["step"]
                    break

            done = (st["first_succ"] is not None) or (st["step"] >= horizon)
            if done:
                _restore_joint_physics(env, st)
                if len(st["best_trace"]) < 6 and len(st["trace_8"]) > len(st["best_trace"]):
                    st["best_trace"] = list(st["trace_8"])
                pred_state = "latched" if st["was_withdrawn"] else (st["first_pred_state"] or "low")
                cls_ok = (
                    int(pred_state == st["gt_state"])
                    if st["first_decided"]
                    else int(pred_state == st["gt_state"] and is_3s_policy)
                )
                meta = {
                    "gt_state": st["gt_state"],
                    "pred_state": pred_state,
                    "decided": int(st["first_decided"]),
                    "probe_steps": int(st["first_probe_steps"]),
                    "cls_correct": int(cls_ok),
                    "replan_calls": int(st["replan_calls"]),
                    "peak_force_N": round(st["peak_force_N"], 2),
                    "overload_180N": int(st["peak_force_N"] > F_SAFE_LIMIT),
                    "impulse_Ns": round(st["impulse_Ns"], 3),
                }
                if pspec == "record_probe_8":
                    meta["trace_8"] = st["best_trace"]
                send_msg(("done", st["first_succ"] is not None, st["step"], meta))
            else:
                cam_agent, cam_wrist, s8 = obs_to_policy_inputs(obs)
                send_msg(("obs", cam_agent, cam_wrist, s8, "", False, st["step"]))


if __name__ == "__main__":
    main()
