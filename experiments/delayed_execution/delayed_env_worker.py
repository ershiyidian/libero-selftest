#!/usr/bin/env python3
"""Subprocess MuJoCo / LIBERO environment worker for Section 3 delayed execution."""
from __future__ import annotations

from collections import deque
from functools import partial
import math
import os
from pathlib import Path
import pickle
import struct
import sys

import numpy as np

REPO_ROOT = Path(os.environ.get("LIBERO_SELFTEST_ROOT", str(Path(__file__).resolve().parents[2])))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

gpu_id = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("LIBERO_CONFIG_PATH", str(REPO_ROOT / "cache" / "libero_config"))

_real_stdout = sys.stdout.buffer
sys.stdout = sys.stderr

from robosuite.utils.control_utils import set_goal_orientation, set_goal_position
from vla_branch_lab.envs.libero import LiberoEnvironment
from vla_branch_lab.latency.initial_states import environment_config, reset_study_state
from vla_branch_lab.latency.resources import prepare_runtime
from vla_branch_lab.latency.study_config import load_study

DT = 0.050
D_MIN_M = 0.0045
EPS_BLEND = 1e-4
CALIBRATED_GAMMA = {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.58, 4: 0.51, 5: 0.48, 6: 0.45, 7: 0.39, 8: 0.34}


def closed_form_gamma(r: int) -> float:
    return 1.0 if r <= 2 else 1.0 / math.sqrt(float(r))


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
    return pickle.loads(data) if data is not None else None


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


def obs_to_smolvla(obs: dict, s8_override: np.ndarray | None = None):
    cam1 = np.asarray(obs["agentview_image"], dtype=np.uint8)[::-1, ::-1].copy()
    cam2 = np.asarray(obs["robot0_eye_in_hand_image"], dtype=np.uint8)[::-1, ::-1].copy()
    if s8_override is not None:
        state8 = np.asarray(s8_override, dtype=np.float32)
    else:
        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
        aa = quat_to_aa(np.asarray(obs["robot0_eef_quat"], dtype=np.float64))
        grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[:2]
        state8 = np.concatenate([eef_pos, aa, grip]).astype(np.float32)
    return cam1.tobytes(), cam2.tobytes(), state8.tolist()


def vlash_rollforward_s8(obs: dict, ctrl, cmd_list: list[np.ndarray]) -> np.ndarray:
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    aa = quat_to_aa(np.asarray(obs["robot0_eef_quat"], dtype=np.float64)).astype(np.float64)
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[:2].copy()
    for q_cmd in cmd_list:
        delta = ctrl.scale_action(np.asarray(q_cmd[:6], dtype=np.float64))
        eef_pos = eef_pos + delta[:3]
        if ctrl.position_limits is not None:
            eef_pos = np.clip(eef_pos, ctrl.position_limits[0], ctrl.position_limits[1])
        aa = aa + 0.5 * delta[3:6]
        if float(q_cmd[6]) > 0.2:
            grip = np.array([0.002, -0.002], dtype=np.float32)
        elif float(q_cmd[6]) < -0.2:
            grip = np.array([0.038, -0.038], dtype=np.float32)
    return np.concatenate([eef_pos.astype(np.float32), aa.astype(np.float32), grip]).astype(np.float32)


def find_manipuland_body(env) -> int | None:
    m = env.env.sim.model
    lang = str(env.task.language).lower()
    keys = ["bowl", "mug", "moka", "wine_bottle", "cream_cheese", "alphabet_soup", "butter", "milk", "ketchup", "tomato_sauce", "pudding"]
    for kw in keys:
        if kw in lang:
            for bid in range(m.nbody):
                nm = m.body(bid).name or ""
                if kw in nm.lower() and "main" in nm.lower():
                    return bid
    return None


def step_with_target_correction(
    env,
    ctrl,
    raw_cmd: np.ndarray,
    ee_now: np.ndarray,
    ee_rem: np.ndarray,
    d_rem: int,
    last_ori: np.ndarray,
    use_closed_form: bool = False,
):
    if d_rem <= 0:
        obs, ok, _ = env.step(raw_cmd)
        return obs, ok, last_ori
    gamma_eff = closed_form_gamma(int(d_rem)) if use_closed_form else CALIBRATED_GAMMA.get(int(d_rem), 0.34)
    delta = ctrl.scale_action(raw_cmd[:6])
    v_obs = (ee_now - ee_rem) / (float(d_rem) * DT)
    v_cmd = delta[:3] / DT
    nv_obs2 = float(np.dot(v_obs, v_obs))
    nv_cmd2 = float(np.dot(v_cmd, v_cmd))
    w_n = nv_obs2 / (nv_obs2 + nv_cmd2 + EPS_BLEND)
    ref_pos = (1.0 - w_n) * ee_now + w_n * ee_rem
    eff_gain = (1.0 - w_n) * gamma_eff + w_n * 1.0
    pos = set_goal_position(eff_gain * delta[:3], ref_pos, position_limit=ctrl.position_limits)
    if any(not math.isclose(float(v), 0.0) for v in delta[3:]):
        last_ori = set_goal_orientation(eff_gain * delta[3:], ctrl.ee_ori_mat, orientation_limit=ctrl.orientation_limits)
    orig = ctrl.set_goal
    ctrl.set_goal = partial(orig, set_pos=pos, set_ori=last_ori)
    try:
        obs, ok, _ = env.step(np.r_[np.zeros(6), float(raw_cmd[6])])
    finally:
        ctrl.set_goal = orig
    return obs, ok, last_ori


def sample_next_schedule_delay(rng: np.random.Generator, regime: str, step: int) -> tuple[int, int]:
    if regime in ("step_100_to_300", "step_2_to_6"):
        return (2, 4) if step < 60 else (6, 4)
    if regime in ("burst_100_350", "burst_2_7"):
        return (7, 4) if (rng.random() < 0.30) else (2, 4)
    raise ValueError(f"Unsupported latency schedule: {regime}")


def main() -> None:
    prepare_runtime(REPO_ROOT)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    cfg = load_study(str(REPO_ROOT / "configs" / "latency_next" / "quest.yaml"))
    cfg["image_size"] = 256
    env = None
    cur_ek = None
    st = None

    while True:
        msg = recv_msg()
        if msg is None or msg[0] == "close":
            if env is not None:
                env.close()
            break
        cmd = msg[0]

        if cmd in ("init_fixed_delay", "init_vlash_eval"):
            _, suite, tid, sid, delay, mode, horizon, h_chunk, c_exec = msg
            task = {"suite": suite, "task_id": tid, "role": "primary"}
            ek = (suite, tid)
            if cur_ek != ek:
                if env is not None:
                    env.close()
                env = LiberoEnvironment(environment_config(cfg, task), tid)
                cur_ek = ek
            obs, _ = reset_study_state(env, task, {"state_origin": "benchmark", "state_id": sid, "split": "benchmark"}, 0, int(delay))
            for _ in range(10):
                obs, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
            ctrl = env.env.robots[0].controller
            ctrl.update()
            d_int = int(delay)
            st = {
                "tag": "obs_vlash" if cmd == "init_vlash_eval" else "obs",
                "delay": d_int,
                "mode": str(mode),
                "horizon": int(horizon),
                "h_chunk": int(h_chunk),
                "c_exec": int(c_exec),
                "ctrl": ctrl,
                "last_ori": ctrl.goal_ori.copy(),
                "ee_ring": {0: ctrl.ee_pos.copy()},
                "inflight": deque([(np.zeros(7, np.float32), 0, 0) for _ in range(d_int)]),
                "pending_chunks": {},
                "last_grip": -1.0,
                "step": 0,
                "replan_calls": 0,
                "empty_cycles": 0,
                "k0_list": [],
                "obj_bid": find_manipuland_body(env),
                "first_contact_r_mm": None,
                "first_succ": 0 if bool(env.env.check_success()) else None,
            }
            c1, c2, s8 = obs_to_smolvla(obs)
            if st["tag"] == "obs_vlash":
                send_msg(("obs_vlash", c1, c2, s8, str(env.task.language), st["first_succ"] is not None, st["step"], [], d_int))
            else:
                send_msg(("obs", c1, c2, s8, str(env.task.language), st["first_succ"] is not None, st["step"], []))

        elif cmd in ("step_fixed_delay", "step_vlash_eval"):
            chunk_l = msg[1]
            chunk = np.asarray(chunk_l, dtype=np.float32)
            ctrl = st["ctrl"]
            delay = st["delay"]
            mode = st["mode"]
            horizon = st["horizon"]
            h_avail = int(msg[2]) if len(msg) > 2 and msg[2] is not None else st["h_chunk"]
            h_chunk = min(h_avail, len(chunk))
            c_exec = st["c_exec"]
            t_obs = st["step"]
            ctrl.update()
            st["ee_ring"][t_obs] = ctrl.ee_pos.copy()
            st["replan_calls"] += 1
            st["pending_chunks"][t_obs + delay] = (chunk[:h_chunk].copy(), t_obs)

            use_cf = mode in ("gated_closedform", "rtc_gated_closedform", "gated_sqrt", "rtc_gated_sqrt")
            is_gated = mode in ("gated_calibrated", "gated_closedform", "rtc_gated_closedform", "gated_alg1_fixed", "gated_sqrt", "rtc_gated_sqrt")

            obs = None
            for _ in range(c_exec):
                if st["step"] >= horizon or st["first_succ"] is not None:
                    break
                now_s = st["step"]
                ctrl.update()
                ee_now = ctrl.ee_pos.copy()
                st["ee_ring"][now_s] = ee_now

                if now_s in st["pending_chunks"]:
                    arr_chunk, arr_t_obs = st["pending_chunks"].pop(now_s)
                    ee_at_obs = st["ee_ring"].get(arr_t_obs, ee_now)
                    disp_m = float(np.linalg.norm(ee_now - ee_at_obs))
                    if is_gated:
                        if delay > 0 and (h_chunk - delay) > (c_exec / 2.0) and disp_m >= D_MIN_M:
                            k0 = min(delay, len(arr_chunk) - 1)
                        else:
                            k0 = 0
                        d_rem = max(0, delay - k0) if (delay > 0 and disp_m >= D_MIN_M) else 0
                    elif mode in ("prefix", "rtc_guided", "rtc_align"):
                        k0 = min(delay, len(arr_chunk) - 1)
                        d_rem = 0
                    else:
                        k0 = 0
                        d_rem = 0
                    st["k0_list"].append(int(k0))
                    st["inflight"].clear()
                    for src_i in range(k0, len(arr_chunk)):
                        st["inflight"].append((arr_chunk[src_i].copy(), d_rem, arr_t_obs))

                if st["inflight"]:
                    raw_act, d_rem_step, _ = st["inflight"].popleft()
                    st["last_grip"] = float(raw_act[6])
                else:
                    raw_act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(st["last_grip"])], dtype=np.float32)
                    d_rem_step = 0
                    if now_s >= delay:
                        st["empty_cycles"] += 1
                raw_act = env.clip_action(raw_act)

                if is_gated and d_rem_step > 0 and now_s >= delay:
                    ee_rem = st["ee_ring"].get(max(0, now_s - d_rem_step), ee_now)
                    obs, ok, st["last_ori"] = step_with_target_correction(
                        env, ctrl, raw_act, ee_now, ee_rem, d_rem_step, st["last_ori"], use_closed_form=use_cf
                    )
                else:
                    obs, ok, _ = env.step(raw_act)

                st["step"] += 1
                if ok and st["first_succ"] is None:
                    st["first_succ"] = st["step"]

            for k_old in [k for k in st["ee_ring"] if k < st["step"] - 24]:
                del st["ee_ring"][k_old]

            done = (st["first_succ"] is not None) or (st["step"] >= horizon)
            if done:
                meta = {
                    "replan_calls": st["replan_calls"],
                    "empty_cycles": st["empty_cycles"],
                    "mean_k0": round(float(np.mean(st["k0_list"])), 2) if st["k0_list"] else 0.0,
                }
                send_msg(("done", st["first_succ"] is not None, st["step"], meta))
            else:
                q_cmds = [x[0] for x in list(st["inflight"])[:delay]]
                s8_ov = vlash_rollforward_s8(obs, ctrl, q_cmds) if (mode in ("vlash_zero", "vlash_ft", "vlash_offset_ft") and delay > 0) else None
                c1, c2, s8 = obs_to_smolvla(obs, s8_override=s8_ov)
                leftover = [x[0].tolist() for x in list(st["inflight"])[:16]]
                if st["tag"] == "obs_vlash":
                    send_msg(("obs_vlash", c1, c2, s8, "", False, st["step"], leftover, delay))
                else:
                    send_msg(("obs", c1, c2, s8, "", False, st["step"], leftover))

        elif cmd == "init_latency_schedule":
            _, suite, tid, sid, regime, method, horizon = msg
            task = {"suite": suite, "task_id": tid, "role": "primary"}
            ek = (suite, tid)
            if cur_ek != ek:
                if env is not None:
                    env.close()
                env = LiberoEnvironment(environment_config(cfg, task), tid)
                cur_ek = ek
            obs, _ = reset_study_state(env, task, {"state_origin": "benchmark", "state_id": sid, "split": "benchmark"}, 0, 4)
            for _ in range(10):
                obs, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
            ctrl = env.env.robots[0].controller
            ctrl.update()
            rng = np.random.default_rng(20261126 + int(tid) * 131 + int(sid) * 29)
            d0, d_nom = sample_next_schedule_delay(rng, str(regime), 0)
            st = {
                "regime": str(regime),
                "method": str(method),
                "horizon": int(horizon),
                "ctrl": ctrl,
                "last_ori": ctrl.goal_ori.copy(),
                "rng": rng,
                "d_cur": d0,
                "d_est": d_nom,
                "ee_ring": {0: ctrl.ee_pos.copy()},
                "active_plan": deque(),
                "active_d_rem": 0,
                "step": 0,
                "replan_calls": 0,
                "first_succ": 0 if bool(env.env.check_success()) else None,
            }
            c1, c2, s8 = obs_to_smolvla(obs)
            send_msg(("obs_latency", c1, c2, s8, str(env.task.language), st["first_succ"] is not None, st["step"], st["d_est"], 9))

        elif cmd == "step_latency_schedule":
            _, chunk_l = msg
            chunk = np.asarray(chunk_l, dtype=np.float32)
            h_chunk = min(16, len(chunk))
            ctrl = st["ctrl"]
            method = st["method"]
            horizon = st["horizon"]
            h_period = 9
            t_obs = st["step"]
            d_real = int(st["d_cur"])
            d_est = int(st["d_est"])
            st["replan_calls"] += 1

            ctrl.update()
            ee_t_obs = ctrl.ee_pos.copy()
            st["ee_ring"][t_obs] = ee_t_obs

            obs = None
            sh_used = 0
            for s_idx in range(h_period):
                if st["step"] >= horizon or st["first_succ"] is not None:
                    break
                ctrl.update()
                ee_now = ctrl.ee_pos.copy()
                st["ee_ring"][st["step"]] = ee_now

                if s_idx < d_real:
                    has_plan = len(st["active_plan"]) > 0
                    raw_cmd = env.clip_action(st["active_plan"].popleft() if has_plan else np.zeros(7, np.float32))
                    d_rem_in = int(st["active_d_rem"]) if has_plan else 0
                    if has_plan and d_rem_in > 0:
                        ee_rem = st["ee_ring"].get(max(0, st["step"] - d_rem_in), ee_now)
                        obs, ok, st["last_ori"] = step_with_target_correction(env, ctrl, raw_cmd, ee_now, ee_rem, d_rem_in, st["last_ori"])
                    else:
                        obs, ok, _ = env.step(raw_cmd)
                else:
                    if s_idx == d_real:
                        disp_m = float(np.linalg.norm(ee_now - ee_t_obs))
                        d_cand = d_est if method == "previous_delay" else d_real
                        if method == "raw":
                            sh_used, d_rem_new = 0, 0
                        elif method in ("prefix", "rtc_guided"):
                            sh_used, d_rem_new = min(d_cand, h_chunk - 1), 0
                        else:
                            if (h_chunk - d_cand) > (h_period / 2.0) and disp_m >= D_MIN_M:
                                sh_used = min(d_cand, h_chunk - 1)
                            else:
                                sh_used = 0
                            d_rem_new = max(0, d_real - sh_used) if disp_m >= D_MIN_M else 0
                        st["active_plan"].clear()
                        st["active_d_rem"] = d_rem_new
                        for m_i in range(sh_used, h_chunk):
                            st["active_plan"].append(chunk[m_i].copy())

                    raw_cmd = env.clip_action(st["active_plan"].popleft() if len(st["active_plan"]) > 0 else chunk[h_chunk - 1].copy())
                    d_rem_cur = int(st["active_d_rem"])
                    if d_rem_cur > 0:
                        ee_rem = st["ee_ring"].get(max(0, st["step"] - d_rem_cur), ee_now)
                        obs, ok, st["last_ori"] = step_with_target_correction(env, ctrl, raw_cmd, ee_now, ee_rem, d_rem_cur, st["last_ori"])
                    else:
                        obs, ok, _ = env.step(raw_cmd)

                st["step"] += 1
                if ok and st["first_succ"] is None:
                    st["first_succ"] = st["step"]

            for k_old in [k for k in st["ee_ring"] if k < st["step"] - 24]:
                del st["ee_ring"][k_old]

            done = (st["first_succ"] is not None) or (st["step"] >= horizon)
            if done:
                send_msg(("done", st["first_succ"] is not None, st["step"], {"replan_calls": st["replan_calls"]}))
            else:
                st["d_est"] = int(d_real)
                st["d_cur"], _ = sample_next_schedule_delay(st["rng"], st["regime"], st["step"])
                leftover_idx = int(sh_used + (h_period - d_real))
                c1, c2, s8 = obs_to_smolvla(obs)
                send_msg(("obs_latency", c1, c2, s8, "", False, st["step"], st["d_est"], leftover_idx))


if __name__ == "__main__":
    main()
