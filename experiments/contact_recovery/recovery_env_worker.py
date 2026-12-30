#!/usr/bin/env python3
"""Unified LIBERO environment worker and flow/RTC inference runner for contact recovery.

Supports:
  - 40-task LIBERO Nominal benchmark and 12-task Paired Free vs. Latched contact arrest
  - Execution schedules: fixed (c_exec=24), pace (adaptive speed-valley horizon),
    fixed_stall, and pace_stall
  - Stall detectors:
      * primary: vertical lift < 8 mm and wrist rotation Frobenius norm >= 0.205
      * translational: stateless 8-step debounced ||x_t - x_{t-4}||_2 < D_stall
        and sum ||dx_cmd||_2 >= cmd_ratio * D_stall
  - Optional arrest without imposed wrist rotation (--no-arrest-rotation)
  - Delayed prefix selection: raw, uncond_pref, rtc_guided, pred_only_nostall,
    gated_alg1_fixed (calibrated gain), gated_sqrt (closed-form 1/sqrt(r) gain),
    and rtc_measured_motion
  - ExactRTCRunner: Euler flow-matching inference with autograd VJP guided RTC
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
from functools import partial
import math
import os
import pickle
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DT = 0.050
ETA_SCALE = 0.2549
V_PRED_GATE_MPS = 0.045
EPS_BLEND = 1e-4
CALIBRATED_GAMMA_C8 = {
    0: 1.0,
    1: 1.0,
    2: 1.0,
    3: 1.0,
    4: 0.51,
    5: 0.48,
    6: 0.45,
    7: 0.39,
    8: 0.34,
}

BIFURC_TASKS: List[Tuple[str, int]] = [
    ("libero_spatial", 0),
    ("libero_spatial", 1),
    ("libero_spatial", 2),
    ("libero_spatial", 6),
    ("libero_object", 0),
    ("libero_object", 1),
    ("libero_object", 2),
    ("libero_goal", 1),
    ("libero_goal", 3),
    ("libero_goal", 8),
    ("libero_10", 1),
    ("libero_10", 3),
]
ALL_SUITES: Tuple[str, ...] = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def closed_form_gamma(r: int) -> float:
    """Closed-form under-relaxation gain schedule 1/sqrt(r) for r >= 3."""
    return 1.0 if r <= 2 else (1.0 / math.sqrt(float(r)))


def _read_exact(stream, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def send_msg(stream, obj) -> None:
    """Send a length-prefixed pickled message to a binary stream or Popen object."""
    target = stream.stdin if hasattr(stream, "stdin") else stream
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    target.write(struct.pack("!I", len(data)) + data)
    target.flush()


def recv_msg(stream):
    """Receive a length-prefixed pickled message from a binary stream or Popen object."""
    source = stream.stdout if hasattr(stream, "stdout") else stream
    hdr = _read_exact(source, 4)
    if not hdr or len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    payload = _read_exact(source, n)
    if payload is None:
        return None
    return pickle.loads(payload)


def quat_to_aa(quat: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternion to axis-angle vector."""
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if den <= 1e-10:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * math.acos(w)
    return (quat[:3] / den * angle).astype(np.float32)


def obs_to_smolvla(obs: dict) -> Tuple[bytes, bytes, List[float]]:
    """Convert LIBERO observation dict to dual 256x256 RGB bytes and 8-D proprio."""
    cam1 = np.asarray(obs["agentview_image"], dtype=np.uint8)[::-1, ::-1].copy()
    cam2 = np.asarray(obs["robot0_eye_in_hand_image"], dtype=np.uint8)[::-1, ::-1].copy()
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    aa = quat_to_aa(np.asarray(obs["robot0_eef_quat"], dtype=np.float64))
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[:2]
    state8 = np.concatenate([eef_pos, aa, grip]).astype(np.float32)
    return cam1.tobytes(), cam2.tobytes(), state8.tolist()


def find_all_manipuland_bodies(env) -> List[int]:
    """Return MuJoCo body IDs corresponding to movable manipuland objects."""
    m = env.env.sim.model
    mm = m._model
    out: List[int] = []
    skip = (
        "world",
        "table",
        "robot0",
        "gripper0",
        "mount",
        "cabinet",
        "stove",
        "microwave",
        "rack",
        "plate",
        "basket",
        "caddy",
    )
    keys = (
        "bowl",
        "mug",
        "moka",
        "bottle",
        "cheese",
        "soup",
        "butter",
        "milk",
        "ketchup",
        "sauce",
        "pudding",
        "ramekin",
        "book",
    )
    for bid in range(1, m.nbody):
        bn = (m.body_id2name(bid) or "").lower()
        if "visual" in bn or any(s in bn for s in skip):
            continue
        if int(mm.body_jntnum[bid]) > 0 or any(k in bn for k in keys):
            out.append(int(bid))
    return out


def pace_horizon(chunk: np.ndarray, h_min: int = 18, h_max: int = 24, min_drop: float = 0.42) -> int:
    """Select an execution horizon at the first kinematic speed valley within [h_min, h_max]."""
    sp = np.linalg.norm(chunk[: min(26, len(chunk)), :3], axis=-1)
    sm = np.convolve(sp, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    p_ref = float(np.max(sm[: min(h_max, len(sm))])) if len(sm) > 0 else 1.0
    for r_idx in range(h_min, min(22, len(sm) - 1)):
        if sm[r_idx] <= sm[r_idx - 1] and sm[r_idx] <= sm[r_idx + 1] and (p_ref - float(sm[r_idx])) >= min_drop:
            return r_idx + 1
    return min(h_max, len(chunk))


def sample_delay_steps(rng: np.random.Generator, regime: str) -> Tuple[int, int]:
    """Sample inference delay (steps at 20 Hz) for a given latency regime."""
    if regime == "stat_0":
        return 0, 0
    if regime == "stat_2":
        return 2, 2
    if regime == "stat_4":
        return 4, 4
    if regime == "stat_6":
        return 6, 6
    if regime == "burst_2_7":
        return (7, 4) if (rng.random() < 0.30) else (2, 4)
    raise ValueError(f"Unknown delay regime: {regime}")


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
    """Execute one OSC command with velocity-blended reference pose and gain damping."""
    if d_rem <= 0:
        obs, ok, _ = env.step(raw_cmd)
        return obs, ok, last_ori
    gamma_eff = closed_form_gamma(int(d_rem)) if use_closed_form else CALIBRATED_GAMMA_C8.get(int(d_rem), 0.34)
    delta = ctrl.scale_action(raw_cmd[:6])
    v_obs = (ee_now - ee_rem) / (float(d_rem) * DT)
    v_cmd = delta[:3] / DT
    nv_obs2 = float(np.dot(v_obs, v_obs))
    nv_cmd2 = float(np.dot(v_cmd, v_cmd))
    w_n = nv_obs2 / (nv_obs2 + nv_cmd2 + EPS_BLEND)
    ref_pos = (1.0 - w_n) * ee_now + w_n * ee_rem
    eff_gain = (1.0 - w_n) * gamma_eff + w_n * 1.0

    from robosuite.utils.control_utils import set_goal_orientation, set_goal_position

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


class ExactRTCRunner:
    """SmolVLA-450M Euler flow-matching runner with autograd VJP guided RTC.

    Enables gradient tracking on the latent action state x_t prior to each
    denoising step so the guidance correction computes the exact vector-Jacobian
    product grad_{x_t} <prev - x1_hat, weights>.
    """

    def __init__(self, pol, a_mean, a_std, dev, use_bf16: bool = True, max_guidance_weight: float = 5.0):
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        self.pol = pol
        self.a_mean = a_mean
        self.a_std = a_std
        self.dev = dev
        self.use_bf16 = use_bf16
        self._make_att_2d_masks = make_att_2d_masks
        self.max_guidance_weight = float(max_guidance_weight)

    def _prefill(self, batch: dict):
        m = self.pol.model
        images, img_masks = self.pol.prepare_images(batch)
        state = self.pol.prepare_state(batch)
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]
        prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d = self._make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_pos_ids = prefix_pad_masks.cumsum(dim=1) - 1
        _, past_kv = m.vlm_with_expert.forward(
            attention_mask=prefix_att_2d,
            position_ids=prefix_pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=m.config.use_cache,
        )
        return state.shape[0], prefix_pad_masks, past_kv

    @staticmethod
    def linear_prefix_weights(start: int, end: int, total: int, dev):
        import torch

        start = min(start, end)
        w = torch.zeros(total, device=dev, dtype=torch.float32)
        if start > 0:
            w[:start] = 1.0
        span = max(0, min(end, total) - start)
        if span > 0:
            w[start : start + span] = torch.linspace(1.0, 0.0, span + 2, device=dev)[1:-1]
        return w.view(1, total, 1)

    def infer(
        self,
        batch: dict,
        use_rtc: bool = False,
        leftover_raw: Optional[list] = None,
        delay_steps: int = 0,
        exec_horizon: int = 24,
        num_steps: int = 10,
    ) -> np.ndarray:
        import torch

        m = self.pol.model
        amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if self.use_bf16 else contextlib.nullcontext
        c_size = int(m.config.chunk_size)
        max_adim = int(m.config.max_action_dim)

        with torch.no_grad(), amp_ctx():
            bsize, prefix_pad_masks, past_kv = self._prefill(batch)
            x_t = m.sample_noise((bsize, c_size, max_adim), self.dev)

        d_eff = 0
        prev_pad = None
        w_mask = None
        if use_rtc and leftover_raw and delay_steps > 0:
            lo_np = np.asarray(leftover_raw, dtype=np.float32)
            if lo_np.ndim == 2 and len(lo_np) > 0:
                d_eff = min(int(delay_steps), len(lo_np), c_size - 2)
                eh = min(max(d_eff, int(exec_horizon)), len(lo_np), c_size)
                lo_norm7 = (torch.from_numpy(lo_np[:eh]).to(self.dev, dtype=torch.float32) - self.a_mean) / self.a_std
                prev_pad = torch.zeros((1, c_size, max_adim), device=self.dev, dtype=torch.float32)
                prev_pad[0, :eh, :7] = lo_norm7
                w_mask = torch.zeros((1, c_size, max_adim), device=self.dev, dtype=torch.float32)
                w_mask[:, :, :7] = self.linear_prefix_weights(d_eff, eh, c_size, self.dev)

        dt = -1.0 / float(num_steps)
        for step in range(num_steps):
            t_scalar = 1.0 + step * dt
            t_tensor = torch.full((bsize,), t_scalar, dtype=torch.float32, device=self.dev)
            if d_eff > 0 and prev_pad is not None and w_mask is not None:
                tau = 1.0 - t_scalar
                with torch.enable_grad():
                    x_in = x_t.detach().clone().requires_grad_(True)
                    with amp_ctx():
                        v_t = m.denoise_step(
                            prefix_pad_masks=prefix_pad_masks,
                            past_key_values=past_kv,
                            x_t=x_in,
                            timestep=t_tensor,
                        ).float()
                    x1_hat = x_in - t_scalar * v_t
                    err = ((prev_pad - x1_hat) * w_mask).detach()
                    corr = torch.autograd.grad(x1_hat, x_in, err, retain_graph=False)[0]
                if tau <= 1e-5:
                    gw = self.max_guidance_weight
                else:
                    om_tau2 = (1.0 - tau) ** 2
                    inv_r2 = (om_tau2 + tau * tau) / max(om_tau2, 1e-8)
                    c_val = (1.0 - tau) / tau
                    gw = min(self.max_guidance_weight, c_val * inv_r2)
                v_guided = v_t.detach() - gw * corr.detach()
                x_t = (x_t + dt * v_guided).detach()
            else:
                with torch.no_grad(), amp_ctx():
                    v_t = m.denoise_step(
                        prefix_pad_masks=prefix_pad_masks,
                        past_key_values=past_kv,
                        x_t=x_t,
                        timestep=t_tensor,
                    ).float()
                x_t = (x_t + dt * v_t).detach()

        act_norm_7 = x_t[0, :, :7]
        return (act_norm_7 * self.a_std + self.a_mean).cpu().numpy().astype(np.float32)


def _default_libero_cfg() -> dict:
    return {
        "image_size": 256,
        "camera_names": ["agentview", "robot0_eye_in_hand"],
        "control_freq": 20,
    }


def _select_prefix_shift(
    async_mode: str,
    chunk: np.ndarray,
    d_real: int,
    k_buf: int,
    ee_now: np.ndarray,
    ee_t_obs: np.ndarray,
    ee_hist: deque,
    ori_now: np.ndarray,
    ori_hist: deque,
    delta_gate_m: float,
    stall_active: bool,
    detector: str,
) -> Tuple[int, int]:
    """Return (prefix_skip_k0, remaining_lag_d_rem) for a newly arrived chunk."""
    if async_mode == "raw":
        return 0, 0
    if async_mode in ("uncond_pref", "rtc_guided"):
        return min(d_real, k_buf - 1), 0
    if async_mode == "pred_only_nostall":
        w_ap = min(d_real + 2, k_buf)
        mean_speed = float(np.mean(np.linalg.norm(chunk[:w_ap, :3], axis=-1))) / DT if w_ap > 0 else 0.0
        if mean_speed > V_PRED_GATE_MPS and (k_buf - d_real) >= 8:
            ap_idx = np.flatnonzero(np.abs(chunk[: min(d_real + 1, k_buf), 6] - chunk[0, 6]) >= 0.25)
            sh = min(d_real, int(ap_idx[0])) if len(ap_idx) > 0 else min(d_real, k_buf - 1)
            return sh, max(0, d_real - sh)
        return 0, 0

    if async_mode in ("gated_alg1_fixed", "gated_sqrt", "rtc_measured_motion"):
        disp_m = float(np.linalg.norm(ee_now - ee_t_obs))
        recent_gate_m = 0.488 * delta_gate_m  # 2.2 mm when delta_gate_m == 4.5 mm
        recent3_m = float(np.linalg.norm(ee_now - ee_hist[-3])) if len(ee_hist) >= 3 else disp_m
        if detector == "primary":
            z_lift_d = float(ee_now[2] - ee_t_obs[2])
            ori_t_obs = ori_hist[-min(len(ori_hist), d_real + 1)] if len(ori_hist) >= 2 else ori_now
            rot_d = float(np.linalg.norm(ori_now - ori_t_obs))
            in_stall = bool(stall_active) or (z_lift_d < 0.008 and rot_d >= 0.205)
        else:
            in_stall = bool(stall_active)

        if (k_buf - d_real) >= 8 and (not in_stall) and disp_m >= delta_gate_m and recent3_m >= recent_gate_m:
            w_ap = min(d_real + 1, k_buf)
            ap_idx = np.flatnonzero(np.abs(chunk[:w_ap, 6] - chunk[0, 6]) >= 0.25)
            sh = min(d_real, int(ap_idx[0])) if len(ap_idx) > 0 else min(d_real, k_buf - 1)
            return sh, max(0, d_real - sh)
        return 0, (0 if (in_stall or disp_m < delta_gate_m) else max(0, d_real))

    raise ValueError(f"Unknown async_mode: {async_mode}")


def run_worker_loop(gpu_id: int, config_path: Optional[str] = None) -> None:
    """Run the persistent IPC LIBERO environment worker loop."""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"

    real_stdout = sys.stdout.buffer
    sys.stdout = sys.stderr

    from vla_branch_lab.envs.libero import LiberoEnvironment
    from vla_branch_lab.latency.initial_states import environment_config, reset_study_state
    from vla_branch_lab.latency.study_config import load_study

    cfg = load_study(config_path) if config_path else _default_libero_cfg()
    cfg["image_size"] = 256

    env = None
    cur_ek = None
    st: Optional[Dict[str, object]] = None

    while True:
        msg = recv_msg(sys.stdin.buffer)
        if msg is None or msg[0] == "close":
            if env is not None:
                env.close()
            break

        cmd = msg[0]
        if cmd == "init_episode":
            (
                _,
                suite,
                tid,
                sid,
                is_latched,
                regime,
                async_mode,
                sched_mode,
                horizon,
                delta_gate_m,
                detector,
                d_stall_m,
                cmd_ratio,
                rot_perturb_en,
            ) = msg
            task = {"suite": suite, "task_id": tid, "role": "primary"}
            ek = (suite, tid)
            if cur_ek != ek:
                if env is not None:
                    env.close()
                env = LiberoEnvironment(environment_config(cfg, task), tid)
                cur_ek = ek

            obs, _ = reset_study_state(
                env,
                task,
                {"state_origin": "benchmark", "state_id": sid, "split": "benchmark"},
                0,
                0,
            )
            for _ in range(10):
                obs, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
            ctrl = env.env.robots[0].controller
            ctrl.update()
            ee0 = ctrl.ee_pos.copy()
            obj_bids = find_all_manipuland_bodies(env)
            rng_d = np.random.default_rng(20261129 + tid * 97 + sid * 13 + (1000 if is_latched else 0))
            d0, d_nom = sample_delay_steps(rng_d, str(regime))
            st = {
                "regime": str(regime),
                "async_mode": str(async_mode),
                "sched_mode": str(sched_mode),
                "horizon": int(horizon),
                "ctrl": ctrl,
                "delta_gate_m": float(delta_gate_m),
                "detector": str(detector),
                "d_stall_m": float(d_stall_m),
                "cmd_ratio": float(cmd_ratio),
                "rot_perturb_en": bool(rot_perturb_en),
                "obj_bids": obj_bids,
                "is_latched_cfg": bool(is_latched),
                "latch_engaged": False,
                "latch_released": (not bool(is_latched)),
                "unlatch_up_streak": 0,
                "stalled_steps": 0,
                "ee_hist": deque([ee0.copy()], maxlen=8),
                "ori_hist": deque([ctrl.ee_ori_mat.copy()], maxlen=8),
                "ee_hist4": deque([ee0.copy()], maxlen=5),
                "cmd_nom4": deque(maxlen=4),
                "grip_nom4": deque(maxlen=4),
                "ee_ring": {0: ee0.copy()},
                "active_plan": deque(),
                "active_d_rem": 0,
                "last_grip": -1.0,
                "latch_wedged": False,
                "last_ori": ctrl.goal_ori.copy(),
                "rng": rng_d,
                "d_cur": int(d0),
                "d_nom": int(d_nom),
                "step": 0,
                "replan_calls": 0,
                "stall_triggers": 0,
                "skipped_k0_list": [],
                "stall_k0_list": [],
                "d_rem_list": [],
                "last_replan_step": -100,
                "stall_active": False,
                "first_succ": 0 if bool(env.env.check_success()) else None,
            }
            c1, c2, s8 = obs_to_smolvla(obs)
            send_msg(
                real_stdout,
                ("obs", c1, c2, s8, str(env.task.language), st["first_succ"] is not None, st["step"], [], st["d_cur"], False),
            )

        elif cmd == "step_episode":
            assert st is not None and env is not None
            _, chunk_l = msg
            chunk = np.asarray(chunk_l, dtype=np.float32)
            K = min(24, len(chunk))
            K_buf = min(38, len(chunk))
            ctrl = st["ctrl"]
            async_mode = str(st["async_mode"])
            sched_mode = str(st["sched_mode"])
            horizon = int(st["horizon"])
            delta_gate_m = float(st["delta_gate_m"])
            detector = str(st["detector"])
            d_stall_m = float(st["d_stall_m"])
            d_cmd_m = float(st["cmd_ratio"]) * d_stall_m
            t_obs = int(st["step"])
            d_real = int(st["d_cur"])
            st["replan_calls"] = int(st["replan_calls"]) + 1

            ctrl.update()
            ee_t_obs = ctrl.ee_pos.copy()
            st["ee_ring"][t_obs] = ee_t_obs

            use_pace = sched_mode in ("pace_only", "pace_stall")
            use_stall_trig = sched_mode in ("open24_stall", "pace_stall")
            c_exec = pace_horizon(chunk[:K], h_min=max(18, d_real + 6), h_max=24, min_drop=0.42) if use_pace else K
            c_exec = max(d_real + 2 if d_real > 0 else 1, min(c_exec, K))

            obs = None
            for s_idx in range(c_exec):
                if int(st["step"]) >= horizon or st["first_succ"] is not None:
                    break
                ctrl.update()
                ee_now = ctrl.ee_pos.copy()
                ori_now = ctrl.ee_ori_mat.copy()
                st["ee_ring"][int(st["step"])] = ee_now
                st["ee_hist"].append(ee_now)
                st["ori_hist"].append(ori_now)

                if d_real == 0:
                    raw = env.clip_action(chunk[s_idx].copy())
                    d_rem_cur = 0
                elif s_idx < d_real:
                    has_plan = len(st["active_plan"]) > 0
                    hold_act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(st["last_grip"])], dtype=np.float32)
                    raw = env.clip_action(st["active_plan"].popleft() if has_plan else hold_act)
                    d_rem_cur = int(st["active_d_rem"]) if has_plan else 0
                else:
                    if s_idx == d_real:
                        sh_used, d_rem_new = _select_prefix_shift(
                            async_mode=async_mode,
                            chunk=chunk,
                            d_real=d_real,
                            k_buf=K_buf,
                            ee_now=ee_now,
                            ee_t_obs=ee_t_obs,
                            ee_hist=st["ee_hist"],
                            ori_now=ori_now,
                            ori_hist=st["ori_hist"],
                            delta_gate_m=delta_gate_m,
                            stall_active=bool(st["stall_active"]),
                            detector=detector,
                        )
                        st["skipped_k0_list"].append(int(sh_used))
                        if bool(st["stall_active"]) or (bool(st["latch_engaged"]) and not bool(st["latch_released"])):
                            st["stall_k0_list"].append(int(sh_used))
                        st["d_rem_list"].append(int(d_rem_new))
                        st["active_plan"].clear()
                        st["active_d_rem"] = d_rem_new
                        for m_i in range(sh_used, K_buf):
                            st["active_plan"].append(chunk[m_i].copy())
                    raw = env.clip_action(st["active_plan"].popleft() if len(st["active_plan"]) > 0 else chunk[K_buf - 1].copy())
                    d_rem_cur = int(st["active_d_rem"])
                st["last_grip"] = float(raw[6])

                cmd_nom_step = float(np.linalg.norm(ctrl.scale_action(raw[:6])[:3])) * ETA_SCALE
                st["cmd_nom4"].append(cmd_nom_step)
                st["grip_nom4"].append(float(raw[6]))

                if bool(st["is_latched_cfg"]) and not bool(st["latch_released"]) and not bool(st["latch_engaged"]):
                    near_any = any(
                        float(np.linalg.norm(ee_now - env.env.sim.data.body_xpos[bid])) < 0.088
                        for bid in st["obj_bids"]
                    )
                    if (near_any or float(ee_now[2]) < 0.94) and float(raw[6]) > 0.15:
                        st["latch_engaged"] = True

                raw_phys = raw.copy()
                if bool(st["latch_engaged"]) and not bool(st["latch_released"]):
                    if not bool(st["latch_wedged"]) and float(raw_phys[2]) > 0.18 and float(raw_phys[6]) < 0.22:
                        st["unlatch_up_streak"] = int(st["unlatch_up_streak"]) + 1
                        if int(st["unlatch_up_streak"]) >= 2:
                            st["latch_released"] = True
                    else:
                        st["unlatch_up_streak"] = 0
                        if int(st["stalled_steps"]) >= 15:
                            st["latch_wedged"] = True
                        rot_on = bool(st["rot_perturb_en"]) and int(st["stalled_steps"]) < 8
                        raw_phys[0] = -0.08 if rot_on else 0.0
                        raw_phys[1] *= 0.03
                        raw_phys[2] = min(0.0, float(raw_phys[2])) * 0.03
                        raw_phys[3] = 0.65 if rot_on else 0.0
                        st["stalled_steps"] = int(st["stalled_steps"]) + 1

                if d_rem_cur > 0 and async_mode in ("gated_alg1_fixed", "gated_sqrt", "rtc_measured_motion"):
                    ee_rem = st["ee_ring"].get(max(0, int(st["step"]) - d_rem_cur), ee_now)
                    obs, ok, st["last_ori"] = step_with_target_correction(
                        env,
                        ctrl,
                        raw_phys,
                        ee_now,
                        ee_rem,
                        d_rem_cur,
                        st["last_ori"],
                        use_closed_form=(async_mode != "gated_alg1_fixed"),
                    )
                else:
                    obs, ok, _ = env.step(raw_phys)

                st["step"] = int(st["step"]) + 1
                ctrl.update()
                ee_after = ctrl.ee_pos.copy()
                st["ee_hist4"].append(ee_after)
                if ok and st["first_succ"] is None:
                    st["first_succ"] = int(st["step"])

                if detector == "translational":
                    if len(st["ee_hist4"]) == 5 and len(st["cmd_nom4"]) == 4:
                        trav4_m = float(np.linalg.norm(st["ee_hist4"][-1] - st["ee_hist4"][0]))
                        cmd4_m = float(sum(st["cmd_nom4"]))
                        g_span4 = float(max(st["grip_nom4"]) - min(st["grip_nom4"]))
                        st["stall_active"] = (trav4_m < d_stall_m and cmd4_m >= d_cmd_m and g_span4 < 0.25)
                    else:
                        st["stall_active"] = False
                    if (
                        use_stall_trig
                        and s_idx >= d_real
                        and st["first_succ"] is None
                        and int(st["step"]) < horizon
                        and (int(st["step"]) - int(st["last_replan_step"])) >= 8
                        and bool(st["stall_active"])
                    ):
                        st["last_replan_step"] = int(st["step"])
                        st["stall_triggers"] = int(st["stall_triggers"]) + 1
                        break
                else:
                    if (
                        use_stall_trig
                        and s_idx >= d_real
                        and st["first_succ"] is None
                        and int(st["step"]) < horizon
                        and (int(st["step"]) - int(st["last_replan_step"])) >= 7
                        and len(st["ee_hist"]) >= 4
                        and len(st["ori_hist"]) >= 4
                    ):
                        ori_after = ctrl.ee_ori_mat.copy()
                        net_disp4_m = float(np.linalg.norm(ee_after - st["ee_hist"][-4]))
                        z_lift4_m = float(ee_after[2] - st["ee_hist"][-4][2])
                        rot_diff4 = float(np.linalg.norm(ori_after - st["ori_hist"][-4]))
                        if z_lift4_m < 0.008 and rot_diff4 >= 0.205:
                            st["stall_active"] = True
                            st["last_replan_step"] = int(st["step"])
                            st["stall_triggers"] = int(st["stall_triggers"]) + 1
                            break
                        elif bool(st["stall_active"]) and net_disp4_m >= 0.0085:
                            st["stall_active"] = False
                            st["last_replan_step"] = int(st["step"])
                            break

            for k_old in [k for k in st["ee_ring"] if k < int(st["step"]) - 24]:
                del st["ee_ring"][k_old]

            done = (st["first_succ"] is not None) or (int(st["step"]) >= horizon)
            if done:
                meta = {
                    "replan_calls": int(st["replan_calls"]),
                    "stall_triggers": int(st["stall_triggers"]),
                    "mean_k0": round(float(np.mean(st["skipped_k0_list"])), 2) if st["skipped_k0_list"] else 0.0,
                    "mean_stall_k0": round(float(np.mean(st["stall_k0_list"])), 2) if st["stall_k0_list"] else 0.0,
                    "mean_d_rem": round(float(np.mean(st["d_rem_list"])), 2) if st["d_rem_list"] else 0.0,
                    "latch_engaged": int(st["latch_engaged"]),
                    "latch_released": int(st["latch_released"]),
                    "latch_wedged": int(st["latch_wedged"]),
                }
                send_msg(real_stdout, ("done", st["first_succ"] is not None, int(st["step"]), meta))
            else:
                if str(st["regime"]) not in ("stat_0", "stat_4", "stat_6"):
                    st["d_cur"], _ = sample_delay_steps(st["rng"], str(st["regime"]))
                c1, c2, s8 = obs_to_smolvla(obs)
                leftover = [a.tolist() for a in list(st["active_plan"])[:24]]
                send_msg(
                    real_stdout,
                    ("obs", c1, c2, s8, "", False, int(st["step"]), leftover, int(st["d_cur"]), bool(st["stall_active"])),
                )


def main() -> None:
    ap = argparse.ArgumentParser(description="LIBERO contact recovery environment worker.")
    ap.add_argument("--gpu-id", type=int, default=0, help="EGL GPU device ID.")
    ap.add_argument("--config", type=str, default="", help="Optional path to LIBERO study YAML config.")
    args = ap.parse_args()
    run_worker_loop(args.gpu_id, args.config or None)


if __name__ == "__main__":
    main()
