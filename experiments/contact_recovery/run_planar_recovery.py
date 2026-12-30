#!/usr/bin/env python3
"""Standalone CPU/PyTorch benchmark for symmetric planar contact recovery.

Evaluates the 2 x 2 x 2 factorial design from Section 5 (Figure 4a-b) and
Appendix C (Table 13):
  - Objective: L2 regression vs. conditional flow matching
  - Supervision targets: Full vs. Truncated at feedback onset tau_fb
  - Execution schedule: Open-loop (H=16) vs. Stall-triggered replanning

A central obstacle spans [-3.5, 3.5] mm laterally with two equally probable
feasible clearance directions (left/right). Before contact feedback, the latent
contact condition (unlatched vs. latched) and clearance direction are hidden.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK_H = 16
ACT_DIM = 2  # (dx_mm, dy_mm) per step
OBSTACLE_HALF_WIDTH_MM = 3.5
APPROACH_STEPS = 6
TAU_FB = APPROACH_STEPS
CONTACT_Y_MM = 6.0
CLEAR_Y_MM = 18.0
LATERAL_CLEAR_MM = 8.0
STEP_Y_MM = 1.0
MAX_EP_STEPS = 28


def _make_demo_trajectory(
    rng: np.random.Generator,
    is_latched: bool,
    direction: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Generate one planar approach/recovery demonstration.

    Returns:
      obs: (T, 5) float32 array of [x, y, vx, vy, stalled]
      act: (T, 2) float32 array of [dx, dy]
      tau_fb: feedback onset step index
    """
    T = MAX_EP_STEPS
    obs = np.zeros((T, 5), dtype=np.float32)
    act = np.zeros((T, 2), dtype=np.float32)

    x, y = float(rng.normal(0.0, 0.25)), 0.0
    vx, vy = 0.0, 0.0

    for t in range(T):
        stalled = 1.0 if (is_latched and t >= TAU_FB and y <= CONTACT_Y_MM + 0.5) else 0.0
        obs[t] = [x / 10.0, y / 20.0, vx / 2.0, vy / 2.0, stalled]

        if not is_latched or t < TAU_FB:
            dx = float(rng.normal(0.0, 0.08))
            dy = STEP_Y_MM + float(rng.normal(0.0, 0.04))
        elif abs(x) < LATERAL_CLEAR_MM:
            # Lateral clearance maneuver around the central obstacle
            dx = direction * (1.25 + float(rng.normal(0.0, 0.05)))
            dy = float(rng.normal(0.0, 0.04))
        else:
            # Resume forward motion once cleared past the obstacle edge
            dx = float(rng.normal(0.0, 0.06))
            dy = STEP_Y_MM + float(rng.normal(0.0, 0.04))

        act[t] = [dx, dy]
        vx, vy = dx, dy
        x += dx
        y += dy

    return obs, act, TAU_FB


def build_training_dataset(
    n_demos: int,
    target_mode: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build supervised chunk dataset with optional pre-feedback truncation."""
    rng = np.random.default_rng(seed)
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    ms: List[np.ndarray] = []

    for i in range(n_demos):
        is_latched = (i % 2 == 1)
        direction = -1.0 if ((i // 2) % 2 == 0) else 1.0
        obs, act, tau_fb = _make_demo_trajectory(rng, is_latched, direction)
        T = len(obs)

        for t in range(T - 2):
            if t < tau_fb:
                if target_mode == "truncated":
                    valid_len = min(CHUNK_H, tau_fb - t)
                else:
                    valid_len = min(CHUNK_H, T - t)
                chunk = np.zeros((CHUNK_H, ACT_DIM), dtype=np.float32)
                avail = min(valid_len, T - t)
                chunk[:avail] = act[t : t + avail]
                if avail < CHUNK_H:
                    chunk[avail:] = act[t + avail - 1]
                mask = np.zeros(CHUNK_H, dtype=np.float32)
                mask[:avail] = 1.0
            else:
                avail = min(CHUNK_H, T - t)
                chunk = np.zeros((CHUNK_H, ACT_DIM), dtype=np.float32)
                chunk[:avail] = act[t : t + avail]
                if avail < CHUNK_H:
                    chunk[avail:] = act[T - 1]
                mask = np.zeros(CHUNK_H, dtype=np.float32)
                mask[:avail] = 1.0

            xs.append(obs[t])
            ys.append(chunk)
            ms.append(mask)

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(ms, dtype=np.float32),
    )


class RegressionChunkPolicy(nn.Module):
    """State-conditioned MLP predicting an H-step chunk via L2 regression."""

    def __init__(self, obs_dim: int = 5, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, CHUNK_H * ACT_DIM),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).view(-1, CHUNK_H, ACT_DIM)

    @torch.no_grad()
    def predict_chunk(self, obs: torch.Tensor, rng: np.random.Generator | None = None) -> np.ndarray:
        return self.forward(obs).cpu().numpy()


class FlowChunkPolicy(nn.Module):
    """State-conditioned MLP velocity field for H-step conditional flow matching."""

    def __init__(self, obs_dim: int = 5, hidden: int = 160):
        super().__init__()
        in_dim = obs_dim + CHUNK_H * ACT_DIM + 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, CHUNK_H * ACT_DIM),
        )

    def forward(self, obs: torch.Tensor, x_t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        s_feat = torch.cat([torch.sin(math.pi * s), torch.cos(math.pi * s)], dim=-1)
        inp = torch.cat([obs, x_t.reshape(b, -1), s_feat], dim=-1)
        return self.net(inp).view(b, CHUNK_H, ACT_DIM)

    @torch.no_grad()
    def predict_chunk(
        self,
        obs: torch.Tensor,
        num_steps: int = 12,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        b = obs.shape[0]
        if rng is not None:
            z_np = rng.standard_normal((b, CHUNK_H, ACT_DIM)).astype(np.float32)
            x_t = torch.from_numpy(z_np).to(obs.device)
        else:
            x_t = torch.randn((b, CHUNK_H, ACT_DIM), device=obs.device, dtype=torch.float32)
        dt = -1.0 / float(num_steps)
        for step in range(num_steps):
            s_val = 1.0 + step * dt
            s = torch.full((b, 1), s_val, device=obs.device, dtype=torch.float32)
            v = self.forward(obs, x_t, s)
            x_t = x_t + dt * v
        return x_t.cpu().numpy()


def train_policy(
    objective: str,
    X: np.ndarray,
    Y: np.ndarray,
    M: np.ndarray,
    steps: int,
    batch_size: int,
    seed: int,
) -> nn.Module:
    """Train either an L2 regression or conditional flow-matching policy."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    X_t = torch.from_numpy(X)
    Y_t = torch.from_numpy(Y)
    M_t = torch.from_numpy(M).unsqueeze(-1)  # (N, H, 1)
    n_samples = len(X_t)

    if objective == "l2":
        model: nn.Module = RegressionChunkPolicy()
    elif objective == "flow":
        model = FlowChunkPolicy()
    else:
        raise ValueError(f"Unknown objective: {objective}")

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    model.train()

    for _ in range(steps):
        idx = rng.integers(0, n_samples, size=min(batch_size, n_samples))
        xb = X_t[idx]
        yb = Y_t[idx]
        mb = M_t[idx]

        opt.zero_grad()
        if objective == "l2":
            pred = model(xb)
            err = ((pred - yb) ** 2) * mb
            loss = err.sum() / (mb.sum() * ACT_DIM).clamp_min(1.0)
        else:
            s = torch.rand((len(idx), 1), dtype=torch.float32)
            z = torch.randn_like(yb)
            s_b = s.view(-1, 1, 1)
            x_s = (1.0 - s_b) * yb + s_b * z
            v_tgt = z - yb
            v_pred = model(xb, x_s, s)
            err = ((v_pred - v_tgt) ** 2) * mb
            loss = err.sum() / (mb.sum() * ACT_DIM).clamp_min(36.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    return model


def evaluate_policy(
    model: nn.Module,
    execution_mode: str,
    episodes: int,
    seed: int,
    flow_steps: int = 12,
) -> Dict[str, object]:
    """Evaluate a trained policy on balanced unlatched and latched episodes."""
    rng = np.random.default_rng(seed)
    pre_fb_x: List[float] = []
    unlatched_ok = 0
    unlatched_n = 0
    latched_ok = 0
    latched_n = 0
    clear_left = 0
    clear_right = 0

    for ep_i in range(episodes):
        is_latched = (ep_i % 2 == 1)
        x, y = float(rng.normal(0.0, 0.25)), 0.0
        vx, vy = 0.0, 0.0
        chunk = None
        ptr = 0
        cleared = not is_latched
        succeeded = False
        clear_sign = 0

        for t in range(MAX_EP_STEPS):
            stalled = 1.0 if (is_latched and t >= TAU_FB and y <= CONTACT_Y_MM + 0.5 and not cleared) else 0.0
            obs = np.array([x / 10.0, y / 20.0, vx / 2.0, vy / 2.0, stalled], dtype=np.float32)

            if t < TAU_FB:
                pre_fb_x.append(x)

            need_replan = (chunk is None) or (ptr >= CHUNK_H)
            if execution_mode == "stall_replan" and stalled > 0.5 and t == TAU_FB:
                need_replan = True

            if need_replan:
                obs_t = torch.from_numpy(obs).unsqueeze(0)
                if isinstance(model, FlowChunkPolicy):
                    chunk = model.predict_chunk(obs_t, num_steps=flow_steps, rng=rng)[0]
                else:
                    chunk = model.predict_chunk(obs_t, rng=rng)[0]
                ptr = 0

            dx, dy = float(chunk[ptr, 0]), float(chunk[ptr, 1])
            ptr += 1

            if is_latched and not cleared and t >= TAU_FB:
                # Obstacle blocks forward progress inside [-OBSTACLE_HALF_WIDTH_MM, OBSTACLE_HALF_WIDTH_MM]
                if abs(x) < OBSTACLE_HALF_WIDTH_MM and dy > 0.0:
                    dy *= 0.05
                x += dx
                y += dy
                if abs(x) >= OBSTACLE_HALF_WIDTH_MM + 1.5:
                    cleared = True
                    clear_sign = -1 if x < 0.0 else 1
            else:
                x += dx
                y += dy

            vx, vy = dx, dy
            if y >= CLEAR_Y_MM and (not is_latched or cleared):
                succeeded = True
                break

        if is_latched:
            latched_n += 1
            if succeeded:
                latched_ok += 1
                if clear_sign < 0:
                    clear_left += 1
                elif clear_sign > 0:
                    clear_right += 1
        else:
            unlatched_n += 1
            if succeeded:
                unlatched_ok += 1

    drift_norm = float(np.sqrt(np.mean(np.square(pre_fb_x))) / OBSTACLE_HALF_WIDTH_MM) if pre_fb_x else 0.0
    total_clr = clear_left + clear_right
    balance = None
    if total_clr > 0:
        balance = [round(clear_left / total_clr, 2), round(clear_right / total_clr, 2)]

    return {
        "drift_norm": round(drift_norm, 3),
        "unlatched_pct": round(100.0 * unlatched_ok / max(1, unlatched_n), 1),
        "latched_pct": round(100.0 * latched_ok / max(1, latched_n), 1),
        "clearance_balance": balance,
        "episodes": episodes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Symmetric planar contact recovery benchmark.")
    ap.add_argument("--episodes", type=int, default=400, help="Evaluation episodes per setting.")
    ap.add_argument("--demos", type=int, default=160, help="Training demonstrations per condition.")
    ap.add_argument("--steps", type=int, default=600, help="Optimization steps per model.")
    ap.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    ap.add_argument("--quick", action="store_true", help="Fast smoke mode for CI verification.")
    ap.add_argument("--output", type=str, default="./outputs/planar_recovery.json", help="Output JSON path.")
    args = ap.parse_args()

    t0 = time.time()
    if args.quick:
        episodes = min(args.episodes, 24)
        demos = min(args.demos, 24)
        steps = min(args.steps, 40)
        flow_steps = 6
    else:
        episodes = args.episodes
        demos = args.demos
        steps = args.steps
        flow_steps = 12

    results: List[Dict[str, object]] = []
    for objective in ("l2", "flow"):
        for target_mode in ("full", "truncated"):
            X, Y, M = build_training_dataset(demos, target_mode, seed=args.seed)
            model = train_policy(
                objective=objective,
                X=X,
                Y=Y,
                M=M,
                steps=steps,
                batch_size=args.batch_size,
                seed=args.seed + (0 if objective == "l2" else 100) + (0 if target_mode == "full" else 10),
            )
            for exec_mode in ("open_loop", "stall_replan"):
                metrics = evaluate_policy(
                    model=model,
                    execution_mode=exec_mode,
                    episodes=episodes,
                    seed=args.seed + 1000,
                    flow_steps=flow_steps,
                )
                row = {
                    "objective": objective,
                    "targets": target_mode,
                    "execution": exec_mode,
                    **metrics,
                }
                results.append(row)
                bal_str = "--" if metrics["clearance_balance"] is None else f"{metrics['clearance_balance'][0]:.2f}/{metrics['clearance_balance'][1]:.2f}"
                print(
                    f"{objective:4s} | {target_mode:9s} | {exec_mode:12s} | "
                    f"drift={metrics['drift_norm']:.3f} | unlatched={metrics['unlatched_pct']:5.1f}% | "
                    f"latched={metrics['latched_pct']:5.1f}% | balance={bal_str}"
                )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "symmetric_planar_contact_recovery",
        "quick_mode": bool(args.quick),
        "obstacle_half_width_mm": OBSTACLE_HALF_WIDTH_MM,
        "chunk_horizon": CHUNK_H,
        "tau_fb": TAU_FB,
        "elapsed_s": round(time.time() - t0, 2),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved planar recovery results to {out_path} ({payload['elapsed_s']:.2f}s).")


if __name__ == "__main__":
    main()
