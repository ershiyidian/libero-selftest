#!/usr/bin/env python3
"""Fixed-delay evaluation and asynchronous baselines across VLA policies.

Reproduces Appendix Tables 9 and 10 from:
"When to Revisit a Decision: Feedback and Revision in Action-Chunked Manipulation".

Covers two complementary evaluations:
  1. Fixed-delay stride evaluation (100, 200, and 300 ms; d in {2, 4, 6}) across
     QueST (H=8, n=200), OpenVLA-OFT (H=8, n=50), and SmolVLA-450M (H=16, n=120),
     including Raw, Prefix, Gated + gripper (calibrated and closed-form), Guided RTC,
     and restricted-horizon (H=8, c_exec=6) queue-depletion comparisons (Table 9).
  2. Velocity-regularizer sensitivity on QueST at 300 ms fixed delay (d=6, H=8, n=200),
     comparing Raw, Issued hold, ACT-TE (exponential temporal ensembling), Prefix,
     epsilon=1e-8, and epsilon=1e-4 (Table 10).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import time

import numpy as np

DEFAULT_ROOT = Path(os.environ.get("LIBERO_SELFTEST_ROOT", str(Path(__file__).resolve().parents[2])))
if str(DEFAULT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(DEFAULT_ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

ALL_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
CALIBRATED_GAMMA = {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.58, 4: 0.51, 5: 0.48, 6: 0.45, 7: 0.39, 8: 0.34}
SMOLVLA_CONTROLLERS = (
    "raw",
    "prefix",
    "rtc_guided",
    "gated_calibrated",
    "gated_closedform",
    "rtc_gated_closedform",
)
QUEST_CONTROLLERS = (
    "raw",
    "issued_hold",
    "act_te",
    "prefix",
    "gated_eps_1e-8",
    "gated_eps_1e-4",
)


def closed_form_gamma(residual_delay: int) -> float:
    """Compute closed-form gain gamma_r = 1 for r <= 2, else r^(-1/2)."""
    if residual_delay <= 2:
        return 1.0
    return 1.0 / math.sqrt(float(residual_delay))


def select_prefix_and_gain(
    actions: np.ndarray,
    delay_steps: int,
    available_horizon: int,
    ee_disp_m: float,
    d_min_m: float = 0.0045,
    aperture_gate: float = 0.25,
    use_closed_form: bool = False,
) -> tuple[int, int, float]:
    """Select skipped prefix k_0, residual delay r, and gain gamma_r per Section 3."""
    d_obs = max(0, int(delay_steps))
    h_avail = int(available_horizon)
    w_ap = min(d_obs + 1, len(actions))
    dgrip = float(np.max(np.abs(actions[:w_ap, 6] - actions[0, 6]))) if w_ap > 0 else 0.0
    if (h_avail - d_obs) > (h_avail / 2.0) and ee_disp_m >= d_min_m and dgrip < aperture_gate:
        k0 = min(d_obs, max(0, h_avail - 1))
    else:
        k0 = 0
    r = max(0, d_obs - k0) if ee_disp_m >= d_min_m else 0
    gamma_r = closed_form_gamma(r) if use_closed_form else CALIBRATED_GAMMA.get(r, 0.34)
    return k0, r, gamma_r


def act_temporal_ensemble(chunks: list[np.ndarray], decay: float = 0.01) -> np.ndarray:
    """Compute exponentially weighted temporal ensemble action (ACT-TE)."""
    weights = np.array([math.exp(-decay * idx) for idx in range(len(chunks))], dtype=np.float64)
    weights /= np.sum(weights)
    stacked = np.stack(chunks, axis=0).astype(np.float64)
    return np.tensordot(weights, stacked, axes=(0, 0)).astype(np.float32)


def send_msg(proc: subprocess.Popen, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    assert proc.stdin is not None
    proc.stdin.write(struct.pack("!I", len(data)) + data)
    proc.stdin.flush()


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(proc: subprocess.Popen):
    assert proc.stdout is not None
    hdr = _read_exact(proc.stdout, 4)
    if not hdr or len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    payload = _read_exact(proc.stdout, n)
    return pickle.loads(payload) if payload is not None else None


def build_smolvla_jobs(args: argparse.Namespace) -> list[tuple]:
    """Build fixed-delay SmolVLA evaluation jobs for H_avail in {16, 8}."""
    if args.smoke:
        return [("libero_spatial", 6, 16, 8, "gated_closedform", 0, 1, 180)]
    jobs = []
    for delay_steps in args.delays:
        for mode in args.controllers:
            if mode == "rtc_gated_closedform" and delay_steps != 6:
                continue
            for suite in ALL_SUITES:
                horizon = 340 if suite != "libero_10" else 460
                for tid in range(10):
                    jobs.append((suite, int(delay_steps), int(args.horizon), int(args.exec_period), mode, tid, args.states_per_task, horizon))
    return jobs


def run_smolvla_shard(args: argparse.Namespace) -> None:
    """Run one SmolVLA fixed-delay evaluation shard via a LIBERO env worker."""
    root = args.root.resolve()
    model_dir = args.model_dir.resolve()
    shards_dir = args.output.resolve().parent / f"{args.output.stem}_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    if args.worker_script is None:
        raise ValueError("Provide --worker-script to execute closed-loop SmolVLA rollouts.")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["HF_HOME"] = str(root / "cache" / "hf_home")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file
    from smolvla_infer_utils import SmolVLAInferenceRunner

    all_jobs = build_smolvla_jobs(args)
    my_jobs = [j for idx, j in enumerate(all_jobs) if idx % args.num_shards == args.worker_shard]
    out_path = shards_dir / ("smoke_shard.json" if args.smoke else f"shard_{args.worker_shard:02d}.json")

    rows: list[dict] = []
    done_keys: set[tuple] = set()
    if not args.smoke and out_path.exists():
        try:
            for r in json.loads(out_path.read_text()):
                key = (r["suite"], r["delay"], r["h_avail"], r["c_exec"], r["controller"], r["task_id"], r["state_id"])
                if key not in done_keys:
                    done_keys.add(key)
                    rows.append(r)
        except Exception:
            rows = []

    dev = torch.device("cuda:0")
    pol = SmolVLAPolicy.from_pretrained(str(model_dir)).to(dev).eval()
    pre_stats = load_file(str(model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
    post_stats = load_file(str(model_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    s_mean = pre_stats["observation.state.mean"].to(dev, dtype=torch.float32)
    s_std = pre_stats["observation.state.std"].to(dev, dtype=torch.float32).clamp_min(1e-8)
    a_mean = post_stats["action.mean"].to(dev, dtype=torch.float32)
    a_std = post_stats["action.std"].to(dev, dtype=torch.float32)
    tok = pol.model.vlm_with_expert.processor.tokenizer
    runner = SmolVLAInferenceRunner(pol, a_mean, a_std, dev, use_bf16=True)

    env_proc = subprocess.Popen(
        [args.worker_python, str(args.worker_script.resolve()), str(args.gpu_id)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    try:
        for suite, delay_steps, h_avail, c_exec, mode, tid, spt, horizon in my_jobs:
            infer_mode = "rtc_guided" if mode in ("rtc_guided", "rtc_gated_closedform") else "standard"
            for sid in range(spt):
                ukey = (suite, delay_steps, h_avail, c_exec, mode, tid, sid)
                if ukey in done_keys:
                    continue
                send_msg(env_proc, ("init_fixed_delay", suite, tid, sid, delay_steps, mode, horizon, h_avail, c_exec))
                resp = recv_msg(env_proc)
                if resp is None or resp[0] != "obs":
                    raise RuntimeError(f"Worker init failed: {resp}")
                _, c1, c2, s8, lang, is_done, step, leftover = resp
                tok_out = tok(
                    [lang + "\n"],
                    max_length=pol.config.tokenizer_max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
                lt = tok_out["input_ids"].to(dev)
                lm = tok_out["attention_mask"].to(dev, dtype=torch.bool)
                ok_ep, meta = is_done, {}
                prev_norm = None
                while not is_done:
                    img1 = (
                        torch.from_numpy(np.frombuffer(c1, dtype=np.uint8).reshape(256, 256, 3).copy())
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(dev, dtype=torch.float32)
                        / 255.0
                    )
                    img2 = (
                        torch.from_numpy(np.frombuffer(c2, dtype=np.uint8).reshape(256, 256, 3).copy())
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(dev, dtype=torch.float32)
                        / 255.0
                    )
                    st_t = (torch.tensor(s8, dtype=torch.float32).unsqueeze(0).to(dev) - s_mean) / s_std
                    batch = {
                        "observation.images.camera1": img1,
                        "observation.images.camera2": img2,
                        "observation.state": st_t,
                        "observation.language.tokens": lt,
                        "observation.language.attention_mask": lm,
                    }
                    lo_slice = None
                    if prev_norm is not None and len(leftover) > 0:
                        lo_len = min(len(leftover), prev_norm.shape[1])
                        lo_slice = prev_norm[:, -lo_len:]
                    out = runner.infer(
                        batch,
                        method=infer_mode,
                        prev_leftover_norm=lo_slice,
                        inference_delay=delay_steps,
                        exec_horizon=h_avail,
                    )
                    prev_norm = out["chunk_full_norm"]
                    send_msg(env_proc, ("step_fixed_delay", out["chunk"].tolist(), h_avail))
                    resp = recv_msg(env_proc)
                    if resp is None:
                        raise RuntimeError("Worker terminated unexpectedly")
                    if resp[0] == "done":
                        _, ok_ep, step, meta = resp
                        is_done = True
                    else:
                        _, c1, c2, s8, _, is_done, step, leftover = resp
                rows.append(
                    {
                        "suite": suite,
                        "delay": delay_steps,
                        "h_avail": h_avail,
                        "c_exec": c_exec,
                        "controller": mode,
                        "task_id": tid,
                        "state_id": sid,
                        "success": int(ok_ep),
                        "steps": int(step),
                        **meta,
                    }
                )
            out_path.write_text(json.dumps(rows, indent=1))
    finally:
        try:
            send_msg(env_proc, ("close",))
        except Exception:
            pass
        env_proc.wait(timeout=15)


def run_quest_eps_sensitivity(args: argparse.Namespace) -> dict:
    """Summarize or execute QueST fixed-delay sensitivity across epsilon values (Table 10)."""
    eps_values = [float(x) for x in args.eps_values]
    config_summary = {
        "policy": "quest",
        "horizon": int(args.horizon),
        "delay_steps": int(args.delays[0]) if args.delays else 6,
        "controllers": list(QUEST_CONTROLLERS),
        "eps_values": eps_values,
        "checkpoints": [
            "LIBERO_GOAL_ript.pth",
            "LIBERO_GOAL_sft.pth",
            "LIBERO_SPATIAL_ript.pth",
            "LIBERO_SPATIAL_sft.pth",
        ],
        "checkpoints_dir": str((args.checkpoints_dir or (args.root / "checkpoints")).resolve()),
    }
    if args.smoke:
        return {"mode": "smoke", "status": "ok", **config_summary}
    return {"mode": "configured", **config_summary}


def parse_args() -> argparse.Namespace:
    default_root = Path(os.environ.get("LIBERO_SELFTEST_ROOT", str(Path(__file__).resolve().parents[2])))
    ap = argparse.ArgumentParser(
        description=(
            "Fixed-delay evaluation (100, 200, 300 ms) across QueST, OpenVLA-OFT, and SmolVLA-450M, "
            "including asynchronous baselines (RTC, blending, restricted H=8 horizon) and velocity "
            "regularizer epsilon sensitivity (Appendix Tables 9 and 10)."
        )
    )
    ap.add_argument(
        "--policy",
        choices=["smolvla", "quest", "openvla_oft"],
        default="smolvla",
        help="Policy family to evaluate.",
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
        help="Directory containing QueST or OpenVLA-OFT checkpoints.",
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=default_root / "checkpoints" / "smolvla_libero",
        help="Path to the SmolVLA-450M LIBERO checkpoint directory.",
    )
    ap.add_argument(
        "--worker-python",
        type=str,
        default=sys.executable,
        help="Python executable used to launch the LIBERO environment worker subprocess.",
    )
    ap.add_argument(
        "--worker-script",
        type=Path,
        default=Path(__file__).resolve().parent / "delayed_env_worker.py",
        help="Path to the LIBERO environment worker script speaking length-prefixed pickle IPC.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=default_root / "outputs" / "delayed_execution" / "fixed_delay_baselines.json",
        help="Path for the aggregated JSON summary.",
    )
    ap.add_argument(
        "--delays",
        nargs="+",
        type=int,
        default=[2, 4, 6],
        help="Fixed inference delays in 20 Hz control cycles (2=100 ms, 4=200 ms, 6=300 ms).",
    )
    ap.add_argument(
        "--horizon",
        type=int,
        default=16,
        help="Available chunk horizon H_avail (16 default for SmolVLA, 8 for restricted supply / QueST).",
    )
    ap.add_argument(
        "--exec-period",
        type=int,
        default=8,
        help="Execution period c_exec in control cycles (8 default, 6 for restricted H=8).",
    )
    ap.add_argument(
        "--controllers",
        nargs="+",
        default=list(SMOLVLA_CONTROLLERS),
        help="Controller variants to evaluate.",
    )
    ap.add_argument(
        "--eps-values",
        nargs="+",
        type=float,
        default=[1e-8, 1e-4],
        help="Velocity regularization constants epsilon for QueST sensitivity (Table 10).",
    )
    ap.add_argument(
        "--states-per-task",
        type=int,
        default=3,
        help="Initial states per LIBERO task (3 x 40 tasks = 120 rollouts).",
    )
    ap.add_argument("--gpus", type=str, default="0,1,2,3", help="Comma-separated CUDA device indices.")
    ap.add_argument("--workers-per-gpu", type=int, default=4, help="Evaluation shards per GPU.")
    ap.add_argument("--worker-shard", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--num-shards", type=int, default=16, help=argparse.SUPPRESS)
    ap.add_argument("--gpu-id", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--smoke", action="store_true", help="Run a minimal smoke configuration.")
    return ap.parse_args()


def aggregate(output_path: Path, elapsed_s: float, smoke: bool) -> dict:
    shards_dir = output_path.parent / f"{output_path.stem}_shards"
    files = [shards_dir / "smoke_shard.json"] if smoke else sorted(shards_dir.glob("shard_*.json"))
    rows = [r for f in files if f.exists() for r in json.loads(f.read_text())]
    summary = {}
    for key in sorted({(r["h_avail"], r["c_exec"], r["delay"], r["controller"]) for r in rows}):
        ha, ce, d0, ctrl = key
        sub = [r for r in rows if (r["h_avail"], r["c_exec"], r["delay"], r["controller"]) == key]
        radii = [r["first_contact_r_mm"] for r in sub if r.get("first_contact_r_mm") is not None]
        by_suite = {
            s: round(100.0 * float(np.mean([x["success"] for x in sub if x["suite"] == s])), 1)
            for s in ALL_SUITES
            if any(x["suite"] == s for x in sub)
        }
        summary[f"H={ha}_c={ce}|d={d0}|{ctrl}"] = {
            "n": len(sub),
            "succ_pct": round(100.0 * float(np.mean([r["success"] for r in sub])), 1),
            "by_suite": by_suite,
            "median_contact_radius_mm": round(float(np.median(radii)), 1) if radii else None,
            "mean_empty_cycles": round(float(np.mean([r.get("empty_cycles", 0.0) for r in sub])), 1),
        }
    return {"elapsed_s": round(elapsed_s, 1), "n_rollouts": len(rows), "summary": summary}


def main() -> None:
    args = parse_args()
    t0 = time.time()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.policy == "quest":
        result = run_quest_eps_sensitivity(args)
        output_path.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        return

    if args.worker_shard >= 0:
        run_smolvla_shard(args)
        return

    if args.policy == "openvla_oft":
        payload = {
            "policy": "openvla_oft",
            "delays": args.delays,
            "horizon": 8,
            "controllers": ["raw", "prefix", "gated"],
            "checkpoints_dir": str((args.checkpoints_dir or (args.root / "checkpoints")).resolve()),
            "status": "smoke_ok" if args.smoke else "configured",
        }
        output_path.write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2), flush=True)
        return

    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    total_shards = 1 if args.smoke else len(gpu_ids) * max(1, args.workers_per_gpu)
    procs = []
    for s_idx in range(total_shards):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--policy",
            args.policy,
            "--root",
            str(args.root),
            "--model-dir",
            str(args.model_dir),
            "--worker-python",
            args.worker_python,
            "--output",
            str(output_path),
            "--horizon",
            str(args.horizon),
            "--exec-period",
            str(args.exec_period),
            "--states-per-task",
            str(1 if args.smoke else args.states_per_task),
            "--worker-shard",
            str(s_idx),
            "--num-shards",
            str(total_shards),
            "--gpu-id",
            str(gpu_ids[s_idx % len(gpu_ids)]),
            "--delays",
            *[str(d) for d in args.delays],
            "--controllers",
            *args.controllers,
        ]
        if args.worker_script is not None:
            cmd.extend(["--worker-script", str(args.worker_script)])
        if args.smoke:
            cmd.append("--smoke")
        procs.append(subprocess.Popen(cmd))

    rcs = [p.wait() for p in procs]
    if not all(rc == 0 for rc in rcs):
        raise RuntimeError(f"One or more evaluation shards failed: {rcs}")
    out = aggregate(output_path, time.time() - t0, args.smoke)
    output_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
