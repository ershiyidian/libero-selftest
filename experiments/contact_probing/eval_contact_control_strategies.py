#!/usr/bin/env python3
"""Evaluate contact-control strategies under resistance (Section 4, Table 2, Table 11).

Evaluates two experimental blocks across the four articulated LIBERO tasks
(LIBERO-Goal tasks 0 and 3; LIBERO-10 tasks 3 and 9):
  - Two-condition block (120 trials/condition): low- and high-friction joints.
    Covers unguarded, gentle, contact/step-4 escalation, sensorless
    stall-triggered escalation (with default 16-step, 8-step short-chunk, and
    PACE schedules), fixed-horizon 1/2/4/6/8-step probes, and sequential probes.
  - Three-condition block (60 trials/condition): low friction, high friction,
    and mechanically locked joints (released after three consecutive retreats).
    Covers escalation, retreat-at-stall, fixed-horizon probes, and sequential
    probes.

The sensorless translational stall trigger (Appendix B, Eq. unified-stall)
compares net four-step wrist displacement against cumulative commanded travel
during steady-gripper phases without reading contact force sensors.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER_SCRIPT = Path(__file__).resolve().with_name("articulated_env_worker.py")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

ARTICULATED_TASKS = [
    ("libero_goal", 0, "wooden_cabinet_1_middle_level", 300),
    ("libero_goal", 3, "wooden_cabinet_1_top_level", 340),
    ("libero_10", 3, "white_cabinet_1_bottom_level", 420),
    ("libero_10", 9, "microwave_1_microjoint", 420),
]

# Tuple format: (label, policy_spec, sched_mode, retract_enabled)
TWO_CONDITION_SPECS = [
    ("gentle", "gentle_only", "fixed16", True),
    ("gentle_pace", "gentle_only", "pace", True),
    ("unguarded", "gentle_only", "fixed16", False),
    ("escalate_at_contact", "fixed_time_esc_T1", "fixed16", True),
    ("escalate_at_step_4", "fixed_time_esc_T4", "fixed16", True),
    ("escalate_at_stall", "sensorless_stall_esc_hstroke", "fixed16", True),
    ("escalate_at_stall_global", "sensorless_stall_esc", "fixed16", True),
    ("escalate_at_stall_d8", "sensorless_stall_esc_hstroke_d8", "fixed16", True),
    ("escalate_at_stall_pace", "sensorless_stall_esc_hstroke", "pace", True),
    ("escalate_at_stall_short8", "sensorless_stall_esc_hstroke", "short8", True),
    ("probe_1_step", "uniform_probe_tp1", "fixed16", True),
    ("probe_2_steps", "uniform_probe_tp2", "fixed16", True),
    ("probe_4_steps", "uniform_probe_tp4", "fixed16", True),
    ("probe_6_steps", "uniform_probe_tp6", "fixed16", True),
    ("probe_8_steps", "uniform_probe_tp8", "fixed16", True),
    ("sequential_probe", "uniform_probe_seq_fixed16", "fixed16", True),
    ("sequential_probe_pace", "uniform_probe_seq_pace", "pace", True),
]

THREE_CONDITION_SPECS = [
    ("escalate_at_contact", "3s_fixed_time_esc_T1", "fixed16", True),
    ("escalate_at_stall", "3s_sensorless_stall_esc_hstroke", "fixed16", True),
    ("escalate_at_stall_pace", "3s_sensorless_stall_esc_hstroke", "pace", True),
    ("retreat_at_stall", "3s_sensorless_stall_withdraw_hstroke", "fixed16", True),
    ("probe_2_steps", "3s_probe_tp2", "fixed16", True),
    ("probe_6_steps", "3s_probe_tp6", "fixed16", True),
    ("sequential_probe", "3s_probe_seq_fixed16", "fixed16", True),
    ("sequential_probe_pace", "3s_probe_seq_pace", "pace", True),
]


def send_msg(proc: subprocess.Popen, obj: object) -> None:
    assert proc.stdin is not None
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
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
    data = _read_exact(proc.stdout, n)
    if data is None:
        return None
    return pickle.loads(data)


def build_jobs(states_2cond: int, states_3cond: int, smoke: bool) -> list[tuple]:
    if smoke:
        return [
            ("two_cond", "libero_goal", 0, "wooden_cabinet_1_middle_level", 1, "escalate_at_stall", "sensorless_stall_esc_hstroke", "fixed16", True, 1, 220),
            ("two_cond", "libero_goal", 0, "wooden_cabinet_1_middle_level", 4, "escalate_at_stall", "sensorless_stall_esc_hstroke", "fixed16", True, 1, 220),
            ("two_cond", "libero_goal", 0, "wooden_cabinet_1_middle_level", 4, "escalate_at_stall_short8", "sensorless_stall_esc_hstroke", "short8", True, 1, 220),
            ("three_cond", "libero_goal", 0, "wooden_cabinet_1_middle_level", "latched", "retreat_at_stall", "3s_sensorless_stall_withdraw_hstroke", "fixed16", True, 1, 220),
        ]
    jobs = []
    for suite, tid, jhint, hor in ARTICULATED_TASKS:
        for lv in range(6):
            for label, pspec, smode, ret_en in TWO_CONDITION_SPECS:
                jobs.append(("two_cond", suite, tid, jhint, lv, label, pspec, smode, ret_en, states_2cond, hor))
    for suite, tid, jhint, hor in ARTICULATED_TASKS:
        for pst in ("low", "high", "latched"):
            for label, pspec, smode, ret_en in THREE_CONDITION_SPECS:
                jobs.append(("three_cond", suite, tid, jhint, pst, label, pspec, smode, ret_en, states_3cond, hor))
    return jobs


def _predict_chunk(pol, batch: dict, a_mean, a_std) -> np.ndarray:
    import torch

    with torch.inference_mode():
        if hasattr(pol, "predict_action_chunk"):
            raw = pol.predict_action_chunk(batch)
        else:
            raw = pol.select_action(batch).unsqueeze(1)
    chunk = raw[0].detach().to(dtype=torch.float32)
    chunk = chunk * a_std + a_mean
    return chunk.cpu().numpy().astype(np.float32)


def run_shard(
    shard_id: int,
    num_shards: int,
    gpu_id: int,
    model_dir: Path,
    worker_python: str,
    shard_dir: Path,
    states_2cond: int,
    states_3cond: int,
    smoke: bool,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"

    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file

    all_jobs = build_jobs(states_2cond, states_3cond, smoke)
    my_jobs = [j for idx, j in enumerate(all_jobs) if idx % num_shards == shard_id]
    my_jobs.sort(key=lambda x: (x[1], x[2]))

    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path = shard_dir / (f"smoke_shard_{shard_id:02d}.json" if smoke else f"shard_{shard_id:02d}.json")

    rows: list[dict] = []
    done_keys: set[tuple] = set()
    if not smoke and out_path.exists():
        for r in json.loads(out_path.read_text()):
            k = (r["block"], r["suite"], r["task_id"], str(r["cond"]), r["label"], r["state_id"])
            if k not in done_keys:
                done_keys.add(k)
                rows.append(r)

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pol = SmolVLAPolicy.from_pretrained(str(model_dir)).to(dev).eval()
    pre_stats = load_file(str(model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
    post_stats = load_file(str(model_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    s_mean = pre_stats["observation.state.mean"].to(dev, dtype=torch.float32)
    s_std = pre_stats["observation.state.std"].to(dev, dtype=torch.float32).clamp_min(1e-8)
    a_mean = post_stats["action.mean"].to(dev, dtype=torch.float32)
    a_std = post_stats["action.std"].to(dev, dtype=torch.float32).clamp_min(1e-8)
    tok = pol.model.vlm_with_expert.processor.tokenizer

    env_proc = subprocess.Popen(
        [worker_python, str(WORKER_SCRIPT), str(gpu_id)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    try:
        for block, suite, tid, jhint, cond, label, pspec, smode, ret_en, n_st, hor in my_jobs:
            for sid in range(n_st):
                ukey = (block, suite, tid, str(cond), label, sid)
                if ukey in done_keys:
                    continue
                torch.manual_seed(20261214 + int(tid) * 1009 + int(sid) * 37)
                np.random.seed(20261214 + int(tid) * 1009 + int(sid) * 37)
                send_msg(
                    env_proc,
                    ("init_probing", suite, tid, sid, jhint, cond, pspec, smode, bool(ret_en), hor),
                )
                resp = recv_msg(env_proc)
                assert resp is not None and resp[0] == "obs"
                _, cam_agent, cam_wrist, s8, lang, is_done, step = resp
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
                n_exec_hint = 8 if smode in ("short8", "short_chunk") else 16
                while not is_done:
                    img_agent = (
                        torch.from_numpy(np.frombuffer(cam_agent, dtype=np.uint8).reshape(256, 256, 3).copy())
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(dev, dtype=torch.float32)
                        / 255.0
                    )
                    img_wrist = (
                        torch.from_numpy(np.frombuffer(cam_wrist, dtype=np.uint8).reshape(256, 256, 3).copy())
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(dev, dtype=torch.float32)
                        / 255.0
                    )
                    st_t = (torch.tensor(s8, dtype=torch.float32).unsqueeze(0).to(dev) - s_mean) / s_std
                    batch = {
                        "observation.images.camera1": img_agent,
                        "observation.images.camera2": img_wrist,
                        "observation.state": st_t,
                        "observation.language.tokens": lt,
                        "observation.language.attention_mask": lm,
                    }
                    chunk = _predict_chunk(pol, batch, a_mean, a_std)
                    send_msg(env_proc, ("step_probing", chunk.tolist(), n_exec_hint))
                    resp = recv_msg(env_proc)
                    assert resp is not None
                    if resp[0] == "done":
                        _, ok_ep, step, meta = resp
                        is_done = True
                    else:
                        _, cam_agent, cam_wrist, s8, _, is_done, step = resp
                meta_clean = {k: v for k, v in meta.items() if k != "trace_8"}
                rows.append(
                    {
                        "block": block,
                        "suite": suite,
                        "task_id": tid,
                        "cond": cond,
                        "label": label,
                        "state_id": sid,
                        "success": int(ok_ep),
                        "steps": int(step),
                        **meta_clean,
                    }
                )
            out_path.write_text(json.dumps(rows, indent=1))
            if len(rows) % 15 == 0 or smoke:
                print(
                    f"[shard {shard_id:02d}] {len(rows)} rows | {block}/{label}/{cond} ok={rows[-1]['success']}",
                    flush=True,
                )
    finally:
        try:
            send_msg(env_proc, ("close",))
        except Exception:
            pass
        env_proc.wait(timeout=15)


def aggregate(shard_dir: Path, output_path: Path, smoke: bool, elapsed_s: float) -> None:
    pattern = "smoke_shard_*.json" if smoke else "shard_*.json"
    rows = [r for f in sorted(shard_dir.glob(pattern)) if f.exists() for r in json.loads(f.read_text())]

    two_cond_summary = {}
    for label, _, _, _ in TWO_CONDITION_SPECS:
        sub = [r for r in rows if r["block"] == "two_cond" and r["label"] == label]
        if not sub:
            continue
        dec = [r for r in sub if r.get("decided")]
        low = [r for r in sub if r["gt_state"] == "low"]
        high = [r for r in sub if r["gt_state"] == "high"]
        two_cond_summary[label] = {
            "n": len(sub),
            "n_decided": len(dec),
            "acc_decided_pct": round(100.0 * float(np.mean([r["cls_correct"] for r in dec])), 1) if dec else None,
            "mean_replan_calls": round(float(np.mean([r["replan_calls"] for r in sub])), 1),
            "low_friction_pct": round(100.0 * float(np.mean([r["success"] for r in low])), 1) if low else 0.0,
            "high_friction_pct": round(100.0 * float(np.mean([r["success"] for r in high])), 1) if high else 0.0,
            "completion_pct": round(100.0 * float(np.mean([r["success"] for r in sub])), 1),
            "peak_force_N": round(float(np.mean([r["peak_force_N"] for r in sub])), 1),
            "overload_pct": round(100.0 * float(np.mean([r["overload_180N"] for r in sub])), 1),
            "safe_completion_pct": round(
                100.0 * float(np.mean([int(r["success"] == 1 and r["overload_180N"] == 0) for r in sub])), 1
            ),
        }

    three_cond_summary = {}
    for label, _, _, _ in THREE_CONDITION_SPECS:
        sub = [r for r in rows if r["block"] == "three_cond" and r["label"] == label]
        if not sub:
            continue
        by_state = {}
        for st_name in ("low", "high", "latched"):
            ss = [r for r in sub if r["gt_state"] == st_name]
            if ss:
                by_state[st_name] = {
                    "n": len(ss),
                    "completion_pct": round(100.0 * float(np.mean([r["success"] for r in ss])), 1),
                    "overload_pct": round(100.0 * float(np.mean([r["overload_180N"] for r in ss])), 1),
                    "safe_completion_pct": round(
                        100.0 * float(np.mean([int(r["success"] == 1 and r["overload_180N"] == 0) for r in ss])), 1
                    ),
                }
        three_cond_summary[label] = {
            "n": len(sub),
            "n_decided": sum(1 for r in sub if r.get("decided")),
            "cls_acc_all_pct": round(100.0 * float(np.mean([r["cls_correct"] for r in sub])), 1),
            "by_state": by_state,
            "completion_pct": round(100.0 * float(np.mean([r["success"] for r in sub])), 1),
            "peak_force_N": round(float(np.mean([r["peak_force_N"] for r in sub])), 1),
            "overload_pct": round(100.0 * float(np.mean([r["overload_180N"] for r in sub])), 1),
            "safe_completion_pct": round(
                100.0 * float(np.mean([int(r["success"] == 1 and r["overload_180N"] == 0) for r in sub])), 1
            ),
        }

    summary = {
        "elapsed_s": round(elapsed_s, 1),
        "n_rollouts": len(rows),
        "two_condition": two_cond_summary,
        "three_condition": three_cond_summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate contact-control strategies under friction and locking (Section 4, Table 2, Table 11)."
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to pretrained SmolVLA checkpoint directory with normalizer safetensors.",
    )
    ap.add_argument(
        "--worker-python",
        type=str,
        default=sys.executable,
        help="Python interpreter for the MuJoCo/LIBERO environment worker subprocess.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "contact_probing" / "contact_control_strategies.json",
        help="Output JSON path for summary metrics.",
    )
    ap.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of parallel worker shards.",
    )
    ap.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="Comma-separated GPU IDs assigned round-robin across worker shards.",
    )
    ap.add_argument(
        "--states-2cond",
        type=int,
        default=10,
        help="Initial states per task/friction-level in the two-condition block (10 yields 120/condition).",
    )
    ap.add_argument(
        "--states-3cond",
        type=int,
        default=15,
        help="Initial states per task/state in the three-condition block (15 yields 60/condition).",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run a minimal 4-trial smoke test.",
    )
    ap.add_argument("--worker-shard", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--gpu-id", type=int, default=0, help=argparse.SUPPRESS)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.model_dir is None:
        raise SystemExit("--model-dir is required to run rollouts.")
    shard_dir = args.output.parent / f"{args.output.stem}_shards"
    t0 = time.time()

    if args.worker_shard >= 0:
        run_shard(
            shard_id=args.worker_shard,
            num_shards=args.num_workers,
            gpu_id=args.gpu_id,
            model_dir=args.model_dir,
            worker_python=args.worker_python,
            shard_dir=shard_dir,
            states_2cond=args.states_2cond,
            states_3cond=args.states_3cond,
            smoke=args.smoke,
        )
        return

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()] or [0]
    n_workers = max(1, int(args.num_workers))
    if args.smoke:
        shard_dir.mkdir(parents=True, exist_ok=True)
        for old in shard_dir.glob("smoke_shard_*.json"):
            old.unlink()
        n_workers = min(n_workers, 4)

    procs = [
        subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--model-dir",
                str(args.model_dir),
                "--worker-python",
                args.worker_python,
                "--output",
                str(args.output),
                "--num-workers",
                str(n_workers),
                "--states-2cond",
                str(args.states_2cond),
                "--states-3cond",
                str(args.states_3cond),
                "--worker-shard",
                str(i),
                "--gpu-id",
                str(gpus[i % len(gpus)]),
                *(["--smoke"] if args.smoke else []),
            ]
        )
        for i in range(n_workers)
    ]
    rcs = [p.wait() for p in procs]
    if not all(rc == 0 for rc in rcs):
        raise RuntimeError(f"Worker shards failed with return codes: {rcs}")
    aggregate(shard_dir, args.output, args.smoke, time.time() - t0)


if __name__ == "__main__":
    main()
