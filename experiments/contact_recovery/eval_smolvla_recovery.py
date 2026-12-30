#!/usr/bin/env python3
"""Unified evaluation CLI for SmolVLA-450M contact stall recovery and delayed prefix reversal.

Suite modes:
  - schedule_factorial:
      0 ms Fixed vs. PACE x stall-triggered replanning on the 40-task LIBERO Nominal
      benchmark and 12-task Paired Free vs. Latched benchmark, including recovery-
      demonstration coverage breakdown (18 vs. 6 starts) and optional translational
      stall detector / no-rotation arrest checks (Tables 3, 12, 14).
  - delayed_prefix:
      200 ms, 300 ms, and Burst {100, 350} ms latency under PACE + stall across
      No skip (raw), Prefix, Guided RTC, Predicted motion, Guided RTC + Measured
      motion, Measured motion, closed-form gain, and D_min displacement threshold
      sweep (Figure 4c, Tables 4, 16, 17).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from recovery_env_worker import (
    ALL_SUITES,
    BIFURC_TASKS,
    ExactRTCRunner,
    recv_msg,
    send_msg,
)

SCHED_MODES: Tuple[str, ...] = ("open24", "pace_only", "open24_stall", "pace_stall")
DELAY_ASYNC_MODES: Tuple[str, ...] = (
    "raw",
    "uncond_pref",
    "rtc_guided",
    "pred_only_nostall",
    "rtc_measured_motion",
    "gated_alg1_fixed",
    "gated_sqrt",
)


def mean_sd(vals: List[float]) -> List[float]:
    if not vals:
        return [0.0, 0.0]
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return [round(m, 1), round(sd, 1)]


def load_covered_starts(dataset_dir: Path) -> Set[Tuple[str, int, int]]:
    """Identify paired (suite, task_id, state_id) starts that have recovery demonstrations."""
    manifest_path = dataset_dir / "recovery_benchmark" / "manifest.json"
    covered: Set[Tuple[str, int, int]] = set()
    if not manifest_path.exists():
        return covered
    for it in json.loads(manifest_path.read_text(encoding="utf-8")):
        if it.get("branch") == "latched" and "suite" in it and "task_id" in it and "state_id" in it:
            covered.add((str(it["suite"]), int(it["task_id"]), int(it["state_id"])))
    return covered


def build_eval_jobs(args: argparse.Namespace) -> List[tuple]:
    """Build evaluation job tuples.

    Tuple schema:
      (split, targets, seed, regime, async_mode, sched_mode, delta_gate_m,
       detector, d_stall_m, cmd_ratio, rot_en, suite, tid, is_latched, n_states, horizon)
    """
    detector = args.detector
    d_stall_m = float(args.d_stall_mm) / 1000.0
    cmd_ratio = float(args.cmd_ratio)
    rot_en = not args.no_arrest_rotation

    if args.smoke:
        if args.suite_mode == "schedule_factorial":
            return [
                ("bif", "truncated", 0, "stat_0", "raw", "open24", 0.0045, detector, d_stall_m, cmd_ratio, rot_en, "libero_spatial", 0, True, 1, 180),
                ("bif", "truncated", 0, "stat_0", "raw", "open24_stall", 0.0045, detector, d_stall_m, cmd_ratio, rot_en, "libero_spatial", 0, True, 1, 180),
                ("nom40", "truncated", 0, "stat_0", "raw", "pace_stall", 0.0045, detector, d_stall_m, cmd_ratio, rot_en, "libero_spatial", 0, False, 1, 180),
            ]
        return [
            ("delay_bif", "truncated", 0, "stat_6", "rtc_guided", "pace_stall", 0.0045, detector, d_stall_m, cmd_ratio, rot_en, "libero_spatial", 0, True, 1, 180),
            ("delay_bif", "truncated", 0, "stat_6", "rtc_measured_motion", "pace_stall", 0.0045, detector, d_stall_m, cmd_ratio, rot_en, "libero_spatial", 0, True, 1, 180),
            ("delay_bif", "truncated", 0, "stat_6", "gated_sqrt", "pace_stall", 0.0045, detector, d_stall_m, cmd_ratio, rot_en, "libero_spatial", 0, True, 1, 180),
        ]

    jobs: List[tuple] = []
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.suite_mode == "schedule_factorial":
        model_specs = [("base", [0]), ("full", seeds), ("truncated", seeds)]
        for targets, s_list in model_specs:
            for s in s_list:
                for smode in SCHED_MODES:
                    for suite, tid in BIFURC_TASKS:
                        hor = 320 if suite != "libero_10" else 440
                        jobs.append(("bif", targets, s, "stat_0", "raw", smode, 0.0045, detector, d_stall_m, cmd_ratio, rot_en, suite, tid, False, 2, hor))
                        jobs.append(("bif", targets, s, "stat_0", "raw", smode, 0.0045, detector, d_stall_m, cmd_ratio, rot_en, suite, tid, True, 2, hor))
                    for suite in ALL_SUITES:
                        hor = 320 if suite != "libero_10" else 440
                        for tid in range(10):
                            jobs.append(("nom40", targets, s, "stat_0", "raw", smode, 0.0045, detector, d_stall_m, cmd_ratio, rot_en, suite, tid, False, 1, hor))
        return jobs

    # delayed_prefix suite mode
    motion_mode = "gated_sqrt" if args.gain_schedule == "closed_form" else "gated_alg1_fixed"
    active_modes = (
        "raw",
        "uncond_pref",
        "rtc_guided",
        "pred_only_nostall",
        "rtc_measured_motion",
        motion_mode,
    )
    for reg in ("stat_4", "stat_6", "burst_2_7"):
        for am in active_modes:
            for s in seeds:
                for suite, tid in BIFURC_TASKS:
                    hor = 330 if suite != "libero_10" else 450
                    jobs.append(("delay_bif", "truncated", s, reg, am, "pace_stall", 0.0045, detector, d_stall_m, cmd_ratio, rot_en, suite, tid, False, 2, hor))
                    jobs.append(("delay_bif", "truncated", s, reg, am, "pace_stall", 0.0045, detector, d_stall_m, cmd_ratio, rot_en, suite, tid, True, 2, hor))

    if args.d_min_sweep:
        for d_mm in (2.0, 4.5, 7.0, 10.0):
            for s in seeds:
                for suite, tid in BIFURC_TASKS:
                    hor = 330 if suite != "libero_10" else 450
                    jobs.append(("thr_sweep", "truncated", s, "stat_6", "gated_sqrt", "pace_stall", d_mm / 1000.0, detector, d_stall_m, cmd_ratio, rot_en, suite, tid, False, 2, hor))
                    jobs.append(("thr_sweep", "truncated", s, "stat_6", "gated_sqrt", "pace_stall", d_mm / 1000.0, detector, d_stall_m, cmd_ratio, rot_en, suite, tid, True, 2, hor))

    return jobs


def load_policy_weights(ckpt_dir: Path, onset_protocol: str, targets: str, seed: int, base_sd: dict, dev, smoke: bool) -> dict:
    from safetensors.torch import load_file

    if targets == "base":
        return {k: v.to(dev) for k, v in base_sd.items()}
    name = f"{'smoke_' if smoke else ''}ckpt_{onset_protocol}_{targets}_s{seed}"
    ckpt_path = ckpt_dir / name / "model.safetensors"
    sd = load_file(str(ckpt_path))
    return {k: v.to(dev) for k, v in sd.items()}


def run_eval_shard(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file

    all_jobs = build_eval_jobs(args)
    my_jobs = [j for idx, j in enumerate(all_jobs) if idx % args.num_shards == args.worker_shard]
    my_jobs.sort(key=lambda x: (x[1], x[2], x[11], x[12]))

    shard_dir = Path(args.output).parent / "eval_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_p = shard_dir / (f"smoke_shard_{args.worker_shard:02d}.json" if args.smoke else f"shard_{args.worker_shard:02d}.json")

    rows: List[dict] = []
    done_keys: Set[tuple] = set()
    if not args.smoke and out_p.exists():
        try:
            for r in json.loads(out_p.read_text(encoding="utf-8")):
                k = (r["split"], r["targets"], r["seed"], r["regime"], r["async_mode"], r["sched_mode"], r["delta_gate_m"], r["suite"], r["task_id"], r["is_latched"], r["state_id"])
                if k not in done_keys:
                    done_keys.add(k)
                    rows.append(r)
        except Exception:
            rows = []

    base_model_dir = Path(args.base_model)
    ckpt_dir = Path(args.checkpoint_dir)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pol = SmolVLAPolicy.from_pretrained(str(base_model_dir)).to(dev).eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
    cur_loaded = ("base", 0)

    pre = load_file(str(base_model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
    post = load_file(str(base_model_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    s_mean = pre["observation.state.mean"].to(dev, dtype=torch.float32)
    s_std = pre["observation.state.std"].to(dev, dtype=torch.float32).clamp_min(1e-8)
    a_mean = post["action.mean"].to(dev, dtype=torch.float32)
    a_std = post["action.std"].to(dev, dtype=torch.float32)
    tok = pol.model.vlm_with_expert.processor.tokenizer
    runner = ExactRTCRunner(pol, a_mean, a_std, dev, use_bf16=(dev.type == "cuda"))

    worker_cmd = [sys.executable, str(THIS_DIR / "recovery_env_worker.py"), "--gpu-id", str(args.gpu_id)]
    if args.env_config:
        worker_cmd.extend(["--config", args.env_config])
    env_proc = subprocess.Popen(worker_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    try:
        for (
            split,
            targets,
            seed,
            reg,
            am,
            sm,
            delta_gate_m,
            detector,
            d_stall_m,
            cmd_ratio,
            rot_en,
            suite,
            tid,
            lat,
            n_st,
            hor,
        ) in my_jobs:
            if (targets, seed) != cur_loaded:
                pol.load_state_dict(
                    load_policy_weights(ckpt_dir, args.onset_protocol, targets, seed, base_sd, dev, args.smoke),
                    strict=True,
                )
                pol.eval()
                cur_loaded = (targets, seed)

            for sid in range(n_st):
                ukey = (split, targets, seed, reg, am, sm, delta_gate_m, suite, tid, int(lat), sid)
                if ukey in done_keys:
                    continue
                torch.manual_seed(20261215 + int(seed) * 10007 + int(tid) * 1009 + int(sid) * 37)
                np.random.seed(20261215 + int(seed) * 10007 + int(tid) * 1009 + int(sid) * 37)
                send_msg(
                    env_proc,
                    (
                        "init_episode",
                        suite,
                        tid,
                        sid,
                        bool(lat),
                        str(reg),
                        str(am),
                        str(sm),
                        int(hor),
                        float(delta_gate_m),
                        str(detector),
                        float(d_stall_m),
                        float(cmd_ratio),
                        bool(rot_en),
                    ),
                )
                resp = recv_msg(env_proc)
                assert resp is not None and resp[0] == "obs"
                _, c1, c2, s8, lang, is_done, step, leftover, d_cur, stall_active = resp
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
                while not is_done:
                    img1 = torch.from_numpy(np.frombuffer(c1, dtype=np.uint8).reshape(256, 256, 3).copy()).permute(2, 0, 1).unsqueeze(0).to(dev, dtype=torch.float32) / 255.0
                    img2 = torch.from_numpy(np.frombuffer(c2, dtype=np.uint8).reshape(256, 256, 3).copy()).permute(2, 0, 1).unsqueeze(0).to(dev, dtype=torch.float32) / 255.0
                    st_t = (torch.tensor(s8, dtype=torch.float32).unsqueeze(0).to(dev) - s_mean) / s_std
                    batch = {
                        "observation.images.camera1": img1,
                        "observation.images.camera2": img2,
                        "observation.state": st_t,
                        "observation.language.tokens": lt,
                        "observation.language.attention_mask": lm,
                    }
                    use_rtc = (am == "rtc_guided") or (am == "rtc_measured_motion" and not stall_active)
                    ch = runner.infer(batch, use_rtc=use_rtc, leftover_raw=leftover, delay_steps=int(d_cur), exec_horizon=24)
                    send_msg(env_proc, ("step_episode", ch.tolist()))
                    resp = recv_msg(env_proc)
                    if resp[0] == "done":
                        _, ok_ep, step, meta = resp
                        is_done = True
                    else:
                        _, c1, c2, s8, _, is_done, step, leftover, d_cur, stall_active = resp

                rows.append(
                    {
                        "split": split,
                        "targets": targets,
                        "seed": int(seed),
                        "regime": reg,
                        "async_mode": am,
                        "sched_mode": sm,
                        "delta_gate_m": float(delta_gate_m),
                        "detector": detector,
                        "suite": suite,
                        "task_id": int(tid),
                        "state_id": int(sid),
                        "is_latched": int(lat),
                        "success": int(ok_ep),
                        "steps": int(step),
                        **meta,
                    }
                )
            out_p.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    finally:
        try:
            send_msg(env_proc, ("close",))
        except Exception:
            pass
        env_proc.wait(timeout=15)


def aggregate_results(args: argparse.Namespace, elapsed_s: float) -> dict:
    out_path = Path(args.output)
    shard_dir = out_path.parent / "eval_shards"
    pattern = "smoke_shard_*.json" if args.smoke else "shard_*.json"
    rows = [r for f in sorted(shard_dir.glob(pattern)) if f.exists() for r in json.loads(f.read_text(encoding="utf-8"))]

    if args.suite_mode == "schedule_factorial":
        covered = load_covered_starts(Path(args.dataset_dir))
        factorial = {}
        coverage = {}
        for targets in ("base", "full", "truncated"):
            for sm in SCHED_MODES:
                seeds = sorted({r["seed"] for r in rows if r["targets"] == targets and r["sched_mode"] == sm})
                if not seeds:
                    continue
                nom_s, free_s, lat_s, rel_s = [], [], [], []
                for s in seeds:
                    rn = [r for r in rows if r["split"] == "nom40" and r["targets"] == targets and r["sched_mode"] == sm and r["seed"] == s]
                    rf = [r for r in rows if r["split"] == "bif" and r["targets"] == targets and r["sched_mode"] == sm and r["seed"] == s and r["is_latched"] == 0]
                    rl = [r for r in rows if r["split"] == "bif" and r["targets"] == targets and r["sched_mode"] == sm and r["seed"] == s and r["is_latched"] == 1]
                    if rn:
                        nom_s.append(100.0 * float(np.mean([x["success"] for x in rn])))
                    if rf:
                        free_s.append(100.0 * float(np.mean([x["success"] for x in rf])))
                    if rl:
                        lat_s.append(100.0 * float(np.mean([x["success"] for x in rl])))
                        rel_s.append(100.0 * float(np.mean([x.get("latch_released", 0) for x in rl])))
                factorial[f"{targets}|{sm}"] = {
                    "seeds": len(seeds),
                    "nominal_mean_sd": mean_sd(nom_s),
                    "free_mean_sd": mean_sd(free_s),
                    "latched_mean_sd": mean_sd(lat_s),
                    "release_mean_sd": mean_sd(rel_s),
                }
                if covered:
                    sub_b = [r for r in rows if r["split"] == "bif" and r["targets"] == targets and r["sched_mode"] == sm]
                    cov_f = [r for r in sub_b if r["is_latched"] == 0 and (r["suite"], r["task_id"], r["state_id"]) in covered]
                    cov_l = [r for r in sub_b if r["is_latched"] == 1 and (r["suite"], r["task_id"], r["state_id"]) in covered]
                    unc_f = [r for r in sub_b if r["is_latched"] == 0 and (r["suite"], r["task_id"], r["state_id"]) not in covered]
                    unc_l = [r for r in sub_b if r["is_latched"] == 1 and (r["suite"], r["task_id"], r["state_id"]) not in covered]
                    coverage[f"{targets}|{sm}"] = {
                        "covered_free": sum(x["success"] for x in cov_f),
                        "covered_latched": sum(x["success"] for x in cov_l),
                        "covered_release": sum(x.get("latch_released", 0) for x in cov_l),
                        "uncovered_free": sum(x["success"] for x in unc_f),
                        "uncovered_latched": sum(x["success"] for x in unc_l),
                        "uncovered_release": sum(x.get("latch_released", 0) for x in unc_l),
                    }

        out = {
            "suite_mode": args.suite_mode,
            "onset_protocol": args.onset_protocol,
            "detector": args.detector,
            "arrest_rotation": not args.no_arrest_rotation,
            "elapsed_s": round(elapsed_s, 1),
            "n_rows": len(rows),
            "schedule_factorial": factorial,
            "coverage_breakdown": coverage,
        }
    else:
        delayed = {}
        for reg in ("stat_4", "stat_6", "burst_2_7"):
            for am in DELAY_ASYNC_MODES:
                sub = [r for r in rows if r["split"] == "delay_bif" and r["regime"] == reg and r["async_mode"] == am]
                if not sub:
                    continue
                seeds = sorted({r["seed"] for r in sub})
                f_s, l_s, r_s, k0_s = [], [], [], []
                for s in seeds:
                    rf = [r for r in sub if r["seed"] == s and r["is_latched"] == 0]
                    rl = [r for r in sub if r["seed"] == s and r["is_latched"] == 1]
                    if rf:
                        f_s.append(100.0 * float(np.mean([x["success"] for x in rf])))
                    if rl:
                        l_s.append(100.0 * float(np.mean([x["success"] for x in rl])))
                        r_s.append(100.0 * float(np.mean([x.get("latch_released", 0) for x in rl])))
                        k0_s.append(float(np.mean([x.get("mean_stall_k0", 0.0) for x in rl])))
                delayed[f"{reg}|{am}"] = {
                    "seeds": len(seeds),
                    "free_mean_sd": mean_sd(f_s),
                    "latched_mean_sd": mean_sd(l_s),
                    "release_mean_sd": mean_sd(r_s),
                    "stall_k0_mean": round(float(np.mean(k0_s)), 2) if k0_s else 0.0,
                }

        thr_sweep = {}
        for d_mm in (2.0, 4.5, 7.0, 10.0):
            sub = [r for r in rows if r["split"] == "thr_sweep" and abs(r["delta_gate_m"] * 1000.0 - d_mm) < 0.05]
            if not sub:
                continue
            seeds = sorted({r["seed"] for r in sub})
            f_s, l_s, r_s, k0_s = [], [], [], []
            for s in seeds:
                rf = [r for r in sub if r["seed"] == s and r["is_latched"] == 0]
                rl = [r for r in sub if r["seed"] == s and r["is_latched"] == 1]
                if rf:
                    f_s.append(100.0 * float(np.mean([x["success"] for x in rf])))
                if rl:
                    l_s.append(100.0 * float(np.mean([x["success"] for x in rl])))
                    r_s.append(100.0 * float(np.mean([x.get("latch_released", 0) for x in rl])))
                    k0_s.append(float(np.mean([x.get("mean_stall_k0", 0.0) for x in rl])))
            thr_sweep[f"d_min_{d_mm:.1f}mm"] = {
                "seeds": len(seeds),
                "free_mean_sd": mean_sd(f_s),
                "latched_mean_sd": mean_sd(l_s),
                "release_mean_sd": mean_sd(r_s),
                "stall_k0_mean": round(float(np.mean(k0_s)), 2) if k0_s else 0.0,
            }

        out = {
            "suite_mode": args.suite_mode,
            "gain_schedule": args.gain_schedule,
            "detector": args.detector,
            "arrest_rotation": not args.no_arrest_rotation,
            "elapsed_s": round(elapsed_s, 1),
            "n_rows": len(rows),
            "delayed_prefix": delayed,
            "d_min_threshold_sweep": thr_sweep,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate SmolVLA-450M contact recovery and delayed prefix reversal.")
    ap.add_argument(
        "--suite-mode",
        choices=["schedule_factorial", "delayed_prefix"],
        required=True,
        help="Evaluation suite to run.",
    )
    ap.add_argument("--onset-protocol", choices=["standard", "delayed_dealiased"], default="standard")
    ap.add_argument("--detector", choices=["primary", "translational"], default="primary")
    ap.add_argument("--no-arrest-rotation", action="store_true", help="Disable imposed wrist rotation during arrest.")
    ap.add_argument("--d-stall-mm", type=float, default=4.5, help="Displacement threshold (mm) for translational detector.")
    ap.add_argument("--cmd-ratio", type=float, default=2.0, help="Commanded-to-displacement ratio for translational detector.")
    ap.add_argument("--gain-schedule", choices=["calibrated", "closed_form"], default="calibrated")
    ap.add_argument("--d-min-sweep", action="store_true", help="Run D_min threshold sensitivity sweep at 300 ms.")
    ap.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated checkpoint seed indices.")
    ap.add_argument("--dataset-dir", type=str, default="data/libero-selftest", help="Dataset root for coverage breakdown.")
    ap.add_argument("--base-model", type=str, default="./checkpoints/smolvla_libero", help="Pretrained SmolVLA directory.")
    ap.add_argument("--checkpoint-dir", type=str, default="./outputs/contact_recovery/ckpts", help="Fine-tuned checkpoint directory.")
    ap.add_argument("--env-config", type=str, default="", help="Optional LIBERO study YAML configuration path.")
    ap.add_argument("--output", type=str, default="./outputs/contact_recovery/eval_results.json", help="Output JSON path.")
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs.")
    ap.add_argument("--workers-per-gpu", type=int, default=4, help="Parallel shards per GPU.")
    ap.add_argument("--worker-shard", type=int, default=-1, help="Internal shard index.")
    ap.add_argument("--num-shards", type=int, default=1, help="Internal total shard count.")
    ap.add_argument("--gpu-id", type=int, default=0, help="Internal GPU index.")
    ap.add_argument("--smoke", action="store_true", help="Run a minimal smoke evaluation.")
    args = ap.parse_args()

    if args.worker_shard >= 0:
        run_eval_shard(args)
        return

    t0 = time.time()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    total_shards = min(3, len(gpus)) if args.smoke else (len(gpus) * args.workers_per_gpu)
    base_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--suite-mode",
        args.suite_mode,
        "--onset-protocol",
        args.onset_protocol,
        "--detector",
        args.detector,
        "--d-stall-mm",
        str(args.d_stall_mm),
        "--cmd-ratio",
        str(args.cmd_ratio),
        "--gain-schedule",
        args.gain_schedule,
        "--seeds",
        args.seeds,
        "--dataset-dir",
        args.dataset_dir,
        "--base-model",
        args.base_model,
        "--checkpoint-dir",
        args.checkpoint_dir,
        "--output",
        args.output,
        "--num-shards",
        str(total_shards),
    ]
    if args.no_arrest_rotation:
        base_cmd.append("--no-arrest-rotation")
    if args.d_min_sweep:
        base_cmd.append("--d-min-sweep")
    if args.env_config:
        base_cmd.extend(["--env-config", args.env_config])
    if args.smoke:
        base_cmd.append("--smoke")

    procs = [
        subprocess.Popen(base_cmd + ["--worker-shard", str(i), "--gpu-id", str(gpus[i % len(gpus)])])
        for i in range(total_shards)
    ]
    rcs = [p.wait() for p in procs]
    if not all(rc == 0 for rc in rcs):
        raise RuntimeError(f"Evaluation shards failed with return codes: {rcs}")
    aggregate_results(args, time.time() - t0)


if __name__ == "__main__":
    main()
