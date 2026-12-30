#!/usr/bin/env python3
"""Evaluate pull identifiability over 1-8 control steps (Section 4, Figure 3).

Records uniform 42 N compliant pulls across the four articulated LIBERO tasks
(LIBERO-Goal tasks 0 and 3; LIBERO-10 tasks 3 and 9) under low friction,
high friction, and mechanical locking (360 recorded trials total; 345 typically
remain engaged for at least four steps).

For each observation window T in {1, ..., 8}, reports:
  - Mean joint displacement, cumulative wrist travel, and compliance offset
    (wrist travel minus joint displacement).
  - Binary ROC AUC separating high-friction from locked joints using wrist
    travel, and low- from high-friction joints using load-normalized mobility.
  - Leave-one-state-out diagonal Gaussian Bayes accuracy (binary and 3-class)
    and zero-tuning likelihood-ratio sign accuracy.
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


def build_jobs(states_per_level: int, smoke: bool) -> list[tuple]:
    if smoke:
        return [
            ("libero_goal", 0, "wooden_cabinet_1_middle_level", 1, 1, 240),
            ("libero_goal", 0, "wooden_cabinet_1_middle_level", 4, 1, 240),
            ("libero_goal", 0, "wooden_cabinet_1_middle_level", "latched_0", 1, 240),
        ]
    jobs = []
    for suite, tid, jhint, hor in ARTICULATED_TASKS:
        for lv in range(6):
            jobs.append((suite, tid, jhint, lv, states_per_level, hor))
        for lrep in range(3):
            jobs.append((suite, tid, jhint, f"latched_{lrep}", states_per_level, hor))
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
    states_per_level: int,
    smoke: bool,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"

    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file

    all_jobs = build_jobs(states_per_level, smoke)
    my_jobs = [j for idx, j in enumerate(all_jobs) if idx % num_shards == shard_id]
    my_jobs.sort(key=lambda x: (x[0], x[1]))

    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path = shard_dir / (f"smoke_shard_{shard_id:02d}.json" if smoke else f"shard_{shard_id:02d}.json")

    rows: list[dict] = []
    done_keys: set[tuple] = set()
    if not smoke and out_path.exists():
        raw_rows = json.loads(out_path.read_text())
        by_u: dict[tuple, list[dict]] = {}
        for r in raw_rows:
            by_u.setdefault((r["suite"], r["task_id"], str(r["cond"])), []).append(r)
        for k, rs in by_u.items():
            if len(rs) >= states_per_level:
                done_keys.add(k)
                rows.extend(rs[:states_per_level])

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pol = SmolVLAPolicy.from_pretrained(str(model_dir)).to(dev).eval()
    pre_stats = load_file(str(model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
    post_stats = load_file(str(model_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    s_mean = pre_stats["observation.state.mean"].to(dev, dtype=torch.float32)
    s_std = pre_stats["observation.state.std"].to(dev, dtype=torch.float32).clamp_min(1e-8)
    a_mean = post_stats["action.mean"].to(dev, dtype=torch.float32)
    a_std = post_stats["action.std"].to(dev, dtype=torch.float32)
    tok = pol.model.vlm_with_expert.processor.tokenizer

    env_proc = subprocess.Popen(
        [worker_python, str(WORKER_SCRIPT), str(gpu_id)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    try:
        for suite, tid, jhint, cond, n_states, hor in my_jobs:
            ukey = (suite, tid, str(cond))
            if ukey in done_keys:
                continue
            for sid in range(n_states):
                torch.manual_seed(20261215 + int(tid) * 1009 + int(sid) * 37)
                np.random.seed(20261215 + int(tid) * 1009 + int(sid) * 37)
                send_msg(
                    env_proc,
                    ("init_probing", suite, tid, sid, jhint, cond, "record_probe_8", "fixed16", True, hor),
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
                    send_msg(env_proc, ("step_probing", chunk.tolist(), 16))
                    resp = recv_msg(env_proc)
                    assert resp is not None
                    if resp[0] == "done":
                        _, ok_ep, step, meta = resp
                        is_done = True
                    else:
                        _, cam_agent, cam_wrist, s8, _, is_done, step = resp
                rows.append(
                    {
                        "suite": suite,
                        "task_id": tid,
                        "state_id": sid,
                        "cond": cond,
                        "success": int(ok_ep),
                        "steps": int(step),
                        **meta,
                    }
                )
            out_path.write_text(json.dumps(rows, indent=1))
            if len(rows) % 10 == 0 or smoke:
                print(
                    f"[shard {shard_id:02d}] {len(rows)} rows | {suite}:{tid}/{cond} "
                    f"ok={rows[-1]['success']} trace_len={len(rows[-1].get('trace_8', []))}",
                    flush=True,
                )
    finally:
        try:
            send_msg(env_proc, ("close",))
        except Exception:
            pass
        env_proc.wait(timeout=15)


def roc_auc_binary(scores_pos: list[float], scores_neg: list[float]) -> float:
    if not scores_pos or not scores_neg:
        return 0.5
    wins = 0.0
    tot = float(len(scores_pos) * len(scores_neg))
    for sp in scores_pos:
        for sn in scores_neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / tot, 4)


def cv_gaussian_bayes_acc(samples: list[tuple[int, str, np.ndarray]], classes: tuple[str, ...]) -> float:
    states = sorted({s for s, _, _ in samples})
    if len(states) <= 1:
        folds = [(samples, samples)]
    else:
        folds = [([x for x in samples if x[0] != h], [x for x in samples if x[0] == h]) for h in states]
    correct, total = 0, 0
    for train_s, test_s in folds:
        if not train_s or not test_s:
            continue
        stats = {}
        for cls in classes:
            vecs = [v for _, y, v in train_s if y == cls]
            if vecs:
                arr = np.stack(vecs, axis=0)
                stats[cls] = (np.mean(arr, axis=0), np.var(arr, axis=0) + 1e-4)
        if len(stats) < len(classes):
            continue
        for _, y_true, v in test_s:
            best_c, best_ll = None, -1e18
            for cls, (mu, var) in stats.items():
                ll = -0.5 * float(np.sum(((v - mu) ** 2) / var + np.log(var)))
                if ll > best_ll:
                    best_ll = ll
                    best_c = cls
            if best_c == y_true:
                correct += 1
            total += 1
    return round(100.0 * correct / max(1, total), 1)


def analyze_pull_identifiability(rec_rows: list[dict]) -> dict:
    """Aggregate 1-8 step pull curves and resistance classification metrics."""
    valid_8 = []
    n_strict_8 = 0
    for r in rec_rows:
        tr = r.get("trace_8", [])
        by_m = {int(pt["m"]): dict(pt) for pt in tr}
        if all(m in by_m for m in range(1, 9)):
            n_strict_8 += 1
        if all(m in by_m for m in range(1, 5)):
            last_m = max(m for m in range(1, 9) if m in by_m)
            for m_fill in range(last_m + 1, 9):
                by_m[m_fill] = dict(by_m[last_m])
                by_m[m_fill]["m"] = m_fill
            valid_8.append((int(r["state_id"]), str(r["gt_state"]), by_m))

    counts = {c: sum(1 for _, y, _ in valid_8 if y == c) for c in ("low", "high", "latched")}

    curves_by_state = {}
    for c in ("low", "high", "latched"):
        sub = [bm for _, y, bm in valid_8 if y == c]
        if not sub:
            continue
        m_stats = {}
        for m in range(0, 9):
            pts = [bm[m] for bm in sub if m in bm]
            if not pts:
                continue
            m_stats[f"m={m}"] = {
                "n": len(pts),
                "step_xy_mm_mean": round(float(np.mean([p["step_xy_mm"] for p in pts])), 2),
                "cum_xy_mm_mean": round(float(np.mean([p["cum_xy_mm"] for p in pts])), 2),
                "nom_gap_mm_mean": round(float(np.mean([p["nom_gap_mm"] for p in pts])), 2),
                "joint_disp_mm_mean": round(float(np.mean([p["joint_disp_mm"] for p in pts])), 2),
                "compliance_diff_mm": round(
                    float(np.mean([p["cum_xy_mm"] - p["joint_disp_mm"] for p in pts])), 2
                ),
                "f_axial_N_mean": round(float(np.mean([p["f_axial_N"] for p in pts])), 1),
                "cum_mob_mean": round(float(np.mean([p["cum_mob"] for p in pts])), 3),
            }
        curves_by_state[c] = m_stats

    by_window = {}
    for horizon_t in range(1, 9):
        low_mobs = [bm[horizon_t]["cum_mob"] for _, y, bm in valid_8 if y == "low"]
        high_mobs = [bm[horizon_t]["cum_mob"] for _, y, bm in valid_8 if y == "high"]
        high_cums = [bm[horizon_t]["cum_xy_mm"] for _, y, bm in valid_8 if y == "high"]
        lat_cums = [bm[horizon_t]["cum_xy_mm"] for _, y, bm in valid_8 if y == "latched"]

        lh_sub = [(sid, y, bm) for sid, y, bm in valid_8 if y in ("low", "high")]
        fixed_llr_ok = [
            1 if ((bm[horizon_t]["cum_llr"] > 0.0) == (y == "high")) else 0 for _, y, bm in lh_sub
        ]
        lh_1d = [(sid, y, np.array([bm[horizon_t]["cum_mob"]], dtype=np.float64)) for sid, y, bm in lh_sub]
        lh_2d = [
            (sid, y, np.array([bm[horizon_t]["cum_mob"], bm[horizon_t]["cum_xy_mm"]], dtype=np.float64))
            for sid, y, bm in lh_sub
        ]
        all3_2d = [
            (sid, y, np.array([bm[horizon_t]["cum_mob"], bm[horizon_t]["cum_xy_mm"]], dtype=np.float64))
            for sid, y, bm in valid_8
        ]

        by_window[f"T={horizon_t}"] = {
            "roc_auc_low_vs_high": roc_auc_binary(low_mobs, high_mobs),
            "roc_auc_high_vs_latched": roc_auc_binary(high_cums, lat_cums),
            "fixed_llr_low_high_acc_pct": round(100.0 * float(np.mean(fixed_llr_ok)), 1)
            if fixed_llr_ok
            else 0.0,
            "cv_bayes_1d_low_high_acc_pct": cv_gaussian_bayes_acc(lh_1d, ("low", "high")),
            "cv_bayes_2d_low_high_acc_pct": cv_gaussian_bayes_acc(lh_2d, ("low", "high")),
            "cv_bayes_2d_3state_acc_pct": cv_gaussian_bayes_acc(all3_2d, ("low", "high", "latched")),
        }

    return {
        "n_recorded_total": len(rec_rows),
        "n_engaged_ge4_steps": len(valid_8),
        "n_engaged_8_steps": n_strict_8,
        "counts_by_state": counts,
        "physical_curves_by_state": curves_by_state,
        "identifiability_by_window": by_window,
    }


def aggregate(shard_dir: Path, output_path: Path, smoke: bool, elapsed_s: float) -> None:
    pattern = "smoke_shard_*.json" if smoke else "shard_*.json"
    rows = [r for f in sorted(shard_dir.glob(pattern)) if f.exists() for r in json.loads(f.read_text())]
    summary = {
        "elapsed_s": round(elapsed_s, 1),
        "n_rollouts": len(rows),
        "pull_identifiability": analyze_pull_identifiability(rows),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate 1-8 step pull identifiability under compliant contact (Section 4, Figure 3)."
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
        default=REPO_ROOT / "outputs" / "contact_probing" / "pull_identifiability.json",
        help="Output JSON path for aggregated curves and classification metrics.",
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
        "--states-per-condition",
        type=int,
        default=10,
        help="Initial states per resistance level (10 yields 360 recorded pulls).",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run a minimal 3-trial smoke test.",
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
            states_per_level=args.states_per_condition,
            smoke=args.smoke,
        )
        return

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()] or [0]
    n_workers = max(1, int(args.num_workers))
    if args.smoke:
        shard_dir.mkdir(parents=True, exist_ok=True)
        for old in shard_dir.glob("smoke_shard_*.json"):
            old.unlink()
        n_workers = min(n_workers, 3)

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
                "--states-per-condition",
                str(args.states_per_condition),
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
