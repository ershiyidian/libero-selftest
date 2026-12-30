#!/usr/bin/env python3
"""SmolVLA-450M evaluation under time-varying inference latency schedules.

Reproduces Appendix Table 6 from:
"When to Revisit a Decision: Feedback and Revision in Action-Chunked Manipulation".

Compares two estimates of inference delay across 120 paired rollouts per schedule
spanning all four LIBERO suites (Spatial, Object, Goal, LIBERO-10):
  - Previous: uses the duration of the preceding inference call.
  - Measured (d_hat_t): measures the duration of the incoming prediction at arrival.

Latency schedules:
  - step_100_to_300: mid-episode step increase from 100 ms (d=2) to 300 ms (d=6).
  - burst_100_350:   burst schedule sampling 100 ms (p=0.7) and 350 ms (p=0.3).

Both controllers use a 4.5 mm wrist displacement threshold and preserve more than
half of the execution period after prefix removal.
"""
from __future__ import annotations

import argparse
import json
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
DEFAULT_REGIMES = ("step_100_to_300", "burst_100_350")
DEFAULT_METHODS = (
    "previous_delay",
    "measured_delay",
    "raw",
    "prefix",
    "rtc_guided",
)


def send_msg(proc: subprocess.Popen, obj) -> None:
    """Serialize and send a length-prefixed pickle payload to the env worker."""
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
    """Receive a length-prefixed pickle payload from the env worker."""
    assert proc.stdout is not None
    hdr = _read_exact(proc.stdout, 4)
    if not hdr or len(hdr) < 4:
        return None
    (n,) = struct.unpack("!I", hdr)
    payload = _read_exact(proc.stdout, n)
    return pickle.loads(payload) if payload is not None else None


def build_jobs(
    states_per_task: int,
    regimes: tuple[str, ...],
    methods: tuple[str, ...],
    smoke: bool,
) -> list[tuple]:
    """Enumerate (suite, regime, method, task_id, states_per_task, horizon) jobs."""
    if smoke:
        return [
            ("libero_spatial", regimes[0], methods[0], 0, 1, 220),
            ("libero_spatial", regimes[0], methods[-1], 0, 1, 220),
        ]
    jobs = []
    for method in methods:
        for regime in regimes:
            for suite in ALL_SUITES:
                horizon = 330 if suite != "libero_10" else 450
                for tid in range(10):
                    jobs.append((suite, regime, method, tid, states_per_task, horizon))
    return jobs


def run_shard(args: argparse.Namespace) -> None:
    """Execute one evaluation shard against a dedicated simulation worker subprocess."""
    root = args.root.resolve()
    model_dir = args.model_dir.resolve()
    shards_dir = args.output.resolve().parent / f"{args.output.stem}_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    if args.worker_script is None:
        raise ValueError(
            "An environment worker script must be supplied via --worker-script to execute closed-loop LIBERO rollouts."
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["HF_HOME"] = str(root / "cache" / "hf_home")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file
    from smolvla_infer_utils import SmolVLAInferenceRunner

    all_jobs = build_jobs(args.states_per_task, tuple(args.regimes), tuple(args.methods), args.smoke)
    my_jobs = [j for idx, j in enumerate(all_jobs) if idx % args.num_shards == args.worker_shard]
    out_path = shards_dir / ("smoke_shard.json" if args.smoke else f"shard_{args.worker_shard:02d}.json")

    rows: list[dict] = []
    done_keys: set[tuple] = set()
    if not args.smoke and out_path.exists():
        try:
            raw_rows = json.loads(out_path.read_text())
            grouped: dict[tuple, list[dict]] = {}
            for r in raw_rows:
                grouped.setdefault((r["suite"], r["regime"], r["method"], r["task_id"]), []).append(r)
            for key, items in grouped.items():
                if len(items) >= args.states_per_task:
                    done_keys.add(key)
                    rows.extend(items[: args.states_per_task])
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
        for suite, regime, method, tid, spt, horizon in my_jobs:
            if (suite, regime, method, tid) in done_keys:
                continue
            infer_mode = "rtc_guided" if method == "rtc_guided" else "standard"
            for sid in range(spt):
                send_msg(env_proc, ("init_latency_schedule", suite, tid, sid, regime, method, horizon))
                resp = recv_msg(env_proc)
                if resp is None or resp[0] != "obs_latency":
                    raise RuntimeError(f"Worker init failed: {resp}")
                _, c1, c2, s8, lang, is_done, step, d_est, lo_idx = resp
                tok_out = tok(
                    [lang + "\n"],
                    max_length=pol.config.tokenizer_max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
                lt = tok_out["input_ids"].to(dev)
                lm = tok_out["attention_mask"].to(dev, dtype=torch.bool)
                ok_ep = is_done
                meta: dict = {}
                prev_norm = None
                infer_lats: list[float] = []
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
                    if prev_norm is not None and lo_idx < prev_norm.shape[1] - 2:
                        lo_slice = prev_norm[:, lo_idx:]
                    out = runner.infer(
                        batch,
                        method=infer_mode,
                        prev_leftover_norm=lo_slice,
                        inference_delay=int(d_est),
                        exec_horizon=args.exec_horizon,
                    )
                    prev_norm = out["chunk_full_norm"]
                    infer_lats.append(out["infer_ms"])
                    send_msg(env_proc, ("step_latency_schedule", out["chunk"].tolist()))
                    resp = recv_msg(env_proc)
                    if resp is None:
                        raise RuntimeError("Worker terminated unexpectedly")
                    if resp[0] == "done":
                        _, ok_ep, step, meta = resp
                        is_done = True
                    else:
                        _, c1, c2, s8, _, is_done, step, d_est, lo_idx = resp
                rows.append(
                    {
                        "suite": suite,
                        "regime": regime,
                        "method": method,
                        "task_id": tid,
                        "state_id": sid,
                        "success": int(ok_ep),
                        "steps": int(step),
                        "infer_ms_mean": round(float(np.mean(infer_lats)), 2) if infer_lats else 0.0,
                        **meta,
                    }
                )
            out_path.write_text(json.dumps(rows, indent=2))
    finally:
        try:
            send_msg(env_proc, ("close",))
        except Exception:
            pass
        env_proc.wait(timeout=10)


def summarize(rows: list[dict], elapsed_s: float) -> dict:
    """Aggregate rollout records by latency schedule and delay-estimation rule."""
    by_cell: dict[str, list[dict]] = {}
    for r in rows:
        key = f"{r['regime']}__{r['method']}"
        by_cell.setdefault(key, []).append(r)

    summary = {}
    for key, rs in sorted(by_cell.items()):
        by_suite = {}
        for suite in ALL_SUITES:
            sr = [x["success"] for x in rs if x["suite"] == suite]
            if sr:
                by_suite[suite] = round(100.0 * sum(sr) / len(sr), 1)
        summary[key] = {
            "n": len(rs),
            "overall_pct": round(100.0 * sum(x["success"] for x in rs) / max(1, len(rs)), 1),
            "by_suite": by_suite,
            "infer_ms_mean": round(float(np.mean([x["infer_ms_mean"] for x in rs])), 2),
        }
    return {"n_rollouts": len(rows), "elapsed_s": round(elapsed_s, 1), "summary": summary}


def parse_args() -> argparse.Namespace:
    default_root = Path(os.environ.get("LIBERO_SELFTEST_ROOT", str(Path(__file__).resolve().parents[2])))
    ap = argparse.ArgumentParser(
        description=(
            "Evaluate SmolVLA-450M under time-varying inference latency schedules "
            "(step increase 100->300 ms and burst {100, 350} ms) comparing previous vs "
            "measured delay estimation across the four LIBERO suites (Appendix Table 6)."
        )
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Repository root containing src/ and cache/ (env: LIBERO_SELFTEST_ROOT).",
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
        default=default_root / "outputs" / "delayed_execution" / "time_varying_latency.json",
        help="Path for the aggregated JSON summary.",
    )
    ap.add_argument(
        "--regimes",
        nargs="+",
        default=list(DEFAULT_REGIMES),
        choices=list(DEFAULT_REGIMES),
        help="Time-varying latency schedules to evaluate.",
    )
    ap.add_argument(
        "--methods",
        nargs="+",
        default=list(DEFAULT_METHODS),
        choices=list(DEFAULT_METHODS),
        help="Delay-handling controllers to evaluate.",
    )
    ap.add_argument(
        "--exec-horizon",
        type=int,
        default=9,
        help="Execution period passed to the inference runner.",
    )
    ap.add_argument(
        "--states-per-task",
        type=int,
        default=3,
        help="Number of initial states per task (3 x 40 tasks = 120 paired rollouts).",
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
        help="Number of evaluation shards per GPU.",
    )
    ap.add_argument("--worker-shard", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--num-shards", type=int, default=16, help=argparse.SUPPRESS)
    ap.add_argument("--gpu-id", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--smoke", action="store_true", help="Run a minimal smoke evaluation.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    if args.worker_shard >= 0:
        run_shard(args)
        return

    output_path = args.output.resolve()
    shards_dir = output_path.parent / f"{output_path.stem}_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    total_shards = 1 if args.smoke else len(gpu_ids) * max(1, args.workers_per_gpu)

    procs = []
    for s_idx in range(total_shards):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--root",
            str(args.root),
            "--model-dir",
            str(args.model_dir),
            "--worker-python",
            args.worker_python,
            "--output",
            str(output_path),
            "--exec-horizon",
            str(args.exec_horizon),
            "--states-per-task",
            str(1 if args.smoke else args.states_per_task),
            "--worker-shard",
            str(s_idx),
            "--num-shards",
            str(total_shards),
            "--gpu-id",
            str(gpu_ids[s_idx % len(gpu_ids)]),
            "--regimes",
            *args.regimes,
            "--methods",
            *args.methods,
        ]
        if args.worker_script is not None:
            cmd.extend(["--worker-script", str(args.worker_script)])
        if args.smoke:
            cmd.append("--smoke")
        procs.append(subprocess.Popen(cmd))

    rcs = [p.wait() for p in procs]
    if not all(rc == 0 for rc in rcs):
        raise RuntimeError(f"One or more evaluation shards failed: {rcs}")

    files = [shards_dir / "smoke_shard.json"] if args.smoke else [shards_dir / f"shard_{i:02d}.json" for i in range(total_shards)]
    rows = [r for f in files if f.exists() for r in json.loads(f.read_text())]
    summary = summarize(rows, time.time() - t0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
