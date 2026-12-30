import argparse
import json
from pathlib import Path
from .config import load


def parser():
    p = argparse.ArgumentParser(description="Latency attribution, continuation, input separation, and deployment experiments")
    p.add_argument("--config", default="configs/latency/pilot.yaml")
    p.add_argument("--output-root")
    p.add_argument("--suite")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    a = sub.add_parser("analyze")
    a.add_argument("--roots", nargs="+", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--delays", nargs="+", type=int, default=[1, 2])
    a.add_argument("--limit", type=int)
    a.add_argument("--translation-scale", type=float, default=0.05)
    for name in ("sources", "replay-check", "cross", "inputs"):
        q = sub.add_parser(name)
        q.add_argument("--split", choices=["train", "validation", "eval"], default="eval")
        q.add_argument("--gpus", type=int, nargs="+", default=[0])
        if name in ("cross", "inputs"):
            q.add_argument("--receivers", nargs="+", default=["ript", "sft"])
        if name == "inputs":
            q.add_argument("--modes", nargs="+", choices=["B0", "B1", "B2", "B3"],
                           default=["B0", "B1", "B2", "B3"])
    q = sub.add_parser("prepare")
    q.add_argument("--split", choices=["train", "validation", "eval"], default="eval")
    q = sub.add_parser("evaluate")
    q.add_argument("--split", choices=["train", "validation", "eval"], default="eval")
    q.add_argument("--policies", nargs="+", default=["ript", "sft"])
    q.add_argument("--delays", type=int, nargs="+", default=[0, 2])
    q.add_argument("--gains", type=float, nargs="+", default=[1.0])
    q.add_argument("--protocol", choices=["fifo", "async_simulated", "async_wallclock"], default="fifo")
    q.add_argument("--interface", choices=["relative", "issued_goal", "forecast"], default="relative")
    q.add_argument("--forecaster")
    q.add_argument("--gpus", type=int, nargs="+", default=[0])
    q = sub.add_parser("goal-check")
    q.add_argument("--policy", default="ript")
    q.add_argument("--gpus", type=int, nargs="+", default=[0])
    q = sub.add_parser("report")
    q.add_argument("--split", choices=["train", "validation", "eval"], default="eval")
    q.add_argument("--bootstrap", type=int, default=2000)
    q = sub.add_parser("mix-prior")
    q.add_argument("--left", default="ript")
    q.add_argument("--right", default="sft")
    q.add_argument("--alpha", type=float, required=True)
    q.add_argument("--name", required=True)
    q.add_argument("--gpus", type=int, nargs="+", default=[0])
    q = sub.add_parser("offset-data")
    q.add_argument("--split", choices=["train", "validation"], required=True)
    q.add_argument("--teacher", default="sft")
    q.add_argument("--offsets", type=int, nargs="+", default=[0, 2])
    q.add_argument("--gpus", type=int, nargs="+", default=[0])
    q = sub.add_parser("offset-train")
    q.add_argument("--initial", default="ript")
    q.add_argument("--offset", type=int, required=True)
    q.add_argument("--updates", type=int, default=200)
    q.add_argument("--batch-size", type=int, default=8)
    q.add_argument("--learning-rate", type=float, default=1e-5)
    q.add_argument("--anchor", type=float, default=0.1)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--name", required=True)
    q.add_argument("--gpus", type=int, nargs="+", default=[0])
    q = sub.add_parser("forecast-fit")
    q.add_argument("--ridge", type=float, default=1.0)
    q = sub.add_parser("_worker")
    q.add_argument("--jobs", required=True)
    q.add_argument("--gpu", type=int, required=True)
    q.add_argument("--rank", type=int, required=True)
    q.add_argument("--world-size", type=int, required=True)
    return p


def main():
    args = parser().parse_args()
    if args.command == "_worker":
        from .jobs import worker
        worker(args.jobs, args.gpu, args.rank, args.world_size)
        return
    cfg = load(args.config, args.output_root, args.suite)
    from .jobs import build_jobs, launch, plan
    if args.command == "plan":
        result = plan(cfg)
        from ..io import atomic_json
        atomic_json(Path(cfg.output_root) / "plan.json", result)
    elif args.command == "analyze":
        from .analysis import analyze_existing
        result = analyze_existing(args.roots, args.output, args.delays, args.limit, args.translation_scale)
    elif args.command == "prepare":
        from .forks import prepare
        result = prepare(cfg, args.split)
    elif args.command == "report":
        from .report import generate_report
        result = generate_report(cfg, args.split, args.bootstrap)
    elif args.command == "forecast-fit":
        from .forecast import fit_forecasters
        result = fit_forecasters(cfg, args.ridge)
    else:
        result = launch(cfg, build_jobs(cfg, args), args.gpus, args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
