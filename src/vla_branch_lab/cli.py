"""Single command-line surface; CUDA-dependent imports stay inside commands."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import json


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="vbl", description="QueST branch and physical-robustness experiments")
    commands = root.add_subparsers(dest="command", required=True)
    def configured(name, help):
        command = commands.add_parser(name, help=help)
        command.add_argument("--config", required=True, help="Experiment YAML path")
        return command
    assets = configured("assets", "Download official weights and cache CLIP task embeddings")
    assets.add_argument("--weights-only", action="store_true")
    configured("tasks", "List selected tasks, descriptions and initial-state counts")
    replay_command = configured("replay", "Render a stored action trajectory without invoking a model")
    replay_command.add_argument("--episode", required=True)
    replay_command.add_argument("--gpu", type=int, default=0)
    replay_command.add_argument("--output", required=True)
    replay_command.add_argument("--record-events", action="store_true")
    replay_command.add_argument("--extra-steps", type=int, default=0)
    plan = configured("plan", "Write a deterministic episode plan without loading a model")
    run = configured("run", "Launch independent evaluation workers")
    run.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    worker = configured("worker", "Internal single-GPU evaluation worker")
    worker.add_argument("--gpu", type=int, required=True)
    worker.add_argument("--rank", type=int, required=True)
    worker.add_argument("--world-size", type=int, required=True)
    doctor = configured("doctor", "Run real-model and real-simulator integration diagnostics")
    doctor.add_argument("--gpu", type=int, default=0)
    probe = configured("probe", "Measure paired first-skill distributions and choose candidate token IDs")
    probe.add_argument("--gpu", type=int, default=0)
    probe.add_argument("--output", required=True)
    probe.add_argument("--count", type=int, default=2)
    probe.add_argument("--pool-size", type=int, default=20)
    probe.add_argument("--min-early-probability", type=float, default=.005)
    analyze = configured("analyze", "Produce clustered estimates, tables and figures")
    analyze.add_argument("--allow-partial", action="store_true")
    train = configured("train", "Run prior-only online RL on one GPU")
    train.add_argument("--gpu", type=int, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--resume", action="store_true")
    evaluation = configured("training-eval-config", "Create an evaluation YAML for a finished local training run")
    evaluation.add_argument("--training-dir", required=True)
    evaluation.add_argument("--output", required=True)
    tr = commands.add_parser("training-report", help="Summarize all independent local training runs")
    tr.add_argument("--root", required=True)
    tr.add_argument("--output")
    rr = commands.add_parser("replicate-report", help="Summarize paired effects across independent training seeds")
    rr.add_argument("--root", required=True)
    budget = configured("budget", "Estimate study time from measured pilot episodes")
    budget.add_argument("--pilot-csv", required=True)
    budget.add_argument("--gpus", type=int, default=4)
    budget.add_argument("--factor", type=float, default=1.5)
    for name, help_text in (("contrast", "Explicit paired linear contrasts across runs"),
                            ("seed-state", "Crossed training-seed and initial-state uncertainty")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--spec", required=True)
    for name in ("panel-capture", "panel-score", "decoder-probe"):
        command = configured(name, "Fixed observations and decoder dependency diagnostics")
        command.add_argument("--gpu", type=int, default=0)
        command.add_argument("--output", required=True)
        if name != "panel-capture":
            command.add_argument("--panel", required=True)
        if name == "decoder-probe":
            command.add_argument("--repeats", type=int, default=4)
            command.add_argument("--positions", type=int, nargs="+", default=[0, 3, 7])
    check = configured("update-check", "Bounded real-reward prior-update diagnostic")
    check.add_argument("--gpu", type=int, default=0)
    check.add_argument("--output", required=True)
    check.add_argument("--max-groups", type=int, default=4)
    local = configured("local-configs", "Generate local extension and fixed-panel configs")
    local.add_argument("--training-root", default="outputs/local_training")
    local.add_argument("--output", default="configs/generated_v2")
    events = commands.add_parser("event-report", help="Summarize recorded object/contact proxies")
    events.add_argument("--run", required=True)
    events.add_argument("--output", required=True)
    course = commands.add_parser("course-report", help="Generate data-derived course tables and figures")
    course.add_argument("--runs", nargs="+", required=True)
    course.add_argument("--output", required=True)
    course.add_argument("--bootstrap", type=int, default=10000)
    compatible = commands.add_parser("compare-runs", help="Compare old and replacement-code trajectories")
    compatible.add_argument("--reference", required=True)
    compatible.add_argument("--current", required=True)
    compatible.add_argument("--output", required=True)
    monitor = commands.add_parser("monitor", help="Continuously monitor whole GPU boards")
    monitor.add_argument("--output", required=True)
    monitor.add_argument("--gpus", nargs="+", type=int, default=[0,1,2,3])
    monitor.add_argument("--seconds", type=float, default=3600)
    monitor.add_argument("--interval", type=float, default=2)
    many = configured("train-many", "Supervise one independent training run per GPU")
    many.add_argument("--gpus",type=int,nargs="+",default=[0,1,2,3])
    many.add_argument("--seeds",type=int,nargs="+",default=[0,1,2,3])
    many.add_argument("--resume",action="store_true")
    from .branching.cli import register
    register(commands)
    from .continuity.cli import register as register_continuity
    register_continuity(commands)
    from .continuity.v8_cli import register as register_v8
    register_v8(commands)
    from .continuity.v9_cli import register as register_v9
    register_v9(commands)
    return root


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    if args.command in {"run", "train", "train-many", "monitor", "fork-prepare", "fork-run", "fork-worker", "fork-expand", "fork-enrich", "repair-run", "repair-worker", "advisor", "switch-run", "switch-worker", "recovery-run", "recovery-worker", "recovery-fit", "burst-run", "burst-worker"}:
        import signal
        def terminate(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, terminate)
    from .continuity.v9_cli import dispatch as dispatch_v9
    if dispatch_v9(args):
        return
    from .continuity.v8_cli import dispatch as dispatch_v8
    if dispatch_v8(args):
        return
    from .continuity.cli import dispatch as dispatch_continuity
    if dispatch_continuity(args):
        return
    from .branching.cli import dispatch
    if dispatch(args):
        return
    from .config import load_config
    if args.command == "assets":
        from .assets import fetch_checkpoints, prepare_language
        cfg = load_config(args.config)
        fetch_checkpoints(cfg)
        if not args.weights_only:
            prepare_language(cfg)
    elif args.command == "tasks":
        from .assets import benchmark
        cfg = load_config(args.config)
        source = benchmark(cfg)
        rows = [{"task_id": i, "name": source.get_task(i).name,
                 "language": source.get_task(i).language,
                 "initial_states": len(source.get_task_init_states(i)),
                 "bddl": source.get_task_bddl_file_path(i)} for i in cfg.task_ids]
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    elif args.command == "replay":
        from .replay import replay
        replay(args.config, args.episode, args.gpu, args.output, args.record_events, args.extra_steps)
    elif args.command == "plan":
        from .plan import prepare_run
        cfg = load_config(args.config)
        jobs = prepare_run(cfg)
        print(json.dumps({"episodes": len(jobs), "output_dir": cfg.output_dir,
                          "sampling": asdict(cfg.sampling), "tasks": cfg.task_ids,
                          "states": cfg.state_ids}, indent=2))
    elif args.command == "run":
        from .runtime import launch
        launch(args.config, args.gpus)
    elif args.command == "worker":
        from .runtime import worker
        worker(args.config, args.rank, args.world_size, args.gpu)
    elif args.command == "doctor":
        from .doctor import doctor
        doctor(args.config, args.gpu)
    elif args.command == "probe":
        from .probe import probe
        probe(args.config, args.output, args.gpu, args.count, args.pool_size, args.min_early_probability)
    elif args.command == "analyze":
        from .analysis.report import summarize
        summarize(args.config, args.allow_partial)
    elif args.command == "train-many":
        from .runtime import launch_training
        launch_training(args.config,args.gpus,args.seeds,args.resume)
    elif args.command == "train":
        from .runtime import select_gpu
        select_gpu(args.gpu)
        from .training.trainer import train
        from .monitor import GPUMonitor
        cfg = load_config(args.config)
        with GPUMonitor(Path(cfg.output_dir) / f"seed_{args.seed:03d}" / "telemetry",
                        [args.gpu], cfg.monitor_interval_seconds):
            train(args.config, args.gpu, args.seed, args.resume)
    elif args.command == "training-eval-config":
        from .training.trainer import make_evaluation_config
        make_evaluation_config(args.config, args.training_dir, args.output)
    elif args.command == "training-report":
        from .analysis.training_report import training_report
        training_report(args.root, args.output)
    elif args.command == "replicate-report":
        from .analysis.replicates import replicate_report
        replicate_report(args.root)
    elif args.command == "contrast":
        from .analysis.contrasts import contrast_report
        contrast_report(args.spec)
    elif args.command == "seed-state":
        from .analysis.crossed import crossed_report
        crossed_report(args.spec)
    elif args.command == "panel-capture":
        from .panel import capture_panel
        capture_panel(args.config, args.output, args.gpu)
    elif args.command == "panel-score":
        from .panel import score_panel
        score_panel(args.config, args.panel, args.output, args.gpu)
    elif args.command == "decoder-probe":
        from .panel import decoder_probe
        decoder_probe(args.config, args.panel, args.output, args.gpu, args.repeats, tuple(args.positions))
    elif args.command == "update-check":
        from .runtime import select_gpu
        select_gpu(args.gpu)
        from .training.update_check import update_check
        update_check(args.config,args.output,args.gpu,args.max_groups)
    elif args.command == "local-configs":
        from .local_configs import local_configs
        local_configs(args.config,args.training_root,args.output)
    elif args.command == "event-report":
        from .analysis.events import event_report
        event_report(args.run,args.output)
    elif args.command == "course-report":
        from .analysis.course import course_report
        course_report(args.runs,args.output,args.bootstrap)
    elif args.command == "compare-runs":
        from .compatibility import compare_runs
        compare_runs(args.reference,args.current,args.output)
    elif args.command == "monitor":
        import time
        from .monitor import GPUMonitor
        if not __import__("math").isfinite(args.seconds) or args.seconds <= 0:
            raise ValueError("Monitoring duration must be positive")
        with GPUMonitor(Path(args.output),args.gpus,args.interval):
            time.sleep(args.seconds)
    elif args.command == "budget":
        import pandas as pd
        from .plan import make_plan
        if args.gpus < 1 or args.factor < 1:
            raise ValueError("GPU count must be positive and time factor at least one")
        cfg = load_config(args.config)
        frame = pd.read_csv(args.pilot_csv)
        if frame.empty:
            raise ValueError("Pilot table is empty")
        n = len(make_plan(cfg))
        cost = float((frame.wall_seconds + frame.reset_seconds).mean())
        print(json.dumps({"episodes": n, "pilot_mean_episode_plus_reset_seconds": cost,
                          "ideal_parallel_hours": n * cost / args.gpus / 3600,
                          "planning_hours_with_factor": n * cost / args.gpus / 3600 * args.factor,
                          "factor": args.factor,
                          "note": "Estimate only. Pilot and study must use the same horizon and GPU concurrency."}, indent=2))


if __name__ == "__main__":
    main()
