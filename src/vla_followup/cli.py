from pathlib import Path
import argparse
import json

from .io import read_json, read_yaml, write_json


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Utilities for VLA checkpoint evaluation and execution combinations")
    commands = p.add_subparsers(dest="command", required=True)
    p0 = commands.add_parser("p0")
    p0.add_argument("--project", type=Path, required=True)
    p0.add_argument("--output", type=Path, required=True)
    decide = commands.add_parser("resolve-delays")
    decide.add_argument("--project", type=Path, default=Path.cwd())
    decide.add_argument("--output", type=Path, required=True)
    branch = commands.add_parser("checkpoint-study")
    branch.add_argument("--project", type=Path, default=Path.cwd())
    branch.add_argument("--config", type=Path, default=Path("configs/latency_followup/study.yaml"))
    branch.add_argument("--decisions", type=Path, required=True)
    branch.add_argument("--branch", choices=["curve", "bridge"], required=True)
    branch.add_argument("--output", type=Path, required=True)
    branch.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    branch.add_argument("--workers", type=int, default=4)
    branch.add_argument("--execute", action="store_true")
    gamma = commands.add_parser("gamma")
    gamma.add_argument("--input", type=Path, required=True)
    gamma.add_argument("--output", type=Path, required=True)

    composed = commands.add_parser("training-config")
    composed.add_argument("--config", type=Path, required=True)
    composed.add_argument("--output", type=Path, required=True)

    native = commands.add_parser("native-log")
    native.add_argument("--log", type=Path, required=True)
    native.add_argument("--output", type=Path, required=True)

    ckpt = commands.add_parser("checkpoints")
    ckpt.add_argument("--root", type=Path, required=True)
    ckpt.add_argument("--updates", nargs="+", type=int, required=True)
    ckpt.add_argument("--output", type=Path, required=True)

    pools = commands.add_parser("state-overlap")
    pools.add_argument("--train-hdf5", type=Path, required=True)
    pools.add_argument("--eval-tensor", type=Path, required=True)
    pools.add_argument("--atol", type=float, default=0.0)
    pools.add_argument("--output", type=Path, required=True)

    for name in ("plan", "cells", "estimate"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "cells":
            command.add_argument("--stage", required=True,
                                 choices=("A_pair", "A_confirm", "OFT_confirm"))
            command.add_argument("--selection", type=Path)
        if name == "estimate":
            command.add_argument("--measurements", type=Path, required=True)

    selection = commands.add_parser("select")
    selection.add_argument("--raw", type=Path, required=True)
    selection.add_argument("--config", type=Path, required=True)
    selection.add_argument("--output", type=Path, required=True)
    selection.add_argument("--deadline", type=int, default=600)

    report = commands.add_parser("report")
    report.add_argument("--raw", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--deadlines", type=int, nargs="+", default=[220, 300, 600])

    stage_report = commands.add_parser("stage-report")
    stage_report.add_argument("--root", type=Path, required=True)
    stage_report.add_argument("--output", type=Path, required=True)
    stage_report.add_argument("--deadlines", type=int, nargs="+", default=[128, 220, 300, 600])

    delay = commands.add_parser("delay")
    delay.add_argument("--raw", type=Path, required=True)
    delay.add_argument("--task", type=int, required=True)
    delay.add_argument("--output", type=Path, required=True)

    raw = commands.add_parser("check-raw")
    raw.add_argument("--raw", type=Path, required=True)
    raw.add_argument("--trajectory", type=Path, required=True)
    raw.add_argument("--output", type=Path, required=True)

    run = commands.add_parser("run-checkpoints")
    run.add_argument("--project", type=Path, required=True)
    run.add_argument("--source-config", default="configs/latency_causal/quest.yaml")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--updates", type=int, nargs="+", default=[])
    run.add_argument("--public-roles", nargs="+", choices=["sft", "ript", "mix050", "mix075"], default=[])
    run.add_argument("--tasks", type=int, nargs="+", default=[0, 2])
    run.add_argument("--first-state", type=int, default=32)
    run.add_argument("--states", type=int, default=64)
    run.add_argument("--delays", type=int, nargs="+", required=True)
    run.add_argument("--controls", nargs="+", default=["R0"])
    run.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--execute", action="store_true")

    for name in ("states", "run-stage"):
        stage = commands.add_parser(name)
        stage.add_argument("--project", type=Path, default=Path.cwd())
        stage.add_argument("--config", type=Path, default=Path("configs/latency_followup/study.yaml"))
        stage.add_argument("--stage", choices=("A_pair", "A_confirm", "OFT_confirm"), required=True)
        stage.add_argument("--selection", type=Path)
        stage.add_argument("--output-root", type=Path)
        stage.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
        stage.add_argument("--workers", type=int)
        stage.add_argument("--execute", action="store_true")

    monitor = commands.add_parser("supervise")
    monitor.add_argument("--output", type=Path, required=True)
    monitor.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    monitor.add_argument("--wall-seconds", type=float)
    monitor.add_argument("--config", type=Path, default=Path("configs/latency_followup/study.yaml"))
    monitor.add_argument("argv", nargs=argparse.REMAINDER)
    return p


def _dispatch(args) -> object:
    if args.command == "resolve-delays":
        from .checkpoint_study import resolve_delays
        return resolve_delays(args.project, args.output)
    if args.command == "checkpoint-study":
        from .checkpoint_study import run
        return run(args)
    if args.command in ("states", "run-stage"):
        from .study import command
        return command(args)
    if args.command == "p0":
        from .p0 import collect
        return collect(args.project, args.output)
    if args.command == "gamma":
        from .gamma import analyze, cells_from_verified
        from .paired import marginal_logit_sensitivity
        data = read_json(args.input)
        return {"gamma": analyze(cells_from_verified(data)),
                "rotation": marginal_logit_sensitivity(data["rotation_counts_600_steps"])}
    if args.command == "training-config":
        from .config_review import review
        return review(args.config)
    if args.command == "native-log":
        from .native_log import extract
        return extract(args.log)
    if args.command == "checkpoints":
        from .checkpoints import select
        return select(args.root, args.updates)
    if args.command == "state-overlap":
        from .state_pools import load_demo_starts, load_eval_starts, compare
        names, train = load_demo_starts(args.train_hdf5)
        result = compare(train, load_eval_starts(args.eval_tensor), atol=args.atol)
        return {"training_demo_names": names, **result}
    if args.command in ("plan", "cells", "estimate"):
        from .planning import overall, build_cells, estimate
        cfg = read_yaml(args.config)
        if args.command == "cells":
            if args.stage == "A_confirm":
                if args.selection is None:
                    raise ValueError("Confirmation plan requires selection.json produced by screening")
                selected = read_json(args.selection)
                if selected["status"] not in ("eligible", "no_candidate"):
                    raise ValueError("Invalid screening result status")
                cfg["candidate"] = selected["candidate"]
            return {"stage": args.stage, "cells": build_cells(cfg, args.stage)}
        if args.command == "estimate":
            return estimate(cfg, read_json(args.measurements))
        return overall(cfg)
    if args.command == "select":
        from .selection import choose
        from .records import load_records
        rows = load_records(args.raw)
        definition = read_json(args.raw.parent.parent / "definition.json")
        expected = {j["case_id"] for j in definition["jobs"]}
        actual = {r["case_id"] for r in rows}
        if actual != expected:
            raise ValueError(f"Screening incomplete: missing {len(expected-actual)}, unexpected {len(actual-expected)}")
        expected_groups = {(t["suite"], t["task_id"], role)
                           for t in definition["config"]["tasks"] for role in ("sft", "ript")}
        actual_groups = {(r["suite"], r["task_id"], r["policy_name"]) for r in rows}
        if expected_groups != actual_groups:
            raise ValueError("A task or model has no valid screening states; cannot select candidates on a reduced task set")
        rules = read_yaml(args.config)["selection"]
        if rules != definition["config"]["followup_selection_rules"]:
            raise ValueError("Screening rule differs from the pre-registered rule")
        result = choose(rows, rules, deadline=args.deadline)
        result.update(source_definition=str((args.raw.parent.parent / "definition.json").resolve()),
                      source_config=definition["config"], selection_rules=rules)
        return result
    if args.command == "stage-report":
        from .reporting import build
        return build(args.root, args.output, args.deadlines)
    if args.command in ("report", "delay", "check-raw"):
        from .records import load_records, summarize, choose_delay, check_raw_pair
        if args.command == "check-raw":
            return check_raw_pair(args.raw, args.trajectory)
        rows = load_records(args.raw)
        if args.command == "delay":
            return choose_delay(rows, args.task)
        return {"records": len(rows), "cells": summarize(rows, args.deadlines)}
    if args.command == "run-checkpoints":
        from .legacy_run import plan_existing, execute
        cfg, jobs = plan_existing(
            args.project.resolve(), args.source_config, args.output.resolve(),
            updates=args.updates, public_roles=args.public_roles, tasks=args.tasks, first_state=args.first_state,
            state_count=args.states, delays=args.delays, controls=args.controls,
        )
        if args.execute:
            return execute(args.project.resolve(), cfg, jobs,
                           gpus=args.gpus, workers=args.workers)
        return {"planned_jobs": len(jobs), "executed": False,
                "integration_status": "uses_original_project_execution"}
    if args.command == "supervise":
        from .memory import Limits
        from .supervise import run
        command = args.argv[1:] if args.argv and args.argv[0] == "--" else args.argv
        resource = read_yaml(args.config)["resources"]
        limits = Limits(task_limit_mib=resource["task_memory_limit_mib"],
                        stop_mib=resource["stop_threshold_mib"],
                        device_reserve_mib=resource["device_reserve_mib"])
        return {"returncode": run(command, gpus=args.gpus, output=args.output,
                                  limits=limits, wall_seconds=args.wall_seconds,
                                  interval=resource["poll_seconds"])}
    raise ValueError(args.command)


def main() -> None:
    args = parser().parse_args()
    result = _dispatch(args)
    if args.command not in ("run-checkpoints", "supervise", "p0", "states", "run-stage", "stage-report", "checkpoint-study"):
        write_json(args.output, result)
    elif args.command == "run-checkpoints":
        write_json(args.output / "followup_command_result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
