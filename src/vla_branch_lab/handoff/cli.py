"""CLI wiring, reusing the existing subprocess supervisor and physical runners."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import json
import sys
import time
from ..io import atomic_json
from ..processes import run_processes
from .spec import HandoffConfig, ALL_BRANCHES, load_handoff_config, revision_settings
from . import workflow


def parser():
    p = argparse.ArgumentParser(description="Matched-budget supervision after a short expert correction")
    p.add_argument("--config", default="configs/handoff/pilot.yaml")
    p.add_argument("--output-root")
    p.add_argument("--suite")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    source = sub.add_parser("sources")
    source.add_argument("--split", choices=("train", "validation", "test"), required=True)
    source.add_argument("--gpus", nargs="+", type=int, default=[0])
    for command in ("manifest", "collect", "query-check"):
        c = sub.add_parser(command)
        c.add_argument("--split", choices=("train", "validation"), required=True)
        c.add_argument("--manifest")
        c.add_argument("--gpus", nargs="+", type=int, default=[0])
        if command == "manifest":
            c.add_argument("--output", required=True)
    view = sub.add_parser("views")
    view.add_argument("--split", choices=("train", "validation"), required=True)
    view.add_argument("--allow-shortfall", action="store_true")
    train = sub.add_parser("train")
    train.add_argument("--branches", nargs="+", choices=ALL_BRANCHES, default=list(ALL_BRANCHES))
    train.add_argument("--seeds", type=int, nargs="+", default=[0])
    train.add_argument("--updates", type=int, default=200)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=1e-5)
    train.add_argument("--lambda-anchor", type=float, default=.1)
    train.add_argument("--gpus", nargs="+", type=int, default=[0])
    train.add_argument("--allow-shortfall", action="store_true",
                       help="Use all actual labels as unmatched fixed-attempt exploration")
    for command in ("evaluate", "recipients"):
        c = sub.add_parser(command)
        c.add_argument("--policies", nargs="+", default=["ript", "sft", "short", *["handoff_" + b for b in ALL_BRANCHES]])
        c.add_argument("--gpus", nargs="+", type=int, default=[0])
        if command == "evaluate":
            from ..feedback.revision_config import EVAL_CONDITIONS
            c.add_argument("--conditions", nargs="+", choices=EVAL_CONDITIONS, default=["native"])
        else:
            c.add_argument("--split", choices=("train", "validation"), default="validation")
            c.add_argument("--modes", nargs="+", choices=("handoff", "direct"), default=["handoff", "direct"])
    r = sub.add_parser("report")
    r.add_argument("--kind", choices=("normal", "recipients", "collection"), default="normal")
    r.add_argument("--split", choices=("train", "validation"), default="validation")
    r.add_argument("--reference", default="ript")
    r.add_argument("--draws", type=int, default=2000)
    r.add_argument("--policies", nargs="+", help="Method families in the complete comparison panel")
    r.add_argument("--conditions", nargs="+", help="Explicit common conditions")
    mix = sub.add_parser("mix-prior")
    mix.add_argument("--left", default="ript")
    mix.add_argument("--right", default="sft")
    mix.add_argument("--alpha", type=float, required=True)
    mix.add_argument("--name", required=True)
    mix.add_argument("--gpus", nargs="+", type=int, default=[0])
    summary = sub.add_parser("summary-r2")
    summary.add_argument("--raw-dir", default="outputs/feedback_revision/study_r1/evaluations/raw")
    summary.add_argument("--output", required=True)
    export = sub.add_parser("export-code")
    export.add_argument("--output", required=True)
    worker = sub.add_parser("_worker")
    worker.add_argument("--jobs", required=True)
    worker.add_argument("--gpu", type=int, required=True)
    worker.add_argument("--rank", type=int, required=True)
    worker.add_argument("--world-size", type=int, required=True)
    return p


def launch(cfg, jobs, gpus, operation):
    if not jobs or not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Jobs and distinct physical GPU IDs are required")
    directory = Path(cfg.output_root) / "execution" / f"{operation}_{time.time_ns()}"
    path = directory / "jobs.json"
    atomic_json(path, {"config": asdict(cfg), "jobs": jobs})
    count = min(len(jobs), len(gpus))
    commands = [([sys.executable, "scripts/handoff.py", "_worker", "--jobs", str(path),
                  "--gpu", str(gpu), "--rank", str(rank), "--world-size", str(count)],
                 directory / f"worker_{rank}.log") for rank, gpu in enumerate(gpus[:count])]
    run_processes(commands)
    return directory


def worker(args):
    from ..runtime import select_gpu
    select_gpu(args.gpu)
    payload = json.loads(Path(args.jobs).read_text())
    values = payload["config"]
    for key in ("suites", "train_states", "val_states", "eval_states"):
        values[key] = tuple(values[key])
    cfg = HandoffConfig(**values)
    revision = revision_settings(cfg)
    from ..runtime import configure_torch
    from ..feedback.revision_models import environment, experiment_config
    from .jobs import execute_job, PolicyPool
    configure_torch(experiment_config(revision, revision.suites[0]), cfg.seed)
    suite_map, pools, environments = {s.name: s for s in revision.suites}, {}, {}
    try:
        for job in payload["jobs"][args.rank::args.world_size]:
            suite = suite_map[job["suite"]]
            if suite.name not in pools:
                pools[suite.name] = PolicyPool(revision, cfg, suite)
            if job["kind"] not in ("train", "mix-prior") and suite.name not in environments:
                environments[suite.name] = environment(revision, suite)
            execute_job(cfg, revision, suite, environments.get(suite.name), pools[suite.name], job)
            print(json.dumps({"completed": job["kind"], "identity": job["identity"]}), flush=True)
    finally:
        for env in environments.values():
            env.close()


def gpu_jobs(cfg, revision, args):
    command, jobs = args.command, []
    if command == "sources":
        return workflow.source_jobs(cfg, revision, args.split)
    if command in ("collect", "query-check"):
        parents = workflow.parent_manifest(cfg, revision, args.split, args.manifest)
        if command == "collect":
            plan_path = Path(cfg.output_root) / "collection" / args.split / "plan.json"
            cohort = [asdict(p) for p in parents]
            if plan_path.exists() and json.loads(plan_path.read_text()) != cohort:
                raise ValueError("The collection cohort already exists; use a new output root for changed events")
            if not plan_path.exists():
                atomic_json(plan_path, cohort)
        return [{"kind": command, "identity": p.source_id, "suite": p.suite,
                 "parent": asdict(p)} for p in parents]
    for suite in revision.suites:
        if command == "train":
            for seed in args.seeds:
                for branch in args.branches:
                    name = "handoff_" + branch + (f"_seed{seed:03d}" if seed else "")
                    jobs.append({"kind": command, "identity": suite.name + "_" + name,
                        "suite": suite.name, "name": name, "branch": branch, "seed": seed,
                        "updates": args.updates, "batch_size": args.batch_size,
                        "learning_rate": args.learning_rate, "lambda_anchor": args.lambda_anchor})
        elif command == "evaluate":
            from ..feedback.revision_eval import build_eval_cases
            from .jobs import checkpoint
            for case in build_eval_cases(revision, suite, args.policies, args.conditions):
                case = replace(case, checkpoint_path=checkpoint(cfg, suite, case.policy_name))
                jobs.append({"kind": command, "suite": suite.name, "identity": case.case_id, "case": asdict(case)})
        elif command == "recipients":
            from .io import read_case
            for path in sorted((Path(cfg.output_root) / "collection" / args.split / "cases").glob("*.json")):
                if read_case(path).parent.suite != suite.name:
                    continue
                for mode in args.modes:
                    for policy in args.policies:
                        jobs.append({"kind": command, "suite": suite.name, "record": str(path.resolve()),
                            "mode": mode, "policy": policy, "identity": f"{path.stem}_{mode}_{policy}"})
        elif command == "mix-prior":
            if Path(args.name).name != args.name:
                raise ValueError("Model name must be a simple identifier")
            jobs.append({"kind": command, "suite": suite.name, "identity": suite.name + "_" + args.name,
                         "left": args.left, "right": args.right, "alpha": args.alpha, "name": args.name})
    return jobs


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "_worker":
        return worker(args)
    cfg = load_handoff_config(args.config)
    if args.output_root:
        cfg = replace(cfg, output_root=args.output_root)
    if args.suite:
        cfg = replace(cfg, suites=(args.suite,))
    if args.command == "train" and args.allow_shortfall:
        cfg = replace(cfg, require_matched_quota=False)
    revision = revision_settings(cfg)
    if args.command == "plan":
        result = workflow.plan(cfg, revision)
    elif args.command == "manifest":
        result = [asdict(p) for p in workflow.parent_manifest(cfg, revision, args.split, args.manifest)]
        atomic_json(Path(args.output), result)
    elif args.command == "views":
        result = workflow.build_views(cfg, args.split, allow_shortfall=args.allow_shortfall)
    elif args.command == "report":
        result = (workflow.collection_report(cfg, args.split)[1] if args.kind == "collection" else
                  workflow.result_report(cfg, args.kind, args.reference, args.draws,
                                         args.split, args.policies, args.conditions))
    elif args.command == "summary-r2":
        from ..feedback.revision_summary import recompute_r2_summary
        result = recompute_r2_summary(args.raw_dir, args.output)
    elif args.command == "export-code":
        from ..feedback.revision_export import export_code
        result = export_code(args.output)
    else:
        jobs = gpu_jobs(cfg, revision, args)
        directory = launch(cfg, jobs, args.gpus, args.command)
        result = {"completed_jobs": len(jobs), "execution": str(directory)}
        if args.command == "collect":
            _, coverage = workflow.collection_report(cfg, args.split)
            result.update(collected=coverage["collected"], not_applicable=len(coverage["not_applicable"]))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
