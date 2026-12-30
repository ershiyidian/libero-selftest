"""Research command composition. Plans are never published as completed runs."""
from __future__ import annotations
from dataclasses import asdict, fields
from pathlib import Path
import json
from ..io import atomic_json
from .revision_sources import discover_sources, case_identity
from .revision_runtime import launch


def _source_jobs(cfg, args):
    jobs = []
    for suite in cfg.suites:
        for source, trajectory in discover_sources(cfg, suite, args.split, source_root=args.source_root):
            jobs.append({"kind": args.command, "suite": suite.name, "split": args.split,
                "source": str(source.resolve()), "trajectory": str(trajectory.resolve()),
                "identity": case_identity(cfg, suite, args.split, source)})
    if args.command == "fork-evaluate":
        for job in jobs:
            job.update(policies=args.policies, coordinates=args.coordinates)
    return jobs


def _training_jobs(cfg, args):
    from .revision_objectives import FitOptions, OBJECTIVES
    if args.name and (len(args.objectives) != 1 or len(args.seeds) != 1):
        raise ValueError("An explicit training name identifies exactly one objective and optimization seed")
    unknown = set(args.objectives) - set(OBJECTIVES)
    if unknown:
        raise ValueError(f"Unknown training objectives: {sorted(unknown)}")
    options = {**asdict(FitOptions()), **cfg.training}
    for field in fields(FitOptions):
        if hasattr(args, field.name) and getattr(args, field.name) is not None:
            options[field.name] = getattr(args, field.name)
    FitOptions(**options)
    jobs = []
    for suite in cfg.suites:
        for objective in args.objectives:
            for seed in args.seeds:
                name = args.name or (objective if seed == 0 else f"{objective}_seed{seed:03d}")
                jobs.append({"kind": "train", "suite": suite.name, "name": name,
                    "family": args.family or (args.name if args.name else objective), "objective": objective,
                    "options": {**options, "optimizer_seed": seed},
                    "train_cache": args.train_cache or str(Path(cfg.output_root) / "cache_train"),
                    "validation_cache": args.validation_cache or str(Path(cfg.output_root) / "cache_validation")})
    return jobs


def _simple_jobs(cfg, args):
    jobs = []
    for suite in cfg.suites:
        job = {"kind": args.command, "suite": suite.name}
        if args.command == "numeric":
            job.update(cache=args.cache or str(Path(cfg.output_root) / "cache_train"),
                       updates=args.updates, batch_size=args.batch_size)
        elif args.command == "action-bank":
            job.update(cache=args.cache or str(Path(cfg.output_root) / f"cache_{args.split}"),
                       split=args.split, samples=args.samples, bandwidth=args.bandwidth)
        elif args.command == "interpolate":
            job.update(cache=args.cache or str(Path(cfg.output_root) / "cache_validation"),
                       tt=args.tt, bt=args.bt, name=args.name, alphas=args.alphas,
                       fixed_alpha=getattr(args, "fixed_alpha", None))
        jobs.append(job)
    return jobs


def _collect_manifest(cfg, jobs, split):
    from .revision_io import write_manifest
    cache = Path(cfg.output_root) / f"cache_{split}"
    records, not_applicable = [], []
    for job in jobs:
        identity = job["identity"]
        path = cache / "cases" / (identity + ".json")
        if path.exists():
            records.append(json.loads(path.read_text()))
        else:
            skipped = cache / "not_applicable" / (identity + ".json")
            not_applicable.append(json.loads(skipped.read_text()))
    write_manifest(cache, records)
    atomic_json(cache / "attempt_summary.json", {"planned_parent_attempts": len(jobs),
        "collected": len(records), "not_applicable": not_applicable})
    return {"collected_parent_cases": len(records), "not_applicable_parent_cases": len(not_applicable)}


def _cpu_command(cfg, args):
    root = Path(cfg.output_root)
    if args.command == "plan":
        from .revision_plan import write_plan_file
        return write_plan_file(cfg, root / "plan.json")
    if args.command == "diagnose":
        from .revision_batches import read_cases
        from .revision_diagnostics import diagnose_cases
        result = {}
        for suite in cfg.suites:
            cases = read_cases(args.cache or root / f"cache_{args.split}", suite.name)
            value = diagnose_cases(cases, root / "diagnostics" / f"five_point_{suite.name}_{args.split}.json")
            result[suite.name] = {"parents": value["case_count"]}
        return result
    if args.command == "report":
        from .revision_statistics import report
        return report(args.eval_dir or root / "evaluations" / "raw",
                      root / "reports" / (args.name or args.reference), horizon=cfg.horizon,
                      reference=args.reference, draws=args.draws,
                      policies=args.policies, conditions=args.conditions)
    if args.command == "merge":
        from .revision_data import merge_caches
        return merge_caches(args.inputs, args.output)
    if args.command == "export-code":
        from .revision_export import export_code
        return export_code(args.output)
    raise ValueError(f"Unknown CPU command: {args.command}")


def dispatch(cfg, args):
    if args.command in ("plan", "diagnose", "report", "merge", "export-code"):
        return _cpu_command(cfg, args)
    if args.command in ("collect", "fork-evaluate"):
        jobs = _source_jobs(cfg, args)
    elif args.command == "evaluate":
        from .revision_eval import build_eval_cases
        jobs = [{"kind": "evaluate", "suite": suite.name, "identity": case.case_id,
                 "case": asdict(case)} for suite in cfg.suites
                for case in build_eval_cases(cfg, suite, args.policies, args.conditions)]
    elif args.command == "train":
        jobs = _training_jobs(cfg, args)
    elif args.command == "rollin":
        from .revision_data import rollin_jobs
        jobs = rollin_jobs(cfg, args)
    else:
        jobs = _simple_jobs(cfg, args)
    if args.limit_cases is not None:
        if args.limit_cases < 1:
            raise ValueError("A development subset must contain at least one case")
        jobs = jobs[:args.limit_cases]
    execution = launch(cfg, jobs, args.gpus, args.command)
    result = {"executed_jobs": len(jobs), "execution_logs": str(execution)}
    if args.command == "collect":
        result.update(_collect_manifest(cfg, jobs, args.split))
    return result
