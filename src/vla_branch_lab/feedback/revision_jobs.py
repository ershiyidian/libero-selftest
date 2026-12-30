"""Actual implementations of GPU research jobs; no plan-as-execution paths."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import json
from .revision_models import environment, model, teachers


def _collect(cfg, suite, job):
    from .revision_collect import collect_case
    env = environment(cfg, suite)
    try:
        base, teacher = teachers(cfg, suite)
        return collect_case(env, base, teacher, cfg, suite, job["split"],
                            Path(job["source"]), Path(job["trajectory"]))
    finally:
        env.close()


def _evaluate(cfg, suite, job):
    from .revision_eval import EvalCase, run_single_eval_episode
    from .revision_runtime import completed_episode, publish_episode
    case = EvalCase(**job["case"])
    directory = Path(cfg.output_root) / "evaluations"
    spec = asdict(case)
    if completed_episode(directory, case.case_id, spec):
        return
    env = environment(cfg, suite)
    try:
        policy = model(cfg, suite, case.checkpoint_path)
        summary, arrays = run_single_eval_episode(env, policy, case)
        publish_episode(directory, case.case_id, summary, arrays, spec)
    finally:
        env.close()


def _fit(cfg, suite, job):
    from .revision_learning import fit
    from .revision_objectives import FitOptions
    from .revision_actions import ActionBankLoss
    root = Path(cfg.output_root)
    policy = model(cfg, suite, suite.checkpoints["ript"])
    bank_loss = None
    if job["objective"] in ("action_mmd", "action_response"):
        bank_loss = ActionBankLoss([root / "action_banks" / split / suite.name for split in ("train", "validation")])
    return fit(policy, job["train_cache"], job["validation_cache"],
               root / "fits" / f"{suite.name}_{job['name']}", suite=suite.name,
               objective=job["objective"], options=FitOptions(**job["options"]),
               bank_loss=bank_loss, family=job["family"])


def _numeric(cfg, suite, job):
    from .revision_batches import read_cases
    from .revision_diagnostics import numerical_probe
    cases = read_cases(job["cache"], suite.name)
    policy = model(cfg, suite, suite.checkpoints["ript"])
    return numerical_probe(policy, cases, Path(cfg.output_root) / "diagnostics" / f"numeric_{suite.name}.json",
                           optimizer_steps=job["updates"], batch_size=job["batch_size"])


def _actions(cfg, suite, job):
    from .revision_batches import read_cases
    from .revision_actions import build_action_banks
    base, teacher = teachers(cfg, suite)
    cases = read_cases(job["cache"], suite.name)
    return build_action_banks(base, teacher, cases,
        Path(cfg.output_root) / "action_banks" / job["split"] / suite.name,
        samples=job["samples"], seed=cfg.seed, bandwidth=job["bandwidth"])


def _interpolate(cfg, suite, job):
    from .revision_eval import resolve_policy_checkpoint
    from .revision_interpolation import match_interpolation, fixed_alpha_interpolation
    out_dir = Path(cfg.output_root) / "fits" / f"{suite.name}_{job['name']}"
    if job.get("fixed_alpha") is not None:
        src_a = model(cfg, suite, resolve_policy_checkpoint(suite, job["tt"], cfg.output_root))
        src_b = model(cfg, suite, resolve_policy_checkpoint(suite, job["bt"], cfg.output_root))
        return fixed_alpha_interpolation(src_a, src_b, out_dir, alpha=job["fixed_alpha"], name=job["name"])
    from .revision_batches import read_cases
    base = model(cfg, suite, suite.checkpoints["ript"])
    tt = model(cfg, suite, resolve_policy_checkpoint(suite, job["tt"], cfg.output_root))
    bt = model(cfg, suite, resolve_policy_checkpoint(suite, job["bt"], cfg.output_root))
    if any(p.execution_adapter is not None for p in (base, tt, bt)):
        raise ValueError("The conservative prior-interpolation control uses the unmodified deployment architecture")
    cases = read_cases(job["cache"], suite.name)
    return match_interpolation(base, tt, bt, cases, out_dir, alphas=job["alphas"])


def execute_job(cfg, job):
    suite = next(s for s in cfg.suites if s.name == job["suite"])
    functions = {"collect": _collect, "evaluate": _evaluate, "train": _fit,
                 "numeric": _numeric, "action-bank": _actions, "interpolate": _interpolate}
    if job["kind"] == "rollin":
        from .revision_data import collect_rollin
        return collect_rollin(cfg, suite, job)
    if job["kind"] == "fork-evaluate":
        from .revision_forks import evaluate_fork
        return evaluate_fork(cfg, suite, job)
    return functions[job["kind"]](cfg, suite, job)
