"""Count explicit attempts and maximum interaction budgets from the experiment."""
from pathlib import Path
from ..io import atomic_json
from .revision_sources import discover_sources


def compute_plan_summary(cfg):
    suites, total = [], {"parent_attempts": 0, "teacher_suffix_attempts": 0, "evaluation_attempts": 0}
    for suite in cfg.suites:
        train = len(discover_sources(cfg, suite, "train"))
        val = len(discover_sources(cfg, suite, "validation"))
        parents, suffixes = train + val, (train + val) * 3 * cfg.teacher_suffix_repeats
        evaluations = len(cfg.eval_states) * cfg.repeats * len(cfg.eval_policies) * len(cfg.eval_conditions)
        rows = {"suite": suite.name, "training_parent_attempts": train, "validation_parent_attempts": val,
            "five_point_observations": parents * 5, "teacher_native_chunk_queries": parents * 5,
            "teacher_prefix_score_calls": parents * 5, "teacher_prefix_paths_scored": parents * 10,
            "teacher_appearance_forward_calls": parents,
            "teacher_appearance_prefix_paths_scored": parents * 2,
            "teacher_suffix_attempts": suffixes,
            "teacher_suffix_maximum_steps": suffixes * (cfg.horizon - cfg.cut_step - cfg.pause_steps),
            "replay_steps": (parents * 5 + suffixes) * cfg.cut_step,
            "intervention_settle_steps": (parents * 5 + suffixes) * cfg.pause_steps,
            "evaluation_attempts": evaluations}
        suites.append(rows)
        total["parent_attempts"] += parents
        total["teacher_suffix_attempts"] += suffixes
        total["evaluation_attempts"] += evaluations
    return {"suites": suites, "total": total,
        "interpretation": "Upper bounds before inapplicable sources/early success; original source acquisition is a reused cost, not free data.",
        "execution": "plan_only"}


def write_plan_file(cfg, output):
    result = compute_plan_summary(cfg)
    atomic_json(Path(output), result)
    return result
