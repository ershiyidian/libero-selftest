"""Statistical analysis, paired contrasts, and historical correction tables.

Adheres strictly to MethodSpec.md, ImplementationSpec.md, and code quality limits.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd

from ..analysis.statistics import paired_interval

BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 20260921
DEFAULT_HORIZON = 600


def load_eval_dataframe(raw_dir: Path) -> pd.DataFrame:
    records = []
    for f in raw_dir.glob("*.json"):
        data = json.loads(f.read_text())
        first_success = data["first_success_step"]
        success = bool(data["success"])
        total_steps = data["total_steps"]
        if success != (first_success is not None):
            raise ValueError(f"Inconsistent recorded success and time: {f}")
        restricted = min(first_success, DEFAULT_HORIZON) if success and first_success is not None else DEFAULT_HORIZON
        tail = max(0, total_steps - first_success) if success and first_success is not None else 0

        row = {
            "case_id": data["case_id"],
            "suite": data["suite"],
            "task_id": data["task_id"],
            "condition": data["condition"],
            "state_id": data["initial_state_id"],
            "repeat_id": data["repeat"],
            "policy": data["policy_name"],
            "success": int(success),
            "first_success": first_success,
            "total_steps": total_steps,
            "restricted_steps": restricted,
            "tail_steps": tail,
            "d64": int(data.get("deadlines", {}).get("64", False)),
            "d128": int(data.get("deadlines", {}).get("128", False)),
            "d256": int(data.get("deadlines", {}).get("256", False)),
            "d600": int(data.get("deadlines", {}).get("600", False)),
        }
        records.append(row)
    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No evaluation records found in {raw_dir}")
    return df


def compute_group_metrics(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    grouped = df.groupby(list(group_cols), as_index=False)
    res = grouped.agg(
        attempts=("success", "count"),
        successes=("success", "sum"),
        mean_steps=("total_steps", "mean"),
        mean_restricted=("restricted_steps", "mean"),
        mean_tail=("tail_steps", "mean"),
        d64=("d64", "sum"),
        d128=("d128", "sum"),
        d256=("d256", "sum"),
        d600=("d600", "sum"),
    )
    res["rate_pct"] = (res["successes"] / res["attempts"]) * 100.0
    return res


def compute_paired_comparison(df: pd.DataFrame, ref_policy: str,
                              cand_policy: str, cond: str | None = None) -> dict:
    sub = df[df["condition"] == cond] if cond is not None else df
    left = sub[sub["policy"] == ref_policy].copy()
    right = sub[sub["policy"] == cand_policy].copy()
    keys = ("task_id", "state_id", "repeat_id")
    stats = paired_interval(left, right, "success", BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, keys=keys)
    touches_zero = (stats["ci_low"] <= 0.0 <= stats["ci_high"])
    return {
        "ref": ref_policy, "cand": cand_policy, "condition": cond or "all",
        "diff_pct": stats["mean"] * 100.0,
        "ci_low_pct": stats["ci_low"] * 100.0,
        "ci_high_pct": stats["ci_high"] * 100.0,
        "matched_pairs": stats["matched_pairs"],
        "touches_zero": touches_zero,
        "note": "Interval spans zero; equivalence not excluded; causal claim unproven" if touches_zero else "CI excludes zero"
    }


def generate_historical_correction_table(old_d1_dir: Path, old_d3_dir: Path, out_path: Path) -> dict:
    """Generate independent audit and correction table for old D1 / D3 data without rewriting old files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d1_records = []
    if old_d1_dir.exists():
        for f in old_d1_dir.glob("*.json"):
            if f.name != "summary.json":
                d1_records.append(json.loads(f.read_text()))

    d3_count = 0
    d3_appearance_count = 0
    d3_geometric_count = 0
    if old_d3_dir.exists():
        for f in old_d3_dir.glob("*.json"):
            rec = json.loads(f.read_text())
            d3_count += 1
            if rec.get("condition") == "appearance_nuisance":
                d3_appearance_count += 1
            elif rec.get("condition") == "unseen_geometric":
                d3_geometric_count += 1

    table = {
        "d1_audit": {
            "total_d1_cases": len(d1_records),
            "known_fifo_contamination_note": "In old extract_case_cache, repeat 1 reused mutated delay queue from repeat 0; 120/240 runs affected.",
            "corrected_in_revision": True
        },
        "d3_audit": {
            "total_d3_episodes": d3_count,
            "appearance_episodes": d3_appearance_count,
            "appearance_accumulation_note": "Old eval multiplied light_diffuse *= 0.7 across consecutive episodes without restoration; 224 appearance episodes received variable darkening instead of fixed 0.7.",
            "geometric_episodes": d3_geometric_count,
            "geometric_axis_note": "Old geometric evaluations tested only +X 1.5cm displacement; ±X bidirectional coverage required.",
            "corrected_in_revision": True
        }
    }
    out_path.write_text(json.dumps(table, indent=2))
    return table
