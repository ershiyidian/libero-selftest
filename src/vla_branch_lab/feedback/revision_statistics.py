"""Paired task/state bootstrap retaining all conditions and sampling repeats."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from ..io import atomic_json, write_csv
from .revision_summary import generate_machine_summary

PAIR_KEYS = ["suite", "task_id", "state_id", "parent_id", "protocol", "condition", "repeat_id"]


def read_evaluations(directory, *, horizon: int) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(directory).glob("*.json")):
        if path.name in ("summary.json", "report.json"):
            continue
        data = json.loads(path.read_text())
        if "first_success_step" not in data or "success" not in data:
            raise ValueError(f"Expected an actual episode result, not an unlabelled metadata record: {path}")
        first, success = data["first_success_step"], data["success"]
        limit = data.get("horizon", horizon)
        if success != (first is not None) or (first is not None and not 0 <= first <= limit):
            raise ValueError(f"Inconsistent first-success record: {path}")
        protocol = data["protocol"]
        parent_id = data["parent_id"] if protocol == "shared_source_fork" else f"s{data['initial_state_id']}"
        row = {"case_id": data["case_id"], "suite": data["suite"], "task_id": data["task_id"],
            "state_id": data["initial_state_id"], "parent_id": parent_id, "protocol": protocol,
            "condition": data["condition"], "repeat_id": data["repeat"],
            "policy": data["policy_family"], "model_id": data["policy_name"],
            "training_seed": data["training_seed"], "success": int(success),
            "intervention_success": int(bool(data.get("intervention_success", False))),
            "first_success_step": first,
            "restricted_steps": limit if first is None else first, "total_steps": data["total_steps"],
            "tail_steps": 0 if first is None else max(0, data["total_steps"] - first)}
        row.update({f"d{d}": int(first is not None and first <= d) for d in (64, 128, 256, 600)})
        rows.append(row)
    if not rows:
        raise ValueError(f"No episode records in {directory}")
    frame = pd.DataFrame(rows)
    if frame.duplicated(PAIR_KEYS + ["policy", "training_seed"]).any():
        raise ValueError("Duplicate physical evaluation identities")
    return frame


def group_metrics(frame):
    return frame.groupby(["suite", "task_id", "condition", "policy"], as_index=False).agg(
        attempts=("success", "count"), successes=("success", "sum"), success_rate=("success", "mean"),
        intervention_successes=("intervention_success", "sum"),
        restricted_first_success_steps=("restricted_steps", "mean"), physical_steps=("total_steps", "mean"),
        observed_tail_steps=("tail_steps", "mean"), d64=("d64", "mean"), d128=("d128", "mean"),
        d256=("d256", "mean"), d600=("d600", "mean"))


def _matched_tables(frame, reference, candidate, metric):
    left, right = [frame[frame["policy"] == method] for method in (reference, candidate)]
    if left.empty or right.empty:
        raise ValueError("Both requested policies must have evaluation records")
    tables = []
    for key, left_task in left.groupby(["suite", "task_id"], sort=True):
        right_task = right[(right["suite"] == key[0]) & (right["task_id"] == key[1])]
        left_keys = set(map(tuple, left_task[PAIR_KEYS].to_numpy()))
        if left_keys != set(map(tuple, right_task[PAIR_KEYS].to_numpy())):
            raise ValueError(f"Unmatched evaluation panel for task {key}")
        for part in (left_task, right_task):
            for _, seed_rows in part.groupby("training_seed"):
                if set(map(tuple, seed_rows[PAIR_KEYS].to_numpy())) != left_keys:
                    raise ValueError(f"Incomplete training-seed panel for task {key}")
        matrices = [part.groupby(["training_seed", "state_id"])[metric].mean().unstack("state_id")
                    for part in (left_task, right_task)]
        if not matrices[0].columns.equals(matrices[1].columns):
            raise ValueError(f"State clusters differ for task {key}")
        tables.append((key, matrices[0], matrices[1], len(left_keys)))
    if set(zip(right.suite, right.task_id)) != set(zip(left.suite, left.task_id)):
        raise ValueError("Policies were evaluated on different tasks")
    return tables


def paired_effect(frame, reference, candidate, *, condition=None, metric="success", draws=4000, seed=20260922):
    if condition is not None:
        frame = frame[frame["condition"] == condition]
    tables = _matched_tables(frame, reference, candidate, metric)
    rng, samples, points, seed_samples = np.random.default_rng(seed), np.zeros(draws), [], {}
    for (suite, task), left, right, _ in tables:
        states = rng.integers(len(left.columns), size=(draws, len(left.columns)))
        values = []
        for method, table in ((reference, left), (candidate, right)):
            identity = (suite, tuple(table.index))
            if identity not in seed_samples:
                seed_samples[identity] = rng.integers(len(table), size=(draws, len(table)))
            runs, array = seed_samples[identity], table.to_numpy()
            values.append(array[runs[:, :, None], states[:, None, :]].mean(axis=(1, 2)))
        samples += (values[1] - values[0]) / len(tables)
        points.append(float(right.to_numpy().mean() - left.to_numpy().mean()))
    low, high = np.quantile(samples, [.025, .975])
    return {"reference": reference, "candidate": candidate, "metric": metric,
        "condition": "all_requested_conditions" if condition is None else condition,
        "difference": float(np.mean(points)), "ci_low": float(low), "ci_high": float(high),
        "state_clusters": sum(len(left.columns) for _, left, _, _ in tables),
        "paired_episode_keys": sum(count for _, _, _, count in tables), "fixed_tasks": len(tables),
        "bootstrap_draws": draws,
        "estimator": "equal task weight; states and matched training seeds resampled; conditions/repeats kept together"}


def both_ends(frame):
    """Compute both-ends success and directional mean for minus/plus pairs."""
    results = []
    pairs = [("x_minus", "x_plus"), ("native_x_minus", "native_x_plus"),
             ("fork_minus", "fork_plus")]
    for minus, plus in pairs:
        selected = frame[frame["condition"].isin((minus, plus))]
        if selected.empty:
            continue
        index = ["suite", "task_id", "state_id", "parent_id", "protocol", "repeat_id", "policy", "training_seed"]
        idx_cols = index
        pivot = selected.pivot_table(index=idx_cols, columns="condition", values="success", aggfunc="first").reindex(columns=[minus, plus])
        if minus in pivot.columns and plus in pivot.columns:
            complete = pivot[[minus, plus]].notna().all(axis=1)
            both = (pivot[minus].eq(1) & pivot[plus].eq(1)).astype(float).where(complete, np.nan)
            df_both = both.rename("both_end_success").reset_index()
            df_both["complete_pair"] = complete.values
            df_both["pair_type"] = f"{minus}_{plus}"
            df_both["directional_mean"] = 0.5 * (pivot[minus] + pivot[plus]).values
            results.append(df_both)
    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True)


def report(directory, output, *, horizon=600, reference="ript", draws=4000,
           policies=None, conditions=None):
    frame = read_evaluations(directory, horizon=horizon)
    for column, requested in (("policy", policies), ("condition", conditions)):
        if requested is not None:
            missing = set(requested) - set(frame[column])
            if missing:
                raise ValueError(f"Requested {column} values have no episodes: {sorted(missing)}")
            frame = frame[frame[column].isin(requested)]
    if draws < 1 or frame.empty:
        raise ValueError("The requested report needs episodes and positive bootstrap draws")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    not_app = list(Path(directory).glob("not_applicable/*.json")) + list(Path(directory).parent.glob("not_applicable/*.json"))
    atomic_json(output / "coverage.json", {
        "completed_episode_count": len(frame), "not_applicable_records": [json.loads(p.read_text()) for p in not_app],
        "per_policy": frame.groupby(["protocol", "suite", "policy", "training_seed"]).size().reset_index(name="episodes").to_dict("records"),
        "inference_requires_complete_matched_panels": True})
    metrics, comparisons = group_metrics(frame), []
    for candidate in sorted(set(frame["policy"]) - {reference}):
        for condition in [None, *sorted(frame["condition"].unique())]:
            for metric in ("success", "restricted_steps"):
                comparisons.append(paired_effect(frame, reference, candidate, condition=condition,
                                                   metric=metric, draws=draws))
    write_csv(output / "by_task_condition.csv", metrics.to_dict("records"))
    write_csv(output / "direct_effects.csv", comparisons)
    generate_machine_summary(frame, output)
    ends = both_ends(frame)
    if not ends.empty:
        write_csv(output / "both_ends.csv", ends.to_dict("records"))
    not_app = list(Path(directory).glob("not_applicable/*.json")) + list(Path(directory).parent.glob("not_applicable/*.json"))
    atomic_json(output / "report.json", {
        "episode_count": len(frame), "not_applicable_count": len(not_app),
        "requested_policies": policies, "requested_conditions": conditions,
        "metrics": metrics.to_dict("records"), "direct_effects": comparisons,
        "interpretation": "No automatic significance, equivalence, mechanism or speed claims."})
    return {"episode_count": len(frame), "not_applicable_count": len(not_app),
            "slice_count": len(metrics), "comparisons": len(comparisons)}
