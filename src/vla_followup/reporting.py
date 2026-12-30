from collections import defaultdict
from pathlib import Path
import csv
import numpy as np
from scipy.stats import binomtest

from .io import read_json, write_json
from .records import load_records, outcome, summarize

_PAIRS = (
    ("GLOBAL06", "R0"), ("ISSUED", "R0"), ("ISSUED", "GLOBAL06"),
    ("ISSUED_ROT06", "ISSUED"), ("ISSUED_ROT06", "GLOBAL06"),
    ("XYZMID_ROT06", "XYZMID"), ("XYZMID_ROT06", "GLOBAL06"),
    ("XYZMID_ROT06", "ISSUED"),
)


def evidence(root: Path) -> tuple[dict, list[dict], dict]:
    definition = read_json(root / "definition.json")
    expected = {j["case_id"] for j in definition["jobs"]}
    records = {r["case_id"]: r for r in load_records(root / "runs/raw")}
    reuse = root / "reuse.json"
    if reuse.exists():
        for item in read_json(reuse)["records"]:
            row = read_json(Path(item["raw"]))
            if row["case_id"] != item["case_id"]:
                raise ValueError("Reused file identity does not match registry")
            if row["case_id"] in records:
                raise ValueError("Both new and reused results exist for the same case")
            row["_raw_path"] = item["raw"]
            records[row["case_id"]] = row
    unexpected = sorted(set(records) - expected)
    if unexpected:
        raise ValueError(f"Output contains unplanned cases: {unexpected[:3]}")
    missing = sorted(expected - set(records))
    return definition, list(records.values()), {
        "expected": len(expected), "completed": len(records),
        "missing": missing, "complete": not missing,
        "reused": len(read_json(reuse)["records"]) if reuse.exists() else 0,
        "state_coverage": definition.get("initial_state_coverage",
                                         definition.get("coverage", [])),
    }


def _cells(rows: list[dict]) -> dict:
    cells = defaultdict(dict)
    for row in rows:
        aliases = row.get("control_aliases", [row["condition_name"]])
        for alias in aliases:
            key = (row["suite"], row["task_id"], row["policy_name"],
                   alias, row["delay_steps"])
            initial = row["initial_state_id"]
            if initial in cells[key]:
                raise ValueError("Duplicate results in single-run-per-state plan")
            cells[key][initial] = row
    return cells


def _interval(values: np.ndarray, *, seed: int = 20261003) -> list[float]:
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(values), size=(10000, len(values)))
    return np.quantile(values[sampled].mean(axis=1), [.025, .975]).tolist()


def _time(row: dict, deadline: int) -> int:
    first = row["first_success_step"]
    return deadline if first is None else min(first, deadline)


def paired(left: dict, right: dict, deadline: int) -> dict:
    common = sorted(set(left) & set(right))
    if not common:
        return {"status": "no_shared_initial_states", "n": 0}
    for initial in common:
        a, b = left[initial], right[initial]
        if a["policy_seed"] != b["policy_seed"]:
            raise ValueError("Policy random seeds differ across paired comparison")
        if a.get("environment_seed") != b.get("environment_seed"):
            raise ValueError("Environment random seeds differ across paired comparison")
    success = np.array([[outcome(left[i], deadline), outcome(right[i], deadline)]
                        for i in common], dtype=float)
    delta = success[:, 0] - success[:, 1]
    left_only = int((delta == 1).sum())
    right_only = int((delta == -1).sum())
    differences = np.array([_time(left[i], deadline) - _time(right[i], deadline)
                            for i in common], dtype=float)
    both = success.all(axis=1)
    pvalue = float(binomtest(left_only, left_only + right_only).pvalue) if left_only + right_only else 1.0
    return {
        "status": "paired", "n": len(common), "deadline": deadline,
        "left_successes": int(success[:, 0].sum()), "right_successes": int(success[:, 1].sum()),
        "left_only": left_only, "right_only": right_only,
        "difference_pp": 100 * float(delta.mean()),
        "ci95_pp": [100 * v for v in _interval(delta)],
        "exact_p": pvalue,
        "restricted_mean_difference_steps": float(differences.mean()),
        "both_successful_n": int(both.sum()),
        "both_successful_mean_difference_steps": float(differences[both].mean()) if both.any() else None,
        "unpaired_left": len(set(left) - set(right)), "unpaired_right": len(set(right) - set(left)),
    }


def contrasts(cells: dict, deadlines: list[int]) -> list[dict]:
    groups = sorted({(s, t, p, d) for s, t, p, _, d in cells})
    result = []
    for suite, task, policy, delay in groups:
        for left, right in _PAIRS:
            a = cells.get((suite, task, policy, left, delay), {})
            b = cells.get((suite, task, policy, right, delay), {})
            if not a or not b:
                continue
            for deadline in deadlines:
                result.append({
                    "suite": suite, "task_id": task, "policy": policy,
                    "delay": delay, "left": left, "right": right,
                    **paired(a, b, deadline),
                })
    return result


def checkpoint_contrasts(cells: dict, deadlines: list[int]) -> list[dict]:
    result = []
    for key, actual in sorted(cells.items()):
        suite, task, policy, control, delay = key
        if policy == "sft":
            continue
        parent = cells.get((suite, task, "sft", control, delay), {})
        if not parent:
            continue
        for deadline in deadlines:
            row = {"suite": suite, "task_id": task, "policy": policy, "control": control,
                   "delay": delay, **paired(actual, parent, deadline)}
            native_a = cells.get((suite, task, policy, control, 0), {})
            native_b = cells.get((suite, task, "sft", control, 0), {})
            common = sorted(set(actual) & set(parent) & set(native_a) & set(native_b))
            if delay and common:
                values = np.array([
                    outcome(native_a[i], deadline) - outcome(actual[i], deadline)
                    - outcome(native_b[i], deadline) + outcome(parent[i], deadline)
                    for i in common], dtype=float)
                row["extra_delay_loss_pp"] = 100 * float(values.mean())
                row["extra_delay_loss_ci95_pp"] = [100 * v for v in _interval(values)]
                row["four_cell_n"] = len(common)
            result.append(row)
    return result


def bridge_contrasts(cells: dict, deadlines: list[int]) -> list[dict]:
    result = []
    for (suite, task, policy, control, delay), actual in sorted(cells.items()):
        if not policy.startswith("d0_") or control != "R0":
            continue
        for reference in ("mix050", "mix075", "ript"):
            compared = cells.get((suite, task, reference, control, delay), {})
            if not compared:
                continue
            for deadline in deadlines:
                result.append({"suite": suite, "task_id": task, "policy": policy,
                               "reference_policy": reference, "control": control,
                               "delay": delay, **paired(actual, compared, deadline)})
    return result


def _holm(rows: list[dict]) -> None:
    families = defaultdict(list)
    for index, row in enumerate(rows):
        if row["deadline"] == 600 and row["delay"] in (2, 4):
            families[(row["suite"], row["left"], row["right"])].append(index)
    for indices in families.values():
        ordered = sorted(indices, key=lambda i: rows[i]["exact_p"])
        previous = 0.0
        for rank, index in enumerate(ordered):
            previous = max(previous, min(1.0, (len(ordered) - rank) * rows[index]["exact_p"]))
            rows[index]["holm_p"] = previous
            rows[index]["holm_family_size"] = len(ordered)


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def macro_cells(cells: dict, definition: dict, deadlines: list[int]) -> list[dict]:
    expected = defaultdict(set)
    tasks = definition["config"].get("tasks", []) if definition["config"].get("followup_stage") else [
        job["task"] for job in definition["jobs"]]
    for task in tasks:
        expected[task["suite"]].add(task["task_id"])
    grouped = defaultdict(dict)
    for (suite, task, policy, control, delay), records in cells.items():
        grouped[suite, policy, control, delay][task] = records
    result = []
    for (suite, policy, control, delay), groups in sorted(grouped.items()):
        for deadline in deadlines:
            rates, times = [], []
            for records in groups.values():
                if any(r["horizon"] < deadline for r in records.values()):
                    raise ValueError("Macro-average horizon exceeds actual execution limit")
                rates.append(np.mean([outcome(r, deadline) for r in records.values()]))
                times.append(np.mean([_time(r, deadline) for r in records.values()]))
            result.append({
                "suite": suite, "policy": policy, "control": control, "delay": delay,
                "deadline": deadline, "available_tasks": sorted(groups),
                "missing_tasks": sorted(expected[suite] - set(groups)),
                "task_macro_success_rate": float(np.mean(rates)),
                "task_macro_restricted_mean_steps": float(np.mean(times)),
                "scope": "Tasks are equally weighted within the fixed suite; incomplete suites report observed subsets only.",
            })
    return result


def build(root: Path, output: Path, deadlines: list[int]) -> dict:
    definition, rows, coverage = evidence(root)
    output.mkdir(parents=True, exist_ok=True)
    cells = _cells(rows)
    comparisons = contrasts(cells, deadlines)
    _holm(comparisons)
    training = checkpoint_contrasts(cells, deadlines)
    bridge = bridge_contrasts(cells, deadlines)
    tables = summarize(rows, deadlines)
    macros = macro_cells(cells, definition, deadlines)
    curves = []
    for key, group in sorted(cells.items()):
        horizon = min(r["horizon"] for r in group.values())
        for step in sorted(set(range(0, horizon + 1, 10)) | {horizon}):
            curves.append(dict(zip(("suite", "task_id", "policy", "control", "delay"), key),
                               step=step, n=len(group),
                               successes=sum(outcome(r, step) for r in group.values())))
    result = {
        "coverage": coverage, "cells": tables, "paired": comparisons, "macro": macros,
        "checkpoint_comparisons": training, "bridge_comparisons": bridge,
        "stage": definition["config"].get("followup_stage"),
        "statistics": "Paired by initial state; bootstraps initial states for fixed models (excluding training-seed variance). Holm correction is applied at 600 steps for d2/d4; other horizons are sensitivity analyses.",
    }
    write_json(output / "summary.json", result)
    _csv(output / "cells.csv", tables)
    _csv(output / "macro.csv", macros)
    _csv(output / "paired.csv", comparisons)
    _csv(output / "checkpoints.csv", training)
    _csv(output / "bridge.csv", bridge)
    _csv(output / "completion_curves.csv", curves)
    return {"output": str(output), "expected": coverage["expected"],
            "completed": coverage["completed"], "missing_count": len(coverage["missing"]),
            "complete": coverage["complete"], "reused": coverage["reused"],
            "paired_comparisons": len(comparisons)}
