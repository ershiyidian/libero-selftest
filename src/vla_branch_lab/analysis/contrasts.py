"""Explicit cross-run paired contrasts. Episode filenames are never pairing keys."""
from __future__ import annotations
from pathlib import Path
import json
from itertools import product
import numpy as np
import pandas as pd
import yaml
from ..io import atomic_json, read_json, write_csv
from ..records import episode_records, normalized_settings
from .statistics import clustered_interval

KEYS = ["task_id", "state_id", "repeat_id", "environment_seed", "policy_seed"]
PROTOCOL = ["suite", "checkpoint_suite", "horizon", "settle_steps", "control_hz", "image_size",
            "sampling", "executed_actions_per_chunk"]


def load_spec(path):
    path = Path(path).expanduser().resolve()
    value = yaml.safe_load(path.read_text(encoding="utf8"))
    if not isinstance(value, dict):
        raise ValueError("Analysis specification must be a mapping")
    root = (path.parent / value.get("project_root", ".")).resolve()
    value["project_root"] = str(root)
    value["output_dir"] = str((root / value["output_dir"]).resolve())
    return value


def load_cell(spec, cell):
    root = Path(spec["project_root"])
    run = (root / cell["run"]).resolve()
    settings = normalized_settings(read_json(run / "experiment.json"))
    rows = episode_records(run, cell.get("where", {}))
    for key in ("task_ids", "state_ids", "repeat_ids"):
        if key in spec:
            column = {"task_ids": "task_id", "state_ids": "state_id", "repeat_ids": "repeat_id"}[key]
            rows = [row for row in rows if row[column] in spec[key]]
    frame = pd.DataFrame(rows)
    if frame.empty or frame.duplicated(KEYS).any():
        raise ValueError(f"Cell must contain exactly one record per physical/sampling key: {cell}")
    declared = ("task_ids", "state_ids", "repeat_ids")
    if all(field in spec for field in declared):
        expected = set(product(*(spec[field] for field in declared)))
        observed = set(frame[["task_id", "state_id", "repeat_id"]].itertuples(index=False, name=None))
        if observed != expected:
            raise ValueError("A selected cell does not contain the complete declared task/state/repeat panel")
    if frame.checkpoint.nunique() != 1 or frame.condition.nunique() != 1 or frame.intervention.nunique() != 1:
        raise ValueError("Each cell must select exactly one checkpoint, condition and intervention")
    return frame, settings


def align_cells(spec, cells):
    frames, settings = {}, {}
    allowed = set(spec.get("allow_protocol_differences", []))
    if allowed - {"executed_actions_per_chunk", "sampling"}:
        raise ValueError("Only sampling and execution-window protocol differences can be explicitly enabled")
    for name, cell in cells.items():
        frames[name], settings[name] = load_cell(spec, cell)
    names = list(frames)
    if not names:
        raise ValueError("At least one comparison cell is required")
    reference = frames[names[0]].set_index(KEYS).sort_index()
    common = reference.index
    settings0 = settings[names[0]]
    for name in names:
        for field in PROTOCOL:
            if field not in allowed and settings[name].get(field) != settings0.get(field):
                raise ValueError(f"Unintended protocol change in {field}: {name}")
        frame = frames[name].set_index(KEYS).sort_index()
        if not frame.index.equals(common):
            missing = len(common.difference(frame.index))
            extra = len(frame.index.difference(common))
            raise ValueError(f"Incomplete pairing for {name}: missing={missing}, extra={extra}; specify common states/repeats explicitly")
        frames[name] = frame
    # Identically named checkpoints must refer to the same explicitly recorded path.
    seen = {}
    for name, frame in frames.items():
        cp = frame.iloc[0]["checkpoint"]
        path = next(c["path"] for c in settings[name]["checkpoints"] if c["name"] == cp)
        identity = cells[name].get("model_identity", cp)
        if identity in seen and path != seen[identity]:
            raise ValueError(f"Checkpoint alias {cp} refers to different source files; assign distinct model names")
        seen[identity] = path
    evidence = {"matched_keys": len(common), "cells": {}, "initial_arrays_compared": 0,
                "maximum_initial_state_difference": 0., "maximum_camera_difference": 0}
    require_arrays = spec.get("require_initial_arrays", True)
    if type(require_arrays) is not bool:
        raise ValueError("require_initial_arrays must be boolean")
    for name, frame in frames.items():
        evidence["cells"][name] = {"run": cells[name]["run"], "where": cells[name].get("where", {}), "count": len(frame),
            "physical_condition": next(c for c in settings[name]["conditions"] if c["name"] == frame.iloc[0]["condition"]),
            "execution_window": settings[name]["executed_actions_per_chunk"],
            "sampling": settings[name]["sampling"],
            "checkpoint_path": next(c["path"] for c in settings[name]["checkpoints"] if c["name"] == frame.iloc[0]["checkpoint"])}
    if require_arrays:
        for key in common:
            initial = None
            for name in names:
                row = frames[name].loc[key]
                path = Path(row.source_run) / "trajectories" / f"{row.source_episode_id}.npz"
                with np.load(path, allow_pickle=False) as trace:
                    values = {k: trace[k].copy() for k in ("initial_state", "initial_agentview", "initial_wristview")}
                if initial is None:
                    initial = values
                    continue
                if any(initial[k].shape != values[k].shape for k in initial):
                    raise ValueError("Paired initial arrays have different shapes")
                error = float(np.max(np.abs(values["initial_state"] - initial["initial_state"])))
                pixel = max(int(np.max(np.abs(values[k].astype(int)-initial[k].astype(int))))
                            for k in ("initial_agentview", "initial_wristview"))
                if not np.isfinite(error) or error > 1e-6 or pixel > 2:
                    raise ValueError(f"Paired initial observations differ for {name}, {key}: {error}, {pixel}")
                evidence["initial_arrays_compared"] += 1
                evidence["maximum_initial_state_difference"] = max(evidence["maximum_initial_state_difference"], error)
                evidence["maximum_camera_difference"] = max(evidence["maximum_camera_difference"], pixel)
    evidence["initial_verification"] = "arrays_and_protocol" if require_arrays else "protocol_and_recorded_seeds_only"
    return frames, evidence


def contrast_report(spec_path: str):
    spec = load_spec(spec_path)
    output = Path(spec["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    rows, state_rows, evidence_rows = [], [], []
    for contrast in spec["contrasts"]:
        coefficients = contrast["coefficients"]
        if not coefficients or not np.isfinite(list(coefficients.values())).all() or not np.isclose(sum(coefficients.values()), 0):
            raise ValueError("A difference contrast requires finite coefficients summing to zero")
        cells = {name: spec["cells"][name] for name in coefficients}
        frames, evidence = align_cells(spec, cells)
        metric = contrast.get("metric", "success")
        values = sum(float(weight) * frames[name][metric].astype(float) for name, weight in coefficients.items())
        table = values.rename("effect").reset_index()
        common = {"contrast": contrast["name"], "metric": metric,
                  "coefficients": json.dumps(coefficients, sort_keys=True)}
        for task, subset in [("all", table), *list(table.groupby("task_id", sort=True))]:
            rows.append({**common, "task": task, **clustered_interval(subset, "effect",
                        spec.get("bootstrap_samples", 10000), spec.get("seed", 917))})
        for (task, state), subset in table.groupby(["task_id", "state_id"], sort=True):
            state_rows.append({**common, "task_id": task, "state_id": state,
                               "effect": float(subset.effect.mean()), "matched_repeats": len(subset)})
        evidence_rows.append({"contrast": contrast["name"], **evidence})
    write_csv(output / "contrasts.csv", rows)
    write_csv(output / "state_effects.csv", state_rows)
    atomic_json(output / "pairing.json", evidence_rows)
    atomic_json(output / "analysis_spec.json", spec)
    (output / "README.md").write_text(
        "# Cross-run Paired Comparisons\n\nEach difference matches task, initial state, repeat, environment seed, and policy seed."
        "Tasks are fixed strata; confidence intervals are bootstrapped over initial-state clusters within each task."
        "Do not filter states by outcome, do not pair by episode file index, and do not interpret non-significance as equivalence."
        "Inspect pairing.json to verify whether initial physical states and images were directly compared.\n", encoding="utf8")
    print(output)
