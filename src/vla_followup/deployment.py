from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from vla_branch_lab.io import atomic_json, write_csv

from .checkpoints import require_selected
from .reporting import evidence, paired


def make_async_plan(project: Path, spec: dict, output: Path, *, states: int | None = None,
                    horizon: int | None = None) -> tuple[dict, list[dict]]:
    from vla_branch_lab.latency.causal_plan import load_causal
    from vla_branch_lab.latency.study_config import study_states

    settings = spec["async_wallclock"]
    cfg = load_causal(project / spec["source_config"])
    cfg.update(output_root=str(output.resolve()), horizon=int(horizon or settings["horizon"]),
               workers_per_gpu=1, packet_size=1)
    cfg["tasks"] = [task for task in cfg["tasks"] if task["task_id"] in spec["tasks"]]
    selected = require_selected(project / spec["checkpoint_roots"][0], settings["checkpoint_updates"])
    roles = ["sft", "ript"]
    for update, checkpoint in selected.items():
        role = f"d0_s000_u{update:03d}"
        cfg["models"][role] = {"checkpoint": str(checkpoint)}
        roles.append(role)
    count = int(states or settings["state_count"])
    first = int(settings["first_state"])
    jobs = []
    coverage = []
    for task in cfg["tasks"]:
        available = [state for state in study_states(cfg, task, "confirm", True)
                     if first <= state["state_id"] < first + count]
        coverage.append({"task": task, "expected": count,
                         "available_ids": [state["state_id"] for state in available]})
        for state in available:
            for role in roles:
                for gain in settings["gains"]:
                    name = "async_raw" if gain == 1.0 else f"async_gain_{gain:g}"
                    case_id = (f"wallclock_t{task['task_id']:02d}_s{state['state_id']:04d}_"
                               f"{role}_{name}")
                    jobs.append({
                        "case_id": case_id, "stage": "runs", "phase": "async_wallclock",
                        "task": task, "state": state, "split": state["split"], "repeat": 0,
                        "policy": role, "control_name": name, "interface": "relative",
                        "gain": float(gain), "prediction_start": 0,
                        "lead_steps": int(settings["lead_steps"]),
                        "protocol": "async_wallclock", "delay": 0,
                    })
    definition = {
        "config": cfg, "jobs": jobs, "initial_state_coverage": coverage,
        "source": "paced_20hz_simulation_with_actual_concurrent_inference",
        "contracts": {
            "async_raw": "native relative OSC commands",
            "async_gain_0.6": "normalized arm commands multiplied by 0.6 before the controller",
        },
        "issued_goal_excluded": "chunk-level target anchoring requires a separate declared asynchronous semantics",
    }
    destination = output / "definition.json"
    if destination.exists() and json.loads(destination.read_text()) != definition:
        raise ValueError("Real-async output directory has a different definition; choose a new directory")
    atomic_json(destination, definition)
    return cfg, jobs


def _trajectory_path(raw_path: str) -> Path:
    raw = Path(raw_path)
    return raw.parent.parent / "trajectories" / f"{raw.stem}.npz"


def async_report(root: Path, deadline: int = 600) -> dict:
    root = Path(root)
    definition, records, coverage = evidence(root)
    horizon = int(definition["config"]["horizon"])
    deadline = min(deadline, horizon)
    groups = defaultdict(list)
    detailed = []
    for row in records:
        trajectory = _trajectory_path(row["_raw_path"])
        if not trajectory.is_file():
            raise FileNotFoundError(trajectory)
        timings = row.get("timings", [])
        compute = [t["compute_end_wall_seconds"] - t["compute_start_wall_seconds"]
                   for t in timings if t["compute_start_wall_seconds"] is not None
                   and t["compute_end_wall_seconds"] is not None]
        effect = [t["first_action_effect_wall_seconds"] - t["observation_wall_seconds"]
                  for t in timings if t["first_action_effect_wall_seconds"] is not None]
        with np.load(trajectory, allow_pickle=False) as arrays:
            ages = np.asarray(arrays["action_observation_ages"], dtype=int)
        valid_ages = ages[ages >= 0]
        item = {
            "case_id": row["case_id"], "task": row["task_id"], "policy": row["policy_name"],
            "control": row["condition_name"], "initial_state": row["initial_state_id"],
            "success": bool(row["first_success_step"] is not None and row["first_success_step"] <= deadline),
            "restricted_steps": min(row["first_success_step"], deadline)
                if row["first_success_step"] is not None else deadline,
            "policy_calls": row["policy_calls"], "wall_seconds": row["wall_seconds"],
            "underrun_steps": row["underrun_steps"],
            "late_control_cycles": row["late_control_cycles"],
            "median_compute_ms": float(1000 * np.median(compute)) if compute else None,
            "p95_compute_ms": float(1000 * np.quantile(compute, .95)) if compute else None,
            "median_effect_latency_ms": float(1000 * np.median(effect)) if effect else None,
            "p95_effect_latency_ms": float(1000 * np.quantile(effect, .95)) if effect else None,
            "mean_observation_age_steps": float(valid_ages.mean()) if len(valid_ages) else None,
            "p95_observation_age_steps": float(np.quantile(valid_ages, .95)) if len(valid_ages) else None,
        }
        detailed.append(item)
        groups[(item["task"], item["policy"], item["control"])].append(item)
    cells = []
    for key, values in sorted(groups.items()):
        compute = [value["median_compute_ms"] for value in values if value["median_compute_ms"] is not None]
        effect = [value["median_effect_latency_ms"] for value in values
                  if value["median_effect_latency_ms"] is not None]
        cells.append({
            "task": key[0], "policy": key[1], "control": key[2], "n": len(values),
            "successes": sum(value["success"] for value in values),
            "success_rate": float(np.mean([value["success"] for value in values])),
            "restricted_mean_steps": float(np.mean([value["restricted_steps"] for value in values])),
            "median_episode_compute_ms": float(np.median(compute)) if compute else None,
            "p95_episode_compute_ms": float(np.quantile(compute, .95)) if compute else None,
            "median_effect_latency_ms": float(np.median(effect)) if effect else None,
            "mean_underrun_steps": float(np.mean([value["underrun_steps"] for value in values])),
            "mean_late_control_cycles": float(np.mean([value["late_control_cycles"] for value in values])),
            "mean_observation_age_steps": float(np.mean([
                value["mean_observation_age_steps"] for value in values
                if value["mean_observation_age_steps"] is not None])),
        })
    indexed = defaultdict(dict)
    for row in records:
        indexed[(row["task_id"], row["policy_name"], row["condition_name"])][row["initial_state_id"]] = row
    comparisons = []
    for task, policy, control in sorted(indexed):
        if control != "async_gain_0.6":
            continue
        comparisons.append({
            "task": task, "policy": policy, "left": "async_gain_0.6", "right": "async_raw",
            **paired(indexed[(task, policy, control)], indexed.get((task, policy, "async_raw"), {}), deadline),
        })
    destination = root / "report"
    write_csv(destination / "episodes.csv", detailed)
    write_csv(destination / "cells.csv", cells)
    write_csv(destination / "paired.csv", comparisons)
    result = {
        "coverage": coverage, "deadline": deadline, "horizon": horizon, "episodes": detailed,
        "cells": cells, "paired": comparisons,
        "scope": "20 Hz paced simulation with actual concurrent inference; initial prefill precedes the control clock",
    }
    atomic_json(destination / "results.json", result)
    return {"output": str(destination), "expected": coverage["expected"],
            "completed": coverage["completed"], "complete": coverage["complete"]}
