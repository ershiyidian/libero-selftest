from copy import deepcopy
from pathlib import Path
from .interventions import candidates, unique_controls

_STAGE_NAMES = ("A_pair", "A_confirm", "OFT_confirm", "B_checkpoints", "B_bridge", "Simple_native")


def stage_counts(config: dict) -> list[dict]:
    results = []
    candidate = config["candidate"]
    if candidate is not None and candidate not in ("ISSUED_ROT06", "XYZMID_ROT06"):
        raise ValueError("Confirmation candidates must come from the two pre-registered combinations")
    for stage in _STAGE_NAMES:
        section = config["stages"][stage]
        if stage == "B_checkpoints":
            # Parent, public, and checkpoint models; legacy records are deduplicated by true initial state and execution definition.
            checkpoint_cells = (len(section["updates"]) + 2) * len(section["tasks"])
            n = checkpoint_cells * section["states"] * 2
        elif stage == "B_bridge":
            n = 5 * 32 * 2
        elif stage == "Simple_native":
            n = len(section["models"]) * len(section["tasks"]) * section["states"]
        else:
            names = section["controls"]
            names = [candidate if x == "CANDIDATE" else x for x in names
                     if x != "CANDIDATE" or candidate is not None]
            if stage == "OFT_confirm":
                # 8-step predictions cannot supply a full 8-step block after delay; OFT evaluates only applicable reference/amplitude combinations.
                names = ["ISSUED_ROT06" if x == "CANDIDATE" else x
                         for x in section["controls"]]
            conditions = sum(len(unique_controls(d, names)) for d in section["delays"])
            n = len(section["tasks"]) * len(section["models"]) * section["states"] * conditions
        results.append({
            "stage": stage, "cases_before_verified_reuse": n,
            "condition": section["condition"],
            "execution_status": "planned_not_executed",
        })
    return results


def overall(config: dict) -> dict:
    stages = stage_counts(config)
    without = deepcopy(config)
    without["candidate"] = None
    return {
        "stages": stages,
         "maximum_cases_before_verified_reuse": sum(s["cases_before_verified_reuse"] for s in stages),
        "minimum_cases_without_new_candidate_before_reuse": sum(
            s["cases_before_verified_reuse"] for s in stage_counts(without)),
        "target_allocated_gpu_hours": config["budget"]["target_allocated_gpu_hours"],
        "wallclock_target_on_four_gpus_hours": config["budget"]["target_allocated_gpu_hours"] / 4,
        "estimate_status": "needs_matching_measured_batch_times",
        "new_training_runs": 0,
        "new_training_seeds": 0,
        "note": "96 GPU-hours is the available budget without fabricated throughput estimates. Unsupported conditions are not padded.",
    }


def build_cells(config: dict, stage: str) -> list[dict]:
    if stage not in ("A_pair", "A_confirm", "OFT_confirm"):
        raise ValueError("This command builds the execution-combination plan; checkpoint evaluation uses a separate entrypoint")
    section = config["stages"][stage]
    selected = config["candidate"] if stage != "OFT_confirm" else "ISSUED_ROT06"
    names = [selected if n == "CANDIDATE" else n for n in section["controls"]
             if n != "CANDIDATE" or selected is not None]
    rows = []
    for task in section["tasks"]:
        for model in section["models"]:
            for delay in section["delays"]:
                for control in unique_controls(delay, names):
                    for state in range(section["states"]):
                        rows.append({
                            "stage": stage, "suite": task["suite"], "task_id": task["id"],
                            "model": model, "delay_steps": delay,
                            "state_ordinal": state,
                            "state_split": section["state_split"],
                            "definition": control["definition"], "aliases": control["aliases"],
                            "horizon": section["horizon"],
                            "run_status": "plan_only_requires_real_state_and_runner",
                        })
    return rows


def estimate(config: dict, measurements: list[dict]) -> dict:
    if not measurements:
        raise ValueError("No batch timing records exist yet; cannot estimate GPU hours")
    by_stage = {}
    for m in measurements:
        if m["completed_cases"] <= 0 or m["wall_seconds"] <= 0 or m["gpu_count"] <= 0:
            raise ValueError("Timing records must be positive numbers")
        gpu_seconds = m["wall_seconds"] * m["gpu_count"] / m["completed_cases"]
        by_stage.setdefault(m["stage"], []).append(gpu_seconds)
    estimates = []
    for stage in stage_counts(config):
        costs = by_stage.get(stage["stage"])
        if costs is None:
            estimates.append({**stage, "allocated_gpu_hours": None})
            continue
        import numpy as np
        median = float(np.median(costs))
        estimates.append({**stage, "allocated_gpu_hours":
                          stage["cases_before_verified_reuse"] * median / 3600,
                          "measured_gpu_seconds_per_case": median})
    known = [s["allocated_gpu_hours"] for s in estimates if s["allocated_gpu_hours"] is not None]
    return {
        "stages": estimates, "known_allocated_gpu_hours": sum(known),
        "all_stages_measured": len(known) == len(estimates),
        "accounting": "Allocated GPU wall time, not kernel busy time; do not transfer estimates across models or protocols.",
    }
