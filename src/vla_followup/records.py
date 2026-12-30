from collections import defaultdict
from pathlib import Path
import json
import numpy as np

_REQUIRED = ("case_id", "suite", "task_id", "initial_state_id",
             "policy_name", "condition_name", "delay_steps",
             "first_success_step", "success")


def load_records(raw_root: Path) -> list[dict]:
    result = []
    seen = set()
    for path in sorted(raw_root.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        missing = [field for field in _REQUIRED if field not in row]
        if missing:
            raise KeyError(f"{path} missing fields: {missing}")
        if row["case_id"] in seen:
            raise ValueError(f"Duplicate case: {row['case_id']}")
        seen.add(row["case_id"])
        row["_raw_path"] = str(path.resolve())
        result.append(row)
    return result


def outcome(row: dict, deadline: int) -> int:
    first = row["first_success_step"]
    return int(first is not None and first <= deadline)


def summarize(rows: list[dict], deadlines=(220, 600)) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        key = (row["suite"], row["task_id"], row["policy_name"],
               row["condition_name"], row["delay_steps"])
        groups[key].append(row)
    result = []
    for key, group in sorted(groups.items()):
        for deadline in deadlines:
            if any(r.get("horizon", deadline) < deadline for r in group):
                raise ValueError("Execution limit is shorter than the reporting horizon; short checks cannot serve as full evaluations")
            successes = sum(outcome(r, deadline) for r in group)
            times = [min(r["first_success_step"], deadline)
                     if r["first_success_step"] is not None else deadline
                     for r in group]
            result.append(dict(
                zip(("suite", "task_id", "policy", "condition", "delay"), key),
                deadline=deadline, n=len(group), successes=successes,
                success_rate=successes / len(group), restricted_mean_steps=float(np.mean(times))
            ))
    return result


def choose_delay(rows: list[dict], task: int, *, deadline=600,
                 candidates=(1, 2), band=(0.60, 0.85), target=0.725) -> dict:
    options = []
    for delay in candidates:
        group = [r for r in rows if r["task_id"] == task and r["policy_name"] == "sft"
                 and r["condition_name"] == "R0" and r["delay_steps"] == delay]
        if group:
            rate = np.mean([outcome(r, deadline) for r in group])
            options.append({"delay": delay, "n": len(group), "sft_rate": float(rate)})
    if len(options) != len(candidates):
        return {"task": task, "status": "missing_calibration", "options": options,
                "selected_delay": None}
    selected = min(options, key=lambda r: (
        not band[0] <= r["sft_rate"] <= band[1], abs(r["sft_rate"] - target), r["delay"]
    ))
    return {"task": task, "status": "selected", "selected_delay": selected["delay"],
            "options": options, "deadline": deadline,
            "selection_basis": "Selected using parent SFT discriminability only, without consulting RIPT gaps."}


def matching_initial_states(left: Path, right: Path) -> dict:
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        return {
            "same_shape": a["initial_state"].shape == b["initial_state"].shape,
            "initial_state_identical": bool(np.array_equal(a["initial_state"], b["initial_state"])),
            "scope": "Verify policy seed, protocol, horizon, and transform definition in JSON before reusing results.",
        }


def check_raw_pair(raw: Path, trajectory: Path) -> dict:
    row = json.loads(raw.read_text(encoding="utf-8"))
    with np.load(trajectory, allow_pickle=False) as z:
        actions = z["applied_actions"]
        flags = z["success_flags"]
        indices = np.flatnonzero(flags)
        first = int(indices[0]) + int(row.get("start_step", 0)) if len(indices) else None
        if len(flags) != len(actions) + 1:
            raise ValueError(f"T+1 length mismatch: {raw}")
        if first != row["first_success_step"] or bool(len(indices)) != bool(row["success"]):
            raise ValueError(f"First-success or success label mismatch: {raw}")
        if row.get("protocol") == "command_fifo" and row.get("control_representation") == "relative_osc":
            expected = np.concatenate(
                (z["initial_pending"], np.clip(z["proposed_actions"], -1, 1))
            )[:len(actions)]
            if not np.array_equal(expected, actions):
                raise ValueError(f"FIFO mismatch: {raw}")
    return {"case_id": row["case_id"], "checked_steps": len(actions)}
