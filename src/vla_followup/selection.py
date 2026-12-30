from collections import defaultdict
import numpy as np
from .records import outcome


def _index(rows: list[dict]) -> dict:
    result = defaultdict(dict)
    for row in rows:
        aliases = row.get("control_aliases", row.get("aliases", [row["condition_name"]]))
        for alias in aliases:
            cell = (row["suite"], row["task_id"], row["policy_name"], alias, row["delay_steps"])
            initial = row["initial_state_id"]
            if initial in result[cell]:
                raise ValueError("Screening plan allows one run per initial state; duplicates cannot be counted as new samples")
            result[cell][initial] = row
    return result


def choose(rows: list[dict], rules: dict, *, deadline: int = 600) -> dict:
    if not rows:
        raise ValueError("No screening results found")
    if any(r["horizon"] < deadline for r in rows):
        raise ValueError("Screening horizon exceeds actual execution limit")
    cells = _index(rows)
    groups = sorted({(r["suite"], r["task_id"], r["policy_name"]) for r in rows})
    scores = []
    for candidate in ("ISSUED_ROT06", "XYZMID_ROT06"):
        differences = {name: [] for name in ("GLOBAL06", "ISSUED")}
        native = []
        for group in groups:
            a = cells.get((*group, candidate, 0))
            b = cells.get((*group, "R0", 0))
            if not a or not b or set(a) != set(b):
                raise ValueError(f"Incomplete d0 pairing for candidate: {group}:{candidate}")
            native.append(np.mean([outcome(a[i], deadline) - outcome(b[i], deadline) for i in a]))
            for baseline in differences:
                by_delay = []
                for delay in (2, 4):
                    a = cells.get((*group, candidate, delay))
                    b = cells.get((*group, baseline, delay))
                    if not a or not b or set(a) != set(b):
                        raise ValueError(f"Incomplete delay pairing: {group}:{candidate}:{baseline}:d{delay}")
                    by_delay.append(np.mean([
                        outcome(a[i], deadline) - outcome(b[i], deadline) for i in a
                    ]))
                differences[baseline].append(float(np.mean(by_delay)))
        gains = {key: float(np.mean(values) * 100) for key, values in differences.items()}
        fraction = min(float(np.mean(np.asarray(v) > 0)) for v in differences.values())
        native_difference = float(np.mean(native) * 100)
        eligible = (
            min(gains.values()) >= rules["min_gain_over_each_strong_baseline_pp"]
            and fraction >= rules["required_positive_fraction_of_task_model_cells"]
            and native_difference >= -rules["max_native_loss_pp"]
        )
        scores.append({"candidate": candidate, "gains_pp": gains,
                       "positive_fraction": fraction, "native_difference_pp": native_difference,
                       "eligible": eligible})
    valid = [r for r in scores if r["eligible"]]
    valid.sort(key=lambda r: (-min(r["gains_pp"].values()), r["candidate"]))
    return {
        "status": "eligible" if valid else "no_candidate",
        "candidate": valid[0]["candidate"] if valid else None,
        "scores": scores, "deadline": deadline, "selection_rules": rules,
        "scope": "Fixed-rule selection on the development set (not confirmatory); ties broken deterministically by name.",
    }
