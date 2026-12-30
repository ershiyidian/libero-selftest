"""Summaries of explicitly defined per-object event proxies."""
from pathlib import Path
from ..io import write_csv
from ..records import episode_records


def event_report(run: str, output: str):
    root, destination = Path(run).expanduser().resolve(), Path(output).expanduser().resolve()
    rows = []
    for episode in episode_records(root):
        for name, values in episode.get("object_events", {}).items():
            rows.append({"episode_id": episode["source_episode_id"], "checkpoint": episode["checkpoint"],
                         "condition": episode["condition"], "intervention": episode["intervention"],
                         "task_id": episode["task_id"], "state_id": episode["state_id"],
                         "repeat_id": episode["repeat_id"], "success": episode["success"],
                         "object": name, "contact_force_measured": episode.get("contact_force_measured", False), **values})
    if not rows:
        raise ValueError("No object event records exist; enable recording.objects in a new run or record an action replay")
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "object_events.csv", rows)
    import pandas as pd
    frame = pd.DataFrame(rows)
    summaries = []
    keys = ["checkpoint", "condition", "intervention", "task_id", "object", "success"]
    for group, values in frame.groupby(keys, sort=True):
        summary = {**dict(zip(keys, group)), "episodes": len(values)}
        for event in ("first_contact_step", "first_force_contact_step", "first_bilateral_contact_step", "first_lift_step"):
            observed = values if event in {"first_contact_step", "first_lift_step"} else values[values.contact_force_measured]
            summary[event + "_measured_episodes"] = len(observed)
            summary[event + "_observed_fraction"] = float(observed[event].notna().mean()) if len(observed) else None
        summary["mean_maximum_height_increase_m"] = float(values.maximum_height_increase_m.mean())
        summaries.append(summary)
    write_csv(destination / "object_event_summary.csv", summaries)
    (destination / "README.md").write_text("# Event Proxies\n\nThese are contact, bilateral-force, and height proxies measured at control boundaries,"
        "not stable grasps, distinct semantic branches, or causal failure classes. Success is determined by the native LIBERO predicate; success/failure stratification is descriptive only.\n",encoding="utf8")
    print(destination)
