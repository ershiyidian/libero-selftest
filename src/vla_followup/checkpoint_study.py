from pathlib import Path
import numpy as np

from .io import read_json, read_yaml, write_json
from .legacy_run import plan_existing, execute
from .records import load_records, choose_delay
from .reuse import resolve


def source_roots(project: Path) -> list[Path]:
    return [project / "outputs/latency_causal/study_c1",
            project / "outputs/latency_causal/review_20261002/endpoint_u20",
            project / "outputs/latency_followup/recovery_20261003/calibration_d1"]


def resolve_delays(project: Path, output: Path) -> dict:
    roots = source_roots(project)
    rows = [r for source in (roots[0], roots[2]) for r in load_records(source / "runs/raw")
            if r["suite"] == "libero_spatial" and 32 <= r["initial_state_id"] < 96]
    results = []
    for task in (0, 2):
        selections = {(r["delay_steps"], r["initial_state_id"]): r for r in rows
                      if r["task_id"] == task and r["policy_name"] == "sft"
                      and r["condition_name"] == "R0" and r["delay_steps"] in (1, 2)}
        for initial in range(32, 96):
            a, b = selections.get((1, initial)), selections.get((2, initial))
            if a is None or b is None:
                raise ValueError(f"Shared calibration set for parent SFT is incomplete: task {task}, initial state {initial}")
            paths = [Path(r["_raw_path"]).parent.parent / "trajectories" /
                     (r["case_id"] + ".npz") for r in (a, b)]
            with np.load(paths[0], allow_pickle=False) as x, np.load(paths[1], allow_pickle=False) as y:
                if not np.array_equal(x["initial_state"], y["initial_state"]):
                    raise ValueError("Calibration delays used different physical initial states")
            if a["policy_seed"] != b["policy_seed"]:
                raise ValueError("Calibration delays used different policy random seeds")
        results.append(choose_delay(list(selections.values()), task))
    payload = {"tasks": results, "initial_ids": list(range(32, 96)),
               "rule": "Uses parent SFT only; prefer 60%-85% success, then closest to 72.5%, then smaller delay."}
    if output.exists() and read_json(output) != payload:
        raise ValueError("Selected delay changed; use a new study output directory")
    write_json(output, payload)
    return payload


def run(args) -> dict:
    project = args.project.resolve()
    config = read_yaml(args.config)
    decisions = read_json(args.decisions)["tasks"]
    if args.branch == "bridge":
        specifications = [(2, [20], ["sft", "mix050", "mix075", "ript"], 0, 32, [2, 4], "screen")]
    else:
        specifications = [(d["task"], config["stages"]["B_checkpoints"]["updates"],
                           ["sft", "ript"], 32, 64, [0, d["selected_delay"]], "confirm")
                          for d in decisions]
    summaries = []
    for task, updates, roles, first, count, delays, split in specifications:
        destination = args.output.resolve() / f"task_{task}"
        cfg, jobs = plan_existing(project, config["source_config"], destination,
                                 updates=updates, public_roles=roles, tasks=[task],
                                 first_state=first, state_count=count, delays=delays,
                                 controls=["R0"], split=split)
        pending, reused = resolve(cfg, jobs, source_roots(project))
        summary = {"task": task, "planned": len(jobs), "reused": reused["reused"],
                   "not_reused": len(pending), "output": str(destination), "executed": False}
        if args.execute and pending:
            summary["execution"] = execute(project, cfg, pending, gpus=args.gpus, workers=args.workers)
            summary["executed"] = True
        summaries.append(summary)
    result = {"branch": args.branch, "tasks": summaries, "new_training": False}
    write_json(args.output / "branch_summary.json", result)
    return result
