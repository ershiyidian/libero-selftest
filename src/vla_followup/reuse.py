from pathlib import Path
import numpy as np

from .io import read_json, write_json

_RUNTIME = {"output_root", "models", "gpus", "workers_per_gpu", "packet_size", "allocator_limit_mib"}


def match(cfg: dict, job: dict, raw: Path) -> dict:
    from vla_branch_lab.latency.study_runtime import model_spec, model_files
    row = read_json(raw)
    saved = row["specification"]
    recorded = {k: v for k, v in job.items() if k != "phase"}
    if saved["job"] != recorded:
        raise ValueError(f"Same case name maps to different execution definitions: {raw}")
    old = {k: v for k, v in saved["study"].items() if k not in _RUNTIME}
    new = {k: v for k, v in cfg.items() if k not in _RUNTIME}
    if old != new:
        raise ValueError(f"Reused source has different scientific config: {raw}")
    spec = model_spec(cfg, job["task"], job["policy"])
    actual_files = [{"path": str(p), "bytes": p.stat().st_size,
                     "modified_ns": p.stat().st_mtime_ns} for p in model_files(spec)]
    if saved["model_files"] != actual_files:
        raise ValueError(f"Reused source model file has changed: {raw}")
    trajectory = raw.parent.parent / "trajectories" / (raw.stem + ".npz")
    state_file = Path(job["state"]["manifest"]).parent / job["state"]["file"]
    with np.load(state_file, allow_pickle=False) as state, np.load(trajectory, allow_pickle=False) as data:
        maximum = float(np.max(np.abs(state["settled_state"] - data["initial_state"])))
        if maximum > 1e-7:
            raise ValueError(f"Reused source has different initial physical state: {raw}")
    return {"case_id": job["case_id"], "raw": str(raw.resolve()),
            "trajectory": str(trajectory.resolve()), "initial_max_difference": maximum,
            "scope": "Same config, model asset, execution definition, and settled initial state; references existing files without duplicating samples."}


def resolve(cfg: dict, jobs: list[dict], sources: list[Path]) -> tuple[list[dict], dict]:
    root = Path(cfg["output_root"])
    needed, reused = [], []
    for job in jobs:
        if (root / "runs/raw" / (job["case_id"] + ".json")).exists():
            needed.append(job)
            continue
        candidates = [source / "runs/raw" / (job["case_id"] + ".json") for source in sources]
        candidates = [p for p in candidates if p.is_file()]
        if len(candidates) > 1:
            raise ValueError(f"Multiple reuse sources found for case: {candidates}")
        if candidates:
            reused.append(match(cfg, job, candidates[0]))
        else:
            needed.append(job)
    payload = {"records": reused, "reused": len(reused), "planned": len(jobs),
               "not_reused": len(needed)}
    write_json(root / "reuse.json", payload)
    return needed, payload
