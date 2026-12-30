"""Version-aware readers for persisted experiments and numerical trajectories."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .config import Recording
from .io import read_json


def normalized_settings(record: dict) -> dict:
    """Expand only documented v1 defaults; never alter data or physical settings."""
    value = deepcopy(record)
    value.setdefault("executed_actions_per_chunk", 8)
    recording = value.setdefault("recording", {})
    for key, default in asdict(Recording()).items():
        recording.setdefault(key, default)
    value.setdefault("monitor_interval_seconds", 2.0)
    for row in value.get("conditions", []):
        row.setdefault("delay_scope", "all")
    for row in value.get("interventions", []):
        row.setdefault("position", 0)
    value.setdefault("training", {}).setdefault("condition_names", ["nominal"])
    value["training"].setdefault("loss_normalization", "episode_mean")
    return value


def check_trajectory(path: Path, record: dict) -> dict:
    """Read numerical members, catching truncated archives and invalid dimensions."""
    with np.load(path, allow_pickle=False) as data:
        required = ("applied_actions", "proposed_actions", "chunk_tokens", "chunk_steps",
                    "chunk_old_log_probs", "initial_state", "final_state", "first_raw_probs")
        absent = set(required) - set(data.files)
        if absent:
            raise ValueError(f"Missing trajectory arrays in {path}: {sorted(absent)}")
        n = record["steps"]
        if type(n) is not int or n < 1:
            raise ValueError("A completed trajectory needs a positive integer step count")
        for key in data.files:
            values = data[key]
            if values.dtype.kind in "fc" and not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {key} in {path}")
        for name in ("applied_actions", "proposed_actions"):
            if data[name].shape != (n, 7):
                raise ValueError(f"Action length disagrees with episode in {path}")
        if "success_flags" in data:
            flags = data["success_flags"]
            if flags.dtype != bool or flags.shape != (n,):
                raise ValueError(f"Invalid success flags in {path}")
            if bool(flags[-1]) != record["success"] or bool(flags[:-1].any()):
                raise ValueError(f"First-success termination differs from summary in {path}")
            expected = n if flags[-1] else None
            if record.get("first_task_success_step", expected) != expected:
                raise ValueError(f"First-success boundary differs from trace in {path}")
        tokens, steps = data["chunk_tokens"], data["chunk_steps"]
        if tokens.ndim != 2 or tokens.shape[1] != 8 or len(steps) != len(tokens):
            raise ValueError(f"Invalid chunk shape in {path}")
        if data["chunk_old_log_probs"].shape != tokens.shape:
            raise ValueError(f"Token probability shape differs in {path}")
        if len(steps) == 0 or steps[0] != 0 or np.any(np.diff(steps) <= 0) or steps[-1] >= n:
            raise ValueError(f"Invalid action-chunk boundaries in {path}")
        p = data["first_raw_probs"]
        if p.ndim != 1 or np.any(p < 0) or not np.isclose(p.sum(), 1, atol=1e-5):
            raise ValueError(f"Invalid initial categorical distribution in {path}")
        if tokens.dtype.kind not in "iu" or np.any(tokens < 0) or np.any(tokens >= len(p)):
            raise ValueError(f"Invalid token indices in {path}")
        if steps.dtype.kind not in "iu":
            raise ValueError(f"Chunk boundaries must be integer indices in {path}")
        if "chunk_action_predictions" in data and data["chunk_action_predictions"].shape != (len(tokens), 32, 7):
            raise ValueError(f"Full predictions have an invalid shape in {path}")
        if "state_history" in data and data["state_history"].shape != (n+1, len(data["initial_state"])):
            raise ValueError(f"State history must include the initial boundary in {path}")
        return {"steps": n, "chunks": len(tokens)}


def episode_records(root: Path, filters: dict | None = None) -> list[dict]:
    filters = filters or {}
    rows = []
    for path in sorted((root / "episodes").glob("*.json")):
        row = read_json(path)
        if any(row.get(key) != value for key, value in filters.items()):
            continue
        if type(row.get("success")) is not bool or row.get("end_reason") not in {"success", "horizon"}:
            raise ValueError(f"Not a completed task episode: {path}")
        if row["success"] != (row["end_reason"] == "success"):
            raise ValueError(f"Success and termination disagree: {path}")
        rows.append({**row, "source_run": str(root), "source_record": str(path),
                     "source_episode_id": path.stem})
    if not rows:
        raise ValueError(f"No completed episodes match {filters} in {root}")
    return rows
