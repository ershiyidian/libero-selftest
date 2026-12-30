"""Explicit source identities and atomic case output; no guessed paths or labels."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from ..io import atomic_json, atomic_npz


@dataclass(frozen=True)
class SourceMetadata:
    suite: str
    task_id: int
    state_id: int
    source_policy: str
    source_policy_seed: int
    environment_seed: int
    context_checkpoint: str
    source_path: str
    cut_step: int
    delay_steps: int


def read_source_metadata(json_path: Path, cut_step: int = 32) -> SourceMetadata:
    data = json.loads(Path(json_path).read_text())
    return SourceMetadata(suite=data["suite"], task_id=int(data["task_id"]),
        state_id=int(data["state_id"]), source_policy=data["method"],
        source_policy_seed=int(data["policy_seed"]),
        environment_seed=int(data["environment_seed"]),
        context_checkpoint=data["context_checkpoint"], source_path=str(Path(json_path).resolve()),
        cut_step=cut_step, delay_steps=int(data["delay_steps"]))


def qualify_source_episode(json_path: Path, traj_path: Path, cut_step: int = 32):
    record = json.loads(Path(json_path).read_text())
    with np.load(traj_path, allow_pickle=False) as archive:
        trace = {key: archive[key].copy() for key in archive.files}
    if len(trace["applied_actions"]) < cut_step:
        return False, "source_ended_before_cut", record, trace
    offset = 1 if record.get("success_flags_include_initial", False) else 0
    if bool(np.any(trace["success_flags"][offset:cut_step + offset])):
        return False, "source_succeeded_before_or_at_cut", record, trace
    return True, "eligible", record, trace


def build_execution_features(actions, queue_actions, cut_step):
    from .revision_conditioning import execution_features
    history = np.asarray(actions)[:cut_step]
    pending = np.asarray(queue_actions).reshape(-1, 7)
    values = execution_features(history, pending)
    h_count, q_count = min(8, len(history)), min(8, len(pending))
    return values, {"actual_history_len": h_count, "actual_pending_len": q_count,
                    "history_mask": [i >= 8 - h_count for i in range(8)],
                    "pending_mask": [i >= 8 - q_count for i in range(8)],
                    "order": "history oldest-to-newest, left padded with zeros; pending next-to-execute, left padded with zeros"}


def save_case_artifact(case_dir: Path, case_id: str, npz_data: dict, json_data: dict):
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    atomic_npz(case_dir / f"{case_id}.npz", **npz_data)
    atomic_json(case_dir / f"{case_id}.json", json_data)


def write_manifest(cache_dir: Path, cases: list[dict]):
    atomic_json(Path(cache_dir) / "manifest.json", {
        "total_cases": len(cases), "case_ids": [c["case"]["case_id"] for c in cases], "cases": cases})
