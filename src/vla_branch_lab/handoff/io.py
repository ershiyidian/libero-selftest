"""Explicit JSON/NPZ records for handoff supervision and dataset views."""
from dataclasses import asdict, fields
from pathlib import Path
import json
import numpy as np
from ..io import atomic_json, atomic_npz
from .spec import ParentSource, BranchOutcome, HandoffCaseRecord, ALL_BRANCHES
from .data import HandoffDataView

BRANCH_ARRAYS = ("contexts", "tokens", "proposed_actions", "applied_actions")
VIEW_ARRAYS = ("contexts", "tokens", "anchor_contexts", "anchor_tokens")


def write_case(directory, rec, config):
    directory = Path(directory)
    arrays = {"shared_contexts": rec.shared_contexts, "shared_tokens": rec.shared_tokens}
    arrays.update({"shared__" + k: v for k, v in rec.shared_raw.items()})
    branches = {}
    for name, outcome in rec.branches.items():
        branches[name] = {f.name: getattr(outcome, f.name) for f in fields(outcome)
                          if f.name not in (*BRANCH_ARRAYS, "raw")}
        arrays.update({name + "__" + k: getattr(outcome, k) for k in BRANCH_ARRAYS})
        arrays.update({name + "__raw__" + k: v for k, v in outcome.raw.items()})
    metadata = {"schema": "handoff_support_v1", "case_id": rec.case_id,
        "parent": asdict(rec.parent), "config": asdict(config),
        "shared_correction_chunks": rec.shared_correction_chunks,
        "shared_actual_chunks": rec.shared_actual_chunks,
        "shared_correction_success": rec.shared_correction_success,
        "shared_first_success": rec.shared_first_success,
        "handoff_step": rec.handoff_step, "replay_steps": rec.replay_steps,
        "branches": branches}
    atomic_npz(directory / (rec.case_id + ".npz"), **arrays)
    atomic_json(directory / (rec.case_id + ".json"), metadata)


def read_case(path):
    path = Path(path)
    data = json.loads(path.read_text())
    if data["schema"] != "handoff_support_v1":
        raise ValueError("Not a handoff supervision record")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    branches = {}
    for name in ALL_BRANCHES:
        values = dict(data["branches"][name])
        values["sample_steps"] = tuple(values["sample_steps"])
        values.update({k: arrays[name + "__" + k] for k in BRANCH_ARRAYS})
        prefix = name + "__raw__"
        values["raw"] = {k[len(prefix):]: v for k, v in arrays.items() if k.startswith(prefix)}
        branches[name] = BranchOutcome(**values)
    return HandoffCaseRecord(data["case_id"], ParentSource(**data["parent"]),
        data["shared_correction_chunks"], data["shared_correction_success"],
        arrays["shared_contexts"], arrays["shared_tokens"], branches,
        {k[len("shared__"):]: v for k, v in arrays.items() if k.startswith("shared__")},
        data["shared_first_success"], data["shared_actual_chunks"],
        data["handoff_step"], data["replay_steps"])


def write_view(path, view, *, case_ids, initial_states, split):
    path = Path(path)
    atomic_npz(path.with_suffix(".npz"), **{key: getattr(view, key) for key in VIEW_ARRAYS})
    metadata = {f.name: getattr(view, f.name) for f in fields(view) if f.name not in VIEW_ARRAYS}
    atomic_json(path.with_suffix(".json"), {"view": metadata, "case_ids": case_ids,
                "initial_states": initial_states, "split": split,
                "shared_support": "same correction and original-policy anchors in all branches"})


def read_view(path):
    path = Path(path)
    data = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
        view = HandoffDataView(**data["view"], **{key: z[key] for key in VIEW_ARRAYS})
    return view, data
