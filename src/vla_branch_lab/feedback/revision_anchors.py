"""Ordinary base-policy anchors span the recorded nominal trajectory, not only approach."""
from pathlib import Path
import json
import numpy as np
from .revision_conditioning import execution_features


def nominal_anchors(suite, split, state_id):
    directory = Path(suite.sources[split])
    candidates = []
    for path in sorted((directory / "episodes").glob("*.json")):
        record = json.loads(path.read_text())
        if (record["suite"] == suite.name and record["task_id"] == suite.task_id
                and record["state_id"] == state_id and record["method"] == "native_ript"
                and record["condition"] == "nominal"):
            candidates.append((path, record))
    if not candidates:
        raise ValueError(f"No native RIPT nominal anchor history for {suite.name}, {split}, state {state_id}")
    contexts, tokens, features, sources = [], [], [], []
    for path, record in candidates:
        if record["context_checkpoint"] != "ript":
            raise ValueError(f"Nominal anchor was not encoded by RIPT: {path}")
        raw_path = directory / "trajectories" / (path.stem + ".npz")
        with np.load(raw_path, allow_pickle=False) as raw:
            count = len(raw["chunk_tokens"])
            indices = np.unique(np.rint(np.linspace(0, count - 1, min(4, count))).astype(int))
            contexts.append(raw["student_contexts"][indices].copy())
            tokens.append(raw["chunk_tokens"][indices].copy())
            features.extend(execution_features(raw["applied_actions"][:int(raw["chunk_steps"][i])], [])
                            for i in indices)
            sources.append({"source_json": str(path.resolve()), "source_npz": str(raw_path.resolve()),
                            "chunk_indices": indices.tolist(), "chunk_steps": raw["chunk_steps"][indices].tolist(),
                            "selection": "up to four equally spaced recorded positions; no success filtering"})
    return np.concatenate(contexts), np.concatenate(tokens), np.stack(features), sources
