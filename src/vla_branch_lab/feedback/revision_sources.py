"""Fixed source attempts selected without inspecting future task outcomes."""
from __future__ import annotations
from pathlib import Path
from .revision_io import read_source_metadata


def discover_sources(cfg, suite, split, *, source_root=None):
    root = Path(suite.sources[split]) if source_root is None else Path(source_root) / suite.name
    if not (root / "episodes").is_dir():
        raise FileNotFoundError(root / "episodes")
    states = cfg.train_states if split == "train" else cfg.val_states
    count = cfg.train_histories_per_state if split == "train" else cfg.validation_histories_per_state
    candidates = {state: [] for state in states}
    for path in sorted((root / "episodes").glob("*.json")):
        meta = read_source_metadata(path, cfg.cut_step)
        if (meta.suite == suite.name and meta.task_id == suite.task_id
                and meta.delay_steps == cfg.delay_steps and meta.state_id in candidates):
            candidates[meta.state_id].append(path)
    chosen = []
    for state in states:
        available = candidates[state]
        if len(available) < count:
            raise ValueError(f"{suite.name} state {state}: {len(available)} source histories, requested {count}")
        for path in available[:count]:
            trajectory = root / "trajectories" / (path.stem + ".npz")
            if not trajectory.is_file():
                raise FileNotFoundError(trajectory)
            chosen.append((path, trajectory))
    return chosen


def case_identity(cfg, suite, split, source_path):
    meta = read_source_metadata(source_path, cfg.cut_step)
    dataset = Path(cfg.output_root).name
    return f"{dataset}_{suite.name}_t{suite.task_id}_{split}_s{meta.state_id:02d}_{Path(source_path).stem}"
