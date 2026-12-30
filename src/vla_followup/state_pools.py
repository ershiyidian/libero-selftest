from pathlib import Path
import h5py
import numpy as np
import torch


def load_demo_starts(path: Path, group: str = "data") -> tuple[list[str], np.ndarray]:
    names, states = [], []
    with h5py.File(path, "r") as stream:
        for name in sorted(stream[group]):
            dataset = stream[group][name]["states"]
            if len(dataset) == 0:
                raise ValueError(f"Empty demonstration state: {path}:{name}")
            names.append(name)
            states.append(np.asarray(dataset[0]))
    if not states or len({s.shape for s in states}) != 1:
        raise ValueError("Empty or mismatched demonstration initial states")
    return names, np.stack(states)


def load_eval_starts(path: Path) -> np.ndarray:
    # Load only authorized local assets; reject untrusted pickle downloads.
    value = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(value, torch.Tensor):
        value = value.numpy()
    result = np.asarray(value)
    if result.ndim != 2:
        raise ValueError("Evaluation initial-state file must store a 2D array")
    return result


def compare(train: np.ndarray, evaluation: np.ndarray, *, atol: float = 0.0) -> dict:
    if train.ndim != 2 or evaluation.ndim != 2 or train.shape[1] != evaluation.shape[1]:
        raise ValueError("Physical state dimensions differ; cannot crop or pad for comparison")
    if not np.isfinite(train).all() or not np.isfinite(evaluation).all():
        raise ValueError("State vector contains non-finite values")
    if atol < 0:
        raise ValueError("Tolerance cannot be negative")
    exact, close = [], []
    for i, state in enumerate(train):
        identical = np.flatnonzero(np.all(evaluation == state, axis=1))
        near = np.flatnonzero(np.all(np.abs(evaluation - state) <= atol, axis=1))
        exact.extend([[i, int(j)] for j in identical])
        close.extend([[i, int(j)] for j in near])
    return {
        "training_states": len(train), "evaluation_states": len(evaluation),
        "dimensions": train.shape[1], "atol": atol,
        "exact_pairs": exact, "within_tolerance_pairs": close,
        "scope": (
            "Elementwise comparison of saved state vectors without running post-initialization dynamics settling;"
            "do not treat this directly as a post-settling physical state intersection."
        ),
    }
