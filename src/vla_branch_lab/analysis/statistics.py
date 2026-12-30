"""Initial-state clustered statistics; tasks are fixed strata, not IID trajectories."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def empirical_entropy(labels) -> float:
    counts = pd.Series(list(labels)).value_counts().to_numpy(dtype=float)
    if not len(counts):
        return 0.
    probabilities = counts / counts.sum()
    return float(-(probabilities * np.log(probabilities)).sum())


def pass_at_k(n: int, successes: int, k: int) -> float:
    if not 0 <= successes <= n or not 1 <= k <= n:
        raise ValueError("pass@k requires 0 <= successes <= n and 1 <= k <= n")
    if n - successes < k:
        return 1.
    return 1. - math.comb(n - successes, k) / math.comb(n, k)


def expected_distinct(probabilities: np.ndarray, samples: int) -> float:
    p = np.asarray(probabilities, dtype=np.float64)
    if type(samples) is not int or samples < 1 or p.ndim != 1 or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1., atol=1e-5):
        raise ValueError("Expected a categorical distribution and positive sample count")
    # The expression is stable for rare tokens, including exact zeros and ones.
    with np.errstate(divide="ignore", invalid="ignore"):
        values = -np.expm1(samples * np.log1p(-np.minimum(p, 1.)))
    return float(values.sum())


def js_divergence(first, second) -> float:
    p, q = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if (p.ndim != 1 or p.shape != q.shape or not np.isfinite(p).all() or not np.isfinite(q).all()
            or np.any(p < 0) or np.any(q < 0)
            or not np.isclose(p.sum(), 1., atol=1e-5) or not np.isclose(q.sum(), 1., atol=1e-5)):
        raise ValueError("Two distributions must share a vocabulary and sum to one")
    m = (p + q) / 2
    def term(a):
        selected = a > 0
        return np.sum(a[selected] * np.log(a[selected] / m[selected]))
    return float((term(p) + term(q)) / 2)


def clustered_interval(frame: pd.DataFrame, metric: str, draws: int, seed: int) -> dict:
    """Mean across fixed tasks; resample initial states independently within each task."""
    if frame.empty:
        raise ValueError("Cannot estimate a confidence interval from no observations")
    if type(draws) is not int or draws < 1:
        raise ValueError("Bootstrap draw count must be a positive integer")
    if not np.isfinite(frame[metric].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite original observations for metric {metric}")
    states = frame.groupby(["task_id", "state_id"], sort=True)[metric].mean().reset_index()
    strata = [group[metric].to_numpy(dtype=float) for _, group in states.groupby("task_id", sort=True)]
    if any(not np.isfinite(values).all() for values in strata):
        raise ValueError(f"Nonfinite values for metric {metric}")
    mean = float(np.mean([values.mean() for values in strata]))
    rng = np.random.default_rng(seed)
    means = np.zeros(draws)
    for values in strata:
        indices = rng.integers(0, len(values), (draws, len(values)))
        means += values[indices].mean(1) / len(strata)
    low, high = np.quantile(means, [.025, .975])
    return {"mean": mean, "ci_low": float(low), "ci_high": float(high),
            "initial_state_clusters": len(states), "fixed_tasks": len(strata),
            "observations": len(frame)}


def paired_interval(left: pd.DataFrame, right: pd.DataFrame, metric: str,
                    draws: int, seed: int, keys=("task_id", "state_id", "repeat_id")) -> dict:
    if left.duplicated(list(keys)).any() or right.duplicated(list(keys)).any():
        raise ValueError("Pairing keys are not unique; split by condition and intervention first")
    merged = left[[*keys, metric]].merge(right[[*keys, metric]], on=list(keys), suffixes=("_left", "_right"),
                                        validate="one_to_one")
    if merged.empty:
        raise ValueError("No matched initial states and sampling replicates")
    merged["difference"] = merged[f"{metric}_right"].astype(float) - merged[f"{metric}_left"].astype(float)
    result = clustered_interval(merged, "difference", draws, seed)
    return {**result, "matched_pairs": len(merged), "unmatched_left": len(left) - len(merged),
            "unmatched_right": len(right) - len(merged), "difference_direction": "right_minus_left"}
