"""Training-seed × initial-state uncertainty with a single shared baseline."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.stats import t
from ..io import atomic_json, write_csv
from .contrasts import align_cells, load_spec


def crossed_interval(effect_by_task: list[np.ndarray], draws=10000, seed=917):
    """Each task has shape (training_seeds, initial_states), after repeat means."""
    if not effect_by_task or type(draws) is not int or draws < 1:
        raise ValueError("Nonempty fixed tasks and positive draw count required")
    if any(x.ndim != 2 for x in effect_by_task):
        raise ValueError("Expected two-dimensional seed-by-state matrices")
    nseed = effect_by_task[0].shape[0]
    if nseed < 2 or any(x.ndim != 2 or x.shape[0] != nseed or not x.shape[1]
                        or not np.isfinite(x).all() for x in effect_by_task):
        raise ValueError("Expected finite seed-by-state matrices sharing at least two seeds")
    rng = np.random.default_rng(seed)
    seed_indices = rng.integers(0, nseed, (draws, nseed))
    estimate = np.zeros(draws)
    for values in effect_by_task:
        states = rng.integers(0, values.shape[1], (draws, values.shape[1]))
        # Same drawn states are used for all drawn training seeds in each draw.
        estimate += values[seed_indices[:, :, None], states[:, None, :]].mean((1, 2)) / len(effect_by_task)
    run_means = np.stack([x.mean(1) for x in effect_by_task]).mean(0)
    mean = float(run_means.mean())
    half = float(t.ppf(.975, nseed-1) * run_means.std(ddof=1) / np.sqrt(nseed))
    low, high = np.quantile(estimate, [.025, .975])
    return {"mean": mean, "crossed_ci_low": float(low), "crossed_ci_high": float(high),
            "conditional_run_t95_low": mean-half, "conditional_run_t95_high": mean+half,
            "training_seeds": nseed, "fixed_tasks": len(effect_by_task),
            "initial_states": sum(x.shape[1] for x in effect_by_task)}


def crossed_report(path):
    spec = load_spec(path)
    models = spec["models"]
    if len(set(m["seed"] for m in models)) != len(models):
        raise ValueError("Independent models must have distinct training seeds")
    cells = {"baseline": spec["baseline"], **{f"seed_{m['seed']}": m for m in models}}
    frames, evidence = align_cells(spec, cells)
    baseline = frames["baseline"]
    metric = spec.get("metric", "success")
    if any(not np.isfinite(frame[metric].to_numpy(dtype=float)).all() for frame in frames.values()):
        raise ValueError("Every original paired metric must be finite")
    effects, state_rows, seed_rows = [], [], []
    task_ids = sorted(baseline.index.get_level_values("task_id").unique())
    for task in task_ids:
        matrix = []
        for model in models:
            effect = (frames[f"seed_{model['seed']}"][metric].astype(float)-baseline[metric].astype(float)).rename("effect").reset_index()
            state_values = effect[effect.task_id == task].groupby("state_id", sort=True).effect.mean()
            matrix.append(state_values.to_numpy())
            for state, value in state_values.items():
                state_rows.append({"training_seed": model["seed"], "task_id": task, "state_id": state, "effect": float(value)})
        effects.append(np.stack(matrix))
    for i, model in enumerate(models):
        seed_rows.append({"training_seed": model["seed"], "effect": float(np.mean([v[i].mean() for v in effects]))})
    result = crossed_interval(effects, spec.get("bootstrap_samples",10000), spec.get("seed",917))
    output = Path(spec["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "crossed_summary.csv", [{"task": "all", **result},
        *[{"task": task, **crossed_interval([matrix], spec.get("bootstrap_samples",10000), spec.get("seed",917))}
          for task, matrix in zip(task_ids, effects)]])
    write_csv(output / "seed_effects.csv", seed_rows)
    write_csv(output / "seed_state_effects.csv", state_rows)
    atomic_json(output / "pairing.json", evidence)
    atomic_json(output / "analysis_spec.json", spec)
    print(output)
