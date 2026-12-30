"""Run-level summaries for independently trained seeds, keeping protocols separate."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

from ..io import read_json, write_csv


def replicate_report(root: str) -> None:
    directory = Path(root).expanduser().resolve()
    values = []
    training_settings = None
    for path in sorted(directory.glob("seed_*/evaluation/*/analysis/paired_contrasts.csv")):
        relative = path.relative_to(directory).parts
        seed = int(relative[0].split("_")[-1])
        protocol = relative[2]
        status = read_json(path.parent / "analysis_status.json")
        if status["partial_analysis"]:
            raise ValueError(f"Finish the incomplete evaluation before summarizing training replicates: {path}")
        settings = read_json(directory / relative[0] / "training_config.json")["experiment"]
        if training_settings is None:
            training_settings = settings
        elif settings != training_settings:
            raise ValueError("Independent training runs must share the same experiment settings")
        data = pd.read_csv(path)
        selected = data[data.contrast == "local_rl_minus_sft"].copy()
        selected["training_seed"] = seed
        selected["evaluation_protocol"] = protocol
        values.append(selected)
    if not values:
        raise ValueError("No completed local_rl-minus-sft evaluation contrasts were found")
    frame = pd.concat(values, ignore_index=True)
    rows = []
    keys = ["evaluation_protocol", "condition", "intervention", "metric"]
    for labels, group in frame.groupby(keys, dropna=False, sort=True):
        if group.training_seed.duplicated().any():
            raise ValueError("Duplicate seed for the same evaluation comparison")
        effects = group["mean"].to_numpy(dtype=float)
        count = len(effects)
        average = float(effects.mean())
        std = float(effects.std(ddof=1)) if count > 1 else None
        half = float(t.ppf(.975, count - 1) * std / np.sqrt(count)) if count > 1 else None
        rows.append({**dict(zip(keys, labels)), "independent_training_runs": count,
                     "mean_paired_effect": average, "sd_across_training_seeds": std,
                     "run_level_t95_low": average - half if half is not None else None,
                     "run_level_t95_high": average + half if half is not None else None,
                     "minimum_seed_effect": float(effects.min()), "maximum_seed_effect": float(effects.max())})
    output = directory / "analysis"
    output.mkdir(exist_ok=True)
    frame.to_csv(output / "replicate_effects.csv", index=False)
    write_csv(output / "replicate_summary.csv", rows)
    (output / "Replicates.md").write_text(
        "# Independent Training Replicates\n\nEach metric is evaluated via paired comparison within each training seed, then averaged across seed-level effects.\n"
        "Episodes from different models are not pooled into a single flat sample.\n"
        "t-intervals rely on approximate distributional assumptions over independent run effects; with four seeds, also report individual seeds, standard deviation, and range.\n"
        "These intervals condition on fixed evaluation states; generalizing to the state population requires separate seed-state crossed resampling.\n"
        "Tasks remain the two fixed LIBERO tasks and should not be extrapolated to all manipulation tasks.\n", encoding="utf-8")
    print(output / "replicate_summary.csv")
