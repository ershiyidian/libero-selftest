from collections.abc import Sequence
import numpy as np
from scipy.stats import binomtest


def paired_difference(left: Sequence[int], right: Sequence[int], *,
                      seed: int = 43003, resamples: int = 20000) -> dict:
    a, b = np.asarray(left), np.asarray(right)
    if a.ndim != 1 or a.shape != b.shape or len(a) == 0:
        raise ValueError("Requires two outcome columns on the same initial states")
    if not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise ValueError("Task outcomes must be 0 or 1")
    difference = a - b
    rng = np.random.default_rng(seed)
    samples = difference[rng.integers(0, len(a), size=(resamples, len(a)))].mean(axis=1)
    left_only = int(np.sum((a == 1) & (b == 0)))
    right_only = int(np.sum((a == 0) & (b == 1)))
    discordant = left_only + right_only
    return {
        "n_initial_states": len(a), "difference": float(difference.mean()),
        "descriptive_ci95": np.quantile(samples, [.025, .975]).tolist(),
        "left_only": left_only, "right_only": right_only,
        "mcnemar_exact_p": float(binomtest(left_only, discordant).pvalue) if discordant else 1.0,
    }


def marginal_logit_sensitivity(counts: list[dict]) -> dict:
    result = []
    for row in counts:
        n = row["n"]
        values = {key: row[key] for key in ("C1_d0", "C8u_d0", "C1_d4", "C8u_d4")}
        logits = {key: float(np.log((v + .5) / (n - v + .5))) for key, v in values.items()}
        result.append({
            "task": row["task"], "policy": row["policy"], "n": n,
            "probability_interaction": (
                values["C1_d4"] - values["C8u_d4"] - values["C1_d0"] + values["C8u_d0"]
            ) / n,
            "logit_interaction_with_half_cell_correction":
                logits["C1_d4"] - logits["C8u_d4"] - logits["C1_d0"] + logits["C8u_d0"],
        })
    return {
        "rows": result,
        "scope": "Marginal-count scale sensitivity check only; 0.5 continuity correction is not Firth's method and does not infer paired significance.",
        "ceiling_conclusion": "Scale differences alone do not confirm or rule out ceiling effects; inspect raw paired records.",
    }
