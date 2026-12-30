from collections.abc import Sequence
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, xlogy


def cells_from_verified(value: dict) -> list[dict]:
    return [
        {"group": group, "k": c["k"], "m": c["m"],
         "n": c["n"], "successes": count}
        for c in value["ridge_counts"]
        for group, count in zip(value["ridge_columns"], c["successes"], strict=True)
    ]


def _arrays(cells: Sequence[dict]):
    groups = sorted({r["group"] for r in cells})
    ids = np.array([groups.index(r["group"]) for r in cells])
    k = np.array([r["k"] for r in cells], dtype=float)
    m = np.array([r["m"] for r in cells], dtype=float)
    n = np.array([r["n"] for r in cells], dtype=float)
    y = np.array([r["successes"] for r in cells], dtype=float)
    if np.any(n <= 0) or np.any(y < 0) or np.any(y > n):
        raise ValueError("Invalid 3x3 cell counts")
    return groups, ids, k, m, n, y


def _profile(cells: Sequence[dict], gamma: float) -> dict:
    groups, ids, k, m, n, y = _arrays(cells)
    # Constant rescaling improves numerical conditioning without changing the single-index model.
    s = (k + gamma * m) / 4.0
    design = np.zeros((len(cells), len(groups) * 3))
    for j, group in enumerate(groups):
        selected = ids == j
        design[selected, j * 3:j * 3 + 3] = np.column_stack(
            (np.ones(selected.sum()), s[selected], s[selected] ** 2)
        )

    def objective(beta):
        eta = design @ beta
        loss = np.sum(n * np.logaddexp(0.0, eta) - y * eta)
        gradient = design.T @ (n * expit(eta) - y)
        return float(loss), gradient

    fitted = minimize(objective, np.zeros(design.shape[1]), jac=True,
                      method="L-BFGS-B",
                      options={"maxiter": 3000, "ftol": 1e-12, "gtol": 1e-7})
    if not fitted.success:
        raise RuntimeError(f"Binomial fit failed for fixed gamma={gamma}: {fitted.message}")
    probability = expit(design @ fitted.x)
    observed = y / n
    deviance = 2 * np.sum(
        xlogy(y, observed) + xlogy(n - y, 1 - observed)
        - xlogy(y, probability) - xlogy(n - y, 1 - probability)
    )
    return {
        "gamma": float(gamma), "negative_log_likelihood": float(fitted.fun),
        "deviance": float(deviance), "parameters": int(len(fitted.x)),
        "predicted": probability.tolist(),
    }


def fit(cells: Sequence[dict], bounds=(0.1, 8.0)) -> dict:
    low, high = bounds
    if not 0 < low < high:
        raise ValueError("Gamma range must be positive and ordered")
    # Scan the profile first and optimize near each local minimum to avoid assuming unimodality.
    grid = np.geomspace(low, high, 33)
    profiles = [_profile(cells, float(g)) for g in grid]
    values = np.array([p["negative_log_likelihood"] for p in profiles])
    candidates = [profiles[0], profiles[-1]]
    for i in range(1, len(grid) - 1):
        if values[i] <= values[i - 1] and values[i] <= values[i + 1]:
            optimized = minimize_scalar(
                lambda g: _profile(cells, g)["negative_log_likelihood"],
                bounds=(float(grid[i - 1]), float(grid[i + 1])),
                method="bounded", options={"xatol": 1e-5, "maxiter": 150},
            )
            if not optimized.success:
                raise RuntimeError(str(optimized.message))
            candidates.append(_profile(cells, float(optimized.x)))
    best = min(candidates, key=lambda row: row["negative_log_likelihood"])
    baseline = _profile(cells, 1.0)
    best = {**best, "parameters": best["parameters"] + 1}
    best["gamma_on_boundary"] = min(abs(best["gamma"] - low),
                                    abs(best["gamma"] - high)) < 1e-4
    return {
        "best": best, "gamma1_same_quadratic_model": baseline,
        "deviance_reduction_vs_gamma1": baseline["deviance"] - best["deviance"],
        "bounds": list(bounds),
        "profile": [{"gamma": p["gamma"], "nll": p["negative_log_likelihood"]}
                    for p in profiles],
    }


def analyze(cells: Sequence[dict]) -> dict:
    groups = sorted({r["group"] for r in cells})
    return {
        "scope": "Descriptive fit to aggregated counts; does not assume independence across the nine cells per initial state or report independence p-values.",
        "model": "logit(p)=a_group+b_group*s+c_group*s^2; s=(k+gamma*m)/4",
        "shared": fit(cells),
        "separate": {
            group: fit([r for r in cells if r["group"] == group])
            for group in groups
        },
        "interpretation": "Gamma does not automatically convert into a physical compensation gain and is not used to select new experimental parameters.",
    }
