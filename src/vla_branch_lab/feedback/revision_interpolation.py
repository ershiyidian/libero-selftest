"""A development-only conservatism control, not success-based model selection."""
from __future__ import annotations
from pathlib import Path
import copy
import torch
from ..io import atomic_json
from .targets import categorical_kl
from .revision_objectives import raw_logits, reference_logits
from .revision_learning import save_model

DEFAULT_ALPHAS = (0., .25, .5, .75, 1.)


@torch.no_grad()
def anchor_drift(policy, reference, cases, *, batch_size=8):
    means = []
    for case in cases:
        arrays = case.arrays
        count, total = len(arrays["anchor_tokens"]), 0.
        for start in range(0, count, batch_size):
            contexts = torch.as_tensor(arrays["anchor_contexts"][start:start + batch_size], device=policy.device)
            tokens = torch.as_tensor(arrays["anchor_tokens"][start:start + batch_size], device=policy.device)
            target = reference_logits(reference, contexts, tokens, policy.start_token)
            logits = raw_logits(policy.prior, contexts, tokens, policy.start_token)
            total += float(categorical_kl(logits, target).mean(-1).sum())
        means.append(total / count)
    return sum(means) / len(means)


def interpolate_prior(base_state, adapted_state, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("Interpolation alpha must lie in [0,1]")
    if base_state.keys() != adapted_state.keys():
        raise ValueError("Prior state structures differ")
    result = {}
    for key, base in base_state.items():
        adapted = adapted_state[key]
        if base.shape != adapted.shape:
            raise ValueError(f"Prior shape differs at {key}")
        if base.is_floating_point():
            result[key] = (base.clone() if alpha == 0 else adapted.clone() if alpha == 1
                           else base + alpha * (adapted - base))
        else:
            if not torch.equal(base, adapted):
                raise ValueError(f"Non-floating prior buffer differs at {key}")
            result[key] = base.clone()
    return result


def fixed_alpha_interpolation(source_a, source_b, output, *, alpha=0.5, name="interpolated", provenance=None):
    if any(getattr(p, "execution_adapter", None) is not None for p in (source_a, source_b)):
        raise ValueError("Prior-only interpolation cannot discard a trained execution adapter")
    left, right = source_a.model.state_dict(), source_b.model.state_dict()
    if left.keys() != right.keys() or any(
            not torch.equal(value, right[key]) for key, value in left.items()
            if not key.startswith("policy_prior.")):
        raise ValueError("Prior-only interpolation requires identical non-prior encoder/decoder tensors")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "final.pth").exists():
        raise FileExistsError(f"Interpolation output already exists: {output}")
    a_weights = copy.deepcopy(source_a.prior.state_dict())
    b_weights = copy.deepcopy(source_b.prior.state_dict())
    interpolated = interpolate_prior(a_weights, b_weights, alpha)
    try:
        source_a.prior.load_state_dict(interpolated, strict=True)
        metadata = {
            "interpolation_type": "fixed_alpha",
            "alpha": float(alpha),
            "family": name,
            "options": {"alpha": float(alpha)},
            "selection": "fixed before evaluation; not selected using success",
            "provenance": provenance or {}
        }
        save_model(source_a, None, output / "final.pth", metadata)
        atomic_json(output / "selection.json", metadata)
    finally:
        source_a.prior.load_state_dict(a_weights, strict=True)
    return metadata


def match_interpolation(base, tt, bt, development_cases, output, *, alphas=DEFAULT_ALPHAS):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "final.pth").exists():
        raise FileExistsError(f"Interpolation output already exists: {output}")
    reference = copy.deepcopy(base.prior).eval().requires_grad_(False)
    base_weights, tt_weights = copy.deepcopy(base.prior.state_dict()), copy.deepcopy(tt.prior.state_dict())
    target_kl, grid = anchor_drift(bt, reference, development_cases), []
    try:
        for alpha in alphas:
            base.prior.load_state_dict(interpolate_prior(base_weights, tt_weights, alpha), strict=True)
            drift = anchor_drift(base, reference, development_cases)
            grid.append({"alpha": float(alpha), "anchor_kl": drift, "absolute_match_error": abs(drift - target_kl)})
        selected = min(grid, key=lambda row: (row["absolute_match_error"], row["alpha"]))
        base.prior.load_state_dict(interpolate_prior(base_weights, tt_weights, selected["alpha"]), strict=True)
        metadata = {
            "selection_metric": "development KL(base || candidate), not task outcomes",
            "bt_anchor_kl": target_kl,
            "target_anchor_kl": target_kl,
            "selected_anchor_kl": selected["anchor_kl"],
            "residual_match_error": selected["absolute_match_error"],
            "relative_match_error": selected["absolute_match_error"] / target_kl if target_kl > 0 else None,
            "alpha_grid": grid,
            "selected": selected,
            "development_parents": [case.case_id for case in development_cases]
        }
        save_model(base, None, output / "final.pth", metadata)
        atomic_json(output / "selection.json", metadata)
    finally:
        base.prior.load_state_dict(base_weights, strict=True)
    return metadata
